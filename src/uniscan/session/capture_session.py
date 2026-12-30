"""Capture/session data model used by unified UI and export pipeline."""

from __future__ import annotations

import json
import hashlib
import os
import re
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable
from uuid import uuid4

import numpy as np

from uniscan.core.cleanup import DESPECKLE_CONSERVATIVE, DESPECKLE_NORMAL
from uniscan.core.dewarp import DewarpModel, normalize_control_curves, normalize_control_points
from uniscan.core.lighting import normalize_shadow_options
from uniscan.core.orientation import validate_manual_rotation
from uniscan.core.postprocess import POSTPROCESSING_OPTIONS
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import (
    PageProcessingDiagnostics,
    PageProcessingRequest,
    process_document_page,
)
from uniscan.storage import PagePaths, PageStore
from uniscan.io.atomic import replace_staged
from uniscan.session.spread_source import SpreadSource, spread_sources
from uniscan.core.photo_recipe import photo_flags


CROP_STATE_NONE = "none"
CROP_STATE_PROPOSED = "proposed"
CROP_STATE_APPLIED = "applied"
CROP_STATES = frozenset({CROP_STATE_NONE, CROP_STATE_PROPOSED, CROP_STATE_APPLIED})
PROCESSING_RECIPE_SCHEMA_VERSION = 4
CANONICAL_STAGE_ORDER = "orientation,dewarp,deskew,lighting,cleanup,layout"
STAGE_ORDER_MIGRATION_REASON = "migrated_legacy_deskew_before_dewarp_order"


def _resolve_crop_state(
    crop_state: str | None, contour: np.ndarray | None, backend: str | None
) -> str:
    resolved = crop_state
    if resolved is None:
        resolved = (
            CROP_STATE_APPLIED if contour is not None or backend is not None else CROP_STATE_NONE
        )
    if resolved not in CROP_STATES:
        raise ValueError(f"Invalid crop state: {resolved}")
    if resolved == CROP_STATE_PROPOSED and contour is None:
        raise ValueError("Proposed crop state requires a contour.")
    if resolved == CROP_STATE_NONE and (contour is not None or backend is not None):
        raise ValueError("Empty crop state cannot retain contour or backend metadata.")
    return resolved


def _automatic_proposal(contour, backend, crop_state, needs_review):
    # Old applied metadata can describe a baked crop or contain manual corners
    # under the original detector's name. Only a proposal is unambiguous.
    if (
        crop_state == CROP_STATE_PROPOSED
        and not needs_review
        and backend not in {"manual", "recipe"}
        and contour is not None
    ):
        return np.array(contour, dtype=np.float32, copy=True)
    return None


@dataclass(slots=True, frozen=True)
class ProcessingRecipe:
    """Serializable settings required to reproduce one committed page."""

    schema_version: int
    orientation_method: str
    manual_rotation_degrees: int = field(default=0, kw_only=True)
    perspective_points: tuple[tuple[float, float], ...] | None
    full_source_confirmed: bool = field(default=False, kw_only=True)
    deskew_method: str
    deskew_angle_degrees: float | None
    dewarp_method: str
    dewarp_model: dict[str, object] | None
    dewarp_already_applied: bool
    uvdoc_cache_home: str | None
    auto_dewarp_uvdoc: bool
    auto_dewarp_uvdoc_grid: bool
    shadow_method: str
    postprocess_name: str
    preprocess_settings: dict[str, object] | None
    page_layout: str
    page_dpi: int
    page_margin_mm: float
    book_profile: tuple[float, float] | None = field(default=None, kw_only=True)
    photo_disabled: tuple[str, ...] = field(default=(), kw_only=True)
    horizontal_alignment: str
    vertical_alignment: str
    lighting_diagnostics: bool
    source_fingerprint: str | None
    stage_order: str
    migration_reason: str | None
    shadow_strength: float = field(default=1.0, kw_only=True)
    shadow_protected_region: tuple[float, float, float, float] | None = field(
        default=None, kw_only=True
    )

    @classmethod
    def from_request(cls, request: PageProcessingRequest) -> "ProcessingRecipe":
        strength, protected_region = normalize_shadow_options(
            request.shadow_strength, request.shadow_protected_region
        )
        return cls(
            schema_version=PROCESSING_RECIPE_SCHEMA_VERSION,
            photo_disabled=photo_flags(request.photo_disabled),
            orientation_method=request.orientation_method,
            manual_rotation_degrees=validate_manual_rotation(request.manual_rotation_degrees),
            perspective_points=(
                tuple(
                    (float(x), float(y))
                    for x, y in np.asarray(request.perspective_points, dtype=np.float64).reshape(
                        4, 2
                    )
                )
                if request.perspective_points is not None
                else None
            ),
            full_source_confirmed=(
                request.full_source_confirmed is True and request.perspective_points is None
            ),
            deskew_method=request.deskew_method,
            deskew_angle_degrees=request.deskew_angle_degrees,
            dewarp_method=request.dewarp_method,
            dewarp_model=asdict(request.dewarp_model) if request.dewarp_model else None,
            dewarp_already_applied=request.dewarp_already_applied,
            uvdoc_cache_home=str(request.uvdoc_cache_home) if request.uvdoc_cache_home else None,
            auto_dewarp_uvdoc=request.auto_dewarp_uvdoc,
            auto_dewarp_uvdoc_grid=request.auto_dewarp_uvdoc_grid,
            shadow_method=request.shadow_method,
            shadow_strength=strength,
            shadow_protected_region=protected_region,
            postprocess_name=request.postprocess_name,
            preprocess_settings=(
                asdict(request.preprocess_settings) if request.preprocess_settings else None
            ),
            page_layout=request.page_layout,
            page_dpi=request.page_dpi,
            page_margin_mm=request.page_margin_mm,
            book_profile=request.book_profile,
            horizontal_alignment=request.horizontal_alignment,
            vertical_alignment=request.vertical_alignment,
            lighting_diagnostics=request.lighting_diagnostics,
            source_fingerprint=request.source_fingerprint,
            stage_order=CANONICAL_STAGE_ORDER,
            migration_reason=request.recipe_migration_reason,
        )

    def to_request(self) -> PageProcessingRequest:
        if (
            type(self.schema_version) is not int
            or self.schema_version != PROCESSING_RECIPE_SCHEMA_VERSION
        ):
            raise ValueError(f"Unsupported processing recipe: {self.schema_version}")
        if self.stage_order != CANONICAL_STAGE_ORDER:
            raise ValueError(f"Unsupported processing stage order: {self.stage_order}")
        strength, protected_region = normalize_shadow_options(
            self.shadow_strength, self.shadow_protected_region
        )
        model = DewarpModel(**self.dewarp_model) if self.dewarp_model is not None else None
        if model is not None:
            model = replace(
                model,
                control_points=normalize_control_points(model.control_points),
                control_curves=normalize_control_curves(model.control_curves)
                if model.control_curves is not None
                else None,
                column_curves=normalize_control_curves(model.column_curves)
                if model.column_curves is not None
                else None,
            )
        settings = (
            PreprocessSettings(**self.preprocess_settings)
            if self.preprocess_settings is not None
            else None
        )
        return PageProcessingRequest(
            photo_disabled=photo_flags(self.photo_disabled),
            orientation_method=self.orientation_method,
            manual_rotation_degrees=validate_manual_rotation(self.manual_rotation_degrees),
            perspective_points=self.perspective_points,
            full_source_confirmed=self.full_source_confirmed,
            deskew_method=self.deskew_method,
            deskew_angle_degrees=self.deskew_angle_degrees,
            dewarp_method=self.dewarp_method,
            dewarp_model=model,
            dewarp_already_applied=self.dewarp_already_applied,
            uvdoc_cache_home=Path(self.uvdoc_cache_home) if self.uvdoc_cache_home else None,
            auto_dewarp_uvdoc=self.auto_dewarp_uvdoc,
            auto_dewarp_uvdoc_grid=self.auto_dewarp_uvdoc_grid,
            shadow_method=self.shadow_method,
            shadow_strength=strength,
            shadow_protected_region=protected_region,
            postprocess_name=self.postprocess_name,
            preprocess_settings=settings,
            page_layout=self.page_layout,
            page_dpi=self.page_dpi,
            page_margin_mm=self.page_margin_mm,
            book_profile=self.book_profile,
            horizontal_alignment=self.horizontal_alignment,
            vertical_alignment=self.vertical_alignment,
            lighting_diagnostics=self.lighting_diagnostics,
            source_fingerprint=self.source_fingerprint,
            recipe_migration_reason=self.migration_reason,
        )

    @classmethod
    def from_payload(cls, payload: object) -> "ProcessingRecipe":
        if not isinstance(payload, dict):
            raise ValueError("Processing recipe is not an object.")
        normalized = dict(payload)
        normalized["photo_disabled"] = photo_flags(normalized.get("photo_disabled", ()))
        # Older Qt drafts stored the translated UI choices as lower-case
        # strings. Migrate once on read so every caller sees the same recipe.
        settings = normalized.get("preprocess_settings")
        if isinstance(settings, dict):
            aliases = {"light": DESPECKLE_CONSERVATIVE, "medium": DESPECKLE_NORMAL}
            old_strength = settings.get("despeckle_strength")
            if isinstance(old_strength, str) and old_strength in aliases:
                normalized["preprocess_settings"] = {
                    **settings,
                    "despeckle_strength": aliases[old_strength],
                }
        original_schema = normalized.get("schema_version")
        if original_schema == 1:
            # Version 1 predates the bundled page model and shadow stage.
            normalized.setdefault("auto_dewarp_uvdoc_grid", True)
            normalized.setdefault("shadow_method", "none")
        if original_schema in {1, 2}:
            normalized.setdefault("deskew_angle_degrees", None)
        if original_schema in {1, 2, 3}:
            normalized["schema_version"] = PROCESSING_RECIPE_SCHEMA_VERSION
            normalized.setdefault("perspective_points", None)
            normalized["stage_order"] = CANONICAL_STAGE_ORDER
            normalized["migration_reason"] = STAGE_ORDER_MIGRATION_REASON
        elif original_schema == PROCESSING_RECIPE_SCHEMA_VERSION:
            normalized.setdefault("perspective_points", None)
            normalized.setdefault("stage_order", CANONICAL_STAGE_ORDER)
            normalized.setdefault("migration_reason", None)
        if original_schema in {1, 2, 3, 4}:
            normalized.setdefault("shadow_strength", 1.0)
            normalized.setdefault("shadow_protected_region", None)
        try:
            recipe = cls(**normalized)
        except TypeError as exc:
            raise ValueError("Processing recipe fields are invalid.") from exc
        strength, protected_region = normalize_shadow_options(
            recipe.shadow_strength, recipe.shadow_protected_region
        )
        object.__setattr__(recipe, "shadow_strength", strength)
        object.__setattr__(recipe, "shadow_protected_region", protected_region)
        string_fields = (
            recipe.orientation_method,
            recipe.deskew_method,
            recipe.dewarp_method,
            recipe.shadow_method,
            recipe.postprocess_name,
            recipe.page_layout,
            recipe.horizontal_alignment,
            recipe.vertical_alignment,
        )
        if not all(isinstance(value, str) for value in string_fields):
            raise ValueError("Processing recipe string fields are invalid.")
        if not isinstance(recipe.page_dpi, int) or isinstance(recipe.page_dpi, bool):
            raise ValueError("Processing recipe DPI is invalid.")
        if type(recipe.full_source_confirmed) is not bool:
            raise ValueError("Processing recipe full_source_confirmed must be a boolean.")
        if recipe.book_profile is not None:
            profile = recipe.book_profile
            if not (
                isinstance(profile, (list, tuple))
                and len(profile) == 2
                and all(type(value) in (float, int) for value in profile)
                and 0 < profile[0] <= 1
                and 0 <= profile[1] <= 1
            ):
                raise ValueError("Invalid book layout profile.")
            object.__setattr__(recipe, "book_profile", tuple(profile))
        if recipe.perspective_points is not None:
            try:
                points = np.asarray(recipe.perspective_points, dtype=np.float64).reshape(4, 2)
            except (TypeError, ValueError) as exc:
                raise ValueError("Processing recipe perspective points are invalid.") from exc
            if not np.isfinite(points).all():
                raise ValueError("Processing recipe perspective points are invalid.")
            object.__setattr__(
                recipe,
                "perspective_points",
                tuple((float(x), float(y)) for x, y in points),
            )
            object.__setattr__(recipe, "full_source_confirmed", False)
        recipe.to_request()
        return recipe

    def to_payload(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class CommittedPageProcessing:
    """Durable recipe and evidence for the pixels in current.png."""

    recipe: ProcessingRecipe
    diagnostics: dict[str, object]
    current_fingerprint: str

    @classmethod
    def from_result(
        cls,
        request: PageProcessingRequest,
        diagnostics: PageProcessingDiagnostics,
        current_image: np.ndarray,
    ) -> "CommittedPageProcessing":
        payload = json.loads(json.dumps(asdict(diagnostics), allow_nan=False))
        if not isinstance(payload, dict):
            raise ValueError("Processing diagnostics are not an object.")
        return cls(
            recipe=ProcessingRecipe.from_request(request),
            diagnostics=payload,
            current_fingerprint=cls.fingerprint_image(current_image),
        )

    @staticmethod
    def fingerprint_image(image: np.ndarray) -> str:
        canonical = np.asarray(image)
        if canonical.ndim == 3 and canonical.shape[2] == 1:
            canonical = canonical[:, :, 0]
        elif canonical.ndim == 3 and canonical.shape[2] == 3:
            if np.array_equal(canonical[:, :, 0], canonical[:, :, 1]) and np.array_equal(
                canonical[:, :, 0], canonical[:, :, 2]
            ):
                canonical = canonical[:, :, 0]
        contiguous = np.ascontiguousarray(canonical)
        digest = hashlib.sha256()
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous))
        return digest.hexdigest()

    @classmethod
    def from_payload(cls, payload: object) -> "CommittedPageProcessing":
        if (
            not isinstance(payload, dict)
            or type(payload.get("schemaVersion")) is not int
            or payload.get("schemaVersion") != 1
        ):
            raise ValueError("Committed processing metadata is invalid.")
        diagnostics = payload.get("diagnostics")
        if not isinstance(diagnostics, dict):
            raise ValueError("Committed processing diagnostics are invalid.")
        fingerprint = payload.get("currentFingerprint")
        if not isinstance(fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
            raise ValueError("Committed current image fingerprint is invalid.")
        json.dumps(diagnostics, allow_nan=False)
        return cls(
            recipe=ProcessingRecipe.from_payload(payload.get("recipe")),
            diagnostics=diagnostics,
            current_fingerprint=fingerprint,
        )

    def to_payload(self) -> dict[str, object]:
        return {
            "schemaVersion": 1,
            "recipe": self.recipe.to_payload(),
            "diagnostics": self.diagnostics,
            "currentFingerprint": self.current_fingerprint,
        }


@dataclass(slots=True)
class CaptureEntry:
    """Single page entry in a capture/import session."""

    name: str
    store: PageStore
    paths: PagePaths
    detected_contour: np.ndarray | None = None
    automatic_contour: np.ndarray | None = field(default=None, kw_only=True, repr=False)
    automatic_backend: str | None = field(default=None, kw_only=True)
    detected_backend: str | None = None
    crop_state: str = CROP_STATE_NONE
    needs_review: bool = False
    review_reasons: tuple[str, ...] = ()
    dewarp_control_points: tuple[tuple[float, float], ...] | None = None
    dewarp_control_curves: tuple[tuple[float, tuple[tuple[float, float], ...]], ...] | None = None
    committed_processing: CommittedPageProcessing | None = None
    # Keep saved evidence separate from the current pixels during recovery.
    recovery_required: bool = field(default=False, kw_only=True)
    _recovery_processing: dict[str, object] | None = field(default=None, kw_only=True, repr=False)
    # Direct current_image assignments can publish pixels without a recipe.
    _standalone_fingerprint: str | None = field(default=None, kw_only=True, repr=False)
    selected: bool = False
    revision: int = field(default=0, repr=False)
    entry_id: str = field(default_factory=lambda: uuid4().hex)
    spread_sources: tuple[SpreadSource, ...] = field(default=(), kw_only=True, repr=False)

    @property
    def recovery_recipe(self) -> ProcessingRecipe | None:
        """Recover usable settings even if the old diagnostics or fingerprint are invalid."""
        if self._recovery_processing is None:
            return None
        try:
            return ProcessingRecipe.from_payload(self._recovery_processing.get("recipe"))
        except (TypeError, ValueError, OverflowError):
            return None

    def clear_recovery(self) -> None:
        """Release the export block after publishing a new result or replacing the source."""
        self.recovery_required = False
        self._recovery_processing = None

    def _processing_metadata(self) -> dict[str, object]:
        if self.recovery_required:
            return {"committedProcessing": None, "recoveryProcessing": self._recovery_processing}
        if self.committed_processing is not None:
            return {"committedProcessing": self.committed_processing.to_payload()}
        if self._standalone_fingerprint is not None:
            return {"committedProcessing": None, "currentFingerprint": self._standalone_fingerprint}
        return {"committedProcessing": self._recovery_processing}

    @classmethod
    def from_image(cls, *, name: str, image: np.ndarray, store: PageStore) -> "CaptureEntry":
        """Create an entry from a single image (raw == warped, no contour)."""
        return cls.from_raw_and_warped(
            name=name,
            raw_image=image,
            warped_image=image,
            contour=None,
            backend=None,
            store=store,
        )

    @classmethod
    def from_raw_and_warped(
        cls,
        *,
        name: str,
        raw_image: np.ndarray,
        warped_image: np.ndarray,
        contour: np.ndarray | None,
        backend: str | None,
        store: PageStore,
        crop_state: str | None = None,
        needs_review: bool = False,
        review_reasons: tuple[str, ...] = (),
        staging_root: Path | None = None,
    ) -> "CaptureEntry":
        resolved_crop_state = _resolve_crop_state(crop_state, contour, backend)
        entry_id = uuid4().hex
        paths = (
            store.add_page(entry_id, raw_image, warped_image)
            if staging_root is None
            else store.prepare_page(staging_root, entry_id, raw_image, warped_image)
        )
        proposal = _automatic_proposal(contour, backend, resolved_crop_state, needs_review)
        return cls(
            name=name,
            store=store,
            paths=paths,
            detected_contour=contour,
            automatic_contour=proposal,
            automatic_backend=backend if proposal is not None else None,
            detected_backend=backend,
            crop_state=resolved_crop_state,
            needs_review=bool(needs_review),
            review_reasons=tuple(review_reasons),
            entry_id=entry_id,
        )

    # Path shortcuts (backwards-compatible attributes used by existing code/tests).

    @property
    def raw_path(self) -> Path:
        return self.paths.raw

    @property
    def original_path(self) -> Path:
        return self.paths.original

    @property
    def current_path(self) -> Path:
        return self.paths.current

    @property
    def preview_raw_path(self) -> Path:
        return self.paths.preview_raw

    @property
    def preview_original_path(self) -> Path:
        return self.paths.preview_original

    @property
    def preview_current_path(self) -> Path:
        return self.paths.preview_current

    @property
    def thumb_path(self) -> Path:
        return self.paths.thumb

    # Image accessors.

    @property
    def raw_image(self) -> np.ndarray:
        return self.store.read_image(self.paths.raw)

    @property
    def preview_raw_image(self) -> np.ndarray:
        return self.store.read_image(self.paths.preview_raw)

    @property
    def original_image(self) -> np.ndarray:
        return self.store.read_image(self.paths.original)

    @original_image.setter
    def original_image(self, image: np.ndarray) -> None:
        self.paths = self.store.replace_page_set(
            self.entry_id,
            original_image=image,
            # Until downstream processing publishes its own generation, the
            # safe current representation is the new original itself.
            current_image=image,
        )
        self.dewarp_control_points = None
        self.dewarp_control_curves = None
        self.committed_processing = None
        self._standalone_fingerprint = None
        self.clear_recovery()
        self.revision += 1

    @property
    def current_image(self) -> np.ndarray:
        return self.store.read_image(self.paths.current)

    @current_image.setter
    def current_image(self, image: np.ndarray) -> None:
        self.paths = self.store.replace_page_set(
            self.entry_id,
            current_image=image,
        )
        self.committed_processing = None
        self._standalone_fingerprint = CommittedPageProcessing.fingerprint_image(image)
        self.clear_recovery()
        self.revision += 1

    @property
    def preview_original_image(self) -> np.ndarray:
        return self.store.read_image(self.paths.preview_original)

    @property
    def preview_current_image(self) -> np.ndarray:
        return self.store.read_image(self.paths.preview_current)

    @property
    def thumbnail_image(self) -> np.ndarray:
        return self.store.read_image(self.paths.thumb)

    def replace_raw(self, raw_image: np.ndarray) -> None:
        """Replace the immutable raw source (used when retaking or replacing a page)."""
        self.paths = self.store.replace_page_set(
            self.entry_id,
            raw_image=raw_image,
        )
        self.spread_sources = ()
        if self.committed_processing is not None:
            self._standalone_fingerprint = self.committed_processing.current_fingerprint
        self.committed_processing = None
        self.revision += 1

    def set_dewarp_control_points(
        self,
        control_points: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    ) -> None:
        self.dewarp_control_points = normalize_control_points(control_points)
        self.dewarp_control_curves = None
        self.revision += 1

    def set_dewarp_control_curves(self, control_curves) -> None:
        curves = normalize_control_curves(control_curves)
        self.dewarp_control_curves = curves
        self.dewarp_control_points = min(curves, key=lambda item: abs(item[0] - 0.5))[1]
        self.revision += 1

    def clear_dewarp_control_points(self) -> None:
        if self.dewarp_control_points is not None or self.dewarp_control_curves is not None:
            self.revision += 1
        self.dewarp_control_points = None
        self.dewarp_control_curves = None


@dataclass(frozen=True)
class QuarantinedPage:
    entry_id: str
    position: int
    name: str
    reason: str


class CaptureSession:
    """Ordered page session with disk-backed image storage."""

    def __init__(self, store: PageStore | None = None) -> None:
        self.store = store or PageStore()
        self._entries: list[CaptureEntry] = []
        self.requires_application_drafts = False
        self._quarantined_entries: list[dict[str, object]] = []
        self._quarantine_reasons: dict[str, str] = {}
        self._document_order: list[str] = []
        self._pinned_ids: set[str] = set()
        self.restore_warnings: list[str] = []

    @property
    def entries(self) -> list[CaptureEntry]:
        return self._entries

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def quarantined_entry_ids(self) -> tuple[str, ...]:
        return tuple(
            str(item["entryId"])
            for item in self._quarantined_entries
            if isinstance(item.get("entryId"), str)
        )

    @property
    def has_quarantined_pages(self) -> bool:
        return bool(self._quarantined_entries)

    @property
    def available_page_numbers(self) -> range | tuple[int, ...]:
        if not self.has_quarantined_pages:
            return range(1, len(self._entries) + 1)
        self._sync_document_order()
        return tuple(
            i
            for i, key in enumerate(self._document_order, 1)
            if key not in self._quarantine_reasons
        )

    @property
    def quarantined_pages(self) -> tuple[QuarantinedPage, ...]:
        """Unavailable pages in the current document's one-based reading order."""
        if not self._quarantined_entries:
            return ()
        self._sync_document_order()
        names = {
            str(item["entryId"]): str(item.get("name") or item["entryId"])
            for item in self._quarantined_entries
        }
        return tuple(
            QuarantinedPage(identity, position, names[identity], self._quarantine_reasons[identity])
            for position, identity in enumerate(self._document_order, 1)
            if identity in names
        )

    @property
    def has_recoverable_state(self) -> bool:
        """Whether autosave must retain live or quarantined page assets."""
        return bool(self._entries or self._quarantined_entries)

    def clear(self) -> None:
        # Keep assets until the next manifest checkpoint.  If the process dies
        # before that checkpoint, the previous manifest remains fully restorable.
        removed_ids = {entry.entry_id for entry in self._entries}
        self._entries.clear()
        self._document_order = [
            entry_id for entry_id in self._document_order if entry_id not in removed_ids
        ]

    def add_entry(self, entry: CaptureEntry) -> None:
        self._entries.append(entry)
        if entry.entry_id not in self._document_order:
            self._document_order.append(entry.entry_id)

    @contextmanager
    def edit_reading_order(self, *, retain: Iterable[str] = ()):
        """Roll back structural edits to both visible rows and unavailable page slots."""
        entries = self._entries.copy()
        order = self._document_order.copy()
        pinned = self._pinned_ids
        self._pinned_ids = pinned.union(retain)
        try:
            yield
        except Exception:
            self._entries[:] = entries
            self._document_order[:] = order
            raise
        finally:
            self._pinned_ids = pinned

    def spread_siblings(self, entry: CaptureEntry) -> list[CaptureEntry]:
        """Only live members of this exact split, in their current reading order."""
        if not entry.spread_sources:
            return []
        source = entry.spread_sources[0]
        members = dict(source.children)
        unavailable = set(self.quarantined_entry_ids)
        if self._find_index(source.entry_id) is not None or unavailable.intersection(
            members.keys() | {source.entry_id}
        ):
            return []
        siblings = []
        for page in self._entries:
            if not page.spread_sources:
                continue  # A retake can keep the old ID but is an independent page.
            if page.entry_id in members and page.spread_sources == entry.spread_sources:
                siblings.append(page)
            elif any(parent.entry_id == source.entry_id for parent in page.spread_sources):
                return []  # Resolve nested splits before restoring their parent.
        if any(
            parent.entry_id == source.entry_id
            for item in self._quarantined_entries
            for parent in spread_sources(item)
        ):
            return []
        return siblings

    def _sync_document_order(self) -> None:
        """Apply visible-page ordering while retaining quarantined page slots."""
        active_ids = [entry.entry_id for entry in self._entries]
        active_set = set(active_ids)
        quarantined_ids = [
            str(item["entryId"])
            for item in self._quarantined_entries
            if isinstance(item.get("entryId"), str)
        ]
        quarantined_set = set(quarantined_ids)
        known_ids = active_set | quarantined_set
        template = [entry_id for entry_id in self._document_order if entry_id in known_ids]
        present = set(template)
        template.extend(entry_id for entry_id in quarantined_ids if entry_id not in present)

        active_iter = iter(active_ids)
        ordered: list[str] = []
        for entry_id in template:
            if entry_id in quarantined_set:
                ordered.append(entry_id)
                continue
            replacement = next(active_iter, None)
            if replacement is not None:
                ordered.append(replacement)
        ordered.extend(active_iter)
        self._document_order = ordered

    def _remove_from_document_order(self, entry_ids: Iterable[str]) -> None:
        removed = set(entry_ids)
        self._document_order = [
            entry_id for entry_id in self._document_order if entry_id not in removed
        ]

    def add_image(self, *, name: str, image: np.ndarray) -> CaptureEntry:
        entry = CaptureEntry.from_image(name=name, image=image, store=self.store)
        self.add_entry(entry)
        return entry

    def add_image_with_contour(
        self,
        *,
        name: str,
        raw_image: np.ndarray,
        warped_image: np.ndarray,
        contour: np.ndarray | None,
        backend: str | None,
        crop_state: str | None = None,
        needs_review: bool = False,
        review_reasons: tuple[str, ...] = (),
    ) -> CaptureEntry:
        entry = CaptureEntry.from_raw_and_warped(
            name=name,
            raw_image=raw_image,
            warped_image=warped_image,
            contour=contour,
            backend=backend,
            store=self.store,
            crop_state=crop_state,
            needs_review=needs_review,
            review_reasons=review_reasons,
        )
        self.add_entry(entry)
        return entry

    def add_images(self, items: list[tuple[str, np.ndarray]]) -> list[CaptureEntry]:
        added: list[CaptureEntry] = []
        for name, image in items:
            added.append(self.add_image(name=name, image=image))
        return added

    def insert_entry_after(self, after_entry_id: str, entry: CaptureEntry) -> bool:
        index = self._find_index(after_entry_id)
        if index is None:
            return False
        self._entries.insert(index + 1, entry)
        try:
            order_index = self._document_order.index(after_entry_id)
        except ValueError:
            order_index = len(self._document_order) - 1
        self._document_order.insert(order_index + 1, entry.entry_id)
        return True

    def move(self, entry_id: str, distance: int) -> bool:
        """Move entry up/down by distance and return whether move succeeded."""
        index = self._find_index(entry_id)
        if index is None:
            return False
        new_index = index + distance
        if new_index < 0 or new_index >= len(self._entries):
            return False
        self._entries[index], self._entries[new_index] = (
            self._entries[new_index],
            self._entries[index],
        )
        self._sync_document_order()
        return True

    def move_many(self, entry_ids: Iterable[str], distance: int) -> bool:
        """Move selected entries one position while preserving their relative order."""
        if distance not in {-1, 1}:
            raise ValueError("Multiple pages can only move one position at a time.")
        selected = set(entry_ids)
        if not selected:
            return False
        moved = False
        indexes = (
            range(1, len(self._entries)) if distance < 0 else range(len(self._entries) - 2, -1, -1)
        )
        for index in indexes:
            adjacent = index + distance
            if (
                self._entries[index].entry_id in selected
                and self._entries[adjacent].entry_id not in selected
            ):
                self._entries[index], self._entries[adjacent] = (
                    self._entries[adjacent],
                    self._entries[index],
                )
                moved = True
        if moved:
            self._sync_document_order()
        return moved

    def reorder_entries(
        self,
        entry_ids: Iterable[str],
        target_entry_id: str,
        *,
        place_after: bool,
    ) -> bool:
        """Place selected entries beside a target while preserving selected-page order."""
        selected = set(entry_ids)
        if not selected or target_entry_id in selected:
            return False
        moving = [entry for entry in self._entries if entry.entry_id in selected]
        if not moving:
            return False
        remaining = [entry for entry in self._entries if entry.entry_id not in selected]
        target_index = next(
            (index for index, entry in enumerate(remaining) if entry.entry_id == target_entry_id),
            None,
        )
        if target_index is None:
            return False
        insertion_index = target_index + int(place_after)
        reordered = remaining[:insertion_index] + moving + remaining[insertion_index:]
        if reordered == self._entries:
            return False
        self._entries = reordered
        self._sync_document_order()
        return True

    def select_all(self, selected: bool = True) -> None:
        for entry in self._entries:
            entry.selected = selected

    def remove_selected(self) -> int:
        before = len(self._entries)
        kept: list[CaptureEntry] = []
        removed_ids: list[str] = []
        for entry in self._entries:
            if not entry.selected:
                kept.append(entry)
            else:
                removed_ids.append(entry.entry_id)
        self._entries = kept
        self._remove_from_document_order(removed_ids)
        return before - len(self._entries)

    def remove_entry(self, entry_id: str) -> bool:
        index = self._find_index(entry_id)
        if index is None:
            return False
        self._remove_from_document_order((entry_id,))
        del self._entries[index]
        return True

    def apply_postprocess(self, postprocess_name: str) -> None:
        if postprocess_name not in POSTPROCESSING_OPTIONS:
            raise ValueError(f"Unsupported postprocess mode: {postprocess_name}")
        post_fn = POSTPROCESSING_OPTIONS[postprocess_name]
        for entry in self._entries:
            entry.current_image = post_fn(entry.original_image)

    def replace_entry_image(
        self,
        entry_id: str,
        *,
        original_image: np.ndarray,
        current_image: np.ndarray | None = None,
        name: str | None = None,
        raw_image: np.ndarray | None = None,
        contour: np.ndarray | None = None,
        backend: str | None = None,
        crop_state: str | None = None,
        needs_review: bool = False,
        review_reasons: tuple[str, ...] = (),
    ) -> bool:
        """Replace entry images in-place while preserving ordering and identity."""
        index = self._find_index(entry_id)
        if index is None:
            return False

        entry = self._entries[index]
        resolved_crop_state = _resolve_crop_state(crop_state, contour, backend)
        entry.paths = self.store.replace_page_set(
            entry.entry_id,
            raw_image=raw_image,
            original_image=original_image,
            current_image=original_image if current_image is None else current_image,
        )
        if raw_image is not None:
            entry.spread_sources = ()
        entry.dewarp_control_points = None
        entry.dewarp_control_curves = None
        entry.committed_processing = None
        entry._standalone_fingerprint = (
            CommittedPageProcessing.fingerprint_image(current_image)
            if current_image is not None
            else None
        )
        entry.clear_recovery()
        entry.revision += 1
        if name is not None and name.strip():
            entry.name = name.strip()
        # Replacement is authoritative.  A detector miss must clear metadata
        # from the previous source instead of retaining a stale overlay/backend.
        entry.detected_contour = contour
        entry.automatic_contour = _automatic_proposal(
            contour, backend, resolved_crop_state, needs_review
        )
        entry.automatic_backend = backend if entry.automatic_contour is not None else None
        entry.detected_backend = backend
        entry.crop_state = resolved_crop_state
        entry.needs_review = bool(needs_review)
        entry.review_reasons = tuple(review_reasons)
        return True

    def selected_entries(self) -> list[CaptureEntry]:
        return [entry for entry in self._entries if entry.selected]

    def save_manifest(self, manifest_path: Path) -> Path:
        """Atomically save enough metadata to reopen this disk-backed session."""
        manifest_path = Path(manifest_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self._sync_document_order()
        document_positions = {
            entry_id: index for index, entry_id in enumerate(self._document_order)
        }
        # A v6 reader would discard the provenance and prune the hidden originals.
        source_ids = {source.entry_id for entry in self._entries for source in entry.spread_sources}
        source_ids.update(
            source.entry_id for item in self._quarantined_entries for source in spread_sources(item)
        )
        payload = {
            "schemaVersion": 7 if source_ids else 6,
            **({"applicationDraftsRequired": True} if self.requires_application_drafts else {}),
            "sessionDir": str(self.store.session_dir.resolve()),
            "entries": [
                {
                    "entryId": entry.entry_id,
                    "documentPosition": document_positions[entry.entry_id],
                    **(
                        {"spreadSources": [s.to_payload() for s in entry.spread_sources]}
                        if entry.spread_sources
                        else {}
                    ),
                    "name": entry.name,
                    "selected": entry.selected,
                    "cropState": entry.crop_state,
                    "needsReview": entry.needs_review,
                    "reviewReasons": list(entry.review_reasons),
                    "detectedBackend": entry.detected_backend,
                    "automaticContour": (
                        entry.automatic_contour.tolist()
                        if entry.automatic_contour is not None
                        else None
                    ),
                    "automaticBackend": entry.automatic_backend,
                    "detectedContour": (
                        entry.detected_contour.tolist()
                        if entry.detected_contour is not None
                        else None
                    ),
                    "dewarpControlPoints": (
                        [list(point) for point in entry.dewarp_control_points]
                        if entry.dewarp_control_points is not None
                        else None
                    ),
                    "dewarpControlCurves": (
                        [
                            [anchor, [list(point) for point in points]]
                            for anchor, points in entry.dewarp_control_curves
                        ]
                        if entry.dewarp_control_curves is not None
                        else None
                    ),
                    **entry._processing_metadata(),
                }
                for entry in self._entries
            ],
            # Skipped pages remain referenced until an explicit session discard.
            # A future restore can recover them if their assets are repaired.
            "quarantinedEntries": [
                {
                    **item,
                    "cropState": item.get(
                        "cropState",
                        (
                            CROP_STATE_APPLIED
                            if item.get("detectedContour") is not None
                            or item.get("detectedBackend") is not None
                            else CROP_STATE_NONE
                        ),
                    ),
                    "documentPosition": document_positions[str(item["entryId"])],
                }
                for item in self._quarantined_entries
            ],
        }
        descriptor, raw_stage = tempfile.mkstemp(
            prefix=f".{manifest_path.name}.stage-",
            suffix=".json",
            dir=manifest_path.parent,
        )
        stage = Path(raw_stage)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(payload, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            replace_staged(stage, manifest_path)
            try:
                parent_descriptor = os.open(manifest_path.parent, os.O_RDONLY)
            except OSError:
                pass
            else:
                try:
                    os.fsync(parent_descriptor)
                except OSError:
                    pass
                finally:
                    os.close(parent_descriptor)
        except Exception:
            try:
                os.close(descriptor)
            except OSError:
                pass
            raise
        finally:
            if stage.exists():
                stage.unlink()
        # Delete removed page directories only after the durable manifest no
        # longer references them.  A crash on either side is recoverable.
        protected_ids = {
            *[entry.entry_id for entry in self._entries],
            *self.quarantined_entry_ids,
            *source_ids,
            *self._pinned_ids,
        }
        self.store.prune_pages(protected_ids)
        return manifest_path

    def _restore_processing(
        self,
        entry: CaptureEntry,
        item: dict[str, object],
        *,
        position: int,
        current_rebuilt: bool,
    ) -> None:
        page = f"session page {position} ({entry.entry_id})"

        def unverified(evidence: object, reason: str) -> None:
            entry.recovery_required = True
            entry._recovery_processing = evidence if isinstance(evidence, dict) else {}
            self.restore_warnings.append(f"{reason} Reprocess this page before export.")

        if "recoveryProcessing" in item:
            unverified(item["recoveryProcessing"], f"Unverified result for {page}.")
            return

        payload = item.get("committedProcessing")
        recovered = f"Recovered {page} from its original image."
        changed = f"Unverified result for {page}: current image fingerprint changed."
        if payload is None:
            if "currentFingerprint" in item:
                actual = CommittedPageProcessing.fingerprint_image(entry.current_image)
                if actual != item["currentFingerprint"]:
                    unverified({"currentFingerprint": item["currentFingerprint"]}, changed)
                    return
                entry._standalone_fingerprint = actual
            if current_rebuilt:
                self.restore_warnings.append(recovered)
            return

        # A crash can leave a perfectly readable copy of original.png under
        # current.png before the first checkpoint. Verify the old fingerprint
        # even when the store did not need to repair anything on this launch.
        try:
            committed = CommittedPageProcessing.from_payload(payload)
        except (TypeError, ValueError, OverflowError) as exc:
            unverified(payload, f"Ignored processing metadata for {page}: {exc}")
            return

        current = entry.current_image
        if committed.fingerprint_image(current) == committed.current_fingerprint:
            if current_rebuilt:
                self.restore_warnings.append(recovered)
                # The canonical digest equates grayscale with three equal
                # channels. Preserve the settings without claiming that the
                # original single-channel file was restored.
                if current.ndim == 3 and committed.recipe.postprocess_name in {
                    "Grayscale",
                    "Black and White",
                }:
                    entry._recovery_processing = committed.to_payload()
                    return
            entry.committed_processing = committed
            return

        if current_rebuilt:
            # Only overwrite a store-generated fallback. A readable, changed
            # current file may contain newer edits and must be kept for review.
            try:
                if self._replay_processing(entry, committed, current):
                    entry.committed_processing = committed
                    self.restore_warnings.append(f"Recovered {page} from its saved recipe.")
                    return
            except Exception as exc:
                changed += f" Cannot reproduce saved processing: {exc}"
        unverified(payload, changed)

    def _replay_processing(
        self, entry: CaptureEntry, committed: CommittedPageProcessing, original: np.ndarray
    ) -> bool:
        request = committed.recipe.to_request()
        # Model-backed stages belong in the controller's cancellable worker.
        if request.dewarp_method != "none" or request.shadow_method != "none":
            return False
        if request.photo_disabled:
            from .photo_binding import bind_photo

            request = bind_photo(request, entry.entry_id, entry.spread_sources, entry.original_path)
        result = process_document_page(original, request)
        if committed.fingerprint_image(result.image) != committed.current_fingerprint:
            return False
        entry.paths = self.store.replace_page_set(entry.entry_id, current_image=result.image)
        return committed.fingerprint_image(entry.current_image) == committed.current_fingerprint

    @classmethod
    def restore_manifest(
        cls,
        manifest_path: Path,
        *,
        allowed_sessions_root: Path | None = None,
    ) -> "CaptureSession":
        """Restore entry order and metadata from a persistent session manifest."""
        manifest_path = Path(manifest_path)
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read session manifest: {manifest_path}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported session manifest: {manifest_path}")
        manifest_version = payload.get("schemaVersion")
        if (
            type(manifest_version) is not int
            or manifest_version not in {1, 2, 3, 4, 5, 6, 7}
            or not isinstance(payload.get("entries"), list)
        ):
            raise ValueError(f"Unsupported session manifest: {manifest_path}")
        quarantined_entries = payload.get("quarantinedEntries", [])
        if not isinstance(quarantined_entries, list):
            raise ValueError(f"Invalid quarantined entries in manifest: {manifest_path}")

        session_dir_raw = payload.get("sessionDir")
        if not isinstance(session_dir_raw, str):
            raise ValueError(f"Invalid session directory in manifest: {manifest_path}")
        session_dir = Path(session_dir_raw).resolve()
        if allowed_sessions_root is not None:
            allowed_root = Path(allowed_sessions_root).resolve()
            if session_dir.parent != allowed_root:
                raise ValueError(f"Session directory escapes autosave storage: {session_dir}")

        store = PageStore.from_session_dir(session_dir)
        session = cls(store=store)
        session.requires_application_drafts = payload.get("applicationDraftsRequired") is True
        seen_ids: set[str] = set()
        restore_items = [*payload["entries"], *quarantined_entries]
        if manifest_version >= 4:
            positions = [
                item.get("documentPosition") if isinstance(item, dict) else None
                for item in restore_items
            ]
            if any(type(position) is not int or position < 0 for position in positions) or sorted(
                positions
            ) != list(range(len(restore_items))):
                raise ValueError(f"Invalid document order in manifest: {manifest_path}")
            restore_items.sort(key=lambda item: item["documentPosition"])
        for position, item in enumerate(restore_items, start=1):
            entry_id = "unknown"
            can_quarantine = False
            try:
                if not isinstance(item, dict):
                    raise ValueError("entry metadata is not an object")
                entry_id = str(item.get("entryId", ""))
                if re.fullmatch(r"[0-9a-f]{32}", entry_id) is None:
                    raise ValueError("invalid entry id")
                if entry_id in seen_ids:
                    raise ValueError("duplicate entry id")
                # Validate before claiming the ID. An unidentifiable archived
                # source must never be pruned by a partial restore.
                sources = spread_sources(item)
                # Claim the id before touching its assets.  A malformed duplicate
                # must never be allowed to shadow or delete the first page.
                seen_ids.add(entry_id)
                session._document_order.append(entry_id)
                can_quarantine = True
                # Raw and original are authoritative.  Current and all display
                # derivatives are disposable and can be rebuilt after a crash.
                paths, current_rebuilt = store.repair_page_assets(entry_id)
                contour_raw = item.get("detectedContour")
                contour = (
                    np.asarray(contour_raw, dtype=np.float32) if contour_raw is not None else None
                )
                if contour is not None and (
                    contour.shape != (4, 2) or not np.isfinite(contour).all()
                ):
                    raise ValueError("invalid detected contour")
                control_points_raw = item.get("dewarpControlPoints")
                control_points = (
                    normalize_control_points(control_points_raw)
                    if control_points_raw is not None
                    else None
                )
                control_curves_raw = (
                    item.get("dewarpControlCurves") if manifest_version >= 3 else None
                )
                control_curves = (
                    normalize_control_curves(control_curves_raw)
                    if control_curves_raw is not None
                    else None
                )
                backend_raw = item.get("detectedBackend")
                if backend_raw is not None and not isinstance(backend_raw, str):
                    raise ValueError("invalid detected backend")
                if manifest_version >= 5:
                    crop_state_raw = item.get("cropState")
                    crop_state = _resolve_crop_state(crop_state_raw, contour, backend_raw)
                else:
                    # Before schema 5, contour/backend described geometry that
                    # was already committed to original.png.  Treating it as a
                    # proposal would apply legacy crops a second time.
                    crop_state = (
                        CROP_STATE_APPLIED
                        if contour is not None or backend_raw is not None
                        else CROP_STATE_NONE
                    )
                if manifest_version >= 6:
                    needs_review_raw = item.get("needsReview", False)
                    review_reasons_raw = item.get("reviewReasons", [])
                    if type(needs_review_raw) is not bool:
                        raise ValueError("invalid needs-review flag")
                    if not isinstance(review_reasons_raw, list) or any(
                        not isinstance(reason, str) for reason in review_reasons_raw
                    ):
                        raise ValueError("invalid review reasons")
                    needs_review = needs_review_raw
                    review_reasons = tuple(review_reasons_raw)
                else:
                    needs_review = False
                    review_reasons = ()
                automatic_contour = _automatic_proposal(
                    contour, backend_raw, crop_state, needs_review
                )
                if "automaticContour" in item:
                    automatic_contour = None
                    if item["automaticContour"] is not None:
                        try:
                            proposal = np.asarray(item["automaticContour"], dtype=np.float32)
                            if proposal.shape != (4, 2) or not np.isfinite(proposal).all():
                                raise ValueError("invalid automatic contour")
                            automatic_contour = proposal
                        except (TypeError, ValueError, OverflowError):
                            session.restore_warnings.append(
                                f"Ignored invalid automatic boundary for session page {position} ({entry_id})."
                            )
                automatic_backend = item.get("automaticBackend", backend_raw)
                if automatic_contour is None or not isinstance(automatic_backend, str):
                    automatic_backend = None
                entry = CaptureEntry(
                    name=str(item.get("name", entry_id)),
                    store=store,
                    paths=paths,
                    detected_contour=contour,
                    automatic_contour=automatic_contour,
                    automatic_backend=automatic_backend,
                    detected_backend=backend_raw,
                    crop_state=crop_state,
                    needs_review=needs_review,
                    review_reasons=review_reasons,
                    dewarp_control_points=control_points,
                    dewarp_control_curves=control_curves,
                    selected=bool(item.get("selected", False)),
                    entry_id=entry_id,
                    spread_sources=sources,
                )
                session._restore_processing(
                    entry,
                    item if manifest_version >= 2 else {},
                    position=position,
                    current_rebuilt=current_rebuilt,
                )
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                if not can_quarantine and entry_id not in seen_ids:
                    # Without a valid UUID there is no safe way to associate
                    # this manifest record with a page directory.  Abort the
                    # restore instead of returning a partial session whose next
                    # autosave could prune the unknown source assets.
                    raise ValueError(
                        f"Cannot safely associate session page {position} with its assets."
                    ) from exc
                session.restore_warnings.append(
                    f"Skipped session page {position} ({entry_id}): {exc}"
                )
                if can_quarantine:
                    # Keep the durable reference across the next autosave.  The
                    # page can be retried on a later launch and is deleted only
                    # by an explicit session discard.
                    session._quarantined_entries.append(dict(item))
                    session._quarantine_reasons[entry_id] = str(exc)
                continue

            session.add_entry(entry)
        return session

    def close(self, *, preserve: bool = False) -> None:
        if preserve:
            self.store.close()
            return
        self.clear()
        self.store.discard()

    def _find_index(self, entry_id: str) -> int | None:
        for idx, entry in enumerate(self._entries):
            if entry.entry_id == entry_id:
                return idx
        return None
