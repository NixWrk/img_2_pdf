"""Toolkit-independent, single-owner document controller.

Call commands and poll() on the creating thread. Workers read immutable image
snapshots and stage results; only poll() changes the session or publishes a PDF.
Closing cancels promptly and retains storage and its lock until workers stop.
Neither Tk nor Qt is imported here.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import queue
import tempfile
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Callable, Iterable
from uuid import uuid4

import numpy as np

from uniscan.application.document_workspace import DocumentWorkspace
from uniscan.application.stage_workflow import (
    override_stage_request, stage_definition, stage_preview_requests,
)
from uniscan.core.pipeline import PipelineOptions, process_loaded_items
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.core.scanner_adapter import DETECTOR_BACKEND_OPENCV_HOUGH
from uniscan.export import export_image_paths_as_files, export_image_paths_as_pdf
from uniscan.export.exporters import (
    _canonical_export_target, _cleanup_path_best_effort, _directory_export_lock,
    _new_staged_directory, _output_export_lock_path, _pdf_export_lock,
    _replace_directory_atomically,
)
from uniscan.io.loaders import (
    imread_unicode, imwrite_unicode, iter_input_items, list_supported_in_folder,
)
from uniscan.session import (
    CaptureEntry, CommittedPageProcessing, ProcessingRecipe,
    acquire_autosave_lock, load_or_create_session,
)
from uniscan.storage.stage_cache import ProcessingStageCache


@dataclass(frozen=True)
class ControllerEvent:
    kind: str
    message: str
    result: object = None
    job_id: str | None = None


@dataclass(frozen=True)
class ExportBlocker:
    code: str
    message: str
    entry_id: str | None = None


@dataclass(frozen=True)
class _EditState:
    recipe: ProcessingRecipe
    had_draft: bool
    split_ratio: float | None
    source_identity: tuple[object, ...]


@dataclass(frozen=True)
class _Snapshot:
    entry_id: str
    revision: int
    version: int
    source_path: Path
    current_path: Path
    request: PageProcessingRequest
    source_identity: tuple[object, ...]


@dataclass(frozen=True)
class _Processed:
    snapshot: _Snapshot
    previous_path: Path
    result_path: Path
    committed: CommittedPageProcessing


@dataclass(frozen=True)
class _Imported:
    name: str
    raw_path: Path
    original_path: Path
    contour: np.ndarray | None
    backend: str | None
    crop_state: str
    needs_review: bool
    review_reasons: tuple[str, ...]


@dataclass(frozen=True)
class _Split:
    snapshot: _Snapshot
    left: Path
    right: Path
    request: PageProcessingRequest
    raw_backup: Path
    original_backup: Path
    current_backup: Path


@dataclass
class _Job:
    kind: str
    cancel: threading.Event
    directory: tempfile.TemporaryDirectory
    snapshots: tuple[_Snapshot, ...] = ()
    generation: int = 0
    future: Future | None = None
    output: Path | None = None
    staged_output: Path | None = None
    export_lock: object = None


@dataclass(frozen=True)
class _Done:
    job_id: str
    result: object = None
    error: BaseException | None = None


def _atomic_json(path: Path, payload: dict) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".controller-", suffix=".json", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _read(path: Path) -> np.ndarray:
    image = imread_unicode(path, preserve_channels=True)
    if image is None:
        raise RuntimeError(f"Cannot read image snapshot: {path}")
    return image


def _write(path: Path, image: np.ndarray) -> None:
    if not imwrite_unicode(path, image):
        raise RuntimeError(f"Cannot stage image: {path}")


class ApplicationController:
    """Persistent document commands and async import/process/export jobs.

    All job methods return a job ID. poll() returns progress, completed, stale,
    cancelled, error, and document events; completed.result is page IDs or a PDF
    path. busy remains true until completion is polled. selected_ids may be set
    through select_pages(); no selection is inferred from widget row numbers.
    """

    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.autosave_path = self.state_dir / "autosave.json"
        self.drafts_path = self.state_dir / "application_drafts.json"
        self.legacy_drafts_path = self.state_dir / "stage_drafts.json"
        self._owner = threading.get_ident()
        self._closed = self._closing = False
        self._released = threading.Event()
        self._generation = 0
        self._versions: dict[str, int] = {}
        # Recipe/marker history only: no pixels, structural edits or recovery history.
        self._edit_history: dict[str, tuple[_EditState, ...]] = {}
        self._source_identities: dict[str, tuple[tuple, list[object]]] = {}
        self.drafts: dict[str, PageProcessingRequest] = {}
        self.errors: dict[str, str] = {}
        self.pending_splits: dict[str, float] = {}
        self.legacy_recovery: dict[str, object] = {}
        self._legacy_import_digest: str | None = None
        self.active_stage = "result"
        self._events: queue.SimpleQueue = queue.SimpleQueue()
        self._jobs: dict[str, _Job] = {}
        self._lock = acquire_autosave_lock(self.autosave_path)
        try:
            legacy, legacy_digest, trusted_sources = self._read_legacy_drafts()
            self.session, self.restored = load_or_create_session(self.autosave_path)
            self.workspace = DocumentWorkspace(self.session)
            self.selected_ids = [entry.entry_id for entry in self.session.entries if entry.selected]
            self.processing_cache = ProcessingStageCache(self.state_dir / "stage_cache")
            self._restore_drafts()
            self._import_legacy_drafts(legacy, legacy_digest, trusted_sources)
            (self.state_dir / "jobs").mkdir(exist_ok=True)
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="UniScan")
        except BaseException:
            self._lock.release()
            raise

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("Controller commands and poll() require the owner thread")

    def _check_open(self):
        self._check_owner()
        if self._closed or self._closing:
            raise RuntimeError("Application controller is closed")

    @property
    def busy(self) -> bool:
        return bool(self._jobs)

    @property
    def can_export(self) -> bool:
        return bool(self.session.entries) and not (
            self._closed or self._closing or self.busy or self.drafts or self.errors
            or self.pending_splits or self.legacy_recovery
        )

    def export_blockers(self) -> tuple[ExportBlocker, ...]:
        """Detached immutable reasons for every current can_export gate."""
        issues = []
        if self._closed or self._closing:
            issues.append(ExportBlocker("closed", "Application controller is closed"))
        if not self.session.entries:
            issues.append(ExportBlocker("no_pages", "The document has no pages"))
        if self.busy:
            issues.append(ExportBlocker("busy", "Document jobs are still running or awaiting publication"))
        for identity in sorted(self.drafts):
            issues.append(ExportBlocker("drafts", "Page recipe has unapplied changes", identity))
        for identity, message in sorted(self.errors.items()):
            issues.append(ExportBlocker("errors", f"Page processing failed: {message}", identity))
        for identity in sorted(self.pending_splits):
            issues.append(ExportBlocker("pending_splits", "Split position awaits apply or discard", identity))
        known = {entry.entry_id for entry in self.session.entries}
        for identity in sorted(self.legacy_recovery):
            issues.append(ExportBlocker(
                "legacy_recovery", "Unverified legacy edits require explicit review",
                identity if identity in known else None,
            ))
        return tuple(issues)

    @property
    def job_ids(self) -> tuple[str, ...]:
        return tuple(self._jobs)

    def entry(self, entry_id: str) -> CaptureEntry:
        index = self.workspace.index_for_id(entry_id)
        if index is None:
            raise KeyError(f"Unknown page: {entry_id}")
        return self.session.entries[index]

    def _ids(self, identities: Iterable[str] | str) -> tuple[str, ...]:
        chosen = (identities,) if isinstance(identities, str) else tuple(identities)
        for identity in chosen:
            self.entry(identity)
        return self.workspace.targets(chosen)

    def select_pages(self, identities: Iterable[str]):
        self._check_open()
        self.selected_ids = list(self._ids(identities))
        self._persist()

    def stage_source_identity(self, entry_id: str) -> list[object]:
        path = self.entry(entry_id).original_path
        stat = path.stat()
        stamp = (str(path), stat.st_size, stat.st_mtime_ns)
        cached = self._source_identities.get(entry_id)
        if cached is None or cached[0] != stamp:
            # Recovery rebuilds previews via page-set replacement, changing
            # source mtimes. Encoded-content identity survives that operation.
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(128 * 1024), b""):
                    digest.update(chunk)
            cached = stamp, [str(path), stat.st_size, digest.hexdigest()]
            self._source_identities[entry_id] = cached
        return cached[1][:]

    def recipe(self, entry_id: str) -> PageProcessingRequest:
        entry = self.entry(entry_id)
        request = self.drafts.get(entry_id)
        if request is None:
            request = (entry.committed_processing.recipe.to_request()
                       if entry.committed_processing is not None else PageProcessingRequest())
        return ProcessingRecipe.from_request(request).to_request()

    def stage_preview(self, entry_id: str, stage: str):
        return stage_preview_requests(self.recipe(entry_id), stage)

    def _edit_state(self, entry_id: str) -> _EditState:
        return _EditState(
            ProcessingRecipe.from_request(self.recipe(entry_id)), entry_id in self.drafts,
            self.pending_splits.get(entry_id), tuple(self.stage_source_identity(entry_id)),
        )

    def _remember_edit(self, entry_id: str, previous: _EditState):
        current_recipe = ProcessingRecipe.from_request(self.recipe(entry_id))
        if (previous.recipe == current_recipe
                and previous.had_draft == (entry_id in self.drafts)
                and previous.split_ratio == self.pending_splits.get(entry_id)):
            return
        history = self._edit_history.get(entry_id, ())
        if history and history[-1].source_identity != previous.source_identity:
            history = ()
        self._edit_history[entry_id] = (*history, previous)[-50:]

    def can_undo(self, entry_id: str) -> bool:
        """Whether this live page has a session edit for its unchanged source."""
        self._check_owner()
        if self._closed or self._closing or self.workspace.index_for_id(entry_id) is None:
            return False
        history = self._edit_history.get(entry_id, ())
        if history and history[-1].source_identity != tuple(self.stage_source_identity(entry_id)):
            self._edit_history.pop(entry_id, None)
            return False
        return bool(history)

    def undo_edit(self, entry_id: str) -> bool:
        """Persist one previous recipe/marker and invalidate in-flight page jobs.

        Pixels and committed evidence stay intact. If processing has since
        committed a different recipe, the restored recipe awaits processing.
        History is limited to 50 edits per page in this controller session;
        source replacement, deletion and published splitting are not undoable.
        Unknown pages or exhausted history return False; save failures raise
        without consuming history. Like other commands, closing rejects edits.
        """
        self._check_open()
        if not self.can_undo(entry_id):
            return False
        previous = self._edit_history[entry_id][-1]
        entry = self.entry(entry_id)
        committed = ProcessingRecipe.from_request(
            entry.committed_processing.recipe.to_request()
            if entry.committed_processing is not None else PageProcessingRequest()
        )
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        splits, generation = self.pending_splits.copy(), self._generation
        try:
            if previous.had_draft or previous.recipe != committed:
                self.drafts[entry_id] = previous.recipe.to_request()
            else:
                self.drafts.pop(entry_id, None)
            if previous.split_ratio is None:
                self.pending_splits.pop(entry_id, None)
            else:
                self.pending_splits[entry_id] = previous.split_ratio
            self.errors.pop(entry_id, None)
            self._versions[entry_id] = self._versions.get(entry_id, 0) + 1
            self._generation += 1
            self._persist(drafts_first=True)
        except Exception:
            self.drafts, self.errors, self._versions = drafts, errors, versions
            self.pending_splits, self._generation = splits, generation
            self._persist(drafts_first=True)
            raise
        remaining = self._edit_history[entry_id][:-1]
        if remaining:
            self._edit_history[entry_id] = remaining
        else:
            self._edit_history.pop(entry_id, None)
        self._events.put(ControllerEvent("document", "Previous page recipe and split position restored", entry_id))
        return True

    def _persist(self, *, drafts_first=False):
        known = {entry.entry_id for entry in self.session.entries}
        self.selected_ids = [identity for identity in self.selected_ids if identity in known]
        selected = set(self.selected_ids)
        for entry in self.session.entries:
            entry.selected = entry.entry_id in selected
        pages = {}
        for identity in known.intersection(self.drafts.keys() | self.errors.keys()):
            pages[identity] = {
                "source": self.stage_source_identity(identity),
                "version": self._versions.get(identity, 0),
                "recipe": (ProcessingRecipe.from_request(self.drafts[identity]).to_payload()
                           if identity in self.drafts else None),
                "error": self.errors.get(identity),
            }
        payload = {"schemaVersion": 2, "pages": pages,
                   "splits": {identity: {"source": self.stage_source_identity(identity), "ratio": ratio}
                              for identity, ratio in self.pending_splits.items() if identity in known},
                   "legacyImportDigest": self._legacy_import_digest,
                   "legacyRecovery": self.legacy_recovery}
        if drafts_first:
            _atomic_json(self.drafts_path, payload)
        self.session.save_manifest(self.autosave_path)
        if not drafts_first:
            _atomic_json(self.drafts_path, payload)

    def save(self):
        self._check_open()
        self._persist()

    def _restore_drafts(self):
        if not self.drafts_path.exists():
            return
        if self.drafts_path.stat().st_size > 4 * 1024 * 1024:
            raise ValueError("Draft recovery file is too large")
        try:
            payload = json.loads(self.drafts_path.read_text(encoding="utf-8"))
            if payload.get("schemaVersion") != 2 or not isinstance(payload.get("pages"), dict):
                raise ValueError("Unsupported draft recovery schema")
        except (ValueError, AttributeError) as exc:
            raise ValueError("Cannot read draft recovery state") from exc
        self._legacy_import_digest = payload.get("legacyImportDigest")
        unresolved = payload.get("legacyRecovery", {})
        if not isinstance(unresolved, dict):
            raise ValueError("Invalid legacy recovery records")
        self.legacy_recovery = unresolved
        for entry in self.session.entries:
            saved = payload["pages"].get(entry.entry_id)
            split = payload.get("splits", {}).get(entry.entry_id)
            if isinstance(split, dict) and split.get("source") == self.stage_source_identity(entry.entry_id):
                ratio = split.get("ratio")
                if isinstance(ratio, (int, float)) and math.isfinite(ratio) and 0 < ratio < 1:
                    self.pending_splits[entry.entry_id] = float(ratio)
            if not isinstance(saved, dict) or saved.get("source") != self.stage_source_identity(entry.entry_id):
                continue
            try:
                if saved.get("recipe") is not None:
                    self.drafts[entry.entry_id] = ProcessingRecipe.from_payload(saved["recipe"]).to_request()
                self._versions[entry.entry_id] = max(1, int(saved.get("version", 1)))
                if saved.get("error"):
                    self.errors[entry.entry_id] = str(saved["error"])
            except (ValueError, TypeError, KeyError) as exc:
                self.errors[entry.entry_id] = f"Cannot recover page draft: {exc}"

    def _read_legacy_drafts(self):
        """Verify legacy timestamp identities before restoration rewrites assets."""
        path = self.legacy_drafts_path
        if not path.exists():
            return None, None, {}
        if path.stat().st_size > 4 * 1024 * 1024:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            return {"unreadable": "Legacy sidecar exceeds the recovery size limit"}, digest, {}
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        try:
            payload = json.loads(data)
            if payload.get("schemaVersion") != 1 or not isinstance(payload.get("pages"), dict):
                raise ValueError("Unsupported legacy sidecar schema")
            if not isinstance(payload.get("splits", {}), dict):
                raise ValueError("Invalid legacy split records")
        except (ValueError, TypeError, AttributeError) as exc:
            return {"unreadable": str(exc)}, digest, {}
        trusted = {}
        for identity in payload["pages"].keys() | payload.get("splits", {}).keys():
            records = [mapping[identity] for mapping in (payload["pages"], payload.get("splits", {}))
                       if identity in mapping]
            source = records[0].get("source") if isinstance(records[0], dict) else None
            if not isinstance(source, list) or len(source) != 3:
                continue
            try:
                original = Path(source[0]).resolve()
                original.relative_to(self.state_dir / "sessions")
                if original.parent.name != identity:
                    continue
                stat = original.stat()
                content = hashlib.sha256(original.read_bytes()).hexdigest()
                stamp = [str(original), stat.st_size, stat.st_mtime_ns]
                stable = [str(original), stat.st_size, content]
                if all(isinstance(record, dict) and record.get("source") in (stamp, stable)
                       for record in records):
                    trusted[identity] = [str(original), stat.st_size, content]
            except (OSError, TypeError, ValueError):
                continue
        return payload, digest, trusted

    def _import_legacy_drafts(self, payload, digest, trusted):
        if payload is not None and (digest is None or digest != self._legacy_import_digest):
            if "unreadable" in payload:
                self.legacy_recovery["sidecar"] = payload
            else:
                for identity in payload["pages"].keys() | payload.get("splits", {}).keys():
                    page, split = payload["pages"].get(identity), payload.get("splits", {}).get(identity)
                    try:
                        if trusted.get(identity) != self.stage_source_identity(identity):
                            raise ValueError("Source identity could not be verified")
                        if page is not None:
                            # An existing service draft takes precedence; retain
                            # the conflicting legacy request for explicit review.
                            if identity in self.drafts or identity in self.errors:
                                raise ValueError("Existing controller changes conflict with legacy draft")
                            request = ProcessingRecipe.from_payload(page["recipe"]).to_request()
                            self.drafts[identity] = request
                            self._versions[identity] = self._versions.get(identity, 0) + 1
                        if split is not None:
                            ratio = split.get("ratio")
                            if not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 < ratio < 1:
                                raise ValueError("Invalid legacy split ratio")
                            self.pending_splits[identity] = float(ratio)
                    except (KeyError, ValueError, TypeError, AttributeError) as exc:
                        self.legacy_recovery[identity] = {"page": page, "split": split, "reason": str(exc)}
                if payload["pages"] or payload.get("splits"):
                    self._events.put(ControllerEvent(
                        "recovery", "Legacy pending edits recovered; review recipes and split positions before export",
                        {"draft_ids": tuple(self.drafts), "split_positions": self.pending_splits.copy()},
                    ))
            self._legacy_import_digest = digest
            # The legacy file is never rewritten, renamed or deleted.
            self._persist(drafts_first=True)
        if self.legacy_recovery:
            self._events.put(ControllerEvent(
                "recovery", f"Unverified legacy edits retained in {self.legacy_drafts_path}; export blocked until reviewed",
                self.legacy_recovery.copy(),
            ))
        elif self.pending_splits:
            self._events.put(ControllerEvent("recovery", "Recovered split positions await split_page or discard_drafts",
                                             self.pending_splits.copy()))

    def discard_legacy_recovery(self):
        """Explicitly acknowledge unverified legacy edits; retain the old file."""
        self._check_open()
        self.legacy_recovery.clear()
        self._generation += 1
        self._persist(drafts_first=True)

    def legacy_recovery_details(self) -> dict:
        """JSON-compatible records for a recovery banner/details dialog."""
        return {"path": str(self.legacy_drafts_path),
                "records": json.loads(json.dumps(self.legacy_recovery)),
                "pending_splits": self.pending_splits.copy()}

    def archive_legacy_recovery(self) -> Path:
        """Durably archive the unchanged original before acknowledging records."""
        self._check_open()
        data = self.legacy_drafts_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if self._legacy_import_digest is not None and digest != self._legacy_import_digest:
            raise ValueError("Legacy recovery file changed; reopen the document before archiving")
        archive = self.state_dir / f"legacy-drafts-archive-{uuid4().hex}.json"
        with archive.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self.discard_legacy_recovery()
        self._events.put(ControllerEvent("recovery", f"Legacy records archived at {archive}", archive))
        return archive

    def set_stage_recipe(self, entry_id: str, request: PageProcessingRequest):
        """Save a detached recipe, recording a changed recipe for per-page Undo."""
        self._set_stage_recipe(entry_id, request, record_history=True)

    def _set_stage_recipe(self, entry_id: str, request: PageProcessingRequest, *, record_history: bool):
        self._check_open()
        self.entry(entry_id)
        # Detach mutable settings and validate the serializable recipe before saving.
        detached = ProcessingRecipe.from_payload(ProcessingRecipe.from_request(request).to_payload()).to_request()
        previous = self._edit_state(entry_id) if record_history else None
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        generation = self._generation
        try:
            self.drafts[entry_id] = detached
            self._versions[entry_id] = self._versions.get(entry_id, 0) + 1
            self.errors.pop(entry_id, None)
            self._generation += 1
            self._persist(drafts_first=True)
        except Exception:
            self.drafts, self.errors, self._versions = drafts, errors, versions
            self._generation = generation
            self._persist(drafts_first=True)
            raise
        if previous is not None:
            self._remember_edit(entry_id, previous)
        self._events.put(ControllerEvent("document", "Page recipe saved as a pending draft", entry_id))

    def discard_drafts(self, identities: Iterable[str]):
        """Discard pending state, retaining each page's recipe/marker for Undo.

        A successful discard records one step per page with a draft or split
        marker. Clearing only errors/recovery records creates no recipe step.
        Save failures restore pending state and guards without changing history.
        """
        self._check_open()
        chosen = self._ids(identities)
        edits = {identity: self._edit_state(identity) for identity in chosen
                 if identity in self.drafts or identity in self.pending_splits}
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        splits, recovery = self.pending_splits.copy(), self.legacy_recovery.copy()
        generation = self._generation
        try:
            for identity in chosen:
                self.drafts.pop(identity, None)
                self.errors.pop(identity, None)
                self.pending_splits.pop(identity, None)
                self.legacy_recovery.pop(identity, None)
                self._versions[identity] = self._versions.get(identity, 0) + 1
            self._generation += 1
            self._persist(drafts_first=True)
        except Exception:
            self.drafts, self.errors, self._versions = drafts, errors, versions
            self.pending_splits, self.legacy_recovery = splits, recovery
            self._generation = generation
            self._persist(drafts_first=True)
            raise
        for identity, previous in edits.items():
            self._remember_edit(identity, previous)
        self._events.put(ControllerEvent("document", "Pending page changes discarded", chosen))

    def discard_changes(self, identities: Iterable[str]):
        """Discard failed/pending recipes, keeping durable current images."""
        self.discard_drafts(identities)

    def set_split_ratio(self, entry_id: str, ratio: float):
        """Persist an unapplied split marker; split/discard explicitly resolves it."""
        self._check_open()
        self.entry(entry_id)
        ratio = float(ratio)
        if not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError("Split ratio must be finite and strictly between zero and one")
        edit = self._edit_state(entry_id)
        previous = self.pending_splits.copy()
        versions, generation = self._versions.copy(), self._generation
        try:
            self.pending_splits[entry_id] = ratio
            self._versions[entry_id] = self._versions.get(entry_id, 0) + 1
            self._generation += 1
            self._persist(drafts_first=True)
        except Exception:
            self.pending_splits, self._versions = previous, versions
            self._generation = generation
            self._persist(drafts_first=True)
            raise
        self._remember_edit(entry_id, edit)
        self._events.put(ControllerEvent("document", "Split position saved; awaiting apply or discard", entry_id))

    def set_split_position(self, entry_id: str, ratio: float):
        """Public shell command; changing the marker invalidates pending splits."""
        self.set_split_ratio(entry_id, ratio)

    def reset_stage(self, entry_id: str, stage: str):
        self._check_open()
        definition = stage_definition(stage)
        if not definition.request_fields:
            raise ValueError(f"{stage} has no resettable recipe settings")
        defaults = PageProcessingRequest(
            orientation_method="auto", deskew_method="hybrid", dewarp_method="auto",
            shadow_method="auto",
        )
        if stage == "boundary":
            entry = self.entry(entry_id)
            if entry.detected_contour is None or entry.needs_review:
                raise ValueError("No trusted boundary proposal; detect or edit corners first")
            defaults.perspective_points = tuple(map(tuple, entry.detected_contour.tolist()))
        self.set_stage_recipe(entry_id, override_stage_request(self.recipe(entry_id), defaults, stage))

    def disable_stage(self, entry_id: str, stage: str):
        self._check_open()
        if not stage_definition(stage).request_fields:
            raise ValueError(f"{stage} has no disableable recipe settings")
        self.set_stage_recipe(entry_id, override_stage_request(
            self.recipe(entry_id), PageProcessingRequest(), stage,
        ))

    def _add(self, create: Callable[[], CaptureEntry], added: list[CaptureEntry]):
        entry = create()
        added.append(entry)
        return entry

    def add_images(self, items: list[tuple[str, np.ndarray]]) -> list[CaptureEntry]:
        self._check_open()
        added = []
        previous_selection = self.selected_ids[:]
        try:
            for name, image in items:
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Page name must be nonempty")
                self._add(lambda: self.session.add_image(name=name, image=image), added)
            self._generation += 1
            self._persist()
        except Exception:
            for entry in added:
                self.session.remove_entry(entry.entry_id)
            self.selected_ids = previous_selection
            self._persist()
            raise
        self._events.put(ControllerEvent("document", f"Added {len(added)} page(s)", tuple(e.entry_id for e in added)))
        return added

    def replace_source(self, entry_id: str, image: np.ndarray):
        self._check_open()
        entry = self.entry(entry_id)
        request = self._without_source_geometry(self.recipe(entry_id))
        backup = replace(entry)
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        splits = self.pending_splits.copy()
        generation = self._generation
        with tempfile.TemporaryDirectory(prefix="retake-", dir=self.state_dir / "jobs") as temporary:
            root = Path(temporary)
            for name, path in (("raw", entry.raw_path), ("original", entry.original_path),
                               ("current", entry.current_path)):
                self.session.store.snapshot_image(path, root / f"{name}.png")
            try:
                self.session.replace_entry_image(entry_id, original_image=image, raw_image=image, needs_review=True)
                self.drafts[entry_id] = request
                self.errors.pop(entry_id, None)
                self.pending_splits.pop(entry_id, None)
                self._versions[entry_id] = self._versions.get(entry_id, 0) + 1
                self._generation += 1
                self._persist(drafts_first=True)
            except Exception:
                self.session.store.replace_page_set(
                    entry_id, raw_image=_read(root / "raw.png"),
                    original_image=_read(root / "original.png"), current_image=_read(root / "current.png"),
                )
                for field in fields(CaptureEntry):
                    setattr(entry, field.name, getattr(backup, field.name))
                self.drafts, self.errors, self._versions = drafts, errors, versions
                self.pending_splits = splits
                self._generation = generation
                self._persist(drafts_first=True)
                raise
        self._edit_history.pop(entry_id, None)
        self._events.put(ControllerEvent("document", "Source replaced; geometry cleared, other settings pending", entry_id))

    @staticmethod
    def _without_source_geometry(request):
        return replace(request, perspective_points=None, dewarp_model=None,
                       dewarp_already_applied=False, deskew_angle_degrees=None,
                       deskew_method="none" if request.deskew_method == "manual" else request.deskew_method,
                       shadow_protected_region=None)

    def split_page(self, entry_id: str, ratio: float) -> str:
        """Split boundary-stage input in a worker; poll atomically replaces its row.

        The fraction is measured from the left, after perspective and before
        orientation/cleanup. Child sources have new IDs; downstream settings
        remain pending and coordinate-dependent overrides are cleared.
        """
        self._check_open()
        ratio = float(ratio)
        if not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError("Split ratio must be finite and strictly between zero and one")
        entry = self.entry(entry_id)
        request = self.recipe(entry_id)
        snapshot = _Snapshot(entry_id, entry.revision, self._versions.get(entry_id, 0),
                             entry.original_path, entry.current_path, request,
                             tuple(self.stage_source_identity(entry_id)))
        store = self.session.store
        raw_path = entry.raw_path

        def worker(job, progress):
            root = Path(job.directory.name)
            source = root / "source.png"
            store.snapshot_image(snapshot.source_path, source)
            raw_backup, current_backup = root / "raw.png", root / "current.png"
            store.snapshot_image(raw_path, raw_backup)
            store.snapshot_image(snapshot.current_path, current_backup)
            before = stage_preview_requests(request, "spread").input
            before = replace(before, cancel_cb=job.cancel.is_set, stage_cache=self.processing_cache)
            image = process_document_page(_read(source), before).image
            if image.shape[1] < 2:
                raise ValueError("Page must have at least two columns to split")
            column = max(1, min(image.shape[1] - 1, round(image.shape[1] * ratio)))
            left, right = root / "left.png", root / "right.png"
            _write(left, image[:, :column].copy())
            _write(right, image[:, column:].copy())
            progress("Split prepared; awaiting document commit")
            return _Split(snapshot, left, right, self._without_source_geometry(request),
                          raw_backup, source, current_backup)

        return self._submit("split", worker, snapshots=(snapshot,))

    def _publish_split(self, split: _Split) -> tuple[str, ...]:
        if not self._fresh(split.snapshot):
            return ()
        source = self.entry(split.snapshot.entry_id)
        original_order = self.session.entries[:]
        original_selection = self.selected_ids[:]
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        splits = self.pending_splits.copy()
        try:
            left = CaptureEntry.from_image(name=f"{source.name} [L]", image=_read(split.left), store=self.session.store)
            right = CaptureEntry.from_image(name=f"{source.name} [R]", image=_read(split.right), store=self.session.store)
            for child in (left, right):
                child.crop_state = "applied"
                self.drafts[child.entry_id] = ProcessingRecipe.from_request(split.request).to_request()
                self._versions[child.entry_id] = 1
            if not self.session.insert_entry_after(source.entry_id, left):
                raise RuntimeError("Split source disappeared")
            if not self.session.insert_entry_after(left.entry_id, right):
                raise RuntimeError("Cannot insert second split page")
            self.session.remove_entry(source.entry_id)
            self.drafts.pop(source.entry_id, None)
            self.errors.pop(source.entry_id, None)
            self.pending_splits.pop(source.entry_id, None)
            if source.entry_id in self.selected_ids:
                index = self.selected_ids.index(source.entry_id)
                self.selected_ids[index:index + 1] = [left.entry_id, right.entry_id]
            # Write drafts before the manifest: no draft-write failure can prune
            # the original source. Assets are removed only after manifest commit.
            self._persist(drafts_first=True)
            self._edit_history.pop(source.entry_id, None)
            self._generation += 1
            return left.entry_id, right.entry_id
        except Exception:
            if not source.original_path.exists():
                source.paths = self.session.store.add_page(source.entry_id, _read(split.raw_backup),
                                                           _read(split.original_backup))
                source.paths = self.session.store.replace_page_set(
                    source.entry_id, current_image=_read(split.current_backup),
                )
            self.session.entries[:] = original_order
            self.selected_ids = original_selection
            self.drafts, self.errors, self._versions = drafts, errors, versions
            self.pending_splits = splits
            self._persist(drafts_first=True)
            raise

    def delete_pages(self, identities: Iterable[str]) -> int:
        self._check_open()
        chosen = self._ids(identities)
        for identity in chosen:
            self.session.remove_entry(identity)
            self.drafts.pop(identity, None)
            self.errors.pop(identity, None)
            self.pending_splits.pop(identity, None)
            self.legacy_recovery.pop(identity, None)
            self._versions[identity] = self._versions.get(identity, 0) + 1
        self._generation += 1
        self._persist()
        for identity in chosen:
            self._edit_history.pop(identity, None)
        self._events.put(ControllerEvent("document", f"Deleted {len(chosen)} page(s)", chosen))
        return len(chosen)

    def reorder(self, identities: Iterable[str], target: str, after: bool = False) -> bool:
        self._check_open()
        chosen = self._ids(identities)
        self.entry(target)
        moved = self.session.reorder_entries(chosen, target, place_after=after)
        if moved:
            self._generation += 1
            self._persist()
            self._events.put(ControllerEvent("document", "Page order changed", chosen))
        return moved

    def _submit(self, kind: str, worker: Callable, *, snapshots=(), output=None) -> str:
        identity = uuid4().hex
        job = _Job(
            kind, threading.Event(),
            tempfile.TemporaryDirectory(prefix="j-", dir=self.state_dir / "jobs"),
            tuple(snapshots), self._generation, output=output,
        )
        self._jobs[identity] = job

        def progress(message, result=None):
            self._events.put(ControllerEvent("progress", str(message), result, identity))

        def completed(future):
            try:
                self._events.put(_Done(identity, future.result()))
            except BaseException as exc:
                self._events.put(_Done(identity, error=exc))

        self._events.put(ControllerEvent("started", f"{kind.capitalize()} started", job_id=identity))
        try:
            job.future = self._executor.submit(worker, job, progress)
            job.future.add_done_callback(completed)
        except BaseException:
            self._jobs.pop(identity)
            job.directory.cleanup()
            raise
        return identity

    def import_paths(self, paths: Iterable[Path], pdf_dpi: int = 300,
                     split_spreads: bool = False) -> str:
        self._check_open()
        if int(pdf_dpi) <= 0:
            raise ValueError("PDF import DPI must be positive")
        sources = tuple(Path(path) for path in paths)
        if not sources:
            raise ValueError("No import paths")

        def worker(job, progress):
            expanded = []
            for path in sources:
                expanded.extend(list_supported_in_folder(path) if path.is_dir() else [path])
            if not expanded:
                raise ValueError("No supported images or PDFs in import sources")
            options = PipelineOptions(
                detect_document=True, detect_proposal_only=not split_spreads,
                two_page_mode=split_spreads, rectify_split_pages=False,
                detector_backends=(DETECTOR_BACKEND_OPENCV_HOUGH,),
            )
            imported = []
            root = Path(job.directory.name)
            for name, image in iter_input_items(expanded, pdf_dpi=int(pdf_dpi), cancel_cb=job.cancel.is_set):
                if job.cancel.is_set():
                    raise RuntimeError("Import cancelled")
                pages = process_loaded_items([(name, image)], options=options, cancel_cb=job.cancel.is_set)
                for page in pages:
                    number = len(imported)
                    raw_path, original_path = root / f"{number}-raw.png", root / f"{number}-original.png"
                    _write(raw_path, page.raw)
                    _write(original_path, page.warped if split_spreads else page.raw)
                    contour = page.contour if not split_spreads else None
                    imported.append(_Imported(
                        page.name, raw_path, original_path, contour,
                        page.backend if contour is not None else None,
                        "proposed" if contour is not None else ("applied" if split_spreads else "none"),
                        page.needs_review, page.review_reasons,
                    ))
                progress(f"Loaded {name}", len(imported))
            return imported

        return self._submit("import", worker)

    def process_pages(self, identities: Iterable[str] | None = None,
                      automatic: bool = False) -> str:
        self._check_open()
        chosen = self._ids(self.selected_ids if identities is None else identities)
        if not chosen:
            raise ValueError("No pages selected for processing")
        if set(chosen).intersection(self.pending_splits):
            raise ValueError("Recovered split position awaits split_page or explicit discard_drafts")
        snapshots = []
        for identity in chosen:
            entry = self.entry(identity)
            request = self.recipe(identity)
            if automatic and entry.committed_processing is None and identity not in self.drafts:
                request = replace(request, orientation_method="auto", deskew_method="hybrid",
                                  dewarp_method="auto", shadow_method="auto")
                if entry.detected_contour is not None and not entry.needs_review:
                    request.perspective_points = tuple(map(tuple, entry.detected_contour.tolist()))
            self._set_stage_recipe(identity, request, record_history=False)
            snapshots.append(_Snapshot(identity, entry.revision, self._versions[identity],
                                       entry.original_path, entry.current_path, self.recipe(identity),
                                       tuple(self.stage_source_identity(identity))))
        store = self.session.store

        def worker(job, progress):
            root = Path(job.directory.name)
            processed = []
            for number, snapshot in enumerate(job.snapshots):
                if job.cancel.is_set():
                    raise RuntimeError("Processing cancelled")
                source, previous = root / f"{number}-source.png", root / f"{number}-previous.png"
                store.snapshot_image(snapshot.source_path, source)
                store.snapshot_image(snapshot.current_path, previous)
                request = replace(snapshot.request, cancel_cb=job.cancel.is_set,
                                  stage_cache=self.processing_cache, source_fingerprint=None)
                result = process_document_page(_read(source), request)
                committed = CommittedPageProcessing.from_result(request, result.diagnostics, result.image)
                result_path = root / f"{number}-result.png"
                _write(result_path, result.image)
                processed.append(_Processed(snapshot, previous, result_path, committed))
                progress(f"Processed {number + 1}/{len(job.snapshots)} page(s)", snapshot.entry_id)
            return processed

        return self._submit("process", worker, snapshots=snapshots)

    def _fresh(self, snapshot: _Snapshot) -> bool:
        index = self.workspace.index_for_id(snapshot.entry_id)
        return index is not None and self.session.entries[index].revision == snapshot.revision and (
            self._versions.get(snapshot.entry_id, 0) == snapshot.version
        ) and tuple(self.stage_source_identity(snapshot.entry_id)) == snapshot.source_identity

    def _publish_processed(self, processed: list[_Processed]) -> tuple[str, ...]:
        fresh = [page for page in processed if self._fresh(page.snapshot)]
        backups, applied = {}, []
        previous_drafts, previous_errors = self.drafts.copy(), self.errors.copy()
        try:
            # Validate all results before publishing any page in this batch.
            images = {page.snapshot.entry_id: _read(page.result_path) for page in fresh}
            for page in fresh:
                identity = page.snapshot.entry_id
                if CommittedPageProcessing.fingerprint_image(images[identity]) != page.committed.current_fingerprint:
                    raise RuntimeError("Staged processing pixels do not match their committed recipe")
                entry = self.entry(identity)
                backups[identity] = replace(entry)
                entry.current_image = images[identity]
                applied.append(page)
                entry.committed_processing = page.committed
                request = page.committed.recipe.to_request()
                if request.perspective_points is not None:
                    entry.detected_contour = np.asarray(request.perspective_points, dtype=np.float32)
                    entry.detected_backend = entry.detected_backend or "recipe"
                    entry.crop_state, entry.needs_review, entry.review_reasons = "applied", False, ()
                elif backup_request := backups[identity].committed_processing:
                    if backup_request.recipe.to_request().perspective_points is not None:
                        entry.detected_contour = entry.detected_backend = None
                        entry.crop_state = "none"
                entry.dewarp_control_points = request.dewarp_model.control_points if request.dewarp_model else None
                entry.dewarp_control_curves = request.dewarp_model.control_curves if request.dewarp_model else None
                self.drafts.pop(identity, None)
                self.errors.pop(identity, None)
            if fresh:
                self._generation += 1
                self._persist()
            return tuple(page.snapshot.entry_id for page in fresh)
        except Exception:
            self.drafts, self.errors = previous_drafts, previous_errors
            for page in reversed(applied):
                entry, backup = self.entry(page.snapshot.entry_id), backups[page.snapshot.entry_id]
                entry.current_image = _read(page.previous_path)
                for field in fields(CaptureEntry):
                    setattr(entry, field.name, getattr(backup, field.name))
            self._persist()
            raise

    def _publish_imported(self, imported: list[_Imported]) -> tuple[str, ...]:
        added = []
        try:
            for page in imported:
                entry = self.session.add_image_with_contour(
                    name=page.name, raw_image=_read(page.raw_path), warped_image=_read(page.original_path),
                    contour=page.contour, backend=page.backend, crop_state=page.crop_state,
                    needs_review=page.needs_review, review_reasons=page.review_reasons,
                )
                added.append(entry.entry_id)
            self._generation += 1
            self._persist()
            return tuple(added)
        except Exception:
            for identity in added:
                self.session.remove_entry(identity)
            self._persist()
            raise

    def export_pdf(self, path: Path, dpi: int = 300) -> str:
        self._check_open()
        if not self.can_export:
            raise ValueError("Cannot export an empty document or pending/failed/busy page changes")
        if int(dpi) <= 0:
            raise ValueError("PDF export DPI must be positive")
        output = _canonical_export_target(Path(path).with_suffix(".pdf"), description="PDF output path")
        snapshots = []
        for entry in self.session.entries:
            request = self.recipe(entry.entry_id)
            if request.page_layout != "none" and request.page_dpi != int(dpi):
                raise ValueError("Rendered layout DPI differs from export DPI; reprocess layout first")
            snapshots.append(_Snapshot(entry.entry_id, entry.revision, self._versions.get(entry.entry_id, 0),
                                       entry.original_path, entry.current_path, request,
                                       tuple(self.stage_source_identity(entry.entry_id))))
        store = self.session.store

        def worker(job, progress):
            output.parent.mkdir(parents=True, exist_ok=True)
            guard = _pdf_export_lock(output)
            guard.__enter__()
            job.export_lock = guard
            job.staged_output = output.with_name(f".{output.stem}.controller-{uuid4().hex}.pdf")
            images = []
            for number, snapshot in enumerate(job.snapshots):
                if job.cancel.is_set():
                    raise RuntimeError("Export cancelled")
                snapshot_path = Path(job.directory.name) / f"{number}.png"
                store.snapshot_image(snapshot.current_path, snapshot_path)
                images.append(snapshot_path)
            progress("Building PDF from durable current images")
            export_image_paths_as_pdf(images, out_pdf=job.staged_output, dpi=int(dpi), cancel_cb=job.cancel.is_set)
            return output

        return self._submit("export", worker, snapshots=snapshots, output=output)

    def export_images(self, path: Path) -> str:
        """Export durable current pages as PNGs, preserving unrelated target files."""
        self._check_open()
        if not self.can_export:
            raise ValueError("Cannot export an empty document or pending/failed/busy page changes")
        output = _canonical_export_target(Path(path), description="Images output path")
        snapshots = tuple(
            _Snapshot(entry.entry_id, entry.revision, self._versions.get(entry.entry_id, 0),
                      entry.original_path, entry.current_path, self.recipe(entry.entry_id),
                      tuple(self.stage_source_identity(entry.entry_id)))
            for entry in self.session.entries
        )
        store = self.session.store

        def worker(job, progress):
            output.parent.mkdir(parents=True, exist_ok=True)
            guard = _directory_export_lock(output)
            guard.__enter__()
            job.export_lock = guard
            names = tuple(f"page_{number:05d}.png" for number in range(1, len(snapshots) + 1))
            _target, job.staged_output = _new_staged_directory(output, desired_names=names)
            images = []
            for number, snapshot in enumerate(snapshots):
                if job.cancel.is_set():
                    raise RuntimeError("Export cancelled")
                snapshot_path = Path(job.directory.name) / f"{number}.png"
                store.snapshot_image(snapshot.current_path, snapshot_path)
                images.append(snapshot_path)
            progress("Exporting durable current images")
            export_image_paths_as_files(images, output_dir=job.staged_output, ext="png", base_name="page",
                                       cancel_cb=job.cancel.is_set)
            return output

        return self._submit("export_images", worker, snapshots=snapshots, output=output)

    def cancel_job(self, job_id: str | None = None):
        self._check_open()
        jobs = self._jobs.values() if job_id is None else (self._jobs[job_id],)
        for job in jobs:
            job.cancel.set()
            if job.future is not None:
                job.future.cancel()

    def cancel(self):
        self.cancel_job()

    def _cleanup_job(self, job: _Job):
        try:
            if job.staged_output is not None:
                # Only clean the generated sibling, never the requested destination.
                if job.staged_output.parent != job.output.parent or job.staged_output == job.output:
                    raise RuntimeError("Unsafe export staging cleanup path")
                _cleanup_path_best_effort(job.staged_output)
                _output_export_lock_path(job.staged_output).unlink(missing_ok=True)
        finally:
            try:
                if job.export_lock is not None:
                    job.export_lock.__exit__(None, None, None)
            finally:
                job.directory.cleanup()

    def poll(self) -> list[ControllerEvent]:
        self._check_owner()
        events = []
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            if isinstance(event, ControllerEvent):
                events.append(event)
                continue
            job = self._jobs.pop(event.job_id, None)
            if job is None:
                continue
            try:
                cancelled = job.cancel.is_set() or self._closing
                if cancelled or event.error is not None:
                    message = "Job cancelled; pending edits retained" if cancelled else str(event.error)
                    for snapshot in job.snapshots if job.kind == "process" else ():
                        if self._fresh(snapshot):
                            self.errors[snapshot.entry_id] = message
                    self._persist()
                    events.append(ControllerEvent("cancelled" if cancelled else "error", message, job_id=event.job_id))
                elif job.kind == "process":
                    identities = self._publish_processed(event.result)
                    events.append(ControllerEvent("completed" if identities else "stale",
                                                  f"Published {len(identities)} page(s)", identities, event.job_id))
                elif job.kind == "import":
                    identities = self._publish_imported(event.result)
                    events.append(ControllerEvent("completed", f"Imported {len(identities)} page(s)", identities, event.job_id))
                elif job.kind == "split":
                    identities = self._publish_split(event.result)
                    events.append(ControllerEvent("completed" if identities else "stale",
                                                  f"Split published {len(identities)} page(s)", identities, event.job_id))
                elif job.kind in {"export", "export_images"}:
                    if job.generation != self._generation or self.drafts or self.errors or any(
                        not self._fresh(snapshot) for snapshot in job.snapshots
                    ):
                        events.append(ControllerEvent("stale", "Document changed; export was not published", job_id=event.job_id))
                    else:
                        if job.kind == "export":
                            os.replace(job.staged_output, job.output)
                        else:
                            _replace_directory_atomically(job.staged_output, job.output,
                                                          cancel_cb=job.cancel.is_set)
                        events.append(ControllerEvent("completed", "Document exported", job.output, event.job_id))
            except Exception as exc:
                for snapshot in job.snapshots if job.kind == "process" else ():
                    if self._fresh(snapshot):
                        self.errors[snapshot.entry_id] = str(exc)
                self._persist()
                events.append(ControllerEvent("error", str(exc), job_id=event.job_id))
            finally:
                self._cleanup_job(job)
        return events

    def close(self):
        """Cancel promptly; keep storage and its lock until workers actually stop."""
        self._check_owner()
        if self._closed:
            return
        self._closing = True
        jobs = tuple(self._jobs.values())
        try:
            for job in jobs:
                job.cancel.set()
                if job.future is not None:
                    job.future.cancel()
                if job.kind == "process":
                    for snapshot in job.snapshots:
                        if self._fresh(snapshot):
                            self.errors[snapshot.entry_id] = "Cancelled on close; pending edits retained"
            self._persist()
        finally:
            self._closed = True
            self._jobs.clear()
            self._executor.shutdown(wait=False, cancel_futures=True)

            def release_resources():
                try:
                    self._executor.shutdown(wait=True, cancel_futures=True)
                    for job in jobs:
                        self._cleanup_job(job)
                    self.session.close(preserve=True)
                finally:
                    self._lock.release()
                    self._released.set()

            if all(job.future is None or job.future.done() for job in jobs):
                release_resources()
            else:
                threading.Thread(target=release_resources, name="UniScan-close", daemon=True).start()

    def wait_closed(self, timeout: float | None = None) -> bool:
        """Optional lifecycle barrier for tests/hosts; close itself never waits."""
        return self._released.wait(timeout)
