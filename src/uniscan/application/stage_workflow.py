"""Pure request planning and status summaries for the page stage UI.

Boundary perspective can be replayed by the controller; spread splitting and
already baked crop/dewarp pixels cannot. Callers must supply the appropriate
source image for those views. These helpers never process pixels or commit a
recipe, and a request returned here retains its cache/source/cancellation context.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields, replace
from typing import Literal, NamedTuple, Protocol

from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import PageProcessingDiagnostics, PageProcessingRequest

StageStatus = Literal["not needed", "applied", "rejected", "edited", "off", "pending", "error"]


class RecipeSource(Protocol):
    def to_request(self) -> PageProcessingRequest: ...


@dataclass(frozen=True, slots=True)
class Stage:
    key: str
    label: str
    request_fields: tuple[str, ...]


STAGES = (
    Stage("boundary", "Page boundary", ("perspective_points", "full_source_confirmed")),
    Stage("spread", "Split spread", ()),
    Stage("orientation", "Orientation", ("orientation_method", "manual_rotation_degrees")),
    Stage(
        "dewarp",
        "Page dewarp",
        (
            "dewarp_method",
            "dewarp_model",
            "dewarp_already_applied",
            "uvdoc_cache_home",
            "auto_dewarp_uvdoc",
            "auto_dewarp_uvdoc_grid",
        ),
    ),
    Stage("deskew", "Deskew", ("deskew_method", "deskew_angle_degrees")),
    Stage(
        "lighting",
        "Lighting",
        (
            "shadow_method",
            "shadow_strength",
            "shadow_protected_region",
            "lighting_diagnostics",
        ),
    ),
    # Legacy correct_illumination belongs here: the controller applies it in cleanup.
    Stage("cleanup", "Cleanup", ("postprocess_name", "preprocess_settings")),
    Stage(
        "layout",
        "Page layout",
        (
            "page_layout",
            "page_dpi",
            "page_margin_mm",
            "horizontal_alignment",
            "vertical_alignment",
        ),
    ),
    Stage("result", "Result", ()),
)
STAGE_ORDER = tuple(stage.key for stage in STAGES)


def stage_definition(stage: str) -> Stage:
    """Return stage metadata, rejecting misspelled stage keys."""
    for definition in STAGES:
        if definition.key == stage:
            return definition
    raise ValueError(f"Unknown workflow stage: {stage!r}")


def _request(baseline: PageProcessingRequest | RecipeSource) -> PageProcessingRequest:
    request = baseline if isinstance(baseline, PageProcessingRequest) else baseline.to_request()
    if not isinstance(request, PageProcessingRequest):
        raise TypeError("Recipe must produce a PageProcessingRequest")
    return request


def stage_scoped_override(
    baseline: PageProcessingRequest | RecipeSource,
    stage: str,
    draft: PageProcessingRequest | Mapping[str, object],
) -> PageProcessingRequest:
    """Copy only this stage's draft settings onto the committed baseline.

    A whole UI draft request is safe: unrelated draft values are ignored. A
    mapping is strict: cross-stage or unavailable fields raise ValueError. The
    optional manual lighting fields are discovered from the request dataclass,
    so older contracts work without silently discarding unsupported edits.
    Mutable preprocessing settings are copied; image/cache/model context is
    retained by reference, as with dataclasses.replace.
    """
    definition = stage_definition(stage)
    request = _request(baseline)
    supported = {item.name for item in fields(request)}
    allowed = supported.intersection(definition.request_fields)
    if isinstance(draft, PageProcessingRequest):
        changes = {name: getattr(draft, name) for name in allowed}
    else:
        changes = dict(draft)
        invalid = changes.keys() - allowed
        if invalid:
            raise ValueError(f"Fields unavailable for {stage}: {', '.join(sorted(invalid))}")
    settings = changes.get("preprocess_settings")
    if settings is not None:
        changes["preprocess_settings"] = replace(settings)
    return replace(request, **changes)


def _disable(request: PageProcessingRequest, stage: str) -> PageProcessingRequest:
    changes: dict[str, object] = {
        "boundary": {"perspective_points": None},
        "spread": {},
        "orientation": {"orientation_method": "none", "manual_rotation_degrees": 0},
        "dewarp": {
            "dewarp_method": "none",
            "dewarp_model": None,
            "dewarp_already_applied": False,
            "auto_dewarp_uvdoc": False,
        },
        "deskew": {"deskew_method": "none", "deskew_angle_degrees": None},
        "lighting": {"shadow_method": "none", "lighting_diagnostics": False},
        "cleanup": {"postprocess_name": "None", "preprocess_settings": None},
        "layout": {"page_layout": "none"},
        "result": {},
    }[stage]
    if stage == "lighting":
        # Do not leave a manual mask active in an otherwise disabled preview.
        supported = {item.name for item in fields(request)}
        if "shadow_protected_region" in supported:
            changes["shadow_protected_region"] = None
    return replace(request, **changes)


def stage_preview_request(
    baseline: PageProcessingRequest | RecipeSource,
    stage: str,
    *,
    view: Literal["input", "output"] = "output",
) -> PageProcessingRequest:
    """Keep upstream stages; disable stages after (or including) the selection.

    Result input and output both mean the complete pipeline. Spread has no
    controller settings, so its input/output requests coincide. Crop/spread
    source selection remains the caller's responsibility; disabling a request
    cannot undo transformations already baked into the source image.
    """
    stage_definition(stage)
    if view not in ("input", "output"):
        raise ValueError(f"Unknown stage preview view: {view!r}")
    request = replace(_request(baseline))
    cutoff = STAGE_ORDER.index(stage) + (view == "output" or stage == "result")
    for downstream in STAGE_ORDER[cutoff:]:
        request = _disable(request, downstream)
    if stage in {"dewarp", "lighting"}:
        # Both comparison panes use the frame of the editable curves/mask.
        request.manual_rotation_degrees = 0
    return request


class StagePreviewRequests(NamedTuple):
    input: PageProcessingRequest
    output: PageProcessingRequest


def stage_preview_requests(
    request: PageProcessingRequest | RecipeSource, stage_key: str
) -> StagePreviewRequests:
    """Return both requests for a before/after comparison."""
    request = _request(request)
    return StagePreviewRequests(
        stage_preview_request(request, stage_key, view="input"),
        stage_preview_request(request, stage_key, view="output"),
    )


@dataclass(frozen=True, slots=True)
class StageSummary:
    key: str
    label: str
    status: StageStatus
    reason: str | None = None

    @property
    def detail(self) -> str:
        return self.reason or ""


def override_stage_request(
    base: PageProcessingRequest | RecipeSource,
    proposed: PageProcessingRequest | Mapping[str, object],
    stage_key: str,
) -> PageProcessingRequest:
    """Apply only the selected stage from proposed onto the committed base."""
    return stage_scoped_override(base, stage_key, proposed)


def _get(value: object, key: str, default=None):
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def stage_status(
    stage_key: str,
    request: PageProcessingRequest | RecipeSource,
    diagnostics: PageProcessingDiagnostics | Mapping[str, object] | None = None,
    *,
    crop_state: str = "none",
    pending: bool = False,
    error: str | None = None,
) -> StageSummary:
    """Return one status with a human label and diagnostic detail.

    Pending marks an uncommitted edit/recompute and takes precedence over old
    evidence. Error takes precedence over pending. Boundary and spread edits
    are owned by the caller; absent spread evidence means not needed.
    """
    definition = stage_definition(stage_key)
    if error is not None:
        return StageSummary(stage_key, definition.label, "error", error)
    if pending:
        return StageSummary(stage_key, definition.label, "pending")
    if stage_key == "spread" and diagnostics is not None:
        evidence = _get(diagnostics, "spread")
        if evidence is not None:
            reason = _get(evidence, "reason")
            return StageSummary(
                stage_key,
                definition.label,
                _diagnostic_status(_get(evidence, "applied", False), reason),
                reason,
            )
    return summarize_stage_statuses(request, diagnostics, crop_state=crop_state)[
        STAGE_ORDER.index(stage_key)
    ]


_NOT_NEEDED_REASONS = frozenset(
    {
        "already_upright",
        "no_shadow_detected",
        "curvature_below_threshold",
        "angle_below_threshold",
        "no_foreground",
        "no_candidates",
        "no_speckles",
    }
)


def _diagnostic_status(applied: bool, reason: str | None) -> StageStatus:
    if applied:
        return "applied"
    if reason == "disabled":
        return "off"
    if reason in _NOT_NEEDED_REASONS:
        return "not needed"
    if reason and any(token in reason for token in ("unavailable", "error", "failed")):
        return "error"
    return "rejected"


def _cleanup_enabled(request: PageProcessingRequest) -> bool:
    if request.postprocess_name != "None":
        return True
    settings = request.preprocess_settings
    if settings is None:
        return False
    defaults = PreprocessSettings()
    # Parameters of disabled threshold/despeckle operations do not enable cleanup.
    return any(
        (
            settings.contrast != defaults.contrast,
            settings.brightness != 0,
            settings.denoise != 0,
            settings.correct_illumination,
            settings.apply_threshold,
            settings.binarization_method != "none",
            settings.despeckle_strength != "none",
        )
    )


def summarize_stage_statuses(
    baseline: PageProcessingRequest | RecipeSource,
    diagnostics: PageProcessingDiagnostics | Mapping[str, object] | None = None,
    *,
    crop_state: str = "none",
    spread_state: StageStatus = "not needed",
    edited_stages: Iterable[str] = (),
    errors: Mapping[str, str] | None = None,
    result_ready: bool | None = None,
) -> tuple[StageSummary, ...]:
    """Summarize current evidence without treating configuration as success.

    Diagnostics must correspond to the baseline and source, not a truncated
    preview or stale recipe. Explicit errors override edited state; edits
    override committed diagnostics. Missing evidence for enabled stages is
    pending. Proposed boundaries are pending, applied crops are applied, and
    missing boundaries require review. Spread state is supplied by its owner.
    Result readiness can be supplied explicitly, otherwise diagnostics imply a
    completed result. Partial failures of automatic candidates do not override
    an ultimately applied correction.
    """
    request = _request(baseline)
    if crop_state not in ("none", "proposed", "applied"):
        raise ValueError(f"Unknown crop state: {crop_state!r}")
    if spread_state not in (
        "not needed",
        "applied",
        "rejected",
        "edited",
        "off",
        "pending",
        "error",
    ):
        raise ValueError(f"Unknown spread state: {spread_state!r}")
    edited = frozenset(edited_stages)
    errors = errors or {}
    for key in edited | errors.keys():
        stage_definition(key)
    enabled = {
        "orientation": request.orientation_method != "none"
        or bool(request.manual_rotation_degrees),
        "dewarp": request.dewarp_method != "none" or request.dewarp_already_applied,
        "deskew": request.deskew_method != "none" or request.deskew_angle_degrees is not None,
        "lighting": request.shadow_method != "none",
        "cleanup": _cleanup_enabled(request),
        "layout": request.page_layout != "none",
    }
    summaries = []
    for definition in STAGES:
        stage = definition.key
        reason = None
        if stage in errors:
            status, reason = "error", errors[stage]
        elif stage in edited:
            status = "edited"
        elif stage == "boundary":
            if request.full_source_confirmed and request.perspective_points is None:
                status, reason = "not needed", "full_source_confirmed"
            elif crop_state == "applied":
                status = "applied"
            else:
                status = "pending"
                reason = "crop_proposed" if crop_state == "proposed" else "crop_missing"
        elif stage == "spread":
            status = spread_state
        elif stage == "result":
            ready = diagnostics is not None if result_ready is None else result_ready
            status = "applied" if ready else "pending"
        elif not enabled[stage]:
            status = "off"
        elif diagnostics is None:
            status = "pending"
        elif stage == "deskew":
            reason = _get(diagnostics, "deskew_reason")
            angle = _get(diagnostics, "deskew_angle_degrees")
            evidence = _get(diagnostics, "deskew")
            if evidence is not None:
                reason = _get(evidence, "reason", reason)
                angle = _get(evidence, "angle_degrees", angle)
            if angle is None:
                status = "pending"
            else:
                status = _diagnostic_status(abs(angle) >= 0.05, reason)
            if angle == 0 and reason in (
                "user_override",
                "hough_selected",
                "estimated",
            ):
                status = "not needed"
        elif stage == "cleanup":
            # Despeckle diagnostics alone cannot describe contrast/binarization.
            status = (
                "applied" if "cleanup" in _get(diagnostics, "stage_durations_ms", {}) else "pending"
            )
            if request.preprocess_settings is not None and (
                request.preprocess_settings.despeckle_strength != "none"
            ):
                reason = _get(_get(diagnostics, "despeckle"), "reason")
        else:
            evidence = _get(diagnostics, "shadow" if stage == "lighting" else stage)
            if evidence is None and stage == "lighting":
                evidence = _get(diagnostics, "lighting")
            reason = _get(evidence, "reason")
            status = (
                _diagnostic_status(_get(evidence, "applied", False), reason)
                if evidence is not None
                else "pending"
            )
        summaries.append(StageSummary(stage, definition.label, status, reason))
    return tuple(summaries)
