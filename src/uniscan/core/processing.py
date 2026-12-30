"""One GUI-independent controller for every post-detection document stage."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .book_review import (
    LIMITED_CLEANUP_REASON,
    POSSIBLE_CONTENT_LOSS_REASON,
    PROTECTED_CONTENT_REASON,
    book_review_reasons,
)
from .book_rules import table_grid
from .clean_text import clean_text
from .cleanup import (
    DESPECKLE_CHOICES,
    BINARIZATION_NONE,
    DESPECKLE_NONE,
    DespeckleDiagnostics,
    LightingDiagnostics,
    analyze_lighting,
)
from .dewarp import (
    DEWARP_METHOD_CHOICES,
    DEWARP_METHOD_DOCSCANNER,
    DEWARP_METHOD_NONE,
    DewarpDiagnostics,
    DewarpModel,
    dewarp_backward_map,
    dewarp_document,
    dewarp_document_with_map,
)
from .photo_recipe import PhotoInput
from .geometry import (
    BackwardMap,
    compose_backward_maps,
    fill_padding,
    perspective_backward_map,
    render_backward_map,
    right_angle_backward_map,
    rotate_points_right_angle,
    rotation_backward_map,
)
from .lighting import (
    SHADOW_METHOD_CHOICES,
    SHADOW_METHOD_NONE,
    DocShadowGain,
    ShadowDiagnostics,
    remove_document_shadows,
    normalize_shadow_options,
)
from .layout import (
    PAGE_LAYOUT_CHOICES,
    PAGE_LAYOUT_NONE,
    PageLayoutDiagnostics,
    layout_document_page,
)
from .layout import ContentBox
from .orientation import (
    ORIENTATION_METHOD_CHOICES,
    ORIENTATION_METHOD_NONE,
    OrientationDiagnostics,
    orient_document,
    rotate_right_angle,
    validate_manual_rotation,
)
from .postprocess import POSTPROCESSING_OPTIONS, grayscale
from .preprocess import (
    DESKEW_METHOD_CHOICES,
    DESKEW_METHOD_NONE,
    PreprocessSettings,
    SkewEstimate,
    apply_enhancements_with_diagnostics,
    deskew_document_with_diagnostics,
)
from uniscan.storage.stage_cache import ProcessingStageCache

CancelCb = Callable[[], bool]
PROCESSING_ALGORITHM_VERSION = 9
_BASE_DEWARP_DOCUMENT = dewarp_document


@dataclass(slots=True)
class PageProcessingRequest:
    """All settings required to reproduce a processed page."""

    orientation_method: str = ORIENTATION_METHOD_NONE
    manual_rotation_degrees: int = field(default=0, kw_only=True)
    perspective_points: tuple[tuple[float, float], ...] | None = None
    # Unlike a missing detection, an explicit choice of the full frame resolves review.
    full_source_confirmed: bool = field(default=False, kw_only=True)
    deskew_method: str = DESKEW_METHOD_NONE
    deskew_angle_degrees: float | None = None
    dewarp_method: str = DEWARP_METHOD_NONE
    dewarp_model: DewarpModel | None = None
    dewarp_already_applied: bool = False
    uvdoc_cache_home: Path | None = None
    auto_dewarp_uvdoc: bool = False
    auto_dewarp_uvdoc_grid: bool = True
    shadow_method: str = SHADOW_METHOD_NONE
    postprocess_name: str = "None"
    preprocess_settings: PreprocessSettings | None = None
    page_layout: str = PAGE_LAYOUT_NONE
    page_dpi: int = 300
    page_margin_mm: float = 10.0
    book_profile: tuple[float, float] | None = field(default=None, kw_only=True)
    photo_disabled: tuple[str, ...] = field(default=(), kw_only=True)
    photo_input: PhotoInput | None = field(default=None, kw_only=True, repr=False, compare=False)
    horizontal_alignment: str = "center"
    vertical_alignment: str = "center"
    lighting_diagnostics: bool = False
    stage_cache: ProcessingStageCache | None = field(default=None, repr=False)
    source_fingerprint: str | None = None
    recipe_migration_reason: str | None = None
    geometry_source: np.ndarray | None = field(default=None, repr=False)
    upstream_backward_map: BackwardMap | None = field(default=None, repr=False)
    upstream_pixels_resampled: bool = False
    cancel_cb: CancelCb | None = field(default=None, repr=False)
    docshadow_gain: DocShadowGain | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    shadow_strength: float = field(default=1.0, kw_only=True)
    shadow_protected_region: tuple[float, float, float, float] | None = field(
        default=None, kw_only=True
    )


@dataclass(slots=True, frozen=True)
class PageProcessingDiagnostics:
    orientation: OrientationDiagnostics
    deskew_method: str
    deskew_angle_degrees: float
    deskew_selected_method: str
    deskew_confidence: float
    deskew_line_count: int
    deskew_reason: str
    dewarp: DewarpDiagnostics
    shadow: ShadowDiagnostics
    despeckle: DespeckleDiagnostics
    layout: PageLayoutDiagnostics
    lighting: LightingDiagnostics | None
    stage_durations_ms: dict[str, float]
    geometry_resample_count: int = 0
    recipe_migration_reason: str | None = None
    cache_hits: tuple[str, ...] = ()
    book_warnings: tuple[str, ...] = ()
    table_aligned: bool = False


@dataclass(slots=True, frozen=True)
class PageProcessingResult:
    image: np.ndarray
    diagnostics: PageProcessingDiagnostics


def _cancelled(request: PageProcessingRequest) -> None:
    if request.cancel_cb is not None and request.cancel_cb():
        raise RuntimeError("Cancelled by user.")


def _uses_unidentified_uvdoc(request: PageProcessingRequest) -> bool:
    """Whether PaddleOCR UVDoc may run without a stable model identity."""
    if request.dewarp_already_applied:
        # The already-warped pixels are the controller input and therefore part
        # of the source fingerprint.
        return False
    # The bundled ONNX UVDoc has an exact content identity in its cache key.
    # PaddleOCR manages its own downloaded weights, so its branch remains
    # conservatively non-cacheable until that adapter exposes an identity.
    return request.dewarp_method == "paddleocr_uvdoc" or (
        request.dewarp_method == "auto" and request.auto_dewarp_uvdoc
    )


def _timed(stage: str, durations: dict[str, float], operation):
    started = time.perf_counter()
    result = operation()
    durations[stage] = round((time.perf_counter() - started) * 1000.0, 3)
    return result


def _run_stage(
    *,
    stage: str,
    image: np.ndarray,
    upstream_key: str,
    options: dict[str, object],
    operation,
    encode_diagnostics,
    decode_diagnostics,
    cacheable: bool,
    request: PageProcessingRequest,
    durations: dict[str, float],
    cache_hits: list[str],
):
    _cancelled(request)
    cache = request.stage_cache
    key = (
        cache.stage_key(
            upstream_key,
            stage,
            {"version": PROCESSING_ALGORITHM_VERSION, **options},
        )
        if cache is not None
        else upstream_key
    )
    started = time.perf_counter()
    if cache is not None and cacheable:
        cached = cache.get(key)
        _cancelled(request)
        if cached is not None:
            cached_image, metadata = cached
            try:
                diagnostics = decode_diagnostics(metadata)
            except (KeyError, OverflowError, TypeError, ValueError):
                # The generic cache can validate its envelope, but only this
                # stage knows the semantic shape of its diagnostics. Treat a
                # stale or malformed payload as a miss and repair it below.
                cache.reject_hit(key)
            else:
                durations[stage] = round((time.perf_counter() - started) * 1000.0, 3)
                cache_hits.append(stage)
                _cancelled(request)
                return cached_image, diagnostics, key

    output, diagnostics = operation()
    durations[stage] = round((time.perf_counter() - started) * 1000.0, 3)
    _cancelled(request)
    if cache is not None and cacheable:
        cache.put(key, output, encode_diagnostics(diagnostics))
        _cancelled(request)
    return output, diagnostics, key


def _strict_bool(value: object, *, field_name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"Invalid cached {field_name}.")
    return value


def _strict_int(value: object, *, field_name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid cached {field_name}.")
    return value


def _finite_float(
    value: object,
    *,
    field_name: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid cached {field_name}.")
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise ValueError(f"Invalid cached {field_name}.") from exc
    if (
        not math.isfinite(normalized)
        or (minimum is not None and normalized < minimum)
        or (maximum is not None and normalized > maximum)
    ):
        raise ValueError(f"Invalid cached {field_name}.")
    return normalized


def _optional_reason(value: object, *, field_name: str) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValueError(f"Invalid cached {field_name}.")
    return value


def _orientation_from_dict(payload: dict[str, object]) -> OrientationDiagnostics:
    diagnostics = OrientationDiagnostics(**payload)
    if diagnostics.method not in ORIENTATION_METHOD_CHOICES:
        raise ValueError("Invalid cached orientation method.")
    _strict_bool(diagnostics.applied, field_name="orientation applied flag")
    if type(diagnostics.angle_degrees) is not int or diagnostics.angle_degrees not in {
        0,
        90,
        180,
        270,
    }:
        raise ValueError("Invalid cached orientation angle.")
    _finite_float(
        diagnostics.confidence,
        field_name="orientation confidence",
        minimum=0.0,
        maximum=1.0,
    )
    _strict_int(diagnostics.line_count, field_name="orientation line count")
    _optional_reason(diagnostics.reason, field_name="orientation reason")
    return diagnostics


def _layout_from_dict(payload: dict[str, object]) -> PageLayoutDiagnostics:
    values = dict(payload)
    content_box = values.pop("content_box")
    if not isinstance(content_box, dict):
        raise ValueError("Invalid cached content box.")
    diagnostics = PageLayoutDiagnostics(
        content_box=ContentBox(**content_box),
        **values,
    )
    if diagnostics.method not in PAGE_LAYOUT_CHOICES:
        raise ValueError("Invalid cached layout method.")
    _strict_bool(diagnostics.applied, field_name="layout applied flag")
    for field_name in ("x", "y", "width", "height"):
        _strict_int(
            getattr(diagnostics.content_box, field_name), field_name=f"content box {field_name}"
        )
    _finite_float(
        diagnostics.content_confidence,
        field_name="content confidence",
        minimum=0.0,
        maximum=1.0,
    )
    _finite_float(diagnostics.scale, field_name="layout scale", minimum=0.0)
    _strict_int(diagnostics.target_width, field_name="layout target width")
    _strict_int(diagnostics.target_height, field_name="layout target height")
    _optional_reason(diagnostics.reason, field_name="layout reason")
    if diagnostics.sampling not in (
        "source",
        "area",
        "cubic",
        "nearest",
        "detail_upscale",
        "detail_reduce",
    ):
        raise ValueError("Invalid cached sampling mode.")
    if diagnostics.effective_dpi is not None:
        _strict_int(diagnostics.effective_dpi, field_name="effective DPI", minimum=1)
    return diagnostics


def _deskew_from_dict(payload: dict[str, object]) -> dict[str, object]:
    """Validate cached deskew diagnostics before they reach report assembly."""
    estimate = SkewEstimate(**payload)
    if estimate.method not in DESKEW_METHOD_CHOICES:
        raise ValueError("Invalid cached deskew method.")
    if (
        estimate.selected_method is not None
        and estimate.selected_method not in DESKEW_METHOD_CHOICES
    ):
        raise ValueError("Invalid cached selected deskew method.")
    _optional_reason(estimate.reason, field_name="deskew reason")
    _strict_int(estimate.line_count, field_name="deskew line count")
    angle = _finite_float(estimate.angle_degrees, field_name="deskew angle")
    confidence = _finite_float(
        estimate.confidence,
        field_name="deskew confidence",
        minimum=0.0,
        maximum=1.0,
    )
    return {
        **asdict(estimate),
        "angle_degrees": angle,
        "confidence": confidence,
    }


def _dewarp_from_dict(payload: dict[str, object]) -> DewarpDiagnostics:
    diagnostics = DewarpDiagnostics(**payload)
    if diagnostics.method not in DEWARP_METHOD_CHOICES:
        raise ValueError("Invalid cached dewarp method.")
    if diagnostics.selected_method not in DEWARP_METHOD_CHOICES:
        raise ValueError("Invalid cached selected dewarp method.")
    _strict_bool(diagnostics.applied, field_name="dewarp applied flag")
    _strict_int(diagnostics.line_count, field_name="dewarp line count")
    for field_name in (
        "max_displacement_px",
        "curvature_rms_px",
        "curvature_before_px",
        "curvature_after_px",
        "alignment_before",
        "alignment_after",
        "perspective_before",
        "perspective_after",
        "blank_border_before",
        "blank_border_after",
        "edge_ink_before",
        "edge_ink_after",
        "aspect_change",
        "duration_ms",
    ):
        _finite_float(getattr(diagnostics, field_name), field_name=f"dewarp {field_name}")
    _optional_reason(diagnostics.reason, field_name="dewarp reason")
    if diagnostics.binding_side not in (None, "left", "right"):
        raise ValueError("Invalid cached binding side.")
    return diagnostics


def _shadow_from_dict(payload: dict[str, object]) -> ShadowDiagnostics:
    diagnostics = ShadowDiagnostics(**payload)
    if diagnostics.method not in SHADOW_METHOD_CHOICES:
        raise ValueError("Invalid cached shadow method.")
    if diagnostics.selected_method not in SHADOW_METHOD_CHOICES:
        raise ValueError("Invalid cached selected shadow method.")
    _strict_bool(diagnostics.applied, field_name="shadow applied flag")
    for field_name in (
        "unevenness_before",
        "unevenness_after",
        "shadow_before",
        "shadow_after",
        "glare_after",
        "duration_ms",
    ):
        _finite_float(getattr(diagnostics, field_name), field_name=f"shadow {field_name}")
    _optional_reason(diagnostics.reason, field_name="shadow reason")
    return diagnostics


def _despeckle_from_dict(payload: dict[str, object]) -> DespeckleDiagnostics:
    diagnostics = DespeckleDiagnostics(**payload)
    if diagnostics.strength not in DESPECKLE_CHOICES:
        raise ValueError("Invalid cached despeckle strength.")
    _strict_bool(diagnostics.applied, field_name="despeckle applied flag")
    for field_name in (
        "candidate_components",
        "removed_components",
        "removed_pixels",
        "protected_components",
    ):
        _strict_int(getattr(diagnostics, field_name), field_name=f"despeckle {field_name}")
    _optional_reason(diagnostics.reason, field_name="despeckle reason")
    return diagnostics


def process_document_page(
    image: np.ndarray,
    request: PageProcessingRequest,
) -> PageProcessingResult:
    """Run orientation, dewarp, deskew, cleanup, and layout in the canonical order."""
    if image.size == 0:
        raise ValueError("Cannot process an empty page image.")
    if request.photo_disabled:
        _cancelled(request)
        if request.photo_input is None:
            raise ValueError("Photo adjustments require the original photograph")
        image = request.photo_input.render(request.photo_disabled, request.stage_cache)
    turn = validate_manual_rotation(request.manual_rotation_degrees)
    shadow_strength, shadow_protected_region = normalize_shadow_options(
        request.shadow_strength, request.shadow_protected_region
    )
    if request.dewarp_already_applied and request.dewarp_method == DEWARP_METHOD_NONE:
        raise ValueError("dewarp_already_applied is incompatible with dewarp_method='none'.")
    durations: dict[str, float] = {}
    cache_hits: list[str] = []
    cache = request.stage_cache
    cache_safe_after_dewarp = not _uses_unidentified_uvdoc(request)
    upstream_key = ""
    if cache is not None:
        fingerprint = None if request.photo_disabled else request.source_fingerprint
        upstream_key = fingerprint or cache.fingerprint_image(image)

    _cancelled(request)
    oriented, orientation, upstream_key = _run_stage(
        stage="orientation",
        image=image,
        upstream_key=upstream_key,
        options={"method": request.orientation_method},
        operation=lambda: orient_document(image, method=request.orientation_method),
        encode_diagnostics=asdict,
        decode_diagnostics=_orientation_from_dict,
        cacheable=request.orientation_method != ORIENTATION_METHOD_NONE,
        request=request,
        durations=durations,
        cache_hits=cache_hits,
    )
    _cancelled(request)
    authoritative_source = request.geometry_source if request.geometry_source is not None else image
    if authoritative_source.size == 0:
        raise ValueError("Geometry source cannot be empty.")
    upstream_active = request.upstream_backward_map is not None
    if request.upstream_backward_map is not None:
        if request.upstream_backward_map.output_size != (image.shape[1], image.shape[0]):
            raise ValueError("Upstream geometry map must match the controller input image.")
        geometry_map = request.upstream_backward_map
    else:
        # None denotes an unchanged coordinate system. Allocating a dense
        # identity grid for every disabled stage costs 8 bytes per pixel.
        geometry_map = None
    if orientation.angle_degrees:
        orientation_map = right_angle_backward_map(
            (image.shape[1], image.shape[0]),
            orientation.angle_degrees,
        )
        geometry_map = (
            orientation_map
            if geometry_map is None
            else compose_backward_maps(geometry_map, orientation_map)
        )
    geometry_preview = oriented
    perspective_active = request.perspective_points is not None
    if perspective_active:
        points = rotate_points_right_angle(
            np.asarray(request.perspective_points, dtype=np.float32).reshape(4, 2),
            source_size=(image.shape[1], image.shape[0]),
            angle_degrees=orientation.angle_degrees,
        )
        perspective_map = perspective_backward_map(oriented, points)
        geometry_map = (
            perspective_map
            if geometry_map is None
            else compose_backward_maps(geometry_map, perspective_map)
        )
        geometry_preview = render_backward_map(
            oriented,
            perspective_map,
            interpolation=cv2.INTER_LINEAR,
        )
        if cache is not None:
            upstream_key = cache.stage_key(
                upstream_key,
                "boundary",
                {
                    "version": PROCESSING_ALGORITHM_VERSION,
                    "points": points.tolist(),
                },
            )

    if request.dewarp_already_applied:
        dewarped = geometry_preview
        dewarp_map = None
        dewarp = DewarpDiagnostics(
            method=request.dewarp_method,
            applied=True,
            selected_method=request.dewarp_method,
            reason="applied_by_detection_backend",
        )
        durations["dewarp"] = 0.0
        if cache is not None:
            upstream_key = cache.stage_key(
                upstream_key,
                "dewarp",
                {"version": 1, "already_applied": True, "method": request.dewarp_method},
            )
    else:
        uvdoc_identity = None
        docscanner_identity = None
        if request.dewarp_method == "uvdoc" or (
            request.dewarp_method == "auto" and request.auto_dewarp_uvdoc_grid
        ):
            from .uvdoc import model_identity as uvdoc_model_identity

            uvdoc_identity = uvdoc_model_identity()
        if request.dewarp_method == "docscanner_l":
            from .docscanner import model_identity as docscanner_model_identity

            docscanner_identity = docscanner_model_identity()
        captured_dewarp_map: dict[str, BackwardMap | None] = {}

        hold_geometry = orientation.reason == "orientation_uncertain" and not turn

        def dewarp_stage():
            if hold_geometry and request.dewarp_method == "auto" and request.dewarp_model is None:
                return geometry_preview, DewarpDiagnostics(
                    method="auto", applied=False, reason="orientation_uncertain"
                )
            options = {
                "method": (
                    "textline"
                    if hold_geometry and request.dewarp_method == "auto"
                    else request.dewarp_method
                ),
                "uvdoc_cache_home": request.uvdoc_cache_home,
                "auto_use_uvdoc": request.auto_dewarp_uvdoc,
                "auto_use_uvdoc_grid": request.auto_dewarp_uvdoc_grid,
                "model": request.dewarp_model,
            }
            if dewarp_document is _BASE_DEWARP_DOCUMENT:
                output, diagnostics, backward_map = dewarp_document_with_map(
                    geometry_preview,
                    include_identity=False,
                    **options,
                )
                captured_dewarp_map["value"] = backward_map
                return output, diagnostics
            return dewarp_document(geometry_preview, **options)

        dewarped, dewarp, upstream_key = _run_stage(
            stage="dewarp",
            image=geometry_preview,
            upstream_key=upstream_key,
            options={
                "method": request.dewarp_method,
                "model": asdict(request.dewarp_model) if request.dewarp_model is not None else None,
                "axis_guides": 3,
                "auto_uvdoc": request.auto_dewarp_uvdoc,
                "auto_uvdoc_grid": request.auto_dewarp_uvdoc_grid,
                "hold_geometry": hold_geometry,
                "uvdoc_model_identity": uvdoc_identity,
                "docscanner_model_identity": docscanner_identity,
                "uvdoc_cache": (
                    str(request.uvdoc_cache_home) if request.uvdoc_cache_home is not None else None
                ),
            },
            operation=dewarp_stage,
            encode_diagnostics=asdict,
            decode_diagnostics=_dewarp_from_dict,
            cacheable=(request.dewarp_method != DEWARP_METHOD_NONE and cache_safe_after_dewarp),
            request=request,
            durations=durations,
            cache_hits=cache_hits,
        )
        dewarp_map = captured_dewarp_map.get("value")
        if (
            dewarp_map is None
            and dewarp.applied
            and cache is not None
            and request.dewarp_method != DEWARP_METHOD_NONE
            and cache_safe_after_dewarp
        ):
            cached_map = cache.get_backward_map(upstream_key)
            if cached_map is not None:
                dewarp_map = BackwardMap(*cached_map)
        if dewarp_map is None and dewarp.applied:
            dewarp_map = dewarp_backward_map(
                geometry_preview,
                method=request.dewarp_method,
                diagnostics=dewarp,
                model=request.dewarp_model,
            )
        if (
            dewarp_map is not None
            and cache is not None
            and "dewarp" not in cache_hits
            and request.dewarp_method != DEWARP_METHOD_NONE
            and cache_safe_after_dewarp
        ):
            cache.put_backward_map(
                upstream_key,
                dewarp_map.map_x,
                dewarp_map.map_y,
            )

    _cancelled(request)

    def deskew_stage():
        if (
            orientation.reason == "orientation_uncertain"
            and request.deskew_method == "hybrid"
            and not turn
        ):
            return dewarped, asdict(
                SkewEstimate(0.0, "hybrid", 0.0, reason="orientation_uncertain")
            )
        output, estimate = deskew_document_with_diagnostics(
            dewarped,
            method=request.deskew_method,
            manual_angle_degrees=request.deskew_angle_degrees,
        )
        return output, asdict(estimate)

    deskewed, deskew_payload, upstream_key = _run_stage(
        stage="deskew",
        image=dewarped,
        upstream_key=upstream_key,
        options={
            "method": request.deskew_method,
            "manual_angle_degrees": request.deskew_angle_degrees,
            "diagnostics_version": 4,
        },
        operation=deskew_stage,
        encode_diagnostics=lambda payload: payload,
        decode_diagnostics=_deskew_from_dict,
        cacheable=request.deskew_method != DESKEW_METHOD_NONE and cache_safe_after_dewarp,
        request=request,
        durations=durations,
        cache_hits=cache_hits,
    )
    deskew_angle = float(deskew_payload["angle_degrees"])
    ruled = None
    if (
        request.postprocess_name == "Book"
        and request.dewarp_method == "auto"
        and request.dewarp_model is None
        and request.deskew_method != "manual"
        and orientation.reason != "orientation_uncertain"
        and (not dewarp.applied or dewarp_map is not None)
    ):
        ruled = table_grid(deskewed)
        if cache is not None and ruled is not None:
            upstream_key = cache.stage_key(upstream_key, "book_table", {"version": 1})
    active_geometry_count = (
        int(upstream_active)
        + int(perspective_active)
        + int(dewarp.applied)
        + int(abs(deskew_angle) >= 0.05)
        + int(ruled is not None)
    )
    geometry_resample_count = active_geometry_count
    if active_geometry_count == 0:
        geometry_output = oriented
        geometry_resample_count = 0
    elif (
        active_geometry_count == 1
        and ruled is None
        and not (
            request.dewarp_model is not None
            and dewarp_map is not None
            and request.dewarp_method in ("auto", "uvdoc")
            and dewarp.applied
        )
    ):
        # Each individual implementation already performs exactly one sample.
        if perspective_active:
            geometry_output = geometry_preview
        elif dewarp.applied:
            geometry_output = dewarped
        else:
            geometry_output = deskewed
        geometry_resample_count = int(request.upstream_pixels_resampled) if upstream_active else 1
    elif dewarp_map is not None or not dewarp.applied or request.dewarp_already_applied:
        composed = geometry_map
        if dewarp_map is not None:
            composed = (
                dewarp_map if composed is None else compose_backward_maps(composed, dewarp_map)
            )
        if abs(deskew_angle) >= 0.05:
            deskew_map = rotation_backward_map((dewarped.shape[1], dewarped.shape[0]), deskew_angle)
            composed = (
                deskew_map if composed is None else compose_backward_maps(composed, deskew_map)
            )
        if ruled is not None:
            composed = ruled if composed is None else compose_backward_maps(composed, ruled)
        assert composed is not None
        if dewarp.selected_method == DEWARP_METHOD_DOCSCANNER:
            from .docscanner import sample_backward_map

            geometry_output = sample_backward_map(
                authoritative_source,
                composed.map_x,
                composed.map_y,
            )
            fill_padding(geometry_output, composed)
        else:
            geometry_output = render_backward_map(authoritative_source, composed)
        geometry_resample_count = 1
    else:
        # The optional PaddleOCR adapter currently returns pixels but no grid.
        # Keep it functional and report the honest chained count.
        geometry_output = deskewed

    _cancelled(request)
    shadow_model_identity = None
    if request.shadow_method in ("auto", "docshadow"):
        from .docshadow import model_identity as docshadow_model_identity

        try:
            shadow_model_identity = docshadow_model_identity()
        except OSError:
            # Automatic lighting remains a validated classical fallback when
            # the optional model asset has not been installed yet.
            shadow_model_identity = "docshadow:unavailable"
    shadow_options = {}
    if shadow_strength != 1.0 or shadow_protected_region is not None:
        shadow_options.update(strength=shadow_strength, protected_region=shadow_protected_region)
    if request.docshadow_gain is not None and request.shadow_method in ("auto", "docshadow"):
        shadow_options["docshadow_gain"] = request.docshadow_gain
    lit, shadow, upstream_key = _run_stage(
        stage="lighting",
        image=geometry_output,
        upstream_key=upstream_key,
        options={
            "method": request.shadow_method,
            "model_identity": shadow_model_identity,
            "strength": shadow_strength,
            "protected_region": shadow_protected_region,
        },
        operation=lambda: remove_document_shadows(
            geometry_output, method=request.shadow_method, **shadow_options
        ),
        encode_diagnostics=asdict,
        decode_diagnostics=_shadow_from_dict,
        cacheable=(request.shadow_method != SHADOW_METHOD_NONE and cache_safe_after_dewarp),
        request=request,
        durations=durations,
        cache_hits=cache_hits,
    )
    dewarped = lit

    _cancelled(request)
    if request.postprocess_name not in POSTPROCESSING_OPTIONS:
        raise ValueError(f"Unsupported postprocess mode: {request.postprocess_name}")
    postprocess = POSTPROCESSING_OPTIONS[request.postprocess_name]
    # A border strong enough to mislead rotation may run through a sideways
    # table. Keep the entire edge until the user resolves the geometry.
    preserve_edges = request.postprocess_name == "Book" and (
        (orientation.reason == "orientation_uncertain" and not turn)
        or deskew_payload.get("reason") == "background_edges"
    )

    def cleanup_stage():
        settings = request.preprocess_settings
        will_binarize = settings is not None and (
            settings.apply_threshold or settings.binarization_method != BINARIZATION_NONE
        )
        # Black-and-white postprocess already applies an adaptive threshold.
        # If the cleanup settings request a binarizer, start from grayscale so
        # fixed/Otsu/Sauvola/Wolf is applied exactly once.
        if preserve_edges:
            postprocessed = clean_text(dewarped, book=True)
        elif request.postprocess_name == "Black and White" and will_binarize:
            postprocessed = grayscale(dewarped)
        else:
            postprocessed = postprocess(dewarped)
        if request.preprocess_settings is None:
            return postprocessed, DespeckleDiagnostics(
                strength=DESPECKLE_NONE,
                applied=False,
                reason="disabled",
            )
        return apply_enhancements_with_diagnostics(postprocessed, request.preprocess_settings)

    cleaned, despeckle, upstream_key = _run_stage(
        stage="cleanup",
        image=dewarped,
        upstream_key=upstream_key,
        options={
            "postprocess": request.postprocess_name,
            **(
                {"book_edge_version": 5, "preserve_edges": preserve_edges}
                if request.postprocess_name == "Book"
                else {}
            ),
            "preprocess": (
                asdict(request.preprocess_settings)
                if request.preprocess_settings is not None
                else None
            ),
        },
        operation=cleanup_stage,
        encode_diagnostics=asdict,
        decode_diagnostics=_despeckle_from_dict,
        cacheable=cache_safe_after_dewarp
        and (request.postprocess_name != "None" or request.preprocess_settings is not None),
        request=request,
        durations=durations,
        cache_hits=cache_hits,
    )
    _cancelled(request)
    # Compare registered pixels across cleanup, including cache hits.
    # No resizing, final centring or quarter-turn can mask a lost edge stroke.
    check_light = request.shadow_method == "auto" and shadow.applied
    reference = geometry_output if check_light else dewarped
    warnings = book_review_reasons(reference, cleaned) if request.postprocess_name == "Book" else ()
    if check_light and POSSIBLE_CONTENT_LOSS_REASON in warnings:
        # A lifted binding shadow can look like missing ink against white
        # paper. Inspect the two registered changes separately so that the
        # backing test uses the same illumination on both sides of cleanup.
        if POSSIBLE_CONTENT_LOSS_REASON not in book_review_reasons(reference, dewarped):
            reference = dewarped
            check_light = False
            warnings = book_review_reasons(reference, cleaned)
    if POSSIBLE_CONTENT_LOSS_REASON in warnings and request.preprocess_settings is None:
        # A binding shadow can hide a note. Retry without blanking any edge.
        # If tone normalization also costs strokes, keep the full input to
        # cleanup. Explicit user filters remain subject to review as before.
        if not preserve_edges:
            cleaned = clean_text(dewarped, book=True)
            warnings = book_review_reasons(reference, cleaned)
        if POSSIBLE_CONTENT_LOSS_REASON in warnings:
            cleaned = reference
            warnings = book_review_reasons(reference, cleaned)
            if check_light:
                dewarped = reference
                shadow = replace(
                    shadow,
                    applied=False,
                    selected_method="none",
                    reason=PROTECTED_CONTENT_REASON,
                    unevenness_after=shadow.unevenness_before,
                    shadow_after=shadow.shadow_before,
                    glare_after=round(analyze_lighting(reference).glare_fraction, 6),
                )
                warnings += (PROTECTED_CONTENT_REASON,)
        warnings += (LIMITED_CLEANUP_REASON,)
        if cache is not None:
            upstream_key = cache.stage_key(
                upstream_key, "limited_cleanup", {"version": 2, "original": cleaned is reference}
            )
    if preserve_edges and LIMITED_CLEANUP_REASON not in warnings:
        warnings += (LIMITED_CLEANUP_REASON,)
    if not turn and orientation.reason == "orientation_uncertain":
        warnings += ("orientation_uncertain",)
    if deskew_payload.get("reason") == "background_edges":
        warnings += ("background_edges",)
    # Corners, wave curves and protected regions retain the coordinate frame in
    # which they were edited. Turn the corrected content exactly once for layout.
    if turn:
        cleaned = rotate_right_angle(cleaned, turn)
        angle = (orientation.angle_degrees + turn) % 360
        orientation = replace(
            orientation, angle_degrees=angle, applied=bool(angle), reason="manual_rotation"
        )
        if cache is not None:
            upstream_key = cache.stage_key(upstream_key, "manual_rotation", {"degrees": turn})
    laid_out, layout, _upstream_key = _run_stage(
        stage="layout",
        image=cleaned,
        upstream_key=upstream_key,
        options={
            "method": request.page_layout,
            "dpi": request.page_dpi,
            "margin_mm": request.page_margin_mm,
            "align_x": request.horizontal_alignment,
            "align_y": request.vertical_alignment,
            "preserve_marks": request.postprocess_name == "Book",
            "book_profile": request.book_profile,
        },
        operation=lambda: layout_document_page(
            cleaned,
            method=request.page_layout,
            dpi=request.page_dpi,
            margin_mm=request.page_margin_mm,
            horizontal_alignment=request.horizontal_alignment,
            vertical_alignment=request.vertical_alignment,
            preserve_marks=request.postprocess_name == "Book",
            book_profile=request.book_profile,
        ),
        encode_diagnostics=asdict,
        decode_diagnostics=_layout_from_dict,
        cacheable=cache_safe_after_dewarp and request.page_layout != PAGE_LAYOUT_NONE,
        request=request,
        durations=durations,
        cache_hits=cache_hits,
    )
    lighting = None
    if request.lighting_diagnostics:
        _cancelled(request)
        lighting = _timed("lighting_diagnostics", durations, lambda: analyze_lighting(dewarped))
    _cancelled(request)
    return PageProcessingResult(
        image=laid_out,
        diagnostics=PageProcessingDiagnostics(
            orientation=orientation,
            deskew_method=request.deskew_method,
            deskew_angle_degrees=round(float(deskew_angle), 3),
            deskew_selected_method=str(
                deskew_payload.get("selected_method") or request.deskew_method
            ),
            deskew_confidence=round(float(deskew_payload.get("confidence", 0.0)), 3),
            deskew_line_count=int(deskew_payload.get("line_count", 0)),
            deskew_reason=str(deskew_payload.get("reason", "unknown")),
            dewarp=dewarp,
            shadow=shadow,
            despeckle=despeckle,
            layout=layout,
            lighting=lighting,
            stage_durations_ms=durations,
            geometry_resample_count=geometry_resample_count,
            recipe_migration_reason=request.recipe_migration_reason,
            cache_hits=tuple(cache_hits),
            book_warnings=warnings + layout.warnings,
            table_aligned=ruled is not None,
        ),
    )
