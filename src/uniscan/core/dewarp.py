"""Local page-surface correction independent from boundary detection."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
import time

import cv2
import numpy as np

from .boundary_review import CONTENT_OUTSIDE_BOUNDARY_REASON, outline_excludes_content
from .book_rules import _rules
from .geometry import (
    BackwardMap,
    compose_backward_maps,
    identity_backward_map,
    render_backward_map,
)
from .page_curl import detect_page_curl, line_error
from .spread import flow_seam
from .text_flow import alignment_score, estimate_flow, flow_map

DEWARP_METHOD_NONE = "none"
DEWARP_METHOD_AUTO = "auto"
DEWARP_METHOD_TEXTLINE = "textline"
DEWARP_METHOD_UVDOC = "uvdoc"
DEWARP_METHOD_DOCSCANNER = "docscanner_l"
DEWARP_METHOD_PADDLEOCR_UVDOC = "paddleocr_uvdoc"
DEWARP_METHOD_CHOICES = (
    DEWARP_METHOD_NONE,
    DEWARP_METHOD_AUTO,
    DEWARP_METHOD_TEXTLINE,
    DEWARP_METHOD_UVDOC,
    DEWARP_METHOD_DOCSCANNER,
    DEWARP_METHOD_PADDLEOCR_UVDOC,
)

_ACTIVE_MAP_COLLECTOR: ContextVar[dict[str, BackwardMap] | None] = ContextVar(
    "uniscan_dewarp_map_collector",
    default=None,
)


def _record_backward_map(method: str, backward_map: BackwardMap) -> None:
    collector = _ACTIVE_MAP_COLLECTOR.get()
    if collector is not None:
        collector[method] = backward_map


@dataclass(slots=True, frozen=True)
class DewarpDiagnostics:
    """Explain whether and how local page correction was applied."""

    method: str
    applied: bool
    selected_method: str = DEWARP_METHOD_NONE
    line_count: int = 0
    max_displacement_px: float = 0.0
    curvature_rms_px: float = 0.0
    curvature_before_px: float = 0.0
    curvature_after_px: float = 0.0
    perspective_before: float = 0.0
    perspective_after: float = 0.0
    blank_border_before: float = 0.0
    blank_border_after: float = 0.0
    edge_ink_before: float = 0.0
    edge_ink_after: float = 0.0
    aspect_change: float = 0.0
    duration_ms: float = 0.0
    reason: str | None = None
    binding_side: str | None = None
    alignment_before: float = 0.0
    alignment_after: float = 0.0


@dataclass(slots=True, frozen=True)
class DewarpQualityMetrics:
    """Image-only geometry evidence used to accept or reject a dewarp candidate."""

    curvature_rms_px: float
    line_count: int
    perspective_score: float
    blank_border_ratio: float
    edge_ink_ratio: float
    aspect_ratio: float


@dataclass(slots=True, frozen=True)
class DewarpModel:
    """Replayable guides. Column guides use the same coordinates with X/Y exchanged."""

    method: str
    control_points: tuple[tuple[float, float], ...]
    source: str = "automatic"
    line_count: int = 0
    control_curves: tuple[tuple[float, tuple[tuple[float, float], ...]], ...] | None = None
    column_curves: tuple[tuple[float, tuple[tuple[float, float], ...]], ...] | None = None
    pin_edges: bool = False


def normalize_control_points(
    control_points: tuple[tuple[float, float], ...] | list[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    """Validate, sort, and normalize persisted dewarp control points."""
    points = np.asarray(control_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not 3 <= points.shape[0] <= 32:
        raise ValueError("Dewarp control points must contain 3..32 (x, displacement) pairs.")
    if not np.isfinite(points).all():
        raise ValueError("Dewarp control points must be finite.")
    points = points[np.argsort(points[:, 0])]
    if np.any(np.diff(points[:, 0]) <= 0.0):
        raise ValueError("Dewarp control point x coordinates must be unique.")
    if points[0, 0] < 0.0 or points[-1, 0] > 1.0:
        raise ValueError("Dewarp control point x coordinates must be between 0 and 1.")
    if np.any(np.abs(points[:, 1]) > 0.25):
        raise ValueError("Dewarp control point displacement exceeds 25% of page height.")
    return tuple((float(x), float(y)) for x, y in points)


def interpolate_control_curve(
    control_points: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    normalized_x: np.ndarray,
    *,
    extend: bool = True,
) -> np.ndarray:
    """Interpolate a guide. Editors hold the end values outside observed points."""
    points = normalize_control_points(control_points)
    point_x = np.asarray([point[0] for point in points], dtype=np.float64)
    point_y = np.asarray([point[1] for point in points], dtype=np.float64)
    interval_widths = np.diff(point_x)
    interval_slopes = np.diff(point_y) / interval_widths
    derivatives = np.zeros_like(point_y)

    for index in range(1, len(points) - 1):
        left_slope = interval_slopes[index - 1]
        right_slope = interval_slopes[index]
        if left_slope == 0.0 or right_slope == 0.0 or np.sign(left_slope) != np.sign(right_slope):
            derivatives[index] = 0.0
            continue
        left_weight = 2.0 * interval_widths[index] + interval_widths[index - 1]
        right_weight = interval_widths[index] + 2.0 * interval_widths[index - 1]
        derivatives[index] = (left_weight + right_weight) / (
            left_weight / left_slope + right_weight / right_slope
        )

    def endpoint_derivative(
        first_width: float,
        second_width: float,
        first_slope: float,
        second_slope: float,
    ) -> float:
        derivative = (
            (2.0 * first_width + second_width) * first_slope - first_width * second_slope
        ) / (first_width + second_width)
        if np.sign(derivative) != np.sign(first_slope):
            return 0.0
        if np.sign(first_slope) != np.sign(second_slope) and abs(derivative) > 3.0 * abs(
            first_slope
        ):
            return 3.0 * first_slope
        return float(derivative)

    derivatives[0] = endpoint_derivative(
        interval_widths[0],
        interval_widths[1],
        interval_slopes[0],
        interval_slopes[1],
    )
    derivatives[-1] = endpoint_derivative(
        interval_widths[-1],
        interval_widths[-2],
        interval_slopes[-1],
        interval_slopes[-2],
    )

    targets = np.clip(np.asarray(normalized_x, dtype=np.float64), 0.0, 1.0)
    if not extend:
        targets = np.clip(targets, point_x[0], point_x[-1])
    target_shape = targets.shape
    targets = targets.reshape(-1)
    intervals = np.searchsorted(point_x, targets, side="right") - 1
    intervals = np.clip(intervals, 0, len(points) - 2)
    widths = interval_widths[intervals]
    relative = (targets - point_x[intervals]) / widths
    relative_squared = relative * relative
    relative_cubed = relative_squared * relative
    result = (
        (2.0 * relative_cubed - 3.0 * relative_squared + 1.0) * point_y[intervals]
        + (relative_cubed - 2.0 * relative_squared + relative) * widths * derivatives[intervals]
        + (-2.0 * relative_cubed + 3.0 * relative_squared) * point_y[intervals + 1]
        + (relative_cubed - relative_squared) * widths * derivatives[intervals + 1]
    )
    return np.clip(result, -0.25, 0.25).astype(np.float32).reshape(target_shape)


def normalize_control_curves(
    control_curves,
) -> tuple[tuple[float, tuple[tuple[float, float], ...]], ...]:
    """Validate and sort vertical anchors with independent horizontal curves."""
    if not isinstance(control_curves, (tuple, list)) or not 1 <= len(control_curves) <= 8:
        raise ValueError("Dewarp control curves must contain 1..8 anchored curves.")
    normalized = []
    for item in control_curves:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("Each dewarp curve must contain an anchor and control points.")
        anchor = float(item[0])
        if not np.isfinite(anchor) or not 0.0 <= anchor <= 1.0:
            raise ValueError("Dewarp curve anchors must be between 0 and 1.")
        normalized.append((anchor, normalize_control_points(item[1])))
    normalized.sort(key=lambda item: item[0])
    anchors = np.asarray([item[0] for item in normalized], dtype=np.float64)
    if np.any(np.diff(anchors) <= 0.0):
        raise ValueError("Dewarp curve anchors must be unique.")
    return tuple(normalized)


def _model_control_curves(
    model: DewarpModel,
) -> tuple[tuple[float, tuple[tuple[float, float], ...]], ...]:
    if model.control_curves is not None:
        return normalize_control_curves(model.control_curves)
    return ((0.5, normalize_control_points(model.control_points)),)


def _model_displacement_values(model: DewarpModel) -> np.ndarray:
    return np.asarray(
        [point[1] for _anchor, points in _model_control_curves(model) for point in points],
        dtype=np.float64,
    )


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _resize_for_analysis(image: np.ndarray, *, max_width: int = 1400) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_width / max(1, width))
    if scale >= 1.0:
        return image, 1.0
    resized = cv2.resize(
        image,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _foreground_mask(gray: np.ndarray) -> np.ndarray:
    min_side = min(gray.shape[:2])
    block_size = max(21, min(61, (min_side // 20) | 1))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        15,
    )


def _robust_baseline(xs: np.ndarray, ys: np.ndarray) -> np.ndarray | None:
    if xs.size < 20 or np.unique(xs).size < 12:
        return None
    degree = min(3, np.unique(xs).size - 1)
    coefficients = np.polyfit(xs, ys, degree)
    fitted = np.polyval(coefficients, xs)
    residual = ys - fitted
    median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median)))
    tolerance = max(2.0, 3.5 * 1.4826 * mad)
    keep = np.abs(residual - median) <= tolerance
    if int(keep.sum()) < 16:
        return None
    coefficients = np.polyfit(xs[keep], ys[keep], degree)
    return np.polyval(coefficients, xs)


def _ink_centres(crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median ink row of each occupied column, including even-length runs."""
    # nonzero returns positions in row-major order. On the transpose this
    # gives sorted row indices grouped by column without a Python pixel loop.
    columns, rows = np.nonzero(crop.T)
    counts = np.bincount(columns, minlength=crop.shape[1])
    active = np.flatnonzero(counts)
    ends = np.cumsum(counts)[active]
    middle = ends - 1 - (counts[active] - 1) // 2
    lower = ends - 1 - counts[active] // 2
    return active, (rows[middle] + rows[lower]) * 0.5


def _line_geometry(mask: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Fit each baseline once for both curvature and projective convergence."""
    lines: list[tuple[float, float, float, float]] = []
    height, width = mask.shape[:2]
    join_width = max(15, width // 35)
    connected = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (join_width, 3)),
        iterations=1,
    )
    contours, _hierarchy = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    curves: list[np.ndarray] = []
    for contour in contours:
        x, y, line_width, line_height = cv2.boundingRect(contour)
        if line_width < width * 0.18:
            continue
        if line_height < 3 or line_height > height * 0.09:
            continue
        if y <= 1 or y + line_height >= height - 1:
            continue

        crop = mask[y : y + line_height, x : x + line_width]
        local_x, local_y = _ink_centres(crop)
        if local_x.size < max(20, int(line_width * 0.15)):
            continue
        xs = local_x.astype(np.float64) + x
        fitted = _robust_baseline(xs, local_y + y)
        if fitted is None:
            continue
        coefficients = np.polyfit(xs, fitted, 1)
        if line_width >= width * 0.3:
            lines.append(
                (y + line_height * 0.5, float(xs[0]), float(xs[-1]), float(coefficients[0]))
            )
        linear = np.polyval(coefficients, xs)
        residual_curve = fitted - linear
        full_curve = np.full(width, np.nan, dtype=np.float32)
        start = max(0, int(np.ceil(xs.min())))
        end = min(width - 1, int(np.floor(xs.max())))
        target_x = np.arange(start, end + 1, dtype=np.float64)
        full_curve[start : end + 1] = np.interp(target_x, xs, residual_curve).astype(np.float32)
        curves.append(full_curve)
    return curves, _perspective_score(lines, height, width)


def _perspective_score(
    lines: list[tuple[float, float, float, float]], height: int, width: int
) -> float:
    """Measure convergence using the envelope and slope of long text lines."""
    if len(lines) < 3:
        return 0.0

    evidence = np.asarray(lines, dtype=np.float64)
    widths = evidence[:, 2] - evidence[:, 1]
    # Short headings and ragged final lines do not describe the page envelope.
    keep = widths >= max(width * 0.3, float(np.percentile(widths, 70)) * 0.72)
    evidence = evidence[keep]
    if evidence.shape[0] < 3 or float(np.ptp(evidence[:, 0])) < height * 0.15:
        return 0.0
    y_normalized = (evidence[:, 0] - evidence[:, 0].min()) / max(1.0, float(np.ptp(evidence[:, 0])))
    width_normalized = (evidence[:, 2] - evidence[:, 1]) / max(1.0, float(width))
    width_trend = abs(float(np.polyfit(y_normalized, width_normalized, 1)[0]))
    correlation = 0.0
    if float(np.std(width_normalized)) > 1e-6:
        correlation = abs(float(np.corrcoef(y_normalized, width_normalized)[0, 1]))
    envelope_convergence = width_trend * correlation
    slopes = evidence[:, 3]
    baseline_convergence = float(np.percentile(slopes, 90) - np.percentile(slopes, 10))
    return max(0.0, envelope_convergence, baseline_convergence)


def _aggregate_curve(curves: list[np.ndarray], height: int) -> np.ndarray | None:
    if len(curves) < 3:
        return None
    stack = np.vstack(curves)
    support = np.isfinite(stack).sum(axis=0)
    min_support = max(2, min(4, len(curves) // 3))
    valid = support >= min_support
    if int(valid.sum()) < max(30, stack.shape[1] // 5):
        return None

    # Unsupported columns often contain only NaNs at the edges of a line.
    # Skipping them also avoids changing process-wide warning filters in a worker.
    x_coords = np.arange(stack.shape[1], dtype=np.float32)
    medians = np.nanmedian(stack[:, valid], axis=0)
    curve = np.interp(x_coords, x_coords[valid], medians).astype(np.float32)
    smooth_sigma = max(3.0, curve.size / 120.0)
    curve = cv2.GaussianBlur(curve.reshape(1, -1), (0, 0), sigmaX=smooth_sigma).reshape(-1)
    curve -= np.polyval(np.polyfit(x_coords, curve, 1), x_coords).astype(np.float32)

    max_allowed = max(2.0, height * 0.06)
    peak = float(np.max(np.abs(curve)))
    if peak > max_allowed:
        curve *= max_allowed / peak
    return curve


def _border_values(gray: np.ndarray, border: int) -> np.ndarray:
    return np.concatenate(
        (
            gray[:border, :].reshape(-1),
            gray[-border:, :].reshape(-1),
            gray[border:-border, :border].reshape(-1),
            gray[border:-border, -border:].reshape(-1),
        )
    )


def measure_dewarp_quality(image: np.ndarray) -> DewarpQualityMetrics:
    """Measure local curvature and common warp artifacts without recognizing text."""
    if image.size == 0 or len(image.shape) < 2:
        return DewarpQualityMetrics(0.0, 0, 0.0, 1.0, 0.0, 0.0)

    analysis, scale = _resize_for_analysis(image)
    gray = _to_gray(analysis)
    mask = _foreground_mask(gray)
    curves, perspective = _line_geometry(mask)
    curve = _aggregate_curve(curves, analysis.shape[0])
    curvature = 0.0
    if curve is not None:
        curvature = float(np.sqrt(np.mean(np.square(curve)))) / scale

    height, width = gray.shape[:2]
    border = max(1, min(height, width) // 50)
    border_values = _border_values(gray, border)
    blank_border = float(np.count_nonzero((border_values <= 4) | (border_values >= 251))) / max(
        1, border_values.size
    )
    edge_mask = _border_values(mask, border)
    edge_ink = float(np.count_nonzero(edge_mask)) / max(1, edge_mask.size)
    return DewarpQualityMetrics(
        curvature_rms_px=round(curvature, 3),
        line_count=len(curves),
        perspective_score=round(perspective, 6),
        blank_border_ratio=round(blank_border, 6),
        edge_ink_ratio=round(edge_ink, 6),
        aspect_ratio=round(width / max(1.0, float(height)), 6),
    )


def _candidate_rejection_reason(
    before: DewarpQualityMetrics,
    after: DewarpQualityMetrics,
    *,
    require_curvature_improvement: bool,
    allow_reframing: bool = False,
) -> str | None:
    """Reject a candidate whose measurable geometry did not actually improve.

    ``allow_reframing`` loosens aspect and blank-border limits for whole-page
    rectifiers that legitimately change the photographed frame. Edge-content
    and text-line evidence remain protected. Either curvature or projective
    convergence can provide the deciding geometry evidence.
    """
    if after.aspect_ratio <= 0.0:
        return "invalid_output_size"
    aspect_change = abs(float(np.log(after.aspect_ratio / max(1e-6, before.aspect_ratio))))
    if aspect_change > (0.45 if allow_reframing else 0.15):
        return "excessive_aspect_change"
    if not allow_reframing and after.blank_border_ratio > before.blank_border_ratio + 0.15:
        return "new_blank_borders"
    if after.edge_ink_ratio > before.edge_ink_ratio + 0.04:
        return "content_moved_to_edge"
    if before.edge_ink_ratio >= 0.03 and after.edge_ink_ratio < before.edge_ink_ratio * 0.65:
        return "edge_content_lost"
    if before.line_count >= 6:
        minimum_retained_lines = max(3, int(np.ceil(before.line_count * 0.6)))
        if after.line_count < minimum_retained_lines:
            return "textline_evidence_reduced"
    if before.line_count >= 3 and after.line_count >= 3:
        allowed_curvature_rise = max(0.15, before.curvature_rms_px * 0.15)
        curvature_worsened = (
            after.curvature_rms_px > before.curvature_rms_px + allowed_curvature_rise
        )
        if curvature_worsened:
            return "curvature_worsened"
        allowed_perspective_rise = max(0.02, before.perspective_score * 0.15)
        perspective_worsened = (
            after.perspective_score > before.perspective_score + allowed_perspective_rise
        )
        if perspective_worsened:
            return "perspective_worsened"
    if require_curvature_improvement and before.line_count >= 3:
        if after.line_count < 3:
            return "textline_evidence_lost"
        required_improvement = max(0.15, before.curvature_rms_px * 0.05)
        curvature_improved = (
            after.curvature_rms_px <= before.curvature_rms_px - required_improvement
        )
        perspective_improvement = max(0.02, before.perspective_score * 0.1)
        perspective_improved = (
            before.perspective_score >= 0.04
            and after.perspective_score <= before.perspective_score - perspective_improvement
        )
        if not curvature_improved and not perspective_improved:
            return "geometry_not_improved"
    return None


def _quality_diagnostics(
    diagnostics: DewarpDiagnostics,
    *,
    before: DewarpQualityMetrics,
    after: DewarpQualityMetrics,
    started: float,
) -> DewarpDiagnostics:
    aspect_change = 0.0
    if before.aspect_ratio > 0.0 and after.aspect_ratio > 0.0:
        aspect_change = abs(float(np.log(after.aspect_ratio / before.aspect_ratio)))
    return replace(
        diagnostics,
        curvature_before_px=before.curvature_rms_px,
        curvature_after_px=after.curvature_rms_px,
        perspective_before=before.perspective_score,
        perspective_after=after.perspective_score,
        blank_border_before=before.blank_border_ratio,
        blank_border_after=after.blank_border_ratio,
        edge_ink_before=before.edge_ink_ratio,
        edge_ink_after=after.edge_ink_ratio,
        aspect_change=round(aspect_change, 6),
        duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
    )


def estimate_textline_dewarp_model(
    image: np.ndarray,
    *,
    control_point_count: int = 9,
) -> tuple[DewarpModel | None, DewarpDiagnostics]:
    """Estimate an editable normalized curve from several agreeing text lines."""
    if not 3 <= control_point_count <= 32:
        raise ValueError("control_point_count must be between 3 and 32.")
    if image.size == 0 or min(image.shape[:2]) < 80:
        return None, DewarpDiagnostics(
            method=DEWARP_METHOD_TEXTLINE,
            applied=False,
            reason="image_too_small",
        )

    analysis, scale = _resize_for_analysis(image)
    mask = _foreground_mask(_to_gray(analysis))
    curves, _ = _line_geometry(mask)
    curve = _aggregate_curve(curves, analysis.shape[0])
    if curve is None:
        return None, DewarpDiagnostics(
            method=DEWARP_METHOD_TEXTLINE,
            applied=False,
            line_count=len(curves),
            reason="insufficient_text_lines",
        )

    curvature_rms = float(np.sqrt(np.mean(np.square(curve))))
    peak = float(np.max(np.abs(curve)))
    if peak < 0.75 or curvature_rms < 0.25:
        return None, DewarpDiagnostics(
            method=DEWARP_METHOD_TEXTLINE,
            applied=False,
            line_count=len(curves),
            max_displacement_px=round(peak / scale, 3),
            curvature_rms_px=round(curvature_rms / scale, 3),
            reason="curvature_below_threshold",
        )

    point_x = np.linspace(0.0, 1.0, control_point_count, dtype=np.float32)
    curve_x = np.linspace(0.0, 1.0, curve.size, dtype=np.float32)
    point_y = np.interp(point_x, curve_x, curve).astype(np.float32) / analysis.shape[0]
    model = DewarpModel(
        method=DEWARP_METHOD_TEXTLINE,
        control_points=normalize_control_points(list(zip(point_x, point_y))),
        source="automatic",
        line_count=len(curves),
    )
    return model, DewarpDiagnostics(
        method=DEWARP_METHOD_TEXTLINE,
        applied=True,
        line_count=len(curves),
        max_displacement_px=round(peak / scale, 3),
        curvature_rms_px=round(curvature_rms / scale, 3),
    )


def dewarp_model_backward_map(
    size: tuple[int, int],
    model: DewarpModel,
) -> BackwardMap:
    """Build the editable curve map without sampling the page pixels."""
    curves = _model_control_curves(model)
    width, height = size
    if width < 1 or height < 1:
        raise ValueError("Dewarp-map dimensions must be positive.")
    map_y = _guide_coordinates(width, height, curves, pin_edges=model.pin_edges)
    map_x = np.broadcast_to(np.arange(width, dtype=np.float32), (height, width)).copy()
    if model.column_curves is not None:
        columns = normalize_control_curves(model.column_curves)
        column_x = _guide_coordinates(height, width, columns, pin_edges=True).T
        # Compose two monotone shears. Adding both offsets at the same
        # point instead can fold the page where the guides intersect.
        map_x = cv2.remap(column_x, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dx = np.diff(map_x, axis=1)
        dy = np.diff(map_y, axis=0)
        cross = np.diff(map_x, axis=0)[:, :-1] * np.diff(map_y, axis=1)[:-1]
        if np.any(dx[:-1] * dy[:, :-1] - cross <= 0):
            raise ValueError("Manual dewarp curves fold over. Separate adjacent guides.")
    return BackwardMap(map_x, map_y)


def _guide_coordinates(width, height, curves, *, pin_edges):
    if pin_edges:
        flat = ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0))
        if curves[0][0] > 0:
            curves = ((0.0, flat),) + curves
        if curves[-1][0] < 1:
            curves = curves + ((1.0, flat),)
    normalized_x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    smooth_sigma = max(1.0, width / 180.0)
    profiles = []
    for _anchor, points in curves:
        displacement = interpolate_control_curve(points, normalized_x, extend=False) * height
        profiles.append(
            cv2.GaussianBlur(
                displacement.reshape(1, -1),
                (0, 0),
                sigmaX=smooth_sigma,
            ).reshape(-1)
        )
    profile_array = np.stack(profiles, axis=0)

    if len(curves) == 1:
        displacement_field = np.broadcast_to(profile_array[0], (height, width)).copy()
    else:
        anchors = np.asarray([curve[0] for curve in curves], dtype=np.float32)
        normalized_y = np.linspace(0.0, 1.0, height, dtype=np.float32)
        displacement_field = np.empty((height, width), dtype=np.float32)
        displacement_field[normalized_y <= anchors[0]] = profile_array[0]
        displacement_field[normalized_y >= anchors[-1]] = profile_array[-1]
        for curve_index in range(len(curves) - 1):
            lower = anchors[curve_index]
            upper = anchors[curve_index + 1]
            rows = (normalized_y >= lower) & (normalized_y <= upper)
            weights = ((normalized_y[rows] - lower) / (upper - lower))[:, None]
            displacement_field[rows] = (
                profile_array[curve_index][None, :] * (1.0 - weights)
                + profile_array[curve_index + 1][None, :] * weights
            )

    # Avoid pulling marginal notes out of the image when the first or last
    # guide is displaced. Reject crossing guides before limiting the frame.
    if np.any(np.diff(displacement_field, axis=0) <= -1.0):
        raise ValueError("Manual dewarp curves fold over: vertical map steps must be positive.")
    rows = np.arange(height, dtype=np.float32)[:, None]
    bound = 0.65 * np.minimum(rows, height - 1 - rows)
    np.clip(displacement_field, -bound, bound, out=displacement_field)
    map_y = displacement_field
    map_y += np.arange(height, dtype=np.float32)[:, None]
    if np.any(np.diff(map_y, axis=0) <= 0.0):
        raise ValueError("Manual dewarp curves fold over: vertical map steps must be positive.")
    return map_y


def apply_dewarp_model(image: np.ndarray, model: DewarpModel) -> np.ndarray:
    """Apply one curve uniformly or interpolate several curves over page height."""
    height, width = image.shape[:2]
    return render_backward_map(image, dewarp_model_backward_map((width, height), model))


def _textline_dewarp(
    image: np.ndarray,
    *,
    model: DewarpModel | None = None,
) -> tuple[np.ndarray, DewarpDiagnostics]:
    diagnostics: DewarpDiagnostics
    if model is None:
        model, diagnostics = estimate_textline_dewarp_model(image)
        if model is None:
            return image.copy(), diagnostics
    else:
        displacements = _model_displacement_values(model) * image.shape[0]
        if model.column_curves is not None:
            columns = normalize_control_curves(model.column_curves)
            dx = [x * image.shape[1] for _, points in columns for _, x in points]
            displacements = np.r_[displacements, dx]
        diagnostics = DewarpDiagnostics(
            method=DEWARP_METHOD_TEXTLINE,
            applied=True,
            line_count=model.line_count,
            max_displacement_px=round(float(np.max(np.abs(displacements))), 3),
            curvature_rms_px=round(
                float(np.sqrt(np.mean(np.square(displacements)))),
                3,
            ),
            reason="user_adjusted_model" if model.source == "user" else None,
        )
    height, width = image.shape[:2]
    backward_map = dewarp_model_backward_map((width, height), model)
    _record_backward_map(DEWARP_METHOD_TEXTLINE, backward_map)
    return render_backward_map(image, backward_map), diagnostics


def _uvdoc_dewarp(
    image: np.ndarray,
    *,
    cache_home: Path | None,
) -> tuple[np.ndarray, DewarpDiagnostics]:
    # Import lazily: PaddleOCR is intentionally an optional, heavyweight runtime.
    from .scanner_adapter import _uvdoc_document_detector

    result = _uvdoc_document_detector(image, cache_home=cache_home)
    if not result.detected or result.warped is None:
        return image.copy(), DewarpDiagnostics(
            method=DEWARP_METHOD_PADDLEOCR_UVDOC,
            applied=False,
            reason="uvdoc_no_result",
        )
    return result.warped, DewarpDiagnostics(
        method=DEWARP_METHOD_PADDLEOCR_UVDOC,
        applied=True,
    )


def _uvdoc_grid_dewarp(image: np.ndarray) -> tuple[np.ndarray, DewarpDiagnostics]:
    """Rectify the whole page with the bundled UVDoc grid model."""
    # Imported lazily so a missing optional runtime cannot break module import.
    from uniscan.core import uvdoc

    if not uvdoc.is_available():
        return image.copy(), DewarpDiagnostics(
            method=DEWARP_METHOD_UVDOC,
            applied=False,
            reason="uvdoc_model_unavailable",
        )
    if _ACTIVE_MAP_COLLECTOR.get() is None:
        corrected = uvdoc.dewarp(image)
    else:
        grid = uvdoc.predict_grid(image)
        height, width = image.shape[:2]
        map_x, map_y = uvdoc.grid_to_backward_map(grid, size=(width, height))
        backward_map = BackwardMap(map_x, map_y)
        _record_backward_map(DEWARP_METHOD_UVDOC, backward_map)
        corrected = render_backward_map(image, backward_map)
    if corrected is None or corrected.size == 0:
        return image.copy(), DewarpDiagnostics(
            method=DEWARP_METHOD_UVDOC,
            applied=False,
            reason="uvdoc_no_result",
        )
    return corrected, DewarpDiagnostics(method=DEWARP_METHOD_UVDOC, applied=True)


def _docscanner_dewarp(image: np.ndarray) -> tuple[np.ndarray, DewarpDiagnostics]:
    """Rectify the whole page with the external DocScanner-L ONNX graph."""
    from uniscan.core import docscanner

    if not docscanner.is_available():
        return image.copy(), DewarpDiagnostics(
            method=DEWARP_METHOD_DOCSCANNER,
            applied=False,
            reason="docscanner_model_unavailable",
        )
    if _ACTIVE_MAP_COLLECTOR.get() is None:
        corrected = docscanner.dewarp(image)
    else:
        grid = docscanner.predict_grid(image)
        height, width = image.shape[:2]
        map_x, map_y = docscanner.grid_to_backward_map(grid, size=(width, height))
        backward_map = BackwardMap(map_x, map_y)
        _record_backward_map(DEWARP_METHOD_DOCSCANNER, backward_map)
        corrected = docscanner.sample_backward_map(image, map_x, map_y)
    if corrected is None or corrected.size == 0:
        return image.copy(), DewarpDiagnostics(
            method=DEWARP_METHOD_DOCSCANNER,
            applied=False,
            reason="docscanner_no_result",
        )
    return corrected, DewarpDiagnostics(method=DEWARP_METHOD_DOCSCANNER, applied=True)


def _sampling_outline(backward_map: BackwardMap) -> np.ndarray:
    """Trace the source pixels covered by the four edges of the output."""

    def edge(values: np.ndarray) -> np.ndarray:
        return np.concatenate((values[0], values[1:, -1], values[-1, -2::-1], values[-2:0:-1, 0]))

    return np.column_stack((edge(backward_map.map_x), edge(backward_map.map_y)))


def _try_uvdoc_grid_candidate(
    image: np.ndarray,
    *,
    before: DewarpQualityMetrics,
) -> tuple[np.ndarray, DewarpDiagnostics, DewarpQualityMetrics] | str:
    """Return an accepted UVDoc result, or the reason it was not used."""
    # Keep the actual sampling map even for callers requesting only pixels.
    # The four corners alone miss a curved edge cutting into a heading.
    captured: dict[str, BackwardMap] = {}
    token = _ACTIVE_MAP_COLLECTOR.set(captured)
    try:
        candidate, diagnostics = _uvdoc_grid_dewarp(image)
    # Automatic mode must stay a safe no-op whatever the optional runtime does.
    except Exception as exc:
        return f"uvdoc_unavailable:{type(exc).__name__}"
    finally:
        _ACTIVE_MAP_COLLECTOR.reset(token)
    if not diagnostics.applied:
        return diagnostics.reason or "uvdoc_no_result"
    after = measure_dewarp_quality(candidate)
    rejection = _candidate_rejection_reason(
        before,
        after,
        require_curvature_improvement=True,
        # UVDoc can reframe the page, but still has to retain edge evidence.
        allow_reframing=True,
    )
    if rejection is None and before.line_count < 3 and after.line_count < 3:
        # Neither side offers text-line evidence, so nothing can confirm the
        # warp helped. Photographs and near-blank pages land here, and forcing
        # a page model on them is worse than leaving them untouched. A genuine
        # rectification of an unreadable page reveals its lines instead.
        rejection = "no_text_line_evidence"
    if rejection is not None:
        return f"uvdoc_rejected:{rejection}"
    backward_map = captured.get(DEWARP_METHOD_UVDOC)
    if backward_map is not None:
        if outline_excludes_content(image, _sampling_outline(backward_map)):
            return f"uvdoc_rejected:{CONTENT_OUTSIDE_BOUNDARY_REASON}"
        _record_backward_map(DEWARP_METHOD_UVDOC, backward_map)
    return candidate, diagnostics, after


def _automatic_dewarp(
    image: np.ndarray,
    *,
    before: DewarpQualityMetrics,
    uvdoc_cache_home: Path | None,
    auto_use_uvdoc: bool,
    auto_use_uvdoc_grid: bool,
    model: DewarpModel | None,
) -> tuple[np.ndarray, DewarpDiagnostics, DewarpQualityMetrics]:
    # A user curve is a refinement, not a competing page detector. Automatic
    # selection must therefore run against the unmodified candidates first.
    del model
    textline_candidate, textline_diagnostics = _textline_dewarp(image, model=None)
    textline_after: DewarpQualityMetrics | None = None
    if textline_diagnostics.applied:
        textline_after = measure_dewarp_quality(textline_candidate)
        rejection = None
        rejection = _candidate_rejection_reason(
            before,
            textline_after,
            require_curvature_improvement=True,
        )
        if rejection is None and before.line_count >= 6:
            # A global curve can look better while making individual lines
            # wavy. Verify the actual rendered rows before accepting it.
            raw, _ = _resize_for_analysis(image)
            result, _ = _resize_for_analysis(textline_candidate)
            error, rows = line_error(_foreground_mask(_to_gray(raw)))
            if rows >= 6:
                updated, retained = line_error(_foreground_mask(_to_gray(result)))
                if retained < 0.85 * rows or updated >= error - max(0.10, 0.06 * error):
                    rejection = "lines_not_flatter"
        if rejection is None:
            textline_reason = None
        else:
            textline_after = None
            textline_reason = f"textline_rejected:{rejection}"
    else:
        textline_reason = textline_diagnostics.reason or "textline_no_result"

    uvdoc_grid_reason: str | None = None
    if auto_use_uvdoc_grid:
        outcome = _try_uvdoc_grid_candidate(image, before=before)
        if isinstance(outcome, tuple):
            grid_candidate, grid_diagnostics, grid_after = outcome
            # Both candidates passed their gates, so let the measured geometry
            # decide: the text-line model wins on pure vertical waves, UVDoc on
            # perspective and whole-surface deformation.
            if (
                textline_after is None
                or grid_after.perspective_score + 0.01 < textline_after.perspective_score
                or grid_after.curvature_rms_px < textline_after.curvature_rms_px
            ):
                return (
                    grid_candidate,
                    replace(
                        grid_diagnostics,
                        method=DEWARP_METHOD_AUTO,
                        selected_method=DEWARP_METHOD_UVDOC,
                        reason=(None if textline_reason is None else f"textline:{textline_reason}"),
                    ),
                    grid_after,
                )
            uvdoc_grid_reason = "uvdoc_not_flatter"
        else:
            uvdoc_grid_reason = outcome

    if textline_after is not None:
        return (
            textline_candidate,
            replace(
                textline_diagnostics,
                method=DEWARP_METHOD_AUTO,
                selected_method=DEWARP_METHOD_TEXTLINE,
                reason=uvdoc_grid_reason,
            ),
            textline_after,
        )
    if uvdoc_grid_reason:
        textline_reason = f"{uvdoc_grid_reason};{textline_reason}"

    if auto_use_uvdoc:
        try:
            uvdoc_candidate, uvdoc_diagnostics = _uvdoc_dewarp(
                image,
                cache_home=uvdoc_cache_home,
            )
        # Optional third-party runtimes may surface backend-specific exception types. Automatic
        # mode must remain a safe no-op; explicit UVDoc mode still propagates its error.
        except Exception as exc:
            return (
                image.copy(),
                DewarpDiagnostics(
                    method=DEWARP_METHOD_AUTO,
                    applied=False,
                    line_count=textline_diagnostics.line_count,
                    curvature_rms_px=textline_diagnostics.curvature_rms_px,
                    reason=f"{textline_reason};uvdoc_unavailable:{type(exc).__name__}",
                ),
                before,
            )
        if uvdoc_diagnostics.applied:
            uvdoc_after = measure_dewarp_quality(uvdoc_candidate)
            rejection = _candidate_rejection_reason(
                before,
                uvdoc_after,
                require_curvature_improvement=before.line_count >= 3,
            )
            if rejection is None:
                return (
                    uvdoc_candidate,
                    replace(
                        uvdoc_diagnostics,
                        method=DEWARP_METHOD_AUTO,
                        selected_method=DEWARP_METHOD_PADDLEOCR_UVDOC,
                        reason=f"textline_fallback:{textline_reason}",
                    ),
                    uvdoc_after,
                )
            uvdoc_reason = f"uvdoc_rejected:{rejection}"
        else:
            uvdoc_reason = uvdoc_diagnostics.reason or "uvdoc_no_result"
        textline_reason = f"{textline_reason};{uvdoc_reason}"

    return (
        image.copy(),
        DewarpDiagnostics(
            method=DEWARP_METHOD_AUTO,
            applied=False,
            line_count=textline_diagnostics.line_count,
            max_displacement_px=textline_diagnostics.max_displacement_px,
            curvature_rms_px=textline_diagnostics.curvature_rms_px,
            reason=textline_reason,
        ),
        before,
    )


def _leaf_map(knots: np.ndarray, size: tuple[int, int], radius: int) -> BackwardMap:
    """Anchor both side strips and bound the shear into the fixed seam."""
    w, h = size
    grid = flow_map(knots, size)
    x = np.arange(w, dtype=np.float32)
    limit = np.maximum(0, np.minimum(x, w - 1 - x) - radius) * 0.54
    y = np.arange(h, dtype=np.float32)[:, None]
    np.clip(grid.map_y, y - limit, y + limit, out=grid.map_y)
    return grid


def _leaf_fit(gray: np.ndarray, radius: int) -> np.ndarray | None:
    mask = _foreground_mask(gray)
    # Reserve four horizontal bands for an independent projection check.
    held = (np.arange(len(mask)) * 16 // len(mask)) % 4 == 2
    training = mask.copy()
    training[held] = 0
    knots = estimate_flow(training)
    if knots is None:
        return None
    grid = _leaf_map(knots, gray.shape[::-1], radius)
    check = render_backward_map(gray, grid)
    updated = _foreground_mask(check)
    if (
        alignment_score(updated) < max(0.30, alignment_score(mask) + 0.02)
        or alignment_score(updated[held]) < alignment_score(mask[held]) + 0.015
        or not 0.90 <= cv2.countNonZero(updated) / max(1, cv2.countNonZero(mask)) <= 1.12
    ):
        return None
    error, rows = line_error(mask)
    if rows >= 6:
        remaining, kept = line_error(updated)
        if kept < 0.75 * rows or remaining >= 0.92 * error:
            return None

    # Local contrast protects fine drawing and faint marginal strokes
    # which can be invisible in the thresholded text mask.
    def detail(image: np.ndarray) -> np.ndarray:
        edges = cv2.absdiff(image, cv2.GaussianBlur(image, (5, 5), 1))
        return cv2.resize(edges.astype(np.float32), (10, 1), interpolation=cv2.INTER_AREA)

    if np.any(detail(check) + 0.25 < 0.65 * detail(gray)):
        return None
    return knots


def _spread_map(
    gray: np.ndarray, seam: tuple[int, int], size: tuple[int, int]
) -> BackwardMap | None:
    x, radius = seam
    if not x:
        return None
    fits = [_leaf_fit(leaf, radius) for leaf in (gray[:, :x], gray[:, x:])]
    if all(fit is None for fit in fits):
        return None
    w, h = size
    scale = w / gray.shape[1]
    cut = round(x * scale)
    y = np.empty((h, w), np.float32)
    for fit, side in zip(fits, (y[:, :cut], y[:, cut:])):
        if fit is None:
            side[:] = np.arange(h, dtype=np.float32)[:, None]
        else:
            side[:] = _leaf_map(fit, (side.shape[1], h), round(radius * scale)).map_y
    steps = np.diff(y, axis=0)
    if not (steps.min() > 0.58 and steps.max() < 1.42):
        return None
    return BackwardMap(np.broadcast_to(np.arange(w, dtype=np.float32), y.shape), y)


def _flow_candidate(
    image: np.ndarray, before: DewarpQualityMetrics, started: float
) -> tuple[np.ndarray, DewarpDiagnostics] | None:
    """Check that the measured bend flattens without losing ink or whole lines."""
    h, w = image.shape[:2]
    if min(h, w) < 440 or not 0.46 < h / w < 2.35 or h * w > 24_000_000:
        return None
    preview, _ = _resize_for_analysis(image)
    gray = _to_gray(preview)
    mask = _foreground_mask(gray)
    seam = flow_seam(gray, mask)
    if seam is not None:
        grid = _spread_map(gray, seam, (w, h))
        if grid is not None:
            corrected = render_backward_map(image, grid)
            after = measure_dewarp_quality(corrected)
            if not _candidate_rejection_reason(before, after, require_curvature_improvement=False):
                result, _ = _resize_for_analysis(corrected)
                updated = _foreground_mask(_to_gray(result))
                _record_backward_map(DEWARP_METHOD_TEXTLINE, grid)
                diagnostics = DewarpDiagnostics(
                    method=DEWARP_METHOD_AUTO,
                    applied=True,
                    selected_method=DEWARP_METHOD_TEXTLINE,
                    line_count=before.line_count,
                    reason="local_text_flow",
                    max_displacement_px=float(np.max(abs(grid.map_y - grid.map_y[:, :1]))),
                    alignment_before=round(alignment_score(mask), 5),
                    alignment_after=round(alignment_score(updated), 5),
                )
                return corrected, _quality_diagnostics(
                    diagnostics, before=before, after=after, started=started
                )
        diagnostics = DewarpDiagnostics(
            method=DEWARP_METHOD_AUTO,
            applied=False,
            reason="ambiguous_spread" if not seam[0] else "no_safe_leaf_correction",
        )
        return image, _quality_diagnostics(
            diagnostics, before=before, after=before, started=started
        )
    knots = estimate_flow(mask)
    if knots is None:
        return None
    # Independent tables stacked on a leaf need separate anchors. Joining
    # them across the intervening heading can bend otherwise straight rows.
    if h > w and len(_rules(gray, columns=False)) >= 2 and len(_rules(gray.T, columns=True)) >= 2:
        return None
    # Check the prediction on a different scale of text features. Do not
    # allocate a full-resolution grid unless the rendered preview passes.
    check_map = flow_map(knots, gray.shape[::-1])
    check = render_backward_map(gray, check_map)
    updated = _foreground_mask(check)
    prior_score = alignment_score(mask)
    new_score = alignment_score(updated)
    if (
        new_score < max(0.32, prior_score + 0.045)
        or not 0.9 <= cv2.countNonZero(updated) / max(1, cv2.countNonZero(mask)) <= 1.12
    ):
        return None
    prior, rows = line_error(mask)
    if rows >= 6:
        remaining, kept = line_error(updated)
        if kept < 0.85 * rows or remaining > prior + max(0.10, 0.05 * prior):
            return None
    grid = check_map if gray.shape == (h, w) else flow_map(knots, (w, h))
    corrected = check if image is gray else render_backward_map(image, grid)
    after = measure_dewarp_quality(corrected)
    # A formerly unreadable spread can gain lines. Apply the normal content
    # guards but don't require long baselines on a multi-column layout.
    if _candidate_rejection_reason(before, after, require_curvature_improvement=False):
        return None
    _record_backward_map(DEWARP_METHOD_TEXTLINE, grid)
    diagnostics = DewarpDiagnostics(
        method=DEWARP_METHOD_AUTO,
        applied=True,
        selected_method=DEWARP_METHOD_TEXTLINE,
        line_count=before.line_count,
        max_displacement_px=round(float(np.max(abs(knots)) * h), 3),
        curvature_rms_px=before.curvature_rms_px,
        reason="local_text_flow",
        alignment_before=round(prior_score, 5),
        alignment_after=round(new_score, 5),
    )
    return corrected, _quality_diagnostics(diagnostics, before=before, after=after, started=started)


def _binding_candidate(
    image: np.ndarray, before: DewarpQualityMetrics, started: float
) -> tuple[np.ndarray, DewarpDiagnostics] | None:
    """Validate the rendered result independently of the fitted displacement."""
    h, w = image.shape[:2]
    if h * w > 24_000_000 or min(h, w) < 280 or not 0.94 < h / w < 2.35:
        return None
    preview, scale = _resize_for_analysis(image)
    mask = _foreground_mask(_to_gray(preview))
    curl = detect_page_curl(mask)
    if curl is None:
        return None
    prior, count = line_error(mask)
    if prior < 0.7:
        return None
    grid = curl.grid((w, h))
    corrected = render_backward_map(image, grid)
    check, _ = _resize_for_analysis(corrected)
    remaining, retained = line_error(_foreground_mask(_to_gray(check)))
    if retained < max(6, 0.85 * count) or remaining > prior * 0.88:
        return None
    # The old mean profile can hide opposite curvature at the top and bottom.
    # Compare medians of individual line errors in the same source units.
    before = replace(before, curvature_rms_px=round(prior / scale, 3))
    after = replace(measure_dewarp_quality(corrected), curvature_rms_px=round(remaining / scale, 3))
    if _candidate_rejection_reason(before, after, require_curvature_improvement=True):
        return None
    _record_backward_map(DEWARP_METHOD_TEXTLINE, grid)
    peak = max(abs(curl.top).max(), abs(curl.bottom).max())
    diagnostics = DewarpDiagnostics(
        method=DEWARP_METHOD_AUTO,
        applied=True,
        selected_method=DEWARP_METHOD_TEXTLINE,
        binding_side=curl.side,
        line_count=curl.line_count,
        max_displacement_px=round(float(peak / scale), 3),
        curvature_rms_px=before.curvature_rms_px,
        reason="binding_curl_" + curl.side,
    )
    return corrected, _quality_diagnostics(diagnostics, before=before, after=after, started=started)


def _axis_candidate(image, before, started):
    """Keep the original frame and verify the evidence independently of the guides."""
    from .axis_guides import detect_guides

    h, w = image.shape[:2]
    if h * w > 24_000_000:
        return None
    fitted = detect_guides(_to_gray(image))
    if fitted is None:
        return None
    try:
        result, diagnostics = _textline_dewarp(image, model=fitted)
    except ValueError:
        return None
    after = measure_dewarp_quality(result)
    if _candidate_rejection_reason(before, after, require_curvature_improvement=False):
        return None
    diagnostics = replace(
        diagnostics,
        method=DEWARP_METHOD_AUTO,
        selected_method=DEWARP_METHOD_TEXTLINE,
        reason="page_axis_guides",
    )
    return result, _quality_diagnostics(diagnostics, before=before, after=after, started=started)


def dewarp_document(
    image: np.ndarray,
    *,
    method: str = DEWARP_METHOD_TEXTLINE,
    uvdoc_cache_home: Path | None = None,
    auto_use_uvdoc: bool = False,
    auto_use_uvdoc_grid: bool = True,
    model: DewarpModel | None = None,
) -> tuple[np.ndarray, DewarpDiagnostics]:
    """Straighten local page curvature without changing boundary detection policy."""
    normalized = method.strip().lower()
    started = time.perf_counter()
    if normalized == DEWARP_METHOD_NONE:
        return image, DewarpDiagnostics(method=normalized, applied=False, reason="disabled")
    before = measure_dewarp_quality(image)
    if normalized == DEWARP_METHOD_AUTO:
        for candidate in (_axis_candidate, _binding_candidate, _flow_candidate):
            accepted = candidate(image, before, started)
            if accepted is None:
                continue
            if model is None:
                return accepted
            corrected, diagnostics = accepted
            corrected = apply_dewarp_model(corrected, model)
            return corrected, _quality_diagnostics(
                replace(diagnostics, reason=f"{diagnostics.reason}_with_user_adjustment"),
                before=before,
                after=measure_dewarp_quality(corrected),
                started=started,
            )
        corrected, diagnostics, after = _automatic_dewarp(
            image,
            before=before,
            uvdoc_cache_home=uvdoc_cache_home,
            auto_use_uvdoc=auto_use_uvdoc,
            auto_use_uvdoc_grid=auto_use_uvdoc_grid,
            model=model,
        )
        if model is not None and not diagnostics.applied:
            corrected, diagnostics = _textline_dewarp(image, model=model)
            diagnostics = replace(
                diagnostics,
                method=normalized,
                selected_method=DEWARP_METHOD_TEXTLINE,
                reason="user_adjustment_only",
            )
            after = measure_dewarp_quality(corrected)
        elif model is not None and diagnostics.applied:
            corrected = apply_dewarp_model(corrected, model)
            selected = diagnostics.selected_method
            diagnostics = replace(
                diagnostics,
                reason=f"{selected}_with_user_adjustment",
            )
            after = measure_dewarp_quality(corrected)
        return corrected, _quality_diagnostics(
            diagnostics,
            before=before,
            after=after,
            started=started,
        )
    if normalized == DEWARP_METHOD_TEXTLINE:
        corrected, diagnostics = _textline_dewarp(image, model=model)
        diagnostics = replace(
            diagnostics,
            selected_method=DEWARP_METHOD_TEXTLINE if diagnostics.applied else DEWARP_METHOD_NONE,
        )
        return corrected, _quality_diagnostics(
            diagnostics,
            before=before,
            after=measure_dewarp_quality(corrected),
            started=started,
        )
    if normalized == DEWARP_METHOD_UVDOC:
        corrected, diagnostics = _uvdoc_grid_dewarp(image)
        if model is not None and not diagnostics.applied:
            corrected, manual = _textline_dewarp(image, model=model)
            return corrected, _quality_diagnostics(
                replace(
                    manual,
                    method=normalized,
                    selected_method=DEWARP_METHOD_TEXTLINE,
                    reason="user_adjustment_only",
                ),
                before=before,
                after=measure_dewarp_quality(corrected),
                started=started,
            )
        if model is not None and diagnostics.applied:
            # An explicit user model refines the rectified page.
            corrected = apply_dewarp_model(corrected, model)
            diagnostics = replace(diagnostics, reason="uvdoc_with_user_adjustment")
        diagnostics = replace(
            diagnostics,
            selected_method=DEWARP_METHOD_UVDOC if diagnostics.applied else DEWARP_METHOD_NONE,
        )
        return corrected, _quality_diagnostics(
            diagnostics,
            before=before,
            after=measure_dewarp_quality(corrected),
            started=started,
        )
    if normalized == DEWARP_METHOD_DOCSCANNER:
        corrected, diagnostics = _docscanner_dewarp(image)
        if model is not None and diagnostics.applied:
            corrected = apply_dewarp_model(corrected, model)
            diagnostics = replace(diagnostics, reason="docscanner_with_user_adjustment")
        diagnostics = replace(
            diagnostics,
            selected_method=(
                DEWARP_METHOD_DOCSCANNER if diagnostics.applied else DEWARP_METHOD_NONE
            ),
        )
        return corrected, _quality_diagnostics(
            diagnostics,
            before=before,
            after=measure_dewarp_quality(corrected),
            started=started,
        )
    if normalized == DEWARP_METHOD_PADDLEOCR_UVDOC:
        corrected, diagnostics = _uvdoc_dewarp(image, cache_home=uvdoc_cache_home)
        if model is not None:
            corrected = apply_dewarp_model(corrected, model)
            diagnostics = DewarpDiagnostics(
                method=normalized,
                applied=True,
                line_count=model.line_count,
                max_displacement_px=round(
                    float(np.max(np.abs(_model_displacement_values(model)))) * corrected.shape[0],
                    3,
                ),
                reason="uvdoc_with_user_adjustment",
            )
        diagnostics = replace(
            diagnostics,
            selected_method=(
                DEWARP_METHOD_PADDLEOCR_UVDOC if diagnostics.applied else DEWARP_METHOD_NONE
            ),
        )
        return corrected, _quality_diagnostics(
            diagnostics,
            before=before,
            after=measure_dewarp_quality(corrected),
            started=started,
        )
    raise ValueError(f"Unsupported dewarp method: {method}")


def _backend_backward_map(
    image: np.ndarray,
    method: str,
    *,
    explicit_textline_model: DewarpModel | None = None,
) -> BackwardMap | None:
    """Recreate an accepted backend's output-to-input map without using its pixels."""
    height, width = image.shape[:2]
    if method == DEWARP_METHOD_NONE:
        return identity_backward_map((width, height))
    if method == DEWARP_METHOD_TEXTLINE:
        model = explicit_textline_model
        if model is None:
            model, _diagnostics = estimate_textline_dewarp_model(image)
        return (
            dewarp_model_backward_map((width, height), model)
            if model is not None
            else identity_backward_map((width, height))
        )
    if method == DEWARP_METHOD_UVDOC:
        from . import uvdoc

        grid = uvdoc.predict_grid(image)
        map_x, map_y = uvdoc.grid_to_backward_map(grid, size=(width, height))
        return BackwardMap(map_x, map_y)
    if method == DEWARP_METHOD_DOCSCANNER:
        from . import docscanner

        grid = docscanner.predict_grid(image)
        map_x, map_y = docscanner.grid_to_backward_map(grid, size=(width, height))
        return BackwardMap(map_x, map_y)
    # PaddleOCR exposes only already-rendered pixels, so it cannot participate
    # in a lossless map composition until that adapter exposes its grid.
    return None


def dewarp_document_with_map(
    image: np.ndarray,
    *,
    method: str = DEWARP_METHOD_TEXTLINE,
    uvdoc_cache_home: Path | None = None,
    auto_use_uvdoc: bool = False,
    auto_use_uvdoc_grid: bool = True,
    model: DewarpModel | None = None,
    include_identity: bool = True,
) -> tuple[np.ndarray, DewarpDiagnostics, BackwardMap | None]:
    """Run normal selection and also return the accepted backward map.

    The returned image is the ordinary diagnostic/selection preview. Callers
    that already own an upstream map should compose ``backward_map`` with it
    and render the authoritative source only once.
    """
    captured_maps: dict[str, BackwardMap] = {}
    token = _ACTIVE_MAP_COLLECTOR.set(captured_maps)
    try:
        corrected, diagnostics = dewarp_document(
            image,
            method=method,
            uvdoc_cache_home=uvdoc_cache_home,
            auto_use_uvdoc=auto_use_uvdoc,
            auto_use_uvdoc_grid=auto_use_uvdoc_grid,
            model=model,
        )
    finally:
        _ACTIVE_MAP_COLLECTOR.reset(token)
    if not diagnostics.applied and not include_identity:
        return corrected, diagnostics, None
    backward_map = dewarp_backward_map(
        image,
        method=method,
        diagnostics=diagnostics,
        model=model,
        captured_maps=captured_maps,
    )
    return corrected, diagnostics, backward_map


def dewarp_backward_map(
    image: np.ndarray,
    *,
    method: str,
    diagnostics: DewarpDiagnostics,
    model: DewarpModel | None = None,
    captured_maps: dict[str, BackwardMap] | None = None,
) -> BackwardMap | None:
    """Recover the map described by already-computed dewarp diagnostics."""
    height, width = image.shape[:2]
    if not diagnostics.applied:
        return identity_backward_map((width, height))
    normalized = method.strip().lower()
    selected = diagnostics.selected_method
    if diagnostics.reason == "user_adjustment_only" and model is not None:
        return dewarp_model_backward_map((width, height), model)
    reason = (diagnostics.reason or "").removesuffix("_with_user_adjustment")
    explicit_textline_model = (
        model
        if normalized == DEWARP_METHOD_TEXTLINE and selected == DEWARP_METHOD_TEXTLINE
        else None
    )
    try:
        backward_map = (captured_maps or {}).get(selected)
        if backward_map is None and reason == "page_axis_guides":
            from .axis_guides import detect_guides

            fitted = detect_guides(_to_gray(image))
            if fitted is None:
                return None
            backward_map = dewarp_model_backward_map((width, height), fitted)
        if backward_map is None and reason == "local_text_flow":
            preview, _ = _resize_for_analysis(image)
            gray = _to_gray(preview)
            mask = _foreground_mask(gray)
            seam = flow_seam(gray, mask)
            if seam is not None:
                backward_map = _spread_map(gray, seam, (width, height))
                if backward_map is None:
                    return None
            else:
                knots = estimate_flow(mask)
                if knots is None:
                    return None
                backward_map = flow_map(knots, (width, height))
        if backward_map is None and diagnostics.binding_side is not None:
            preview, _ = _resize_for_analysis(image)
            curl = detect_page_curl(_foreground_mask(_to_gray(preview)))
            if curl is None or curl.side != diagnostics.binding_side:
                return None
            backward_map = curl.grid((width, height))
        if backward_map is None:
            backward_map = _backend_backward_map(
                image,
                selected,
                explicit_textline_model=explicit_textline_model,
            )
        if (
            backward_map is not None
            and model is not None
            and not (normalized == DEWARP_METHOD_TEXTLINE and selected == DEWARP_METHOD_TEXTLINE)
        ):
            refinement = dewarp_model_backward_map(backward_map.output_size, model)
            backward_map = compose_backward_maps(backward_map, refinement)
    except (OSError, RuntimeError, ValueError):
        backward_map = None
    return backward_map
