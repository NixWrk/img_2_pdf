"""Conservative diagnostics for suspicious automatic page boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import order_quad_points


LARGE_DARK_BORDER_REASON = "large_dark_border_region"
BOUNDARY_NOT_DETECTED_REASON = "boundary_not_detected"
EMPTY_OUTPUT_REASON = "empty_output"
CONTENT_OUTSIDE_BOUNDARY_REASON = "content_outside_boundary"
AMBIGUOUS_SPREAD_REASON = "ambiguous_spread"
BOUNDARY_AXIS_REASON = "boundary_axis_changed"

_MAX_ANALYSIS_DIMENSION = 900
_MIN_COMPONENT_AREA_FRACTION = 0.003
_DARK_BORDER_REVIEW_THRESHOLD = 0.12


@dataclass(frozen=True, slots=True)
class BoundaryReviewDiagnostics:
    """Explain why a produced page should receive manual boundary review."""

    needs_review: bool = False
    reasons: tuple[str, ...] = ()
    dark_border_fraction: float = 0.0


def _analysis_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, _MAX_ANALYSIS_DIMENSION / max(1, height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return image


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def unsafe_crop_axis(contour: np.ndarray) -> bool:
    """Detect quarter turns hidden in perspective rectification.

    With strong foreshortening the minimum x+y vertex may be the bottom
    left. Compare both pairs of opposite edges in the actual warp order.
    Never infer a rotation just from the aspect ratio of the source.
    """
    try:
        tl, tr, br, bl = order_quad_points(contour)
    except ValueError:
        return True
    across = (tr - tl) + (br - bl)
    down = (bl - tl) + (br - tr)
    return bool(across[0] + down[1] <= 1.05 * abs(across[1] - down[0]))


def crop_excludes_content(image: np.ndarray, contour: np.ndarray) -> bool:
    """Veto an automatic frame that would leave printed material outside it.

    Check the unwarped source. A plausible rectangle can also be the grid of
    a table, the edge of a shadow, or just one page of an open book. This is
    intentionally independent of the detector and never changes manual edits.
    """
    corners = np.asarray(contour, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(corners).all():
        return True
    polygon = cv2.convexHull(corners).reshape(-1, 2)
    return len(polygon) != 4 or outline_excludes_content(image, polygon)


def outline_excludes_content(image: np.ndarray, outline: np.ndarray) -> bool:
    """Check a source-space perimeter, including curved edges of a sampling grid."""
    sample = _analysis_image(image)
    gray = _gray(sample)
    height, width = gray.shape
    short = min(width, height)
    if short < 32:
        return False
    scaled = outline * (width / image.shape[1], height / image.shape[0])
    polygon = np.rint(scaled).astype(np.int32)
    inside = cv2.fillPoly(np.zeros_like(gray), [polygon], 1)
    # Allow for quantization and for ink on the physical edge of the paper.
    margin = max(2, round(short * 0.006))
    outside = cv2.dilate(inside, np.ones((2 * margin + 1,) * 2, np.uint8)) == 0
    if not np.any(outside):
        return False

    # A local lower bound for paper brightness discounts the dark table around
    # a photograph and smooth illumination gradients without a fixed white point.
    window = max(11, round(short * 0.032) | 1)
    kernel = np.ones((window, window), np.uint8)
    paper = cv2.erode(cv2.blur(gray, (window, window)), kernel)
    # An isolated marginal stroke can be lighter than the text, or yellow
    # at almost the same luminance as the paper. Check it before grouping
    # dark glyphs. Exclude dark backing and require connected stroke length.
    detail = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    # Isolated pale strokes are credible only against smooth paper. A
    # textured cover otherwise contributes hundreds of similar transitions.
    smooth = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel) < 38
    marks = (detail >= 10) & (detail < 36) & smooth
    if sample.ndim == 3:
        b, g, r = cv2.split(sample)[:3]
        chroma = cv2.max(cv2.max(b, g), r) - cv2.min(cv2.min(b, g), r)
        marks |= (chroma >= 65) & (cv2.morphologyEx(chroma, cv2.MORPH_TOPHAT, kernel) > 45)
    marks &= outside & (paper >= 185)
    if np.any(marks):
        _, _, components, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8))
        _, _, mw, mh, size = components[1:].T
        extent = np.maximum(mw, mh)
        if np.any(
            (extent >= max(9, short * 0.018))
            & (size >= extent)
            & (size < extent * max(8, short * 0.015))
        ):
            return True
    ink = (paper > 100) & (cv2.subtract(paper, gray) > 24)
    if np.mean(paper[outside] < 95) < 0.08:
        # On an already framed scan the outside is mostly paper. A bold
        # heading in shadow can depress the local mean below the paper cutoff.
        ink |= detail > 32
    if not np.any(outside & ink):
        return False
    if sample.ndim == 3:
        # A small coloured annotation may be the only mark in a blank margin.
        candidates = sample[outside & ink & (paper >= 130), :3]
        if np.count_nonzero(np.ptp(candidates, axis=1) > 60) >= max(12, short**2 * 0.00008):
            return True
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    lost = np.bincount(labels[outside & ink], minlength=count)[1:]
    x, y, w, h, area = stats[1:].T
    # Long rules cover line drawings and spreads with little ordinary print.
    rules = (lost >= short * 0.15) & (np.maximum(w, h) > 5 * np.minimum(w, h))
    if np.count_nonzero(rules) >= 3:
        return True
    # A row of glyphs can be partially cut even if none is completely lost.
    # Look for local clusters rather than counting scattered bits of a
    # patterned cover or the shadow along the spine as a line of text.
    glyph = (
        (lost >= 3) & (area >= 5) & (w >= 2) & (h >= 2) & (w < width * 0.10) & (h < height * 0.10)
    )
    if np.count_nonzero(glyph) < 3:
        return False
    # A tight inner margin can clip just one word on each of many lines.
    # Require ink on both sides of the actual cut, beyond the tolerance,
    # and alignment along one margin. Scattered binding marks do not count.
    retained = np.bincount(labels[(inside != 0) & ink], minlength=count)[1:]
    crossing = glyph & (retained >= 3)
    if np.count_nonzero(crossing) >= 4:
        for axis in (x, y):
            positions = np.sort(axis[crossing])
            if np.any(positions[3:] - positions[:-3] <= short * 0.08):
                return True
    marks = np.zeros_like(gray)
    marks[y[glyph], x[glyph]] = 1
    span = max(42, round(short * 0.08))
    line_height = max(8, round(short * 0.018))
    for window, minimum in (((span, line_height), 3), ((span, span), 5)):
        density = cv2.boxFilter(
            marks, cv2.CV_32S, window, normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        if density.max() >= minimum:
            return True
    return False


def _dark_border_fraction(image: np.ndarray) -> float:
    gray = _gray(_analysis_image(image))
    height, width = gray.shape[:2]
    if height < 2 or width < 2:
        return 0.0

    sigma = max(3.0, min(height, width) / 120.0)
    smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
    y_margin = int(round(height * 0.20))
    x_margin = int(round(width * 0.20))
    center = smooth[
        y_margin : max(y_margin + 1, height - y_margin),
        x_margin : max(x_margin + 1, width - x_margin),
    ]
    paper_level = float(np.percentile(center, 75))
    dark_threshold = max(25.0, paper_level - 55.0)
    dark = np.asarray(smooth < dark_threshold, dtype=np.uint8)

    kernel_size = max(3, int(round(min(height, width) / 100.0)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    image_area = max(1, height * width)
    min_component_area = image_area * _MIN_COMPONENT_AREA_FRACTION
    border_area = 0
    for label in range(1, component_count):
        x, y, box_width, box_height, area = stats[label]
        touches_border = x == 0 or y == 0 or x + box_width >= width or y + box_height >= height
        if touches_border and area >= min_component_area:
            border_area += int(area)
    return border_area / image_area


def assess_boundary_review(
    image: np.ndarray,
    *,
    detection_enabled: bool,
    detected: bool,
    proposal_only: bool = False,
) -> BoundaryReviewDiagnostics:
    """Assess an automatically committed crop without changing its pixels.

    Crop proposals are already explicitly pending operator approval in the GUI,
    while disabled detection is an intentional policy choice. Neither receives
    this additional automatic quality flag.
    """
    if not detection_enabled or proposal_only:
        return BoundaryReviewDiagnostics()
    if image is None or image.size == 0:
        return BoundaryReviewDiagnostics(True, (EMPTY_OUTPUT_REASON,))

    reasons: list[str] = []
    if not detected:
        reasons.append(BOUNDARY_NOT_DETECTED_REASON)
    dark_border_fraction = _dark_border_fraction(image)
    if dark_border_fraction >= _DARK_BORDER_REVIEW_THRESHOLD:
        reasons.append(LARGE_DARK_BORDER_REASON)
    return BoundaryReviewDiagnostics(
        needs_review=bool(reasons),
        reasons=tuple(reasons),
        dark_border_fraction=round(dark_border_fraction, 6),
    )
