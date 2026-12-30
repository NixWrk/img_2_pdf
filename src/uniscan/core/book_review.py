"""Read-only quality checks for registered book pages, before layout."""

from __future__ import annotations

import cv2
import numpy as np


RESIDUAL_BINDING_REASON = "residual_binding"
POSSIBLE_CONTENT_LOSS_REASON = "possible_content_loss"
LIMITED_CLEANUP_REASON = "cleanup_limited"
PROTECTED_CONTENT_REASON = "protected_content"
_MAX_DIMENSION = 1200


def _preview(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    scale = _MAX_DIMENSION / max(height, width)
    # Resize one channel on ordinary scans. For very large sources bound
    # temporary memory by reducing the colour image before conversion.
    if image.ndim == 3 and height * width <= 4 * _MAX_DIMENSION**2:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        size = max(1, round(width * scale)), max(1, round(height * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _residual_binding(gray: np.ndarray) -> bool:
    """Look for a substantial edge strip or a dark wedge inside a deskew margin."""
    h, w = gray.shape
    short = min(h, w)
    middle = gray[h // 4 : 3 * h // 4 : 4, w // 4 : 3 * w // 4 : 4]
    paper = float(np.percentile(middle, 75))
    if paper < 165 or np.mean(middle >= paper - 35) < 0.5:
        return False
    dark = (gray < paper - 95).astype(np.uint8)
    # Thin rules, ordinary marginalia and large illustrations are poor
    # evidence of leftover backing. Require solid ink close to an edge.
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(dark)
    x, y, width, height, area = stats[1:].T
    dx, dy = np.minimum(x, w - x - width), np.minimum(y, h - y - height)
    strip = (
        ((dx < 0.04 * short) & (height > 0.45 * h) & (width < 0.16 * short))
        | ((dy < 0.04 * short) & (width > 0.45 * w) & (height < 0.16 * short))
    ) & (area >= np.maximum(width, height) * max(4, short * 0.008))
    if np.any(strip):
        return True
    # A wedge tapers towards the page interior along both axes. Page
    # numbers and other small print can occupy the same bounding box.
    cx, cy = centers[1:].T
    outer_x = (np.minimum(cx, w - 1 - cx) - dx + 0.5) / width
    outer_y = (np.minimum(cy, h - 1 - cy) - dy + 0.5) / height
    fill = area / (width * height)
    corner = (
        (np.maximum(dx, dy) < 0.08 * short)
        & (np.minimum(width, height) >= max(6, 0.01 * short))
        & (np.maximum(width, height) < 0.35 * short)
        & (area >= max(36, short**2 * 0.00009))
        & (outer_x < 0.49)
        & (outer_y < 0.49)
        & (outer_x + outer_y < 0.93)
        & (fill > 0.32)
        & (fill < 0.80)
    )
    # Letters can have a similar centre of mass, but leave gaps in the
    # silhouette. Measure solidity only for the few plausible wedges.
    for i in np.flatnonzero(corner):
        box = labels[y[i] : y[i] + height[i], x[i] : x[i] + width[i]]
        component = (box == i + 1).astype(np.uint8)
        hull = cv2.convexHull(cv2.findNonZero(component))
        cv2.fillConvexPoly(component, hull, 1)
        if area[i] >= 0.84 * cv2.countNonZero(component):
            return True
    return False


def _lost_strokes(before: np.ndarray, after: np.ndarray) -> bool:
    """Compare local ink contrast, independent of changes in paper brightness."""
    short = min(before.shape)
    side = max(7, round(short * 0.013) | 1)
    kernel = np.ones((side, side), np.uint8)

    def contrast(gray: np.ndarray) -> np.ndarray:
        smooth = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)

    ink = contrast(before)
    remaining = cv2.dilate(contrast(after), None)
    # Ignore scattered grain, broad changes in lighting and texture on
    # the dark backing that book cleanup intentionally removes.
    grain = float(np.median(ink[::4, ::4]))
    floor = 7 if grain < 2 else max(12, 3 * grain)
    lost = (ink >= floor) & (remaining <= np.clip(ink // 5, 2, 8))
    lost &= cv2.boxFilter(lost.astype(np.uint8), -1, (3, 3), normalize=False) >= 3
    if not np.any(lost):
        return False

    # Cleared backing has sustained dark-to-white transitions parallel
    # to an edge. Exclude only the neighbourhood of such a band so a
    # lone note in an otherwise clean margin still counts.
    paper = float(np.percentile(before[::5, ::5], 75))
    white = float(np.percentile(after[::5, ::5], 75))
    cleared = ((before < paper - 25) & (after >= white - 7)).astype(np.uint8) * 255
    neighbourhood = np.ones((4 * side + 1,) * 2, np.uint8)
    for data, target in ((cleared, lost), (cleared.T, lost.T)):
        depth = round(0.15 * len(data))
        for edge in (slice(0, depth), slice(-depth, None)):
            band = cv2.blur(data[edge], (11 * side, side)) >= 85
            target[edge] &= cv2.dilate(band.astype(np.uint8), neighbourhood) == 0

    # A single small note can matter even when the rest of a page is
    # unchanged. Join short breaks, but count only actual faded pixels.
    minimum = max(18, short**2 * 0.00007)
    if np.count_nonzero(lost) < minimum:
        return False
    mask = cv2.dilate(lost.astype(np.uint8), kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, width, height, _ = stats[1:].T
    area = np.bincount(labels[lost], minlength=count)[1:]
    h, w = before.shape
    # Ignore groups confined to the very edge, including deskew wedges.
    dx, dy = np.minimum(x, w - x - width), np.minimum(y, h - y - height)
    border = (dx + width < 0.045 * short) | (dy + height < 0.045 * short)
    coherent = (area >= minimum) & (np.maximum(width, height) - side + 1 >= max(8, short * 0.012))
    return bool(np.any(coherent & ~border))


def _lost_colour(before: np.ndarray, after: np.ndarray, shape: tuple[int, int]) -> bool:
    """Look for coherent highlights and coloured strokes even at equal luminance."""
    if before.ndim != 3:
        return False
    h, w = shape

    def saturation(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return np.zeros(shape, np.uint8)
        if image.shape[:2] != shape:
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        b, g, r = cv2.split(image)[:3]
        return cv2.max(cv2.max(b, g), r) - cv2.min(cv2.min(b, g), r)

    original = saturation(before)
    if original.max() < 65:
        return False
    # Subtract the local paper tint. A uniformly yellowed sheet is not ink.
    side = max(15, round(min(shape) * 0.055) | 1)
    local = cv2.morphologyEx(original, cv2.MORPH_TOPHAT, np.ones((side, side), np.uint8))
    marks = (original >= 65) & (local >= 45)
    if not marks.any():
        return False
    lost = marks & (cv2.dilate(saturation(after), None) < original // 3)
    minimum = max(10, round(min(shape) * 0.022))
    if np.count_nonzero(lost) < minimum:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(lost.astype(np.uint8))
    _, _, width, height, area = stats[1:].T
    return bool(np.any((area >= minimum) & (np.maximum(width, height) >= max(6, minimum // 2))))


def book_review_reasons(before: np.ndarray, after: np.ndarray) -> tuple[str, ...]:
    """Check aligned uint8 gray/BGR/BGRA images immediately around book cleanup.

    Unsupported or unregistered pairs are skipped. A warning is a reason
    for inspection only and does not change either image.
    """
    if before.shape[:2] != after.shape[:2] or any(
        image.dtype != np.uint8
        or not image.size
        or not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] in (3, 4)))
        for image in (before, after)
    ):
        return ()
    cleaned = _preview(after)
    if min(cleaned.shape) < 64:
        return ()
    reasons = []
    if _residual_binding(cleaned):
        reasons.append(RESIDUAL_BINDING_REASON)
    if before is not after and (
        _lost_strokes(_preview(before), cleaned) or _lost_colour(before, after, cleaned.shape)
    ):
        reasons.append(POSSIBLE_CONTENT_LOSS_REASON)
    return tuple(reasons)
