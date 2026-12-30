"""Bounded refinement for ruled tables photographed near a binding.

Only automatic Book processing uses this estimator. A long horizontal rule
plus distinct column dividers are required. The displacement field is zero
on the outer frame and composed with the existing sampling grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import BackwardMap

_FRAME_TAPER = 0.11


@dataclass
class _Rule:
    center: int
    shift: np.ndarray
    start: int
    end: int
    refined: tuple[int, np.ndarray] | None = None


def _edge_anchor(rule: _Rule, support: np.ndarray) -> tuple[int, np.ndarray] | None:
    """Keep the correction through the last supported ink, fading in the margin."""
    h, w = support.shape
    tips = np.array([rule.start, rule.end])
    margins = np.minimum(tips, w - 1 - tips)
    loss = np.maximum(0, 1 - margins / (_FRAME_TAPER * w)) * np.abs(rule.shift[tips])
    if loss.max() < 2:
        return None

    # Opening and the 16-pixel medians can truncate a steep, fading tip.
    # Look one segment farther, only in a narrow band around the accepted rule.
    x = np.arange(max(0, rule.start - 16), min(w, rule.end + 17))
    y = rule.center + np.rint(rule.shift[x]).astype(int)[:, None] + np.arange(-12, 13)
    ink = support[y.clip(0, h - 1), x[:, None]]
    weights = np.maximum(ink.astype(np.float32) - 16, 0)
    observed = (weights * y).sum(axis=1) / np.maximum(1, weights.sum(axis=1))
    # Drop crossings, specks and isolated strokes before interpolating gaps.
    thin = (ink.max(axis=1) > 26) & ((weights > 0).sum(axis=1) <= 11)
    pairs = thin[:-1] & thin[1:] & (np.abs(np.diff(observed)) < 1.5)
    keep = np.flatnonzero(pairs[:-1] & pairs[1:]) + 1
    if len(keep) < 0.8 * (rule.end - rule.start):
        return None
    x, observed = x[keep], observed[keep]

    # The median row may be unreachable from a fixed frame under the shear
    # bound. Pick the nearest feasible row shared by both ends. Leave room
    # for smoothing the transition to the margin outside the printed line.
    left, right = x[0] - 6, x[-1] + 6
    room = 0.38 * np.array([left, w - 1 - right])
    ends = np.array([np.median(observed[:3]), np.median(observed[-3:])])
    low, high = np.max(ends - room), np.min(ends + room)
    if low > high or min(room) <= 0:
        return None
    target = round(np.clip(rule.center, low, high))
    if abs(target - rule.center) > 0.6 * np.ptp(observed):
        return None
    shift = np.interp(np.arange(w), x, observed) - target
    shift[:left] = np.linspace(0, shift[left], left + 1)[:-1]
    shift[right:] = np.linspace(shift[right], 0, w - right)
    # Odd reflection preserves the linear tails through the blur.
    padded = np.pad(shift, 32, mode="reflect", reflect_type="odd")
    smooth = cv2.GaussianBlur(padded[None, :], (0, 1), sigmaX=7)[0, 32:-32]
    smooth[0] = smooth[-1] = 0
    # Compare predicted residuals at the same observed pixels, including tips.
    taper = np.minimum(1, np.minimum(x, w - 1 - x) / (_FRAME_TAPER * w))
    before = np.std(observed - rule.shift[x] * taper)
    after = np.std(observed - smooth[x])
    if after > 1.5 or before - after < max(0.15, 0.2 * before):
        return None
    return target, smooth.astype(np.float32)


def _rules(gray: np.ndarray, *, columns: bool, faint: bool = False) -> list[_Rule]:
    """Trace continuous thin rules with local support at a range of slopes."""
    h, w = gray.shape
    support = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 1), np.uint8))
    threshold = 32 if columns else 42
    strong = (support > (14 if faint else threshold)).astype(np.uint8)
    tall = cv2.dilate(strong, np.ones((7 if columns else 9, 1), np.uint8))
    length = max(29, w // 38) if columns else max(24, w // 31)
    lines = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((1, 10 if columns else 15), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(lines)
    curves = []
    min_span = 0.2 if columns else 0.52
    for i, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if (
            width < (0.6 if faint else min_span) * w
            or height > 0.09 * h
            or area > width * (13 if columns else 17)
        ):
            continue
        if y < (0.11 if columns else 0.05) * h or y + height > (0.89 if columns else 0.95) * h:
            continue
        segment = np.s_[y : y + height, x : x + width]
        marked = (labels[segment] == i) & (strong[segment] > 0)
        if marked.any(axis=0).mean() < (0.95 if faint else 0.85):
            continue
        # A median across each short segment rejects vertical crossings.
        xs, ys = [], []
        for start in range(0, width, 16):
            rows, cols = np.nonzero(marked[:, start : start + 16])
            if rows.size:
                xs.append(x + start + np.median(cols))
                ys.append(y + np.median(rows))
        if len(xs) < 8:
            continue
        trace = np.interp(np.arange(w), xs, ys).astype(np.float32)
        smooth = cv2.GaussianBlur(trace[None, :], (0, 1), sigmaX=9)[0]
        if np.max(np.abs(smooth - trace)) > 5 or np.max(np.abs(np.diff(smooth))) > 0.35:
            continue
        center = int(round(float(np.median(ys))))
        if np.ptp(smooth) > 0.065 * h:
            continue
        if columns and width < 0.55 * w:
            smooth.fill(center)
        rule = _Rule(center, smooth - center, int(x), int(x + width - 1))
        if not columns:
            rule.refined = _edge_anchor(rule, support)
        curves.append(rule)
    return sorted(curves, key=lambda rule: rule.center)


def _faint_table(row: _Rule, columns: list[_Rule]) -> bool:
    """Require two long, nearly parallel dividers meeting this particular rule."""
    w = len(row.shift)
    matches = []
    for column in columns:
        x = round(column.center + column.shift[row.center])
        if not row.start < x < row.end:
            continue
        y = row.center + row.shift[x]
        if not column.start - 16 <= y <= column.end + 16:
            continue
        for other in matches:
            if (
                column.center - other.center >= 0.14 * w
                and np.ptp(column.shift - other.shift) < 0.02 * w
            ):
                return True
        matches.append(column)
    return False


def _header_reach(gray: np.ndarray, rule: _Rule, shift: np.ndarray) -> float:
    """Limit a lone header's influence if the body is already straight."""
    h, w = gray.shape
    # Test the steepest strip inside the rule. If the same curl persists,
    # sampling with half the shift sharpens the horizontal ink projection.
    span = round(0.14 * w)
    slopes = shift[span:] - shift[:-span]
    start = rule.start + np.argmax(np.abs(slopes[rule.start : rule.end - span + 1]))
    x = np.arange(start, start + span)
    y = rule.center + np.arange(round(0.08 * h), round(0.30 * h))[:, None]
    strip = gray[:, x].astype(np.float32)
    ink = cv2.GaussianBlur(strip, (1, 0), 1.6) - cv2.GaussianBlur(strip, (1, 0), 6)
    offset = np.rint(0.5 * (shift[x] - np.median(shift[x]))).astype(int)
    before = np.mean(ink[y[:, 0]].mean(axis=1) ** 2)
    after = np.mean(ink[y + offset, np.arange(span)].mean(axis=1) ** 2)
    if after > 1.2 * before:
        return 0.55
    return max(0.10, float(np.max(np.abs(shift))) / (0.25 * h))


def _coordinates(
    h: int, w: int, anchors: list[tuple[int, np.ndarray]], *, fixed_top: int = 0
) -> np.ndarray:
    zero = np.zeros(w, np.float32)
    knots = [(0, zero)]
    if fixed_top > 0:
        knots.append((fixed_top, zero))
    for row, curve in anchors:
        if row - knots[-1][0] < 0.08 * h or row > 0.95 * h:
            continue
        if np.ptp(curve) < 3:
            curve = zero
        knots.append((row, curve))
    knots.append((h - 1, zero))
    coordinates = np.empty((h, w), np.float32)
    for (a, start), (b, end) in zip(knots, knots[1:]):
        ys = np.arange(a, b, dtype=np.float32)[:, None]
        coordinates[a:b] = ys + start + ((ys - a) / (b - a)) * (end - start)
    coordinates[-1] = h - 1
    return coordinates


def _bounded(values: np.ndarray) -> bool:
    # The positive diagonal dominates the shear terms, preventing folds.
    step = np.diff(values, axis=0)
    return (
        step.min() >= 0.69 and step.max() <= 1.31 and np.abs(np.diff(values, axis=1)).max() <= 0.42
    )


def table_grid(image: np.ndarray) -> BackwardMap | None:
    h, w = image.shape[:2]
    if min(h, w) < 320 or h <= w or h * w > 24_000_000:
        return None
    scale = min(1.0, 1400 / h)
    preview = (
        cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1
        else image
    )
    gray = preview if preview.ndim == 2 else cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    rows = _rules(gray, columns=False)
    if not rows:
        return None
    columns = _rules(gray.T, columns=True)
    if len(columns) < 2 or columns[-1].center - columns[0].center < 0.14 * gray.shape[1]:
        # Faint dividers can corroborate a row, never drive a lateral warp.
        rows = [row for row in rows if row.refined is not None]
        if not rows:
            return None
        faint = _rules(gray.T, columns=True, faint=True)
        rows = [row for row in rows if _faint_table(row, faint)]
        if not rows:
            return None
        columns = []

    # Short fragments corroborate a table. Only full-height dividers should
    # determine horizontal dewarping. Avoid extrapolating fragmented columns.
    def axis(height, width, rules, cross=None):
        anchors = []
        fixed_top = 0
        ramp = np.minimum(np.arange(width), np.arange(width)[::-1])
        taper = np.minimum(1, ramp / (_FRAME_TAPER * width))
        for rule in rules:
            refined = rule.refined if cross is not None else None
            center, shift = refined or (rule.center, rule.shift)
            y = round(center / scale)
            trace = cv2.resize(shift[None, :], (width, 1))[0] / scale
            if refined is not None:
                # Sample the measured tip at the source x of this output row.
                trace = np.interp(cross[y], np.arange(width), trace)
            else:
                trace = trace * taper
            anchors.append((y, trace.astype(np.float32)))
            if refined is not None and len(rules) == 1 and y < 0.35 * height:
                reach = round(height * _header_reach(gray, rule, shift))
                fixed_top = max(0, y - reach)
                anchors.append((y + reach, np.zeros(width, np.float32)))
        return _coordinates(height, width, anchors, fixed_top=fixed_top)

    xmap = axis(w, h, columns).T
    if not _bounded(xmap.T):
        return None
    ymap = axis(h, w, rows, xmap)
    if not _bounded(ymap):
        # A shifted target may sit too close to its neighbour. Retain the
        # original anchors only when the strong table evidence justified them.
        if not columns or not any(row.refined is not None for row in rows):
            return None
        ymap = axis(h, w, rows)
        if not _bounded(ymap):
            return None
    if (
        np.max(np.abs(ymap - np.arange(h, dtype=np.float32)[:, None])) < 1
        and np.max(np.abs(xmap - np.arange(w, dtype=np.float32))) < 1
    ):
        return None
    return BackwardMap(xmap, ymap)
