"""Bounded refinement for ruled tables photographed near a binding.

Only automatic Book processing uses this estimator. A long horizontal rule
plus distinct column dividers are required. The displacement field is zero
on the outer frame and composed with the existing sampling grid.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import BackwardMap


def _rules(gray: np.ndarray, *, columns: bool) -> list[tuple[int, np.ndarray]]:
    """Trace continuous thin rules with local support at a range of slopes."""
    h, w = gray.shape
    support = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((13, 1), np.uint8))
    strong = (support > (32 if columns else 42)).astype(np.uint8)
    tall = cv2.dilate(strong, np.ones((7 if columns else 9, 1), np.uint8))
    length = max(29, w // 38) if columns else max(24, w // 31)
    lines = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    lines = cv2.morphologyEx(lines, cv2.MORPH_CLOSE, np.ones((1, 10 if columns else 15), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(lines)
    curves = []
    for i, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if (
            width < (0.2 if columns else 0.52) * w
            or height > 0.09 * h
            or area > width * (13 if columns else 17)
        ):
            continue
        if y < (0.11 if columns else 0.05) * h or y + height > (0.89 if columns else 0.95) * h:
            continue
        segment = np.s_[y : y + height, x : x + width]
        marked = (labels[segment] == i) & (strong[segment] > 0)
        if marked.any(axis=0).mean() < 0.85:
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
        curves.append((center, smooth - center))
    return sorted(curves, key=lambda pair: pair[0])


def _coordinates(h: int, w: int, anchors: list[tuple[int, np.ndarray]]) -> np.ndarray:
    zero = np.zeros(w, np.float32)
    knots = [(0, zero)]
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
    if len(columns) < 2 or columns[-1][0] - columns[0][0] < 0.14 * gray.shape[1]:
        return None

    # Short fragments corroborate a table. Only full-height dividers should
    # determine horizontal dewarping. Avoid extrapolating fragmented columns.
    def axis(height, width, rules):
        anchors = []
        for center, shift in rules:
            y = round(center / scale)
            trace = cv2.resize(shift[None, :], (width, 1))[0] / scale
            # Keep the entire boundary fixed, even along a curved baseline.
            ramp = np.minimum(np.arange(width), np.arange(width)[::-1])
            taper = np.minimum(1, ramp / (0.11 * width))
            anchors.append((y, (trace * taper).astype(np.float32)))
        return _coordinates(height, width, anchors)

    ymap = axis(h, w, rows)
    xmap = axis(w, h, columns).T
    # Bound local stretching in both directions. The positive diagonal
    # dominates the shear terms, so the grid cannot fold over itself.
    for values in (ymap, xmap.T):
        step = np.diff(values, axis=0)
        if step.min() < 0.69 or step.max() > 1.31 or np.abs(np.diff(values, axis=1)).max() > 0.42:
            return None
    if (
        np.max(np.abs(ymap - np.arange(h, dtype=np.float32)[:, None])) < 1
        and np.max(np.abs(xmap - np.arange(w, dtype=np.float32))) < 1
    ):
        return None
    return BackwardMap(xmap, ymap)
