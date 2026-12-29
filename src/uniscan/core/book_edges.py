"""Remove exposed backing around an already straightened book page."""

from __future__ import annotations

import cv2
import numpy as np


def _runs(valid: np.ndarray, gap: int) -> np.ndarray:
    """Bridge short holes in a patterned edge, keeping separate marks separate."""
    joined = cv2.morphologyEx(
        valid.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8)
    )
    return np.flatnonzero(np.diff(np.r_[0, joined[0], 0])).reshape(-1, 2)


def _pale_field(strip: np.ndarray, paper: int, unit: float) -> int:
    # Sometimes the desk is almost as light as the paper. Require a wide,
    # nearly ink-free outer field and a distinct step back to clean paper.
    if paper < 235:
        return 0
    sample = strip[:, :: max(1, round(unit / 3))]
    middle = sample[:, sample.shape[1] // 8 : -sample.shape[1] // 8]
    profile = np.percentile(middle, 15, axis=1)
    if np.median(profile[: round(5 * unit)]) > paper - 7:
        return 0
    step = round(unit)
    for edge in range(7 * step, len(strip) - 3 * step, step):
        if (
            # A different resampling pass can brighten a few scan lines.
            # Confirm the field against the original before clearing it.
            np.percentile(profile[step : edge - step], 95) <= paper - 3
            and np.median(profile[edge : edge + step]) >= paper - 2
            and np.mean(middle[:edge] < paper - 70) < 0.003
            and np.mean(middle[edge : edge + 3 * step] < paper - 45) < 0.003
        ):
            return edge + 3 * step
    return 0


def _backing_edge(
    source: np.ndarray, strip: np.ndarray, limit: int, unit: float
) -> np.ndarray | int:
    """Confirm a pale band against the photograph before paper normalization.

    An average 'almost empty' strip can still contain a small inscription.
    Follow a strong desk-to-paper transition in the original, otherwise only
    clear a smooth neutral field with no local stroke, even at the corners.
    """
    raw = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY) if source.ndim == 3 else source
    step = max(1, round(unit))
    middle = limit // 2
    outside = float(np.median(raw[step:middle]))
    inside = float(np.median(raw[limit : limit + step]))
    if outside < 130 and inside - outside > 65:
        # A deskew wedge may precede the desk. Start within the backing
        # and stop as soon as the paper is visible in each column.
        level = outside + 0.75 * (inside - outside)
        surface = cv2.blur(raw[middle:limit], (step | 1, 3)) >= level
        transition = np.argmax(surface, axis=0) + middle
        return np.where(surface.any(axis=0), transition, limit)

    field = strip[:limit]
    kernel = np.ones((2 * step + 1, 2 * step + 1), np.uint8)
    if cv2.morphologyEx(field, cv2.MORPH_BLACKHAT, kernel).max() > 3:
        return 0
    if source.ndim == 3 and np.ptp(source[:limit], axis=2).max() > 12:
        return 0
    return limit


def _contour(strip: np.ndarray, paper: int, unit: float) -> np.ndarray:
    """Look inward from one side. All distances scale with 1% of the short side."""
    height, width = strip.shape
    depth = np.zeros(width, dtype=int)
    dark = strip < paper - (28 if paper > 224 else 62)
    # Allow for slope when measuring support parallel to the edge.
    radius = round(0.13 * unit)
    spread = cv2.dilate(dark.astype(np.uint8) * 255, np.ones((2 * radius + 1, 1), np.uint8))
    support = cv2.blur(spread, (round(2.2 * unit) | 1, 1), borderType=cv2.BORDER_REPLICATE)
    solid = cv2.morphologyEx(
        (support > 160).astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((round(0.65 * unit) | 1, 1), np.uint8),
    )
    # The first run may start after a white wedge left by deskew.
    start = solid.argmax(axis=0)
    rows = np.arange(height)[:, None]
    end = ((rows >= start) & (solid == 0)).argmax(axis=0)
    inside = (rows >= start) & (rows < end)
    score = np.where(inside, support, 0).max(axis=0)
    valid = (end > start) & (start < 9 * unit)
    for a, b in _runs(valid, round(7 * unit) | 1):
        good = valid[a:b]
        if b - a < 9 * unit or good.mean() < 0.65 or np.mean(score[a:b][good] > 228) < 0.4:
            continue
        pos = np.flatnonzero(good) + a
        outer, inner = start[pos], end[pos]
        thickness = (inner - outer - 2 * radius) / unit
        thin, typical, wide = np.percentile(thickness, (10, 50, 90))
        long = b - a > 0.68 * width
        # Reject isolated writing, rules and rectangular blocks. A short
        # trace must taper into a corner, a broad one must span the page.
        if not long and (min(a, width - b) > 9 * unit or wide - thin < 0.4 or typical > 9):
            continue
        if np.percentile(outer, 12) > unit * (2.8 if long else 1.65) or wide < 0.37:
            continue
        if paper < 220 and b - a < width * 0.38:
            continue
        if typical < 0.48 and wide - thin < 0.32 and (not long or np.ptp(outer) < unit * 0.7):
            continue
        low = np.where(inside[:, a:b], strip[:, a:b], 255).min(axis=0)[good]
        bold = np.median(low) < 149
        # A straight strip has an exact stopping point even at touching ink.
        peak = int(np.bincount(inner).argmax())
        if np.mean(inner == peak) > 0.53:
            if b - a < 0.9 * width or np.percentile(outer, 10) > 0.4 * unit:
                continue
            depth[a:b] = np.maximum(depth[a:b], peak - radius)
            continue
        if not long and np.ptp(outer) > unit * 4:
            # Do not let an adjacent heading extend a corner into the page.
            near = outer < np.percentile(outer, 10) + unit * 3
            pos, outer, inner = pos[near], outer[near], inner[near]
            a, b = pos[0], pos[-1] + 1

        if bold or (long and typical < 0.45):
            # Follow the interrupted inner edge of a patterned backing.
            texture = cv2.morphologyEx(
                (support[:, a:b] > 50).astype(np.uint8),
                cv2.MORPH_CLOSE,
                np.ones((round(2.6 * unit) | 1, 1), np.uint8),
            )
            last = ((rows >= start[a:b]) & (texture == 0)).argmax(axis=0)[pos - a]
            inner = np.maximum(inner, np.minimum(last, inner + round(4 * unit)))
        else:
            # Shadows can merge with the last letters of a line.
            inner = np.minimum(inner, outer + round(1.45 * unit))

        # A local quantile follows the page curve without following a glyph
        # protruding from the band (e.g. a page number touching a black border).
        points = np.arange(a, b, max(1, round(unit)))
        windows = np.searchsorted(pos, [points - 5 * unit, points + 5 * unit])
        curve = [np.percentile(inner[lo:hi], 45 if bold else 18) for lo, hi in windows.T if lo < hi]
        points = points[windows[0] < windows[1]]
        if len(points) < 2:
            continue
        left = 0 if a < (21 if long else 13) * unit else max(0, a - round(unit))
        right = width if width - b < (21 if long else 13) * unit else min(width, b + round(unit))
        edge = np.rint(np.interp(np.arange(left, right), points, curve)).astype(int)
        if bold:
            edge += round(0.55 * unit)
            # Back up where ink continues onto the sheet.
            ink = strip[:, left:right] < paper - 80
            touches = (ink & (rows >= edge) & (rows < edge + unit)).any(axis=0)
            touches = (
                cv2.dilate(touches.astype(np.uint8)[None], np.ones((1, round(unit) | 1), np.uint8))[
                    0
                ]
                > 0
            )
            edge[touches] -= round(0.9 * unit)
        elif typical < 0.45:
            # Keep fine marks extending from a nearly straight binding.
            limit = np.polyval(np.polyfit(points, curve, 1), np.arange(left, right))
            edge = np.minimum(edge, limit.round().astype(int)) - radius
        depth[left:right] = np.maximum(depth[left:right], edge)
    return depth


def _limit_solid_band(pixels: np.ndarray, edge: np.ndarray, step: int) -> np.ndarray:
    """Keep the first change in ink or colour next to a solid, curved spine."""
    depth = int(edge.max())
    if depth < step:
        return edge
    sample = pixels[:step, ::step]
    low, high = np.percentile(sample, (10, 90), axis=(0, 1))
    if np.max(high) > 185 or np.max(high - low) > 20:
        return edge
    # A smooth fitted curve can follow a neighbouring stamp across a tiny
    # white gap. Stop each column at the first pixel unlike the backing.
    strip = np.ascontiguousarray(pixels[:depth])
    matching = cv2.inRange(strip, np.atleast_1d(low - 10), np.atleast_1d(high + 10))
    different = matching == 0
    return np.minimum(edge, np.where(different.any(axis=0), different.argmax(axis=0), depth))


def _finish_corner(before: np.ndarray, after: np.ndarray, unit: float) -> None:
    """Resolve the tiny wedge where two independently fitted backing edges meet."""
    side = round(unit * 14)
    if side < 48:
        return
    before = before[:side, :side]
    target = after[:side, :side]
    gray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY) if target.ndim == 3 else target
    removed = (gray == 255) & (before < 135)
    if removed.sum() < unit**2:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray < 160).astype(np.uint8))
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (
            0.7 * unit < min(w, h) <= max(w, h) < 3 * unit
            and max(x, y) < 8 * unit
            and 0.30 < area / (w * h) < 0.77
        ):
            continue
        # A detached dot, marginal note or stamp must not be interpreted
        # as backing. Require dark support already removed on BOTH sides.
        region = labels == label
        reach = max(2, round(unit / 4))
        above = np.roll(region, -reach, axis=0) & ~region
        left = np.roll(region, -reach, axis=1) & ~region
        if min(x, y) < reach or not all(removed[edge].mean() > 0.65 for edge in (above, left)):
            continue
        if target.ndim == 3 and np.percentile(np.ptp(target[region], axis=1), 95) > 45:
            continue
        target[region] = 255


def clean_book_edges(image: np.ndarray, *, source: np.ndarray | None = None) -> np.ndarray:
    """Whiten confident outside bands on an 8-bit grayscale or BGR book page."""
    if (
        image.dtype != np.uint8
        or image.ndim not in (2, 3)
        or (image.ndim == 3 and image.shape[2] != 3)
        or min(image.shape[:2]) < 96
    ):
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    unit = min(h, w) / 100
    step = max(1, round(unit / 4))
    center = gray[h // 4 : 3 * h // 4 : step, w // 4 : 3 * w // 4 : step]
    paper = int(np.percentile(center, 80))
    result = image.copy()
    if paper < 165 or np.mean(center >= paper - 30) < 0.5:
        return result
    for side in range(4):
        strip = np.ascontiguousarray(np.rot90(gray, side)[: round(23 * unit)])
        edge = _contour(strip, paper, unit)
        edge = _limit_solid_band(np.rot90(image, side), edge, round(unit))
        limit = _pale_field(strip, paper, unit)
        if limit:
            original = np.rot90(image if source is None else source, side)[: len(strip)]
            edge = np.maximum(edge, _backing_edge(original, strip, limit, unit))
        target = np.rot90(result, side)[: edge.max()]
        target[np.arange(len(target))[:, None] < edge] = 255
    for side in range(4):
        _finish_corner(np.rot90(gray, side), np.rot90(result, side), unit)
    return result
