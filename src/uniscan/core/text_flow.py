"""Estimate a bounded vertical warp from short segments of printed lines.

A complete baseline rarely survives a sharp curl or a narrow print column.
Measure the tilt of adjacent words, integrate their slopes across each band
and interpolate between bands. This can follow both sides of an open book
without assuming a split or fitting a single curve to the whole page.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import BackwardMap
from .page_curl import _traces


def _profiles(mask: np.ndarray, columns: int) -> np.ndarray:
    ink = (
        cv2.resize(mask, (columns, mask.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32)
        / 255
    )
    return cv2.GaussianBlur(ink, (1, 0), 1.15) - cv2.GaussianBlur(ink, (1, 0), 5)


def alignment_score(mask: np.ndarray) -> float:
    """Contrast retained when projecting across words on a separate, coarser grid."""
    profiles = _profiles(mask, 14 * 12).reshape(len(mask), 14, 12)
    total = np.sum(profiles**2)
    if total < 1e-4:
        return 0.0
    return float(12 * np.sum(profiles.mean(axis=2) ** 2) / total)


def _letter_support(mask: np.ndarray, nx: int, ny: int) -> np.ndarray | None:
    h, w = mask.shape
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    _, _, cw, ch, area = stats[1:].T
    letters = (
        (cw > 1)
        & (cw <= w * 0.055)
        & (ch >= 4)
        & (ch < h * 0.05)
        & (area > 7)
        & (area < 0.9 * cw * ch)
    )
    if letters.sum() < 180:
        return None
    x, y = centres[1:][letters].T
    density = np.histogram2d(y, x, bins=(ny, nx), range=((0, h), (0, w)))[0].astype(np.float32)
    mass = cv2.boxFilter(density, -1, (7, 1), normalize=False)
    return np.clip((mass - 2) / 6, 0, 1)


def _slopes(mask: np.ndarray, support: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the slope that best aligns seven adjacent strips at each location."""
    ny, nx = support.shape
    step = mask.shape[1] / nx
    profile = _profiles(mask, nx)
    bins = np.linspace(-0.60, 0.60, 31, dtype=np.float32)
    energy = cv2.resize(cv2.blur(profile**2, (7, 1)), (nx, ny), interpolation=cv2.INTER_AREA)
    # Replicating the frame would add false evidence from the first/last row.
    # Pad once, then use views for all six neighbours at all slopes.
    pad = round(1.8 * step) + 1
    padded = np.pad(profile, ((pad, pad), (3, 3)))
    energies = []
    for slope in bins:
        proj = profile.copy()
        for j in (-3, -2, -1, 1, 2, 3):
            start = pad + round(j * step * slope)
            proj += padded[start : start + len(profile), 3 + j : 3 + j + nx]
        energies.append(cv2.resize(proj**2, (nx, ny), interpolation=cv2.INTER_AREA) / 49)
    energies = np.array(energies) / np.maximum(energy, 0.00001)
    scores = energies.max(axis=0)
    peak = energies.argmax(axis=0)
    angles = bins[peak]
    k = np.clip(peak, 1, len(bins) - 2)
    prev = np.take_along_axis(energies, (k - 1)[None], axis=0)[0]
    nxt = np.take_along_axis(energies, (k + 1)[None], axis=0)[0]
    angles += np.clip(
        0.02 * (nxt - prev) / np.maximum(0.0001, 2 * scores - prev - nxt), -0.02, 0.02
    )
    prominence = scores - np.median(energies, axis=0)
    weights = np.minimum(scores - 0.27, prominence - 0.08) * np.minimum(1, energy / 0.003) * support
    weights[(abs(angles) > 0.58) | (weights < 0.06)] = 0
    weights[:, :3] = weights[:, -3:] = 0
    return angles, weights


def _smooth(values: np.ndarray, sx: float, sy: float) -> np.ndarray:
    return cv2.GaussianBlur(values, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE)


def _refine_rows(mask: np.ndarray, target: np.ndarray) -> None:
    """Use agreeing long rows to bridge gaps such as dotted entry leaders."""
    data = _traces(mask)
    if data is None:
        return
    h, w = mask.shape
    ny, nx = target.shape
    x, traces = data
    centres = np.nanmedian(traces, axis=1)
    grid = (np.arange(nx) + 0.5) * w / nx
    for i in range(ny):
        rows = traces[abs(centres - (i + 0.5) * h / ny) < 0.17 * h]
        if len(rows) < 5:
            continue
        support = np.isfinite(rows).sum(axis=0) >= max(4, 0.6 * len(rows))
        xs = x[support]
        if len(xs) < 16 or np.diff(xs).max() > w * 0.12:
            continue
        mid = support & (x > 0.4 * w) & (x < 0.65 * w)
        rows = rows[np.isfinite(rows[:, mid]).sum(axis=1) >= 4]
        if len(rows) < 5:
            continue
        offsets = rows[:, support] - np.nanmedian(rows[:, mid], axis=1)[:, None]
        if not np.all(np.isfinite(offsets).any(axis=0)):
            continue
        obs = np.nanmedian(offsets, axis=0)
        smooth = cv2.GaussianBlur(obs[None], (5, 1), sigmaX=1, borderType=cv2.BORDER_REPLICATE)[0]
        if np.median(np.nanmedian(np.abs(offsets - smooth), axis=1)) > 0.005 * h:
            continue
        if np.max(abs(np.diff(smooth) / np.diff(xs))) > 0.44:
            continue
        correction = np.interp(grid, xs, smooth) - target[i]
        # Hold the centre in place. Fade back to local measurements where
        # only a few rows reach the edge of the print area.
        weight = np.clip((np.minimum(grid - xs[0], xs[-1] - grid) / w + 0.1) / 0.115, 0, 1)
        target[i] += (correction - np.median(correction[weight >= 0.85])) * weight


def estimate_flow(mask: np.ndarray) -> np.ndarray | None:
    """Return displacement knots in fractions of image height, or abstain."""
    h, w = mask.shape
    if min(h, w) < 440 or not 0.46 < h / w < 2.35:
        return None
    nx, ny = (128 if w > 860 else 96), 16
    support = _letter_support(mask, nx, ny)
    if support is None:
        return None
    angles, weights = _slopes(mask, support)
    if np.count_nonzero(weights) < nx * 2:
        return None
    # Reject isolated strokes and picture edges that disagree with nearby lines.
    guess = _smooth(angles * weights, 3, 0.8) / np.maximum(_smooth(weights, 3, 0.8), 0.00001)
    weights *= np.clip((0.22 - abs(angles - guess)) / 0.14, 0, 1)
    density = _smooth(weights, 2.6, 0.85)
    fits = _smooth(angles * weights, 2.6, 0.85) / np.maximum(density, 0.00001)
    valid = density > 0.067
    anchors = np.flatnonzero(valid.sum(axis=1) >= 0.20 * nx)
    if len(anchors) < 5 or np.ptp(anchors) < 6:
        return None
    measured = fits[valid]
    # A single common slope is a job for deskew. Require clear variation
    # across the page, or a substantial bend within several individual bands.
    spread = np.percentile(np.abs(measured - np.median(measured)), 80)
    if spread < 0.06:
        spans = [np.ptp(np.percentile(fits[i][valid[i]], [10, 90])) for i in anchors]
        if np.percentile(spans, 70) < 0.15:
            return None
    slopes = fits * np.clip((density - 0.015) / 0.08, 0, 1)
    offsets = (np.cumsum(slopes, axis=1) - 0.5 * slopes) * w / nx
    offsets = offsets[anchors]
    offsets -= np.average(offsets, weights=density[anchors], axis=1)[:, None]
    # Blank bands carry no evidence of a sudden change in paper shape.
    target = np.stack([np.interp(np.arange(ny), anchors, row) for row in offsets.T], axis=1)
    _refine_rows(mask, target)
    grid = _smooth(target, 1, 1.05).astype(np.float32) / h
    peak = np.max(np.abs(grid))
    if not 0.008 <= peak <= 0.09:
        return None
    if np.max(np.abs(np.diff(grid, axis=0))) * ny > 0.41:
        return None
    if np.max(np.abs(np.diff(grid, axis=1))) * nx * h / w > 0.55:
        return None
    return grid


def flow_map(grid: np.ndarray, size: tuple[int, int]) -> BackwardMap:
    """Keep x unchanged, both end rows fixed, and every vertical step positive."""
    w, h = size
    offsets = cv2.resize(grid, size, interpolation=cv2.INTER_LINEAR)
    offsets *= h
    y = np.arange(h, dtype=np.float32)[:, None]
    bound = np.minimum(y, h - 1 - y) * 0.34
    if h > w:
        # A cropped portrait leaf often has a thin dark backing above the
        # header. Ease the correction through that margin only if doing so
        # cannot introduce excessive stretching or compression.
        n = int(np.ceil(0.13 * h))
        ramp = y[:n] / (0.13 * h)
        for side in (offsets, offsets[::-1]):
            feathered = side[: n + 1].copy()
            feathered[:n] *= ramp
            np.clip(feathered, -bound[: n + 1], bound[: n + 1], out=feathered)
            if np.max(np.abs(np.diff(feathered, axis=0))) <= 0.41:
                side[:n] = feathered[:n]
    np.clip(offsets, -bound, bound, out=offsets)
    offsets += y
    return BackwardMap(np.broadcast_to(np.arange(w, dtype=np.float32), offsets.shape), offsets)
