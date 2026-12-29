"""Detect a one-sided binding curl from long printed lines without a global polynomial."""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import BackwardMap


@dataclass(frozen=True)
class PageCurl:
    side: str
    line_count: int
    # Positions and vertical displacements in the analysis raster.
    x: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    shape: tuple[int, int]
    reference_error: float

    def grid(self, size: tuple[int, int]) -> BackwardMap:
        width, height = size
        h, w = self.shape
        xs = np.linspace(0, w - 1, width)
        top, bottom = [
            (np.interp(xs, self.x, row) * ((height - 1) / (h - 1))).astype(np.float32)
            for row in (self.top, self.bottom)
        ]
        # Preserve the frame, including a folio or a note outside the text block.
        # Taper to zero beyond the last detected letter near the spine.
        end = self.x[0] if self.side == "left" else w - 1 - self.x[-1]
        distance = xs if self.side == "left" else w - 1 - xs
        fade = np.clip(distance / max(end, 1), 0, 1).astype(np.float32)
        top *= fade
        bottom *= fade
        y = np.linspace(0, 1, height, dtype=np.float32)
        gain = np.minimum(1, np.minimum(y, 1 - y) / 0.10)
        values = (gain * (1 - y))[:, None] * top
        values += (gain * y)[:, None] * bottom
        values += np.arange(height, dtype=np.float32)[:, None]
        xx = np.broadcast_to(np.arange(width, dtype=np.float32), values.shape).copy()
        return BackwardMap(xx, values)


def _column_centres(rows: np.ndarray, bins: np.ndarray, step: float) -> np.ndarray:
    """Interpolate the 12th and 88th percentiles for all occupied bins at once."""
    counts = np.bincount(bins, minlength=32)
    starts = np.cumsum(counts) - counts
    valid = counts >= max(5, step * 0.5)
    ordered = rows[np.lexsort((rows, bins))]
    ranks = (counts[valid] - 1) * np.array([[0.12], [0.88]])
    lo = ranks.astype(int)
    hi = np.ceil(ranks).astype(int)
    base = starts[valid]
    low, high = ordered[base + lo] * (1 - (ranks - lo)) + ordered[base + hi] * (ranks - lo)
    trace = np.full(32, np.nan)
    trace[valid] = np.where(high - low >= 2, (low + high) / 2, np.nan)
    return trace


def _traces(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    h, w = mask.shape
    # Horizontal closing groups words. Restrict observations to the original
    # ink of each component so neighbouring lines cannot pull a trace away.
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, max(9, w // 28)), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    step = w / 32
    tracks = []
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        if width < 0.56 * w or not 4 <= height <= 0.09 * h:
            continue
        if y < 0.06 * h or y + height > 0.94 * h:
            continue
        crop = np.s_[y : y + height, x : x + width]
        rows, cols = np.nonzero((labels[crop] == label) & (mask[crop] > 0))
        if len(cols) < width or len(cols) > 0.72 * height * width:
            continue
        # Reject rules and dense pictures. Each band should contain letters
        # separated by spaces, with approximately consistent glyph heights.
        occupied = np.bincount(cols, minlength=width) > 0
        if occupied.mean() > 0.95 or np.count_nonzero(np.diff(occupied)) < 14:
            continue
        bins = ((cols + x) / step).astype(int)
        trace = _column_centres(rows, bins, step) + y
        if np.isfinite(trace).sum() >= 17:
            tracks.append(trace)
    if len(tracks) < 6:
        return None
    data = np.asarray(tracks)
    return (np.arange(32) + 0.5) * step, data[np.argsort(np.nanmedian(data, axis=1))]


def _predict(y: np.ndarray, residuals: np.ndarray) -> np.ndarray:
    """Robustly interpolate between the upper and lower lines at each column."""
    split = len(y) // 2
    low, high = np.median(y[:split]), np.median(y[split:])
    slope = (np.median(residuals[split:], axis=0) - np.median(residuals[:split], axis=0)) / (
        high - low
    )
    offset = np.median(residuals - y[:, None] * slope, axis=0)
    return np.stack((offset, offset + slope))


def _fit(x: np.ndarray, traces: np.ndarray, shape: tuple[int, int], side: str) -> PageCurl | None:
    h, w = shape
    if side == "right":
        traces = traces[:, ::-1]
    # Estimate skew only on the far, normally flat part of the leaf.
    ref = (x >= 0.43 * w) & (x <= 0.91 * w)
    residuals = []
    positions = []
    reference_errors = []
    for row in traces:
        valid = np.isfinite(row)
        use = ref & valid
        if use.sum() < 9 or not np.any(valid & (x < 0.24 * w)):
            continue
        slope, intercept = np.polyfit(x[use], row[use], 1)
        if abs(slope) > 0.15:
            continue
        residual = row - (x * slope + intercept)
        if np.median(np.abs(residual[use])) > max(1.6, h * 0.0016):
            continue
        positions.append(float(np.median(row[use])) / (h - 1))
        residuals.append(residual)
        reference_errors.append(np.median(np.abs(residual[use])))
    if len(positions) < 6:
        return None
    y = np.asarray(positions)
    if np.ptp(y) < 0.35 or np.median(y[len(y) // 2 :]) - np.median(y[: len(y) // 2]) < 0.14:
        return None
    r = np.asarray(residuals)
    # A missing word is not evidence that the paper suddenly became flat.
    # Require shared support at the edge, then fill only short internal gaps.
    valid_cols = (np.isfinite(r).sum(axis=0) >= max(5, 0.65 * len(y))) & (x < 0.49 * w)
    indices = np.flatnonzero(valid_cols)
    if len(indices) < 8 or x[indices[0]] > 0.20 * w or np.diff(indices).max() > 2:
        return None
    start = indices[0]
    stop = 16
    keep = np.isfinite(r[:, start]) & (np.isfinite(r[:, start:stop]).mean(axis=1) > 0.75)
    if keep.sum() < 6:
        return None
    y = y[keep]
    if np.ptp(y) < 0.35 or np.median(y[len(y) // 2 :]) - np.median(y[: len(y) // 2]) < 0.14:
        return None
    xs = x[start:stop]
    values = np.stack([np.interp(xs, x[np.isfinite(a)], a[np.isfinite(a)]) for a in r[keep]])
    # Validate on interleaved rows held out of each fit. A correction that only
    # follows glyph noise, a doodle or one bent heading will not generalise.
    held_out = np.zeros_like(values)
    for parity in (0, 1):
        # Alternating pairs avoid separating odd/even indents or font styles.
        train = np.isin(np.arange(len(y)) % 4, (0, 3)) == bool(parity)
        if np.ptp(y[train]) < 0.20:
            return None
        a, b = _predict(y[train], values[train])
        held_out[~train] = a + (b - a) * y[~train, None]
    error = np.mean(np.abs(values - held_out), axis=1)
    raw = np.mean(np.abs(values), axis=1)
    if np.median(error) > 0.65 * np.median(raw) or np.mean(error < raw) < 0.70:
        return None
    curves = _predict(y, values)
    profiles = []
    for trace in curves:
        # The correction decays towards the centre and cannot acquire a second
        # crest. Limit the displacement to avoid compressing marginal content.
        sign = np.sign(trace[0])
        smooth = cv2.GaussianBlur(
            trace[None, :], (5, 1), sigmaX=0.85, borderType=cv2.BORDER_REPLICATE
        )[0]
        if abs(trace[0]) < max(2, h * 0.002):
            profiles.append(np.zeros(len(xs)))
            continue
        monotone = np.minimum.accumulate(np.maximum(sign * smooth, 0))
        monotone -= monotone[-1]
        if (
            monotone[0] > min(0.028 * h, 0.54 * xs[0])
            or np.max(np.abs(np.diff(monotone) / np.diff(xs))) > 0.48
            or np.mean(np.abs(trace - sign * monotone)) > max(2, 0.18 * monotone[0])
        ):
            return None
        profiles.append(sign * monotone)
    top, bottom = profiles
    # A small tilt measured at the wrong end can look like a shallow curl.
    # Only trust such weak bends if the reference text is unusually flat.
    reference_error = float(np.median(reference_errors))
    minimum_peak = max(3, h * 0.004, 13 * reference_error)
    if max(abs(top[0]), abs(bottom[0])) < minimum_peak:
        return None
    predicted = top + (bottom - top) * y[:, None]
    if np.median(np.mean(np.abs(values - predicted), axis=1)) > 0.7 * np.median(raw):
        return None
    if side == "right":
        xs, top, bottom = w - 1 - xs[::-1], top[::-1], bottom[::-1]
    return PageCurl(side, len(y), xs, top, bottom, shape, reference_error)


def detect_page_curl(mask: np.ndarray) -> PageCurl | None:
    """Return one unambiguous binding side or leave the general rectifier in charge."""
    h, w = mask.shape
    if min(h, w) < 280 or not 0.94 < h / w < 2.35:
        return None
    traces = _traces(mask)
    if traces is None:
        return None
    candidates = [
        c for side in ("left", "right") if (c := _fit(*traces, mask.shape, side)) is not None
    ]
    if len(candidates) == 2:
        # A slope measured inside the curl can masquerade as a bend on
        # the opposite side. Require a clearly flatter reference region.
        a, b = sorted(candidates, key=lambda c: c.reference_error)
        gap = b.reference_error - a.reference_error
        return a if gap > max(0.15, 0.2 * b.reference_error) else None
    return candidates[0] if len(candidates) == 1 else None


def line_error(mask: np.ndarray) -> tuple[float, int]:
    """Measure each printed line separately so opposite bends cannot cancel."""
    data = _traces(mask)
    if data is None:
        return 0.0, 0
    xs, rows = data
    errors = []
    for row in rows:
        valid = np.isfinite(row)
        x, y = xs[valid], row[valid]
        residual = y - np.polyval(np.polyfit(x, y, 1), x)
        errors.append(np.sqrt(np.mean(residual**2)))
    return float(np.median(errors)), len(errors)
