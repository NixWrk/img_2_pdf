"""Residual page deformation using the same editable guides on either axis."""

from __future__ import annotations

import cv2
import numpy as np

from .dewarp import DewarpModel, dewarp_model_backward_map

_FLAT = ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0))


def _ridge(scores, step):
    """Trace one continuous ink stroke, allowing short gaps and intersections."""
    radius = round(0.18 * step) + 1
    moves = np.arange(-radius, radius + 1)
    penalty = np.float32(0.085 * (moves / (step * 0.12)) ** 2)
    costs = np.clip((scores - 23) / 60, 0, 1)
    acc = costs[0]
    history = []
    cols = np.arange(len(acc))
    for band in costs[1:]:
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(acc, radius), len(moves))
        options = windows - penalty
        best = options.argmax(axis=1)
        history.append(best - radius)
        acc = options[cols, best] + band
    x = acc.argmax()
    if acc[x] < len(costs) * 0.59:
        return None
    path = [x]
    for offsets in reversed(history):
        path.append(path[-1] + offsets[path[-1]])
    return np.array(path[::-1])


def _rules(gray):
    """Trace long thin rules. Recheck unaveraged ink between observations."""
    h, w = gray.shape
    step = max(8, round(h / 74))
    ys = np.arange(round(0.09 * h), round(0.91 * h), step)
    side = max(3, round(w * 0.005))
    vertical = cv2.blur(gray, (1, step)).astype(np.float32)
    avg = cv2.blur(vertical, (side, 1))
    response = np.minimum(np.roll(avg, side, axis=1), np.roll(avg, -side, axis=1)) - vertical
    scores = response[ys].copy()
    edge = round(0.045 * w)
    scores[:, :edge] = scores[:, -edge:] = 0
    if np.mean(scores.max(axis=1) > 24) < 0.60:
        return []
    tracks = []
    for _ in range(10):
        path = _ridge(scores, step)
        if path is None:
            break
        scores[np.abs(np.arange(w) - path[:, None]) < side * 3] = 0
        padded = np.pad(path.astype(np.float32), 5, mode="edge")
        smooth = cv2.GaussianBlur(padded, (1, 11), 1.4).ravel()[5:-5]
        if np.std(smooth - path) > 0.8:
            continue
        mid = np.arange(ys[0], ys[-1])
        center = np.rint(np.interp(mid, ys, smooth)).astype(int)
        idx = center[:, None] + np.arange(-2, 3)
        visible = response[mid[:, None], idx].max(axis=1) > 27
        dark = gray[mid[:, None], idx[:, 1:4]].min(axis=1) < 222
        # A stack of exposed leaf edges also yields long dark ridges,
        # but lacks the narrow strip of paper on both sides of a rule.
        shoulders = gray[mid[:, None], center[:, None] + np.array([-side, side])]
        if visible.mean() < 0.89 or dark.mean() < 0.92 or (shoulders < 205).mean() > 0.17:
            continue
        tracks.append((ys, smooth))
        if len(tracks) == 6:
            break
    return tracks


def _text_edges(gray):
    """Use a shared bow only where both justified margins independently support it."""
    from .photo_level import _tracks

    h, w = gray.shape
    lines = [
        (np.mean(y), left, right) for _, y, left, right in _tracks(gray) if right - left > w * 0.52
    ]
    if len(lines) < 20:
        return []
    y, left, right = np.transpose(lines)
    # _tracks reports the bottoms of letters. The margin belongs to the
    # body of the type, otherwise the fit lags the bend by half a glyph.
    mid = y - 0.44 * np.median(np.diff(y))
    yn = (mid / h - 0.5) * 2
    if np.ptp(yn) < 1.26 or np.max(np.diff(yn)) > 0.28:
        return []
    tracks = []
    # Exclude alternating lines from training, including indents and short ends.
    samples = np.linspace(yn[0], yn[-1], 23)
    for edge in (left, right):
        train = np.arange(len(y)) % 2 == 0
        fit = train.copy()
        for _ in range(3):
            if fit.sum() < 8:
                return []
            params = np.polyfit(yn[fit], edge[fit], 2)
            residual = np.abs(edge - np.polyval(params, yn))
            fit = train & (residual <= max(4.0, 2 * np.median(residual[train])))
        if np.mean(residual[~train] < w * 0.006) < 0.75:
            return []
        bend = params[0] * samples**2
        if np.ptp(bend) < 0.009 * w or abs(params[1]) > w * 0.09:
            return []
        tracks.append((h * (samples / 2 + 0.5), np.polyval(params, samples)))
    if np.ptp(tracks[0][1] - tracks[1][1]) > 0.009 * w:
        return []
    return tracks


def _guides(gray, *, text):
    h, w = gray.shape
    # Proofs and placed scans may have a wide empty frame. Look for rules
    # inside it, but keep all coordinates relative to the complete image.
    x, y, width, height = cv2.boundingRect((gray < 230).astype(np.uint8))
    span = w
    if (
        width >= w * 0.6
        and height >= h * 0.6
        and min(x, w - x - width) > w * 0.04
        and min(y, h - y - height) > h * 0.04
    ):
        span = width
        tracks = [(ys + y, xs + x) for ys, xs in _rules(gray[y : y + height, x : x + width])]
    else:
        tracks = _rules(gray)
    if not tracks and text:
        tracks = _text_edges(gray)
    if len(tracks) < 2:
        return None
    curves = []
    bend = 0.0
    for ys, xs in tracks:
        center = float(np.mean(xs))
        linear = np.interp(ys, ys[[0, -1]], xs[[0, -1]])
        bend = max(bend, float(np.max(abs(xs - linear))))
        locations = np.linspace(ys[0], ys[-1], 19)
        offsets = np.interp(locations, ys, xs) - center
        if np.max(abs(offsets)) > 0.055 * w:
            return None
        # Continue the tangent over the short unmeasured ends only.
        knots = np.r_[0, locations, h - 1]
        ends = np.gradient(offsets, locations)
        offsets = np.r_[
            offsets[0] - ends[0] * min(locations[0], h * 0.1),
            offsets,
            offsets[-1] + ends[-1] * min(h - 1 - locations[-1], h * 0.1),
        ]
        curves.append((center / (w - 1), tuple(zip(knots / (h - 1), offsets / w))))
    curves.sort()
    if bend < max(3, span * 0.005) or curves[-1][0] - curves[0][0] < 0.24:
        return None
    # Leave the outer boundary fixed. Bound local compression even where
    # neighboring columns curve in different directions.
    anchors = np.array([0, *(a for a, _ in curves), 1])
    gaps = np.diff(anchors)
    if gaps.min() < 0.025:
        return None
    du = np.array([[v for _, v in pts] for _, pts in curves])
    stretch = np.diff(np.pad(du, ((1, 1), (0, 0))), axis=0) / gaps[:, None]
    if np.max(abs(stretch)) > 0.38:
        return None
    return tuple(curves)


def detect_guides(gray):
    """Fit normalized row/column guides on a bounded preview of one leaf."""
    h, w = gray.shape
    if min(h, w) < 350 or max(h, w) > 2.4 * min(h, w):
        return None
    if max(h, w) > 1500:
        scale = 1300 / max(h, w)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    columns = _guides(gray, text=True)
    rows = _guides(gray.T, text=False)
    if not columns and not rows:
        return None
    return DewarpModel(
        method="textline",
        control_points=rows[len(rows) // 2][1] if rows else _FLAT,
        control_curves=rows,
        column_curves=columns,
        pin_edges=True,
        line_count=len(columns or ()) + len(rows or ()),
    )


def refine_axes(gray, field):
    """Compose on coordinates so letters are resampled only once from the source."""
    from .photo_level import _compose

    proof = (
        gray if field is None else cv2.remap(gray, field, None, cv2.INTER_LINEAR, borderValue=255)
    )
    model = detect_guides(proof)
    if model is None:
        return field
    try:
        correction = dewarp_model_backward_map(proof.shape[::-1], model)
    except ValueError:
        return field
    coords = np.stack((correction.map_x, correction.map_y), axis=2)
    result = _compose(field, coords)
    dx = np.diff(result, axis=1)[:-1]
    dy = np.diff(result, axis=0)[:, :-1]
    area = dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]
    if not np.isfinite(area).all() or np.min(area) < 0.4 or np.max(area) > 2.2:
        return field
    return result
