"""Residual page geometry estimated from printed baselines on a 900 px preview.

Fit a common displacement surface to the bottoms of letters. Each row has
an independent height, even on a multi-column page. Alternate rows test
the fit before we correct the original. This module never draws new ink.
"""

from __future__ import annotations

import cv2
import numpy as np


def _tracks(g):
    """Join adjacent letters, then measure on the unjoined components."""
    h, w = g.shape
    a = (g < 180).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(a)
    x, y, b, d, z = stats[1:].T
    sel = (b >= 2) & (b < 49) & (d >= 5) & (d <= 44) & (z > 10) & (z < 0.92 * b * d)
    if sel.sum() < 30:
        return []
    ch = np.median(d[sel])
    clean = np.r_[False, sel][labels].astype(np.uint8)
    joined = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((1, int(ch * 2.2)), np.uint8))
    _, ids, stats, _ = cv2.connectedComponentsWithStats(joined)
    group = np.zeros(len(x) + 1, int)
    group[labels.ravel()] = ids.ravel()
    out = []
    for label in np.flatnonzero(stats[:, 2] > max(65, ch * 5)):
        if not label:
            continue
        ix = sel & (group[1:] == label) & (d > ch * 0.59) & (d < ch * 1.72)
        if ix.sum() < 5:
            continue
        X = x[ix] + b[ix] / 2
        Y = y[ix] + d[ix]
        if np.ptp(X) < 40:
            continue
        fit = np.polyfit(X, Y, 1)
        error = np.percentile(abs(np.polyval(fit, X) - Y), 75)
        if error > ch * 1.52 or abs(fit[0]) > 0.24:
            continue
        out.append((X, Y, x[ix].min(), (x[ix] + b[ix]).max()))
    return sorted(out, key=lambda item: np.mean(item[1]))


def caption_slope(page: np.ndarray) -> float:
    """For sparse plates, only rotate if at least three long captions agree."""
    h, w = page.shape[:2]
    preview = cv2.resize(page, (760, round(h * 760 / w)), interpolation=cv2.INTER_AREA)
    rows = _tracks(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))
    lines = []
    for x, y, *_ in rows:
        if lines and abs(np.mean(lines[-1][1]) - np.mean(y)) < 8:
            ax, ay = lines.pop()
            x, y = np.r_[ax, x], np.r_[ay, y]
        lines.append((x, y))
    slopes = []
    for x, y in lines:
        if len(x) < 8 or np.ptp(x) < 240:
            continue
        line = np.polyfit(x, y, 1)
        if np.median(abs(np.polyval(line, x) - y)) < 2.8:
            slopes.append(line[0])
    if len(slopes) < 3:
        return 0.0
    slope = float(np.median(slopes))
    if not 0.011 < abs(slope) < 0.05 or np.mean(abs(np.array(slopes) - slope) < 0.011) < 0.72:
        return 0.0
    return slope


def _basis(u, n):
    # Cubic uniform spline with linear extensions at the ends.
    t = u[:, None] * (n - 1)
    r = np.abs(t - np.arange(-1, n + 1))
    a = (np.maximum(2 - r, 0) ** 3 - 4 * np.maximum(1 - r, 0) ** 3) / 6
    a[:, 1] += 2 * a[:, 0]
    a[:, 2] -= a[:, 0]
    a[:, -2] += 2 * a[:, -1]
    a[:, -3] -= a[:, -1]
    return a[:, 1:-1]


def _fit(tracks, shape, nx, ny=4):
    # Penalize alternating bends and sudden changes between rows. The
    # surface is pinned to zero displacement at the horizontal centre.
    h, w = shape
    lengths = [len(x) for x, y, *_ in tracks]
    x = np.concatenate([x for x, y, *_ in tracks])
    y = np.concatenate([y for x, y, *_ in tracks]).astype(float)
    bx = _basis(x / w, nx) - _basis(np.array([0.5]), nx)
    by = _basis(y / h, ny)
    design = (by[:, :, None] * bx[:, None, :]).reshape(len(x), -1)
    group = np.repeat(np.arange(len(lengths)), lengths)
    starts = np.cumsum(lengths) - lengths
    identity = np.eye(ny * nx).reshape(ny, nx, -1)
    terms = [
        (np.diff(identity, 2, axis=1), 0.26),
        (np.diff(identity, 2, axis=0), 0.21),
        (np.diff(identity, axis=1), 0.002),
        (np.diff(np.diff(identity, axis=0), axis=1), 0.025),
    ]
    reg = np.eye(ny * nx) * 0.0001
    for term, k in terms:
        a = term.reshape(-1, nx * ny)
        reg += k * (a.T @ a)
    weights = np.ones(len(x))

    def avg(a):
        return (
            np.add.reduceat(a * weights[:, None], starts, axis=0)
            / np.add.reduceat(weights, starts)[:, None]
        )[group]

    # Eliminate row intercepts by centring both sides of the system.
    # Reweight outliers (descenders, dots and punctuation) at each pass.
    for tol in (9, 4, 2, 1.3, 1):
        A = design - avg(design)
        b = y - avg(y[:, None])[:, 0]
        normal = np.linalg.solve(A.T @ (A * weights[:, None]) + reg, A.T @ (weights * b))
        err = A @ normal - b
        weights = 1 / (1 + (err / tol) ** 2) ** 0.63
    return normal.reshape(ny, nx)


def _field(knots, h, w):
    ny, nx = knots.shape
    dx = _basis(np.linspace(0, 1, w), nx) - _basis(np.array([0.5]), nx)
    dy = _basis(np.linspace(0, 1, h), ny)
    return np.float32((dy @ knots) @ dx.T)


def _margin(rows, shape, right):
    h, w = shape
    points = [
        (np.mean(y), w - x1 if right else x0)
        for x, y, x0, x1 in rows
        if x1 - x0 > 0.21 * w and (w - x1 if right else x0) < 0.36 * w
    ]
    if len(points) < 8:
        return
    yn, dist = np.transpose(points)
    t = yn - h * 0.5
    # find a supported line with few words outside it
    slopes = np.linspace(-0.19, 0.19, 153)
    base = dist[:, None] - slopes[None, :] * t[:, None]
    level = np.percentile(base, 15, axis=0)
    err = base - level
    accepted = np.abs(err) < 9
    score = (accepted * np.clip(1 - abs(err) / 16, 0, 1)).sum(0) - 0.5 * (err < -11).sum(0)
    j = score.argmax()
    sel = accepted[:, j]
    if sel.sum() < max(5, 0.40 * len(points)) or np.ptp(t[sel]) < 0.37 * h:
        return
    slope, pos = np.polyfit(t[sel], dist[sel], 1)
    if abs(slope) < 0.004:
        slope = 0.0
    if abs(slope) > 0.19:
        return
    return (w - pos if right else pos), (-slope if right else slope)


def _rules(gray):
    """Support a sparse margin with a continuous printed header or footer rule."""
    h, w = gray.shape
    _, ls, stats, _ = cv2.connectedComponentsWithStats((gray < 171).astype(np.uint8))
    for idx, (x, y, b, d, z) in enumerate(stats[1:], 1):
        if (
            b < 0.63 * w
            or d > 0.12 * h
            or min(y, h - y - d) < 6
            or (y > 0.17 * h and y + d < 0.83 * h)
        ):
            continue
        band = ls[y : y + d, x : x + b] == idx
        thick = band.sum(axis=0)
        if min(thick) < 1 or np.percentile(thick, 95) > 16:
            continue
        mid = y + (band.argmax(0) + d - 1 - band[::-1].argmax(0)) * 0.5
        if np.max(abs(np.diff(mid[::8]))) > 4:
            continue
        yield (x + np.arange(0, b, 9), mid[::9], x, x + b)


def _errors(rows, shape, knots=None):
    h, w = shape
    lengths = [len(x) for x, *_ in rows]
    x = np.concatenate([x for x, *_ in rows])
    y = np.concatenate([y for _, y, *_ in rows]).astype(float)
    if knots is not None:
        ny, nx = knots.shape
        bx = _basis(x / w, nx) - _basis(np.array([0.5]), nx)
        by = _basis(y / h, ny)
        y -= (bx * (by @ knots)).sum(axis=1)
    lines = np.split(y, np.cumsum(lengths)[:-1])
    return np.array([np.percentile(abs(d - np.median(d)), 65) for d in lines])


def _validated(rows, gray):
    if len(rows) < 8 or sum(len(x) for x, *_ in rows) < 100:
        return
    h, w = gray.shape
    if np.ptp([np.mean(y) for _, y, *_ in rows]) < 0.31 * h:
        return
    weights = np.array([np.ptp(x) for x, *_ in rows])

    def score(vals):
        return float(np.average(np.minimum(vals, 26), weights=weights))

    base = _errors(rows, gray.shape)
    before = score(base)
    if before < 1.25:
        return
    best = before
    resolution = None
    # Only use a fine grid if the coarse one leaves a measurable bend.
    for nx in [11, 29]:
        residuals = np.empty_like(base)
        for fold in [0, 1]:
            fit = _fit(rows[fold::2], gray.shape, nx)
            residuals[1 - fold :: 2] = _errors(rows[1 - fold :: 2], gray.shape, fit)
        after = score(residuals)
        if after < best * 0.87 and after < before - 0.32 and np.mean(residuals > base + 1.5) < 0.2:
            best = after
            resolution = nx
        if after < 1.2:
            break
    if resolution is None:
        return
    model = _fit(rows, gray.shape, resolution)
    # Printed lines may help at the ends, but must agree with the text.
    for rule in _rules(gray):
        if _errors([rule], gray.shape, model)[0] < 8:
            trial = _fit([*rows, rule], gray.shape, resolution)
            if score(_errors(rows, gray.shape, trial)) < best + 0.2:
                model = trial
    return model


def _horizontal(rows, shape):
    left = _margin(rows, shape, False)
    right = _margin(rows, shape, True)
    h, w = shape
    if not left or not right:
        return np.zeros(w, np.float32)
    lo, ls = left
    hi, rs = right
    if hi - lo < w * 0.46 or abs(ls - rs) * h > 0.34 * (hi - lo):
        return np.zeros(w, np.float32)
    return np.interp(np.arange(w), [lo, hi], [ls, rs]).astype(np.float32)


def _projection(mask):
    """Strength of horizontal bands in overlapping neighbourhoods."""
    g = mask.astype(np.float32) / 255
    hi = cv2.GaussianBlur(g, (1, 0), 1.25) - cv2.GaussianBlur(g, (1, 0), 5)
    score = cv2.blur(hi, (91, 1)) ** 2
    energy = hi**2
    shape = (18, 20)

    def mean(a):
        return cv2.GaussianBlur(cv2.resize(a, shape, interpolation=cv2.INTER_AREA), (5, 5), 0.9)

    return mean(score) / np.maximum(0.001, mean(energy))


def _blend(gray, base):
    """Estimate a residual near the gutter after following longer lines.

    The slope of a group of words is local evidence. Integrating it across
    a band gives a continuous displacement even where a long row was split.
    Only keep corrections supported by the neighbouring bands and by
    stronger horizontal projection on a coarser, independent grid.
    """
    from .text_flow import _slopes, _smooth

    h, w = gray.shape
    yy, xx = np.indices((h, w), np.float32)
    current = base if base is not None else np.zeros_like(gray, np.float32)

    def measured(d):
        proof = cv2.remap(gray, xx, yy + d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.adaptiveThreshold(
            proof, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10
        )

    mask = measured(current)
    score = _projection(mask)
    for _ in range(2):
        nx, ny = 128, 14
        angles, votes = _slopes(mask, np.ones((ny, nx), np.float32))
        if np.count_nonzero(votes) < 2 * nx:
            break
        density = _smooth(votes, 2, 0.95)
        consensus = _smooth(angles * votes, 2, 0.95) / np.maximum(0.05, density)
        votes *= np.clip((0.3 - abs(angles - consensus)) / 0.16, 0, 1)
        density = _smooth(votes, 2, 0.9)
        slope = _smooth(angles * votes, 2, 0.9) / np.maximum(0.065, density)
        delta = (np.cumsum(slope, axis=1) - 0.5 * slope) * w / nx
        delta -= np.mean(delta, axis=1)[:, None]
        # A steep curl in one column should not veto the whole band.
        # Reduce the step uniformly, then test the actual limited map.
        limit = max(
            1.0,
            np.max(abs(delta)) / (0.042 * h),
            np.max(abs(np.diff(delta, axis=1))) * nx / (0.45 * w),
            np.max(abs(np.diff(delta, axis=0))) * ny / (0.135 * h),
        )
        delta /= limit
        trial = current + cv2.resize(delta, (w, h), interpolation=cv2.INTER_CUBIC)
        # Compare overlapping windows. A gain in one column may otherwise
        # mask the collapse of text in a less populated one.
        check = measured(trial)
        strength = _projection(check)
        gain = strength - score
        if gain.mean() < 0.002 or np.mean(gain < -0.035) > 0.05:
            break
        if np.min(gain) < -0.045:
            blend = cv2.GaussianBlur(np.clip((gain + 0.04) / 0.05, 0, 1), (5, 5), 0.85)
            trial = current + cv2.resize(blend, (w, h)) * (trial - current)
            check = measured(trial)
            strength = _projection(check)
            if np.mean(strength - score) < 0.002 or np.min(strength - score) < -0.08:
                break
        if np.max(abs(np.diff(trial, axis=0))) > 0.22 or np.max(abs(np.diff(trial, axis=1))) > 0.63:
            break
        mask, score = check, strength
        base = current = trial
    return base


def _residual_slope(gray):
    """Vote on the inclination of print in eight bands, independently of long lines."""
    from .text_flow import _profiles

    h, w = gray.shape
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 12
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    _, _, b, d, z = stats[1:].T
    letters = (b >= 2) & (b < w * 0.084) & (d >= 4) & (d < h * 0.05) & (z > 7) & (z < b * d * 0.93)
    if letters.sum() < 65:
        return 0.0
    profiles = _profiles(np.uint8(np.r_[False, letters][labels]) * 255, 72)
    y, x = np.indices(profiles.shape, np.float32)
    dx = (x + 0.5) / profiles.shape[1] - 0.5

    def score(shift):
        bands = cv2.remap(profiles, x, y + dx * float(shift), cv2.INTER_LINEAR)
        row = cv2.reduce(bands, 1, cv2.REDUCE_AVG)
        return cv2.resize(row**2, (1, 8), interpolation=cv2.INTER_AREA).ravel()

    step = max(2, round(w / 200))
    span = round(w * 0.11 / step)
    shifts = np.arange(-span, span + 1) * step
    scores = np.array([score(v) for v in shifts])
    strength = scores.max(axis=0)
    weights = np.minimum(1, strength / 0.00045)
    if np.count_nonzero(weights > 0.45) < 3:
        return 0.0
    norm = np.maximum(strength, 0.0001)
    scores /= norm
    peak = shifts[(scores @ weights).argmax()]
    near = np.arange(peak - step, peak + step + 1)
    fine = np.array([score(v) for v in near]) / norm
    k = (fine @ weights).argmax()
    gain = fine[k] - scores[span]
    agree = (fine[k] > 0.84) & (gain > 0.03) & (weights > 0.45)
    if (
        not 0.003 <= abs(near[k]) / w < 0.102
        or np.average(gain, weights=weights) < 0.06
        or agree.sum() < 3
        or np.count_nonzero((gain < -0.12) & (weights > 0.45)) > 1
    ):
        return 0.0
    return float(near[k] / w)


def _compose(field, coords):
    if field is None:
        return coords
    # Extend only displacements into the extra border, never repeat edge ink.
    uy, ux = np.indices(field.shape[:2], np.float32)
    disp = field - np.stack((ux, uy), axis=2)
    coords += cv2.remap(disp, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return coords


def _gutter(gray, field, side):
    """Integrate outwards from stable print. Keep the opposite column stationary."""
    from .text_flow import _slopes, _smooth

    proof = (
        gray if field is None else cv2.remap(gray, field, None, cv2.INTER_LINEAR, borderValue=255)
    )
    h, w = proof.shape
    y, x = np.indices((h, w), np.float32)
    current = np.zeros_like(y)

    def measured(d):
        test = cv2.remap(proof, x, y + d, cv2.INTER_LINEAR, borderValue=255)
        return cv2.adaptiveThreshold(
            test, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10
        )

    mask = measured(current)
    for _ in range(3):
        nx, ny = 128, 12
        angles, votes = _slopes(mask, np.ones((ny, nx), np.float32))
        if side == "right":
            angles, votes = -angles[:, ::-1], votes[:, ::-1]
        votes[:, round(nx * 0.38) :] = 0
        votes[:, (votes > 0.04).sum(0) < 3] = 0
        density = _smooth(votes, 1.3, 1.95)
        local = _smooth(votes * angles, 1.3, 1.95) / np.maximum(0.05, density)
        votes *= np.clip((0.31 - abs(angles - local)) / 0.135, 0, 1)
        if np.count_nonzero(votes) < 18:
            break
        density = _smooth(votes, 1.3, 2)
        slope = _smooth(votes * angles, 1.3, 2) / np.maximum(0.05, density)
        slope *= np.clip((abs(slope) - 0.015) / 0.04, 0, 1)
        if np.max(abs(slope)) < 0.09:
            break
        delta = (0.5 * slope - np.cumsum(slope[:, ::-1], axis=1)[:, ::-1]) * w / nx
        if side == "right":
            delta = delta[:, ::-1]
        delta = cv2.resize(delta, (w, h))
        delta /= max(1, np.max(abs(np.diff(delta, axis=0))) / 0.125, abs(delta).max() / (h * 0.045))
        trial = current + delta
        if (
            np.max(abs(np.diff(trial, axis=0))) > 0.19
            or np.max(abs(np.diff(trial, axis=1))) > 0.82
            or np.max(abs(trial)) > 0.065 * h
        ):
            break
        check = measured(trial)
        gain = _projection(check) - _projection(mask)
        # A horizontal shift of an entire band can move ink into a
        # neighbouring window. Require gains along the column as well.
        if gain.mean() < 0.0008 or gain.mean(0).min() < -0.01 or np.mean(gain < -0.05) > 0.07:
            break
        mask, current = check, trial
    if not current.any():
        return field
    pad = int(np.ceil(np.max(abs(current)))) + 2
    yy, xx = np.indices((h + 2 * pad, w), np.float32)
    yy += np.pad(current, ((pad, pad), (0, 0)), mode="edge") - pad
    return _compose(field, np.stack((xx, yy), axis=2))


def _recheck(gray, field):
    """Compose the residual rigid rotation in coordinates, without reprinting pixels."""
    proof = (
        gray if field is None else cv2.remap(gray, field, None, cv2.INTER_LINEAR, borderValue=255)
    )
    slope = _residual_slope(proof)
    if not slope:
        return field
    h, w = proof.shape
    angle = np.arctan(slope)
    c, s = np.cos(angle), np.sin(angle)
    px, py = int(np.ceil(abs(s) * h / 2)) + 2, int(np.ceil(abs(s) * w / 2)) + 2
    cy, cx = (h - 1) / 2, (w - 1) / 2
    y, x = np.indices((h + 2 * py, w + 2 * px), np.float32)
    x -= cx + px
    y -= cy + py
    coords = np.float32(np.stack((c * x - s * y + cx, s * x + c * y + cy), axis=2))
    return _compose(field, coords)


def level_map(gray: np.ndarray, *, zones=False, gutter=None):
    field = _curve_map(gray, zones=zones)
    if not zones:
        return field
    if gutter:
        field = _gutter(gray, field, gutter)
    field = _recheck(gray, field)
    if field is not None:
        dx = np.diff(field, axis=1)[:-1]
        dy = np.diff(field, axis=0)[:, :-1]
        area = dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]
        if not np.isfinite(area).all() or np.min(area) < 0.4 or np.max(area) > 2.2:
            return
    return field


def _curve_map(gray, *, zones):
    """Inverse map on a larger canvas so the page number and edge notes stay in frame."""
    rows = _tracks(gray)
    knots = _validated(rows, gray)
    h, w = gray.shape
    delta = _field(knots, h, w) if knots is not None else None
    if delta is not None and (
        not np.isfinite(delta).all()
        or np.max(abs(delta)) > 0.09 * h
        or np.max(abs(np.diff(delta, axis=0))) > 0.24
        or np.max(abs(np.diff(delta, axis=1))) > 0.65
    ):
        delta = None
    if zones:
        delta = _blend(gray, delta)
    if delta is None or np.max(abs(delta)) > 0.09 * h:
        return
    drift = _horizontal(rows, gray.shape)
    pad_y = int(np.ceil(np.max(abs(delta)))) + 2
    pad_x = int(np.ceil(np.max(abs(drift)) * h / 2)) + 2
    yy, xx = np.indices((h + 2 * pad_y, w + 2 * pad_x), dtype=np.float32)
    yy -= pad_y
    xx -= pad_x
    # Invert vertical displacement first, then the trapezoid of the text
    # block. Replicate the *displacements*, never the printed characters.
    t = yy.copy()
    sx = np.pad(drift, (pad_x, pad_x), mode="edge")[None, :]
    for _ in range(5):
        t = yy + cv2.remap(
            delta, xx + sx * (t - h / 2), t, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    xx += sx * (t - h / 2)
    jacobian = (
        np.diff(t, axis=0)[:, :-1] * np.diff(xx, axis=1)[:-1]
        - np.diff(t, axis=1)[:-1] * np.diff(xx, axis=0)[:, :-1]
    )
    if (
        np.min(jacobian) < 0.45
        or np.min(np.diff(t, axis=0)) < 0.65
        or np.min(np.diff(xx, axis=1)) < 0.55
    ):
        return
    return np.stack((xx, t), axis=2)


def draft_map(gray, gutter):
    """Keep a flexible warp on uncertain photos only if most regions improve."""
    field = level_map(gray, zones=True, gutter=gutter)
    if field is None:
        return _recheck(gray, None)
    h, w = gray.shape
    py, px = (field.shape[0] - h) // 2, (field.shape[1] - w) // 2
    proof = cv2.remap(
        gray, field[py : py + h, px : px + w], None, cv2.INTER_LINEAR, borderValue=255
    )

    def bands(image):
        return _projection(
            cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10
            )
        )

    gain = bands(proof) - bands(gray)
    # A strong improvement on a turning leaf can hide a poor fit on
    # the rest of the sheet. Test both halves and reject local damage.
    if (
        all(np.mean(half > 0.01) > 0.5 for half in np.array_split(gain, 2, axis=0))
        and gain.min() > -0.05
    ):
        return field
    return _recheck(gray, None)


def square_columns(gray, field):
    """Measure residual shear independently on the two axes of ruled text."""
    proof = (
        gray if field is None else cv2.remap(gray, field, None, cv2.INTER_LINEAR, borderValue=255)
    )
    segments = cv2.createLineSegmentDetector().detect(proof)[0]
    if segments is None:
        return field
    h, w = proof.shape
    x0, y0, x1, y1 = segments.reshape(-1, 4).T
    dx, dy = x1 - x0, y1 - y0
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    vertical = (abs(dy) > 0.077 * h) & (abs(dx) < 0.09 * abs(dy)) & (abs(mx - w / 2) < 0.32 * w)
    horizontal = (abs(dx) > 0.38 * w) & (abs(dy) < 0.04 * abs(dx)) & (abs(my - h / 2) < 0.41 * h)
    if vertical.sum() < 2:
        return field
    if not horizontal.any():
        # A crossing divider can break the horizontal rule into short
        # pieces. Require collinear pieces spanning the table together.
        pieces = np.flatnonzero(
            (abs(dx) > 0.14 * w) & (abs(dy) < 0.04 * abs(dx)) & (abs(my - h / 2) < 0.41 * h)
        )
        for i in pieces:
            local = pieces[
                abs(my[pieces] - my[i] - (mx[pieces] - mx[i]) * dy[i] / dx[i]) < 0.006 * h
            ]
            ends = np.r_[x0[local], x1[local]]
            if np.ptp(mx[local]) > 0.20 * w and np.ptp(ends) > 0.48 * w:
                horizontal[local] = True
        if not horizontal.any():
            return field
    slopes = dx[vertical] / dy[vertical]
    sx = float(np.median(slopes))
    agree = abs(slopes - sx) < 0.013
    # Opposite edges of a single thick rule are only one observation.
    intercepts = (mx[vertical] - sx * (my[vertical] - h / 2))[agree]
    if (
        abs(sx) < 0.014
        or agree.mean() < 0.7
        or len(intercepts) < 2
        or np.ptp(intercepts) < w * 0.16
        or abs(dy[vertical][agree]).sum() < 0.46 * h
    ):
        return field
    sy = float(np.median(dy[horizontal] / dx[horizontal]))
    if abs(sy) < 0.004 or np.ptp(dy[horizontal] / dx[horizontal]) > 0.009:
        sy = 0.0
    y, x = np.indices((h, w), np.float32)
    # A horizontal rule is local evidence. It need not agree with the
    # title above it or the type at the foot of the table. Bound the
    # displacement gradient even for a steep rule on a wide page.
    if sy:
        rows = np.arange(h, dtype=np.float32)[:, None]
        distance = np.min(abs(rows - my[horizontal]), axis=1)
        radius = max(h * 0.035, abs(sy) * w * 2)
        weight = np.exp(-0.5 * (distance / radius) ** 2)
        y += (sy * weight[:, None]) * (x - w / 2)
    coords = np.stack((x + sx * (y - h / 2), y), axis=2)
    return _compose(field, coords)


def _rulings(mask):
    """Trace the centres of parallel rules, ignoring their intersections."""
    h, w = mask.shape
    # A true rule traverses most columns inside a narrow strip.
    radius = max(4, round(h * 0.018))
    counts = cv2.boxFilter(
        mask, cv2.CV_32F, (1, 2 * radius + 1), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    coverage = (counts > 0).mean(axis=1)
    runs = np.flatnonzero(coverage > 0.82)
    peaks = np.split(runs, np.where(np.diff(runs) > 1)[0] + 1)
    if len(peaks) < 4 or len(peaks) > 60:
        return
    xs = np.arange(w)
    samples = []
    for group in peaks:
        top = max(0, group[0] - radius)
        bottom = min(h, group[-1] + radius + 1)
        band = mask[top:bottom]
        n = band.sum(axis=0)
        if not len(n):
            return
        valid = (n >= 1) & (n <= max(5, np.median(n) * 1.8))
        valid[: round(w * 0.022)] = False
        valid[-round(w * 0.022) :] = False
        if valid.mean() < 0.81:
            return
        pos = np.sum(band[:, valid] * np.arange(top, bottom)[:, None], axis=0) / n[valid]
        obs = np.interp(xs, xs[valid], pos).astype(np.float32)
        rough = cv2.GaussianBlur(obs[None], (0, 0), max(4.0, w * 0.012))[0]
        keep = abs(obs - rough) < max(h * 0.005, 4)
        if keep.mean() < 0.93:
            return
        obs = np.float32(np.interp(xs, xs[keep], obs[keep]))
        smooth = cv2.GaussianBlur(
            obs[None], (0, 0), max(3.0, w * 0.011), borderType=cv2.BORDER_REPLICATE
        )[0]
        if np.percentile(abs(obs - smooth), 95) > max(5, h * 0.004) or np.ptp(smooth) > 0.027 * h:
            return
        samples.append(smooth)
    samples = np.array(samples)
    mid = np.median(samples, axis=1)
    if np.min(np.diff(mid)) < 2 * radius:
        return
    offsets = samples - mid[:, None]
    return np.array([np.interp(np.arange(h), mid, row) for row in offsets.T], np.float32).T


def table_map(paper: np.ndarray):
    """Refine the ruled table after orientation, preserving the outer frame."""
    g = cv2.cvtColor(paper, cv2.COLOR_BGR2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((g < 190).astype(np.uint8))
    if len(stats) < 2:
        return
    i = stats[1:, 4].argmax() + 1
    x, y, b, d, z = stats[i]
    h, w = g.shape
    if b < 0.6 * w or d < 0.44 * h:
        return
    mask = (labels[y : y + d, x : x + b] == i).astype(np.uint8)
    ys = _rulings(mask)
    xs = _rulings(mask.T)
    if ys is None or xs is None:
        return
    field = np.stack((xs.T, ys), axis=2)
    if np.max(abs(field)) < 1.0 or any(
        np.max(abs(np.diff(field, axis=dim))) > 0.18 for dim in [0, 1]
    ):
        return
    field = cv2.copyMakeBorder(field, y, h - y - d, x, w - x - b, cv2.BORDER_REPLICATE)
    # Reserve the outermost source edges, including any notes.
    for dim, size in [(0, h), (1, w)]:
        ramp = np.minimum(np.arange(size), np.arange(size)[::-1])
        edge = np.minimum(ramp / (size * 0.055), 1).astype("float32")
        field *= edge.reshape((-1, 1, 1) if dim == 0 else (1, -1, 1))
    field[:, :, 0] += np.arange(w, dtype=np.float32)
    field[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
    return field
