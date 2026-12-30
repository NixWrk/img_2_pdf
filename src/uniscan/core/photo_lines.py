"""Local lettering on sparse plates and steep turns next to the binding."""

import cv2
import numpy as np

from .photo_level import _basis, _compose, _fit


def _lettering(gray):
    """Match glyphs by size and proximity, including large and widely spaced capitals."""
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray < 155).astype(np.uint8))
    x, y, w, h, area = stats[1:].T
    valid = (
        (area > 26)
        & (h >= 11)
        & (h <= 118)
        & (w > 3)
        & (w < 108)
        & (area < 0.92 * w * h)
        & (area > 0.1 * w * h)
    )
    if not 20 <= valid.sum() <= 550:
        return []
    x, y = (x + w / 2)[valid], (y + h / 2)[valid]
    h, w = h[valid], w[valid]
    dx = x[:, None] - x
    dy = abs(y[:, None] - y)
    size = np.minimum(h[:, None], h)
    adjacent = (
        (dx > 0)
        & (dx < np.minimum(110, 4.5 * size + (w[:, None] + w) / 2))
        & (dy < size * 0.44 + dx * 0.075)
        & (np.maximum(h[:, None], h) < 2.25 * size)
    )
    used = np.zeros(len(x), bool)
    rows = []
    for i in np.argsort(x):
        if used[i]:
            continue
        row = [i]
        while True:
            k = row[-1]
            options = np.flatnonzero(adjacent[:, k] & ~used)
            if not len(options):
                break
            row.append(options[np.argmin(dx[options, k] + dy[options, k] * 2)])
        if len(row) < 7 or np.ptp(x[row]) < 185:
            continue
        xs, ys = x[row], y[row]
        height = np.median(h[row])
        if height > 50:
            # Oversized initials often project above the other capitals.
            ys += (h[row] - height) * 0.45
        fit = np.polyfit(xs, ys, 1)
        if abs(fit[0]) > 0.13 or np.std(np.polyval(fit, xs) - ys) > 9:
            continue
        rows.append((xs, ys))
        used[row] = True
    return sorted(rows, key=lambda row: row[1].mean())


def _title_band(rows, shape):
    """A shared bend must predict the lettering on lines omitted from the fit."""
    h, w = shape
    columns = np.arange(w)
    basis = _basis(np.linspace(0, 1, w), 37).T

    def curve(sample):
        knots = _fit(sample, shape, 37, ny=2)
        mid = np.mean([ys.mean() for _, ys in sample])
        return (_basis(np.array([mid / h]), 2) @ knots @ basis).ravel()

    checks = []
    for i, (xs, ys) in enumerate(rows):
        profile = curve(rows[:i] + rows[i + 1 :])
        residual = ys - np.interp(xs, columns, profile)
        checks.append((np.std(ys), np.std(residual)))
    before, after = np.transpose(checks)
    if (
        np.median(before) < 2.0
        or after.mean() >= before.mean()
        or np.median(after / np.maximum(before, 0.5)) > 0.86
    ):
        return None
    profile = curve(rows)
    x = np.concatenate([xs for xs, _ in rows])
    left, right = int(x.min()), int(x.max())
    profile[:left] = profile[left]
    profile[right:] = profile[right]
    profile -= np.mean(profile[left:right])
    if abs(profile).max() > 35:
        return None
    # A title and its subtitle may have slightly different slopes. Only
    # fit a broad residual that also agrees with the alternate letters.
    adjust = []
    for xs, ys in rows:
        residual = ys - np.interp(xs, columns, profile)
        slope = np.clip(np.polyfit(xs, residual, 1)[0], -0.03, 0.03)
        line = slope * (np.clip(columns, xs.min(), xs.max()) - xs.mean())
        if len(xs) >= 16:
            trial = np.polyfit(xs[::2], residual[::2], 2)
            error = residual[1::2] - np.polyval(trial, xs[1::2])
            if np.std(error) < 0.75 * np.std(residual[1::2] - slope * xs[1::2]):
                curve_fit = np.polyfit(xs, residual, 2)
                correction = np.polyval(curve_fit, np.clip(columns, xs.min(), xs.max()))
                line = np.clip(correction - np.mean(residual), line - 6, line + 6)
        adjust.append(line)
    y = np.concatenate([ys for _, ys in rows])
    top, bottom = y.min(), y.max()
    bands = np.arange(h)
    weights = np.exp(-0.5 * ((bands[:, None] - [ys.mean() for _, ys in rows]) / 45) ** 2)
    weights /= np.maximum(1e-8, weights.sum(1, keepdims=True))
    distance = np.maximum(top - bands, bands - bottom)
    fade = np.clip((distance - 40) / max(110, abs(profile).max() * 9), 0, 1)
    return ((1 + np.cos(fade * np.pi)) / 2)[:, None] * (profile + weights @ np.array(adjust))


def title_map(page):
    """Keep distinct title blocks independent across an engraving or a handwritten note."""
    height, width = page.shape[:2]
    preview = cv2.resize(page, (1000, round(height * 1000 / width)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    groups = []
    for x, y in _lettering(gray):
        if not groups or y.mean() - groups[-1][-1][1].mean() > 170:
            groups.append([])
        groups[-1].append((x, y))
    delta = np.zeros(gray.shape, np.float32)
    for group in groups:
        if not 2 <= len(group) <= 18:
            continue
        shift = _title_band(group, gray.shape)
        if shift is not None:
            delta += shift
    if not delta.any() or np.max(abs(np.diff(delta, axis=1))) > 0.55:
        return None
    y, x = np.indices((height, width), np.float32)
    delta = cv2.resize(delta, (width, height)) * (height / len(gray))
    limit = 0.28 * np.minimum(y, height - 1 - y)
    delta = np.clip(delta, -limit, limit)
    if not np.isfinite(delta).all() or np.max(abs(np.diff(delta, axis=0))) > 0.32:
        return None
    return np.stack((x, y + delta), axis=2)


def _fold_slopes(gray):
    """Measure tightly curled print on even columns in a narrow binding strip."""
    h, w = gray.shape
    n = min(round(0.25 * w), 260) // 2
    img = gray[:, : 2 * n].astype(np.float32)
    dark = cv2.GaussianBlur(img, (0, 0), 0.9)
    paper = cv2.GaussianBlur(img, (0, 0), 5)
    ink = np.clip(paper - dark, 0, 95)[:, ::2]
    signal = cv2.GaussianBlur(ink, (1, 0), 1.6) - cv2.GaussianBlur(ink, (1, 0), 6.0)
    bins = np.linspace(-2.5, 2.5, 61, dtype=np.float32)
    bands = (n, 18)
    padded = np.pad(signal, ((20, 20), (4, 4)))
    energy = cv2.resize(cv2.blur(signal**2, (9, 1)), bands, interpolation=cv2.INTER_AREA)
    weights = np.minimum(1, energy / 18)
    scores = []
    for slope in bins:
        profile = signal.copy()
        for j in (-4, -3, -2, -1, 1, 2, 3, 4):
            start = 20 + round(j * 2 * slope)
            profile += padded[start : start + h, 4 + j : 4 + j + n]
        power = cv2.resize(profile**2, bands, interpolation=cv2.INTER_AREA) / 81
        power /= np.maximum(energy, 3)
        scores.append(cv2.GaussianBlur(power * weights, (7, 7), 1.3, sigmaY=1.15))
    scores = np.asarray(scores)
    angle = bins[scores.argmax(axis=0)]
    peak = scores.max(axis=0)
    support = (peak > 0.29) & (peak - np.median(scores, axis=0) > 0.145)
    support[:, :5] = support[:, -5:] = False
    slopes = cv2.GaussianBlur(angle * support, (5, 7), 1, sigmaY=0.95)
    return (0.5 * slopes - np.cumsum(slopes[:, ::-1], axis=1)[:, ::-1]) * 2


def _fold_score(gray):
    """Check row alignment on odd columns using a wider projection."""
    img = np.float32(gray[:, 1::2])
    fine = cv2.GaussianBlur(img, (0, 0), 0.7)
    broad = cv2.GaussianBlur(img, (0, 0), 4)
    ink = np.clip(broad - fine, 0, 90)
    signal = cv2.GaussianBlur(ink, (1, 0), 1.6) - cv2.GaussianBlur(ink, (1, 0), 7.0)

    def region(values):
        return cv2.resize(values, (8, 18), interpolation=cv2.INTER_AREA)

    return region(cv2.blur(signal, (25, 1)) ** 2) / np.maximum(region(signal**2), 5)


def _fold_shift(gray):
    h, w = gray.shape
    shift = _fold_slopes(gray)
    n = 2 * shift.shape[1]
    strength = np.ptp(shift, axis=1)
    active = np.flatnonzero(strength[1:-1] > 6) + 1
    if len(active) < 3 or np.max(abs(shift)) > 0.065 * h or strength.max() < 12:
        return None
    # Paper edges can dominate the first and last bands. If only a small
    # part is in focus, keep the same curve across the adjacent blurred type.
    shift[:2] = shift[2]
    shift[-2:] = shift[-3]
    shallow = active[0] <= 3 and active[-1] < len(shift) * 0.5
    peak = np.argmax(strength)
    if shallow:
        shift[:peak] = shift[peak]
        shift[peak + 1 :] = 0.78 * shift[peak] + 0.22 * shift[peak + 1 :]
    strip = gray[:, :n]
    y, x = np.indices(strip.shape, np.float32)
    total = cv2.resize(shift, (n, h), interpolation=cv2.INTER_CUBIC)
    prev = _fold_score(strip)
    best = None
    for iteration in range(2):
        total = np.clip(
            total,
            -np.minimum(0.28 * y, 0.61 * (h - 1 - y)),
            np.minimum(0.61 * y, 0.28 * (h - 1 - y)),
        )
        step = np.diff(total, axis=0)
        if step.min() < -0.30 or step.max() > 0.62 or np.max(abs(np.diff(total, axis=1))) > 3.1:
            break
        trial = cv2.remap(strip, x, y + total, cv2.INTER_LINEAR, borderValue=255)
        scores = _fold_score(trial)
        gain = scores - prev
        if (
            gain.mean() < (0.001 if iteration else 0.007)
            or (gain < -0.04).mean() > 0.09
            or gain.mean(1)[2:-2].min() < -0.02
        ):
            break
        best = total
        if iteration:
            break
        prev = scores
        extra = _fold_slopes(np.column_stack([trial, gray[:, n:]]))
        extra[:2] = extra[2]
        extra[-2:] = extra[-3]
        if shallow:
            extra[:peak] = np.median(extra[max(0, peak - 1) : peak + 2], axis=0)
            extra[peak + 1 :] = np.median(extra[peak : peak + 3], axis=0)
        total = total + 0.8 * cv2.resize(extra, (n, h), interpolation=cv2.INTER_CUBIC)
    return best


def tight_fold_map(gray, field, side):
    """Only refine the inner strip. Keep the original frame and validate the combined grid."""
    proof = (
        gray if field is None else cv2.remap(gray, field, None, cv2.INTER_LINEAR, borderValue=255)
    )
    if min(proof.shape) < 320 or side not in ("left", "right"):
        return field
    right = side == "right"
    shift = _fold_shift(proof[:, ::-1] if right else proof)
    if shift is None:
        return field
    y, x = np.indices(proof.shape, np.float32)
    inner = y[:, ::-1] if right else y
    inner[:, : shift.shape[1]] += shift
    result = _compose(field, np.stack((x, y), axis=2))
    dx = np.diff(result, axis=1)[:-1]
    dy = np.diff(result, axis=0)[:, :-1]
    area = dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]
    if not np.isfinite(area).all() or area.min() < 0.4 or area.max() > 2.2:
        return field
    return result
