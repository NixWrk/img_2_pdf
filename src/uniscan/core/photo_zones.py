"""Local contrast for camera and placed pages, without replacing faint strokes."""

from __future__ import annotations

import cv2
import numpy as np


def _blur_field(signal, radius):
    # Work on an overlapping coarse grid. A transition runs across several
    # letter widths, so there is no hard border between correction zones.
    h, w = signal.shape
    size = (max(2, round(w / radius)), max(2, round(h / radius)))
    low = cv2.resize(signal, size, interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(low, (5, 5), 0.85), (w, h), interpolation=cv2.INTER_LINEAR)


def strengthen(page, *, placed=False, natural=False):
    """Strengthen faint ink only in zones supported by stroke contrast.

    In placed mode the canvas and colours are fixed. Protect isolated
    strokes and strong contrast before attenuating broad paper texture.
    Natural mode keeps the lighting and all edges of a difficult capture.
    """
    h, w = page.shape[:2]
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    radius = max(4, round(min(h, w) / 135))
    window = np.ones((radius * 2 + 1,) * 2, np.uint8)
    relief = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, window)
    peak = cv2.dilate(relief, window)
    local = _blur_field(peak.astype(np.float32), radius * 2)
    activity = np.clip((local - 10) / 26, 0, 1)
    gain = np.clip((175 - local) / np.maximum(local, 44), 0, 1.15) * activity
    if not natural:
        # Paper grain and the pale edge of the page need no extra contrast.
        # A local peak alone might also be a speck, so check the density
        # of fine strokes in an overlapping neighbourhood.
        density = _blur_field((relief > 35).astype(np.float32), radius * 2)
        gain *= np.clip((density - 0.018) / 0.082, 0, 1) * np.clip(
            (relief.astype(np.float32) - 18) / 28, 0, 1
        )
        if placed:
            gain *= 0.62
            # On a near-empty endpaper there is no block of type to
            # support a gain estimate. Speckles must not become ink.
            if np.mean(gray < 178) < 0.004:
                gain.fill(0)
    change = relief.astype(np.float32) * gain
    if natural:
        change = np.minimum(change * 0.75, 37)
    else:
        change = np.minimum(change, 64)
    lifted = cv2.subtract(gray, cv2.convertScaleAbs(change))
    if not natural:
        # A pencil mark can be light grey. Use actual local contrast,
        # not just a threshold on the value of the pixel.
        pale = np.clip((gray.astype(np.float32) - 192) / 49, 0, 1)
        texture = np.clip(
            (30 - cv2.dilate(relief, np.ones((3, 3), np.uint8)).astype(np.float32)) / 20, 0, 1
        )
        finer = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
        texture[finer >= 14] = 0
        lifted = cv2.add(lifted, cv2.convertScaleAbs((255 - gray) * pale * texture * 0.76))
    blue, green, red = cv2.split(page)
    coloured = (cv2.absdiff(blue, green) > 6) | (cv2.absdiff(green, red) > 6)
    if placed:
        coloured |= cv2.absdiff(blue, red) > 6
    if natural:
        # Subtracting the same quantity from all channels keeps chroma.
        amount = cv2.min(cv2.subtract(gray, lifted), cv2.min(cv2.min(blue, green), red))
        amount[(cv2.absdiff(red, green) > 40) | (cv2.absdiff(blue, green) > 40)] = 0
        return cv2.subtract(page, cv2.cvtColor(amount, cv2.COLOR_GRAY2BGR))
    result = cv2.cvtColor(lifted, cv2.COLOR_GRAY2BGR)
    result[coloured] = page[coloured]
    return result


def clear_backing(image):
    """Suppress a tall backing strip behind a verified, nearly empty gap.

    This operates on framed scans. Never delete an entire side rectangle.
    Retain isolated lettering, small strokes and coloured annotations.
    """
    h, w = image.shape[:2]
    answer = image.copy()
    for side in [answer, answer[:, ::-1]]:
        strip = side[:, : round(0.32 * w)]
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        density = (gray[h // 6 : -h // 6] < 185).mean(0)
        if density.max(initial=0) < 0.37:
            continue
        pos = np.flatnonzero((gray < 170).sum(0) > 0.008 * h)
        if not len(pos) or pos[0] > 0.145 * w:
            continue
        space = np.flatnonzero(density < 0.003)
        breaks = np.split(space, np.flatnonzero(np.diff(space) > 1) + 1)
        cuts = [
            run
            for run in breaks
            if len(run) > w * 0.006 and run[0] > pos[0] and np.max(density[: run[0]]) > 0.37
        ]
        if not cuts:
            continue
        end = cuts[0][len(cuts[0]) // 2]
        if end > pos[0] + w * 0.11:
            continue
        zone = strip[:, :end]
        _, lab, s, _ = cv2.connectedComponentsWithStats((gray[:, :end] < 218).astype(np.uint8))
        _, _, b, d, z = s[1:].T
        ink = np.ptp(zone, axis=2) > 45
        marked = np.bincount(lab[ink], minlength=len(s))[1:] >= 6
        crossing = np.unique(lab[h // 6 : -h // 6, -1])
        keep = np.isin(np.arange(1, len(s)), crossing) | marked
        remove = ~keep & (d > 0.22 * h) & (d > b * 5)
        mask = np.r_[False, remove][lab]
        # Across a margin, a row of tiny printed characters may actually
        # touch a long dark rule. Repeated short runs are reason to abstain.
        dark = (mask & (gray[:, :end] < 130)).astype(np.uint8)
        runs = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((4, 5), np.uint8))
        step = max(1, round(h / 350))
        transitions = cv2.absdiff(runs[step:], runs[:-step]).sum(0) / step
        if np.count_nonzero(transitions > 38) >= max(5, int(w * 0.005)):
            continue
        zone[mask] = 255
    return answer


def scene_mask(scene):
    """Find solid background connected to the outside of the photograph."""
    h, w = scene.shape[:2]
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    paper = gray[h // 3 : -h // 3, w // 3 : -w // 3]
    light = np.percentile(paper, 75)
    if light < 105:
        return
    blue, green, red = cv2.split(scene)
    dark = gray < min(84, light * 0.44)
    saturated = (cv2.subtract(red, green) > 80) | (cv2.subtract(blue, red) > 80)
    outside = (dark | saturated).astype(np.uint8)
    # Erode thin writing and wires before growing the scene back. A pen
    # line connected to a dark table must not lead the mask onto paper.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    solids = cv2.morphologyEx(outside, cv2.MORPH_OPEN, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(solids)
    x, y, b, d, area = stats[1:].T
    border = (x == 0) | (x + b == w) | (y == 0) | (y + d == h)
    selected = border & (area > h * w * 0.012) & (area < h * w * 0.65)
    if not selected.any():
        return
    return np.uint8(np.r_[False, selected][labels])


def clear_scene(result, scene, coords):
    """Whiten solid exterior patches only along the perimeter of a proposed leaf."""
    mask = scene_mask(scene)
    x, y = cv2.split(coords)
    outside = (x < -0.5) | (y < -0.5) | (x >= scene.shape[1] - 0.5) | (y >= len(scene) - 0.5)
    if mask is not None:
        h, w = result.shape[:2]
        # Include the antialiased boundary only if separated from ink.
        # A dense printed edge or a coloured pen against the paper must
        # stop the expansion. Measure distance on the source preview.
        surface = cv2.remap(mask, coords, None, cv2.INTER_NEAREST)
        edge = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        fringe = cv2.remap(edge, coords, None, cv2.INTER_NEAREST)
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        strokes = ((gray < 210) & (fringe == 0)).astype(np.uint8)
        near_ink = cv2.dilate(strokes, np.ones((39, 39), np.uint8))
        # Only extend over neutral shadow or a colour present in the backdrop.
        lo = cv2.remap(cv2.erode(scene, np.ones((9, 9), np.uint8)), coords, None, cv2.INTER_NEAREST)
        hi = cv2.remap(
            cv2.dilate(scene, np.ones((9, 9), np.uint8)), coords, None, cv2.INTER_NEAREST
        )
        neutral = np.ptp(result, axis=2) <= 10
        matches = np.all((cv2.subtract(lo, result) < 12) & (cv2.subtract(result, hi) < 12), axis=2)
        surface |= fringe & (near_ink == 0) & (neutral | matches)
        surface[h // 5 : -h // 5, w // 6 : -w // 6] = 0
        outside |= surface.astype(bool)
    if not outside.any():
        return result
    cleaned = result.copy()
    cleaned[outside] = 255
    return cleaned


def soften_frame(page):
    """Reduce rectangular scan shadows in the white margin of an already placed page."""
    h, w = page.shape[:2]
    if min(h, w) < 600:
        return page
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    if min(gray[0].min(), gray[-1].min(), gray[:, 0].min(), gray[:, -1].min()) < 254:
        return page
    band = round(w * 0.125)
    out = page.copy()
    for side in (out[:, :band], out[:, : -band - 1 : -1]):
        g = cv2.cvtColor(side, cv2.COLOR_BGR2GRAY)
        neutral = np.ptp(side, axis=2) <= 6
        detail = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
        # Preserve narrow strokes, even where an old scan almost fades to white.
        protected = cv2.dilate(detail, np.ones((5, 5), np.uint8)) >= 8
        shadow = (g >= 214) & neutral & ~protected
        fade = np.clip((band - np.arange(band)) / (0.25 * band), 0, 1)
        lift = np.uint8((255 - g) * fade * 0.8)
        side[shadow] = cv2.add(side, cv2.cvtColor(lift, cv2.COLOR_GRAY2BGR))[shadow]
        # Shaded scanner corners form two solid perpendicular edges
        # against white padding. Do not mask isolated dots or small writing.
        _, lab, stats, _ = cv2.connectedComponentsWithStats(np.uint8(g < 202))
        for idx, (x, y, b, d, z) in enumerate(stats[1:], 1):
            if (
                not w * 0.04 < x < w * 0.105
                or not w * 0.008 < b < w * 0.032
                or not w * 0.007 < d < w * 0.042
                or x + b >= band
                or min(y, h - y - d) > 0.19 * h
                or z < 0.33 * b * d
            ):
                continue
            region = np.s_[y : y + d, x : x + b]
            component = lab[region] == idx
            if (
                component[:, 0].mean() < 0.65
                or max(component[:3].mean(), component[-3:].mean()) < 0.44
            ):
                continue
            above = g[:y, x : x + b] if y < h // 2 else g[y + d :, x : x + b]
            if any(
                part.min(initial=255) < 238 or np.mean(part < 254) > 0.02
                for part in (above, g[y : y + d, :x])
            ):
                continue
            margin = g[:, max(0, x - 4) : x + b]
            if np.mean(np.min(margin, axis=1) < 254) < 0.24 or component.mean() > 0.96:
                continue
            pixels = side[region]
            dark = component & neutral[region]
            pixels[dark] = 235 + pixels[dark] // 13
    return out


def outside_wedges(image, scene):
    # A paper outline may extend just beyond a bright upper corner.
    # Require the region to match a large patch of the external scene.
    h, w = image.shape[:2]
    backdrop = np.concatenate(
        [
            scene[: round(scene.shape[0] * 0.1)].reshape(-1, 3),
            scene[:, :45].reshape(-1, 3),
            scene[:, -45:].reshape(-1, 3),
        ]
    )
    backdrop = backdrop[::5].astype(np.int16)
    top = image[: round(0.28 * h)]
    g = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((g < 238).astype(np.uint8))
    x, y, b, d, z = stats[1:].T
    ix = np.flatnonzero(
        (y < h * 0.117)
        & (y + d < 0.215 * h)
        & (b > 0.035 * w)
        & (b < 0.18 * w)
        & (d > 0.012 * h)
        & (z > 0.0015 * h * w)
    )
    if not len(ix):
        return image
    result = image.copy()
    for i in ix:
        mask = labels == i + 1
        pixels = top[mask]
        colored = np.ptp(pixels, axis=1) > 35
        if colored.mean() < 0.37:
            continue
        color = np.median(pixels[colored], axis=0)
        if np.mean(np.max(abs(backdrop - color), axis=1) < 32) < 0.035:
            continue
        # A letter or pen loop is not a solid wedge.
        if z[i] < b[i] * d[i] * 0.32:
            continue
        fill = mask[y[i] : y[i] + d[i], x[i] : x[i] + b[i]]
        if max(fill[:8].mean(), fill[:, :8].mean(), fill[:, -8:].mean()) < 0.39:
            continue
        result[: len(top)][mask] = 255
    return result
