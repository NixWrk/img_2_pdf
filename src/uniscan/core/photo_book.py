"""Experimental camera-book proofs. Geometry is inferred on a bounded preview.

Each proposed leaf is sampled directly from the source. Ambiguous scenes
stay whole and the caller keeps the original frame for side-by-side review.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import NamedTuple

import cv2
import numpy as np
from uniscan.core.axis_guides import refine_axes
from uniscan.core.photo_level import (
    _recheck,
    caption_slope,
    draft_map,
    level_map,
    square_columns,
    table_map,
)
from uniscan.core.photo_lines import tight_fold_map, title_map
from uniscan.core.photo_zones import clear_backing, clear_scene, outside_wedges, strengthen


class _Stages(NamedTuple):
    waves: bool = True
    tilt: bool = True
    tone_adjust: bool = True
    layout: bool = True


_stages = ContextVar("photo_stages", default=_Stages())


def render_photo_leaf(
    source: np.ndarray,
    *,
    leaf: int,
    waves: bool = True,
    tilt: bool = True,
    tone_adjust: bool = True,
    layout: bool = True,
) -> np.ndarray:
    """Render the whole photo (0) or an explicitly selected proposed side (1/2)."""
    if leaf not in (0, 1, 2):
        raise ValueError("Expected 0 (whole), 1 (left) or 2 (right)")
    stages = _Stages(waves, tilt, tone_adjust, layout)
    if not leaf and not any(stages):
        return source.copy()
    token = _stages.set(stages)
    try:
        pages, _ = propose(source)
        if leaf:
            if len(pages) != 2:
                raise ValueError("No proposed photo pair for the selected side")
            return pages[leaf - 1]
        if len(pages) == 1:
            return pages[0]
        return _frame(_strengthen(source, natural=True))
    finally:
        _stages.reset(token)


def _strengthen(page, *, natural=False):
    return strengthen(page, natural=natural) if _stages.get().tone_adjust else page


def _paper(raw, *, has_spine=False):
    return tone(raw, has_spine=has_spine) if _stages.get().tone_adjust else raw


def _without_tilt(field, shape):
    """Remove the global linear drift from a combined inverse map, retaining bends."""
    if field is None:
        return None
    h, w = shape
    py, px = (field.shape[0] - h) // 2, (field.shape[1] - w) // 2
    core = field[py : py + h, px : px + w]
    result = field.copy()
    for axis, length, pad in ((0, h, py), (1, w, px)):
        pos = np.arange(length) - (length - 1) / 2
        drift = core.mean(axis=1 - axis, dtype=np.float64)
        slope = (pos @ drift) / (pos @ pos)
        slope[1 - axis] -= 1
        delta = (np.arange(field.shape[axis]) - pad - (length - 1) / 2)[:, None] * slope
        result -= delta[:, None] if axis == 0 else delta
    # A pure deskew can leave an empty padded identity map.
    inner = result[py : py + h, px : px + w]
    if (
        np.max(abs(inner[:, :, 0] - np.arange(w))) < 0.01
        and np.max(abs(inner[:, :, 1] - np.arange(h)[:, None])) < 0.01
    ):
        return None
    dx = np.diff(result, axis=1)[:-1]
    dy = np.diff(result, axis=0)[:, :-1]
    area = dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]
    if np.isfinite(area).all() and area.min() >= 0.4 and area.max() <= 2.2:
        return result


def _correction(gray, gutter, uncertain):
    stages = _stages.get()
    if not stages.waves:
        return _recheck(gray, None) if stages.tilt else None
    field = draft_map(gray, gutter) if uncertain else level_map(gray, zones=True, gutter=gutter)
    field = refine_axes(gray, field)
    if gutter:
        field = tight_fold_map(gray, field, gutter)
    return field if stages.tilt else _without_tilt(field, gray.shape)


def _rim(page, inside=None):
    """Suppress long slivers following the photographed boundary, not a crop."""
    h, w = page.shape[:2]
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    _, labels, s, _ = cv2.connectedComponentsWithStats((g < 242).astype(np.uint8))
    x, y, b, d, z = s[1:].T
    dx = np.minimum(x, w - x - b)
    dy = np.minimum(y, h - y - d)
    if inside is None:
        contact = (dx <= 2) | (dy <= 2)
    else:
        border = inside & ~cv2.erode(inside.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(
            bool
        )
        contact = np.bincount(labels[border], minlength=len(s))[1:] >= 10
    # Exclude coloured notes, including muted red or blue ballpoint.
    # Brown backing may itself form a large wedge at a corner.
    blue, green, red = cv2.split(page)
    chroma = cv2.absdiff(blue, red)
    brown = (red > green) & (green > blue) & (cv2.subtract(green, blue) > 10)
    color = ((chroma > 14) | (cv2.absdiff(green, red) > 14)) & ~brown
    count = np.bincount(labels[color], minlength=len(s))[1:]
    backing = np.bincount(labels[brown], minlength=len(s))[1:] > z * 0.5
    protected = (count > z * np.where(backing, 0.06, 0.02)) | (
        np.bincount(labels[chroma > 116], minlength=len(s))[1:] > 0
    )
    side = (
        (dx < 0.073 * w)
        & (b < 0.11 * w)
        & (d > 0.19 * h)
        & (d > 10 * b)
        & (contact | (d > 0.48 * h))
    )
    across = (dy < 0.045 * h) & (d < 0.063 * h) & (b > 0.11 * w) & (b > 5 * d) & contact
    corner = (
        contact
        & (dy < 0.033 * h)
        & (dx < 0.055 * w)
        & (b < 0.13 * w)
        & (d < 0.046 * h)
        & (z > 0.00086 * w * h)
    )
    remove = side | across | corner
    for pos in [x, w - x - b]:
        lines = (pos < 0.16 * w) & (d > 10 * b) & (d > 0.08 * h)
        if np.count_nonzero(lines & (d > 0.31 * h)) >= 4:
            remove |= lines | ((pos + b < 0.16 * w) & (d > 0.045 * h) & (d > 3 * b))
            remove |= (pos + b < 0.12 * w) & (d > 0.07 * h) & (dy < 0.06 * h) & (z > 0.0015 * w * h)
    remove &= ~protected
    if not remove.any():
        return page
    page = page.copy()
    page[np.r_[False, remove][labels]] = 255
    return page


def _finish_type(page, inside):
    # Strengthen faded strokes in the gutter. Leave near-white paper and
    # saturated notes alone.
    page = _rim(page, inside)
    value = np.arange(256, dtype=np.float32)
    lift = np.interp(value, [0, 45, 95, 170, 213, 225, 255], [0, 39, 73, 125, 179, 225, 255])
    out = cv2.LUT(page, np.uint8(lift))
    color = cv2.absdiff(page[:, :, 0], page[:, :, 1]) | cv2.absdiff(page[:, :, 1], page[:, :, 2])
    out[color > 10] = page[color > 10]
    return out


def _level(source, grid, small, paper, *, gutter=None, natural=0.0, uncertain=False, oblique=False):
    """Measure on the proof, then sample the original through the combined map."""
    h, w = paper.shape[:2]
    preview = cv2.resize(paper, (900, round(h * 900 / w)), interpolation=cv2.INTER_AREA)
    shape = preview.shape[:2]
    gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    field = _correction(gray, gutter, uncertain)
    if field is None:
        if not _stages.get().tone_adjust:
            return paper
        if natural:
            mixed = _mix_paper(_sample(source, grid, small), paper, natural, oblique)
            return clear_scene(mixed, small, grid) if oblique else mixed
        if gutter:
            paper = clear_scene(paper, small, grid)
        return _rim(paper)
    scale = np.float32([w / shape[1], h / shape[0]])
    size = tuple(np.rint(scale * field.shape[1::-1]).astype(int))
    coords = cv2.resize((field + 0.5) * scale - 0.5, size, interpolation=cv2.INTER_LINEAR)
    x, y = cv2.split(coords)
    inside = (x >= -0.5) & (x < w - 0.5) & (y >= -0.5) & (y < h - 0.5)
    # Interpolating source coordinates here avoids blurring the actual letters.
    composed = cv2.remap(grid, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    raw = _sample(source, composed, small)
    if not _stages.get().tone_adjust:
        raw[~inside] = 255
        return raw
    result = tone(raw, has_spine=bool(gutter))
    if natural:
        result = _mix_paper(raw, result, natural, oblique)
        result[~inside] = 255
        return clear_scene(result, small, composed) if oblique else result
    result[~inside] = 255
    if gutter:
        result = clear_scene(result, small, composed)
    return _finish_type(result, inside)


def _mix_paper(raw, cleaned, amount, flatten_background):
    mixed = cv2.addWeighted(
        strengthen(cleaned), 1 - amount, strengthen(raw, natural=True), amount, 0
    )
    if not flatten_background:
        return mixed
    # Estimate illumination over an area wider than a glyph. Lift only
    # the smooth, light part of the background, retaining coloured strokes.
    size = 2 * round(min(raw.shape[:2]) / 75) + 1
    field = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    field = cv2.GaussianBlur(field, (size, size), size / 5)
    gray = cv2.cvtColor(mixed, cv2.COLOR_BGR2GRAY)
    gain = np.clip((gray.astype(np.float32) - 165) / 65, 0, 1) * amount
    gain[np.ptp(raw, axis=2) > 80] = 0
    return cv2.add(mixed, np.uint8((255 - field) * gain[:, :, None]))


def relevel_placed(image):
    """Keep the original canvas. Move pixels only inside an existing blank margin."""
    h, w = image.shape[:2]
    if min(h, w) < 430 or not 0.55 < w / h < 1.8:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    preview = cv2.resize(gray, (900, round(h * 900 / w)), interpolation=cv2.INTER_AREA)
    field = square_columns(preview, level_map(preview, zones=True))
    field = refine_axes(preview, field)
    if field is None:
        return image
    ph, pw = preview.shape
    py, px = (field.shape[0] - ph) // 2, (field.shape[1] - pw) // 2
    disp = field[py : py + ph, px : px + pw].copy()
    disp[:, :, 0] -= np.arange(pw, dtype=np.float32)
    disp[:, :, 1] -= np.arange(ph, dtype=np.float32)[:, None]
    disp *= np.float32([w / pw, h / ph])
    # The displacement envelope plus cubic support must lie entirely
    # within white paper, including at the four corners.
    mx, my = np.ceil(np.max(abs(disp), axis=(0, 1))).astype(int) + 3
    if any(strip.min() < 250 for strip in (image[:my], image[-my:], image[:, :mx], image[:, -mx:])):
        return image
    # Dense coloured areas may be a stamp, artwork or handwritten notes.
    if np.count_nonzero(np.ptp(image, axis=2) > 15) > h * w * 0.001:
        return image
    coords = cv2.resize(disp, (w, h))
    coords[:, :, 0] += np.arange(w, dtype=np.float32)
    coords[:, :, 1] += np.arange(h, dtype=np.float32)[:, None]
    return cv2.remap(image, coords, None, cv2.INTER_CUBIC, borderValue=(255, 255, 255))


def _portrait(source, small):
    h, w = small.shape[:2]
    # Use the contour of the sheet only where both margins are visible.
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ink = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((23, 23), np.uint8))
    mask = ink > np.clip(np.percentile(ink, 97) * 0.48, 15, 45)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    x, y, bw, bh, area = stats[1:].T
    words = (
        (area > 9)
        & (area < 0.002 * h * w)
        & (bh >= 4)
        & (bh < 0.05 * h)
        & (bw < 0.075 * w)
        & (x > w * 0.065)
        & (x + bw < 0.935 * w)
        & (y > 0.015 * h)
        & (y + bh < 0.97 * h)
    )
    if np.count_nonzero(words) < 60:
        return None
    # Keep isolated characters such as footnotes and page numbers.
    x0, x1 = max(0, x[words].min() - 18), min(w, (x + bw)[words].max() + 18)
    y0, y1 = max(0, y[words].min() - 15), min(h, (y + bh)[words].max() + 15)
    if (x1 - x0) < 0.42 * w or (y1 - y0) < 0.48 * h:
        return None
    X, Y = np.meshgrid(
        np.linspace(x0, x1 - 1, 1510), np.linspace(y0, y1 - 1, round(1510 * (y1 - y0) / (x1 - x0)))
    )
    grid = np.float32(np.stack((X, Y), axis=2))
    return _frame(
        _level(source, grid, small, _paper(_sample(source, grid, small))), center_ink=True
    )


def _preview(source):
    h, w = source.shape[:2]
    return cv2.resize(source, (900, round(900 * h / w)), interpolation=cv2.INTER_AREA)


def _sample(source, grid, small):
    h, w = source.shape[:2]
    xy = (grid + 0.5) * np.float32([w / small.shape[1], h / small.shape[0]]) - 0.5
    return cv2.remap(source, xy, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _paper_margins(page, *, has_spine=False):
    """Clear only long edge traces. A stroke near a margin may be a note."""
    h, w = page.shape[:2]
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    # A thin trace at the very rim is usually the boundary between the
    # paper and its backing. A character, marker or rule that runs into
    # the body must keep the entire component.
    mask = (gray < 230).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, bw, bh, area = stats[1:].T
    dx = np.minimum(x, w - x - bw)
    dy = np.minimum(y, h - y - bh)
    vertical = (dx <= 2) & (bw < w * 0.016) & (bh > h * 0.25)
    horizontal = (dy <= 2) & (bh < h * 0.012) & (bw > w * 0.25)
    corner = (dx == 0) & (dy == 0) & (bw < w * 0.022) & (bh < h * 0.09) & (bh > h * 0.04)
    rim = vertical | horizontal | corner
    chroma = cv2.absdiff(page[:, :, 0], page[:, :, 1]) | cv2.absdiff(page[:, :, 2], page[:, :, 1])
    marked = np.unique(labels[chroma > 12])
    rim[marked[marked > 0] - 1] = False
    if has_spine:
        # A crease running down the entire inner boundary can include
        # a few coloured backing pixels at its tips.
        fold = (x + bw == w) & (bw < 0.030 * w) & (bh > h * 0.90)
        coloured = np.bincount(labels[chroma > 12], minlength=len(stats))[1:]
        rim |= fold & (coloured < area * 0.01)
    removed = np.r_[False, rim][labels]
    if removed.any():
        page = page.copy()
        page[removed] = 255
    return page


def _plate_offset(page):
    # Centre by the main ink block, including the caption or inscription.
    h, w = page.shape[:2]
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats((g < 165).astype(np.uint8))
    x, y, bw, bh, area = stats[1:].T
    subject = (area > 90) & (bh > 6) & (x > 3) & (x + bw < w - 3) & (y > 2) & (y + bh < h - 2)
    if not np.any(subject):
        return 0, 0

    def offset(pos, span, extent):
        bounds = pos[subject].min() + (pos + span)[subject].max()
        return int(np.clip((bounds - extent) / 2, -0.24 * extent, 0.24 * extent))

    return offset(x, bw, w), offset(y, bh, h)


def _soften_paper(leaf):
    """Reduce very pale mottling, leaving ink and colour intact."""
    gray = cv2.cvtColor(leaf, cv2.COLOR_BGR2GRAY)
    window = np.ones((9, 9), np.uint8)
    anchor = cv2.erode(gray, window)
    fade = np.clip((anchor.astype(np.float32) - 150) / 85, 0, 1)
    stroke = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, window)
    fade[(np.ptp(leaf, axis=2) > 12) | (stroke > 25)] = 0
    return cv2.add(leaf, cv2.convertScaleAbs((255 - leaf) * fade[:, :, None] * 0.83))


def _plates(pages):
    if not _stages.get().layout:
        result = []
        for page in pages:
            slope = caption_slope(page) if _stages.get().tilt else 0
            if not slope:
                result.append(page)
                continue
            h, w = page.shape[:2]
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), np.degrees(np.arctan(slope)), 1)
            size = np.ceil(abs(matrix[:, :2]) @ [w, h]).astype(int)
            matrix[:, 2] += (size - [w, h]) / 2
            result.append(
                cv2.warpAffine(
                    page, matrix, tuple(size), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)
                )
            )
        return result
    # Keep both plates at one scale. Extend with white, never trim the
    # opposite margin to move a subject towards the centre.
    offsets = [_plate_offset(page) for page in pages]
    h, w = pages[0].shape[:2]
    dx, dy = np.max(np.abs(offsets), axis=0)
    ratio = min(1600 / (w + 2 * dx), 2280 / (h + 2 * dy))
    result = []
    for page, (ox, oy) in zip(pages, offsets):
        canvas = np.full((2480, 1748, 3), 255, np.uint8)
        x, y = round(874 - (w / 2 + ox) * ratio), round(1240 - (h / 2 + oy) * ratio)
        size = round(w * ratio), round(h * ratio)
        slope = caption_slope(page) if _stages.get().tilt else 0
        if slope:
            # Keep the whole engraving rigid. Protect all four corners.
            matrix = cv2.getRotationMatrix2D(
                (w / 2 + ox, h / 2 + oy), float(np.degrees(np.arctan(slope))), ratio
            )
            matrix[:, 2] += [874 - w / 2 - ox, 1240 - h / 2 - oy]
            pts = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
            corners = cv2.transform(pts, matrix)
            if np.all((corners > 2) & (corners < [1746, 2478])):
                result.append(
                    cv2.warpAffine(
                        page,
                        matrix,
                        (1748, 2480),
                        flags=cv2.INTER_CUBIC,
                        borderValue=(255, 255, 255),
                    )
                )
                continue
        canvas[y : y + size[1], x : x + size[0]] = cv2.resize(
            page, size, interpolation=cv2.INTER_AREA
        )
        result.append(canvas)
    return result


def _frame(image, *, center_ink=False):
    if not _stages.get().layout:
        return image.copy()
    h, w = image.shape[:2]
    W, H = (1748, 2480) if h >= w else (2480, 1748)
    ratio = min((W - 280) / w, (H - 320) / h)
    size = (max(1, round(ratio * w)), max(1, round(ratio * h)))
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if ratio <= 1 else cv2.INTER_CUBIC)
    x, y = (W - size[0]) // 2, (H - size[1]) // 2
    if center_ink:
        # Move the whole image within the white margin. A stray note is
        # never cropped to get a more symmetrical text block.
        ink = np.count_nonzero(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 175, axis=0)
        body = np.flatnonzero(ink > size[1] * 0.015)
        if len(body) > size[0] * 0.2:
            x = int(np.clip((W - body[0] - body[-1]) // 2, 10, W - size[0] - 10))
    result = np.full((H, W, 3), 255, np.uint8)
    result[y : y + size[1], x : x + size[0]] = image
    return result


def surface(im):
    h, w = im.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    body = lab[h // 4 : h * 3 // 4, w * 3 // 10 : 7 * w // 10].reshape(-1, 3)
    paper = np.median(body[body[:, 0] >= np.percentile(body[:, 0], 60)], axis=0)
    delta = np.linalg.norm(lab[:, :, 1:] - paper[1:], axis=-1)
    score = lab[:, :, 0] - np.minimum(2.85 * delta, 108)
    score[delta > 19] -= 40
    floor = float(paper[0] - max(45, 0.26 * paper[0]))
    mask = (score > floor).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) < 2:
        return mask
    return ((labels > 0) & (stats[labels, 4] > 0.065 * w * h)).astype("uint8")


def side(mask, right):
    h, w = mask.shape
    if right:
        mask = mask[:, ::-1]
    ys = np.arange(h)
    x = mask.argmax(axis=1)
    wide = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 61), np.uint8))
    x[wide.any(axis=1)] = wide.argmax(axis=1)[wide.any(axis=1)]
    # favor a long, continuous side edge
    ys = ys[(mask.sum(1) > 0.25 * w) & (x < 0.44 * w)]
    if len(ys) < 0.27 * h:
        return
    X = x[ys]
    k = np.arange(-1.35, 0.71, 0.01)
    votes = np.rint((X[None, :] - k[:, None] * (ys - h / 2)) / 5).astype("int32") + 500
    a = np.stack([np.bincount(v, minlength=1000) for v in votes])
    j, b = np.unravel_index(a.argmax(), a.shape)
    inliers = np.abs(X - (k[j] * (ys - h / 2) + 5 * (b - 500))) < 11
    if inliers.sum() < 0.17 * h:
        return
    y = ys[inliers]
    xx = X[inliers]
    xx = w - 1 - xx if right else xx
    return np.polyfit(y, xx, 1), y.min(), y.max(), len(y)


def base(a, mask=None):
    h, w = a.shape[:2]
    m = surface(a) if mask is None else mask
    result = []
    for right in [False, True]:
        sidefit = side(m, right)
        if sidefit is None:
            return
        poly, start, end, _ = sidefit
        span = m.sum(axis=1)
        active = np.flatnonzero(span > 0.28 * w)
        if len(active) < 0.33 * h:
            return
        q = []
        for j, y in enumerate([start, end]):
            ym = active[-1] if j else active[0]
            if j and ym - y > 0.13 * h or not j and y - ym > 0.13 * h:
                y = ym
            for it in range(3):
                x = round(np.polyval(poly, y))
                xx = x + (1 - 2 * right) * np.linspace(0.025, 0.11, 24) * w
                xx = np.clip(np.int32(xx), 0, w - 1)
                yy = m[:, xx].argmax(axis=0) if not j else h - m[::-1, xx].argmax(axis=0) - 1
                val = np.median(yy)
                if abs(val - y) < 0.2 * h:
                    y = val
            q.append([np.polyval(poly, y), y])
        result += q if not right else q[::-1]
    pts = np.float32(result)[[0, 3, 2, 1]]
    W, H = 800, 540
    ref = np.float32([[0, 100], [W - 1, 100], [W - 1, H - 101], [0, H - 101]])
    if not cv2.isContourConvex(pts):
        return
    mat = cv2.getPerspectiveTransform(ref, pts)

    def warp(img):
        return cv2.warpPerspective(img, mat, (W, H), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)

    page = warp(a)
    return page, warp(m * 255), mat, pts


def edge(m):
    h, w = m.shape
    t = m.argmax(0)
    b = h - 1 - m[::-1].argmax(0)
    return t, b


def notch(m):
    t, b = edge(m > 100)

    def recess(a):
        # smooth ink gap, bridge narrow breaks
        p = cv2.morphologyEx(
            a.astype(np.float32)[None], cv2.MORPH_OPEN, np.ones((1, 29), np.uint8)
        )[0]
        p = cv2.GaussianBlur(p[None], (41, 1), 7)[0]
        score = p - 0.5 * (np.roll(p, 86) + np.roll(p, -86))
        score[:245] = score[560:] = 0
        i = int(score.argmax())
        return i, int(p[i]), int(score[i])

    return recess(t), recess(b)


def spine(page, m):
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y = np.arange(128, 411, 2)[:, None, None]
    c = np.arange(220, 581)[None, :, None]
    k = np.arange(-0.50, 0.501, 0.01)[None, None, :]
    pos = np.rint(c + (y - 270) * k).astype("int32")

    def at(a):
        return a[y, pos]

    # Edge continuity: a dark crease or bright trough between blocks.
    g = cv2.GaussianBlur(gray, (3, 11), 1, 3)
    contrast = cv2.blur(g, (37, 1)) - g
    slope = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
    gx = at(slope)
    narrow = at(cv2.blur(g, (9, 1)) - g)
    shade = at(contrast)
    val = np.clip(shade, -9, 25) * 0.37 + np.minimum(abs(gx), 15) + np.clip(narrow, -6, 16) * 0.45
    score = val.mean(axis=0) + abs(np.clip(gx, -10, 10).mean(axis=0))
    score -= np.abs(c[0] - 400) * 0.009
    (xt, yt, st), (xb, yb, sb) = notch(m)
    if st > 10 and (yt < 165 or abs(xt - 400) < 85):
        score -= np.minimum(30, np.abs(c[0] + (min(yt, 160) - 270) * k[0] - xt) * 0.55)
    if sb > 10 and abs(xb - xt) < 70:
        score -= np.minimum(18, np.abs(c[0] + (min(yb, 480) - 270) * k[0] - xb) * 0.28)
    idx = np.unravel_index(score.argmax(), score.shape)
    return c[0, idx[0], 0], k[0, 0, idx[1]], score[idx]


def prepared(a, mask=None):
    r = base(a, mask)
    if not r:
        return
    page, mask, mat, pts = r
    x, k, score = spine(page, mask)
    h, w = page.shape[:2]
    yy = np.arange(h, dtype=np.float32)[:, None]
    xx = x + k * (yy - h / 2)
    ux = np.linspace(-1, 1, w, dtype=np.float32)
    xx = xx + np.minimum(ux, 0) * xx + np.maximum(ux, 0) * (w - 1 - xx)
    page2 = cv2.remap(page, xx.astype("float32"), np.broadcast_to(yy, xx.shape), cv2.INTER_LINEAR)
    mask2 = cv2.remap(mask, xx.astype("float32"), np.broadcast_to(yy, xx.shape), cv2.INTER_LINEAR)
    return page2, mask2, mat, x, k, score


def trace(page, mask, lower=False):
    if lower:
        page = page[::-1]
        mask = mask[::-1]
    h, w = page.shape[:2]
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # gradients from outer to inner
    f = cv2.GaussianBlur(g, (9, 5), 2, 1.3)
    relief = np.roll(f, -3, axis=0) - np.roll(f, 3, axis=0)
    fm = cv2.GaussianBlur(mask.astype(np.float32), (9, 9), 2.5)
    y = np.arange(h)[:, None]
    score = (
        np.clip(relief, -25, 70)
        + 0.12 * (np.roll(fm, -4, axis=0) - np.roll(fm, 4, axis=0))
        - 0.12 * abs(y - 100)
    )
    score[:6] = score[-6:] = -20
    top = 235
    score = score[:top:2, ::2].astype("float32")
    yy, xx = score.shape
    cost = score[:, 0]
    path = np.empty_like(score, dtype=np.int16)
    axis = np.arange(yy)
    off = np.arange(-2, 3)[:, None]
    idx = np.clip(axis + off, 0, yy - 1)
    penalty = abs(off) * 5
    for j in range(1, xx):
        c = cost[idx] - penalty
        k = np.argmax(c, axis=0)
        path[:, j] = idx[k, axis]
        cost = score[:, j] + c[k, axis]
    i = np.argmax(cost)
    res = np.empty(xx)
    for j in range(xx - 1, -1, -1):
        res[j] = i * 2
        i = path[i, j]
    result = np.interp(np.arange(w), np.arange(xx) * 2, res)
    result = cv2.GaussianBlur(result[None], (29, 1), 5)[0]
    # bridge short occlusions on otherwise flat edges
    for a in (result[: w // 2], result[w // 2 :]):
        y0 = np.median(a)
        if (np.abs(a - y0) < 10).mean() > 0.56:
            sel = np.flatnonzero(abs(a - y0) < 14)
            a[:] = np.interp(np.arange(len(a)), sel, a[sel])
        # remove staircase along flecked paper
        a[:] = cv2.GaussianBlur(a[None], (0, 0), 12, borderType=cv2.BORDER_REPLICATE)[0]
    return h - 1 - result if lower else result


def leaf_grid(t, b, x, k, right, mat, shape=(1504, 2112)):
    h, w = 540, 800
    W, H = shape
    # Uniform spread halves in rectified space.
    u = np.linspace(0.5, 1, W) if right else np.linspace(0, 0.5, W)
    col = u * (w - 1)
    top = np.interp(col, np.arange(w), t)
    bot = np.interp(col, np.arange(w), b)
    v = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    yy = (1 - v) * (top + 2.5) + v * (bot - 2.5)
    mid = x + (yy - h / 2) * k
    xx = mid + np.minimum(u * 2 - 1, 0) * mid + np.maximum(u * 2 - 1, 0) * (w - 1 - mid)
    uv = np.stack([xx, yy], axis=-1).astype("float32")
    return cv2.perspectiveTransform(uv, mat)


def support(im, outside):
    # identify a fabric weight straddling a side edge, against a dark background
    h, w = im.shape[:2]
    bg = cv2.cvtColor(cv2.resize(outside, (outside.shape[1], h)), cv2.COLOR_BGR2GRAY)
    across = np.median(bg, axis=1)
    if np.median(across) > 70:
        return
    a = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    smooth = cv2.blur(a, (21, 21)).astype("float32")
    b = smooth[:, :, 2]
    tint = np.median(b[:, w // 3 : w * 2 // 3])
    if tint < 140:
        return
    mid = (b < tint - 4) & (smooth[:, :, 0] > 110)
    shadow = smooth[:, :, 0] < np.median(smooth[:, :, 0]) * 0.79
    blob = cv2.morphologyEx(
        (mid | shadow).astype("uint8"), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)
    )
    _, ids, stats, _ = cv2.connectedComponentsWithStats(blob)
    for i, (x, y, ww, hh, size) in enumerate(stats[1:], 1):
        if (
            x > 3
            or ww < 0.12 * w
            or ww > 0.46 * w
            or y < h * 0.06
            or y + hh > 0.97 * h
            or size < ww * hh * 0.42
        ):
            continue
        if np.mean(across[y : y + hh] > 95) < 0.46:
            continue
        region = ids == i
        if np.mean(mid[region]) < 0.46 or np.mean(shadow[region]) < 0.055:
            continue
        hull = cv2.convexHull(cv2.findNonZero(region.astype("uint8")))
        mask = cv2.fillConvexPoly(np.zeros_like(blob), hull, 1)
        mask = cv2.dilate(mask, np.ones((37, 37), np.uint8))
        # Never clear a patch with small dark writing in the foreground
        ink = cv2.morphologyEx(a[:, :, 0], cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
        if np.any((ink > 70) & (mask != 0)):
            continue
        # A coloured note on the paper can have the same luminance as
        # the weight. Check for local chromatic strokes independently.
        local = cv2.absdiff(a[:, :, 1:], cv2.blur(a[:, :, 1:], (17, 17)))
        if np.any((np.max(local, axis=2) > 18) & (mask != 0)):
            continue
        return mask > 0


def tone(im, *, has_spine=False):
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0.85)
    field = cv2.GaussianBlur(
        cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((49, 49), np.uint8)), (31, 31), 7
    )
    norm = cv2.divide(gray, cv2.max(field, 10), scale=255.0)
    depth = 255 - norm
    core = depth[h // 12 : -h // 12, w // 9 : -w // 9]
    contrast = np.percentile(core, 99.1)
    gain = np.clip(216 / max(contrast - 8, 20), 1.25, 5.5)
    # protect faint strokes
    noise = np.clip(np.percentile(core, 48) * 1.65, 4, 18)
    corrected = np.uint8(np.clip(255 - (np.arange(256) - noise) * gain, 0, 255))
    result = cv2.LUT(depth, corrected)
    # Retain ink that differs in hue from the local paper.
    rgb = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    tint = cv2.resize(cv2.resize(lab[:, :, 1:], (12, 16), interpolation=cv2.INTER_AREA), (w, h))
    delta = cv2.absdiff(lab[:, :, 1:], tint)
    color = np.max(delta, axis=2) >= 15
    # A muted red rule on grey paper can sit below the general colour
    # threshold. Confirm the local red/green change over a small patch.
    redness = cv2.subtract(lab[:, :, 1], tint[:, :, 0])
    color |= (redness >= 6) & (cv2.blur(redness, (5, 5)) >= 8)
    rgb[color] = im[color]
    return _paper_margins(rgb, has_spine=has_spine)


def ruled_grid(small):
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 9
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(mask, np.ones((3, 3), np.uint8))
    )
    h, w = g.shape
    for idx in np.argsort(stats[1:, -1])[::-1][:3] + 1:
        x, y, bw, bh, size = stats[idx]
        if 0.4 * w < bw < 0.86 * w and bh > 0.56 * h and size / (bw * bh) < 0.55:
            yield (labels == idx).astype(np.uint8) * 255


def flatten_table(small):
    h, w = small.shape[:2]
    for grid in ruled_grid(small):
        yy, xx = np.where(grid > 0)
        x0, x1 = xx.min(), xx.max()
        y0, y1 = yy.min(), yy.max()
        cols = np.arange(x0, x1 + 1)
        top = grid.argmax(axis=0)[cols]
        bottom = h - 1 - grid[::-1].argmax(axis=0)[cols]
        good = ((bottom - top) > 0.74 * (y1 - y0)) & (top >= y0) & (bottom <= y1)
        if good.mean() < 0.8:
            continue
        rows = np.arange(y0, y1 + 1)
        left = grid.argmax(axis=1)[rows]
        right = w - 1 - grid[:, ::-1].argmax(axis=1)[rows]
        valid = ((right - left) > 0.7 * (x1 - x0)) & (left >= x0) & (right <= x1)
        if valid.mean() < 0.8:
            continue
        A, B = np.polyfit(rows[valid], left[valid], 1), np.polyfit(rows[valid], right[valid], 1)
        center = (y0 + y1) / 2
        a, b = np.polyval(A, center), np.polyval(B, center)
        u = np.arange(w)[None, :]
        v = np.arange(h)[:, None]

        # interpolate the traced top and bottom table rules, continuing to the margins
        def trace(y, ref):
            ok = good & (cols > x0 + 0.07 * (x1 - x0)) & (cols < x1 - 0.07 * (x1 - x0))
            fit = np.polyval(np.polyfit(cols[ok], y[ok], 3), np.clip(u, x0, x1))
            return fit - np.median(fit[0, cols])

        Y = v + (trace(top, y0) * (y1 - v) + trace(bottom, y1) * (v - y0)) / (y1 - y0)
        X = np.polyval(A, Y) + (u - a) / (b - a) * (np.polyval(B, Y) - np.polyval(A, Y))
        xy = np.float32(np.stack([X, Y], axis=-1))
        rect = cv2.remap(grid, xy, None, cv2.INTER_LINEAR)
        lines = np.flatnonzero(rect.mean(axis=0) > 100)
        peaks = np.array(
            [
                np.mean(group)
                for group in np.split(lines, np.where(np.diff(lines) > 5)[0] + 1)
                if len(group)
            ]
        )
        if len(peaks) < 5:
            continue
        # Vertical position of ink within the repeated cell rows determines the heading direction.
        corrected = cv2.remap(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), xy, None, cv2.INTER_LINEAR)
        black = cv2.morphologyEx(corrected, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
        counts = []
        for start, end in zip(peaks, peaks[1:]):
            if end - start < 20:
                continue
            region = black[y0:y1, int(start) + 5 : int(end) - 5]
            counts.append(
                (region[:, : region.shape[1] // 2].mean(), region[:, region.shape[1] // 2 :].mean())
            )
        if len(counts) < 4:
            continue
        L, R = np.mean(counts, axis=0)
        return xy, peaks, (a, b, y0, y1), L, R


def _table(source, small):
    hit = flatten_table(small)
    if not hit:
        return
    xy, _, (x1, x2, y1, y2), low, high = hit
    if max(low, high) < 1.07 * min(low, high) or min(low, high) < 1:
        return
    # Keep the footer below the grid. A curved grid cannot justify
    # deleting the page number or the surrounding source notes.
    if np.min(np.diff(xy[:, :, 1], axis=0)) < 0.6 or np.min(np.diff(xy[:, :, 0], axis=1)) < 0.6:
        return
    h, w = small.shape[:2]
    y_start = max(0, int(y1 - 0.035 * h))
    y_stop = min(h, int(y2 + 0.045 * h))
    x_start = max(0, round(x1 - 0.20 * w))
    x_stop = min(w, round(x2 + 0.07 * w))
    stages = _stages.get()
    if stages.waves and not stages.tilt:
        xy = _without_tilt(xy, (h, w))
    if not stages.waves or xy is None:
        y, x = np.indices((h, w), np.float32)
        xy = np.stack((x, y), axis=2)
    grid = xy[y_start:y_stop, x_start:x_stop]
    scale = min(3.0, source.shape[1] / w)
    grid = cv2.resize(grid, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    grid = np.ascontiguousarray(np.rot90(grid, 1 if high > low else -1))
    paper = _paper(_sample(source, grid, small))
    field = table_map(paper) if stages.waves else None
    if field is not None and not stages.tilt:
        field = _without_tilt(field, paper.shape[:2])
    if not stages.waves and stages.tilt:
        field = _recheck(cv2.cvtColor(paper, cv2.COLOR_BGR2GRAY), None)
    if field is not None and not stages.waves:
        inside = (
            (field[:, :, 0] >= 0)
            & (field[:, :, 0] < grid.shape[1])
            & (field[:, :, 1] >= 0)
            & (field[:, :, 1] < grid.shape[0])
        )
    if field is not None:
        grid = cv2.remap(grid, field, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        paper = _paper(_sample(source, grid, small))
        if not stages.waves:
            paper[~inside] = 255
    return _frame(_rim(paper) if stages.tone_adjust else paper)


def _spread_risk(leaves):
    """Flag near-empty pairs and clusters of possible letters along a cut."""
    empty = True
    crowded = False
    for leaf in leaves:
        gray = cv2.cvtColor(leaf, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        body = gray[2 * h // 5 : 4 * h // 5, w // 10 : -w // 10]
        empty &= np.mean(body < 180) < 0.001
        _, _, stats, _ = cv2.connectedComponentsWithStats((gray < 165).astype(np.uint8))
        x, y, bw, bh, area = stats[1:].T
        letters = (
            (bw > 3)
            & (bw < 0.08 * w)
            & (bh > 4)
            & (bh < 0.06 * h)
            & (area > 24)
            & (y > 0.04 * h)
            & (y < 0.96 * h)
        )
        for distance in (x, w - x - bw):
            close = letters & (distance < 0.013 * w)
            crowded |= np.count_nonzero(close) >= 5 or (
                np.count_nonzero(close) >= 3 and np.count_nonzero(close & (distance < 6)) >= 2
            )
    if empty:
        return "missing_detail"
    if crowded:
        return "crowded_edge"


def _leaf_view(grid):
    """Keep the original cut. Extend columns to omit boundary straightening."""
    stages = _stages.get()
    if stages.waves and stages.tilt:
        return grid
    h, w = grid.shape[:2]
    x = np.linspace(-1, 1, w)
    edges = grid[[0, -1], :, 1]
    slopes = (edges @ x) / (x @ x)
    trend = slopes[:, None] * x
    bend = edges - trend
    # A straight output boundary preserves waves in the sampled source.
    change = np.zeros_like(edges)
    if not stages.waves:
        change -= bend
    if not stages.tilt:
        change -= trend
    change[0] -= change[0].max()
    change[1] -= change[1].min()
    direction = grid[-1] - grid[0]
    if np.min(direction[:, 1]) <= 0:
        raise ValueError("Unsafe photo leaf direction")
    offsets = change[:, :, None] * (direction / direction[:, 1:])
    result = grid + np.linspace(offsets[0], offsets[1], h, dtype=np.float32)
    if not _valid_grid(result):
        raise ValueError("Unsafe photo leaf geometry")
    return result


def _title(leaf):
    stages = _stages.get()
    if not stages.waves:
        return None
    coords = title_map(leaf)
    return coords if stages.tilt else _without_tilt(coords, leaf.shape[:2])


def _support_mask(im, grid, small):
    outside = cv2.remap(
        small,
        (2 * grid[:, :1] - grid[:, 912:1248:14]).astype("float32"),
        None,
        cv2.INTER_LINEAR,
    )
    return support(cv2.resize(im, (940, 1320), interpolation=cv2.INTER_AREA), outside)


def _primary(source: np.ndarray) -> tuple[list[np.ndarray], str]:
    """Return full-res proof pages and a review reason. Never alter input pixels."""
    h, w = source.shape[:2]
    if min(h, w) < 430 or not 0.55 < w / h < 2.1:
        return [_frame(source)], "resolution_or_aspect"
    small = _preview(source)
    if w < h:
        table = _table(source, small)
        if table is not None:
            return [table], "check_table_direction"
        portrait = _portrait(source, small)
        if portrait is None:
            return [_frame(source)], "missing_edges"
        return [portrait], "single_page"
    fit = prepared(small)
    if fit is None:
        return [_frame(source)], "missing_edges"
    page, m, mat, x, k, score = fit
    # A reliable central notch can anchor even a pale crease.
    (xt, _, depth), _ = notch(m)
    if score < 4 and not (depth > 18 and abs(xt - 400) < 24):
        return [_frame(source)], "ambiguous_spread"
    t, b = trace(page, m), trace(page, m, True)
    if np.min(b - t) < 164 or np.ptp(t) > 175 or np.min(t) < 40 or m[:20].mean() > 10:
        return [_frame(source)], "incomplete_surface"
    # A proposed outer edge through a printed heading is unsafe. Colour
    # crossing the gutter may be an underline shared between the two pages.
    border = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    detail = cv2.morphologyEx(border, cv2.MORPH_BLACKHAT, np.ones((13, 13), np.uint8))
    if np.mean(detail[t.astype(int) + 5, np.arange(len(t))] > 27) > 0.05:
        return [_frame(source)], "edge_content"
    seam = page[150:405, 390:410]
    saturated = (np.ptp(seam, axis=2) > 110) & (np.max(seam, axis=2) > 120)
    if np.count_nonzero(saturated) >= 6:
        return [_frame(source)], "colour_at_fold"
    leaves = []
    covers = []
    reason = "check_gutter"
    for right in [False, True]:
        grid = leaf_grid(t, b, x, k, right, mat)
        if not np.isfinite(grid).all():
            return [_frame(source)], "invalid_grid"
        yy, xx = np.gradient(grid[::28, ::28], axis=(0, 1))
        if (xx[:, :, 0] * yy[:, :, 1] - xx[:, :, 1] * yy[:, :, 0]).min() <= 0:
            return [_frame(source)], "folded_grid"
        im = _sample(source, grid, small)
        if right:
            grid = grid[:, ::-1]
            im = im[:, ::-1]
        cover = _support_mask(im, grid, small)
        covers.append(cover)
        result = tone(im, has_spine=True)
        if cover is not None:
            result[
                cv2.resize(
                    cover.astype("uint8"), result.shape[1::-1], interpolation=cv2.INTER_NEAREST
                )
                > 0
            ] = 255
            reason = "support_occlusion"
        leaves.append(result[:, ::-1] if right else result)
    # Classify the original automatic cut even when displaying raw paper.
    risk = _spread_risk(leaves)
    if risk == "missing_detail":
        return [_frame(source)], risk
    if reason == "support_occlusion":
        stages = _stages.get()
        for idx, (leaf, cover) in enumerate(zip(leaves, covers, strict=True)):
            grid = None
            if not (stages.waves and stages.tilt and stages.tone_adjust):
                grid = _leaf_view(leaf_grid(t, b, x, k, bool(idx), mat))
                raw = _sample(source, grid, small)
                leaf = _paper(raw, has_spine=True)
                if stages.tone_adjust:
                    cover = (
                        _support_mask(raw[:, ::-1], grid[:, ::-1], small)
                        if idx
                        else _support_mask(raw, grid, small)
                    )
            coords = _title(leaf)
            if grid is None and coords is None:
                continue
            if coords is not None:
                if grid is None:
                    grid = leaf_grid(t, b, x, k, bool(idx), mat)
                grid = cv2.remap(grid, coords, None, cv2.INTER_LINEAR)
                leaf = _paper(_sample(source, grid, small), has_spine=True)
            if cover is not None and stages.tone_adjust:
                mask = cover[:, ::-1] if idx else cover
                mask = cv2.resize(
                    mask.astype("uint8"), leaf.shape[1::-1], interpolation=cv2.INTER_NEAREST
                )
                if coords is not None:
                    mask = cv2.remap(mask, coords, None, cv2.INTER_NEAREST)
                leaf[mask > 0] = 255
            leaves[idx] = leaf
        return _plates(
            [_soften_paper(leaf) for leaf in leaves] if stages.tone_adjust else leaves
        ), reason
    faint = np.percentile(detail[150:405, 100:700], 98) < 30
    if risk:
        reason = risk
    elif faint:
        reason = "low_contrast"
    if risk == "crowded_edge":
        retry = _rescue(source, risk)
        if retry is not None:
            return retry
    oblique = False
    if (faint or risk) and score < 4:
        # A book block seen almost edge-on is wider than its top sheet.
        # Anchor only the draft to the empty gutter between columns.
        dx, dk, mid, cost, old = _gap(page, t, b)
        if 12 < abs(dx) <= 35 and abs(dk) < 0.06 and cost < old * 0.65:
            scale = (x if dx < 0 else 799 - x) / 400
            x += scale * (dx + dk * (270 - mid))
            k += scale * dk
            oblique = True
    if faint or risk or reason == "check_gutter":
        # A clipped highlight in the cleanup must not make a whole run
        # of weak type disappear in a tentative split.
        for idx, leaf in enumerate(leaves):
            grid = leaf_grid(t, b, x, k, bool(idx), mat)
            if oblique:
                grid = _printed_edge(source, small, grid, bool(idx))
                if not _valid_grid(grid):
                    return [_frame(source)], "invalid_grid"
            grid = _leaf_view(grid)
            stages = _stages.get()
            if oblique or not (stages.waves and stages.tilt and stages.tone_adjust):
                leaf = _paper(_sample(source, grid, small), has_spine=True)
            leaves[idx] = _level(
                source,
                grid,
                small,
                leaf,
                gutter="left" if idx else "right",
                natural=0.50 if faint else 0,
                oblique=oblique,
            )
    return [_frame(leaf, center_ink=reason == "check_gutter") for leaf in leaves], reason


def _printed_edge(source, small, grid, right):
    """Follow a receding outer print margin only in a speculative spread."""
    h, w = grid.shape[:2]
    width = 900
    height = round(h * width / w)
    preview = cv2.resize(grid, (width, height))
    if not right:
        preview = preview[:, ::-1]
    raw = _sample(source, preview, small)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    strokes = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((25, 1), np.uint8))
    samples = []
    radius = round(height / 20)
    for y in np.rint(np.linspace(0.11, 0.86, 10) * height).astype(int):
        density = strokes[y - radius : y + radius].mean(axis=0).astype(np.float32)
        density = cv2.blur(density[None], (29, 1))[0]
        ink = np.flatnonzero(density > max(3.1, np.percentile(density, 85) * 0.55))
        if len(ink) > 0.4 * width and ink[-1] - ink[0] > 0.5 * width:
            samples.append((y, ink[-1]))
    if len(samples) < 8:
        return grid
    y, x = np.transpose(samples)
    fit = np.polyfit(y, x, 1)
    agree = abs(np.polyval(fit, y) - x) < width * 0.03
    if agree.sum() < 8 or not 0.09 < abs(fit[0]) < 0.28:
        return grid
    fit = np.polyfit(y[agree], x[agree], 1)
    edge = np.polyval(fit, np.arange(height)) + width * 0.085
    if edge.min() < 0.65 * width or edge.max() > 1.05 * width:
        return grid
    # Do not let a proposed outer edge cut through a second column.
    beyond = np.arange(width)[None, :] > edge[:, None]
    # Colour fringes produced by the camera alternate at pixel scale.
    # Test chroma relative to the surrounding paper as well as solid pen.
    chroma = cv2.cvtColor(raw, cv2.COLOR_BGR2LAB)[:, :, 1:]
    tint = cv2.blur(chroma, (41, 41))
    marks = np.max(cv2.absdiff(cv2.blur(chroma, (5, 5)), tint), axis=2) > 28
    marked = beyond & (marks | (np.ptp(raw, axis=2) > 135))
    if (
        np.any(beyond & (strokes > 48))
        or cv2.boxFilter(marked.astype(np.uint8), cv2.CV_32S, (13, 13), normalize=False).max() >= 6
    ):
        return grid
    scale = np.interp(np.linspace(0, height - 1, h), np.arange(height), np.minimum(edge / width, 1))
    yy, xx = np.indices((h, w), np.float32)
    if not right:
        xx = w - 1 - xx
    xx *= np.float32(scale[:, None])
    if not right:
        xx = w - 1 - xx
    return cv2.remap(grid, xx, yy, cv2.INTER_LINEAR)


def _paper_mask(a):
    h, w = a.shape[:2]
    lab = cv2.cvtColor(cv2.blur(a, (7, 7)), cv2.COLOR_BGR2LAB).astype("float32")
    g, u, v = cv2.split(lab)
    sample = lab[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].reshape(-1, 3)
    light = np.percentile(sample[:, 0], 84)
    _, A, B = np.median(sample[sample[:, 0] >= np.percentile(sample[:, 0], 55)], axis=0)
    limit = np.clip(light * 0.45, 65, 136)
    mask = (g > limit) & (abs(u - A) < 13) & (abs(v - B) < 18)
    if light < 200:
        mask &= v > min(124, B - 3)
    if light > 200:
        mask = (abs(u - A) < 14) & (abs(v - B) < 26) & (g > max(light * 0.35, 82))
    if light < 200 and u[:, 0].mean() > A + 3 and v[:, 0].mean() > B + 3:
        mask &= (u < A + 6) & (v < B + 8)
    if B > 143:
        mask &= v > B - 12
    raw = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((19, 21), np.uint8))
    _, ls, ss, _ = cv2.connectedComponentsWithStats(raw)
    return ((ls > 0) & (ss[ls, 4] > 0.07 * w * h)).astype(np.uint8)


def _gap(page, t, b):
    # search in rectified coordinates for a stripe with few strokes along its length
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
    v0 = int(np.percentile(t[370:430], 90)) + 14
    v1 = int(np.percentile(b[370:430], 10)) - 14
    if v1 - v0 < 120 or v0 < 2 or v1 > len(g) - 2:
        return (0, 0, 0, 0, 0)
    detail = np.minimum(np.abs(g[4:] - g[:-4]), 24)
    detail = cv2.blur(detail, (9, 1))
    yy = np.arange(v0, v1, 2)[:, None, None]
    mid = (v0 + v1) / 2
    slope = np.arange(-0.115, 0.116, 0.005)[None, :, None]
    shifts = np.arange(-42, 43)[None, None, :]
    xx = 400 + shifts + np.rint((yy - mid) * slope).astype("int32")
    err = detail[yy - 2, xx].mean(axis=0)
    cost = err + 0.018 * abs(shifts[0]) + 0.95 * abs(slope[0])
    i, j = np.unravel_index(cost.argmin(), cost.shape)
    return int(shifts[0, 0, j]), float(slope[0, i, 0]), mid, err[i, j], err[23, 42]


def _smooth_edge(edge):
    out = []
    for side, p in enumerate((edge[:400], edge[400:])):
        q = p.astype(np.float32)
        xp = np.arange(len(q))
        # High curvature near the fold can be genuine. At the outer corners
        # page blocks, clasps or backing can pull the contour down.
        confidence = (q > 4) & (q < 535)
        confidence[: (17 if side else 68)] = False
        confidence[-(68 if side else 17) :] = False
        if confidence.sum() < 220:
            return
        for sigma in (35, 18):
            samples = np.interp(xp, xp[confidence], q[confidence])
            estimate = cv2.GaussianBlur(
                samples[None], (0, 0), sigma, borderType=cv2.BORDER_REPLICATE
            )[0]
            confidence &= abs(estimate - q) < max(16, 0.75 * sigma)
            if confidence.sum() < 210:
                return
        idx = np.flatnonzero(confidence)
        res = np.interp(xp, idx, q[idx])
        for pts, sl in [(idx[:45], slice(0, idx[0])), (idx[-45:], slice(idx[-1] + 1, None))]:
            slope, offset = np.polyfit(pts, q[pts], 1)
            res[sl] = np.clip(slope * xp[sl] + offset, res[sl] - 37, res[sl] + 37)
        out.append(cv2.GaussianBlur(res[None], (0, 0), 10, borderType=cv2.BORDER_REPLICATE)[0])
    return np.concatenate(out)


def _sides(p, m, x, k):
    t, b = edge(m > 120)
    t, b = _smooth_edge(t), _smooth_edge(b)
    if t is None or b is None:
        return
    dx, dk, mid, d, old = _gap(p, t, b)
    # Use empty, brightly lit gutters to disambiguate a printed vertical
    # rule from the fold. A shadow is normally already a good anchor.
    if old > 5 and d < old * 0.45 and 6 < abs(dx) <= 12 and abs(dk) < 0.05:
        x += dx + dk * (270 - mid)
        k += dk
    # Protect a header spanning the first line at the fold.
    for side, fun in [(t, np.minimum), (b, np.maximum)]:
        at = fun(side[399], side[400])
        ramp = np.maximum(0, 1 - abs(np.arange(800) - 399.5) / 27) ** 2
        side[:] += (at - side) * ramp
    return t, b, x, k


def _clear_cut(src, grid, right):
    """Check both physical edges against the preview before any cleanup."""
    h, w = src.shape[:2]
    sampled = grid[::10, ::10]
    inside = (
        (sampled[:, :, 0] >= -2)
        & (sampled[:, :, 0] < w + 2)
        & (sampled[:, :, 1] >= -2)
        & (sampled[:, :, 1] < h + 2)
    )
    a = cv2.remap(
        src, cv2.resize(grid, (520, 720)), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    if right:
        a = a[:, ::-1]
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    v = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((13, 1), np.uint8))
    scale = np.clip(np.percentile(v, 95) * 0.5, 20, 47)
    rim = v[36:-36, -6:]
    seam = np.ptp(a[36:-36, -8:], axis=2)
    outer = grid[:, -1 if right else 0, 0]
    # A full camera edge cannot clip additional writing on that side.
    full_width = np.all(abs(outer - (w - 1 if right else 0)) < 0.1)

    return (
        inside.mean() > 0.999
        and np.mean(rim > scale) < 0.017
        and np.count_nonzero(seam > 95) < 4
        and (full_width or np.mean(v[36:-36, :6] > scale) < 0.020)
    )


def _pen_count(image, *, exclude_backdrop=False, left_edge=None):
    """Count vivid red or blue marks, ignoring isolated chroma noise."""
    blue, green, red = cv2.split(image)
    mask = (cv2.subtract(red, green) > 75) & (cv2.subtract(red, blue) > 55)
    mask |= (cv2.subtract(blue, green) > 60) & (cv2.subtract(blue, red) > 65)
    if left_edge is not None and np.mean(mask.sum(axis=1) > image.shape[1] * 0.08) > 0.92:
        # A continuous coloured board outside a pale margin. Require
        # every vivid pixel, including isolated dots, to lie beyond the
        # traced edge. A single mark on paper disables this exception.
        y, x = np.where(mask)
        if (
            np.all(np.diff(left_edge[:, 1]) > 0)
            and np.all(x < np.interp(y, left_edge[:, 1], left_edge[:, 0]))
            and left_edge[:, 0].max() < image.shape[1] * 0.28
        ):
            return 0
    size = max(1, round(min(image.shape[:2]) * 0.003))
    closed = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((size, size), np.uint8)
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    significant = stats[1:, 4] >= max(40, size**2 * 2)
    if exclude_backdrop:
        # A blue fringe of dark fabric can meet the frame above or below
        # the sheet. Never discount a stroke on paper, even at the edge.
        height = len(image)
        for idx in np.flatnonzero(significant):
            x, y, w, h, _ = stats[idx + 1]
            if h > height * 0.035 or (y != 0 and y + h != height):
                continue
            patch = image[y : y + h, x : x + w]
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            marked = mask[y : y + h, x : x + w]
            ink = gray[marked]
            if (
                ink.size
                and np.median(gray) < 48
                and np.mean(~marked & (gray < 56)) > 0.25
                and np.mean(ink < 80) > 0.95
            ):
                significant[idx] = False
    return np.count_nonzero(significant)


def _raised_leaf(page, top, bottom):
    """Find a second, sloping crease under an upright leaf. Drafts only."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shade = cv2.blur(gray, (39, 1)) - cv2.blur(gray, (5, 3))
    for flipped in (False, True):
        edge = top[::-1] if flipped else top
        peak = int(np.argmax(edge[400:590])) + 400
        y0, y1 = edge[peak], bottom[400]
        # A normal gutter has its upper notch at the spine. Require a
        # displaced notch with visible paper continuing beyond it.
        if peak < 438 or y0 - edge[400] < 40 or y0 - np.median(edge[590:710]) < 8 or y1 - y0 < 210:
            continue
        sample = np.arange(round(y0 + 18), round(y1 - 68), 2)[:, None, None]
        start = np.arange(408, peak)[None, :, None]
        slope = np.arange(-0.50, -0.05, 0.01)[None, None, :]
        cols = np.rint(start + (sample - y0) * slope).astype(np.int32)
        contrast = (shade[:, ::-1] if flipped else shade)[sample, cols]
        score = np.clip(contrast, -12, 45).mean(0) - 0.21 * abs(
            start[0] + (y1 - y0) * slope[0] - 400
        )
        i, j = np.unravel_index(score.argmax(), score.shape)
        if score[i, j] > 15 and np.mean(contrast[:, i, j] > 10) > 0.60:
            return flipped, peak, float(start[0, i, 0]), float(slope[0, 0, j])
    return None


def _overlapping_leaf(top, bottom, x, k, right, mat, seam):
    """Overlap the draft cuts so the free edge stays visible on at least one leaf."""
    flipped, peak, anchor, slope = seam
    if flipped:
        top, bottom = top[::-1], bottom[::-1]
    facing = right != flipped
    u = np.linspace(0, 1, 1504, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, 2112, dtype=np.float32)[:, None]
    y0, y1 = top[peak], bottom[400]
    if facing:
        start = np.maximum(peak, anchor - 10 + (809 - anchor) * u)
        upper = np.interp(start, np.arange(800), top) - 8
        lower = np.interp(390 + 409 * u, np.arange(800), bottom)
    else:
        upper = np.interp(400 * u, np.arange(800), top)
        lower = np.interp(400 * u, np.arange(800), bottom)
    yy = (1 - v) * upper + v * lower
    # Follow the supported crease, then converge gently to the bottom notch.
    blend = np.clip((yy - y0) / (y1 - y0) * 2 - 1, 0, 1)
    blend = blend**2 * (3 - 2 * blend)
    edge = anchor + slope * (yy - y0) + blend * (400 - anchor - slope * (y1 - y0))
    if facing:
        xx = edge - 10 + (809 - edge) * u
    else:
        xx = (edge + 14) * u
    if flipped:
        xx, yy = 799 - xx[:, ::-1], yy[:, ::-1]
    mid = x + (yy - 270) * k
    xx = np.where(xx <= 399.5, xx * mid / 399.5, mid + (xx - 399.5) * (799 - mid) / 399.5)
    return cv2.perspectiveTransform(np.stack([xx, yy], axis=-1).astype(np.float32), mat)


def _draft_pair(source):
    """Offer a non-authoritative view of a blurred or partly hidden spread."""
    h, w = source.shape[:2]
    if min(h, w) < 140 or not 1.05 < w / h < 2:
        return
    small = _preview(source)
    fit = prepared(small)
    if fit is None:
        return
    page, mask, mat, x, k, score = fit
    if score < 10 or abs(k) > 0.2 or not 320 < x < 480:
        return
    t, b = trace(page, mask), trace(page, mask, True)
    if np.min(b - t) < 155:
        return
    seam = _raised_leaf(page, t, b)
    pair = []
    for right in [False, True]:
        grid = (
            _overlapping_leaf(t, b, x, k, right, mat, seam)
            if seam
            else leaf_grid(t, b, x, k, right, mat)
        )
        if not _valid_grid(grid):
            return
        grid = _leaf_view(grid)
        raw = _sample(source, grid, small)
        result = _level(
            source,
            grid,
            small,
            _paper(raw),
            natural=0.57,
            uncertain=True,
            gutter="left" if right else "right",
        )
        pair.append(_frame(result))
    return pair


def _valid_grid(grid):
    dy, dx = np.gradient(grid[::18, ::18], axis=(0, 1))
    return (
        np.isfinite(grid).all()
        and np.min(dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]) > 0
    )


def _rescue(source, reason):
    """Retry a questionable paper outline with an independent colour mask."""
    small = _preview(source)
    fit = prepared(small, _paper_mask(small))
    if fit is None:
        return
    page, mask, mat, x, k, score = fit
    if score < 3 or abs(k) > 0.18:
        return
    sides = _sides(page, mask, x, k)
    if sides is None:
        return
    t, b, x, k = sides
    if np.min(b - t) < 148 or np.min(t) < -28 or np.max(b) > 555:
        return
    # Keep an extra band when the proposed edge may cross a heading.
    if reason == "edge_content":
        t -= 14
        b += 6
    clear = reason in {"crowded_edge", "colour_at_fold"}
    leaves = []
    left_edge = None
    for right in [False, True]:
        grid = leaf_grid(t, b, x, k, right, mat)
        if not _valid_grid(grid):
            return
        clear = clear and _clear_cut(small, grid, right)
        grid = _leaf_view(grid)
        raw = _sample(source, grid, small)
        if clear and not right and reason == "crowded_edge" and score > 12:
            rim = raw[:, : round(0.035 * raw.shape[1])]
            if np.mean(cv2.cvtColor(rim, cv2.COLOR_BGR2GRAY) > 170) > 0.97:
                left_edge = (grid[:, 0] + 0.5) * np.float32(
                    [source.shape[1] / small.shape[1], len(source) / len(small)]
                ) - 0.5
        leaf = _paper(raw, has_spine=True)
        if reason == "edge_content":
            # Keep rubbing, underdrawing and pencil texture. A black and
            # white mask alone cannot distinguish handwriting from age spots.
            coords = _title(leaf)
            if coords is not None:
                grid = cv2.remap(grid, coords, None, cv2.INTER_LINEAR)
                raw = _sample(source, grid, small)
                leaf = _paper(raw, has_spine=True)
            if _stages.get().tone_adjust:
                leaf = cv2.addWeighted(leaf, 0.56, strengthen(raw, natural=True), 0.44, 0)
        else:
            leaf = _level(source, grid, small, leaf, gutter="left" if right else "right")
        framed = _frame(_strengthen(leaf), center_ink=True)
        leaves.append(
            framed
            if reason == "edge_content" or not _stages.get().tone_adjust
            else clear_backing(framed)
        )
    if clear:
        original_marks = _pen_count(source, exclude_backdrop=True, left_edge=left_edge)
        clear = original_marks == sum(_pen_count(leaf) for leaf in leaves)
        if reason == "colour_at_fold" and not original_marks:
            clear = False
    if not clear and reason == "crowded_edge" and _stages.get().tone_adjust:
        leaves = [outside_wedges(leaf, small) for leaf in leaves]
    return leaves, "checked_margins" if clear else "check_outline"


def propose(source: np.ndarray) -> tuple[list[np.ndarray], str]:
    """Retry incomplete geometry without replacing the full frame on doubt."""
    pages, reason = _primary(source)
    if reason in {"incomplete_surface", "edge_content", "colour_at_fold"}:
        retry = _rescue(source, reason)
        if retry is not None:
            return retry
    if reason in {"check_gutter", "single_page", "check_table_direction"}:
        return [_strengthen(p) for p in pages], reason
    if reason in {"missing_detail", "resolution_or_aspect", "incomplete_surface"}:
        pair = _draft_pair(source)
        if pair:
            return pair, reason
    if len(pages) == 1 and reason in {
        "incomplete_surface",
        "missing_detail",
        "low_contrast",
        "edge_content",
        "colour_at_fold",
        "resolution_or_aspect",
    }:
        return [_frame(_strengthen(source, natural=True))], reason
    return pages, reason
