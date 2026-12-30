"""Confirm rotations from ink inside the sheet, independently of its outer edges."""

from __future__ import annotations

import cv2
import numpy as np


def _strokes(gray: np.ndarray) -> np.ndarray:
    scale = min(1.0, 1200 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    side = max(7, round(min(h, w) * 0.017) | 1)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((side, side), np.uint8))
    mask = (ink > max(16, np.percentile(ink[::5, ::5], 90) * 0.55)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, bw, bh, area = stats.T
    ok = (
        (area >= 5)
        & (area < 0.0015 * h * w)
        & (bw >= 2)
        & (bh >= 2)
        & (np.maximum(bw, bh) < 0.065 * min(h, w))
        & (x > w * 0.05)
        & (y > h * 0.05)
        & (x + bw < w * 0.95)
        & (y + bh < h * 0.95)
    )
    return ok[labels].astype(np.uint8)


def _line_energy(mask: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Local projection energy above the slow variation of a column or margin."""
    h, w = mask.shape
    if angle:
        mask = cv2.warpAffine(
            mask,
            cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0),
            (w, h),
            flags=cv2.INTER_NEAREST,
        )
    h, w = h // 3, w // 3
    tiles = mask[: 3 * h, : 3 * w].reshape(3, h, 3, w).transpose(0, 2, 1, 3)

    def energy(axis: int) -> np.ndarray:
        profile = tiles.sum(axis=axis, dtype=np.float32)
        detail = profile - cv2.blur(profile.reshape(9, -1), (27, 1)).reshape(profile.shape)
        return detail.var(-1) / np.maximum(profile.mean(-1), 1)

    return energy(-1), energy(-2)


def vertical_text(gray: np.ndarray, *, strong: bool) -> bool:
    """A vertical table can warrant review without evidence of reading direction."""
    if min(gray.shape) < 80 or max(gray.shape) > 12 * min(gray.shape):
        return False
    mask = _strokes(gray)
    if cv2.countNonZero(mask) < 100:
        return False
    rows, cols = np.max([_line_energy(mask, a) for a in (0, -2, 2, -4, 4)], axis=0)
    if strong:
        # Repeated words and tab stops also create strong crosswise peaks.
        # Require consensus over the whole page when the ratio is modest.
        dominant = (
            np.count_nonzero((cols > 8) & (cols > 2 * rows)) >= 5 and cols.sum() > 3 * rows.sum()
        )
        consistent = np.all(cols > rows) and np.count_nonzero((cols > 8) & (cols > 1.4 * rows)) >= 6
        return bool(dominant or consistent)
    return bool(
        np.count_nonzero((cols > 5) & (cols > 1.3 * rows)) >= 2 and cols.sum() > 1.2 * rows.sum()
    )


def supported_skew(gray: np.ndarray, angle: float) -> bool:
    """A large scene angle must improve line alignment across several regions."""
    if min(gray.shape) < 80 or max(gray.shape) > 12 * min(gray.shape):
        return False
    mask = _strokes(gray)
    before, _ = _line_energy(mask, 0)
    after, across = _line_energy(mask, angle)
    improved = (after > 5) & (after > 1.15 * before) & (after > 1.2 * across)
    return bool(np.count_nonzero(improved) >= 3 and after.sum() > 1.08 * before.sum())
