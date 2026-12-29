"""Continuous-tone cleanup for printed pages after lighting correction."""

from __future__ import annotations

import cv2
import numpy as np


def _color_weights(sample: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Keep ink hues distinct from both neutral gray and the paper's own tint."""
    chroma = cv2.cvtColor(sample, cv2.COLOR_BGR2YCrCb)[:, :, 1:]
    low, high = np.percentile(chroma[background], (1, 99), axis=0)

    def weight(levels: np.ndarray, extent: np.ndarray) -> np.ndarray:
        # If the paper falls entirely on the other side of neutral, even a
        # faint colour here is significant (e.g. violet ink on yellow paper).
        opposite = extent < -2
        start = np.where(opposite, 0, np.maximum(1.5 * extent, 2))
        return (levels - start) / np.where(opposite, 3, 5)

    levels = np.arange(256) - 128
    below = weight(-levels, 128 - low[:, None])
    above = weight(levels, high[:, None] - 128)
    return np.clip(np.maximum(below, above), 0, 1).astype(np.float32)


def _paper_field(gray: np.ndarray) -> np.ndarray:
    # Close over strokes and table rules. Only filter the illumination
    # estimate so one-pixel lines survive at the original resolution.
    side = min(127, max(7, round(min(gray.shape) / 23) | 1))
    kernel = np.ones((side, side), np.uint8)
    return cv2.morphologyEx(cv2.medianBlur(gray, 3), cv2.MORPH_CLOSE, kernel)


def _has_strokes(depth: np.ndarray, grain: float) -> bool:
    """Require adjacent dark details to exclude isolated noise and smooth shading."""
    detail = cv2.subtract(depth, cv2.blur(depth, (3, 3)))
    marks = (depth > max(5, 5 * grain)) & (detail >= max(3, 2 * grain))
    count = cv2.boxFilter(marks.astype(np.uint8), -1, (3, 3), normalize=False)
    return bool(np.mean(count >= 3) >= 0.0002)


def _tone_curve(grain: float, ink: float, *, book: bool = False) -> np.ndarray:
    """Map (local paper, pixel) to brightness without filtering the printed pixels."""
    levels = np.arange(256, dtype=np.float32)
    paper = np.maximum(84, levels[:, None])
    depth = np.maximum(0, paper - levels)

    # Compress grain less on faded pages. Keep a positive slope even at
    # paper white so faint strokes do not fall below a hard threshold.
    if grain:
        knee = min(5 * grain, 40)
        suppression = np.clip(1.6 * ink, 0.55, 0.8)
        depth *= 1 - suppression * knee**3 / (depth**3 + knee**3)
    # Use less gain when the darkest printed strokes already approach black.
    gamma = 1.15 + 0.5 * np.clip((0.8 - ink) / 0.2, 0, 1)
    white = 255.0 if book else np.maximum(paper, 251 - 0.05 * np.maximum(200 - paper, 0))
    result = white * (1 - depth / paper) ** gamma + np.maximum(levels - paper, 0)
    if book and grain:
        # Blend the light paper grain into the white sheet without a hard
        # threshold on pale pencil strokes. Distinct coloured inks bypass it.
        difference = np.maximum(255.0 - result, 0.0)
        result += difference * 0.65 * np.maximum(1 - difference / 28, 0) ** 2
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)


def _estimate(
    image: np.ndarray, *, book: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Estimate the paper field, tone curve and ink colours on a bounded preview."""
    height, width = image.shape[:2]
    scale = min(1.0, 1200 / max(height, width))
    size = round(width * scale), round(height * scale)
    if min(size) < 32:
        return None
    sample = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = sample if image.ndim == 2 else cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)

    paper = _paper_field(gray)
    if np.mean(paper < 235) < 0.03 or np.mean(paper < 80) > 0.10:
        return None

    # A large, dark interior patch may be an illustration. Avoid treating
    # it as paper when none of the margins are shaded to the same extent.
    # Sample inside any narrow binding or padding left by page geometry.
    inset = max(3, round(min(size) / 46))
    area = np.s_[inset:-inset, inset:-inset]
    inner = paper[area]
    edges = np.concatenate((inner[0], inner[-1], inner[:, 0], inner[:, -1]))
    floor = float(np.percentile(edges, 2)) - 20
    depth = cv2.subtract(paper, gray)
    neutral = True
    if image.ndim == 3:
        b, g, r = cv2.split(sample)
        neutral = cv2.max(cv2.max(b, g), r) - cv2.min(cv2.min(b, g), r) < 48
    background = (depth < 20) & (paper >= 112) & neutral
    if np.mean(background) < 0.60 or np.mean((paper < floor) & neutral) > 0.02:
        return None

    grain = float(np.median(depth))
    # A flyleaf can have paper fibres and very little ink. Only the opt-in
    # book preset may brighten it. Keep flat washes and photographs intact.
    sparse_paper = book and 1 <= grain <= 9 and np.mean(background[area]) > 0.90
    if not sparse_paper and not _has_strokes(depth[area], grain):
        return None

    ink = float(np.percentile(depth.astype(np.float32) / np.maximum(paper, 1), 99))
    weights = _color_weights(sample[area], background[area]) if image.ndim == 3 else None

    # Interpolating a hard shadow across a stroke can erase the part on the
    # bright side. Only such edges warrant a full-size background estimate.
    if scale < 1 and cv2.morphologyEx(inner, cv2.MORPH_GRADIENT, None).max() > 16:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        paper = _paper_field(gray)
    if grain:
        # Limit smoothing across hard shadow boundaries to avoid dark bands.
        side = 2 * inset + 1
        smooth = cv2.blur(paper, (side, side), borderType=cv2.BORDER_REPLICATE)
        paper = cv2.max(cv2.subtract(paper, grain), cv2.min(smooth, cv2.add(paper, grain)))
    paper = cv2.max(paper, floor)
    if paper.shape != (height, width):
        paper = cv2.resize(paper, (width, height))
    return paper, _tone_curve(grain, ink, book=book), weights


def _keep_faint_lines(gray: np.ndarray, toned: np.ndarray) -> np.ndarray:
    """Keep faint continuous strokes that resemble grain in a single pixel.

    Compare local paper to a short line through the original pixel. Demand
    dark support along that line before limiting the tone curve. Never add
    ink outside the measured stroke, or boost a deep shadow.
    """
    paper = cv2.blur(gray, (15, 15))
    depth = cv2.subtract(paper, gray)
    diagonal = np.eye(7, dtype=np.float32) / 7
    line = cv2.min(cv2.blur(gray, (7, 1)), cv2.blur(gray, (1, 7)))
    for kernel in (diagonal, np.fliplr(diagonal)):
        line = cv2.min(line, cv2.filter2D(gray, -1, kernel))
    coherent = cv2.subtract(paper, line)
    keep = cv2.min(depth, cv2.add(coherent, 3))
    keep[(coherent < 6) | (paper < 110) | (coherent > 35)] = 0
    return cv2.min(toned, cv2.bitwise_not(keep))


def clean_text(image: np.ndarray, *, book: bool = False) -> np.ndarray:
    """Even out paper and strengthen print on an 8-bit grayscale or BGR scan."""
    if (
        image.size == 0
        or image.dtype != np.uint8
        or (image.ndim != 2 and not (image.ndim == 3 and image.shape[2] == 3))
    ):
        return image
    estimate = _estimate(image, book=book)
    if estimate is None:
        return image
    paper, curve, weights = estimate
    if weights is None:
        toned = curve[paper, image]
        return _keep_faint_lines(image, toned) if book else toned

    # Blend back the original marker colour as it departs from the paper tint.
    # Process strips to bound the extra float buffers even on high-DPI pages.
    result = np.empty_like(image)
    height, width = image.shape[:2]
    rows = max(1, 512_000 // width)
    protected = None
    if book:
        luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        protected = _keep_faint_lines(luminance, curve[paper, luminance])
    for start in range(0, height, rows):
        band = slice(start, start + rows)
        original = image[band]
        gray, cr, cb = cv2.split(cv2.cvtColor(original, cv2.COLOR_BGR2YCrCb))
        tone = protected[band] if protected is not None else curve[paper[band], gray]
        clean = cv2.cvtColor(tone, cv2.COLOR_GRAY2BGR)
        keep = cv2.max(cv2.LUT(cr, weights[0]), cv2.LUT(cb, weights[1]))
        result[band] = cv2.blendLinear(original, clean, keep, 1 - keep)
    return result
