"""Refine a book page when the detected quadrilateral follows the photo edge."""

from __future__ import annotations

import cv2
import numpy as np


def _paper_line(gray: np.ndarray, start: np.ndarray, end: np.ndarray):
    """Fit the sustained dark-to-light transition near a side, in source pixels."""
    edge = end - start
    normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
    original = np.array([*normal, -normal @ start])
    short = min(gray.shape)
    # Search across the approximate edge. The inward side may include a sliver
    # of the opposite page, so search farther in than out. Ignore the corners.
    offsets = np.arange(-int(short * 0.05), int(short * 0.14), dtype=np.float32)
    samples = start + np.linspace(0.1, 0.9, 132)[:, None] * edge
    positions = (samples[None, :, :] + normal * offsets[:, None, None]).astype(np.float32)
    strip = cv2.remap(gray, positions, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gradient = cv2.Sobel(strip, cv2.CV_32F, 0, 1, scale=1 / 8)
    smooth = cv2.blur(strip.astype(np.float32), (3, 7))
    k = max(3, round(short * 0.008))
    inside = smooth[2 * k :]
    # Reward a sharp edge followed by light paper. Penalize more distant
    # alternatives so a dark printed heading is unlikely to win over the edge.
    score = np.minimum(gradient[k:-k], 50) + inside - smooth[: -2 * k]
    score[inside < 135] = 0
    best = np.argmax(score * np.exp(-offsets[k:-k, None] / (short * 0.11)), axis=0)
    columns = np.arange(len(samples))
    hits = score[best, columns] > 28
    points = positions[best[hits] + k, columns[hits]]
    if len(points) < len(samples) * 0.4:
        return original
    vx, vy, x, y = cv2.fitLine(points, cv2.DIST_WELSCH, 0, 0.01, 0.01).ravel()
    fitted = np.array([-vy, vx])
    distance = fitted @ [x, y]
    support = np.abs(points @ fitted - distance) < max(short * 0.006, 2)
    if support.sum() < len(samples) * 0.4 or abs(fitted @ normal) < 0.975:
        return original
    return np.array([*fitted, -distance])


def refine_clipped_page(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Find a visible gutter on a portrait page clipped against a photo edge.

    Require evidence of one clipped side and a coherent inner paper edge.
    A spread, free-standing document or uncertain fit keeps its original quad.
    The pipeline still verifies excluded content before committing any crop.
    """
    height, width = image.shape[:2]
    if min(height, width) < 160 or width >= height:
        return corners
    left = np.max(corners[[0, 3], 0]) <= width * 0.01
    right = np.min(corners[[1, 2], 0]) >= width * 0.99
    if left == right or np.ptp(corners[:, 1]) < height * 0.5:
        return corners
    scale = min(1.0, 900 / height)
    sample = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) if sample.ndim == 3 else sample
    gray = cv2.GaussianBlur(gray, (3, 3), 0.7)
    quad = corners * scale
    lines = [_paper_line(gray, p, q) for p, q in zip(quad, np.roll(quad, -1, axis=0))]
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.min(np.abs(intersections[:, 2])) < 0.3:
        return corners
    refined = intersections[:, :2] / intersections[:, 2:] / scale
    refined = np.clip(refined, 0, (width - 1, height - 1)).astype(np.float32)
    gutter = [0, 3] if left else [1, 2]
    inward = (refined[gutter, 0] - corners[gutter, 0]) * (1 if left else -1)
    if (
        np.min(inward) < 0.02 * width
        or np.max(np.abs(refined - corners)) > 0.15 * width
        or not cv2.isContourConvex(refined)
        or cv2.contourArea(refined) < 0.72 * cv2.contourArea(corners)
    ):
        return corners
    return refined
