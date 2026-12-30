"""Sparse type, severely curled text and overlapping experimental cuts."""

import cv2
import numpy as np
import pytest

from uniscan.core.photo_book import _overlapping_leaf, _raised_leaf, _valid_grid
from uniscan.core.photo_lines import tight_fold_map, title_map


def test_sparse_title_uses_only_repeated_lines_and_keeps_distant_art():
    page = np.full((1400, 1000, 3), 255, np.uint8)
    cv2.circle(page, (400, 850), 175, (0, 0, 20), 4)
    cv2.line(page, (8, 1180), (400, 1220), (195, 190, 213), 3)
    y, x = np.indices(page.shape[:2], dtype=np.float32)
    assert title_map(page) is None
    for row in range(160, 400, 60):
        cv2.putText(
            page, "TITULUS  DE  LIBRIS  ET  ARTE", (70, row), 0, 1.3, (5,) * 3, 2, cv2.LINE_AA
        )
    assert title_map(page) is None
    bent = cv2.remap(
        page, x, y + 14 * np.sin(x / 107) + 0.02 * x, cv2.INTER_LINEAR, borderValue=(255,) * 3
    )
    field = title_map(bent)
    assert field is not None
    assert np.array_equal(field[:, :, 0], x)
    assert np.min(np.diff(field[:, :, 1], axis=0)) > 0.65
    result = cv2.remap(bent, field, None, cv2.INTER_CUBIC)
    assert np.array_equal(result[600:], bent[600:])

    def score(img):
        return img[70:440, :, 0].mean(axis=1).var()

    assert score(result) > score(bent) * 1.4
    single = bent.copy()
    single[175:500] = 255
    assert title_map(single) is None


@pytest.mark.parametrize("side", ["left", "right"])
def test_tight_turn_does_not_move_the_other_column(side):
    page = np.full((1264, 900), 251, np.uint8)
    for row in range(110, 1100, 31):
        cv2.putText(
            page, "Many short rows of type every day", (15, row), 0, 0.76, 0, 2, cv2.LINE_AA
        )
    y, x = np.indices(page.shape, dtype=np.float32)
    assert tight_fold_map(page, None, "left") is None
    bent = cv2.remap(page, x, y - 75 * np.exp(-x / 31), cv2.INTER_LINEAR, borderValue=251)
    if side == "right":
        bent = bent[:, ::-1].copy()
    field = tight_fold_map(bent, None, side)
    assert field is not None
    assert np.array_equal(field[:, :, 0], x)
    assert np.all(field[[0, -1], :, 1] == y[[0, -1]])
    assert np.min(np.diff(field[:, :, 1], axis=0)) > 0.65
    result = cv2.remap(bent, field, None, cv2.INTER_LINEAR)
    if side == "right":
        bent, result = bent[:, ::-1], result[:, ::-1]
    assert np.array_equal(result[:, 260:], bent[:, 260:])

    def score(img):
        return img[180:935, 20:140].mean(1).var()

    assert score(result) > score(bent) * 1.15


@pytest.mark.parametrize("flipped", [True, False])
def test_raised_leaf_needs_shadow_evidence_and_has_no_gap(flipped):
    page = np.full((540, 800, 3), 185, np.uint8)
    col = np.arange(800)
    top = 60 + 64 * np.exp(-(((col - 515) / 52) ** 2))
    bottom = 445 + 15 * np.exp(-(((col - 400) / 80) ** 2))
    assert _raised_leaf(page, top, bottom) is None
    cv2.line(page, (467, 124), (400, 460), (30,) * 3, 7)
    if flipped:
        page, top, bottom = page[:, ::-1], top[::-1], bottom[::-1]
    seam = _raised_leaf(page, top, bottom)
    assert seam and seam[0] == flipped
    grids = [
        _overlapping_leaf(top, bottom, 399.5, 0, side, np.eye(3), seam) for side in (False, True)
    ]
    assert all(_valid_grid(grid) for grid in grids)
    left, right = grids[0][:, -1], grids[1][:, 0]
    ys = np.arange(150, 430)
    overlap = np.interp(ys, left[:, 1], left[:, 0]) - np.interp(ys, right[:, 1], right[:, 0])
    assert np.min(overlap) > 10
