"""Verify independent sampling on an intact, off-centre spread."""

import cv2
import numpy as np
import pytest
from test_text_flow import _spread

from uniscan.core.dewarp import dewarp_backward_map, dewarp_document_with_map
from uniscan.core.geometry import render_backward_map
from uniscan.core.spread import _print_gap


def test_sloping_inner_margin_stays_inside_frozen_strip():
    mask = np.zeros((800, 1300), np.uint8)
    for y in range(10, 780, 20):
        x = round(650 + 0.18 * (y - 400))
        for offset in (-178, 22):
            cv2.putText(mask, "near the fold", (x + offset, y), 0, 0.65, 255, 1)
    centre, radius = _print_gap(255 - mask, mask)
    assert 600 < centre < 700
    assert centre - radius <= 585 and centre + radius >= 715
    assert _print_gap(255 - mask[:, :650], mask[:, :650]) == (0, 0)


@pytest.mark.parametrize("right", [78, 0])
def test_off_centre_spine_and_independent_leaf_replay(right):
    pair = np.hstack((_spread(-82)[:, :720], _spread(right)[:, 720:]))
    photo = cv2.copyMakeBorder(pair, 0, 0, 94, 0, cv2.BORDER_CONSTANT, value=(245,) * 3)
    photo[:, 810:818] = 40
    result, info, grid = dewarp_document_with_map(photo, method="auto", auto_use_uvdoc_grid=False)
    assert info.applied and info.alignment_after > info.alignment_before
    np.testing.assert_array_equal(result[:, 810:818], photo[:, 810:818])
    np.testing.assert_array_equal(result[:, [0, -1]], photo[:, [0, -1]])
    np.testing.assert_array_equal(result[[0, -1]], photo[[0, -1]])
    steps = np.diff(grid.map_y, axis=0)
    assert steps.min() > 0.58 and steps.max() < 1.42
    assert np.max(abs(np.diff(grid.map_y, axis=1))) < 0.56
    assert not np.array_equal(result[:, :810], photo[:, :810])
    assert np.array_equal(result[:, 818:], photo[:, 818:]) == (right == 0)
    replay = dewarp_backward_map(photo, method="auto", diagnostics=info)
    np.testing.assert_array_equal(render_backward_map(photo, replay), result)


def test_competing_spines_block_whole_frame_fallback():
    photo = _spread(-82)
    photo[:, 650:661] = 32
    photo[:, 741:752] = 32
    result, info, grid = dewarp_document_with_map(photo, method="auto", include_identity=False)
    assert not info.applied and info.reason == "ambiguous_spread"
    assert grid is None and result is photo
