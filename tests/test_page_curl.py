"""Known book bends, flat controls and the geometry used for replay."""

import cv2
import numpy as np
import pytest

from uniscan.core.dewarp import (
    DewarpModel,
    dewarp_backward_map,
    dewarp_document,
    dewarp_document_with_map,
    dewarp_model_backward_map,
)
from uniscan.core.geometry import render_backward_map
from uniscan.core.page_curl import _column_centres, detect_page_curl


def _sample(a=30, b=-30, side="left", kind="text"):
    h, w, p = 1400, 1000, 154
    image = np.full((h, w), 242, np.uint8)
    for i, y in enumerate(range(150, 1280, 52)):
        if kind == "text":
            s = [
                "The quick brown fox jumps over the lazy dog. 125",
                "Some more text. The binding is near the edge.",
                "Books and letters, manuscript and geometry.",
            ][i % 3]
            cv2.putText(image, s, (68, y), 0, 1.04, 25, 2, cv2.LINE_AA)
        else:
            for x in range(65, 950, 19):
                cv2.rectangle(image, (x, y - 14), (x + 11, y), 18, -1)
    xs = np.arange(w)
    if side == "right":
        xs = w - 1 - xs
    yy, xx = np.indices((h, w), dtype=np.float32)
    ymap = yy - (a + (b - a) * yy / h) * np.exp(-np.maximum(xs - 60, 0) / p)
    return cv2.remap(image, xx, ymap.astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _baseline_error(image):
    # Independent reference: the vertical centres of the known black blocks.
    ys, xs = np.nonzero(image < 50)
    expected = 143 + 52 * np.rint((ys - 143) / 52)
    return np.mean(np.abs(ys - expected)[(xs < 200) | (xs > 800)])


@pytest.mark.parametrize("a,b,side", [(30, -30, "left"), (-28, 26, "right"), (25, 25, "left")])
def test_auto_corrects_both_ends_of_spine_without_a_fold(a, b, side):
    image = _sample(a, b, side, "blocks")
    image[1:12, 60:74] = 100
    image[-13:-1, -80:-63] = 120
    original = image.copy()
    result, info, grid = dewarp_document_with_map(image, method="auto")
    assert info.applied and info.binding_side == side
    assert info.curvature_after_px < 0.4 * info.curvature_before_px
    assert _baseline_error(result) < 0.92 * _baseline_error(image)
    assert np.min(np.diff(grid.map_y, axis=0)) > 0
    assert np.all(grid.map_y[0] == 0) and np.all(grid.map_y[-1] == len(image) - 1)
    assert np.count_nonzero(result[:16, 60:74] < 160) >= 120
    assert np.count_nonzero(result[-16:, -80:-63] < 160) >= 154
    np.testing.assert_array_equal(image, original)
    replay = dewarp_backward_map(image, method="auto", diagnostics=info)
    np.testing.assert_array_equal(render_backward_map(image, replay), result)


@pytest.mark.parametrize("a,b,side", [(30, -30, "left"), (-28, 26, "right")])
def test_auto_detects_curled_words(a, b, side):
    image = _sample(a, b, side)
    _, info = dewarp_document(image, method="auto", auto_use_uvdoc_grid=False)
    assert info.binding_side == side and info.line_count >= 6
    assert info.curvature_after_px < 0.89 * info.curvature_before_px


def test_repeated_flat_text_stays_flat():
    page = _sample(0, 0)
    output, info = dewarp_document(page, method="auto", auto_use_uvdoc_grid=False)
    assert not info.applied
    np.testing.assert_array_equal(output, page)


def test_one_heading_rules_and_spreads_are_not_spine_evidence():
    sparse = _sample()
    sparse[210:] = 242
    assert detect_page_curl((sparse < 140).astype(np.uint8)) is None
    mask = np.zeros_like(sparse)
    mask[100:1300:40, 50:950] = 255
    assert detect_page_curl(mask) is None
    assert detect_page_curl(np.hstack([mask, mask])) is None


def test_column_centres_match_percentiles_with_missing_and_sparse_bins():
    rng = np.random.default_rng(42)
    bins = np.repeat(np.arange(32), rng.integers(0, 100, 32))
    rows = rng.integers(0, 40, size=len(bins))
    rows[bins == 3] = 18
    expected = np.full(32, np.nan)
    for k in range(32):
        values = rows[bins == k]
        if values.size >= 16:
            low, high = np.percentile(values, [12, 88])
            if high - low >= 2:
                expected[k] = (low + high) / 2
    np.testing.assert_allclose(_column_centres(rows, bins, 32), expected)


def test_shallow_bend_with_glyph_variation_does_not_pick_the_other_edge():
    image = _sample(12, -12, "right")
    _, info = dewarp_document(image, method="auto", auto_use_uvdoc_grid=False)
    assert info.binding_side in {None, "right"}


def test_manual_guides_do_not_extrapolate_or_throw_away_margins():
    model = DewarpModel("textline", ((0.2, 0.03), (0.5, -0.01), (0.8, 0.02)), source="user")
    grid = dewarp_model_backward_map((600, 800), model)
    assert np.min(np.diff(grid.map_y, axis=0)) > 0
    np.testing.assert_allclose(grid.map_y[400, :90], 424, atol=0.01)
    np.testing.assert_allclose(grid.map_y[400, -90:], 416, atol=0.01)
    assert np.all(grid.map_y[0] == 0) and np.all(grid.map_y[-1] == 799)
