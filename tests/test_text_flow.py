"""Preserve registered ink when correcting two opposed bends on one spread."""

import pytest
import cv2
import numpy as np

from uniscan.core import processing
from uniscan.core.book_review import LIMITED_CLEANUP_REASON
from uniscan.core.dewarp import _ink_centres, dewarp_backward_map, dewarp_document_with_map
from uniscan.core.geometry import render_backward_map
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.core.spread import GutterCandidate, split_spread_analyzed
from uniscan.core.text_flow import estimate_flow
from uniscan.storage.stage_cache import ProcessingStageCache


def _spread(amount):
    h, w = 960, 1440
    page = np.full((h, w, 3), 245, np.uint8)
    for x in (70, 773):
        for i, y in enumerate(range(132, 860, 29)):
            cv2.putText(
                page,
                [
                    "Open book with different angles, 12345.",
                    "Check the words at the inside margin.",
                    "No long rows across the whole spread.",
                ][i % 3],
                (x, y),
                0,
                0.87,
                (32,) * 3,
                1,
                cv2.LINE_AA,
            )
    cv2.ellipse(page, (850, 250), (80, 18), 0, 0, 360, (24, 40, 198), 3, cv2.LINE_AA)
    cv2.putText(page, "?", (12, 905), 0, 1.3, (190,) * 3, 2, cv2.LINE_AA)
    page[:3, 310:640] = [90, 140, 130]
    yy, xx = np.indices((h, w), np.float32)
    dist = abs(xx - w / 2)
    shape = (dist / 365 - 1) ** 2
    delta = amount * shape * (1 - 2 * yy / h)
    return cv2.remap(page, xx, yy - delta, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("amount", [-82, 78])
def test_local_text_flow_recovers_opposite_bends_and_retains_marks(amount):
    image = _spread(amount)
    original = image.copy()
    result, d, flow = dewarp_document_with_map(image, method="auto", auto_use_uvdoc_grid=False)
    assert d.reason == "local_text_flow" and d.applied
    assert d.alignment_after > d.alignment_before + 0.065
    assert result.shape == image.shape
    assert np.count_nonzero((result[:, :, 2] > 120) & (result[:, :, 1] < 110)) >= 1500
    assert np.count_nonzero(result[800:, :53, 0] < 210) >= 90
    np.testing.assert_array_equal(result[[0, -1]], image[[0, -1]])
    np.testing.assert_array_equal(image, original)
    steps = np.diff(flow.map_y, axis=0)
    assert steps.min() > 0.58 and steps.max() < 1.42
    np.testing.assert_array_equal(flow.map_x[0], np.arange(image.shape[1]))
    replay = dewarp_backward_map(image, method="auto", diagnostics=d)
    np.testing.assert_array_equal(render_backward_map(image, replay), result)


def test_flow_rejects_flat_or_sparse_print():
    page = _spread(0)
    result, d, _ = dewarp_document_with_map(page, method="auto", auto_use_uvdoc_grid=False)
    assert not d.applied
    np.testing.assert_array_equal(result, page)
    assert estimate_flow(np.zeros((830, 1100), np.uint8)) is None
    assert estimate_flow(np.full((400, 400), 255, np.uint8)) is None


def test_crossing_letters_override_even_a_high_scoring_vertical_seam(monkeypatch):
    image = np.full((970, 1300), 245, np.uint8)
    for y in range(110, 900, 32):
        cv2.putText(image, "O", (639, y), 0, 1.0, 12, 2, cv2.LINE_AA)
    high = GutterCandidate(650, 0.96, 0.93, 0.95, 0.99)
    monkeypatch.setattr("uniscan.core.spread.detect_spread_gutter", lambda *a, **kw: high)
    split = split_spread_analyzed(image)
    assert split.reason == "ambiguous_spread"
    assert len(split.pages) == 1 and split.pages[0] is image


def test_median_ink_positions_match_individual_columns():
    mask = np.random.default_rng(42).integers(0, 2, (64, 113), dtype=np.uint8)
    mask[:, ::4] = 0
    x, y = _ink_centres(mask)
    np.testing.assert_array_equal(x, np.flatnonzero(mask.any(axis=0)))
    np.testing.assert_array_equal(y, [np.median(np.flatnonzero(mask[:, i])) for i in x])


def test_flow_cache_preserves_one_sampling_pass(tmp_path):
    image = _spread(-82)
    req = PageProcessingRequest(
        dewarp_method="auto",
        auto_dewarp_uvdoc_grid=False,
        stage_cache=ProcessingStageCache(tmp_path),
        source_fingerprint="e" * 64,
    )
    first = process_document_page(image, req)
    second = process_document_page(image, req)
    assert first.diagnostics.dewarp.reason == "local_text_flow"
    assert second.diagnostics.dewarp == first.diagnostics.dewarp
    assert "dewarp" in second.diagnostics.cache_hits
    assert second.diagnostics.geometry_resample_count == 1
    np.testing.assert_array_equal(first.image, second.image)


@pytest.mark.parametrize("bad_tone", [False, True])
def test_book_limits_cleanup_when_it_erases_a_margin_note(monkeypatch, bad_tone):
    page = np.full((970, 720), 235, np.uint8)
    cv2.putText(page, "42", (1, 60), 0, 1.0, 223, 2)
    blank = np.full_like(page, 235)
    monkeypatch.setitem(processing.POSTPROCESSING_OPTIONS, "Book", lambda _: blank.copy())
    monkeypatch.setattr(
        processing, "clean_text", lambda im, book: blank.copy() if bad_tone else im.copy()
    )
    result = process_document_page(page, PageProcessingRequest(postprocess_name="Book"))
    assert LIMITED_CLEANUP_REASON in result.diagnostics.book_warnings
    np.testing.assert_array_equal(result.image, page)
