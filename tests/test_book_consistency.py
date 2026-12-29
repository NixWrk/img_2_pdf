"""Cross-path tests for the printed block and preservation of pale notes."""

import time

import cv2
import numpy as np
import pytest

from uniscan.application.controller import ApplicationController
from uniscan.core.book_rules import table_grid
from uniscan.core.book_edges import _finish_corner
from uniscan.core.geometry import render_backward_map
from uniscan.core.layout import book_layout_profiles, layout_document_page, measure_book_body
from uniscan.core.postprocess import book_page
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.io.loaders import imread_unicode, imwrite_unicode
from uniscan.session import ProcessingRecipe
from uniscan.tools.batch_pipeline import run_batch_pipeline


def _leaf(note=False):
    image = np.full((1400, 1000, 3), 255, np.uint8)
    for y in range(200, 1210, 40):
        cv2.putText(
            image, "The quick brown fox jumps over the lazy dog", (80, y), 0, 1, (25,) * 3, 2
        )
    if note:
        cv2.putText(image, "25", (1, 60), 0, 1.25, (145,) * 3, 2)
    return image


def _finish(controller):
    deadline = time.monotonic() + 60
    while True:
        for event in controller.poll():
            assert event.kind not in {"failed", "error"}, event
        if not controller.busy:
            return
        assert time.monotonic() < deadline
        time.sleep(0.005)


def test_matching_respects_pencil_and_excludes_sparse_leaf():
    plain, marked = _leaf(), _leaf(True)
    title = np.full_like(marked, 255)
    title[60:65, 5:14] = 170
    bodies = [measure_book_body(leaf) for leaf in [plain, marked, title]]
    a, b, c = book_layout_profiles(bodies, "a5", 10)
    assert a == b and a is not None and c is None
    images = []
    scales = []
    for image in [plain, marked]:
        result, diagnostics = layout_document_page(
            image, method="a5", preserve_marks=True, book_profile=a
        )
        scales.append(diagnostics.scale)
        images.append(result)
        assert all(
            edge.min() == 255
            for edge in (result[:118], result[-118:], result[:, :118], result[:, -118:])
        )
    assert scales[0] == scales[1]
    assert images[1][:300].min() < 165
    assert (images[0] < 80).sum() == pytest.approx((images[1] < 80).sum(), rel=0.01)


def test_pencil_on_grain_retains_contrast():
    paper = (208 + np.random.default_rng(42).normal(0, 7, (1400, 1000))).astype(np.uint8)
    for y in range(260, 1310, 42):
        cv2.putText(paper, "The quick brown fox jumps over the lazy dog", (80, y), 0, 1, 25, 2)
    mask = np.zeros_like(paper)
    cv2.putText(mask, "42", (20, 120), 0, 1.4, 1, 2)
    delta = book_page(paper).astype(float) - book_page(paper - 12 * mask)
    assert np.median(delta[mask == 1]) >= 7


@pytest.mark.parametrize("small", [False, True])
def test_controller_matches_batch_and_replays_profile(tmp_path, small):
    inputs = []
    for i, leaf in enumerate([_leaf(), _leaf(True)]):
        if small:
            leaf = cv2.resize(leaf, (285, 399), interpolation=cv2.INTER_AREA)
        p = tmp_path / f"{i}.png"
        assert imwrite_unicode(p, leaf)
        inputs.append(p)
    result = run_batch_pipeline(
        inputs=inputs,
        output_pdf=tmp_path / "book.pdf",
        images_dir=tmp_path / "pages",
        lens_mode="book",
        output_pdf_dpi=120,
    )
    assert result.pages[0].layout_scale == result.pages[1].layout_scale
    assert ("low_source_resolution" in result.pages[0].review_reasons) == small
    if not small:
        assert result.pages[0].layout_reason == "book_matched"
    state = tmp_path / "state"
    controller = ApplicationController(state)
    try:
        controller.import_paths(inputs, detect_document=False)
        _finish(controller)
        ids = [e.entry_id for e in controller.session.entries]
        for identity in ids:
            controller.set_stage_recipe(
                identity,
                PageProcessingRequest(postprocess_name="Book", page_layout="a5", page_dpi=120),
            )
        controller.process_pages(ids)
        _finish(controller)
        assert controller.can_export
    finally:
        controller.close()
        assert controller.wait_closed(10)
    controller = ApplicationController(state)
    try:
        assert len(controller.session.entries) == 2 and controller.can_export
        for i, entry in enumerate(controller.session.entries, 1):
            recipe = controller.recipe(entry.entry_id)
            if not small:
                assert recipe.book_profile is not None
            assert ("low_source_resolution" in entry.review_reasons) == small
            if small:
                assert entry.needs_review
            expected = imread_unicode(tmp_path / "pages" / f"page_{i:05d}.png")
            np.testing.assert_array_equal(entry.current_image, expected)
            replayed = process_document_page(entry.original_image, recipe)
            np.testing.assert_array_equal(replayed.image, expected)
    finally:
        controller.close()
        assert controller.wait_closed(10)


@pytest.mark.parametrize("value", [(0, 0), [float("nan"), 0], (True, 0.5), [0.7, 1.2], ".75"])
def test_profile_rejects_malformed_values(value):
    payload = ProcessingRecipe.from_request(PageProcessingRequest()).to_payload()
    with pytest.raises(ValueError, match="profile"):
        ProcessingRecipe.from_payload(dict(payload, book_profile=value))


def test_ruled_table_straightens_without_moving_the_frame():
    page = np.full((1100, 800), 242, np.uint8)
    xs = np.arange(82, 723)
    ys = (211 + 19 * np.exp(-(xs - 82) / 118)).round().astype(int)
    cv2.polylines(page, [np.column_stack((xs, ys)).astype(np.int32)], False, 16, 3)
    # A single curved underline is not sufficient evidence for correction.
    assert table_grid(page) is None
    for x in (294, 533):
        cv2.line(page, (x, 125), (x, 947), 18, 2)
    page[:, 0] = 95
    page[0, 10:21] = 86
    grid = table_grid(page)
    assert grid is not None
    assert np.min(np.diff(grid.map_y, axis=0)) > 0.68
    assert np.min(np.diff(grid.map_x, axis=1)) > 0.68
    result = render_backward_map(page, grid)
    np.testing.assert_array_equal(result[:, 0], page[:, 0])
    np.testing.assert_array_equal(result[0], page[0])
    # Measure remaining curvature away from vertical crossings.
    profile = np.argmin(result[191:245, 92:710], axis=0)
    assert np.percentile(profile, 98) - np.percentile(profile, 2) < 5


def test_detached_corner_annotation_never_counts_as_backing():
    page = np.full((1200, 900), 245, np.uint8)
    page[:30] = 45
    page[:, :25] = 45
    cv2.fillConvexPoly(page, np.array([[39, 37], [59, 37], [39, 54]]), 57)
    cleaned = page.copy()
    cleaned[:30] = 255
    cleaned[:, :25] = 255
    before = cleaned.copy()
    _finish_corner(page, cleaned, 9)
    np.testing.assert_array_equal(cleaned, before)
