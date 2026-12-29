"""Import and cleanup must leave uncertain book content available for review."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from uniscan.core.book_review import book_review_reasons
from uniscan.core.geometry import render_backward_map
from uniscan.core.pipeline import PipelineOptions, process_loaded_items
from uniscan.core.postprocess import book_page
from uniscan.core.scanner_adapter import ScanOutput
from uniscan.core.spread import detect_spread_gutter, split_spread_accurate, split_spread_analyzed
from uniscan.io.loaders import iter_pdf_pages


def _ledger():
    # Same single-sheet ledger as artifacts/review-v0.2.3/reproduce.py.
    image = np.full((1000, 1500, 3), 255, np.uint8)
    ink = (20, 20, 20)
    for x in (80, 400, 750, 1110, 1420):
        cv2.line(image, (x, 150), (x, 920), ink, 3)
    for i, y in enumerate(range(150, 921, 70)):
        cv2.line(image, (80, y), (1420, y), ink, 2)
        if i < 11:
            for j, x in enumerate((130, 450, 800, 1160)):
                cv2.putText(image, f"Item {i + 1} {j + 1}", (x, y + 50), 0, 1, ink, 2)
    return image


def test_dark_central_rule_is_evidence_but_never_a_cut_or_midpoint_fallback():
    image = _ledger()
    seam = detect_spread_gutter(image)
    assert seam is not None and seam.confidence > 0.9 and abs(seam.x - 750) <= 2
    result = split_spread_analyzed(image)
    assert result.candidate == seam and result.reason == "ambiguous_spread"
    assert result.pages == (image,)
    assert split_spread_accurate(image) == [image]


@pytest.mark.parametrize("detect,rotate", [(False, False), (True, False), (True, True)])
def test_ledger_keeps_original_and_identity_map_even_after_table_detection(detect, rotate):
    source = _ledger()
    expected = source.copy()
    if rotate:
        source = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE)
    options = PipelineOptions(
        detect_document=detect, two_page_mode=True, pre_split_rotation_degrees=270 if rotate else 0
    )
    (page,) = process_loaded_items([("ledger", source)], options=options)
    assert page.needs_review and page.review_reasons == ("ambiguous_spread",)
    assert page.spread_reason == page.fallback_reason == "ambiguous_spread"
    assert page.spread_confidence > 0.9 and not page.spread_detected
    assert not page.detected and page.contour is None and not page.geometry_was_resampled
    for pixels in (page.raw, page.warped, page.current, page.geometry_source):
        np.testing.assert_array_equal(pixels, expected)
    rendered = render_backward_map(page.geometry_source, page.geometry_map)
    np.testing.assert_array_equal(rendered, expected)


def test_candidate_at_edge_of_partial_crop_cannot_override_table_veto(monkeypatch):
    source = _ledger()
    points = np.float32([[80, 150], [750, 150], [750, 920], [80, 920]])
    monkeypatch.setattr(
        "uniscan.core.pipeline.scan_with_document_detector",
        lambda image, **kw: ScanOutput(image[150:921, 80:751], points, "fake", True, None),
    )
    options = PipelineOptions(detect_document=True, two_page_mode=True)
    (page,) = process_loaded_items([("ledger", source)], options=options)
    assert page.review_reasons == ("ambiguous_spread",)
    np.testing.assert_array_equal(page.current, source)
    options.strict_detect = True
    with pytest.raises(RuntimeError, match="ambiguous_spread"):
        process_loaded_items([("ledger", source)], options=options)


def test_embedded_ledger_keeps_the_whole_portrait_canvas():
    source = np.pad(_ledger(), ((525, 525), (0, 0), (0, 0)), constant_values=255)
    options = PipelineOptions(two_page_mode=True)
    (page,) = process_loaded_items([("canvas", source)], options=options)
    assert page.review_reasons == ("ambiguous_spread",)
    assert page.geometry_map.output_size == (1500, 2050)
    np.testing.assert_array_equal(page.current, source)


def test_sparse_table_cannot_be_cropped_to_one_cell(monkeypatch):
    source = np.full((640, 960), 240, np.uint8)
    for x in (40, 480, 920):
        cv2.line(source, (x, 40), (x, 600), 30, 3)
    for y in (40, 320, 600):
        cv2.line(source, (40, y), (920, y), 35, 2)
    assert split_spread_analyzed(source[40:601, 40:921]).reason == "ambiguous_spread"
    points = np.float32([[40, 40], [480, 40], [480, 320], [40, 320]])
    monkeypatch.setattr(
        "uniscan.core.pipeline.scan_with_document_detector",
        lambda image, **kw: ScanOutput(image[40:321, 40:481], points, "fake", True, None),
    )
    options = PipelineOptions(detect_document=True, two_page_mode=True)
    (page,) = process_loaded_items([("table", source)], options=options)
    assert page.review_reasons == ("ambiguous_spread",)
    np.testing.assert_array_equal(page.current, source)


def test_parallel_seams_and_skewed_grid_are_ambiguous():
    seams = np.full((600, 900), 228, np.uint8)
    seams[:, 365:373] = seams[:, 527:535] = 18
    tilted = cv2.warpAffine(
        _ledger(), cv2.getRotationMatrix2D((750, 500), 2, 1), (1500, 1000), borderValue=(255,) * 3
    )
    for image in (seams, tilted):
        result = split_spread_analyzed(image)
        assert result.reason == "ambiguous_spread" and result.pages == (image,)


def test_tables_on_facing_pages_still_split_at_original_seam():
    image = _ledger()
    image[:, 710:790] = 255
    image[:, 743:757] = 25
    seam = detect_spread_gutter(image)
    left, right = split_spread_analyzed(image).pages
    assert left.shape[1] == seam.x
    np.testing.assert_array_equal(np.hstack((left, right)), image)


def test_example_keeps_all_nine_genuine_spreads():
    root = Path(__file__).resolve().parents[1]
    pdf = root / "example" / "Neudachi_v_mokrokollodionnom_protsesse [OCR].pdf"
    options = PipelineOptions(detect_document=True, two_page_mode=True, rectify_split_pages=False)
    splits = []
    for i, item in enumerate(iter_pdf_pages(pdf, 300), 1):
        pages = process_loaded_items([item], options=options)
        assert all("ambiguous_spread" not in p.review_reasons for p in pages)
        if len(pages) == 2:
            assert all(p.spread_detected for p in pages)
            splits.append(i)
    assert splits == [3, 5, 6, 7, 8, 9, 10, 11, 12]


def _printed_page():
    page = np.full((970, 720), 235, np.uint8)
    for y in range(140, 900, 32):
        cv2.putText(page, "The quick brown fox", (76, y), 0, 1, 25, 2, cv2.LINE_AA)
    return page


@pytest.mark.parametrize("side", range(4))
def test_remaining_binding_on_paper_or_inside_white_padding(side):
    page = _printed_page()
    corner = page.copy()
    cv2.fillConvexPoly(corner, np.int32([[42, 42], [57, 42], [42, 54]]), 30)
    page[:, :20] = 45
    for sample in (page, corner):
        rotated = np.rot90(sample, side)
        assert book_review_reasons(rotated, rotated) == ("residual_binding",)


def test_local_word_erasure_and_remaining_binding_are_independent():
    page = _printed_page()
    cleaned = page.copy()
    cleaned[500:530, 76:160] = 235
    assert book_review_reasons(page, cleaned) == ("possible_content_loss",)
    cleaned[:, -18:] = 45
    page.setflags(write=False)
    cleaned.setflags(write=False)
    assert book_review_reasons(page, cleaned) == ("residual_binding", "possible_content_loss")


@pytest.mark.parametrize("colour", [False, True])
def test_erased_mark_in_otherwise_empty_margin(colour):
    page = _printed_page()
    if colour:
        page = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    marked = page.copy()
    if colour:
        cv2.line(marked, (8, 259), (56, 287), (170, 45, 80), 1)
    else:
        cv2.putText(marked, "42", (1, 60), 0, 1.0, 223, 2)
    assert book_review_reasons(marked, page) == ("possible_content_loss",)


def test_faint_pencil_on_grainy_paper_compared_with_a_cleaned_unmarked_control():
    paper = np.random.default_rng(42).normal(208, 7, (1400, 1000)).astype(np.uint8)
    for y in range(260, 1310, 42):
        cv2.putText(paper, "The quick brown fox jumps over the lazy dog", (80, y), 0, 1, 25, 2)
    mark = np.zeros_like(paper)
    cv2.putText(mark, "42", (20, 120), 0, 1.4, 1, 2)
    marked = paper - 12 * mark
    assert book_review_reasons(marked, book_page(marked)) == ()
    assert book_review_reasons(marked, book_page(paper)) == ("possible_content_loss",)


def test_successful_cleanup_of_grain_and_patterned_backing_does_not_report_loss():
    gray = _printed_page()
    noisy = np.random.default_rng(42).normal(gray, 6).clip(0, 255).astype(np.uint8)
    noisy[:, :35] = 86
    for y in range(0, 970, 28):
        cv2.line(noisy, (0, y), (33, y + 20), 30, 5)
    cv2.fillConvexPoly(noisy, np.int32([[555, 0], [719, 0], [719, 38]]), 40)
    assert book_review_reasons(noisy, gray) == ()
    noisy[:, :37] = 40
    assert book_review_reasons(noisy, book_page(noisy)) == ()


def test_page_numbers_rules_and_isolated_specks_are_not_binding_or_lost_text():
    page = _printed_page()
    cv2.putText(page, "25", (15, 42), 0, 1.4, 25, 2)
    cv2.line(page, (10, 0), (10, 969), 45, 2)
    marked = page.copy()
    marked[40:43, 560:563] = 20
    assert book_review_reasons(marked, page) == ()
    assert book_review_reasons(page, page[10:]) == ()
