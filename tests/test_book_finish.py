"""Book appearance, retained marginalia and physical dimensions at export."""

from dataclasses import replace
import json

import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest

from uniscan.cli import main
from uniscan.core.clean_text import clean_text
from uniscan.core.layout import layout_document_page
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.io.loaders import imwrite_unicode
from uniscan.storage.stage_cache import ProcessingStageCache


def _page(shape=(640, 480), *, shade=255):
    page = np.full((*shape, 3), shade, np.uint8)
    for y in range(110, shape[0] - 110, 50):
        cv2.putText(page, "Book 123", (100, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (35, 35, 35), 2)
    return page


@pytest.mark.parametrize("gray", [False, True])
def test_book_placement_keeps_isolated_pale_marks_at_all_four_edges(gray):
    page = _page()
    page[0, 94] = 252
    page[218, 0] = 249
    page[433, -1] = (251, 232, 241)
    page[-1, 150] = 246
    if gray:
        page = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    result, info = layout_document_page(
        page, method="a5", dpi=150, margin_mm=8, preserve_marks=True
    )
    box = info.content_box
    assert (box.x, box.y, box.width, box.height) == (0, 0, page.shape[1], page.shape[0])
    assert result.shape[:2] == (1240, 874)
    margin = round(8 * 150 / 25.4)
    for side in (result[:margin], result[-margin:], result[:, :margin], result[:, -margin:]):
        assert np.all(side == 255)
    assert np.min(result[:, margin : margin + 2]) < 255


@pytest.mark.parametrize("mirror", [False, True])
def test_book_balances_opposite_gutters_without_cutting_pencil(mirror):
    page = np.full((900, 600), 255, np.uint8)
    for y in range(75, 825, 35):
        page[y : y + 6, 95:565] = 40
    page[44:49, :9] = 189
    page[844:849, -7:] = 194
    if mirror:
        page = cv2.flip(page, 1)
    image, _ = layout_document_page(page, method="a5", dpi=150, preserve_marks=True)
    col = np.flatnonzero(np.any(image < 110, axis=0))
    assert abs((col[0] + col[-1] + 1) / 2 - image.shape[1] / 2) <= 2
    # Both isolated marks lie outside the body. The mandatory margin stays white.
    margin = round(10 * 150 / 25.4)
    assert image[:, :margin].min() == 255 and image[:, -margin:].min() == 255
    assert image[:, : col[0] - 4].min() < 200 and image[:, col[-1] + 4 :].min() < 200


def test_solo_note_cannot_be_magnified_to_an_entire_page():
    page = np.full((900, 600), 255, np.uint8)
    page[410:415, 143:151] = 5
    output, info = layout_document_page(page, method="a5", dpi=100, preserve_marks=True)
    assert info.content_box.width >= 500 and info.content_box.height >= 750
    assert 20 <= np.count_nonzero(output < 200) <= 100


def test_book_tone_lifts_neutral_paper_without_thresholding_pencil_or_stamp():
    page = _page(shade=193)
    page[33:36, 44:129] = 156
    page[550:562, 382:428] = (165, 49, 101)
    out = clean_text(page, book=True)
    np.testing.assert_array_equal(out[552:560, 390:415], page[552:560, 390:415])
    assert np.median(out[:25]) >= 250
    assert 50 < np.median(out[33:36, 49:116]) < 230


def test_book_flyleaf_keeps_marks_and_does_not_whiten_a_colour_photo():
    noise = np.random.default_rng(42).normal(0, 3, (440, 350))
    paper = np.clip(noise + 192, 0, 255).astype(np.uint8)
    cv2.line(paper, (28, 19), (46, 22), 133, 1)
    result = clean_text(paper, book=True)
    assert np.median(result) >= 245
    assert result[18:23, 28:47].min() < 185
    photo = np.random.default_rng(7).integers(0, 235, (360, 240, 3), np.uint8)
    np.testing.assert_array_equal(clean_text(photo, book=True), photo)


def test_book_cache_and_manual_paper_size_do_not_reuse_an_old_layout(tmp_path):
    page = _page()
    page[14:24, 21:43] = (178, 26, 105)
    cache = ProcessingStageCache(tmp_path / "cache")
    request = PageProcessingRequest(
        postprocess_name="Book", page_dpi=120, page_layout="a5", stage_cache=cache
    )
    first = process_document_page(page, request)
    assert first.image.shape[:2] == (992, 699)
    again = process_document_page(page, request)
    np.testing.assert_array_equal(first.image, again.image)
    assert "layout" in again.diagnostics.cache_hits
    bigger = process_document_page(page, replace(request, page_layout="a4"))
    assert bigger.image.shape[:2] == (1403, 992)
    assert "layout" not in bigger.diagnostics.cache_hits
    assert np.any(bigger.image[:, :, 0] > bigger.image[:, :, 1].astype(float) + 60)


@pytest.mark.parametrize("paper", [None, "none", "a4"])
def test_book_cli_respects_explicit_size_and_reports_actual_pdf_geometry(tmp_path, paper):
    source = tmp_path / "sample.png"
    output = tmp_path / "volume.pdf"
    report = tmp_path / "report.json"
    assert imwrite_unicode(source, _page())
    args = [
        "convert",
        "--input",
        str(source),
        "--output",
        str(output),
        "--report",
        str(report),
        "--mode",
        "book",
        "--output-pdf-dpi",
        "100",
    ]
    if paper:
        args += ["--page-layout", paper]
    assert main(args) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["pageLayout"] == (paper or "a5") and data["postprocessName"] == "Book"
    assert data["pages"][0]["pageLayout"] == data["pageLayout"]
    expected = {None: (148, 210), "a4": (210, 297), "none": (480 * 0.254, 640 * 0.254)}
    with pdfium.PdfDocument(output) as doc:
        page = doc[0]
        np.testing.assert_allclose(np.array(page.get_size()) * 25.4 / 72, expected[paper], atol=0.2)
        page.close()
