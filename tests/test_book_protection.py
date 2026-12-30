"""Camera and annotation regressions independent of the external photographs."""

import cv2
import numpy as np
import pytest

from uniscan.core import processing
from uniscan.core.book_review import book_review_reasons
from uniscan.core.boundary_review import crop_excludes_content, unsafe_crop_axis
from uniscan.core.lighting import ShadowDiagnostics
from uniscan.core.page_axes import supported_skew, vertical_text
from uniscan.core.pipeline import PipelineOptions, process_loaded_items
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.core.scanner_adapter import ScanOutput


@pytest.mark.parametrize("proposal", [False, True])
def test_foreshortened_spread_never_turns_on_crop(monkeypatch, proposal):
    source = np.full((575, 800, 3), 220, np.uint8)
    corners = np.float32([[0, 244], [257, 21], [799, 141], [668, 560]])
    assert unsafe_crop_axis(corners)
    assert not unsafe_crop_axis(np.float32([[250, 0], [460, 1], [475, 559], [215, 558]]))
    monkeypatch.setattr(
        "uniscan.core.pipeline.scan_with_document_detector",
        lambda image, **k: ScanOutput(np.rot90(image), corners, "cv_hybrid", True, None),
    )
    (page,) = process_loaded_items(
        [("spread", source)],
        options=PipelineOptions(
            detect_document=True, two_page_mode=not proposal, detect_proposal_only=proposal
        ),
    )
    np.testing.assert_array_equal(page.current, source)
    assert "boundary_axis_changed" in page.review_reasons


@pytest.mark.parametrize("colour", [(229, 229, 229), (90, 254, 255)])
def test_isolated_pencil_or_yellow_stroke_vetoes_crop(colour):
    page = np.full((650, 510, 3), 243, np.uint8)
    box = np.float32([[47, 0], [509, 0], [509, 649], [47, 649]])
    assert not crop_excludes_content(page, box)
    cv2.line(page, (9, 102), (29, 185), colour, 2)
    assert crop_excludes_content(page, box)


def test_lost_highlight_at_equal_luminance():
    page = np.full((600, 400, 3), 232, np.uint8)
    marked = page.copy()
    cv2.line(marked, (3, 410), (130, 416), (53, 255, 255), 4)
    assert cv2.cvtColor(marked, cv2.COLOR_BGR2GRAY).min() == 232
    assert book_review_reasons(marked, page) == ("possible_content_loss",)


def test_automatic_light_cannot_erase_annotation(monkeypatch):
    sheet = np.full((620, 460, 3), 237, np.uint8)
    marked = sheet.copy()
    cv2.putText(marked, "note", (9, 120), 0, 1, (216, 216, 216), 2)
    monkeypatch.setattr(
        processing,
        "remove_document_shadows",
        lambda *a, **k: (sheet, ShadowDiagnostics("auto", True, "docshadow")),
    )
    result = process_document_page(
        marked, PageProcessingRequest(postprocess_name="Book", shadow_method="auto")
    )
    np.testing.assert_array_equal(result.image, marked)
    assert "protected_content" in result.diagnostics.book_warnings
    assert not result.diagnostics.shadow.applied


def test_shelf_lines_do_not_outvote_text():
    page = np.full((810, 690), 238, np.uint8)
    for y in range(90, 796, 35):
        cv2.putText(page, f"line {y} book text with notes", (35 + y % 91, y), 0, 1, (30,), 2)
    for y in (16, 26, 36):
        cv2.line(page, (0, y), (689, y + 100), 0, 3)
    assert not supported_skew(page, 8.0)
    assert vertical_text(np.rot90(page), strong=True)
    inclined = cv2.warpAffine(
        page, cv2.getRotationMatrix2D((345, 405), -8, 1), (690, 810), borderValue=238
    )
    assert supported_skew(inclined, 8.0)


def test_uncertain_direction_does_not_whiten_border(monkeypatch):
    from uniscan.core.orientation import OrientationDiagnostics

    image = np.full((800, 600, 3), 235, np.uint8)
    image[:80] = 48
    cv2.putText(image, "42", (18, 66), 0, 1, (200, 200, 200), 2)
    monkeypatch.setattr(
        processing,
        "orient_document",
        lambda frame, **_: (
            frame,
            OrientationDiagnostics(method="auto", applied=False, reason="orientation_uncertain"),
        ),
    )
    request = PageProcessingRequest(
        postprocess_name="Book", orientation_method="auto", deskew_method="hybrid"
    )
    result = process_document_page(image, request)
    expected = processing.clean_text(image, book=True)
    np.testing.assert_array_equal(result.image[:80], expected[:80])
    assert np.ptp(result.image[20:70, 10:65]) > 60
    assert set(result.diagnostics.book_warnings) >= {"cleanup_limited", "orientation_uncertain"}
