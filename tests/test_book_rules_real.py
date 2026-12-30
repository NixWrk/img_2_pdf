"""Binding-side tips of the table headers in the example book."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from uniscan.core.book_rules import table_grid
from uniscan.core.geometry import render_backward_map
from uniscan.core.pipeline import PipelineOptions, process_loaded_items
from uniscan.core.preprocess import deskew_document
from uniscan.io.loaders import render_pdf_page_indices


@pytest.mark.parametrize(
    "spread, side, y, left, right",
    [
        (6, 0, 157, 205, 1076),  # leaf 8, right tip
        (7, 1, 134, 74, 891),  # leaf 11, left tip and slanted dividers
        (8, 0, 297, 188, 976),  # leaf 12, pale dividers
        (12, 0, 228, 210, 1116),  # leaf 20, steepest right tip
    ],
)
def test_real_header_including_both_tips(spread, side, y, left, right):
    root = Path(__file__).resolve().parents[1]
    pdf = root / "example" / "Neudachi_v_mokrokollodionnom_protsesse [OCR].pdf"
    loaded = render_pdf_page_indices(pdf, [spread - 1], 300)
    options = PipelineOptions(detect_document=True, two_page_mode=True, rectify_split_pages=False)
    pages = process_loaded_items(loaded, options=options)
    # Isolate table geometry from the optional text and lighting models.
    page, _ = deskew_document(pages[side].warped, method="hybrid")
    original = page.copy()
    grid = table_grid(page)
    assert grid is not None
    corrected = render_backward_map(page, grid)
    np.testing.assert_array_equal(page, original)
    np.testing.assert_array_equal(corrected[[0, -1]], original[[0, -1]])
    np.testing.assert_array_equal(corrected[:, [0, -1]], original[:, [0, -1]])
    for coordinates in (grid.map_y, grid.map_x.T):
        steps = np.diff(coordinates, axis=0)
        assert steps.min() >= 0.69 and steps.max() <= 1.31
        assert np.max(np.abs(np.diff(coordinates, axis=1))) <= 0.42

    # Probe fixed patches, independent of the detector. A disappearing or
    # shortened rule must fail too, even if its centre looks perfectly flat.
    gray = cv2.cvtColor(corrected, cv2.COLOR_BGR2GRAY)
    band = gray[y - 36 : y + 37].astype(np.float32)
    contrast = (band[:-20] + band[20:]) / 2 - band[10:-10]
    x = np.linspace(left + 3, right - 3, 70).round().astype(int)
    profiles = np.median(contrast[:, x[:, None] + np.arange(-3, 4)], axis=2)
    visible = profiles.max(axis=0) > 22
    assert visible.mean() > 0.95 and visible[0] and visible[-1]
    peaks = profiles[:, visible].argmax(axis=0)
    assert np.max(np.abs(peaks - np.median(peaks))) <= 2


def _header():
    page = np.full((1200, 920), 235, np.uint8)
    xs = np.arange(110, 858)
    ys = 170 + 30 * np.exp((xs - xs[-1]) / 120)
    points = np.column_stack((xs, ys.round())).astype(np.int32)
    cv2.polylines(page, [points], False, 32, 2, cv2.LINE_AA)
    return page


@pytest.mark.parametrize("start, end", [(80, 450), (315, 1150)])
def test_faint_fragments_or_unrelated_strokes_do_not_confirm_a_table(start, end):
    page = _header()
    for x in (350, 620):
        cv2.line(page, (x, start), (x, end), 213, 1)
    assert table_grid(page) is None


def test_straight_body_and_pale_annotation_below_a_curled_header_stay_fixed():
    page = _header()
    for x in (350, 620):
        cv2.line(page, (x, 95), (x, 1090), 213, 1)
    for y in range(330, 1000, 36):
        cv2.putText(page, "already flat", (680, y), 0, 0.8, 40, 2)
    cv2.putText(page, "12", (807, 39), 0, 1.0, 211, 2)
    cv2.putText(page, "?", (871, 584), 0, 1.2, 215, 2)
    grid = table_grid(page)
    assert grid is not None
    result = render_backward_map(page, grid)
    np.testing.assert_array_equal(result[:45], page[:45])
    np.testing.assert_array_equal(result[300:], page[300:])
    assert np.ptp(result[155:210, 690:855].argmin(axis=0)) <= 3
    assert table_grid(result) is None
