"""Known warps, held-out page evidence and replay of both editable axes."""

from dataclasses import asdict, replace
import json

import cv2
import numpy as np
import pytest

from uniscan.core.axis_guides import detect_guides, refine_axes
from uniscan.core.dewarp import (
    DewarpModel,
    apply_dewarp_model,
    dewarp_backward_map,
    dewarp_document_with_map,
    dewarp_model_backward_map,
)
from uniscan.core.processing import PageProcessingRequest
from uniscan.session.capture_session import ProcessingRecipe


def _sheet():
    page = np.full((1200, 900), 255, np.uint8)
    for x in (125, 450, 775):
        cv2.line(page, (x, 30), (x, 1170), 0, 2)
    for y in (150, 600, 1050):
        cv2.line(page, (30, y), (870, y), 0, 2)
    return page


def _bow(page, amp):
    y, x = np.indices(page.shape, dtype=np.float32)
    return cv2.remap(
        page,
        x + amp * np.sin(y * np.pi / 1200),
        y - amp * 0.72 * np.sin(x * np.pi / 900),
        cv2.INTER_CUBIC,
        borderValue=255,
    )


def _scatter(page):
    # Skip intersections. Measure actual ink, independently of the estimator.
    ys = np.r_[220:530, 670:980]
    return np.std((page[ys, 401:499] < 128).argmax(axis=1))


def test_automatic_axes_survive_manual_refinement_and_replay():
    from uniscan.core.geometry import compose_backward_maps, render_backward_map
    from uniscan.core.processing import process_document_page

    image = cv2.cvtColor(_bow(_sheet(), 18), cv2.COLOR_GRAY2BGR)
    _, base, grid = dewarp_document_with_map(image, method="auto")
    assert base.reason == "page_axis_guides"
    model = DewarpModel("textline", ((0.0, 0.0), (0.5, 0.01), (1.0, 0.0)), source="user")
    manual = dewarp_model_backward_map(grid.output_size, model)
    expected = render_backward_map(image, compose_backward_maps(grid, manual))
    request = PageProcessingRequest(dewarp_method="auto", dewarp_model=model)
    actual = process_document_page(image, request)
    assert actual.diagnostics.dewarp.reason == "page_axis_guides_with_user_adjustment"
    np.testing.assert_array_equal(actual.image, expected)


@pytest.mark.parametrize("amp", [-23, 18])
def test_both_axes_preserve_corner_notes_and_replay(amp):
    raw = _bow(_sheet(), amp)
    image = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    image[:7, :7] = (220, 210, 242)
    image[-7:, -7:] = (0, 0, 245)
    image[280:290, 255:295] = (225, 209, 218)
    saved = image.copy()
    corrected, diag, mapping = dewarp_document_with_map(image, method="auto")
    assert diag.applied and diag.reason == "page_axis_guides"
    assert np.array_equal(image, saved)
    assert np.array_equal(corrected[0, 0], saved[0, 0])
    assert np.array_equal(corrected[-1, -1], saved[-1, -1])
    assert np.count_nonzero(np.all(corrected == (225, 209, 218), axis=2)) > 250
    assert _scatter(corrected[:, :, 0]) < 1.0 < _scatter(raw)
    xs = np.r_[200:390, 510:690]
    for g, bound in [(raw, False), (corrected[:, :, 0], True)]:
        assert bool(np.std((g[555:645, xs] < 128).argmax(0)) < 1) == bound
    replay = dewarp_backward_map(image, method="auto", diagnostics=diag)
    assert np.array_equal(replay.map_x, mapping.map_x)
    assert np.array_equal(replay.map_y, mapping.map_y)
    dx, dy = np.gradient(mapping.map_x, axis=1), np.gradient(mapping.map_y, axis=0)
    cross = np.gradient(mapping.map_y, axis=1) * np.gradient(mapping.map_x, axis=0)
    assert np.min(dx * dy - cross) > 0.5
    model = detect_guides(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    recipe = ProcessingRecipe.from_request(
        PageProcessingRequest(dewarp_method="textline", dewarp_model=model)
    )
    loaded = ProcessingRecipe(**json.loads(json.dumps(asdict(recipe)))).to_request()
    assert np.array_equal(corrected, apply_dewarp_model(image, loaded.dewarp_model))


def test_white_padding_changes_neither_guide_coordinates_nor_frame_size():
    padded = np.pad(_bow(_sheet(), 18), ((128, 104), (70, 96)), constant_values=255)
    model = detect_guides(padded)
    assert model.column_curves and model.control_curves
    result = apply_dewarp_model(padded, model)
    assert result.shape == padded.shape
    core = result[128:-104, 70:-96]
    assert _scatter(core) < 1
    assert np.min(result[:100]) == 255 and np.min(result[:, -61:]) == 255


def test_unruled_justified_text_needs_two_agreeing_margins():
    a = np.full((1200, 900), 255, np.uint8)
    for line in range(90, 1120, 34):
        cv2.putText(a, "Twelve lines of type across this page", (80, line), 0, 1, 0, 2, cv2.LINE_AA)
    y, x = np.indices(a.shape, dtype=np.float32)
    assert detect_guides(a) is None
    bow = 26 * (y / 600 - 1) ** 2
    for g, expected in ((x + bow, True), (x + bow * x / 900, False)):
        page = cv2.remap(a, g, y, cv2.INTER_LINEAR, borderValue=255)
        field = refine_axes(page, None)
        assert (field is not None) == expected
        if expected:
            output = cv2.remap(page, field, None, cv2.INTER_LINEAR, borderValue=255)

            def spread(im):
                return np.ptp(
                    [(im[t - 20 : t + 3] < 150).any(0).argmax() for t in range(90, 1120, 34)]
                )

            assert spread(output) < 3 < spread(page)


def test_no_guess_on_straight_sheet_lone_pen_stroke_or_empty_page():
    plain = np.full((1200, 900), 255, np.uint8)
    for image in (_sheet(), plain):
        assert refine_axes(image, None) is None
    cv2.line(plain, (450, 30), (450, 1170), 20, 2)
    assert detect_guides(_bow(plain, 23)) is None


def test_reject_crossing_column_guides():
    flat = ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0))
    model = DewarpModel("textline", flat, source="user")
    crossed = ((0.45, ((0.0, 0.0), (0.5, 0.2), (1.0, 0.0))), (0.55, flat))
    with pytest.raises(ValueError, match="fold"):
        dewarp_model_backward_map((900, 1200), replace(model, column_curves=crossed))
