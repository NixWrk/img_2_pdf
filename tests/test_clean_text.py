import cv2
import numpy as np
import pytest

from uniscan.core import processing
from uniscan.core.lighting import ShadowDiagnostics
from uniscan.core.postprocess import POSTPROCESSING_OPTIONS, clean_text


def _shaded_page() -> np.ndarray:
    page = np.tile(np.linspace(145, 230, 640, dtype=np.uint8), (480, 1))
    for y in range(60, 300, 45):
        cv2.putText(page, "Invoice 0123: $5.75", (50, y), 0, 0.9, 70, 1, cv2.LINE_AA)
    for y, depth in ((330, 8), (360, 18), (390, 105)):
        page[y, 35:-35] -= depth
    return page


def test_clean_text_is_opt_in_and_runs_on_the_lighting_result(monkeypatch) -> None:
    lit = cv2.cvtColor(_shaded_page(), cv2.COLOR_GRAY2BGR)
    source = np.full_like(lit, 255)
    assert processing.PageProcessingRequest().postprocess_name == "None"
    np.testing.assert_array_equal(POSTPROCESSING_OPTIONS["None"](lit), lit)

    def lighting(image, *, method):
        np.testing.assert_array_equal(image, source)
        return lit, ShadowDiagnostics(method=method, applied=True, selected_method=method)

    monkeypatch.setattr(processing, "remove_document_shadows", lighting)
    request = processing.PageProcessingRequest(
        shadow_method="classical", postprocess_name="Clean Text"
    )
    output = processing.process_document_page(source, request).image

    assert not np.array_equal(output, lit)
    np.testing.assert_array_equal(output, clean_text(lit))


@pytest.mark.parametrize("color", [False, True])
def test_levels_paper_and_preserves_every_pixel_of_faint_rules(color) -> None:
    gray = _shaded_page()
    page = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if color else gray
    original = page.copy()
    result = clean_text(page)

    assert result.dtype == page.dtype and result.shape == page.shape
    np.testing.assert_array_equal(page, original)
    np.testing.assert_array_equal(result, clean_text(page))
    out = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) if color else result
    assert out[415:460].std() < gray[415:460].std() * 0.2
    assert len(np.unique(out[:300])) > 80
    for y in (330, 360, 390):
        line = slice(40, -40)
        contrast = out[y - 1, line].astype(int) - out[y, line]
        assert np.all(contrast >= gray[y - 1, line] - gray[y, line])
        # No light or dark band adjacent to the line.
        assert np.max(cv2.absdiff(out[y - 1], out[y - 8])) <= 1


@pytest.mark.parametrize("height, width", [(360, 480), (1647, 2071)])
def test_table_crossing_a_hard_shadow_has_no_halo_or_broken_rule(height, width) -> None:
    page = np.full((height, width), 240, np.uint8)
    page[:, width // 3 : 2 * width // 3] = 108
    page[60:-30:25, 30:-30] -= 18
    page[30:-20, 85:-60:95] -= 75
    out = clean_text(page).astype(int)

    assert np.ptp(out[20, :]) < 10
    assert np.min(out[59, 30:-30] - out[60, 30:-30]) >= 15
    assert np.min(out[30:-20, 179] - out[30:-20, 180]) >= 75


def test_yellowed_page_with_light_border_preserves_violet_stamp_and_edge_ink() -> None:
    # A narrow frame after deskew is brighter than the actual paper. The
    # stamp and paper have similar channel ranges but very different hues.
    light = np.linspace(205, 153, 680)[:, None, None]
    page = np.full((700, 500, 3), 230, np.uint8)
    page[10:-10, 10:-10] = light + [-15, 0, 12]
    cv2.putText(page, "Title", (50, 130), 0, 1.7, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.circle(page, (310, 460), 64, (76, 49, 62), 3)
    cv2.line(page, (269, 480), (350, 440), (95, 81, 94), 2)
    page[15:80, 3:6] = 35
    stamp = page[:, :, 0] > page[:, :, 1]

    result = clean_text(page)
    assert result[640:660, 30:450].mean() > 235
    assert np.ptp(result[640:660, 30:450], axis=2).max() < 5
    assert result[15:80, 3:6].max() < 60
    np.testing.assert_array_equal(result[stamp], page[stamp])


def test_grainy_tinted_page_keeps_pencil_and_colored_marks_at_full_resolution() -> None:
    rng = np.random.default_rng(42)
    paper = np.linspace(150, 224, 960) + rng.normal(0, 4, (1280, 960))
    page = np.clip(paper[:, :, None] + [-13, 0, 9], 0, 255).astype(np.uint8)
    page[75:1100:55, 60:-60] -= 15
    for x, color in zip(
        (50, 170, 290, 410), ((30, 30, 160), (45, 145, 50), (185, 55, 20), (35, 229, 248))
    ):
        page[1170:1190, x : x + 85] = color
    page[600:610, 700:900] = (120, 45, 210)

    result = clean_text(page)
    out = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY).astype(int)
    assert out[1110:1160].std() < paper[1110:1160].std() * 0.35
    assert np.median(out[74:1099:55, 60:-60] - out[75:1100:55, 60:-60]) >= 15
    np.testing.assert_array_equal(result[600:610, 700:900], page[600:610, 700:900])
    for x in (50, 170, 290, 410):
        np.testing.assert_array_equal(result[1170:1190, x : x + 85], page[1170:1190, x : x + 85])


def test_noop_on_already_clean_print_and_a_color_stamp() -> None:
    page = np.full((360, 480, 3), 242, np.uint8)
    cv2.putText(page, "Already clean", (35, 80), 0, 1.2, (12, 12, 12), 2, cv2.LINE_AA)
    cv2.circle(page, (310, 225), 42, (25, 40, 205), 2, cv2.LINE_AA)
    np.testing.assert_array_equal(clean_text(page), page)


def test_noop_on_photographic_texture_smooth_shading_and_gray_illustrations() -> None:
    rng = np.random.default_rng(23)
    photo = rng.integers(30, 235, (120, 160, 3), dtype=np.uint8)
    photo = cv2.resize(photo, (640, 480), interpolation=cv2.INTER_CUBIC)
    shading = np.linspace(125, 225, 640) + rng.normal(0, 4, (480, 640))
    illustration = np.full((480, 640), 210, np.uint8)
    cv2.circle(illustration, (340, 260), 108, 120, -1, cv2.LINE_AA)
    cv2.putText(illustration, "Figure 1", (220, 420), 0, 1.1, 45, 2)

    for page in (
        photo,
        cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY),
        shading.astype(np.uint8),
        illustration,
    ):
        np.testing.assert_array_equal(clean_text(page), page)


@pytest.mark.parametrize("shape", [(0, 0), (1, 50, 3), (64, 64), (200, 320, 3)])
def test_empty_tiny_or_uniform_inputs_are_safe(shape) -> None:
    page = np.full(shape, 180, np.uint8)
    np.testing.assert_array_equal(clean_text(page), page)
