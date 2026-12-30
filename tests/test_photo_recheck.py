"""Recheck camera geometry and retain marginalia, including in the opt-in placed path."""

import cv2
import numpy as np
import pytest

from uniscan.core.photo_book import _pen_count, _printed_edge, relevel_placed
from uniscan.core.photo_level import (
    _gutter,
    _recheck,
    _residual_slope,
    draft_map,
    level_map,
    square_columns,
)
from uniscan.core.photo_zones import clear_scene, soften_frame


def _print():
    page = np.full((1260, 900), 255, np.uint8)
    for y in range(150, 1120, 36):
        cv2.putText(page, "Twelve lines of type across this page", (70, y), 0, 1, 0, 2, cv2.LINE_AA)
    return page


@pytest.mark.parametrize("deg", [-2.4, 0.6, 3.2])
def test_recheck_independent_of_curvature_and_keeps_corners(deg):
    a = cv2.warpAffine(
        _print(), cv2.getRotationMatrix2D((450, 630), deg, 1), (900, 1260), borderValue=255
    )
    assert _residual_slope(a) == pytest.approx(-np.tan(np.radians(deg)), abs=0.002)
    field = _recheck(a, None)
    assert field is not None
    result = cv2.remap(a, field, None, cv2.INTER_CUBIC, borderValue=255)
    assert not _residual_slope(result)
    notes = np.zeros_like(a)
    for y in (0, len(a) - 10):
        for x in (0, a.shape[1] - 10):
            notes[y : y + 10, x : x + 10] = 255
    projected = cv2.remap(notes, field, None, cv2.INTER_LINEAR)
    _, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(projected >= 128))
    assert len(stats) == 5 and min(stats[1:, 4]) >= 94


def test_no_motion_for_straight_or_insufficient_evidence():
    a = _print()
    assert _recheck(a, None) is None
    a[310:] = 255
    tilted = cv2.warpAffine(
        a, cv2.getRotationMatrix2D((450, 630), 2, 1), (900, 1260), borderValue=255
    )
    assert _recheck(tilted, None) is None


def test_gutter_leaves_far_column_fixed_and_has_no_foldovers():
    y, x = np.indices((1260, 900), np.float32)
    page = cv2.remap(
        _print(), x, y + 40 * np.exp(-(((x - 60) / 97) ** 2)), cv2.INTER_LINEAR, borderValue=255
    )
    grid = _gutter(page, None, "left")
    assert grid is not None
    pad = (len(grid) - len(page)) // 2
    proof = cv2.remap(page, grid, None, cv2.INTER_LINEAR, borderValue=255)[pad : pad + len(page)]
    assert np.array_equal(proof[:, 450:], page[:, 450:])

    def energy(image):
        return (255 - image[100:1150, 80:290]).mean(1).var()

    assert energy(proof) > energy(page) * 1.25
    field = level_map(page, zones=True, gutter="left")
    assert field is not None
    dx, dy = np.diff(field, axis=1)[:-1], np.diff(field, axis=0)[:, :-1]
    assert (dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]).min() > 0.4


def test_placed_recheck_respects_ink_against_the_border():
    a = cv2.warpAffine(
        _print(), cv2.getRotationMatrix2D((450, 630), 2, 1), (900, 1260), borderValue=255
    )
    image = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    leveled = relevel_placed(image)
    assert leveled.shape == image.shape and not _residual_slope(leveled[:, :, 1])
    image[-1, :15] = (166, 125, 70)
    assert np.array_equal(image, relevel_placed(image))


def test_dark_fabric_at_frame_is_not_a_mark_on_paper():
    a = np.full((800, 600, 3), 221, np.uint8)
    a[:17, :130] = 15
    a[:17, :130:2] = (94, 8, 7)
    a[20:35, 100:230] = (94, 8, 7)
    cv2.circle(a, (400, 400), 26, (4, 4, 160), 4)
    assert _pen_count(a) == 3
    assert _pen_count(a, exclude_backdrop=True) == 2
    a[:17, :130] = 255
    cv2.line(a, (20, 0), (98, 0), (103, 10, 1), 3)
    assert _pen_count(a, exclude_backdrop=True) == 3


def test_ink_outside_board_and_corner_pencil_survive():
    image = np.full((800, 600, 3), 255, np.uint8)
    image[:, :70] = (70, 80, 208)
    left = np.float32([[100, 0], [100, 799]])
    assert _pen_count(image, left_edge=left) == 0
    image[200:210, 140:160] = (50, 50, 201)
    assert _pen_count(image, left_edge=left) == 2
    image[:, :70] = 255
    cv2.line(image, (45, 41), (62, 100), (195, 195, 195), 1)
    assert np.array_equal(soften_frame(image), image)


def test_solid_backdrop_does_not_follow_attached_pen_line():
    scene = np.full((620, 900, 3), 224, np.uint8)
    scene[:86, :92] = 20
    scene[80:82, 80:300] = (130, 12, 16)
    scene[119:134, 18:122] = 50
    yy, xx = np.indices(scene.shape[:2], np.float32)
    out = clear_scene(scene, scene, np.stack((xx, yy), axis=2))
    assert np.all(out[:54, :58] == 255)
    assert np.array_equal(out[:, 98:], scene[:, 98:])
    assert np.array_equal(out[110:], scene[110:])


@pytest.mark.parametrize("slope", [-0.06, 0.038])
def test_table_shear_with_level_header_needs_no_rotation(slope):
    a = np.full((1100, 800), 255, np.uint8)
    cv2.line(a, (85, 130), (710, 130), 0, 3)
    for x in (245, 501):
        cv2.line(a, (x, 110), (x + round(800 * slope), 910), 0, 3)
    field = square_columns(a, None)
    assert field is not None
    result = cv2.remap(a, field, None, cv2.INTER_LINEAR, borderValue=255)
    for start in [0, 400]:
        top = np.flatnonzero(result[155, start : start + 400] < 130)
        bottom = np.flatnonzero(result[880, start : start + 400] < 130)
        assert top.size and bottom.size and abs(top.mean() - bottom.mean()) < 2
    assert np.all(result[130, 115:665] == 0)
    assert square_columns(result, None) is None


def test_single_sloping_line_is_not_a_table():
    a = np.full((1100, 800), 255, np.uint8)
    cv2.line(a, (85, 130), (710, 130), 0, 3)
    cv2.line(a, (305, 90), (370, 965), 0, 3)
    assert square_columns(a, None) is None


def test_local_header_rule_preserves_baselines_elsewhere():
    page = np.full((1100, 800), 255, np.uint8)
    cv2.line(page, (75, 314), (720, 324), 0, 3)
    for x in (210, 537):
        cv2.line(page, (x, 280), (x - 30, 990), 0, 3)
    field = square_columns(page, None)
    assert field is not None
    assert np.ptp(field[319, 95:699, 1]) > 7
    assert np.ptp(field[115, :, 1]) < 0.1
    assert np.ptp(field[710, :, 1]) < 0.1


@pytest.mark.parametrize("right", [True, False])
def test_angled_print_margin_and_isolated_annotation(right):
    a = np.full((1050, 760, 3), 236, np.uint8)
    for y in range(60, 990, 20):
        for x in range(65, round(680 - y * 0.16), 10):
            a[y : y + 7, x : x + 6] = 135
    yy, xx = np.indices(a.shape[:2], np.float32)
    grid = np.stack((xx, yy), axis=2)
    if not right:
        a = a[:, ::-1].copy()
    trial = _printed_edge(a, a, grid, right)
    assert trial is not grid
    assert np.all(np.diff(trial[:, :, 0], axis=1) > 0)
    x = 710 if right else 49
    a[850:856, x : x + 18] = (20, 22, 182)
    assert _printed_edge(a, a, grid, right) is grid


def test_blurred_baselines_enable_correction_without_sharp_letters():
    y, x = np.indices((1260, 900), np.float32)
    curved = cv2.remap(_print(), x, y + 18 * np.sin(x / 110), cv2.INTER_LINEAR, borderValue=255)
    blurred = cv2.GaussianBlur(curved, (15, 15), 3)
    field = draft_map(blurred, "right")
    assert field is not None
    proof = cv2.remap(blurred, field, None, cv2.INTER_LINEAR, borderValue=255)
    assert proof.mean(1).var() > blurred.mean(1).var() * 1.5
    assert draft_map(np.full_like(blurred, 255), "left") is None
