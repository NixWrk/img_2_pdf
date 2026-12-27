import cv2
import numpy as np
import pytest

from uniscan.core.book_edges import clean_book_edges


@pytest.mark.parametrize("color", [False, True])
@pytest.mark.parametrize("angle", [0, -2, 4])
def test_removes_frame_after_deskew_without_resampling_print(color, angle):
    page = np.full((900, 680), 247, np.uint8)
    page[:24] = page[-14:] = page[:, :30] = page[:, -16:] = 20
    cv2.putText(page, "Book", (90, 150), 0, 2, 30, 2, cv2.LINE_AA)
    page[245:760:40, 100:600] = 196
    if color:
        page = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
        cv2.circle(page, (205, 535), 83, (90, 20, 190), 2)
    transform = cv2.getRotationMatrix2D((340, 450), angle, 1)
    page = cv2.warpAffine(page, transform, (680, 900), borderValue=(255, 255, 255))
    original = page.copy()
    result = clean_book_edges(page)
    assert result.dtype == page.dtype and result.shape == page.shape
    np.testing.assert_array_equal(page, original)
    np.testing.assert_array_equal(result[90:-90, 90:-90], original[90:-90, 90:-90])
    assert np.count_nonzero(result < 90) < 0.20 * np.count_nonzero(page < 90)


def test_patterned_binding_and_corner_leave_edge_print_and_stamp():
    page = np.full((900, 700, 3), 250, np.uint8)
    page[:, :35] = (85, 140, 180)
    for y in range(0, 900, 28):
        cv2.line(page, (0, y), (33, y + 20), (62, 18, 83), 5)
    cv2.fillConvexPoly(page, np.array([[480, 0], [699, 0], [699, 57]]), (38, 42, 60))
    cv2.putText(page, "Contents", (100, 18), 0, 1.0, (25, 25, 25), 3)
    cv2.circle(page, (660, 840), 45, (160, 20, 50), 2)
    cv2.line(page, (615, 650), (699, 675), (220, 220, 220), 1)
    page[560:563, -4:] = 70
    out = clean_book_edges(page)
    assert np.mean(out[:, :35] > 245) > 0.96
    assert np.mean(out[:26, -100:] > 245) > 0.96
    np.testing.assert_array_equal(out[:100, 80:460], page[:100, 80:460])
    np.testing.assert_array_equal(out[110:, 80:], page[110:, 80:])


def test_number_touching_black_band_survives():
    page = np.full((900, 700), 250, np.uint8)
    page[-18:] = 10
    cv2.putText(page, "19", (480, 881), 0, 0.9, 20, 2, cv2.LINE_AA)
    out = clean_book_edges(page)
    np.testing.assert_array_equal(out[850:882, 460:550], page[850:882, 460:550])
    assert np.mean(out[-18:] > 245) > 0.95


def test_keeps_tables_illustration_rules_and_dark_photos_at_the_edge():
    page = np.full((850, 680), 250, np.uint8)
    cv2.rectangle(page, (0, 8), (660, 315), 20, 2)
    page[50:310:45, :660] = 50
    page[9:315, 70:630:60] = 70
    rng = np.random.default_rng(42)
    page[410:, 345:] = rng.integers(10, 125, (440, 335), dtype=np.uint8)
    page[430:810, :58] = 34
    np.testing.assert_array_equal(clean_book_edges(page), page)
    photo = rng.integers(0, 200, (450, 600, 3), dtype=np.uint8)
    np.testing.assert_array_equal(clean_book_edges(photo), photo)


def test_handwriting_pencil_and_colour_stamp_right_against_binding():
    page = np.full((900, 700, 3), 254, np.uint8)
    page[:, :30] = (30, 45, 50)
    cv2.line(page, (30, 124), (107, 165), (216, 216, 216), 1)
    cv2.putText(page, "R 48", (28, 262), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1, (52, 18, 30), 2)
    cv2.circle(page, (88, 440), 57, (110, 30, 180), 2)
    page[610:613, 30:35] = (76, 80, 120)
    page[727, 30:680] = 45
    before = page.copy()
    result = clean_book_edges(page)
    np.testing.assert_array_equal(result[:, 30:], before[:, 30:])
    assert np.mean(result[:, :30] == 255) > 0.98


def test_gray_desk_ending_above_print_and_no_changes_to_caption():
    page = np.full((850, 680), 255, np.uint8)
    page[:105] = 243
    page[:105, -75:] = 185
    cv2.putText(page, "Caption", (91, 174), 0, 1, 25, 2)
    result = clean_book_edges(page)
    assert np.mean(result[:105] == 255) > 0.99
    np.testing.assert_array_equal(result[140:], page[140:])


@pytest.mark.parametrize("gap", [0, 3, 10])
@pytest.mark.parametrize("color", [False, True])
def test_curved_binding_stops_at_pencil_stamp_and_isolated_ink(gap, color):
    page = np.full((970, 720, 3), 253, np.uint8)
    edge = np.rint(32 + np.sin(np.arange(970) / 170) * 11).astype(int)
    binding = np.arange(720)[None, :] < edge[:, None]
    page[binding] = (60, 40, 65)
    cv2.line(page, (edge[145] + gap, 145), (132, 184), (220, 220, 220), 1)
    cv2.circle(page, (edge[420] + gap + 50, 420), 49, (120, 32, 175), 1)
    page[810, edge[810] + gap] = (140, 140, 146)
    if not color:
        page = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    result = clean_book_edges(page)
    np.testing.assert_array_equal(result[~binding], page[~binding])
    assert np.mean(result[binding] == 255) > 0.96


@pytest.mark.parametrize("side", range(4))
def test_pale_strip_does_not_consume_a_pencil_stroke_or_a_tiny_coloured_mark(side):
    page = np.full((850, 680, 3), 255, np.uint8)
    page[:105] = 243
    cv2.line(page, (119, 67), (184, 40), (220, 220, 220), 1)
    page[108:110, 351:353] = (87, 55, 123)
    page = np.rot90(page, side)
    np.testing.assert_array_equal(clean_book_edges(page), page)


@pytest.mark.parametrize("bright_line", [243, 252, 255])
def test_original_desk_transition_stops_before_a_light_note_on_the_paper(bright_line):
    page = np.full((850, 680), 255, np.uint8)
    page[:105] = 243
    page[54:56] = bright_line
    page[107:109, 66:84] = 218
    source = np.full_like(page, 210)
    source[:105] = 87
    source[107:109, 66:84] = 182
    result = clean_book_edges(page, source=source)
    assert np.all(result[:105] == 255)
    np.testing.assert_array_equal(result[105:], page[105:])
