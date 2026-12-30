"""Exercise physical constraints on camera page levelling."""

import cv2
import numpy as np
import pytest

from uniscan.core.photo_book import _frame, _rim
from uniscan.core.photo_level import caption_slope, level_map, table_map


def _printed(bend):
    paper = np.full((1260, 900), 255, np.uint8)
    for k in range(24):
        cv2.putText(
            paper,
            "The same baseline runs from left to right on the page.",
            (77, 95 + 46 * k),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            0,
            2,
            cv2.LINE_AA,
        )
    y, x = np.indices(paper.shape, np.float32)
    return cv2.remap(paper, x, y - bend(x, y), cv2.INTER_LINEAR, borderValue=255)


def _line_ranges(image):
    # Independent check on row projections. Small strips must see
    # every line separately, in order, at the same height.
    h, w = image.shape
    samples = []
    for mid in np.linspace(0.21, 0.76, 6):
        x = round(w * mid)
        rows = np.flatnonzero((image[:, x - 29 : x + 29] < 150).sum(1) > 1)
        parts = [r for r in np.split(rows, np.flatnonzero(np.diff(rows) > 7) + 1) if r.size > 4]
        assert len(parts) == 24
        samples.append([np.mean(p) for p in parts])
    return np.ptp(samples, axis=0)


@pytest.mark.parametrize(
    "curve",
    [
        lambda x, y: 0.076 * (x - 450) * (y - 630) / 630,
        lambda x, y: 17 * np.cos(x / 155.0) + 0.038 * (x - 450),
    ],
)
def test_levels_both_ends_and_preserves_four_marks(curve):
    paper = _printed(curve)
    expected = paper.copy()
    field = level_map(paper)
    assert field is not None
    assert np.array_equal(expected, paper)
    dx = np.diff(field, axis=1)[:-1]
    dy = np.diff(field, axis=0)[:, :-1]
    assert np.min(dx[:, :, 0] * dy[:, :, 1] - dx[:, :, 1] * dy[:, :, 0]) > 0.4
    leveled = cv2.remap(paper, field, None, cv2.INTER_CUBIC, borderValue=255)
    assert np.median(_line_ranges(leveled)) < 0.4 * np.median(_line_ranges(paper))
    marks = np.zeros_like(paper)
    for y in (0, -14):
        for x in (0, -14):
            marks[y : y + 13 if y else 13, x : x + 13 if x else 13] = 255
    warped = cv2.remap(marks, field, None, cv2.INTER_LINEAR)
    n, _, s, _ = cv2.connectedComponentsWithStats((warped > 128).astype(np.uint8))
    assert n == 5
    assert min(s[1:, 4]) > 110


def test_straight_text_and_art_are_left_alone():
    assert level_map(_printed(lambda x, y: 0)) is None
    art = np.full((1260, 900), 255, np.uint8)
    cv2.circle(art, (450, 600), 240, 0, 3)
    assert level_map(art) is None
    assert caption_slope(cv2.cvtColor(art, cv2.COLOR_GRAY2BGR)) == 0


def test_straightens_a_ruled_grid_without_moving_the_footer():
    page = np.full((800, 1200, 3), 255, np.uint8)
    for y in range(100, 701, 100):
        cv2.line(page, (100, y), (1100, y), (0, 0, 0), 2)
    for x in range(100, 1101, 200):
        cv2.line(page, (x, 100), (x, 700), (0, 0, 0), 2)
    assert table_map(page) is None
    yy, xx = np.indices(page.shape[:2], np.float32)
    curved = cv2.remap(
        page, xx, yy + 6 * np.sin(xx / 230), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    field = table_map(curved)
    assert field is not None
    assert np.array_equal(field[-1, :, 1], yy[-1])
    assert np.array_equal(field[:, 0, 0], xx[:, 0])
    out = cv2.remap(curved, field, None, cv2.INTER_LINEAR)
    for row in range(100, 701, 100):
        region = out[row - 15 : row + 15, 120:1080, 0] < 128
        middle = region.argmax(0)
        assert np.ptp(middle[region.sum(0) < 7]) <= 2


def test_margin_keeps_short_strokes_and_coloured_rules():
    page = np.full((1300, 900, 3), 255, np.uint8)
    page[:, 0:5] = 0
    page[950:1000, 8:12] = 0
    page[:4, 250:800] = (87, 78, 110)
    page[:, -4:] = (140, 50, 45)
    out = _rim(page)
    assert np.array_equal(out[:, 5:], page[:, 5:])
    assert np.all(out[:, :5] == 255)
    frame = _frame(out, center_ink=True)
    assert np.any(frame[:, :, 2] > frame[:, :, 1])
    assert np.any(frame[:, :, 0] > frame[:, :, 2])
