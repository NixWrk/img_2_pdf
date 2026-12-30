"""Preservation checks for the experimental local corrections."""

import cv2
import numpy as np

from uniscan.core.photo_book import _clear_cut, _pen_count
from uniscan.core.photo_level import _blend
from uniscan.core.photo_zones import clear_backing, outside_wedges, strengthen


def test_pencil_and_colour_preserved_while_faint_type_darkens():
    a = np.full((640, 480, 3), 245, np.uint8)
    for y in range(90, 560, 26):
        cv2.putText(a, "faint type", (240, y), cv2.FONT_HERSHEY_SIMPLEX, 0.63, (174, 174, 174), 1)
    cv2.line(a, (20, 30), (250, 54), (205, 205, 205), 1)
    cv2.circle(a, (212, 200), 45, (30, 30, 192), 3)
    cv2.line(a, (0, 600), (479, 600), (110, 78, 87), 2)
    cv2.line(a, (0, 620), (479, 620), (210, 205, 200), 2)
    old = a.copy()
    b = strengthen(a, placed=True)
    colors = np.ptp(a, axis=2) > 6
    assert np.array_equal(old, a)
    assert np.array_equal(b[colors], a[colors])
    assert np.all(b[a == 205] <= 205)
    assert np.mean(b[a == 174]) < 164
    assert np.min(b[100:500, :120]) >= 245


def test_endpaper_grain_is_not_amplified():
    page = np.full((640, 480, 3), 245, np.uint8)
    page[200:258:3, 250:325:3] = 184
    page[214, 245:282] = 155
    out = strengthen(page, placed=True)
    assert np.all(out >= page)
    assert np.array_equal(out[214, 245:282], page[214, 245:282])


def test_repeated_characters_attached_to_a_rim_are_not_a_blank_edge():
    page = np.full((1240, 874, 3), 255, np.uint8)
    for y in range(130, 1130, 24):
        cv2.putText(page, "Printed text", (180, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    body = page.copy()
    page[100:1140, 90:112] = 0
    assert np.array_equal(clear_backing(page), body)
    for y in range(130, 1130, 24):
        page[y : y + 9, 110:131] = 0
    assert np.array_equal(clear_backing(page), page)


def test_corner_patch_must_match_backdrop():
    a = np.full((1200, 820, 3), 255, np.uint8)
    cv2.rectangle(a, (64, 94), (182, 189), (30, 60, 220), -1)
    scene = np.full((600, 900, 3), 140, np.uint8)
    assert np.array_equal(outside_wedges(a, scene), a)


def test_colour_at_cut_blocks_split_even_on_clear_paper():
    h, w = 720, 520
    a = np.full((h, w, 3), 221, np.uint8)
    y, x = np.indices((h, w), np.float32)
    grid = np.stack((x, y), axis=2)
    assert _clear_cut(a, grid, False)
    cv2.circle(a, (w - 32, h // 2), 30, (30, 30, 198), 6)
    assert not _clear_cut(a, grid, False)
    assert _pen_count(a) == 1
    assert _pen_count(strengthen(a, natural=True)) == 1
    assert not _clear_cut(a, grid + 100, True)


def test_local_correction_rejects_featureless_page():
    assert _blend(np.full((720, 520), 255, np.uint8), None) is None
