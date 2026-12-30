"""Photo stage switches are local to one render, including tentative splits."""

import cv2
import numpy as np
import pytest

from uniscan.core import photo_book as book


@pytest.fixture
def spread(monkeypatch):
    # Small enough to take the real draft path. Only stub the boundary detector.
    source = np.full((300, 480, 3), (60, 110, 150), np.uint8)
    source[:, 240:] = (175, 125, 75)
    mask = np.ones((540, 800), np.uint8)
    mat = np.diag([899 / 799, 561 / 539, 1.0])
    monkeypatch.setattr(book, "prepared", lambda im: (im, mask, mat, 400, 0, 15))
    monkeypatch.setattr(book, "trace", lambda p, m, lower=False: np.full(800, 490 if lower else 50))
    monkeypatch.setattr(book, "_raised_leaf", lambda *args: None)
    original = book.leaf_grid
    monkeypatch.setattr(book, "leaf_grid", lambda *args: original(*args, shape=(210, 300)))
    return source


def test_whole_and_explicit_draft_sides(spread):
    before = spread.copy()
    pages, reason = book.propose(spread)
    assert reason == "resolution_or_aspect" and len(pages) == 2
    render = book.render_photo_leaf
    np.testing.assert_array_equal(
        render(spread, leaf=0), book._frame(book.strengthen(spread, natural=True))
    )
    for i, page in enumerate(pages, 1):
        np.testing.assert_array_equal(render(spread, leaf=i), page)
        for waves, tilt in [(True, False), (False, True), (False, False)]:
            raw = render(spread, leaf=i, layout=False, tone_adjust=False, waves=waves, tilt=tilt)
            assert raw.shape == (300, 210, 3)
            np.testing.assert_array_equal(raw[150, 100], spread[150, 120 if i == 1 else 360])
    np.testing.assert_array_equal(before, spread)


def test_single_and_unavailable_side():
    src = np.full((90, 130, 3), 135, np.uint8)
    (page,), _ = book.propose(src)
    np.testing.assert_array_equal(book.render_photo_leaf(src, leaf=0), page)
    raw = book.render_photo_leaf(src, leaf=0, layout=False, tone_adjust=False)
    np.testing.assert_array_equal(raw, src)
    assert not np.shares_memory(raw, src)
    for leaf in (-1, 1, 2, 3):
        with pytest.raises(ValueError):
            book.render_photo_leaf(src, leaf=leaf, layout=False)
    assert book._frame(src).shape == (1748, 2480, 3)


def test_independent_geometry_on_draft(spread, monkeypatch):
    spread[130:135, :] = 0

    def field(gray, gutter, bend=240):
        y, x = np.indices(gray.shape, np.float32)
        u = x / (gray.shape[1] - 1) - 0.5
        return np.stack((x, y + 100 * u + bend * u**2), axis=-1)

    monkeypatch.setattr(book, "draft_map", field)
    monkeypatch.setattr(book, "refine_axes", lambda gray, coords: coords)
    monkeypatch.setattr(book, "tight_fold_map", lambda gray, coords, side: coords)
    monkeypatch.setattr(book, "_recheck", lambda gray, _: field(gray, None, bend=0))

    def heights(waves, tilt):
        page = book.render_photo_leaf(
            spread, leaf=1, waves=waves, tilt=tilt, tone_adjust=False, layout=False
        )
        return page[:, [30, 105, 180], 0].argmin(axis=0)

    flat, bent, tilted = heights(False, False), heights(True, False), heights(False, True)
    assert np.ptp(flat) == 0
    assert abs(bent[0] - bent[2]) <= 1 and bent[1] - bent[0] >= 5
    assert abs(tilted[0] - tilted[2]) > 10 and abs(np.diff(tilted, 2)[0]) <= 2


def test_plate_tilt_without_layout(monkeypatch):
    page = np.full((140, 110, 3), 140, np.uint8)
    monkeypatch.setattr(book, "caption_slope", lambda image: 0.03)
    monkeypatch.setattr(
        book, "propose", lambda src: (book._plates([src, src]), "support_occlusion")
    )
    rotated = book.render_photo_leaf(page, leaf=1, layout=False)
    assert rotated.shape[0] > len(page)
    np.testing.assert_array_equal(
        book.render_photo_leaf(page, leaf=1, tilt=False, layout=False), page
    )


def test_restore_options_after_failure(monkeypatch):
    src = np.zeros((100, 200, 3), np.uint8)

    def fail(source):
        assert book._frame(source).shape == source.shape
        raise RuntimeError("interrupted")

    monkeypatch.setattr(book, "propose", fail)
    with pytest.raises(RuntimeError):
        book.render_photo_leaf(src, leaf=2, layout=False)
    assert book._stages.get() == book._Stages()


def test_real_portrait_deskew_and_tone():
    from uniscan.core.photo_level import _residual_slope

    src = np.full((1260, 900, 3), 195, np.uint8)
    for y in range(150, 1120, 36):
        cv2.putText(src, "Twelve lines of type across this page", (70, y), 0, 1, (30, 30, 30), 2)
    src = cv2.warpAffine(
        src, cv2.getRotationMatrix2D((450, 630), 2.4, 1), (900, 1260), borderValue=(195, 195, 195)
    )
    raw = book.render_photo_leaf(
        src, leaf=0, waves=False, tilt=False, tone_adjust=False, layout=False
    )
    np.testing.assert_array_equal(raw, src)
    corrected = book.render_photo_leaf(src, leaf=0, waves=False, tone_adjust=False, layout=False)
    cleaned = book.render_photo_leaf(src, leaf=0, waves=False, layout=False)
    assert abs(_residual_slope(raw[:, :, 0])) > 0.03
    assert abs(_residual_slope(corrected[:, :, 0])) < 0.005
    assert np.median(corrected) < 205 and np.median(cleaned) > 240
