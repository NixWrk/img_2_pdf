import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from test_qt_app import application as application, make_window as make_window, wait_until
from test_qt_photo_book import choose, review
from uniscan.io.loaders import imwrite_unicode
from uniscan.tools import photo_proofs


def test_dialog_links_selected_drafts_and_single_proof(make_window, monkeypatch, tmp_path):
    window, controller, existing = make_window(1)
    paths = [tmp_path / "z.png", tmp_path / "a.png"]
    photos = [np.full((150, 200, 3), level, np.uint8) for level in (160, 200)]
    for path, pixels in zip(paths, photos, strict=True):
        assert imwrite_unicode(path, pixels)

    def propose(image):
        if image[0, 0, 0] == 160:
            return [image[:, :90], image[:, 90:]], "crowded_edge"
        return [image[10:, 15:]], "single_page"

    monkeypatch.setattr(photo_proofs, "propose", propose)
    dialog = choose(window, monkeypatch, *paths)
    review(dialog)
    dialog.images.setCurrentRow(1)
    dialog.use_drafts.click()
    dialog.proceed.click()
    wait_until(lambda: not controller.busy, window=window)
    old, left, right, single = controller.session.entries
    assert old.entry_id == existing[0]
    assert left.spread_sources == right.spread_sources
    assert left.spread_sources[0].photo_order == (left.entry_id, right.entry_id)
    assert single.spread_sources[0].photo_order == (single.entry_id,)
    for page, pixels in zip((right, single), photos, strict=True):
        restored = controller.restore_spread(page.entry_id)
        np.testing.assert_array_equal(controller.entry(restored).original_image, pixels)
    assert [page.name for page in controller.session.entries[1:]] == ["z.png", "a.png"]


@pytest.mark.parametrize("mode", [1, 2])
def test_placed_keeps_restore_without_camera_binding(make_window, monkeypatch, tmp_path, mode):
    window, controller, _ = make_window(1)
    path = tmp_path / "placed.png"
    assert imwrite_unicode(path, np.full((150, 200, 3), 180, np.uint8))
    dialog = choose(window, monkeypatch, path)
    dialog.mode.setCurrentIndex(mode)
    review(dialog)
    dialog.proceed.click()
    wait_until(lambda: not controller.busy, window=window)
    _, page = controller.session.entries
    assert page.spread_sources[0].photo_order == ()
    assert controller.can_restore_spread(page.entry_id)
