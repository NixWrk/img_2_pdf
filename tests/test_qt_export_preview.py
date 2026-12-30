"""Direct pre-export review without a camera or file picker."""

import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QDialog, QListWidget
from test_qt_app import (
    application as application,
    finish_processing,
    make_window as make_window,
    wait_until,
)
from test_review_ui import button
from uniscan.ui.qt_canvas import ImageCanvas
from uniscan.ui.qt_review import quality_warnings, _match_detail_points


def test_review_tracks_ink_after_adding_large_white_margins():
    page = np.random.default_rng(42).integers(0, 256, (380, 420, 3), dtype=np.uint8)
    placed = np.full((740, 600, 3), 255, np.uint8)
    placed[180:560, 90:510] = page
    (source,) = _match_detail_points(placed, page, [(0.5, 540 / 740)])
    np.testing.assert_allclose(source, [0.5, 360 / 380], atol=0.02)


def test_preview_tracks_page_and_opens_correction(make_window, monkeypatch):
    window, controller, ids = make_window(2)
    for identity, reason in zip(
        ids, ("orientation_uncertain", "large_dark_border_region"), strict=True
    ):
        page = controller.entry(identity)
        page.needs_review = True
        page.review_reasons = (reason,)
    pixels = np.full((600, 800, 3), 255, np.uint8)
    pixels[-120:, -160:] = 0
    page.current_image = pixels
    page.needs_review = True
    page.review_reasons = ("large_dark_border_region",)
    window._refresh_document()

    def inspect(dialog):
        dialog.show()
        pages = dialog.findChild(QListWidget)
        pages.setCurrentRow(0)
        before, after = dialog.findChildren(ImageCanvas)
        wait_until(lambda: after.image_size != (0, 0), window=window)
        assert after.view_state()["fitted"]
        pages.setCurrentRow(1)
        wait_until(lambda: after.image_size == (800, 600), window=window)
        np.testing.assert_array_equal(before._source, page.original_image)
        np.testing.assert_array_equal(after._source, page.current_image)
        assert not after.view_state()["fitted"]
        assert after.normalized_to_widget((0.9, 0.9)).x() <= after.width()
        button(dialog, "Full page").click()
        assert after.view_state()["fitted"]
        button(dialog, "Next detail").click()
        assert not before.view_state()["fitted"]
        button(dialog, "Compare and edit").click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", inspect)
    window.export_images()
    assert window.active_stage == "boundary" and controller.selected_ids == ids[1:]


def test_keep_original_reprocesses_only_flagged_page(make_window, monkeypatch):
    window, controller, ids = make_window(2)
    page = controller.entry(ids[1])
    source = page.original_image
    page.current_image = 255 - source
    page.needs_review = True
    page.review_reasons = ("protected_content",)
    window._refresh_document()

    def keep(dialog):
        button(dialog, "Keep original").click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", keep)
    window.export_pdf()
    finish_processing(window, controller)
    np.testing.assert_array_equal(controller.entry(ids[1]).current_image, source)
    assert not quality_warnings(controller.session)
