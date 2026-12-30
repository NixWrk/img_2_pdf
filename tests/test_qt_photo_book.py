"""Offscreen book photography workflow, including the real editor import."""

import os
import threading
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QFileDialog
from test_qt_app import application as application, make_window as make_window, wait_until
from uniscan.io.loaders import imread_unicode, imwrite_unicode
from uniscan.tools import photo_proofs


def choose(window, monkeypatch, *paths):
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(p) for p in paths], ""))
    window.photo_book_action.trigger()
    return window._photo_dialog


def review(dialog):
    dialog.proceed.click()
    wait_until(lambda: dialog._job is None)
    assert dialog.pages, dialog.note.text()


def test_review_drafts_and_append_without_reprocessing(make_window, monkeypatch, tmp_path):
    window, controller, ids = make_window(1)
    window.automatic_new.setChecked(True)
    original = controller.entry(ids[0]).original_image.copy()
    assert window.photo_book_action in window.menuBar().actions()[0].menu().actions()
    inputs = [tmp_path / "книга.png", tmp_path / "a.png"]
    for path, level in zip(inputs, (160, 200), strict=True):
        assert imwrite_unicode(path, np.full((150, 200, 3), level, np.uint8))
    sources = [p.read_bytes() for p in inputs]
    existing = tmp_path / "Book proofs"
    existing.mkdir()
    (existing / "proofs.pdf").write_bytes(b"keep")

    def propose(image):
        if image[0, 0, 0] == 160:
            return [image[:, :90], image[:, 90:]], "crowded_edge"
        return [image], "new_review_code"

    monkeypatch.setattr(photo_proofs, "propose", propose)
    dialog = choose(window, monkeypatch, *inputs)
    review(dialog)
    assert dialog.folder != existing and (existing / "proofs.pdf").read_bytes() == b"keep"
    assert (dialog.folder / "proofs.pdf").read_bytes().startswith(b"%PDF")
    assert [p.name for p in dialog.pages] == ["001-1.png", "002-1.png"]
    assert controller.selected_ids == ids and len(controller.session) == 1
    assert "full frame" in dialog.note.text()
    dialog.images.setCurrentRow(1)
    assert "Draft" in dialog.images.currentItem().text()
    wait_until(lambda: dialog._preview is None)
    before, after = dialog._canvases
    assert before.image_size == (200, 150) and after.image_size == (90, 150)
    dialog.use_drafts.click()
    assert [p.relative_to(dialog.folder).as_posix() for p in dialog.pages] == [
        "drafts/001-1.png",
        "drafts/001-2.png",
        "002-1.png",
    ]
    dialog.images.setCurrentRow(2)
    assert dialog.use_drafts.isChecked()
    dialog.use_drafts.click()
    assert [p.name for p in dialog.pages] == ["001-1.png", "002-1.png"]
    dialog.use_drafts.click()
    dialog.images.setCurrentRow(3)
    assert not dialog.use_drafts.isVisible()
    dialog.images.setCurrentRow(1)
    dialog.use_original.click()
    assert dialog.pages == [inputs[0], dialog.folder / "002-1.png"]
    assert not dialog.use_drafts.isEnabled()
    dialog.images.setCurrentRow(2)
    assert dialog.use_original.isChecked()
    dialog.use_original.click()
    assert dialog.use_drafts.isChecked() and len(dialog.pages) == 3
    dialog.images.setCurrentRow(3)
    assert "new review code" in dialog.note.text()
    expected = [imread_unicode(path) for path in dialog.pages]
    dialog.proceed.click()
    wait_until(lambda: not controller.busy, window=window)
    old, *added = controller.session.entries
    assert old.entry_id == ids[0] and not controller.errors
    np.testing.assert_array_equal(old.current_image, original)
    for page, pixels in zip(added, expected, strict=True):
        assert page.committed_processing is None and page.crop_state == "none"
        np.testing.assert_array_equal(page.current_image, pixels)
    assert window.automatic_new.isChecked() and controller.selected_ids == [added[0].entry_id]
    assert [p.read_bytes() for p in inputs] == sources


@pytest.mark.parametrize("relevel", [False, True])
def test_framed_modes_close_without_adding(make_window, monkeypatch, tmp_path, relevel):
    window, controller, ids = make_window(1)
    path = tmp_path / "placed.png"
    assert imwrite_unicode(path, np.full((150, 200, 3), 180, np.uint8))
    calls = []
    generate = photo_proofs.photo_proofs

    def record(*args, **kwargs):
        calls.append((kwargs.get("placed"), kwargs.get("relevel", False)))
        return generate(*args, **kwargs)

    monkeypatch.setattr(photo_proofs, "photo_proofs", record)
    dialog = choose(window, monkeypatch, path)
    dialog.mode.setCurrentIndex(2 if relevel else 1)
    review(dialog)
    assert calls == [(True, relevel)] and "Already framed" in dialog.note.text()
    dialog.cancel.click()
    assert window.photo_book_action.isEnabled()
    assert controller.selected_ids == ids and len(controller.session) == 1


def test_cancel_before_pdf(make_window, monkeypatch, tmp_path):
    window, controller, ids = make_window(1)
    path = tmp_path / "camera.png"
    assert imwrite_unicode(path, np.full((150, 200, 3), 185, np.uint8))
    release = threading.Event()
    owner = threading.get_ident()

    def slow(image):
        assert threading.get_ident() != owner
        assert release.wait(5)
        return [image], "single_page"

    monkeypatch.setattr(photo_proofs, "propose", slow)
    dialog = choose(window, monkeypatch, path)
    destination = Path(dialog.location.text())
    dialog.proceed.click()
    try:
        wait_until(lambda: "1 of 1" in dialog.note.text())
        dialog.cancel.click()
        assert not dialog.cancel.isEnabled()
    finally:
        release.set()
    wait_until(lambda: window._photo_dialog is None)
    assert not destination.exists() and path.is_file()
    assert controller.selected_ids == ids and len(controller.session) == 1


def test_existing_destination_rejected(make_window, monkeypatch, tmp_path):
    window, controller, ids = make_window(1)
    path = tmp_path / "page.png"
    assert imwrite_unicode(path, np.full((100, 120, 3), 220, np.uint8))
    dialog = choose(window, monkeypatch, path)
    folder = Path(dialog.location.text())
    folder.mkdir()
    (folder / "review.json").write_bytes(b"keep")
    dialog.proceed.click()
    wait_until(lambda: dialog._job is None)
    assert "new folder" in dialog.note.text() and dialog.proceed.isEnabled()
    assert (folder / "review.json").read_bytes() == b"keep"
    dialog.reject()
    assert not choose(window, monkeypatch)
    assert controller.selected_ids == ids and len(controller.session) == 1
