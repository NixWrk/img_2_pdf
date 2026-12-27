"""Book editing through Qt, with durable seam, reading order and original geometry."""

import json
import os
import time
from unittest.mock import patch

import numpy as np
import pytest

from uniscan.application import controller as service
from uniscan.application.controller import ApplicationController
from uniscan.core.processing import PageProcessingRequest


def spread():
    y, x = np.indices((233, 421))
    pixels = np.stack((x, y, x + 3 * y), axis=-1).astype(np.uint8)
    pixels[:, 172:177] = 15
    return pixels


def test_qt_split_recovers_seam_keeps_child_selection_and_renders_in_order(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton
    from uniscan.ui.qt_app import UniScanWindow

    app = QApplication.instance() or QApplication([])
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, text: warnings.append(text))
    pixels = spread()
    cropped = pixels[11:219, 22:403]
    ratio = 0.4
    cut = round(cropped.shape[1] * ratio)
    source_id = None
    children: list[str] = []

    def wait(check):
        deadline = time.monotonic() + 15
        while not check():
            QTest.qWait(10)
            assert time.monotonic() < deadline, warnings

    for phase in ("edit", "split", "verify"):
        controller = ApplicationController(tmp_path)
        if phase == "edit":
            first, source, last = controller.add_images(
                [
                    ("Front", pixels[:40]),
                    ("Spread", pixels),
                    ("Back", pixels[-40:]),
                ]
            )
            source_id = source.entry_id
            controller.select_pages([source_id])
            controller.set_stage_recipe(
                source_id,
                PageProcessingRequest(
                    perspective_points=((22, 11), (402, 11), (402, 218), (22, 218)),
                    manual_rotation_degrees=90,
                ),
            )
        window = UniScanWindow(controller)
        window.show()
        try:
            window.automatic_new.setChecked(False)
            if phase == "verify":
                assert [e.name for e in controller.session.entries] == [
                    "Front",
                    "Spread [L]",
                    "Spread [R]",
                    "Back",
                ]
                assert controller.can_export
                assert controller.selected_ids == children
                continue
            QTest.mouseClick(window.correct_page, Qt.MouseButton.LeftButton)
            index = next(
                i for i in range(window.stages.count()) if window.stages.tabText(i) == "Spread"
            )
            QTest.mouseClick(
                window.stages, Qt.MouseButton.LeftButton, pos=window.stages.tabRect(index).center()
            )
            wait(lambda: window.before.image_size == (cropped.shape[1], cropped.shape[0]))
            if phase == "edit":
                spin = window.split_ratio
                spin.setFocus()
                spin.selectAll()
                QTest.keyClicks(spin, "40")
                QTest.keyClick(spin, Qt.Key.Key_Return)
                assert controller.pending_splits == {source_id: ratio}
                assert not controller.can_export
                continue
            assert window.before.split_ratio == ratio and window.split_ratio.value() == 40
            split = next(
                b
                for b in window.stage_controls.findChildren(QPushButton)
                if b.text() == "Create two pages"
            )
            QTest.mouseClick(split, Qt.MouseButton.LeftButton)
            wait(lambda: not controller.busy and len(controller.session) == 4)
            left, right = controller.session.entries[1:3]
            children = [left.entry_id, right.entry_id]
            assert [e.entry_id for e in controller.session.entries] == [
                first.entry_id,
                *children,
                last.entry_id,
            ]
            assert controller.selected_ids == children
            assert [
                i.data(Qt.ItemDataRole.UserRole) for i in window.pages.selectedItems()
            ] == children
            for entry, expected in ((left, cropped[:, :cut]), (right, cropped[:, cut:])):
                np.testing.assert_array_equal(entry.original_image, expected)
                assert controller.recipe(entry.entry_id).perspective_points is None
            QTest.mouseClick(window.process_selection, Qt.MouseButton.LeftButton)
            wait(lambda: not controller.busy and controller.can_export)
            np.testing.assert_array_equal(left.current_image, np.rot90(cropped[:, :cut], -1))
            np.testing.assert_array_equal(right.current_image, np.rot90(cropped[:, cut:], -1))
        finally:
            window.close()
            window._preview_executor.shutdown(wait=True, cancel_futures=True)
            assert controller.wait_closed(10)
            window.deleteLater()
            app.processEvents()
    assert not warnings


def test_failed_split_restores_unavailable_page_slot_on_reopen(tmp_path):
    pixels = spread()
    controller = ApplicationController(tmp_path)
    first, missing, last = controller.add_images(
        [(name, pixels) for name in ("Front", "Middle", "Back")]
    )
    controller.close()
    assert controller.wait_closed(10)
    manifest = controller.autosave_path
    payload = json.loads(manifest.read_text("utf-8"))
    payload["entries"][1]["detectedContour"] = [[1, 2]]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    controller = ApplicationController(tmp_path)
    try:
        assert controller.session.quarantined_pages[0].position == 2
        controller.set_split_position(first.entry_id, 0.4)
        job = controller.split_page(first.entry_id, 0.4)
        controller._jobs[job].future.result(timeout=10)
        save = service._atomic_json

        def fail_once(*args):
            nonlocal fail
            if fail:
                fail = False
                raise OSError("injected split failure")
            return save(*args)

        fail = True
        with patch.object(service, "_atomic_json", fail_once):
            assert any(e.kind == "error" and e.job_id == job for e in controller.poll())
    finally:
        controller.close()
        assert controller.wait_closed(10)
    controller = ApplicationController(tmp_path)
    try:
        (unavailable,) = controller.session.quarantined_pages
        assert (unavailable.entry_id, unavailable.position) == (missing.entry_id, 2)
        assert [e.entry_id for e in controller.session.entries] == [first.entry_id, last.entry_id]
        assert controller.pending_splits == {first.entry_id: 0.4}
    finally:
        controller.close()
        assert controller.wait_closed(10)
