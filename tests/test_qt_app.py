"""Offscreen workspace integration with durable, real controller/worker results.

Only physical camera discovery is substituted. Recipes, page IDs, persistence,
preview rendering and processing run through the production application/core.
"""

import os
import sys
import time
from dataclasses import replace
from functools import partial

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QPushButton,
)

from uniscan.application.camera_capture import CameraCapture
from uniscan.application.controller import ApplicationController
from uniscan.core.cleanup import DESPECKLE_CONSERVATIVE, DESPECKLE_NORMAL
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import process_document_page
from uniscan.io.loaders import imwrite_unicode
from uniscan.ui import qt_app, qt_capture
from uniscan.ui.qt_app import UniScanWindow


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def wait_until(predicate, *, window=None, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if window is not None:
            window._poll()
        if predicate():
            return
        QTest.qWait(5)
    pytest.fail("Timed out waiting for the real Qt/controller worker result")


@pytest.fixture
def make_window(application, tmp_path_factory, monkeypatch):
    # Nested atomic preview names can exceed Windows MAX_PATH when pytest uses
    # the full test name as a directory. Keep the real durable store path short.
    state_root = tmp_path_factory.mktemp("qt")
    # Keep the real camera executor/lifecycle, but never enumerate local hardware.
    monkeypatch.setattr(
        qt_capture,
        "CameraCapture",
        partial(CameraCapture, device_names=lambda: [], device_probe=lambda **_kwargs: []),
    )
    warnings, slot_errors, owned = [], [], []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda _parent, title, message, *_args: warnings.append((title, message)),
    )
    # Qt routes slot exceptions through sys.excepthook instead of pytest's stack.
    monkeypatch.setattr(
        sys, "excepthook", lambda kind, value, _traceback: slot_errors.append((kind, str(value)))
    )

    def create(count=3, *, custom_middle=False):
        controller = ApplicationController(state_root / f"s{len(owned)}")
        owned.append((controller, None))
        source = np.full((201, 301, 3), 235, dtype=np.uint8)
        source[40:45, 40:260] = (20, 60, 100)
        source[100:105, 40:260] = (50, 70, 90)
        entries = controller.add_images([(f"page-{i}.png", source) for i in range(count)])
        for i, entry in enumerate(entries):
            entry.crop_state = "none" if i == 1 else "applied"
            entry.needs_review = i == 1
        controller.save()
        if custom_middle:
            identity = entries[1].entry_id
            controller.set_stage_recipe(
                identity,
                replace(
                    controller.recipe(identity), deskew_method="manual", deskew_angle_degrees=2
                ),
            )
            controller.process_pages([identity])

            def committed():
                controller.poll()
                return not controller.busy

            wait_until(committed)
            assert not controller.errors
            assert not controller.drafts
        window = UniScanWindow(controller)
        owned[-1] = (controller, window)
        window.automatic_new.setChecked(False)
        window.show()
        QApplication.processEvents()
        window._poll()
        return window, controller, [entry.entry_id for entry in entries]

    yield create

    # A failed assertion can leave a batch awaiting retry. Record the real
    # close prompt, then let offscreen cleanup finish without a modal dialog.
    def discard_on_close(parent, title, *_args):
        warnings.append((title, parent.capture.status_label.text()))
        return QMessageBox.StandardButton.Discard

    monkeypatch.setattr(QMessageBox, "question", discard_on_close)
    for controller, window in reversed(owned):
        if window is not None:
            # Individual tests explicitly exercise edit flushing. Do not launch
            # additional untested operations simply to tear down their window.
            window._edit_timer.stop()
            window.close()
            window._preview_executor.shutdown(wait=True, cancel_futures=True)
            window.capture.service.shutdown(timeout=2)
            window.capture._detector_executor.shutdown(wait=True)
            window.deleteLater()
        else:
            controller.close()
    QApplication.processEvents()
    assert not warnings, f"Unexpected application error dialogs: {warnings}"
    assert not slot_errors, f"Exceptions escaped Qt slots: {slot_errors}"


def select_page(window, identity):
    for row in range(window.pages.count()):
        item = window.pages.item(row)
        if item.data(Qt.ItemDataRole.UserRole) == identity:
            window.pages.scrollToItem(item)
            QTest.mouseClick(
                window.pages.viewport(),
                Qt.MouseButton.LeftButton,
                pos=window.pages.visualItemRect(item).center(),
            )
            assert window.controller.selected_ids == [identity]
            return
    pytest.fail(f"Page ID {identity} is absent from the visible page rail")


def select_stage(window, title, *, preview=False):
    for index in range(window.stages.count()):
        if window.stages.tabText(index) == title:
            QTest.mouseClick(
                window.stages, Qt.MouseButton.LeftButton, pos=window.stages.tabRect(index).center()
            )
            assert window.stage_title.text() == title
            if preview:
                wait_until(lambda: window.before.image_size == (301, 201), window=window)
            return
    pytest.fail(f"Stage {title} is absent from the workflow")


def form_field(form, label):
    for row in range(form.rowCount()):
        item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
        if item is not None and isinstance(item.widget(), QLabel) and item.widget().text() == label:
            return form.itemAt(row, QFormLayout.ItemRole.FieldRole).widget()
    pytest.fail(f"Missing inspector control: {label}")


def form_button(form, text):
    for row in range(form.rowCount()):
        for role in (QFormLayout.ItemRole.FieldRole, QFormLayout.ItemRole.SpanningRole):
            item = form.itemAt(row, role)
            if item is not None and isinstance(item.widget(), QPushButton):
                if item.widget().text() == text:
                    return item.widget()
    pytest.fail(f"Missing inspector action: {text}")


def finish_processing(window, controller):
    wait_until(lambda: not controller.busy and not controller.drafts, window=window)
    assert not controller.errors
    window._poll()


def drag(canvas, start, end):
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)


def test_empty_workspace_constructs_without_acquiring_hardware(make_window):
    window, controller, ids = make_window(0)
    assert ids == []
    assert window.windowTitle() == "UniScan"
    assert window.tabs.count() == 2
    assert [window.view_mode.itemText(i) for i in range(window.view_mode.count())] == [
        "Stage output",
        "Stage input",
        "Compare",
    ]
    assert window.center_stack.currentIndex() == 0
    assert window.pages.count() == 0
    assert window.stages.count() == 9
    assert not window.stage_controls.isEnabled()
    assert not window.auto_button.isEnabled()
    assert not window.export_action.isEnabled()
    assert not window.export_images_action.isEnabled()
    assert not controller.can_export
    assert controller.autosave_path.exists()
    assert not window.capture.service.snapshot().active


def test_automatic_processing_follows_each_import_job_not_the_latest_checkbox(
    make_window, monkeypatch
):
    window, controller, _ = make_window(0)
    window._poll_timer.stop()
    pixels = np.full((81, 103, 3), 202, np.uint8)
    paths = [controller.state_dir / f"photo-{index}.png" for index in range(3)]
    for path in paths:
        assert imwrite_unicode(path, pixels)

    window.automatic_new.setChecked(True)
    window._import_paths(paths[:2])
    monkeypatch.setattr(window.capture, "_capture", lambda *_args: None)
    window.capture.capture_burst_button.clicked.emit()
    window.automatic_new.setChecked(False)
    window.capture._deliver_pages([("Burst A", pixels), ("Burst B", pixels)])
    burst_job = window.capture._delivery_job
    assert burst_job in window._automatic_imports, window.capture.status_label.text()
    window._import_paths(paths[2:])
    window._add_new_images([("Pasted", pixels)])

    def published_and_processed():
        # Import failures belong to the capture acknowledgement, not page errors.
        if burst_job in controller.job_ids:
            return False
        assert not window.capture.has_pending_delivery, window.capture.status_label.text()
        return not controller.busy

    wait_until(published_and_processed, window=window, timeout=40)
    assert not controller.errors and not controller.drafts
    entries = {page.name: page for page in controller.session.entries}
    for name in ("photo-0.png", "photo-1.png", "Burst A", "Burst B"):
        assert entries[name].committed_processing is not None
    for name in ("photo-2.png", "Pasted"):
        assert entries[name].committed_processing is None

    window._import_paths([paths[2]])
    window.automatic_new.setChecked(True)
    finish_processing(window, controller)
    assert len(controller.session.entries) == 7
    assert controller.session.entries[-1].committed_processing is None
    assert not window._automatic_imports


def test_result_compare_reads_original_and_published_pixels_or_renders_one_draft(
    make_window, monkeypatch
):
    window, controller, (identity,) = make_window(1)
    page = controller.entry(identity)
    original = page.original_image.copy()
    request = replace(
        controller.recipe(identity),
        perspective_points=((20, 20), (279, 20), (279, 175), (20, 175)),
        manual_rotation_degrees=90,
    )
    controller.set_stage_recipe(identity, request)
    controller.process_pages([identity])
    finish_processing(window, controller)
    wait_until(lambda: not window.preview_note.text(), window=window)
    assert original.shape != page.current_image.shape

    calls = []

    def trace(source, recipe):
        calls.append(recipe.postprocess_name)
        return process_document_page(source, recipe)

    monkeypatch.setattr(qt_app, "process_document_page", trace)
    assert window.compare.isVisible()
    window.compare.click()
    wait_until(lambda: not window.preview_note.text(), window=window)
    assert window.view_mode.currentText() == "Compare"
    assert window.before_caption.text() == "Original"
    assert window.after_caption.text() == "Result"
    assert window.before.isVisible() and window.after.isVisible()
    assert window.before.mode == "view"
    np.testing.assert_allclose(
        window.before.corners, np.asarray(request.perspective_points) / (300, 200)
    )
    np.testing.assert_array_equal(window.before._source, original)
    np.testing.assert_array_equal(window.after._source, page.current_image)
    assert calls == []

    draft = replace(request, postprocess_name="Grayscale", page_layout="a4", page_dpi=72)
    controller.set_stage_recipe(identity, draft)
    window._poll()
    wait_until(lambda: not window.preview_note.text(), window=window)
    expected = process_document_page(original, draft).image
    if expected.ndim == 2:
        expected = np.repeat(expected[:, :, None], 3, axis=2)
    assert window.after_caption.text() == "Draft result"
    np.testing.assert_array_equal(window.before._source, original)
    np.testing.assert_array_equal(window.after._source, expected)
    assert calls == ["Grayscale"]
    window.view_mode.setCurrentText("Stage input")
    wait_until(lambda: not window.preview_note.text(), window=window)
    assert window.after.isHidden()
    np.testing.assert_array_equal(window.before._source, original)
    assert calls == ["Grayscale"]


@pytest.mark.parametrize(
    "label,key", [("Light", DESPECKLE_CONSERVATIVE), ("Medium", DESPECKLE_NORMAL)]
)
def test_cleanup_despeckle_round_trips_core_strength_and_allows_export(make_window, label, key):
    window, controller, (identity,) = make_window(1)
    window.correct_page.click()
    select_stage(window, "Cleanup")
    window.advanced_toggle.click()
    form_field(window.stage_advanced_form, "Despeckle").setCurrentText(label)
    finish_processing(window, controller)
    assert controller.recipe(identity).preprocess_settings.despeckle_strength == key
    assert controller.can_export
    select_stage(window, "Result")
    select_stage(window, "Cleanup")
    assert form_field(window.stage_advanced_form, "Despeckle").currentText() == label


@pytest.mark.parametrize(
    "label,key", [("Light", DESPECKLE_CONSERVATIVE), ("Medium", DESPECKLE_NORMAL)]
)
def test_legacy_despeckle_draft_previews_and_retries_without_editing_on_open(
    make_window, label, key
):
    window, controller, (identity,) = make_window(1)
    settings = PreprocessSettings(contrast=1.3, despeckle_strength=label.lower())
    controller.set_stage_recipe(
        identity, replace(controller.recipe(identity), preprocess_settings=settings)
    )
    window._activate_document(controller.retry_recovery)
    loaded = controller.recipe(identity)
    wait_until(lambda: not window.preview_note.text(), window=window)
    window.correct_page.click()
    select_stage(window, "Cleanup")
    window.advanced_toggle.click()
    assert form_field(window.stage_advanced_form, "Despeckle").currentText() == label
    assert controller.recipe(identity) == loaded
    assert not controller.busy and not controller.can_export
    window.retry.click()
    finish_processing(window, controller)
    assert controller.recipe(identity).preprocess_settings == replace(
        settings, despeckle_strength=key
    )
    assert controller.can_export


@pytest.mark.parametrize(
    "title,fields,actions,advanced",
    [
        ("Boundaries", (), ("Keep full source",), ()),
        ("Spread", ("Split position (%)",), ("Create two pages",), ()),
        ("Orientation", ("Orientation",), ("Rotate left", "Rotate right"), ()),
        ("Page waves", ("Method",), (), ()),
        ("Deskew", ("Angle (degrees)",), (), ("Method",)),
        (
            "Lighting",
            ("Correction strength",),
            ("Protect an area", "Clear protected area"),
            ("Method",),
        ),
        (
            "Cleanup",
            ("Output", "Contrast", "Brightness", "Denoise"),
            (),
            ("Binarization", "Despeckle"),
        ),
        (
            "Layout",
            ("Paper", "Margins (mm)", "Output DPI"),
            (),
            ("Horizontal position", "Vertical position"),
        ),
        ("Result", (), ("Process selected pages", "Replace from file", "Retake with camera"), ()),
    ],
)
def test_every_stage_has_usable_controls_and_explicit_scope(
    make_window, title, fields, actions, advanced
):
    window, controller, ids = make_window(1)
    select_page(window, ids[0])
    select_stage(window, title)
    assert window.stage_controls.isEnabled()
    assert window.auto_button.isEnabled() == (title not in {"Spread", "Result"})
    assert window.off_button.isEnabled() == (title not in {"Spread", "Result"})
    assert "current page" in window.scope.text().lower()
    for label in fields:
        field = form_field(window.stage_form, label)
        assert isinstance(field, (QComboBox, QDoubleSpinBox))
        assert field.isEnabled()
        if isinstance(field, QComboBox):
            assert field.count() >= 2
        else:
            assert field.minimum() < field.maximum()
    for text in actions:
        assert form_button(window.stage_form, text).isEnabled()
    assert window.advanced.isHidden()
    QTest.mouseClick(window.advanced_toggle, Qt.MouseButton.LeftButton)
    assert not window.advanced.isHidden()
    for label in advanced:
        field = form_field(window.stage_advanced_form, label)
        assert isinstance(field, QComboBox)
        assert field.count() >= 2
        assert field.isEnabled()
    assert [window.batch_scope.itemText(i) for i in range(window.batch_scope.count())] == [
        "Selected pages",
        "All pages",
    ]
    # Opening stages/disclosures must not itself rewrite a page recipe.
    assert controller.drafts == {}
    assert not controller.busy


@pytest.mark.parametrize("page_filter", ["Needs review", "Custom settings"])
def test_filtered_row_zero_keeps_document_page_id_and_commits_to_that_page(
    make_window, page_filter
):
    window, controller, ids = make_window(custom_middle=True)
    select_page(window, ids[1])
    window.filter.setCurrentText(page_filter)
    assert window.pages.count() == 1
    assert window.pages.item(0).data(Qt.ItemDataRole.UserRole) == ids[1]
    assert controller.selected_ids == [ids[1]]
    assert window.workspace.index_for_id(ids[1]) == 1
    assert "Page 2" in window.page_title.text()
    select_stage(window, "Deskew")
    form_field(window.stage_form, "Angle (degrees)").setValue(4.5)
    assert set(controller.drafts) == {ids[1]}
    window._flush_edits()
    finish_processing(window, controller)
    assert controller.recipe(ids[1]).deskew_angle_degrees == 4.5
    assert controller.entry(ids[0]).committed_processing is None
    assert controller.entry(ids[2]).committed_processing is None
    window.filter.setCurrentText("All pages")
    assert window.pages.count() == 3
    assert controller.selected_ids == [ids[1]]
    assert [item.data(Qt.ItemDataRole.UserRole) for item in window.pages.selectedItems()] == [
        ids[1]
    ]


def test_pending_edit_is_flushed_to_old_page_before_selection_changes(make_window):
    window, controller, ids = make_window(2)
    select_page(window, ids[0])
    select_stage(window, "Deskew")
    form_field(window.stage_form, "Angle (degrees)").setValue(3.5)
    assert window._edit_timer.isActive()
    assert not controller.busy
    assert set(controller.drafts) == {ids[0]}
    select_page(window, ids[1])
    # Selection happens before the 350ms debounce and must submit the old ID.
    assert not window._edit_timer.isActive()
    assert controller.busy
    assert controller.selected_ids == [ids[1]]
    finish_processing(window, controller)
    assert controller.recipe(ids[0]).deskew_angle_degrees == 3.5
    assert controller.entry(ids[1]).committed_processing is None
    assert controller.recipe(ids[1]).deskew_angle_degrees is None
    # Durable replay checks that a transient widget draft was actually published.
    state_dir = controller.state_dir
    window.close()
    with_controller = ApplicationController(state_dir)
    try:
        assert with_controller.recipe(ids[0]).deskew_angle_degrees == 3.5
        assert with_controller.entry(ids[1]).committed_processing is None
        assert not with_controller.drafts
    finally:
        with_controller.close()


def test_filter_hiding_edited_page_flushes_its_recipe_before_selecting_visible_page(make_window):
    window, controller, ids = make_window(2)
    select_page(window, ids[0])
    select_stage(window, "Deskew")
    form_field(window.stage_form, "Angle (degrees)").setValue(3.5)
    assert window._edit_timer.isActive()
    window.filter.setCurrentText("Needs review")
    assert controller.selected_ids == [ids[1]]
    assert not window._edit_timer.isActive()
    assert controller.busy, "Filtering hid the edited page without submitting its pending recipe"
    finish_processing(window, controller)
    assert controller.recipe(ids[0]).deskew_angle_degrees == 3.5
    assert controller.entry(ids[0]).committed_processing is not None
    assert controller.entry(ids[1]).committed_processing is None


def test_switching_stage_flushes_edit_without_reinterpreting_its_recipe(make_window):
    window, controller, ids = make_window(1)
    select_stage(window, "Deskew")
    form_field(window.stage_form, "Angle (degrees)").setValue(-2.5)
    select_stage(window, "Result")
    assert not window._edit_timer.isActive()
    assert controller.busy
    finish_processing(window, controller)
    assert controller.recipe(ids[0]).deskew_method == "manual"
    assert controller.recipe(ids[0]).deskew_angle_degrees == -2.5


@pytest.mark.parametrize("zoom", [0.8, 1.2])
def test_corner_release_converts_normalized_source_coordinates_to_core_pixels(make_window, zoom):
    window, controller, ids = make_window(1)
    select_stage(window, "Boundaries", preview=True)
    canvas = window.before
    assert canvas.mode == "corners"
    canvas.set_zoom(zoom)
    emitted = QSignalSpy(canvas.cornersChanged)
    start = canvas.normalized_to_widget((0, 0)).toPoint()
    end = canvas.normalized_to_widget((0.12, 0.16)).toPoint()
    drag(canvas, start, end)
    assert emitted.count() == 1
    normalized = emitted.at(0)[0]
    pixels = controller.recipe(ids[0]).perspective_points
    np.testing.assert_allclose(pixels, np.asarray(normalized) * (300, 200), atol=1e-6)
    np.testing.assert_allclose(pixels[0], (36, 32), atol=1)
    assert set(controller.drafts) == {ids[0]}
    assert controller.entry(ids[0]).committed_processing is None
    window._flush_edits()
    finish_processing(window, controller)
    np.testing.assert_allclose(controller.recipe(ids[0]).perspective_points, pixels)
    assert controller.entry(ids[0]).crop_state == "applied"


def test_detect_guides_exposes_both_axes_and_preserves_a_manual_edit(make_window):
    import cv2

    window, controller, ids = make_window(1)
    select_stage(window, "Page waves", preview=True)
    a = np.full((900, 700, 3), 255, np.uint8)
    for x in (100, 350, 600):
        cv2.line(a, (x, 20), (x, 880), (0, 0, 0), 2)
    for y in (95, 450, 805):
        cv2.line(a, (20, y), (680, y), (0, 0, 0), 2)
    y, x = np.indices(a.shape[:2], dtype=np.float32)
    wave = cv2.remap(
        a,
        x + 17 * np.sin(y / 280),
        y - 14 * np.sin(x / 220),
        cv2.INTER_LINEAR,
        borderValue=(255, 255, 255),
    )
    window.before.set_image(wave)
    window._detect_guides()
    model = controller.recipe(ids[0]).dewarp_model
    assert model.control_curves and model.column_curves
    assert window.wave_axis.currentText() == "Columns"
    assert window.before.curves == model.column_curves
    window.wave_axis.setCurrentIndex(0)
    assert window.before.curves == model.control_curves
    window._reset_guides()
    assert controller.recipe(ids[0]).dewarp_model.column_curves == model.column_curves


@pytest.mark.parametrize("method", ["auto", "uvdoc"])
def test_guide_edits_keep_selected_base(make_window, method):
    from uniscan.core.dewarp import DewarpModel

    window, controller, ids = make_window(1)
    select_stage(window, "Page waves", preview=True)
    window.wave_method.setCurrentIndex(window.wave_method.findData(method))
    model = DewarpModel(
        method="textline", control_points=((0, 0), (0.5, 0.02), (1, 0)), source="user"
    )
    window._save_guides(model)
    assert controller.recipe(ids[0]).dewarp_method == method
    assert controller.recipe(ids[0]).dewarp_model == model
    window._save_guides(None)
    assert controller.recipe(ids[0]).dewarp_method == method
    assert controller.recipe(ids[0]).dewarp_model is None


def test_column_drag_keeps_rows_and_can_be_reset_independently(make_window):
    window, controller, ids = make_window(1)
    select_stage(window, "Page waves", preview=True)
    canvas = window.before
    center = canvas.normalized_to_widget((0.5, 0.5)).toPoint()
    drag(canvas, center, center + QPoint(0, 10))
    rows = controller.recipe(ids[0]).dewarp_model.control_curves
    window.wave_axis.setCurrentIndex(1)
    drag(canvas, center, center + QPoint(11, 0))
    model = controller.recipe(ids[0]).dewarp_model
    assert model.control_curves == rows
    assert model.column_curves[1][1][2][1] > 0
    window._flush_edits()
    finish_processing(window, controller)
    assert controller.recipe(ids[0]).dewarp_model == model
    window._reset_guides()
    restored = controller.recipe(ids[0]).dewarp_model
    assert restored.control_curves == rows and restored.column_curves is None


def test_canvas_waves_dictionary_round_trips_through_real_recipe_and_worker(make_window):
    window, controller, ids = make_window(1)
    select_stage(window, "Page waves", preview=True)
    canvas = window.before
    assert canvas.mode == "waves"
    emitted = QSignalSpy(canvas.curvesChanged)
    start = canvas.normalized_to_widget((0.5, 0.5)).toPoint()
    drag(canvas, start, start + QPoint(0, 10))
    assert emitted.count() == 1
    payload = emitted.at(0)[0]
    assert isinstance(payload, dict)
    assert len(payload["control_curves"]) == 3
    model = controller.recipe(ids[0]).dewarp_model
    assert model.method == "textline"
    assert model.source == "user"
    assert model.control_curves == payload["control_curves"]
    assert model.control_points == payload["control_points"]
    assert model.control_points[2][1] > 0
    window._flush_edits()
    finish_processing(window, controller)
    assert controller.recipe(ids[0]).dewarp_model == model
    wait_until(lambda: window.before.image_size == (301, 201), window=window)
    assert window.before.dewarp_model == model
    method = form_field(window.stage_form, "Method")
    method.setCurrentIndex(method.findData("auto"))
    assert controller.recipe(ids[0]).dewarp_method == "auto"
    assert controller.recipe(ids[0]).dewarp_model is None


def test_export_is_disabled_for_draft_and_reenabled_only_after_real_commit(make_window, tmp_path):
    window, controller, ids = make_window(1)
    assert controller.can_export
    assert window.export_action.isEnabled()
    assert window.export_images_action.isEnabled()
    select_stage(window, "Deskew")
    form_field(window.stage_form, "Angle (degrees)").setValue(2.5)
    assert set(controller.drafts) == {ids[0]}
    assert window._edit_timer.isActive()
    window._poll()
    assert not controller.can_export
    assert not window.export_action.isEnabled()
    assert not window.export_images_action.isEnabled()
    destination = tmp_path / "draft.pdf"
    with pytest.raises(ValueError, match="pending/failed/busy"):
        controller.export_pdf(destination)
    assert not destination.exists()
    window._flush_edits()
    assert controller.busy
    window._poll()
    if controller.busy:
        assert not window.export_action.isEnabled()
        assert not window.export_images_action.isEnabled()
    finish_processing(window, controller)
    assert controller.can_export
    assert window.export_action.isEnabled()
    assert window.export_images_action.isEnabled()


def test_discard_pending_edit_cancels_debounce_and_restores_committed_recipe(make_window):
    window, controller, ids = make_window(custom_middle=True)
    select_page(window, ids[1])
    select_stage(window, "Deskew")
    baseline = controller.recipe(ids[1])
    form_field(window.stage_form, "Angle (degrees)").setValue(7)
    assert window._edit_timer.isActive()
    assert not window.discard.isHidden()
    QTest.mouseClick(window.discard, Qt.MouseButton.LeftButton)
    window._poll()
    assert not window._edit_timer.isActive()
    assert not controller.busy
    assert controller.drafts == {}
    assert controller.recipe(ids[1]) == baseline
    assert form_field(window.stage_form, "Angle (degrees)").value() == 2
    assert window.export_action.isEnabled()
    assert window.export_images_action.isEnabled()


def test_spread_ratio_survives_page_switch_and_explicit_discard_resets_control_and_seam(
    make_window,
):
    window, controller, ids = make_window(2)
    originals = [controller.entry(identity).original_image.copy() for identity in ids]
    select_page(window, ids[0])
    select_stage(window, "Spread", preview=True)
    assert window.before.isVisible()
    assert window.before.split_ratio == 0.5
    form_field(window.stage_form, "Split position (%)").setValue(62.5)
    window._poll()
    wait_until(lambda: window.before.split_ratio == 0.625, window=window)
    assert controller.pending_splits == {ids[0]: 0.625}
    assert not window.discard.isHidden()
    assert not window.export_action.isEnabled()
    assert not window._edit_timer.isActive()
    assert not controller.busy

    select_page(window, ids[1])
    wait_until(lambda: window.before.split_ratio == 0.5, window=window)
    assert form_field(window.stage_form, "Split position (%)").value() == 50
    assert window.discard.isHidden()
    assert controller.pending_splits == {ids[0]: 0.625}
    assert not controller.busy

    select_page(window, ids[0])
    wait_until(lambda: window.before.split_ratio == 0.625, window=window)
    assert form_field(window.stage_form, "Split position (%)").value() == 62.5
    assert not window.discard.isHidden()
    QTest.mouseClick(window.discard, Qt.MouseButton.LeftButton)
    window._poll()
    wait_until(lambda: window.before.split_ratio == 0.5, window=window)
    assert controller.pending_splits == {}
    assert form_field(window.stage_form, "Split position (%)").value() == 50
    assert window.discard.isHidden()
    assert window.export_action.isEnabled()
    assert window.export_images_action.isEnabled()

    # Discard must survive another inspector rebuild; moving the display seam
    # itself must neither split pages nor publish any processed pixels.
    select_page(window, ids[1])
    select_page(window, ids[0])
    wait_until(lambda: window.before.split_ratio == 0.5, window=window)
    assert form_field(window.stage_form, "Split position (%)").value() == 50
    assert controller.pending_splits == {}
    assert controller.drafts == {}
    assert not controller.busy
    assert len(controller.session) == 2
    for identity, source in zip(ids, originals):
        entry = controller.entry(identity)
        assert entry.committed_processing is None
        np.testing.assert_array_equal(entry.original_image, source)
        np.testing.assert_array_equal(entry.current_image, source)


def test_preview_refresh_keeps_zoom_and_page_switch_restores_view(make_window):
    def source_center(state):
        # A status row can resize the viewport by a few logical pixels.
        # The same image point must remain centred at the same zoom.
        return tuple(
            (extent / 2 - offset) / state["scale"]
            for extent, offset in zip(state["viewport_size"], state["origin"], strict=True)
        )

    window, controller, ids = make_window(2)
    select_page(window, ids[0])
    select_stage(window, "Boundaries", preview=True)
    wait_until(lambda: not window.preview_note.text(), window=window)
    window.before.set_zoom(2, QPointF(90, 80))
    saved = window.before.view_state()
    window._change(perspective_points=((10, 10), (290, 10), (290, 190), (10, 190)))
    assert window.before.image_size == (301, 201)
    assert window.before.zoom_factor == 2
    finish_processing(window, controller)
    wait_until(lambda: not window.preview_note.text(), window=window)
    assert window.before.zoom_factor == 2
    assert source_center(window.before.view_state()) == pytest.approx(source_center(saved))
    select_page(window, ids[1])
    wait_until(lambda: not window.preview_note.text(), window=window)
    select_page(window, ids[0])
    wait_until(lambda: not window.preview_note.text(), window=window)
    assert window.before.zoom_factor == 2
    assert source_center(window.before.view_state()) == pytest.approx(source_center(saved))


def test_multiselect_process_and_explicit_batch_source(make_window, monkeypatch):
    window, controller, ids = make_window(3, custom_middle=True)
    select_page(window, ids[0])
    select_stage(window, "Deskew")
    second = window.pages.item(1)
    QTest.mouseClick(
        window.pages.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        pos=window.pages.visualItemRect(second).center(),
    )
    assert set(window._selected_ids) == set(ids[:2])
    assert not window.stage_controls.isEnabled()
    assert window.batch_process.isEnabled()
    source_revision = controller.entry(ids[1]).revision
    window.batch_source.setCurrentIndex(window.batch_source.findData(ids[1]))
    assert "from page 2 to 1 page" in window.batch_summary.text()
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    QTest.mouseClick(window.batch_copy, Qt.MouseButton.LeftButton)
    finish_processing(window, controller)
    assert controller.recipe(ids[0]).deskew_angle_degrees == 2
    assert controller.recipe(ids[0]).deskew_method == "manual"
    assert controller.entry(ids[1]).revision == source_revision
    assert controller.entry(ids[2]).committed_processing is None
    QTest.mouseClick(window.batch_process, Qt.MouseButton.LeftButton)
    finish_processing(window, controller)
    assert controller.recipe(ids[1]).deskew_angle_degrees == 2


def test_recalculate_reset_and_undo_have_separate_meanings(make_window, monkeypatch):
    window, controller, ids = make_window(2, custom_middle=True)
    select_page(window, ids[1])
    select_stage(window, "Deskew")
    controller.set_stage_recipe(ids[1], replace(controller.recipe(ids[1]), shadow_strength=0.7))
    window._recalculate_stage()
    finish_processing(window, controller)
    baseline = controller.recipe(ids[1])
    assert baseline.deskew_method == "manual"
    assert baseline.deskew_angle_degrees == 2
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Cancel)
    window._stage_intent(True)
    assert controller.recipe(ids[1]) == baseline
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    window._stage_intent(True)
    finish_processing(window, controller)
    assert controller.recipe(ids[1]).deskew_method == "hybrid"
    assert controller.recipe(ids[1]).deskew_angle_degrees is None
    assert controller.recipe(ids[1]).shadow_strength == 0.7
    assert window.undo_button.isEnabled()
    window._undo_edit()
    finish_processing(window, controller)
    assert controller.recipe(ids[1]) == baseline


def test_export_issue_opens_hidden_page_and_split_undo_needs_no_processing(make_window):
    window, controller, ids = make_window(2)
    controller.set_split_position(ids[0], 0.62)
    window._poll()
    window.filter.setCurrentIndex(1)
    assert all(
        window.pages.item(i).data(Qt.ItemDataRole.UserRole) != ids[0]
        for i in range(window.pages.count())
    )
    issue = next(issue for issue in controller.export_blockers() if issue.code == "pending_splits")
    assert "Export paused" in window.export_status.text()
    assert window._focus_export_issue(issue)
    assert window.filter.currentIndex() == 0
    assert window._selected_ids == [ids[0]]
    assert window.active_stage == "spread"
    assert window.split_ratio.value() == 62
    window._undo_edit()
    window._poll()
    assert not controller.busy
    assert controller.pending_splits == {}
    assert controller.can_export
    # Undoing the split resolves the blocker but the other page still needs review.
    assert controller.entry(ids[1]).needs_review
    assert window.export_status.text() == "1 page needs review"
    assert window.export_action.isEnabled()


def test_clipboard_during_retake_adds_page_without_replacing_target(make_window, monkeypatch):
    window, controller, ids = make_window(1)
    original = controller.entry(ids[0]).original_image.copy()
    monkeypatch.setattr(window.capture.service, "start", lambda *_args, **_kwargs: 1)
    window._retake()
    assert window._retake_id == ids[0]
    assert "Page 1" in window.capture.retake_label.text()
    image = QImage(47, 31, QImage.Format.Format_RGB888)
    image.fill(Qt.GlobalColor.white)
    QApplication.clipboard().setImage(image)
    window.paste()
    assert len(controller.session) == 2
    assert window._retake_id == ids[0]
    np.testing.assert_array_equal(controller.entry(ids[0]).original_image, original)
    QTest.mouseClick(window.capture.retake_cancel_button, Qt.MouseButton.LeftButton)
    assert window._retake_id is None
    assert window.capture.retake_panel.isHidden()
    QApplication.clipboard().clear()


def test_failed_retake_retains_frame_and_retry_publishes_once(make_window, monkeypatch):
    window, controller, ids = make_window(1)
    original = controller.entry(ids[0]).original_image.copy()
    monkeypatch.setattr(window.capture.service, "start", lambda *_args, **_kwargs: 1)
    window._retake()
    replacement = np.full((61, 83, 3), 170, dtype=np.uint8)
    publish = controller.replace_source
    attempts = []

    def fail_once(identity, pixels):
        attempts.append(identity)
        if len(attempts) == 1:
            raise RuntimeError("temporary storage failure")
        return publish(identity, pixels)

    monkeypatch.setattr(controller, "replace_source", fail_once)
    window.capture._deliver_pages([("retake", replacement)])
    assert window.capture.has_pending_delivery
    assert window._retake_id == ids[0]
    assert "waiting to be added" in window.capture.delivery_label.text()
    np.testing.assert_array_equal(controller.entry(ids[0]).original_image, original)
    window.capture._retry_delivery()
    assert not window.capture.has_pending_delivery
    assert window._retake_id is None
    assert len(controller.session) == 1
    assert attempts == [ids[0], ids[0]]
    np.testing.assert_array_equal(controller.entry(ids[0]).original_image, replacement)
    finish_processing(window, controller)


def test_failed_retake_cannot_be_redirected_or_closed_silently(make_window, monkeypatch):
    window, controller, ids = make_window(2)
    monkeypatch.setattr(window.capture.service, "start", lambda *_args, **_kwargs: 1)
    select_page(window, ids[0])
    window._retake()
    publish = controller.replace_source
    monkeypatch.setattr(
        controller, "replace_source", lambda *_args: (_ for _ in ()).throw(RuntimeError("blocked"))
    )
    window.capture._deliver_pages([("retake", np.full((61, 83, 3), 170, dtype=np.uint8))])
    assert window.capture.has_pending_delivery
    window.tabs.setCurrentIndex(0)
    select_page(window, ids[1])
    window._retake()
    assert window._retake_id == ids[0]
    assert "Page 1" in window.capture.retake_label.text()
    window._cancel_retake()
    assert window._retake_id == ids[0]
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Cancel)
    window.close()
    assert window.isVisible()
    assert window.capture.has_pending_delivery
    window.capture._discard_delivery()
    window._cancel_retake()
    assert window._retake_id is None
    monkeypatch.setattr(controller, "replace_source", publish)


def test_discard_refreshes_page_state_after_old_events_are_drained(make_window):
    window, controller, ids = make_window(1)
    select_stage(window, "Spread")
    window.split_ratio.setValue(62)
    window._poll()
    assert "Split pending" in window.pages.item(0).text()
    assert controller.poll() == []
    window._discard_changes()
    window._poll()
    assert "Split pending" not in window.pages.item(0).text()
    assert "Changes pending" not in window.pages.item(0).text()
    assert window.export_status.text() == "Ready to export"
