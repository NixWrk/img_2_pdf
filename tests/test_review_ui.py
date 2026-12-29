"""Offscreen export review with isolated sessions, synthetic scans and no camera."""

import json
import os

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtGui import QAccessible
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
)
from test_qt_app import (
    application as application,
    finish_processing,
    make_window as make_window,
    wait_until,
)

from uniscan.ui.qt_review import quality_warnings


def button(dialog, label):
    return next(b for b in dialog.findChildren(QPushButton) if b.text() == label)


def no_picker(*args):
    pytest.fail("A file picker opened without export consent")


def test_minimum_size_shows_book_behavior_and_keeps_review_access(make_window):
    window, controller, _ = make_window(0)
    window.resize(720, 520)
    QApplication.processEvents()
    hint = next(
        label for label in window.findChildren(QLabel) if label.text().startswith("Add book always")
    )
    assert "automatic processing off" in hint.text() and "A5" in hint.text()
    assert hint.isVisible() and hint.height() >= hint.heightForWidth(hint.width())
    controller.add_images([("book", np.full((300, 450, 3), 250, np.uint8))])
    window._refresh_document()
    QApplication.processEvents()
    assert window.export_review.isVisible() and "1 page" in window.export_review.text()
    assert window.pages.viewport().height() >= 60
    window.resize(1050, 700)
    QApplication.processEvents()
    assert window.export_status.isVisible() and window.next_problem.isVisible()


def test_review_selects_hidden_page_by_id_and_compares_actual_pixels(make_window, monkeypatch):
    window, controller, ids = make_window(3)
    window.resize(800, 600)
    controller.entry(ids[1]).review_reasons = ("ambiguous_spread",)
    page = controller.entry(ids[2])
    page.needs_review = True
    page.review_reasons = ("residual_binding", "possible_content_loss", "residual_binding")
    window._refresh_document()
    window.filter.setCurrentIndex(2)
    assert not window.pages.count()
    assert window.export_status.text() == "2 pages need review"
    assert window.export_action.isEnabled() and window.export_images_action.isEnabled()
    dialogs = []

    def navigate(dialog):
        dialogs.append(dialog.windowTitle())
        dialog.show()
        QApplication.processEvents()
        pages = dialog.findChild(QListWidget)
        name = QAccessible.queryAccessibleInterface(pages).text(QAccessible.Text.Name)
        assert name == "3 quality warnings on 2 pages"
        assert pages.count() == 2 and pages.hasFocus()
        assert "Page 2" in pages.item(0).text() and "kept whole" in pages.item(0).text()
        assert "Page 3" in pages.item(1).text() and "binding" in pages.item(1).text()
        assert "handwritten marks" in pages.item(1).text()
        assert "_" not in pages.item(1).text()
        assert dialog.findChild(QComboBox).accessibleName() == "PDF profile"
        assert button(dialog, "Compare and edit").isDefault()
        assert not button(dialog, "Export anyway…").isDefault()
        QTest.keyClick(pages, Qt.Key.Key_Down)
        QTest.keyClick(pages, Qt.Key.Key_Return)
        assert not dialog.isVisible()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", navigate)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", no_picker)
    window.export_pdf()
    assert dialogs == ["Export PDF"]
    assert window.filter.currentIndex() == 0 and controller.selected_ids == [ids[2]]
    assert window.active_stage == "result" and window.view_mode.currentText() == "Compare"
    assert window.stages.isVisible() and window.inspector_scroll.isVisible()
    wait_until(lambda: not window.preview_note.text(), window=window)
    np.testing.assert_array_equal(window.before._source, page.original_image)
    np.testing.assert_array_equal(window.after._source, page.current_image)
    assert (
        "binding" in window.review_note.text() and "handwritten marks" in window.review_note.text()
    )
    assert window.edit_cleanup.isVisible() and not window.keep_source.isVisible()
    window.edit_cleanup.click()
    assert window.active_stage == "cleanup" and not controller.drafts


@pytest.mark.parametrize("kind", ["pdf", "images"])
def test_one_quality_decision_per_export_and_no_override_for_blockers(
    make_window, monkeypatch, kind
):
    window, controller, ids = make_window(2)
    controller.entry(ids[1]).review_reasons = ("content_outside_boundary",)
    window._refresh_document()
    destination = controller.state_dir / ("draft.v2" if kind == "pdf" else "pages")
    action = getattr(window, f"export_{kind}")
    choices = []

    def choose(dialog):
        pages = dialog.findChild(QListWidget)
        assert "text or marks" in pages.item(0).text()
        assert pages.item(0).data(Qt.ItemDataRole.UserRole) == ids[1]
        choices.append(dialog.windowTitle())
        if len(choices) == 1:
            dialog.reject()
        else:
            button(dialog, "Export anyway…").click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", choose)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", no_picker)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", no_picker)
    controller.set_split_position(ids[0], 0.6)
    window._poll()
    action()
    assert not choices and not controller.can_export
    controller.discard_drafts([ids[0]])
    window._poll()
    action()
    assert len(choices) == 1 and not controller.busy
    original = controller.state_dir / "draft.pdf"
    original.write_bytes(b"untouched")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(destination), "PDF"))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(destination))
    action()
    finish_processing(window, controller)
    assert len(choices) == 2 and original.read_bytes() == b"untouched"
    if kind == "pdf":
        assert (controller.state_dir / "draft.v2.pdf").read_bytes().startswith(b"%PDF")
    else:
        assert len(list(destination.glob("*.png"))) == 2
    assert "Exported 2 pages" in window.statusBar().currentMessage()
    assert "Ready" not in window.export_status.text()


@pytest.mark.parametrize("name", ["draft.v2", "book", "final.PDF"])
def test_exact_destination_requires_explicit_overwrite(make_window, monkeypatch, name):
    window, controller, _ = make_window(1)
    requested = controller.state_dir / name
    target = controller.state_dir / (name if name.endswith(".PDF") else name + ".pdf")
    target.write_bytes(b"previous")
    questions = []

    def confirm(parent, title, text, buttons, default):
        assert str(target) in text and default == QMessageBox.StandardButton.Cancel
        questions.append(text)
        return (
            QMessageBox.StandardButton.Cancel
            if len(questions) == 1
            else QMessageBox.StandardButton.Yes
        )

    monkeypatch.setattr(QMessageBox, "question", confirm)
    monkeypatch.setattr(QDialog, "exec", lambda _: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(requested), "PDF"))
    window.export_pdf()
    assert not controller.busy and target.read_bytes() == b"previous"
    window.export_pdf()
    finish_processing(window, controller)
    assert len(questions) == 2 and target.read_bytes().startswith(b"%PDF")
    assert target.name in window.statusBar().currentMessage()


def test_f8_continues_with_hidden_rail_and_images_has_keyboard_access(make_window, monkeypatch):
    window, controller, ids = make_window(3)
    window.resize(800, 600)
    controller.entry(ids[2]).needs_review = True
    window._refresh_document()
    QApplication.processEvents()
    images = window._document_toolbar.widgetForAction(window.export_images_action)
    assert images.focusPolicy() & Qt.FocusPolicy.TabFocus
    assert window.export_images_action in window.menuBar().actions()[0].menu().actions()
    for identity in (ids[1], ids[2], ids[1]):
        QTest.keyClick(window, Qt.Key.Key_F8)
        assert controller.selected_ids == [identity]
        assert not window.page_rail.isVisible()
    dialogs = []

    def cancel(dialog):
        dialogs.append(dialog.windowTitle())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", cancel)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", no_picker)
    QTest.keyClick(window.stages, Qt.Key.Key_E, Qt.ControlModifier | Qt.ShiftModifier)
    assert dialogs == ["Export images"]


def test_ambiguous_spread_suggestion_is_only_a_guide_until_edited(make_window, monkeypatch):
    window, controller, _ = make_window(0)
    pixels = np.full((300, 500, 3), 240, np.uint8)
    pixels[20:270, 199:206] = 15
    pixels[22:275:23, 35:480] = 45
    (page,) = controller.add_images([("Ledger", pixels)])
    page.needs_review = True
    page.review_reasons = ("ambiguous_spread",)
    window._refresh_document()

    def inspect(dialog):
        assert not any(b.text().startswith("Export") for b in dialog.findChildren(QPushButton))
        button(dialog, "Compare and edit").click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", inspect)
    window.export_review.click()
    wait_until(lambda: not window.preview_note.text(), window=window)
    assert 0.38 < window.before.split_ratio < 0.44
    assert window.after.split_ratio is None
    np.testing.assert_array_equal(window.before._source, pixels)
    window.check_split.click()
    wait_until(lambda: not window.preview_note.text(), window=window)
    assert 38 < window.split_ratio.value() < 44
    assert not controller.pending_splits and controller.can_export
    window.split_ratio.setValue(52)
    assert controller.pending_splits == {page.entry_id: 0.52}
    window._discard_changes()
    window.correct_page.click()
    window.keep_source.click()
    finish_processing(window, controller)
    assert controller.recipe(page.entry_id).full_source_confirmed
    assert not quality_warnings(controller.session)
    np.testing.assert_array_equal(page.original_image, pixels)


def test_only_the_reviewed_document_can_export(make_window, monkeypatch):
    window, controller, ids = make_window(2)
    target = controller.state_dir / "changed"

    def change_document(*args):
        controller.reorder([ids[1]], ids[0], after=False)
        return str(target)

    monkeypatch.setattr(QDialog, "exec", lambda _: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", change_document)
    window.export_images()
    assert controller.can_export and not target.exists()
    assert "document changed" in window.statusBar().currentMessage()


def test_even_confirmed_quality_and_overwrite_cannot_replace_import(make_window, monkeypatch):
    window, controller, _ = make_window(1)
    original = controller.state_dir / "source.pdf"
    controller.export_pdf(original)
    finish_processing(window, controller)
    original_bytes = original.read_bytes()
    controller.import_paths([original], detect_document=False)
    finish_processing(window, controller)
    assert quality_warnings(controller.session)
    failures = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, text: failures.append(text))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(QDialog, "exec", lambda _: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(original), "PDF"))
    window.export_pdf()
    assert not controller.busy and "imported original" in failures[0]
    assert original.read_bytes() == original_bytes


def test_restore_confirmed_split_returns_to_original_and_clears_children(make_window, monkeypatch):
    window, controller, (source,) = make_window(1)
    original = controller.entry(source).original_image.copy()
    assert not window.restore_spread_action.isEnabled()
    controller.split_page(source, 0.4)
    wait_until(lambda: not controller.busy, window=window)
    left, right = controller.selected_ids
    assert window.restore_spread.isVisible()
    window.pages.setCurrentRow(1)
    questions = []

    def answer(parent, title, text, buttons, default):
        assert "pages 1 and 2" in text and "edits" in text and "cannot be undone" in text
        assert default == QMessageBox.StandardButton.Cancel
        questions.append(text)
        return (
            QMessageBox.StandardButton.Cancel
            if len(questions) == 1
            else QMessageBox.StandardButton.Yes
        )

    monkeypatch.setattr(QMessageBox, "question", answer)
    window.restore_spread.click()
    assert [page.entry_id for page in controller.session.entries] == [left, right]
    window.restore_spread_action.trigger()
    assert controller.selected_ids == [source] and len(controller.session) == 1
    assert not controller.drafts and not window.restore_spread_action.isEnabled()
    assert window.view_mode.currentText() == "Compare"
    assert "restored" in window.review_note.text() and window.check_split.isVisible()
    np.testing.assert_array_equal(controller.entry(source).original_image, original)


def test_recovery_gap_preserves_document_numbers_and_partial_warning(make_window, monkeypatch):
    window, controller, ids = make_window(3)
    manifest = controller.autosave_path
    data = json.loads(manifest.read_text("utf-8"))
    data["entries"][1]["detectedContour"] = [[1, 2]]
    manifest.write_text(json.dumps(data), "utf-8")
    window._activate_document(controller.retry_recovery)
    assert not controller.can_export
    page = controller.entry(ids[2])
    page.needs_review, page.review_reasons = True, ("ambiguous_spread",)
    controller.allow_partial_export(controller.recovery_revision)
    window._refresh_document()
    assert [warning.number for warning in quality_warnings(controller.session)] == [3]
    assert "Partial export" in window.export_status.text()
    assert "1 page needs review" in window.export_status.text()
    window._open_page_stage(ids[2], "cleanup")
    window.batch_source.setCurrentIndex(window.batch_source.findData(ids[2]))
    assert window.batch_source.currentText().startswith("3")
    assert "from page 3" in window.batch_summary.text()
    messages = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda _parent, _title, text, *_: (
            messages.append(text) or QMessageBox.StandardButton.Cancel
        ),
    )
    window.reset_button.click()
    assert "page 3" in messages[0]
    monkeypatch.setattr(window.capture.service, "start", lambda *_: 1)
    window._retake()
    assert "Page 3" in window.capture.retake_label.text()
