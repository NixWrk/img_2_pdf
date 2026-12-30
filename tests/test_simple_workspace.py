"""Result-first Qt workflows with real page identities, layouts and PDF encoders."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("PySide6")

from test_qt_app import (
    application as application,
    finish_processing,
    form_button,
    form_field,
    make_window as make_window,
    select_page,
    wait_until,
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QAccessible, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStyleOptionViewItem,
)

from uniscan.core.preprocess import PreprocessSettings
from uniscan.io.loaders import imwrite_unicode
from uniscan.ui.qt_app import STAGE_TITLES


def test_empty_has_import_actions_and_no_page_tools(make_window):
    window, _, _ = make_window(0)
    window.resize(800, 600)
    QApplication.processEvents()
    assert (window.width(), window.height()) == (800, 600)
    assert window.center_stack.currentIndex() == 0
    assert window.automatic_new.isVisible() and window.automatic_new.isEnabled()
    assert not window.output_style.isVisible() and not window.compare.isVisible()
    assert not window.page_rail.isVisible()
    assert not window.preview_toolbar.isVisible()
    assert not window.inspector_scroll.isVisible()
    assert not window.stages.isVisible()
    assert not any(button.isEnabled() for button in window.page_actions.values())
    book = next(
        button for button in window.findChildren(QPushButton) if button.text() == "Add book"
    )
    assert book.isVisible() and "A5" in book.toolTip() and not book.icon().isNull()
    for widget in (window.theme, window.filter, window.view_mode, window.pages, window.stages):
        assert QAccessible.queryAccessibleInterface(widget).text(QAccessible.Text.Name)


def test_keyboard_correction_round_trip_and_all_stages(make_window):
    window, controller, ids = make_window(1)
    assert window.active_stage == "result"
    assert window.correct_page.text() == "Correct page"
    assert not window.stages.isVisible()
    assert not window.inspector_scroll.isVisible()
    window.correct_page.setFocus()
    QTest.keyClick(window.correct_page, Qt.Key.Key_Space)
    assert window.stages.hasFocus()
    assert window.stages.isVisible()
    assert window.inspector_scroll.isVisible()
    for index, title in enumerate(STAGE_TITLES):
        QTest.mouseClick(
            window.stages, Qt.MouseButton.LeftButton, pos=window.stages.tabRect(index).center()
        )
        assert window.stage_title.text() == title
    window.view_mode.setCurrentText("Compare")
    assert window.correct_page.text() == "Back to result"
    QTest.mouseClick(window.correct_page, Qt.MouseButton.LeftButton)
    assert window.correct_page.hasFocus()
    assert not window.stages.isVisible()
    assert window.view_mode.currentText() == "Stage output"
    assert controller.selected_ids == ids
    assert controller.active_stage == "result"
    assert not controller.drafts


def test_add_book_splits_and_finishes_only_its_new_pages(make_window, monkeypatch, tmp_path):
    window, controller, ids = make_window(1)
    original = controller.recipe(ids[0])
    pixels = np.full((500, 800, 3), 235, dtype=np.uint8)
    pixels[:, 395:405] = 30
    pixels[57, 20:33] = 160
    pixels[20:40, 739:749] = 80
    path = tmp_path / "разворот.png"
    imwrite_unicode(path, pixels)
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_args: ([str(path)], ""))
    assert not window.automatic_new.isChecked()
    window.book_action.trigger()
    # A cold CPU run initializes both automatic geometry and shadow inference.
    wait_until(lambda: not controller.busy, window=window, timeout=90)
    assert not controller.errors and not controller.drafts
    old, left, right = controller.session.entries
    assert controller.recipe(old.entry_id) == original
    assert old.committed_processing is None
    assert left.name.endswith("[L]") and right.name.endswith("[R]")
    for entry in (left, right):
        request = controller.recipe(entry.entry_id)
        assert request.postprocess_name == "Book"
        assert (request.page_layout, request.page_margin_mm) == ("a5", 10)
        assert request.deskew_method == "hybrid"
        assert entry.committed_processing is not None
    assert not window._automatic_imports and not window._book_imports
    assert not window.automatic_new.isChecked()


def test_book_style_defaults_to_a5_keeps_manual_sizes_and_undoes_in_one_step(
    make_window, monkeypatch
):
    window, controller, ids = make_window(2)
    assert not window.windowIcon().isNull()
    initial = controller.recipe(ids[0])
    custom = replace(controller.recipe(ids[1]), page_layout="a4", page_dpi=120, page_margin_mm=14)
    controller.set_stage_recipe(ids[1], custom)
    controller.process_pages([ids[1]])
    finish_processing(window, controller)
    window.output_style.setCurrentText("Book")
    finish_processing(window, controller)
    assert controller.recipe(ids[0]) == replace(initial, postprocess_name="Book", page_layout="a5")
    window.undo_action.trigger()
    finish_processing(window, controller)
    assert controller.recipe(ids[0]) == initial
    window.output_style.setCurrentText("Book")
    finish_processing(window, controller)
    messages = []

    def confirm(parent, title, text, *args):
        messages.append(text)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", confirm)
    window.style_all.click()
    finish_processing(window, controller)
    assert len(messages) == 1 and "A5" in messages[0]
    assert controller.recipe(ids[1]) == replace(custom, postprocess_name="Book")
    assert not controller.drafts and controller.can_export


def test_result_style_tracks_cleanup_and_does_not_change_manual_settings_on_navigation(make_window):
    window, controller, (identity,) = make_window(1)
    assert window.output_style.isVisible()
    assert [
        (window.output_style.itemText(i), window.output_style.itemData(i))
        for i in range(window.output_style.count())
    ] == [
        ("Natural", "None"),
        ("Clean text", "Clean Text"),
        ("Book", "Book"),
        ("Black & white", "Black and White"),
    ]
    window.output_style.setCurrentText("Clean text")
    finish_processing(window, controller)
    assert controller.recipe(identity).postprocess_name == "Clean Text"
    window.correct_page.click()
    window.stages.setCurrentIndex(STAGE_TITLES.index("Cleanup"))
    assert not window.output_style.isVisible()
    assert form_field(window.stage_form, "Output").currentText() == "Clean text"
    form_field(window.stage_form, "Output").setCurrentText("Grayscale")
    finish_processing(window, controller)
    window.stages.setCurrentIndex(STAGE_TITLES.index("Result"))
    assert window.output_style.isVisible() and window.output_style.currentIndex() == -1
    assert window.output_style.placeholderText() == "Grayscale"
    assert controller.recipe(identity).postprocess_name == "Grayscale"
    assert not controller.drafts
    window.output_style.setCurrentText("Black & white")
    finish_processing(window, controller)
    assert controller.recipe(identity).postprocess_name == "Black and White"
    window.undo_action.trigger()
    finish_processing(window, controller)
    assert window.output_style.placeholderText() == "Grayscale"
    assert controller.recipe(identity).postprocess_name == "Grayscale"


def test_result_style_preserves_individual_recipes_for_selection_and_filtered_document(
    make_window, monkeypatch
):
    window, controller, ids = make_window(3)
    for index, identity in enumerate(ids):
        request = replace(
            controller.recipe(identity),
            perspective_points=((12, 14), (279, 13), (273, 181), (14, 179)) if index == 0 else None,
            manual_rotation_degrees=index * 90,
            page_layout="a4",
            page_dpi=72,
            page_margin_mm=index + 4,
            shadow_strength=0.25 * (index + 1),
            shadow_protected_region=(0.2, 0.3, 0.4, 0.5),
            postprocess_name="Sharpen" if index == 0 else "None",
            preprocess_settings=PreprocessSettings(
                contrast=1.1 + index / 10, brightness=-index, binarization_method="otsu"
            ),
        )
        controller.set_stage_recipe(identity, request)
    controller.process_pages(ids)
    finish_processing(window, controller)
    original = [controller.recipe(identity) for identity in ids]
    window.pages.item(1).setSelected(True)
    assert set(window._selected_ids) == set(ids[:2])
    assert not window.compare.isVisible()
    assert window.output_style.currentIndex() == -1
    assert not window.style_all.isEnabled()
    messages = []
    answer = QMessageBox.StandardButton.Cancel

    def confirm(_owner, _title, text, *_args):
        messages.append(text)
        return answer

    monkeypatch.setattr(QMessageBox, "question", confirm)
    window.output_style.setCurrentText("Black & white")
    assert "2 selected pages" in messages[-1]
    assert not controller.drafts and not controller.busy
    assert window.output_style.currentIndex() == -1
    answer = QMessageBox.StandardButton.Yes
    window.output_style.setCurrentText("Black & white")
    finish_processing(window, controller)
    for identity, baseline in zip(ids[:2], original[:2], strict=True):
        assert controller.recipe(identity) == replace(baseline, postprocess_name="Black and White")
    assert controller.recipe(ids[2]) == original[2]
    window.filter.setCurrentText("Needs review")
    assert window._selected_ids == [ids[1]]
    window.output_style.setCurrentText("Natural")
    finish_processing(window, controller)
    assert window.style_all.isVisible() and window.style_all.isEnabled()
    window.style_all.click()
    assert "all 3" in messages[-1] and "2 hidden" in messages[-1]
    finish_processing(window, controller)
    for identity, baseline in zip(ids, original, strict=True):
        assert controller.recipe(identity) == replace(
            baseline,
            postprocess_name="None",
            preprocess_settings=replace(baseline.preprocess_settings, binarization_method="none"),
        )
    assert controller.can_export


def test_resolution_review_compares_original_and_links_to_layout(make_window):
    window, controller, ids = make_window(2)
    page = controller.entry(ids[1])
    page.review_reasons = ("low_source_resolution",)
    page.needs_review = True
    window._refresh_document()
    window.next_problem.click()
    QApplication.processEvents()
    assert window.active_stage == "result"
    assert "Low resolution" in window.review_note.text()
    assert window.edit_layout.isVisible() and not window.edit_boundaries.isVisible()
    assert not window.keep_source.isVisible()
    window.edit_layout.click()
    assert window.active_stage == "layout"


def test_boundary_review_explains_each_reason_and_offers_manual_or_full_source(make_window):
    window, controller, ids = make_window(2)
    window.resize(800, 600)
    QApplication.processEvents()
    page = controller.entry(ids[1])
    page.review_reasons = ("content_outside_boundary", "large_dark_border_region", "extra_check")
    window._refresh_document()
    window.next_problem.click()
    assert window.active_stage == "boundary"
    window.correct_page.click()
    QApplication.processEvents()
    assert window.review_bar.isVisible() and window.keep_source.isEnabled()
    for reason in ("text or marks", "dark area", "extra check"):
        assert reason in window.review_note.text() and reason in window.pages.item(1).toolTip()
    window.edit_boundaries.click()
    QApplication.processEvents()
    assert window.active_stage == "boundary" and window.inspector_scroll.isVisible()
    keep = form_button(window.stage_form, "Keep full source")
    assert keep.visibleRegion().boundingRect().height() == keep.height()
    assert "text or marks" in window.stage_state.text()
    window.correct_page.click()
    window.keep_source.click()
    finish_processing(window, controller)
    assert not window.review_bar.isVisible()
    assert ids[1] not in window._problem_ids
    assert page.crop_state == "none" and controller.recipe(ids[1]).full_source_confirmed
    assert controller.entry(ids[0]).committed_processing is None
    window.correct_page.click()
    assert "Full source kept" in window.stage_state.text()
    wait_until(lambda: window.before.image_size == (301, 201), window=window)
    window._corners_changed(((0.1, 0.2), (0.9, 0.2), (0.9, 0.9), (0.1, 0.9)))
    finish_processing(window, controller)
    assert not controller.recipe(ids[1]).full_source_confirmed
    assert page.crop_state == "applied"


def test_unverified_result_uses_recovered_recipe_and_reprocesses_from_problems(make_window):
    window, controller, (identity,) = make_window(1)
    request = replace(controller.recipe(identity), manual_rotation_degrees=90)
    controller.set_stage_recipe(identity, request)
    controller.process_pages([identity])
    finish_processing(window, controller)
    wait_until(lambda: not window.preview_note.text(), window=window)
    page = controller.entry(identity)
    expected = page.current_image.copy()
    # A readable but incorrect copy must not be presented as the saved result.
    page.current_path.write_bytes(page.original_path.read_bytes())
    window._activate_document(controller.retry_recovery)
    assert controller.entry(identity).recovery_required and not controller.errors
    assert identity in window._problem_ids and not window.export_action.isEnabled()
    reason = "Saved result could not be verified. Review the page and reprocess it."
    assert reason in window.pages.item(0).toolTip()
    assert reason in window.export_status.toolTip()
    window.next_problem.click()
    assert window.active_stage == "result"
    assert window.reprocess.isVisible() and window.review_note.text() == reason
    assert not window.keep_source.isVisible()
    window.view_mode.setCurrentText("Compare")
    wait_until(lambda: not window.preview_note.text(), window=window)
    np.testing.assert_array_equal(window.after._source, expected)
    np.testing.assert_array_equal(window.before._source, page.original_image)
    window.reprocess.click()
    finish_processing(window, controller)
    np.testing.assert_array_equal(controller.entry(identity).current_image, expected)
    assert not window.review_bar.isVisible() and window.export_action.isEnabled()
    assert not window._problem_ids


def test_problems_filter_count_wrap_and_resolve_by_id(make_window):
    window, controller, ids = make_window(3)
    # Page 2 requires boundary review. Page 3 has two export blockers.
    controller.set_stage_recipe(ids[2], controller.recipe(ids[2]))
    controller.set_split_position(ids[2], 0.57)
    window._poll()
    filter_index = window.filter.findText("Problems (2)")
    assert filter_index >= 0
    window.filter.setCurrentIndex(filter_index)
    assert [window.pages.item(i).data(Qt.ItemDataRole.UserRole) for i in range(2)] == ids[1:]
    window.pages.setCurrentRow(0)
    window.next_problem.click()
    assert controller.selected_ids == [ids[2]]
    assert window.filter.currentIndex() == filter_index
    assert window.active_stage == "spread"
    assert window.stages.isVisible()
    window.next_problem.click()
    assert controller.selected_ids == [ids[1]]
    assert window.active_stage == "boundary"
    controller.discard_drafts([ids[2]])
    controller.entry(ids[1]).crop_state = "applied"
    controller.entry(ids[1]).needs_review = False
    window._refresh_document()
    assert window.filter.currentText() == "Problems (0)"
    assert controller.selected_ids == []
    assert not window.next_problem.isEnabled()
    assert window.center_stack.currentIndex() == 2


def test_small_correction_keeps_stage_and_page_list_reachable(make_window):
    window, controller, ids = make_window(2)
    filename = "volume-" + "catalogue-" * 25 + "folio-024.png"
    controller.entry(ids[0]).name = filename
    window._refresh_document()
    window.pages.setCurrentRow(0)
    window.resize(800, 600)
    QApplication.processEvents()
    assert window.preview_bar.indexOf(window.style_tools) == -1
    assert window.style_tools.isVisible()
    assert window.page_title.text().startswith("Page 1")
    assert "…" in window.page_title.text() and window.page_title.text().endswith("024.png")
    assert filename in window.page_title.toolTip()
    window.correct_page.click()
    assert window.view_mode.currentText() == "Stage input"
    assert window.inspector_scroll.isVisible()
    assert window.rail_toggle.isVisible()
    assert not window.page_rail.isVisible()
    window.rail_toggle.click()
    assert window.page_rail.isVisible()
    select_page(window, ids[1])
    window.rail_toggle.click()
    assert controller.selected_ids == [ids[1]]
    assert window.inspector_scroll.isVisible()
    window.correct_page.click()
    assert window.page_rail.isVisible()
    assert window.center_stack.width() > 350


def test_page_row_paints_middle_elision_and_keeps_full_filename(make_window):
    window, controller, ids = make_window(1)
    name = "scan-archive-catalogue-supplement-volume-four-014.png"
    controller.entry(ids[0]).name = name
    window._refresh_document()
    assert name in window.pages.item(0).toolTip()
    lines = []

    class RecordingPainter(QPainter):
        def drawText(self, rect, alignment, text):
            lines.append(text)
            super().drawText(rect, alignment, text)

    image = QImage(340, 112, QImage.Format.Format_RGB32)
    with RecordingPainter(image) as painter:
        option = QStyleOptionViewItem()
        option.initFrom(window.pages)
        option.rect = image.rect()
        window.pages.itemDelegate().paint(painter, option, window.pages.model().index(0, 0))
    assert any(
        line.startswith("scan") and "…" in line and line.endswith("014.png") for line in lines
    )


def test_auto_layout_enlarges_once_and_keep_source_restores_dimensions(make_window):
    window, controller, ids = make_window(1)
    shape = controller.entry(ids[0]).current_image.shape[:2]
    window.correct_page.click()
    window.stages.setCurrentIndex(STAGE_TITLES.index("Layout"))
    paper = form_field(window.stage_form, "Paper")
    paper.setCurrentIndex(paper.findData("auto"))
    assert not form_field(window.stage_form, "Margins (mm)").isEnabled()
    finish_processing(window, controller)
    assert controller.recipe(ids[0]).page_layout == "auto"
    assert controller.entry(ids[0]).current_image.shape[:2] == tuple(2 * x for x in shape)
    form_field(window.stage_form, "Paper").setCurrentText("Keep source")
    finish_processing(window, controller)
    assert controller.entry(ids[0]).current_image.shape[:2] == shape


@pytest.mark.parametrize("profile", ["For sharing", "Lossless"])
def test_gui_profile_writes_expected_encoding_and_physical_size(make_window, monkeypatch, profile):
    import pypdfium2 as pdfium

    window, controller, ids = make_window(1)
    destination = controller.state_dir / "result.pdf"

    def choose(dialog):
        profiles = dialog.findChild(QComboBox)
        assert profiles.currentText() == "Lossless"
        profiles.setCurrentText(profile)
        dpi = dialog.findChild(QSpinBox)
        assert dpi.value() == 300
        dpi.setValue(144)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", choose)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(destination), "PDF"))
    window.export_pdf()
    finish_processing(window, controller)
    assert (b"/DCTDecode" in destination.read_bytes()) == (profile == "For sharing")
    with pdfium.PdfDocument(destination) as document:
        height, width = controller.entry(ids[0]).current_image.shape[:2]
        assert document.get_page_size(0) == pytest.approx((width / 2, height / 2), abs=0.1)


def test_pdf_dialog_uses_layout_dpi_and_honors_both_cancels(make_window, monkeypatch):
    window, controller, ids = make_window(1)
    request = replace(controller.recipe(ids[0]), page_layout="a4", page_dpi=96)
    controller.set_stage_recipe(ids[0], request)
    controller.process_pages(ids)
    finish_processing(window, controller)

    def cancel(dialog):
        dpi = dialog.findChild(QSpinBox)
        assert dpi.value() == 96
        assert not dpi.isEnabled()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(QDialog, "exec", cancel)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: pytest.fail("Unexpected picker"))
    window.export_pdf()
    monkeypatch.setattr(QDialog, "exec", lambda _: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: ("", ""))
    window.export_pdf()
    assert not controller.busy
    with pytest.raises(ValueError, match="layout DPI"):
        controller.export_pdf(controller.state_dir / "wrong.pdf", 300, jpeg_quality=85)


def test_mixed_layouts_explain_how_to_export(make_window, monkeypatch):
    window, controller, ids = make_window(2)
    for identity, dpi in zip(ids, (96, 120), strict=True):
        controller.set_stage_recipe(
            identity, replace(controller.recipe(identity), page_layout="a4", page_dpi=dpi)
        )
    controller.process_pages(ids)
    finish_processing(window, controller)
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, text: messages.append(text))
    window.export_pdf()
    assert "same output DPI" in messages[0]
    assert not controller.busy


def test_old_controller_call_stays_lossless_and_sharing_export_cancels(make_window):
    window, controller, _ = make_window(1)
    destination = controller.state_dir / "export.pdf"
    controller.export_pdf(destination, 150)
    finish_processing(window, controller)
    previous = destination.read_bytes()
    assert b"/DCTDecode" not in previous
    job = controller.export_pdf(destination, jpeg_quality=85)
    controller._jobs[job].future.result(timeout=10)
    controller.cancel()
    finish_processing(window, controller)
    assert destination.read_bytes() == previous
