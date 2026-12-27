"""Offscreen appearance contracts using the hardware-free workspace fixture."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from test_qt_app import application as application, make_window as make_window, wait_until
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QToolBar

import uniscan
from uniscan.ui.qt_canvas import ImageCanvas
from uniscan.ui.qt_tokens import archive_tokens


@pytest.mark.parametrize("frozen", [False, True])
def test_file_about_identifies_running_copy(make_window, monkeypatch, frozen):
    window, _, _ = make_window(0)
    monkeypatch.setattr(sys, "frozen", frozen, raising=False)
    if frozen:
        monkeypatch.setattr(sys, "executable", r"C:\Program Files\Сканы\UniScan.exe")
    shown = []
    monkeypatch.setattr(
        QMessageBox, "exec", lambda box: shown.append((box.text(), box.informativeText()))
    )
    menu = window.menuBar().actions()[0].menu()
    next(action for action in menu.actions() if action.text() == "About UniScan…").trigger()
    ((title, info),) = shown
    assert "Qt · Book edition" in title and uniscan.__version__ in title
    assert (sys.executable if frozen else str(Path(uniscan.__file__).resolve().parent)) in info
    assert window.windowTitle() == "UniScan"


def test_header_keeps_file_and_document_actions_reachable(make_window, application):
    window, _, _ = make_window(0)
    menu = window.menuBar()
    if menu.isNativeMenuBar():
        pytest.skip("The operating system positions the menu bar")
    toolbar = window.findChild(QToolBar, "documentToolbar")
    original = application.font()
    try:
        large = application.font()
        large.setPointSizeF(13)
        application.setFont(large)
        for width in (720, 1240):
            window.resize(width, 600)
            application.processEvents()
            action = menu.actionGeometry(menu.actions()[0])
            assert window.findChild(QLabel, "scannerMark").isVisible()
            assert not action.isEmpty()
            assert toolbar.isVisible() and window.theme.isVisible()
            if menu.cornerWidget(Qt.Corner.TopRightCorner) is toolbar:
                assert action.right() < toolbar.x()
            else:
                assert toolbar.y() >= menu.height()
    finally:
        application.setFont(original)


def test_compare_and_theme_keep_document_in_view(make_window):
    window, _, _ = make_window(1)
    window.resize(1240, 780)
    window.compare.click()
    wait_until(lambda: not window.preview_note.text(), window=window)
    for theme in ("Dark", "Light"):
        window.theme.setCurrentText(theme)
        QApplication.processEvents()
        assert window.before_caption.isVisible() and window.after_caption.isVisible()
        assert window.before.height() > 500
        assert abs(window.before.width() - window.after.width()) <= 2
        for canvas in (window.before, window.after):
            image = canvas.grab().toImage()
            assert image.pixelColor(0, 0) == QColor(archive_tokens(theme == "Dark")["canvas"])
            point = canvas.normalized_to_widget((0.5, 0.3)) * image.devicePixelRatio()
            assert image.pixelColor(point.toPoint()) == QColor(235, 235, 235)


def test_fitted_preview_replaced_for_equal_size_pixels(application):
    canvas = ImageCanvas()
    canvas.resize(240, 200)
    canvas.show()
    try:
        for color in ((12, 72, 210), (121, 93, 8)):
            canvas.set_image(np.full((960, 1280, 3), color, np.uint8), preserve_view=True)
            image = canvas.grab().toImage()
            assert image.pixelColor(image.rect().center()) == QColor(*reversed(color))
    finally:
        canvas.close()


@pytest.mark.parametrize("dark", [True, False])
def test_archive_text_contrast(dark):
    tokens = archive_tokens(dark)

    def luminance(role):
        rgb = QColor(tokens[role]).getRgbF()[:3]
        linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return sum(x * y for x, y in zip(linear, (0.2126, 0.7152, 0.0722)))

    for foreground, background in (
        ("primary_text", "primary"),
        ("primary_text", "primary_hover"),
        ("selected_text", "accent"),
        ("accent", "selection"),
        ("muted", "panel"),
        ("disabled", "surface"),
        ("warning", "warning_surface"),
        ("error", "selection"),
        ("canvas_text", "canvas"),
    ):
        low, high = sorted((luminance(foreground), luminance(background)))
        assert (high + 0.05) / (low + 0.05) >= 4.5, (foreground, background)
