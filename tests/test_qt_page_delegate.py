"""Preview ownership, repaint caching and native list interaction contracts."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QListWidget, QListWidgetItem, QStyleOptionViewItem

from uniscan.ui import qt_page_delegate as module
from uniscan.ui.qt_page_delegate import PageDelegate, STATE_ROLE


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def write_image(path, color, width=140, height=180):
    image = QImage(width, height, QImage.Format.Format_RGB32)
    image.fill(QColor(color))
    assert image.save(str(path))


def test_repaints_reuse_preview_and_replacement_invalidates_cache(qt_app, tmp_path, monkeypatch):
    reads = []
    original = module.QImageReader

    class Reader(original):
        def read(self):
            reads.append(Path(self.fileName()))
            return super().read()

    monkeypatch.setattr(module, "QImageReader", Reader)
    path = tmp_path / "thumb.png"
    write_image(path, "red")
    delegate = PageDelegate()
    assert delegate._thumbnail(str(path)).toImage().pixelColor(20, 20) == QColor("red")
    delegate._thumbnail(str(path))
    assert reads == [path]
    timestamp = path.stat().st_mtime_ns
    write_image(path, "blue")
    os.utime(path, ns=(timestamp + 1_000_000_000, timestamp + 1_000_000_000))
    assert delegate._thumbnail(str(path)).toImage().pixelColor(20, 20) == QColor("blue")
    assert reads == [path, path]


def test_large_source_is_rejected_before_decode_and_cache_is_bounded(qt_app, tmp_path, monkeypatch):
    reads = []
    original = module.QImageReader

    class Reader(original):
        def read(self):
            reads.append(Path(self.fileName()))
            return super().read()

    monkeypatch.setattr(module, "QImageReader", Reader)
    source = tmp_path / "source.png"
    write_image(source, "white", width=4000, height=30)
    delegate = PageDelegate()
    assert delegate._thumbnail(str(source)).isNull()
    assert not reads
    delegate.CACHE_ENTRIES = 2
    paths = [tmp_path / f"thumb{i}.png" for i in range(3)]
    for path in paths:
        write_image(path, "white")
        assert not delegate._thumbnail(str(path)).isNull()
    delegate._thumbnail(str(paths[0]))
    assert reads == paths + [paths[0]]
    assert delegate._thumbnail(str(tmp_path / "missing.png")).isNull()


def test_narrow_rows_clip_and_keyboard_selection_preserves_identity(qt_app):
    widget = QListWidget()
    delegate = PageDelegate(widget)
    widget.setItemDelegate(delegate)
    for i, state in enumerate(("review", "pending", "error", "ready")):
        item = QListWidgetItem(f"{i + 1:03d} Long document title\nActual status", widget)
        item.setData(Qt.ItemDataRole.UserRole, f"entry-{i}")
        item.setData(STATE_ROLE, state)
    widget.resize(280, 480)
    widget.show()
    widget.setFocus()
    widget.setCurrentRow(0)
    qt_app.processEvents()
    QTest.keyClick(widget, Qt.Key.Key_Down)
    assert widget.currentRow() == 1
    assert widget.currentItem().data(Qt.ItemDataRole.UserRole) == "entry-1"
    assert widget.visualItemRect(widget.item(0)).height() == 112
    try:
        for width in (0, 12, 80, 120, 280):
            image = QImage(340, 150, QImage.Format.Format_RGB32)
            image.fill(QColor("magenta"))
            painter = QPainter(image)
            option = QStyleOptionViewItem()
            option.initFrom(widget)
            option.rect = QRect(20, 10, width, 112)
            delegate.paint(painter, option, widget.model().index(0, 0))
            painter.end()
            assert image.pixelColor(19, 50) == QColor("magenta")
            assert image.pixelColor(20 + width, 50) == QColor("magenta")
    finally:
        widget.close()
        widget.deleteLater()
