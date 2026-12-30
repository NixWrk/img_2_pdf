import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFormLayout, QInputDialog, QPushButton, QWidget
from uniscan.ui.qt_pdf_profiles import PdfProfiles


@pytest.mark.parametrize("quality", [0, 76])
def test_saved_pdf_profile(tmp_path, monkeypatch, quality):
    _app = QApplication.instance() or QApplication([])
    path = str(tmp_path / "profiles.ini")
    windows = []

    def reopen(fixed=None):
        windows.append(QWidget())
        settings = QSettings(path, QSettings.Format.IniFormat)
        return PdfProfiles(QFormLayout(windows[-1]), fixed, settings=settings)

    controls = reopen()
    assert controls.values() == (300, None)
    controls.profile.setCurrentText("For sharing")
    assert controls.values() == (300, 85)
    controls.dpi.setValue(600)
    controls.quality.setValue(quality)
    monkeypatch.setattr(QInputDialog, "getText", lambda *args: (" Архив ", True))
    windows[-1].findChild(QPushButton).click()
    assert controls.profile.currentText() == "Архив"
    assert os.path.isfile(path)

    restored = reopen()
    restored.profile.setCurrentText("Архив")
    assert restored.values() == (600, quality or None)
    locked = reopen(200)
    locked.profile.setCurrentText("Архив")
    assert not locked.dpi.isEnabled()
    assert locked.values() == (200, quality or None)
