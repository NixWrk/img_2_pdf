"""Named PDF export presets shared between Qt sessions."""

import json

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
)

_KEY = "export/pdfProfiles"
_DEFAULTS = {"Lossless": (300, 0), "For sharing": (300, 85)}


def _load(settings):
    try:
        data = json.loads(settings.value(_KEY, "{}"))
    except (ValueError, TypeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        name: pair
        for name, pair in data.items()
        if name.strip()
        and name not in _DEFAULTS
        and isinstance(pair, list)
        and len(pair) == 2
        and type(pair[0]) is int
        and 72 <= pair[0] <= 1200
        and type(pair[1]) is int
        and 0 <= pair[1] <= 100
    }


class PdfProfiles:
    def __init__(self, form, fixed_dpi=None, *, settings=None):
        self.settings = settings if settings is not None else QSettings("UniScan", "UniScan")
        self.saved = _load(self.settings)
        self.profile = QComboBox()
        self.profile.setAccessibleName("PDF profile")
        self.profile.addItems([*_DEFAULTS, *self.saved])
        save = QPushButton("Save as…")
        save.setAutoDefault(False)
        save.clicked.connect(self._save)
        row = QHBoxLayout()
        row.addWidget(self.profile, 1)
        row.addWidget(save)
        form.addRow("Profile", row)

        self.dpi = QSpinBox()
        self.dpi.setAccessibleName("Resolution (DPI)")
        form.addRow("Resolution (DPI)", self.dpi)
        if fixed_dpi is None:
            self.dpi.setRange(72, 1200)
        else:
            self.dpi.setRange(fixed_dpi, fixed_dpi)
            self.dpi.setEnabled(False)
            form.addRow("", QLabel("Set by the rendered page layout."))

        self.quality = QSpinBox()
        self.quality.setAccessibleName("JPEG quality")
        self.quality.setRange(0, 100)
        self.quality.setSpecialValueText("Lossless")
        form.addRow("JPEG quality", self.quality)
        self.description = QLabel()
        self.quality.valueChanged.connect(self._describe)
        form.addRow("", self.description)
        self.profile.currentTextChanged.connect(self._apply)
        self._apply(self.profile.currentText())
        self._describe(self.quality.value())

    def _describe(self, quality):
        self.description.setText(
            f"JPEG quality {quality}. Fine details may change."
            if quality
            else "Compresses finished pages without changing pixels or resolution."
        )

    def _apply(self, name):
        dpi, quality = _DEFAULTS[name] if name in _DEFAULTS else self.saved[name]
        self.dpi.setValue(dpi)
        self.quality.setValue(quality)

    def _save(self):
        name, ok = QInputDialog.getText(self.profile, "Save PDF profile", "Profile name")
        name = name.strip()
        if not ok:
            return
        if not name or name in _DEFAULTS:
            QMessageBox.warning(self.profile, "PDF profile", "Enter a non-empty, non-default name.")
            return
        if (
            name in self.saved
            and QMessageBox.question(self.profile, "PDF profile", f"Replace profile “{name}”?")
            != QMessageBox.StandardButton.Yes
        ):
            return
        updated = {**self.saved, name: (self.dpi.value(), self.quality.value())}
        self.settings.setValue(_KEY, json.dumps(updated))
        self.settings.sync()
        if self.settings.status() != QSettings.Status.NoError:
            QMessageBox.warning(self.profile, "PDF profile", "Could not save the profile.")
            return
        if name not in self.saved:
            self.profile.addItem(name)
        self.saved = updated
        self.profile.setCurrentText(name)

    def values(self):
        return self.dpi.value(), self.quality.value() or None
