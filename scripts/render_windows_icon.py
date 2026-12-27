"""Render the desktop mark for PyInstaller's multiresolution Windows icon."""

import sys

from PySide6.QtWidgets import QApplication

from uniscan.ui.qt_icons import scanner_mark


if __name__ == "__main__":
    app = QApplication([])
    if not scanner_mark(128).save(sys.argv[1], "PNG"):
        raise SystemExit("Could not write the UniScan icon")
