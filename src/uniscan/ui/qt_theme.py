"""Archive: warm paper-adjacent chrome, forest accents and quiet native controls."""

from pathlib import Path

from PySide6.QtGui import QColor, QIcon, QPalette

from uniscan.ui.qt_icons import icon, scanner_mark
from uniscan.ui.qt_tokens import archive_tokens


def apply_theme(application, *, dark=False):
    application.setStyle("Fusion")
    palette = QPalette()
    archive = archive_tokens(dark)
    colors = {
        QPalette.ColorRole.Window: archive["chrome"],
        QPalette.ColorRole.WindowText: archive["text"],
        QPalette.ColorRole.Base: archive["chrome"],
        QPalette.ColorRole.AlternateBase: archive["surface"],
        QPalette.ColorRole.Text: archive["text"],
        QPalette.ColorRole.PlaceholderText: archive["muted"],
        QPalette.ColorRole.Button: archive["chrome"],
        QPalette.ColorRole.ButtonText: archive["text"],
        QPalette.ColorRole.Highlight: archive["accent"],
        QPalette.ColorRole.HighlightedText: archive["selected_text"],
        QPalette.ColorRole.ToolTipBase: archive["chrome"],
        QPalette.ColorRole.ToolTipText: archive["text"],
    }
    for role, color in colors.items():
        palette.setColor(role, QColor(color))
    muted = QColor(archive["disabled"])
    for role in (
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
        QPalette.ColorRole.WindowText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, muted)
    application.setPalette(palette)
    if not application.property("uniscanFontScaled"):
        font = application.font()
        if 0 < font.pointSizeF() < 10.5:
            font.setPointSizeF(10.5)
        application.setFont(font)
        application.setProperty("uniscanFontScaled", True)
    tokens = {f"@{name}": value for name, value in archive.items()}
    tokens["@check"] = (Path(__file__).parent / "assets" / "check.svg").as_posix()
    for direction in ("up", "down"):
        tokens[f"@arrow_{direction}"] = (
            Path(__file__).parent / "assets" / f"{direction}_{'dark' if dark else 'light'}.svg"
        ).as_posix()
    sheet = """
        QWidget { color: @text; }
        QWidget:disabled { color: @disabled; }
        QMenuBar#documentMenu { background: @panel; border-bottom: 1px solid @line; }
        QMenuBar#documentMenu::item { background: transparent; padding: 18px 12px; }
        QMenuBar#documentMenu::item:selected { background: @hover; color: @accent; }
        QMenu, QComboBox QAbstractItemView { background: @panel; border: 1px solid @line;
            padding: 4px; selection-background-color: @accent; selection-color: @selected_text; }
        QMenu::item { padding: 7px 24px; border-radius: 4px; }
        QMenu::item:selected { color: @accent; background: @selection; }
        QMenu::separator { background: @line; height: 1px; margin: 4px; }
        QToolBar#documentToolbar { background: @panel; border: none; border-bottom: 1px solid @line;
            padding: 4px 8px; spacing: 6px; }
        QLabel#brand { font-size: 21px; font-weight: 600; }
        QToolBar::separator { width: 1px; background: @line; margin: 9px 5px; }
        QToolButton { border: 2px solid transparent; border-radius: 6px;
            padding: 5px 7px; min-height: 24px; }
        QToolButton:hover { background: @hover; }
        QToolButton#addFilesAction { padding-right: 18px; }
        QToolButton#addFilesAction::menu-button { width: 20px; border: none; }
        QToolButton#addFilesAction::menu-button:hover { background: @selection; }
        QToolButton#addFilesAction::menu-arrow { image: url("@arrow_down"); width: 12px; height: 8px; }
        QToolButton#primaryAction { background: @primary; color: @primary_text;
            padding: 5px 11px; font-weight: 600; }
        QToolButton#primaryAction:hover { background: @primary_hover; }
        QToolButton:pressed { background: @selection; }
        QPushButton { min-height: 24px; padding: 6px 10px; border-radius: 6px;
            background: @panel; border: 1px solid @line; }
        QPushButton:hover { border-color: @accent; background: @selection; }
        QWidget#previewToolbar QPushButton { padding: 5px 9px; }
        QPushButton#correctPage { color: @accent; font-weight: 600; }
        QWidget#previewToolbar QPushButton:checked, QPushButton:checked {
            color: @accent; border-color: @accent; background: @selection; }
        QPushButton:pressed { background: @hover; }
        QPushButton[primary="true"] { background: @primary; color: @primary_text;
            border-color: @primary; font-weight: 600; }
        QPushButton[primary="true"]:hover { background: @primary_hover; }
        QPushButton[primary="true"]:pressed { background: @primary_hover; }
        QPushButton:disabled { color: @disabled; background: @surface; }
        QToolButton:disabled { color: @disabled; }
        QToolButton#primaryAction:disabled, QPushButton[primary="true"]:disabled {
            color: @disabled; background: @surface; border-color: @line; }
        QPushButton:focus, QToolButton:focus { border: 2px solid @accent; }
        QToolButton#primaryAction:focus, QPushButton[primary="true"]:focus { border: 2px solid @primary_text; }
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { min-height: 24px;
            background: @surface; border: 1px solid @line; border-radius: 6px; padding: 5px 8px; }
        QComboBox#themePicker { background: @panel; }
        QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
            border-color: @scroll; }
        QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border-color: @accent; }
        QComboBox::drop-down { border: none; width: 24px; }
        QComboBox::down-arrow { image: url("@arrow_down"); width: 12px; height: 8px; }
        QSpinBox::up-button, QDoubleSpinBox::up-button {
            subcontrol-origin: border; subcontrol-position: top right;
            width: 24px; background: @surface; border: none; border-top-right-radius: 4px; }
        QSpinBox::down-button, QDoubleSpinBox::down-button {
            subcontrol-origin: border; subcontrol-position: bottom right;
            width: 24px; background: @surface; border: none; border-bottom-right-radius: 4px; }
        QSpinBox::up-button:hover, QSpinBox::down-button:hover,
        QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover { background: @hover; }
        QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
            image: url("@arrow_up"); width: 12px; height: 8px; }
        QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
            image: url("@arrow_down"); width: 12px; height: 8px; }
        QSpinBox, QDoubleSpinBox { padding-right: 26px; }
        QTabWidget::pane { border: none; }
        QTabBar::tab { background: @chrome; padding: 9px 16px; border: none;
            border-bottom: 2px solid transparent; color: @muted; }
        QTabBar::tab:selected { color: @accent; border-bottom-color: @accent; font-weight: 600; }
        QTabBar::tab:hover { background: @hover; }
        QTabBar#stageNavigation { background: @chrome; }
        QTabBar#stageNavigation::tab { padding: 8px 10px; }
        QTabBar#stageNavigation QToolButton { padding: 0; background: @chrome; }
        QTabBar#stageNavigation::tab:selected { background: @chrome; font-weight: 600; }
        QWidget#documentPage, QWidget#pageRail, QWidget#inspector { background: @panel; }
        QWidget#pageRail QPushButton, QWidget#boundaryReview QPushButton {
            min-height: 24px; padding: 4px 6px; }
        QWidget#previewToolbar { background: @panel; border-bottom: 1px solid @line;
            border-top: 1px solid @line; }
        QWidget#boundaryReview { background: @warning_surface; border-bottom: 1px solid @line; }
        QLabel#pageTitle { font-weight: 600; }
        QLabel#styleLabel, QLabel#pageCount, QLabel#emptyHint { color: @muted; }
        QLabel#reviewNote { color: @warning; }
        QLabel#previewNote { color: @muted; }
        QLabel#previewCaption { background: @canvas; color: @canvas_text;
            padding-top: 9px; font-weight: 600; }
        QWidget#editorArea { background: @canvas; }
        QScrollArea#inspectorScroll { border: none; }
        QLabel#panelHeading { font-size: 17px; font-weight: 600; }
        QLabel#inspectorHeading { font-size: 20px; font-weight: 600; }
        QLabel#scopeNote { color: @muted; padding: 2px 0; }
        QLabel#stageState { color: @muted; }
        QLabel#emptyHeading { font-size: 28px; font-weight: 600; }
        QWidget#emptyState { background: @chrome; }
        QWidget#emptyState QPushButton { padding: 9px 16px; }
        QListWidget#pageList { border: none; background: @panel; outline: none; }
        QSplitter::handle { background: @line; width: 1px; }
        QSplitter#comparison::handle { background: @scroll; width: 1px; }
        QSplitter::handle:hover, QSplitter#comparison::handle:hover { background: @accent; }
        QScrollBar:vertical { background: transparent; width: 8px; margin: 0; }
        QScrollBar::handle:vertical { background: @scroll; min-height: 36px; border-radius: 4px; }
        QScrollBar::handle:vertical:hover { background: @accent; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
        QCheckBox { spacing: 8px; }
        QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid @muted;
            border-radius: 3px; background: @surface; }
        QCheckBox::indicator:checked { background: @primary; border-color: @primary; image: url("@check"); }
        QCheckBox::indicator:disabled { background: @surface; border-color: @disabled; }
        QStatusBar { background: @chrome; color: @muted; border-top: 1px solid @line;
            min-height: 28px; padding-left: 6px; }
        QStatusBar::item { border: none; }
        QStatusBar QPushButton { padding: 3px 8px; }
        QGroupBox { margin-top: 12px; padding-top: 12px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
    """
    for token in sorted(tokens, key=len, reverse=True):
        sheet = sheet.replace(token, tokens[token])
    application.setStyleSheet(sheet)
    for widget in application.allWidgets():
        name = widget.objectName()
        if name == "scannerMark":
            widget.setPixmap(scanner_mark(38, dark=dark))
            widget.window().setWindowIcon(QIcon(scanner_mark(64, dark=dark)))
        elif name == "welcomeScanner":
            widget.setPixmap(scanner_mark(120, dark=dark, welcome=True))
        elif name == "workspaceTabs":
            widget.setTabIcon(0, icon("workspace", dark=dark))
            widget.setTabIcon(1, icon("camera", dark=dark))
        if widget.property("iconName"):
            themed_icon = icon(
                widget.property("iconName"), dark=dark, primary=bool(widget.property("iconPrimary"))
            )
            action = widget.defaultAction() if hasattr(widget, "defaultAction") else None
            if action is not None:
                action.setIcon(themed_icon)
            else:
                widget.setIcon(themed_icon)
        if name in {"pageCanvas", "captureCanvas"}:
            canvas_palette = QPalette(palette)
            canvas_palette.setColor(QPalette.ColorRole.Base, QColor(archive["canvas"]))
            canvas_palette.setColor(QPalette.ColorRole.Text, QColor(archive["canvas_text"]))
            canvas_palette.setColor(QPalette.ColorRole.Highlight, QColor(archive["geometry"]))
            canvas_palette.setColor(QPalette.ColorRole.Light, QColor(archive["geometry_edge"]))
            widget.setPalette(canvas_palette)
