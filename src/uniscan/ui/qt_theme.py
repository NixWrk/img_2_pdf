"""Archive: warm paper-adjacent chrome, forest accents and quiet native controls."""

from PySide6.QtGui import QColor, QPalette
from pathlib import Path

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
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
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
        QToolBar#documentToolbar { background: @chrome; border: none;
            border-bottom: 1px solid @line; padding: 12px 20px; spacing: 10px; }
        QLabel#brand { font-size: 21px; font-weight: 600; padding-right: 18px; }
        QToolBar::separator { width: 1px; background: @line; margin: 8px 10px; }
        QToolButton { border: 2px solid transparent; border-radius: 4px; padding: 6px 10px; min-height: 24px; }
        QToolButton:hover { background: @hover; }
        QToolButton#primaryAction { background: @primary; color: @primary_text; padding: 6px 16px; }
        QToolButton#primaryAction:hover { background: @primary_hover; }
        QToolButton:pressed { background: @selection; }
        QPushButton { min-height: 26px; padding: 7px 10px; border-radius: 4px;
            background: @chrome; border: 1px solid @line; }
        QPushButton:hover { border-color: @accent; background: @selection; }
        QPushButton:pressed { background: @hover; }
        QPushButton[primary="true"] { background: @primary; color: @primary_text; border-color: @primary; }
        QPushButton[primary="true"]:hover { background: @primary_hover; }
        QPushButton[primary="true"]:pressed { background: @primary_hover; }
        QPushButton:disabled, QToolButton:disabled { color: @disabled; background: @surface; }
        QToolButton#primaryAction:disabled, QPushButton[primary="true"]:disabled {
            color: @disabled; background: @surface; border-color: @line; }
        QPushButton:focus, QToolButton:focus { border: 2px solid @accent; }
        QToolButton#primaryAction:focus, QPushButton[primary="true"]:focus { border: 2px solid @primary_text; }
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { min-height: 26px;
            background: @surface; border: 1px solid @line; border-radius: 4px; padding: 5px 8px; }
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
        QTabBar::tab { background: @chrome; padding: 10px 18px; border: none;
            border-bottom: 2px solid transparent; color: @muted; }
        QTabBar::tab:selected { color: @accent; border-bottom-color: @accent; }
        QTabBar::tab:hover { background: @hover; }
        QTabBar#stageNavigation { background: @chrome; }
        QTabBar#stageNavigation::tab { padding: 14px 10px; }
        QTabBar#stageNavigation::tab:selected { background: @chrome; font-weight: 600; }
        QWidget#documentPage, QWidget#pageRail, QWidget#inspector { background: @chrome; }
        QWidget#pageRail { border-right: 1px solid @line; }
        QWidget#previewToolbar { background: @chrome; border-bottom: 1px solid @line; }
        QWidget#editorArea { background: @canvas; }
        QScrollArea#inspectorScroll { border: none; border-left: 1px solid @line; }
        QLabel#panelHeading { font-size: 16px; font-weight: 600; }
        QLabel#inspectorHeading { font-size: 20px; font-weight: 600; }
        QLabel#scopeNote { color: @muted; padding-bottom: 8px; }
        QLabel#stageState { color: @muted; }
        QLabel#emptyHeading { font-size: 24px; font-weight: 600; }
        QWidget#emptyState { background: @chrome; }
        QListWidget#pageList { border: none; background: @chrome; outline: none; }
        QSplitter::handle { background: @line; width: 1px; }
        QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
        QScrollBar::handle:vertical { background: @scroll; min-height: 36px; border-radius: 5px; }
        QScrollBar::handle:vertical:hover { background: @accent; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
        QCheckBox { spacing: 8px; }
        QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid @muted;
            border-radius: 3px; background: @surface; }
        QCheckBox::indicator:checked { background: @primary; border-color: @primary; image: url("@check"); }
        QCheckBox::indicator:disabled { background: @surface; border-color: @disabled; }
        QStatusBar { background: @chrome; border-top: 1px solid @line; min-height: 48px; }
        QGroupBox { margin-top: 12px; padding-top: 12px; }
        QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
    """
    for token in sorted(tokens, key=len, reverse=True):
        sheet = sheet.replace(token, tokens[token])
    application.setStyleSheet(sheet)
    # ImageCanvas paints its QPalette.Base explicitly; keep the work surface
    # distinct from input fields in both themes.
    for widget in application.allWidgets():
        if widget.property("iconName"):
            from uniscan.ui.qt_icons import icon
            themed_icon = icon(widget.property("iconName"), dark=dark,
                               primary=bool(widget.property("iconPrimary")))
            action = widget.defaultAction() if hasattr(widget, "defaultAction") else None
            if action is not None:
                action.setIcon(themed_icon)
            else:
                widget.setIcon(themed_icon)
        if widget.objectName() in {"pageCanvas", "captureCanvas"}:
            canvas_palette = QPalette(palette)
            canvas_palette.setColor(QPalette.ColorRole.Base, QColor(archive["canvas"]))
            canvas_palette.setColor(QPalette.ColorRole.Text, QColor(archive["canvas_text"]))
            canvas_palette.setColor(QPalette.ColorRole.Highlight, QColor(archive["geometry"]))
            canvas_palette.setColor(QPalette.ColorRole.Light, QColor(archive["geometry_edge"]))
            widget.setPalette(canvas_palette)
