"""Small, authored outline icons; no platform fonts or external assets."""

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

from uniscan.ui.qt_tokens import archive_tokens


def scanner_mark(size: int, *, dark=False, welcome=False) -> QPixmap:
    """The same sheet, scan line and feed tray at toolbar and welcome sizes."""
    colors = archive_tokens(dark)
    width = size * 3 // 2 if welcome else size
    result = QPixmap(width * 3, size * 3)
    result.setDevicePixelRatio(3)
    result.fill(Qt.GlobalColor.transparent)
    ink = QColor(colors["accent"])
    paper = QColor(colors["panel"])
    with QPainter(result) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate((width - size) / 2, 0)
        painter.scale(size / 64, size / 64)
        painter.setPen(Qt.PenStyle.NoPen)
        if welcome:
            # Registration marks frame the drop target. Leave the sheet clear.
            painter.setPen(QPen(QColor(colors["scroll"]), 1.2))
            for x, dx in ((-11, 6), (75, -6)):
                for y, dy in ((8, 6), (54, -6)):
                    painter.drawLine(QPointF(x, y), QPointF(x + dx, y))
                    painter.drawLine(QPointF(x, y), QPointF(x, y + dy))
            painter.setPen(Qt.PenStyle.NoPen)
            for angle in (-12, 12):
                painter.save()
                painter.translate(32, 42)
                painter.rotate(angle)
                painter.setBrush(QColor(colors["selection"]))
                painter.drawRoundedRect(QRectF(-19, -36, 38, 40), 2, 2)
                painter.restore()
        painter.setBrush(ink)
        painter.drawRoundedRect(QRectF(2, 32, 60, 26), 6, 6)
        sheet = QPainterPath()
        sheet.moveTo(13, 43)
        sheet.lineTo(13, 7)
        sheet.lineTo(40, 7)
        sheet.lineTo(51, 18)
        sheet.lineTo(51, 43)
        sheet.closeSubpath()
        painter.setBrush(paper)
        stroke = 1.6 if welcome else 3.4
        pen = QPen(ink, stroke)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawPath(sheet)
        painter.drawPolyline([QPointF(40, 8), QPointF(40, 18), QPointF(50, 18)])
        painter.drawLine(QPointF(21, 17), QPointF(31, 17))
        painter.drawLine(QPointF(21, 24), QPointF(42, 24))
        if welcome:
            painter.drawLine(QPointF(21, 30), QPointF(37, 30))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(colors["primary_hover"] if dark else colors["line"]))
        painter.drawRect(QRectF(14, 36, 36, 6))
        painter.setBrush(QColor("#30B98B" if dark else "#23AF82"))
        painter.drawRoundedRect(QRectF(6, 33, 52, 4), 2, 2)
        painter.setBrush(paper)
        painter.drawRoundedRect(QRectF(11, 49, 26, 3), 1.5, 1.5)
        painter.drawEllipse(QPointF(52, 50.5), 2.4, 2.4)
    return result


def icon(name: str, *, dark=False, primary=False) -> QIcon:
    result = QIcon()
    tokens = archive_tokens(dark=dark)
    for mode, color in (
        (QIcon.Mode.Normal, tokens["primary_text"] if primary else tokens["muted"]),
        (QIcon.Mode.Active, tokens["primary_text"] if primary else tokens["accent"]),
        (QIcon.Mode.Selected, tokens["primary_text"] if primary else tokens["accent"]),
        (QIcon.Mode.Disabled, tokens["disabled"]),
    ):
        pixmap = QPixmap(48, 48)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(2, 2)
        painter.setPen(
            QPen(
                QColor(color),
                1.7,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)

        def line(x1, y1, x2, y2):
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        if name == "workspace":
            painter.drawRoundedRect(QRectF(3, 4, 18, 16), 2, 2)
            line(9, 4, 9, 20)
            line(5.5, 8, 6.5, 8)
            line(5.5, 12, 6.5, 12)
        elif name == "add":
            painter.drawRoundedRect(QRectF(4, 3, 16, 18), 2, 2)
            line(8, 12, 16, 12)
            line(12, 8, 12, 16)
        elif name == "book":
            pages = QPainterPath()
            pages.moveTo(2.5, 5)
            pages.quadTo(7, 3, 12, 6)
            pages.quadTo(17, 3, 21.5, 5)
            pages.lineTo(21.5, 19)
            pages.quadTo(17, 17, 12, 20)
            pages.quadTo(7, 17, 2.5, 19)
            pages.closeSubpath()
            painter.drawPath(pages)
            line(12, 6, 12, 20)
        elif name == "images":
            painter.drawRoundedRect(QRectF(3, 4, 18, 16), 2, 2)
            painter.drawEllipse(QPointF(8, 9), 1.5, 1.5)
            line(5, 20, 15, 10)
            line(15, 10, 21, 16)
        elif name == "compare":
            painter.drawRoundedRect(QRectF(2.5, 5, 19, 14), 2, 2)
            line(12, 2, 12, 22)
            line(6, 9, 6, 15)
        elif name == "edit":
            for y, x in ((7, 9), (17, 15)):
                line(3, y, x - 3, y)
                painter.drawEllipse(QPointF(x, y), 3, 3)
                line(x + 3, y, 21, y)
        elif name == "back":
            line(4, 12, 20, 12)
            line(4, 12, 11, 5)
            line(4, 12, 11, 19)
        elif name == "camera":
            painter.drawRoundedRect(QRectF(3, 7, 18, 13), 2, 2)
            painter.drawEllipse(QRectF(8, 10, 8, 8))
            line(7, 7, 9, 4)
            line(9, 4, 15, 4)
            line(15, 4, 17, 7)
        elif name == "export":
            line(12, 3, 12, 15)
            line(8, 7, 12, 3)
            line(12, 3, 16, 7)
            line(4, 13, 4, 20)
            line(4, 20, 20, 20)
            line(20, 20, 20, 13)
        elif name == "folder":
            line(3, 8, 3, 20)
            line(3, 20, 21, 20)
            line(21, 20, 21, 8)
            line(21, 8, 11, 8)
            line(11, 8, 9, 5)
            line(9, 5, 3, 5)
            line(3, 5, 3, 8)
        elif name == "fit":
            for x, y, dx, dy in ((4, 4, 5, 5), (20, 4, -5, 5), (4, 20, 5, -5), (20, 20, -5, -5)):
                line(x, y, x + dx, y)
                line(x, y, x, y + dy)
        else:
            painter.drawRoundedRect(QRectF(5, 3, 14, 18), 1.5, 1.5)
            line(8, 9, 16, 9)
            line(8, 13, 16, 13)
            line(8, 17, 13, 17)
        painter.end()
        result.addPixmap(pixmap, mode)
    return result
