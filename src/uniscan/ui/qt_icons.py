"""Small, authored outline icons; no platform fonts or external assets."""

from PySide6.QtCore import Qt, QPointF, QRectF
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap

from uniscan.ui.qt_tokens import archive_tokens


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
        painter.setPen(QPen(QColor(color), 1.7, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        def line(x1, y1, x2, y2):
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        if name == "camera":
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
            for x, y, dx, dy in ((4, 4, 5, 5), (20, 4, -5, 5),
                                  (4, 20, 5, -5), (20, 20, -5, -5)):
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
