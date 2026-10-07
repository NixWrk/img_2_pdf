"""Native page-list presentation; all image work is limited to supplied previews.

Set THUMBNAIL_ROLE to str(entry.thumb_path) or str(entry.preview_current_path),
STATE_ROLE to one of review,
pending, error or ready, and keep the stable entry ID in Qt.UserRole.
DisplayRole supplies the actual title and status as ``001 name\nNeeds review``.
No status or image quality is inferred from the thumbnail.
"""

from collections import OrderedDict
from pathlib import Path
import re

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor, QFont, QFontMetrics, QImageReader, QPainter, QPainterPath,
    QPalette, QPen, QPixmap, QPixmapCache,
)
from PySide6.QtWidgets import (
    QApplication, QStyle, QStyledItemDelegate, QStyleOptionFocusRect, QStyleOptionViewItem,
)

from uniscan.ui.qt_tokens import archive_tokens


THUMBNAIL_ROLE = int(Qt.ItemDataRole.UserRole) + 1
STATE_ROLE = int(Qt.ItemDataRole.UserRole) + 2

__all__ = ["PageDelegate", "PageItemDelegate", "THUMBNAIL_ROLE", "STATE_ROLE"]


def _blend(foreground: QColor, background: QColor, amount: float) -> QColor:
    return QColor.fromRgbF(
        *(foreground.getRgbF()[i] * amount + background.getRgbF()[i] * (1 - amount)
          for i in range(3))
    )


class PageDelegate(QStyledItemDelegate):
    """112 px rows with an aspect-preserving 70 × 90 or compact 58 × 80 preview.

    Cache entries are bounded per delegate without changing Qt's global cache
    budget. Files over 4 MiB or images over 2048 px / 2 megapixels are rejected
    before decoding. Callers must supply a small preview, never a source page.
    """

    ROW_HEIGHT = 112
    CACHE_ENTRIES = 128
    MAX_FILE_BYTES = 4 * 1024 * 1024
    MAX_IMAGE_SIDE = 2048
    MAX_IMAGE_PIXELS = 2_000_000

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cache_keys: OrderedDict[str, str] = OrderedDict()

    def sizeHint(self, option, index):
        # An unlaid-out view often supplies an empty option rectangle.
        width = option.rect.width() if option.rect.width() > 0 else 280
        return QSize(width, self.ROW_HEIGHT)

    def _thumbnail(self, value) -> QPixmap:
        if not isinstance(value, str) or not value:
            return QPixmap()
        path = Path(value)
        try:
            stat = path.stat()
            if not path.is_file() or not 0 < stat.st_size <= self.MAX_FILE_BYTES:
                return QPixmap()
        except (OSError, ValueError):
            return QPixmap()

        identity = str(path.absolute())
        key = f"uniscan-page-preview:{identity}:{stat.st_mtime_ns}:{stat.st_size}"
        old_key = self._cache_keys.pop(identity, None)
        if old_key is not None and old_key != key:
            QPixmapCache.remove(old_key)
        self._cache_keys[identity] = key
        while len(self._cache_keys) > self.CACHE_ENTRIES:
            _, expired = self._cache_keys.popitem(last=False)
            QPixmapCache.remove(expired)
        cached = QPixmapCache.find(key)
        if cached is not None and not cached.isNull():
            return cached

        reader = QImageReader(str(path))
        size = reader.size()  # Header only: don't decode a full-resolution page.
        if (not size.isValid() or max(size.width(), size.height()) > self.MAX_IMAGE_SIDE
                or size.width() * size.height() > self.MAX_IMAGE_PIXELS):
            return QPixmap()
        reader.setAutoTransform(True)
        reader.setScaledSize(size.scaled(180, 180, Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        if image.isNull():
            return QPixmap()
        pixmap = QPixmap.fromImage(image)
        QPixmapCache.insert(key, pixmap)
        return pixmap

    @staticmethod
    def _placeholder(painter, rect, color):
        """Small folded sheet, drawn with the same muted stroke as the text."""
        x, y = rect.center().x() - 12, rect.center().y() - 17
        sheet = QPainterPath()
        sheet.moveTo(x, y)
        sheet.lineTo(x + 16, y)
        sheet.lineTo(x + 24, y + 8)
        sheet.lineTo(x + 24, y + 34)
        sheet.lineTo(x, y + 34)
        sheet.closeSubpath()
        sheet.moveTo(x + 16, y)
        sheet.lineTo(x + 16, y + 8)
        sheet.lineTo(x + 24, y + 8)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 1.2))
        painter.drawPath(sheet)
        for offset in (17, 23):
            painter.drawLine(int(x + 6), int(y + offset), int(x + 18), int(y + offset))

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        if opt.rect.isEmpty():
            return
        enabled = bool(opt.state & QStyle.StateFlag.State_Enabled)
        group = (QPalette.ColorGroup.Disabled if not enabled else
                 QPalette.ColorGroup.Active if opt.state & QStyle.StateFlag.State_Active
                 else QPalette.ColorGroup.Inactive)
        base = opt.palette.color(group, QPalette.ColorRole.Base)
        text = opt.palette.color(group, QPalette.ColorRole.Text)
        accent = opt.palette.color(group, QPalette.ColorRole.Highlight)
        dark = base.lightnessF() < 0.5
        tokens = archive_tokens(dark=dark)
        muted = QColor(tokens["muted"]) if enabled else text
        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        surface = base
        if selected:
            surface = QColor(tokens["selection"]) if enabled else _blend(accent, base, 0.11)
        card = QRectF(opt.rect).adjusted(4, 3, -4, -3)

        painter.save()
        try:
            painter.setClipRect(opt.rect)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.fillRect(opt.rect, base)
            painter.setBrush(surface)
            if selected:
                painter.setPen(QPen(_blend(accent, base, 0.48), 1))
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                if enabled and opt.state & QStyle.StateFlag.State_MouseOver:
                    painter.setBrush(QColor(tokens["hover"]))
            painter.drawRoundedRect(card, 6, 6)

            thumb_width, thumb_height = (58, 80) if opt.rect.width() < 260 else (70, 90)
            thumb = QRectF(opt.rect.x() + 14,
                           opt.rect.y() + (opt.rect.height() - thumb_height) / 2,
                           thumb_width, thumb_height)
            painter.setBrush(opt.palette.color(group, QPalette.ColorRole.AlternateBase))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(thumb, 3, 3)
            pixmap = self._thumbnail(index.data(THUMBNAIL_ROLE))
            if pixmap.isNull():
                self._placeholder(painter, thumb, muted)
            else:
                fitted = QSize(pixmap.width(), pixmap.height()).scaled(
                    thumb_width, thumb_height, Qt.AspectRatioMode.KeepAspectRatio
                )
                target = QRectF(0, 0, fitted.width(), fitted.height())
                target.moveCenter(thumb.center())
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                painter.drawPixmap(target, pixmap, QRectF(pixmap.rect()))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                outline = QColor(Qt.GlobalColor.white if dark else Qt.GlobalColor.black)
                outline.setAlphaF(0.1)
                painter.setPen(QPen(outline, 1))
                painter.drawRect(target.adjusted(0.5, 0.5, -0.5, -0.5))

            available = opt.rect.right() - (thumb.right() + 14) - 14
            if available > 0:
                title, _, status = str(index.data(Qt.ItemDataRole.DisplayRole) or "").partition(
                    "\n"
                )
                number = re.match(r"^(\d+)\s+(.+)$", title)
                font = QFont(opt.font)
                small = QFont(font)
                if small.pointSizeF() > 0:
                    small.setPointSizeF(max(10.5, small.pointSizeF() - 1))
                elif small.pixelSize() > 0:
                    small.setPixelSize(max(14, small.pixelSize() - 1))
                left = thumb.right() + 14

                def draw_line(label, top, line_font, color):
                    metrics = QFontMetrics(line_font)
                    height = max(20, metrics.height())
                    rect = QRectF(left, opt.rect.y() + top, available, height)
                    painter.setFont(line_font)
                    painter.setPen(color)
                    label = metrics.elidedText(label, Qt.TextElideMode.ElideRight, int(available))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignLeft |
                                     Qt.AlignmentFlag.AlignVCenter, label)

                if number:
                    draw_line(number.group(1), 21, small, muted)
                    title = number.group(2)
                font.setWeight(QFont.Weight.DemiBold)
                draw_line(title, 45 if number else 33, font, text)
                state = index.data(STATE_ROLE)
                status_color = muted
                if enabled:
                    if state == "pending":
                        status_color = _blend(accent, text, 0.8)
                    elif state in ("review", "error"):
                        status_color = QColor(tokens["warning" if state == "review" else "error"])
                draw_line(status.strip().replace("\n", " · "), 73, small, status_color)

            if opt.state & QStyle.StateFlag.State_HasFocus:
                focus = QStyleOptionFocusRect()
                focus.rect = card.adjusted(2, 2, -2, -2).toRect()
                focus.state = opt.state | QStyle.StateFlag.State_KeyboardFocusChange
                focus.palette = opt.palette
                focus.backgroundColor = surface
                style = opt.widget.style() if opt.widget else QApplication.style()
                # Fusion fills the focus rect; confine it to the perimeter so
                # keyboard focus cannot wash over the supplied document pixels.
                perimeter = QPainterPath()
                perimeter.addRect(QRectF(focus.rect))
                perimeter.addRect(QRectF(focus.rect).adjusted(2, 2, -2, -2))
                painter.save()
                painter.setClipPath(perimeter, Qt.ClipOperation.IntersectClip)
                style.drawPrimitive(QStyle.PrimitiveElement.PE_FrameFocusRect,
                                    focus, painter, opt.widget)
                painter.restore()
        finally:
            painter.restore()


# Descriptive alias for callers that used the initial implementation name.
PageItemDelegate = PageDelegate
