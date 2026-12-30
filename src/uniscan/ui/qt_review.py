"""Page quality warnings shared by the workspace and both export flows."""

from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from uniscan.application.document_workspace import needs_attention
from uniscan.io.loaders import imread_unicode
from uniscan.ui.qt_canvas import ImageCanvas
from uniscan.core.book_review import (
    LIMITED_CLEANUP_REASON,
    POSSIBLE_CONTENT_LOSS_REASON,
    RESIDUAL_BINDING_REASON,
)
from uniscan.core.layout import LOW_RESOLUTION_REASON
from uniscan.core.boundary_review import (
    AMBIGUOUS_SPREAD_REASON,
    BOUNDARY_NOT_DETECTED_REASON,
    CONTENT_OUTSIDE_BOUNDARY_REASON,
    EMPTY_OUTPUT_REASON,
    LARGE_DARK_BORDER_REASON,
)

RECOVERY_NOTE = "Saved result could not be verified. Review the page and reprocess it."
SPREAD_REASONS = {AMBIGUOUS_SPREAD_REASON, "spread_restored"}
BOOK_REASONS = {RESIDUAL_BINDING_REASON, POSSIBLE_CONTENT_LOSS_REASON, LIMITED_CLEANUP_REASON}
LAYOUT_REASONS = {LOW_RESOLUTION_REASON}
_REASONS = {
    "geometry_uncertain": "The straightening angle may be too large. Check text lines.",
    "protected_content": "Check fine details and faint marks against the original.",
    "orientation_uncertain": "Check which way up the page should be.",
    "boundary_axis_changed": "The crop changed the page axis. Check rotation and corners.",
    "background_edges": "Ignored a possible background angle. Check the direction of the text.",
    LOW_RESOLUTION_REASON: "Low resolution. Enlarging the page cannot restore missing strokes. Check fine text or rescan.",
    RESIDUAL_BINDING_REASON: "A dark strip or corner from the binding may remain at the page edge.",
    POSSIBLE_CONTENT_LOSS_REASON: "Cleanup may have faded or removed text or handwritten marks.",
    LIMITED_CLEANUP_REASON: "Cleanup was reduced to protect faint strokes. Compare text and notes with the original.",
    "spread_restored": "The original spread was restored. Keep it whole or adjust the split.",
    AMBIGUOUS_SPREAD_REASON: (
        "The image was kept whole. A possible split could cut through a table or text."
    ),
    CONTENT_OUTSIDE_BOUNDARY_REASON: "The suggested crop may cut off text or marks.",
    BOUNDARY_NOT_DETECTED_REASON: "Page edges could not be detected. Check the margins.",
    LARGE_DARK_BORDER_REASON: "A large dark area touches the page edge.",
    EMPTY_OUTPUT_REASON: "The suggested crop produced an empty image.",
}


def review_reasons(entry):
    messages = [RECOVERY_NOTE] if entry.recovery_required else []
    for reason in dict.fromkeys(entry.review_reasons):
        reason = reason.strip()
        if reason:
            messages.append(
                _REASONS.get(reason, f"Check this page for {reason.replace('_', ' ')}.")
            )
    return tuple(messages) or ("Check edges for missing marks.",)


def review_note(entry):
    return " ".join(review_reasons(entry))


@dataclass(frozen=True)
class PageWarning:
    entry_id: str
    number: int
    name: str
    reasons: tuple[str, ...]


def quality_warnings(session):
    # Use document positions even with a filter or a gap from partial recovery.
    # Recovery failures require a separate decision and can never be overridden here.
    return tuple(
        PageWarning(entry.entry_id, number, entry.name, review_reasons(entry))
        for number, entry in zip(session.available_page_numbers, session.entries, strict=True)
        if not entry.recovery_required and needs_attention(entry)
    )


_CORRECTIONS = {
    "orientation_uncertain": "orientation",
    "boundary_axis_changed": "boundary",
    "geometry_uncertain": "deskew",
    "protected_content": "lighting",
    "background_edges": "deskew",
    LARGE_DARK_BORDER_REASON: "boundary",
}


def _match_detail_points(sample, other, points):
    """Approximate the same print location after cropping, rotation and layout."""
    detector = cv2.ORB_create(nfeatures=1200)

    def features(image):
        scale = min(1.0, 960 / max(image.shape[:2]))
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        keys, data = detector.detectAndCompute(small, None)
        return np.float32([key.pt for key in keys]), data, np.float32(small.shape[1::-1])

    a, da, sa = features(sample)
    b, db, sb = features(other)
    if min(len(a), len(b)) < 16:
        return points
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    matches = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(matches) < 12:
        return points
    src = a[[m.queryIdx for m in matches]]
    dst = b[[m.trainIdx for m in matches]]
    matrix, good = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=5)
    if matrix is None or good.sum() < max(10, len(matches) * 0.5):
        return points
    if np.min(np.ptp(src[good.ravel() > 0] / sa, axis=0)) < 0.2:
        return points
    mapped = (np.float32(points) * sa @ matrix[:, :2].T + matrix[:, 2]) / sb
    return np.clip(mapped, 0, 1).tolist()


def _read_comparison(original, current, reasons):
    before, after = imread_unicode(original), imread_unicode(current)
    if before is None or after is None:
        raise OSError("Preview unavailable")
    # Warnings are page-level. Rank candidate regions, without assuming registration.
    edge = bool(
        reasons
        & {
            "background_edges",
            LARGE_DARK_BORDER_REASON,
            RESIDUAL_BINDING_REASON,
            CONTENT_OUTSIDE_BOUNDARY_REASON,
        }
    )
    inspect_source = reasons & {
        CONTENT_OUTSIDE_BOUNDARY_REASON,
        POSSIBLE_CONTENT_LOSS_REASON,
        "protected_content",
    }
    sample = before if inspect_source else after
    gray = cv2.cvtColor(
        cv2.resize(sample, (300, 300), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    scores = 255 - gray if edge else cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S))
    tiles = scores.reshape(5, 60, 5, 60).mean(axis=(1, 3))
    if edge:
        tiles[1:-1, 1:-1] = -1
    spots = []
    for i in np.argsort(-tiles.ravel(), kind="stable"):
        if tiles.flat[i] <= 0:
            continue
        x, y = i % 5 * 60, i // 5 * 60
        # Centre on visible ink rather than on the surrounding white margin.
        m = cv2.moments(scores[y : y + 60, x : x + 60])
        spots.append(((x + m["m10"] / m["m00"] + 0.5) / 300, (y + m["m01"] / m["m00"] + 0.5) / 300))
    if not spots:
        spots = [(0.5, 0.5)]
    mapped = _match_detail_points(sample, after if inspect_source else before, spots)
    spots = list(zip(spots, mapped)) if inspect_source else list(zip(mapped, spots))
    return before, after, spots


class ExportDialog(QDialog):
    """Keep warnings and optional PDF settings in one keyboard-accessible decision."""

    def __init__(self, parent, title, warnings, *, selected=None, skipped=0, review_only=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.review_id = None
        self.review_stage = "result"
        self.keep_original = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        self.form = QFormLayout()
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        if warnings:
            room = parent.screen().availableGeometry()
            self.resize(min(880, room.width() - 40), min(760, room.height() - 60))
            count = sum(len(page.reasons) for page in warnings)
            heading = (
                f"{count} quality warning{'s' if count != 1 else ''} on "
                f"{len(warnings)} page{'s' if len(warnings) != 1 else ''}"
            )
            summary = QLabel(heading)
            summary.setObjectName("panelHeading")
            summary.setWordWrap(True)
            layout.addWidget(summary)
            hint = "Suggested areas only. Drag to pan and scroll to zoom each view."
            if skipped:
                hint += f" Partial export skips {skipped} unavailable page{'s' if skipped != 1 else ''}."
            guidance = QLabel(hint)
            guidance.setWordWrap(True)
            layout.addWidget(guidance)
            pages = QListWidget()
            pages.setAccessibleName(heading)
            pages.setAccessibleDescription(hint)
            pages.setWordWrap(True)
            pages.setAlternatingRowColors(True)
            pages.setTextElideMode(Qt.TextElideMode.ElideNone)
            pages.setResizeMode(QListWidget.ResizeMode.Adjust)
            pages.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
            pages.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            pages.setSpacing(4)
            initial_row = 0
            for row, page in enumerate(warnings):
                item = QListWidgetItem(f"Page {page.number}   {' '.join(page.reasons)}")
                item.setData(Qt.ItemDataRole.UserRole, page.entry_id)
                item.setData(Qt.ItemDataRole.AccessibleDescriptionRole, page.name)
                item.setToolTip(page.name)
                pages.addItem(item)
                if page.entry_id == selected:
                    initial_row = row
            pages.setCurrentRow(initial_row)
            layout.addWidget(pages, 1)
            self._add_preview(layout, pages, parent)
            pages.setFocus()

            def compare():
                item = pages.currentItem()
                if item is not None:
                    self.review_id = item.data(Qt.ItemDataRole.UserRole)
                    reasons = parent.controller.entry(self.review_id).review_reasons
                    self.review_stage = next(
                        (stage for key, stage in _CORRECTIONS.items() if key in reasons), "result"
                    )
                    self.reject()

            def keep():
                self.keep_original = True
                compare()

            original = buttons.addButton("Keep original", QDialogButtonBox.ButtonRole.ActionRole)
            original.setToolTip(
                "Replace all edits on this page with its original pixels and return to review."
            )
            original.setAutoDefault(False)
            original.clicked.connect(keep)
            review = buttons.addButton("Compare and edit", QDialogButtonBox.ButtonRole.ActionRole)
            review.setProperty("primary", True)
            review.setDefault(True)
            review.clicked.connect(compare)
            pages.itemActivated.connect(compare)
        if not review_only:
            proceed = buttons.addButton(
                "Export anyway…" if warnings else "Choose file…",
                QDialogButtonBox.ButtonRole.AcceptRole,
            )
            proceed.setAutoDefault(not warnings)
            proceed.clicked.connect(self.accept)
        layout.addLayout(self.form)
        layout.addWidget(buttons)

    def _add_preview(self, layout, pages, window):
        controls = QHBoxLayout()
        status = QLabel()
        controls.addWidget(status, 1)
        fit = QPushButton("Full page")
        detail = QPushButton("Next detail")
        for button in (fit, detail):
            button.setAutoDefault(False)
            controls.addWidget(button)
        layout.addLayout(controls)
        pair = QHBoxLayout()
        layout.addLayout(pair, 2)
        canvases = []
        for title in ("Original", "Processed"):
            column = QVBoxLayout()
            pair.addLayout(column, 1)
            column.addWidget(QLabel(title))
            canvas = ImageCanvas(fit_margin=4)
            canvas.setAccessibleName(title)
            canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            canvas.setMinimumHeight(90)
            column.addWidget(canvas, 1)
            canvases.append(canvas)

        future = None
        spots = []
        index = 0
        overview = False
        timer = QTimer(self)

        def full_page():
            for canvas in canvases:
                canvas.fit_image()
            status.setText("Full page")

        def next_detail():
            nonlocal index
            # Leave more context towards the interior on both previews.
            ax, ay = spots[index][0]
            for canvas, (x, y) in zip(canvases, spots[index], strict=True):
                w, h = canvas.image_size
                vw, vh = canvas.width(), canvas.height()
                scale = min(8, max(vw / w, vh / h) * 1.65)
                origin = tuple(
                    min(0, max(view - length, view * (0.2 + 0.6 * anchor) - pos * length))
                    for view, length, pos, anchor in (
                        (vw, w * scale, x, ax),
                        (vh, h * scale, y, ay),
                    )
                )
                canvas.restore_view_state(
                    dict(size=(w, h), scale=scale, origin=origin, fitted=False)
                )
            status.setText(f"Suggested detail {index + 1} of {len(spots)}")
            index = (index + 1) % len(spots)

        def cancel():
            timer.stop()
            if future is not None:
                future.cancel()

        def select(item):
            nonlocal future, overview
            cancel()
            for canvas in canvases:
                canvas.clear()
            fit.setEnabled(False)
            detail.setEnabled(False)
            status.setText("Loading…")
            entry = window.controller.entry(item.data(Qt.ItemDataRole.UserRole))
            reasons = set(entry.review_reasons)
            overview = bool(
                reasons
                & (
                    SPREAD_REASONS
                    | {
                        "orientation_uncertain",
                        "boundary_axis_changed",
                        "geometry_uncertain",
                        "background_edges",
                    }
                )
            )
            future = window._preview_executor.submit(
                _read_comparison, entry.original_path, entry.current_path, reasons
            )
            timer.start(25)

        def display():
            nonlocal spots, index, future
            if not future.done():
                return
            timer.stop()
            try:
                before, after, spots = future.result()
                canvases[0].set_image(before)
                canvases[1].set_image(after)
            except Exception as exc:
                status.setText("Preview unavailable")
                status.setToolTip(str(exc))
                return
            finally:
                future = None
            index = 0
            fit.setEnabled(True)
            detail.setEnabled(True)
            if overview:
                full_page()
            else:
                next_detail()

        timer.timeout.connect(display)
        self.finished.connect(cancel)
        pages.currentItemChanged.connect(select)
        fit.clicked.connect(full_page)
        detail.clicked.connect(next_detail)
        select(pages.currentItem())
