"""Page quality warnings shared by the workspace and both export flows."""

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from uniscan.application.document_workspace import needs_attention
from uniscan.core.book_review import POSSIBLE_CONTENT_LOSS_REASON, RESIDUAL_BINDING_REASON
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
BOOK_REASONS = {RESIDUAL_BINDING_REASON, POSSIBLE_CONTENT_LOSS_REASON}
LAYOUT_REASONS = {LOW_RESOLUTION_REASON}
_REASONS = {
    LOW_RESOLUTION_REASON: "Low resolution. Enlarging the page cannot restore missing strokes. Check fine text or rescan.",
    RESIDUAL_BINDING_REASON: "A dark strip or corner from the binding may remain at the page edge.",
    POSSIBLE_CONTENT_LOSS_REASON: "Cleanup may have faded or removed text or handwritten marks.",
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


class ExportDialog(QDialog):
    """Keep warnings and optional PDF settings in one keyboard-accessible decision."""

    def __init__(self, parent, title, warnings, *, selected=None, skipped=0, review_only=False):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.review_id = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        self.form = QFormLayout()
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        buttons.rejected.connect(self.reject)
        if warnings:
            self.resize(620, 320)
            count = sum(len(page.reasons) for page in warnings)
            heading = (
                f"{count} quality warning{'s' if count != 1 else ''} on "
                f"{len(warnings)} page{'s' if len(warnings) != 1 else ''}"
            )
            summary = QLabel(heading)
            summary.setObjectName("panelHeading")
            summary.setWordWrap(True)
            layout.addWidget(summary)
            hint = "Select a page to compare the original with the result and make corrections."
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
            pages.setFocus()

            def compare():
                item = pages.currentItem()
                if item is not None:
                    self.review_id = item.data(Qt.ItemDataRole.UserRole)
                    self.reject()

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
