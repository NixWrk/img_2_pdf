"""Prepare book photographs outside the document, then review before appending."""

import json
import queue
import threading
from concurrent.futures import CancelledError
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

from uniscan.application.controller import _atomic_json
from uniscan.export.safety import protect_originals, register_import_sources
from uniscan.io.loaders import imread_unicode
from uniscan.ui.qt_canvas import ImageCanvas


_NOTES = {
    "placed": "Already framed page.",
    "single_page": "Single page. Check the margins.",
    "check_gutter": "Check the split at the binding for missing text.",
    "check_table_direction": "Check the reading direction of the table.",
    "check_outline": "Check the page outline for clipped edges.",
    "crowded_edge": "Writing may be close to the cut.",
    "low_contrast": "Low contrast. Check faint marks and edges.",
    "missing_edges": "Some page edges were hard to find. Check the margins.",
    "edge_content": "Check for missing text or notes at the edges.",
    "colour_at_fold": "Check coloured marks near the binding.",
    "checked_margins": "Compare the margins with the photograph.",
    "missing_detail": "Compare fine details with the photograph.",
    "resolution_or_aspect": "Check the image resolution and page proportions.",
    "incomplete_surface": "Check that the entire page is visible.",
    "invalid_grid": "The page shape was unclear. Check the full frame.",
    "folded_grid": "The page shape was unclear. Check the full frame.",
    "ambiguous_spread": "Uncertain split. Check whether the image contains two pages.",
    "support_occlusion": "Part of the page may be covered.",
}


def _fresh_folder(parent):
    folder = parent / "Book proofs"
    number = 1
    while folder.exists() or folder.is_symlink():
        number += 1
        folder = parent / f"Book proofs ({number})"
    return folder


def _read_report(folder, inputs, count):
    records = json.loads((folder / "review.json").read_text(encoding="utf-8"))
    pages = []
    rows = []
    for group, (source, record) in enumerate(zip(inputs, records, strict=True)):
        if record["input"] != source.name or not record["pages"]:
            raise ValueError("The review report does not match the selected photographs.")
        reason = record["review"]
        note = _NOTES.get(reason, f"Check this photograph for {reason.replace('_', ' ')}.")
        if record["drafts"]:
            note += " The proof PDF keeps the full frame. Check both draft pages before using them."
        for key in ("pages", "drafts"):
            draft = key == "drafts"
            for number, name in enumerate(record[key], 1):
                path = folder / name
                expected = folder / "drafts" if draft else folder
                if path.resolve().parent != expected or path.suffix != ".png" or not path.is_file():
                    raise ValueError(f"Invalid or missing proof image: {name}")
                if not draft:
                    pages.append(path)
                title = f"Draft {number}" if draft else f"Page {len(pages)}"
                check = bool(record["drafts"]) or reason not in {"placed", "single_page"}
                if check and not draft:
                    title += " · Review"
                rows.append((title, source, path, note, check, group, draft))
    if not pages or len(pages) != count:
        raise ValueError("The review report has an unexpected page count.")
    return pages, rows


def _prepare(inputs, folder, state_dir, options, updates, cancel):
    from uniscan.tools.photo_proofs import photo_proofs

    def progress(index, total):
        if cancel.is_set():
            raise CancelledError
        updates.put((index, total))

    if folder.is_symlink() or folder.parent.resolve() != folder.parent:
        raise ValueError("The output location changed. Choose a folder again.")
    protect_originals(state_dir, folder, directory=True)
    register_import_sources(state_dir, inputs, write_json=_atomic_json)
    count = photo_proofs(inputs, folder, progress=progress, **options)
    return _read_report(folder, inputs, count)


class PhotoBookDialog(QDialog):
    def __init__(self, window, inputs):
        super().__init__(window)
        self.setWindowTitle("Import book photographs")
        self.resize(560, 400)
        self._executor = window._preview_executor
        self._state_dir = window.controller.state_dir
        self._cancel = threading.Event()
        self._updates = queue.SimpleQueue()
        self._job = self._preview = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._poll)
        self.pages = []
        self._layout = QVBoxLayout(self)
        self.mode = QComboBox()
        self.mode.setAccessibleName("Photograph type")
        self.mode.addItem(
            "Camera photos — detect pages, split spreads and straighten both axes",
            {"placed": False},
        )
        self.mode.addItem("Already framed pages — keep geometry fixed", {"placed": True})
        self.mode.addItem(
            "Already framed pages — check tilt and curvature", {"placed": True, "relevel": True}
        )
        self._layout.addWidget(self.mode)
        self.heading = QLabel("Drag photographs into reading order.")
        self.heading.setWordWrap(True)
        self._layout.addWidget(self.heading)
        self.images = QListWidget()
        self.images.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.images.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.images.setSpacing(3)
        self.images.setAccessibleName("Photographs in reading order")
        self.images.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        for path in inputs:
            item = QListWidgetItem(path.name, self.images)
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(str(path))
        self._body = QHBoxLayout()
        self._body.addWidget(self.images, 1)
        self._layout.addLayout(self._body, 1)
        self.note = QLabel("Create PNG pages and a PDF in a new folder. Originals stay intact.")
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setWordWrap(True)
        self._layout.addWidget(self.note)
        self.progress = QProgressBar()
        self.progress.setRange(0, len(inputs) + 1)
        self.progress.hide()
        self._layout.addWidget(self.progress)
        location = QHBoxLayout()
        self._layout.addLayout(location)
        self.location = QLineEdit()
        self.location.setAccessibleName("New output folder")
        self.location.setReadOnly(True)
        self.location.setText(str(_fresh_folder(inputs[0].parent.resolve())))
        location.addWidget(self.location)
        self.browse = QPushButton("Change folder…")
        self.browse.clicked.connect(self._choose_parent)
        location.addWidget(self.browse)
        self._actions = QHBoxLayout()
        self._layout.addLayout(self._actions)
        self._actions.addStretch()
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self.reject)
        self._actions.addWidget(self.cancel)
        self.proceed = QPushButton("Prepare pages")
        self.proceed.setProperty("primary", True)
        self.proceed.setDefault(True)
        self.proceed.clicked.connect(self._start)
        self._actions.addWidget(self.proceed)

    def _choose_parent(self):
        parent = QFileDialog.getExistingDirectory(
            self, "Choose where to create the new folder", str(Path(self.location.text()).parent)
        )
        if parent:
            self.location.setText(str(_fresh_folder(Path(parent).resolve())))

    def _start(self):
        if self.pages:
            self.accept()
            return
        self.inputs = [
            self.images.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.images.count())
        ]
        self.folder = Path(self.location.text())
        for control in (self.mode, self.images, self.browse, self.proceed):
            control.setEnabled(False)
        self.note.setText("Preparing photographs…")
        self.progress.setValue(0)
        self.progress.show()
        options = self.mode.currentData()
        self.placed = options["placed"]
        self._job = self._executor.submit(
            _prepare,
            self.inputs,
            self.folder,
            self._state_dir,
            options,
            self._updates,
            self._cancel,
        )
        self._timer.start(50)

    def reject(self):
        if self._job is not None:
            if self.cancel.isEnabled():
                self._cancel.set()
                self._job.cancel()
                self.cancel.setEnabled(False)
                self.note.setText("Cancelling after the current photograph…")
            return
        super().reject()

    def done(self, result):
        self._timer.stop()
        if self._preview is not None:
            self._preview.cancel()
        super().done(result)

    def _poll(self):
        if self._preview is not None:
            if self._preview.done():
                self._timer.stop()
                try:
                    for canvas, pixels in zip(self._canvases, self._preview.result(), strict=True):
                        canvas.set_image(pixels)
                except Exception as exc:
                    self.note.setText(f"{self.note.text()} Preview unavailable. {exc}")
                self._preview = None
            return
        while not self._updates.empty():
            index, total = self._updates.get()
            self.progress.setValue(index - 1)
            if index > total:
                self.note.setText("Creating PDF…")
                self.cancel.setEnabled(False)
            elif not self._cancel.is_set():
                self.note.setText(f"Photograph {index} of {total} · {self.inputs[index - 1].name}")
        if not self._job.done():
            return
        self._timer.stop()
        job, self._job = self._job, None
        self.progress.hide()
        self.cancel.setEnabled(True)
        try:
            self.pages, rows = job.result()
        except CancelledError:
            self.reject()
        except Exception as exc:
            self._cancel.clear()
            self.note.setText(f"Could not prepare pages. {exc}")
            for control in (self.mode, self.images, self.browse, self.proceed):
                control.setEnabled(True)
        else:
            self._review(rows)

    def _review(self, rows):
        self.setWindowTitle("Review book photographs")
        self.resize(min(1080, self.parent().width()), min(680, self.parent().height()))
        self.move(self.parent().geometry().center() - self.rect().center())
        self.mode.hide()
        self.browse.hide()
        count = len(self.pages)
        self.heading.setText(
            f"PDF ready · {count} page{'s' if count != 1 else ''}. Compare cuts with the originals. "
            "The editor keeps each original so you can restore it and adjust boundaries or split later."
        )
        self.images.clear()
        self.images.setEnabled(True)
        self.images.setDragDropMode(QListWidget.DragDropMode.NoDragDrop)
        self.images.setAccessibleName("Proof pages and draft cuts")
        self._rows = rows
        self._has_drafts = {row[5] for row in rows if row[6]}
        self._chosen = set()
        self._originals = set()
        self.use_original = QCheckBox("Edit this photograph from the original in the editor")
        self.use_original.clicked.connect(self._select_original)
        self._layout.insertWidget(self._layout.indexOf(self.note) + 1, self.use_original)
        self.use_drafts = QCheckBox("Use draft cuts instead of the full frame in the editor")
        self.use_drafts.clicked.connect(self._select_drafts)
        self._layout.insertWidget(self._layout.indexOf(self.note) + 1, self.use_drafts)
        first_check = None
        for index, (title, source, path, note, check, group, draft) in enumerate(rows):
            if check and first_check is None:
                first_check = index
            item = QListWidgetItem(f"{title}\n{source.name}", self.images)
            item.setToolTip(f"{source.name} → {path.name}\n{note}")
            item.setData(Qt.ItemDataRole.UserRole, index)
        self._refresh_selection()
        self._canvases = []
        self._caption = QLabel()
        for caption in (QLabel("Original photograph"), self._caption):
            column = QVBoxLayout()
            self._body.addLayout(column, 2)
            column.addWidget(caption)
            canvas = ImageCanvas(fit_margin=4)
            canvas.setAccessibleName(caption.text() or "Proof or draft")
            canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            column.addWidget(canvas, 1)
            self._canvases.append(canvas)
        self.images.currentItemChanged.connect(self._compare)
        self.images.setCurrentRow(first_check or 0)
        for title, path in (("Open PDF", self.folder / "proofs.pdf"), ("Open folder", self.folder)):
            button = QPushButton(title)
            button.clicked.connect(lambda _, path=path: self._open(path))
            self._actions.insertWidget(0, button)
        self.cancel.setText("Close")
        self.proceed.setText("Add pages to editor")
        self.proceed.setEnabled(True)
        self.images.setFocus()

    def _select_original(self, enabled):
        group = self._rows[self.images.currentRow()][5]
        if enabled:
            self._originals.add(group)
        else:
            self._originals.discard(group)
        self.use_drafts.setEnabled(not enabled)
        self._refresh_selection()

    def _select_drafts(self, enabled):
        group = self._rows[self.images.currentRow()][5]
        if enabled:
            self._chosen.add(group)
        else:
            self._chosen.discard(group)
        self._refresh_selection()

    def _refresh_selection(self):
        self.pages = []
        self.photo_groups = []
        added = set()
        for index, (title, source, path, _, _, group, draft) in enumerate(self._rows):
            if group in self._originals:
                if group not in added:
                    self.pages.append(source)
                    self.photo_groups.append((None, 1))
                    added.add(group)
                self.images.item(index).setText(f"{title} · Editing original\n{source.name}")
                continue
            include = draft == (group in self._chosen)
            if include:
                self.pages.append(path)
                if group not in added:
                    self.photo_groups.append((source, 1))
                    added.add(group)
                else:
                    self.photo_groups[-1] = (source, self.photo_groups[-1][1] + 1)
            if group in self._has_drafts:
                state = "Editor" if include else "Excluded"
                self.images.item(index).setText(f"{title} · {state}\n{source.name}")
            else:
                self.images.item(index).setText(f"{title}\n{source.name}")

    def _compare(self, item):
        if item is None:
            return
        title, source, path, note, _, group, _ = self._rows[item.data(Qt.ItemDataRole.UserRole)]
        self.use_drafts.setVisible(group in self._has_drafts)
        self.use_original.setChecked(group in self._originals)
        self.use_drafts.setEnabled(group not in self._originals)
        self.use_drafts.setChecked(group in self._chosen)
        self._caption.setText(title)
        self.note.setText(f"{path.name} · {note}")
        if self._preview is not None:
            self._preview.cancel()
        for canvas in self._canvases:
            canvas.clear()
        self._preview = self._executor.submit(
            lambda: (imread_unicode(source), imread_unicode(path))
        )
        self._timer.start(30)

    def _open(self, path):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.note.setText(f"Could not open {path}")
