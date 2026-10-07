"""Portable document workspace. Qt owns presentation, application owns document state."""

from __future__ import annotations

import queue
import json
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, QSize
from PySide6.QtGui import QAction, QImage, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSplitter, QStackedWidget, QTabBar, QDialog, QDialogButtonBox,
    QTabWidget, QToolBar, QVBoxLayout, QWidget,
)

from uniscan.application.controller import ApplicationController
from uniscan.application.document_workspace import DocumentWorkspace
from uniscan.application.stage_workflow import STAGES, stage_preview_requests, stage_status
from uniscan.core.dewarp import DewarpModel
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.io.loaders import IMG_EXTS, PDF_EXTS, imread_unicode
from uniscan.session import default_autosave_path
from uniscan.ui.qt_canvas import ImageCanvas
from uniscan.ui.qt_capture import QtCaptureWidget
from uniscan.ui.qt_theme import apply_theme
from uniscan.ui.qt_icons import icon
from uniscan.ui.qt_page_delegate import PageDelegate, THUMBNAIL_ROLE, STATE_ROLE


STAGE_TITLES = ["Boundaries", "Spread", "Orientation", "Page waves", "Deskew",
                "Lighting", "Cleanup", "Layout", "Result"]


class UniScanWindow(QMainWindow):
    def __init__(self, controller=None):
        super().__init__()
        self.controller = controller or ApplicationController(default_autosave_path().parent)
        self.workspace = DocumentWorkspace(self.controller.session)
        self._loading = False
        self._selected_ids = self.controller.selected_ids.copy()
        self._known_ids = {entry.entry_id for entry in self.controller.session.entries}
        self._row_signature = None
        self._preview_generation = 0
        self._preview_cancel = threading.Event()
        self._preview_results = queue.SimpleQueue()
        self._preview_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="page-preview")
        self._retake_id = None
        self._view_states = OrderedDict()
        self._canvas_keys = {"before": None, "after": None}
        self._preview_target = None
        self._region_editing = False
        self.setWindowTitle("UniScan")
        self.resize(1360, 860)
        self.setMinimumSize(1000, 680)
        self.setAcceptDrops(True)
        self._build()
        apply_theme(QApplication.instance())
        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start(80)
        self._edit_timer = QTimer(self)
        self._edit_timer.setSingleShot(True)
        self._edit_timer.setInterval(350)
        self._edit_timer.timeout.connect(self._process_selected)
        self._refresh_document()

    def _build(self):
        toolbar = QToolBar("Document", self)
        toolbar.setMovable(False)
        toolbar.setObjectName("documentToolbar")
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setIconSize(QSize(20, 20))
        self.addToolBar(toolbar)
        brand = QLabel("UniScan")
        brand.setObjectName("brand")
        toolbar.addWidget(brand)
        toolbar.addSeparator()
        for title, callback, shortcut in (
            ("Add files", self.add_files, QKeySequence.StandardKey.Open),
            ("Add folder", self.add_folder, "Ctrl+Shift+O"),
            ("Paste", self.paste, QKeySequence.StandardKey.Paste),
            ("Camera", lambda: self.tabs.setCurrentIndex(1), "Ctrl+Shift+C"),
        ):
            action = toolbar.addAction(title)
            action.setIcon(icon({"Add files": "document", "Add folder": "folder",
                                 "Camera": "camera"}.get(title, "document")))
            toolbar.widgetForAction(action).setProperty("iconName", {
                "Add files": "document", "Add folder": "folder", "Camera": "camera"}.get(title, "document"))
            action.triggered.connect(callback)
            action.setShortcut(QKeySequence(shortcut))
        toolbar.addSeparator()
        self.export_action = toolbar.addAction("Export PDF")
        self.export_action.setIcon(icon("export"))
        toolbar.widgetForAction(self.export_action).setObjectName("primaryAction")
        toolbar.widgetForAction(self.export_action).setProperty("iconName", "export")
        toolbar.widgetForAction(self.export_action).setProperty("iconPrimary", True)
        self.export_action.triggered.connect(self.export_pdf)
        self.export_action.setShortcut(QKeySequence("Ctrl+E"))
        self.export_images_action = toolbar.addAction("Export images")
        self.export_images_action.triggered.connect(self.export_images)
        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().Policy.Expanding, spacer.sizePolicy().Policy.Preferred)
        toolbar.insertWidget(self.export_action, spacer)
        self.theme = QComboBox()
        self.theme.addItems(["Light", "Dark"])
        self.theme.currentTextChanged.connect(
            lambda value: apply_theme(QApplication.instance(), dark=value == "Dark"))
        toolbar.addWidget(self.theme)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("workspaceTabs")
        self.setCentralWidget(self.tabs)
        document = QWidget()
        document.setObjectName("documentPage")
        self.tabs.addTab(document, "Workspace")
        self.capture = QtCaptureWidget(on_pages=self._camera_pages,
                                      on_status=self._set_status)
        self.capture.retakeCancelled.connect(self._cancel_retake)
        self.tabs.addTab(self.capture, "Camera")
        self.tabs.currentChanged.connect(self._tab_changed)
        root = QVBoxLayout(document)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.stages = QTabBar()
        self.stages.setObjectName("stageNavigation")
        self.stages.setExpanding(True)
        self.stages.setUsesScrollButtons(True)
        for label in STAGE_TITLES:
            self.stages.addTab(label)
        self.stages.setCurrentIndex(len(STAGES) - 1)
        self.stages.currentChanged.connect(self._stage_changed)
        root.addWidget(self.stages)
        self.recovery_banner = QPushButton("Review unverified edits recovered from the previous interface")
        self.recovery_banner.clicked.connect(self._review_legacy_recovery)
        root.addWidget(self.recovery_banner)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)
        rail = QWidget()
        rail.setMinimumWidth(240)
        rail.setObjectName("pageRail")
        rail_layout = QVBoxLayout(rail)
        self.acquisition_layout = rail_layout
        rail_layout.setContentsMargins(16, 20, 12, 12)
        rail_layout.setSpacing(12)
        rail_title = QLabel("Pages")
        rail_title.setObjectName("panelHeading")
        rail_layout.addWidget(rail_title)
        self.page_count = QLabel("No pages")
        rail_layout.addWidget(self.page_count)
        self.filter = QComboBox()
        self.filter.addItems(["All pages", "Needs review", "Custom settings"])
        self.filter.currentIndexChanged.connect(self._filter_changed)
        rail_layout.addWidget(self.filter)
        self.pages = QListWidget()
        self.pages.setObjectName("pageList")
        self.pages.setItemDelegate(PageDelegate(self.pages))
        self.pages.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pages.setSpacing(5)
        self.pages.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.pages.itemSelectionChanged.connect(self._selection_changed)
        rail_layout.addWidget(self.pages, 1)
        rail_actions = QHBoxLayout()
        for text, callback in (("Up", lambda: self._move(-1)),
                               ("Down", lambda: self._move(1)), ("Delete", self._delete)):
            button = QPushButton(text)
            button.clicked.connect(callback)
            rail_actions.addWidget(button)
        rail_layout.addLayout(rail_actions)
        delete = QAction(self.pages)
        delete.setShortcut(QKeySequence.StandardKey.Delete)
        delete.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        delete.triggered.connect(self._delete)
        self.pages.addAction(delete)
        splitter.addWidget(rail)

        center = QWidget()
        center.setObjectName("editorArea")
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        preview_toolbar = QWidget()
        preview_toolbar.setObjectName("previewToolbar")
        preview_bar = QHBoxLayout(preview_toolbar)
        preview_bar.setContentsMargins(20, 12, 16, 12)
        self.page_title = QLabel("Start your document")
        preview_bar.addWidget(self.page_title, 1)
        self.view_mode = QComboBox()
        self.view_mode.addItems(["Stage output", "Stage input", "Compare"])
        self.view_mode.currentTextChanged.connect(lambda _value: self._request_preview())
        preview_bar.addWidget(self.view_mode)
        fit = QPushButton("Fit")
        fit.setIcon(icon("fit"))
        fit.setProperty("iconName", "fit")
        fit.clicked.connect(lambda: (self.before.fit_image(), self.after.fit_image()))
        preview_bar.addWidget(fit)
        center_layout.addWidget(preview_toolbar)
        preview_feedback = QHBoxLayout()
        self.preview_note = QLabel("")
        self.preview_note.setWordWrap(True)
        self.preview_note.setMinimumHeight(30)
        self.preview_note.setContentsMargins(20, 0, 12, 0)
        preview_feedback.addWidget(self.preview_note, 1)
        self.preview_retry = QPushButton("Retry preview")
        self.preview_retry.clicked.connect(self._request_preview)
        self.preview_retry.hide()
        preview_feedback.addWidget(self.preview_retry)
        center_layout.addLayout(preview_feedback)
        self.center_stack = QStackedWidget()
        center_layout.addWidget(self.center_stack, 1)
        empty = QWidget()
        empty.setObjectName("emptyState")
        empty_layout = QVBoxLayout(empty)
        empty_layout.addStretch()
        title = QLabel("Photos, scans, PDF or a connected camera")
        title.setObjectName("emptyHeading")
        title.setWordWrap(True)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(title)
        for text, callback in (("Add files", self.add_files), ("Add a folder", self.add_folder),
                               ("Capture with a camera", lambda: self.tabs.setCurrentIndex(1))):
            button = QPushButton(text)
            if text == "Add files":
                button.setProperty("primary", True)
            button.setMaximumWidth(280)
            button.clicked.connect(callback)
            empty_layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignHCenter)
        hint = QLabel("Drop files here or paste from the clipboard")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(hint)
        empty_layout.addStretch()
        self.center_stack.addWidget(empty)
        self.preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.before = ImageCanvas()
        self.after = ImageCanvas()
        self.before.setObjectName("pageCanvas")
        self.after.setObjectName("pageCanvas")
        self.before.setToolTip("Input to this stage · Ctrl+wheel to zoom · Space+drag to pan")
        self.after.setToolTip("Output of this stage · Ctrl+wheel to zoom · Space+drag to pan")
        self.preview_splitter.addWidget(self.before)
        self.preview_splitter.addWidget(self.after)
        self.center_stack.addWidget(self.preview_splitter)
        self.before.cornersChanged.connect(self._corners_changed)
        self.before.curvesChanged.connect(self._curves_changed)
        self.before.regionChanged.connect(self._region_changed)
        self.before.geometryRejected.connect(self._set_status)
        splitter.addWidget(center)

        scroll = QScrollArea()
        scroll.setObjectName("inspectorScroll")
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(300)
        scroll.setMaximumWidth(360)
        inspector = QWidget()
        inspector.setObjectName("inspector")
        self.inspector_layout = QVBoxLayout(inspector)
        self.inspector_layout.setContentsMargins(20, 22, 20, 16)
        self.inspector_layout.setSpacing(12)
        self.stage_title = QLabel("Result")
        self.stage_title.setObjectName("inspectorHeading")
        font = self.stage_title.font()
        font.setPointSize(font.pointSize() + 3)
        font.setBold(True)
        self.stage_title.setFont(font)
        self.inspector_layout.addWidget(self.stage_title)
        self.stage_state = QLabel("Choose a page")
        self.stage_state.setObjectName("stageState")
        self.stage_state.setWordWrap(True)
        self.inspector_layout.addWidget(self.stage_state)
        self.export_status = QLabel()
        self.export_status.setObjectName("scopeNote")
        self.export_status.setWordWrap(True)
        self.inspector_layout.addWidget(self.export_status)
        self.export_review = QPushButton("Review export issues")
        self.export_review.clicked.connect(self._show_export_issues)
        self.inspector_layout.addWidget(self.export_review)
        self.scope = QLabel("Edits affect the current page")
        self.scope.setObjectName("scopeNote")
        self.scope.setWordWrap(True)
        self.inspector_layout.addWidget(self.scope)
        modes = QHBoxLayout()
        self.auto_button = QPushButton("Recalculate")
        self.auto_button.setToolTip("Reprocess this page using saved settings; manual corrections are kept")
        self.auto_button.clicked.connect(self._recalculate_stage)
        self.off_button = QPushButton("Disable")
        self.off_button.clicked.connect(lambda: self._stage_intent(False))
        modes.addWidget(self.auto_button)
        modes.addWidget(self.off_button)
        self.inspector_layout.addLayout(modes)
        self.reset_button = QPushButton("Reset this stage to automatic")
        self.reset_button.clicked.connect(lambda: self._stage_intent(True))
        self.inspector_layout.addWidget(self.reset_button)
        self.undo_button = QPushButton("Undo last page edit")
        self.undo_button.clicked.connect(self._undo_edit)
        self.undo_button.setToolTip("Undo recipe and split-position edits in this session; source replacements are not undone")
        self.inspector_layout.addWidget(self.undo_button)
        self.undo_action = QAction("Undo last page edit", self)
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.triggered.connect(self._undo_edit)
        self.addAction(self.undo_action)
        self.stage_controls = QWidget()
        self.stage_form = QFormLayout(self.stage_controls)
        self.stage_form.setVerticalSpacing(14)
        self.stage_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.stage_form.setContentsMargins(0, 0, 0, 0)
        self.inspector_layout.addWidget(self.stage_controls)
        self.retry = QPushButton("Retry changes")
        self.retry.clicked.connect(self._process_selected)
        self.inspector_layout.addWidget(self.retry)
        self.discard = QPushButton("Discard pending changes")
        self.discard.clicked.connect(self._discard_changes)
        self.inspector_layout.addWidget(self.discard)
        self.advanced_toggle = QPushButton("More options")
        self.advanced_toggle.setCheckable(True)
        self.advanced_toggle.toggled.connect(self._advanced_changed)
        self.inspector_layout.addWidget(self.advanced_toggle)
        self.advanced = QWidget()
        advanced_layout = QVBoxLayout(self.advanced)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        self.stage_advanced_form = QFormLayout()
        self.stage_advanced_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        advanced_layout.addLayout(self.stage_advanced_form)
        self.inspector_layout.addWidget(self.advanced)
        self.advanced.hide()
        self.batch_panel = QWidget()
        batch_layout = QVBoxLayout(self.batch_panel)
        batch_layout.setContentsMargins(0, 12, 0, 0)
        batch_layout.addWidget(QLabel("Batch actions"))
        self.batch_process = QPushButton("Process selected pages")
        self.batch_process.clicked.connect(self._process_automatically)
        batch_layout.addWidget(self.batch_process)
        self.batch_source_label = QLabel("Settings source")
        batch_layout.addWidget(self.batch_source_label)
        self.batch_source = QComboBox()
        self.batch_source.setAccessibleName("Page supplying stage settings")
        self.batch_source.currentIndexChanged.connect(self._update_batch_summary)
        batch_layout.addWidget(self.batch_source)
        self.batch_scope = QComboBox()
        self.batch_scope.addItems(["Selected pages", "All pages"])
        self.batch_scope.currentIndexChanged.connect(self._update_batch_summary)
        batch_layout.addWidget(self.batch_scope)
        self.batch_summary = QLabel()
        self.batch_summary.setWordWrap(True)
        batch_layout.addWidget(self.batch_summary)
        self.batch_copy = QPushButton("Copy stage settings")
        self.batch_copy.clicked.connect(self._copy_stage)
        batch_layout.addWidget(self.batch_copy)
        self.inspector_layout.addWidget(self.batch_panel)
        self.inspector_layout.addStretch()
        scroll.setWidget(inspector)
        splitter.addWidget(scroll)
        splitter.setSizes([260, 800, 300])
        splitter.setCollapsible(0, True)
        splitter.setCollapsible(1, False)
        self.cancel_button = QPushButton("Cancel task")
        self.cancel_button.clicked.connect(lambda: self.controller.cancel())
        self.statusBar().addPermanentWidget(self.cancel_button)
        self._build_stage_controls()

    @property
    def active_stage(self):
        return STAGES[self.stages.currentIndex()].key

    def _entry(self):
        if len(self._selected_ids) != 1:
            return None
        return next((entry for entry in self.controller.session.entries
                     if entry.entry_id == self._selected_ids[0]), None)

    def _recipe(self, entry):
        return self.controller.drafts.get(entry.entry_id) or (
            entry.committed_processing.recipe.to_request() if entry.committed_processing
            else PageProcessingRequest())

    def _set_status(self, message):
        self.statusBar().showMessage(str(message))

    def _safe(self, callback):
        try:
            return callback()
        except Exception as exc:
            self._set_status(str(exc))
            QMessageBox.warning(self, "UniScan", str(exc))
            return False

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add photos, scans or PDF", "", "Documents (*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)")
        if paths:
            self._safe(lambda: self.controller.import_paths([Path(path) for path in paths]))

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Add folder")
        if folder:
            self._safe(lambda: self.controller.import_paths([Path(folder)]))

    def paste(self):
        clipboard = QApplication.clipboard()
        mime = clipboard.mimeData()
        if mime.hasUrls():
            paths = [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()]
            self._safe(lambda: self.controller.import_paths(paths))
        elif mime.hasImage():
            image = clipboard.image().convertToFormat(QImage.Format.Format_RGB888)
            data = np.frombuffer(image.bits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
            rgb = data[:, :image.width() * 3].reshape(image.height(), image.width(), 3)
            self._safe(lambda: self._add_new_images([("Pasted image", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))]))
        else:
            self._set_status("The clipboard has no image or local files")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = []
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.is_dir():
                paths.append(path)
            elif path.suffix.lower() in IMG_EXTS | PDF_EXTS:
                paths.append(path)
        if paths:
            self._safe(lambda: self.controller.import_paths(paths))
            event.acceptProposedAction()

    def _add_new_images(self, items):
        self.controller.add_images(items)
        # Frame publication is the acknowledgement boundary. UI refresh errors
        # must not make the camera retry an already published batch.
        self._safe(self._refresh_document)
        return True

    def _camera_pages(self, items):
        if self._retake_id:
            if len(items) != 1:
                raise ValueError("Retake accepts exactly one frame. Use normal capture to add a series.")
            identity = self._retake_id
            # Let the camera retain the frame if publication fails. Clear intent only
            # after replace_source has committed; processing can then be retried separately.
            self.controller.replace_source(identity, items[0][1])
            self._retake_id = None
            self._safe(lambda: self.capture.set_retake_target(None))
            self._invalidate_page_views(identity)
            self._safe(lambda: self.controller.process_pages([identity]))
            self._selected_ids = [identity]
            self._safe(lambda: self.controller.select_pages([identity]))
            self.tabs.setCurrentIndex(0)
            self._safe(self._refresh_document)
            return True
        return self._add_new_images(items)

    def _cancel_retake(self):
        if self.capture.has_pending_delivery:
            self._set_status("Retry adding or discard the captured frame before cancelling retake.")
            return
        self._retake_id = None
        self.capture.set_retake_target(None)
        self._set_status("Retake cancelled. New captures will be added as new pages.")

    def _tab_changed(self, index):
        self._flush_edits()
        if index == 0:
            if self._retake_id and not self.capture.has_pending_delivery:
                self._cancel_retake()
        self.capture.set_active(index == 1)

    def _filter_changed(self, index):
        self._flush_edits()
        self.workspace.set_filter(("all", "attention", "custom")[index])
        self._refresh_document()

    def _selection_changed(self):
        if self._loading:
            return
        self._flush_edits()
        self._region_editing = False
        self._selected_ids = [item.data(Qt.ItemDataRole.UserRole) for item in self.pages.selectedItems()]
        self.controller.select_pages(self._selected_ids)
        self._build_stage_controls()
        self._request_preview()

    def _stage_changed(self, _index):
        self._flush_edits()
        self._region_editing = False
        self.controller.active_stage = self.active_stage
        self._build_stage_controls()
        self._request_preview()

    def _flush_edits(self):
        if self._edit_timer.isActive():
            self._edit_timer.stop()
            self._process_selected()

    def _refresh_document(self):
        rows = self.workspace.rows(error_ids=self.controller.errors)
        signature = tuple((row.entry_id, row.document_index, row.name, row.needs_attention,
                           self.controller.session.entries[row.document_index].revision,
                           row.entry_id in self.controller.drafts,
                           row.entry_id in self.controller.pending_splits,
                           self.controller.errors.get(row.entry_id)) for row in rows)
        if signature != self._row_signature:
            self._loading = True
            self.pages.clear()
            for row in rows:
                state = ("Changes need attention" if row.entry_id in self.controller.errors else
                         "Split pending" if row.entry_id in self.controller.pending_splits else
                         "Changes pending" if row.entry_id in self.controller.drafts else
                         "Needs review" if row.needs_attention else "")
                item = QListWidgetItem(f"{row.document_index + 1:03d}  {row.name}" +
                                       (f"\n{state}" if state else ""))
                item.setData(Qt.ItemDataRole.UserRole, row.entry_id)
                item.setToolTip(row.name + (f"\n{state}" if state else ""))
                entry = self.controller.session.entries[row.document_index]
                item.setData(THUMBNAIL_ROLE, str(entry.preview_current_path))
                item.setData(STATE_ROLE, "error" if row.entry_id in self.controller.errors else
                             "pending" if row.entry_id in self.controller.drafts or
                             row.entry_id in self.controller.pending_splits else
                             "review" if row.needs_attention else "ready")
                self.pages.addItem(item)
                item.setSelected(row.entry_id in self._selected_ids)
            self._loading = False
            self._row_signature = signature
            visible_ids = {row.entry_id for row in rows}
            self._selected_ids = [identity for identity in self._selected_ids if identity in visible_ids]
            if not self._selected_ids and rows:
                self.pages.item(0).setSelected(True)
            else:
                self._build_stage_controls()
                self._request_preview()
        count = len(self.controller.session)
        self.page_count.setText(f"{count} pages · {len(rows)} shown")
        self.recovery_banner.setVisible(bool(self.controller.legacy_recovery))
        self.center_stack.setCurrentIndex(1 if count else 0)
        self._update_export_state()
        self._update_batch_controls()
        self.cancel_button.setEnabled(self.controller.busy)

    def _poll(self):
        events = self.controller.poll()
        for event in events:
            if event.message:
                self._set_status(event.message)
        if events:
            self._refresh_document()
            self._update_stage_state()
        while not self._preview_results.empty():
            generation, before, after, error = self._preview_results.get()
            if generation != self._preview_generation:
                continue
            if error:
                self._set_status(f"Preview failed: {error}")
                self.preview_note.setText("Preview could not be updated. Previous image is retained.")
                self.preview_retry.show()
                continue
            for name, pixels in (("before", before), ("after", after)):
                canvas = getattr(self, name)
                same = self._canvas_keys[name] == self._preview_target
                canvas.set_image(pixels, preserve_view=same)
                saved = self._view_states.get((self._preview_target, name))
                if not same and saved is not None:
                    canvas.restore_view_state(saved)
                self._canvas_keys[name] = self._preview_target
            self.preview_note.setText("")
            self.preview_retry.hide()
            self._load_canvas_geometry()
        current_ids = {entry.entry_id for entry in self.controller.session.entries}
        new_ids = current_ids - self._known_ids
        self._known_ids = current_ids
        if new_ids and self.automatic_new.isChecked():
            self._safe(lambda: self.controller.process_pages(tuple(new_ids), automatic=True))
        self._update_export_state()
        self._update_batch_controls()
        self.cancel_button.setEnabled(self.controller.busy)

    def _remember_views(self):
        for name, context in self._canvas_keys.items():
            canvas = getattr(self, name)
            if context is not None and canvas.image_size != (0, 0):
                key = context, name
                self._view_states[key] = canvas.view_state()
                self._view_states.move_to_end(key)
        while len(self._view_states) > 128:
            self._view_states.popitem(last=False)

    def _invalidate_page_views(self, identity):
        for key in tuple(self._view_states):
            if key[0][0] == identity:
                del self._view_states[key]
        for name, key in self._canvas_keys.items():
            if key is not None and key[0] == identity:
                getattr(self, name).clear()
                self._canvas_keys[name] = None

    def _request_preview(self):
        self._preview_cancel.set()
        self._preview_cancel = threading.Event()
        cancelled = self._preview_cancel
        self._preview_generation += 1
        generation = self._preview_generation
        entry = self._entry()
        self._remember_views()
        if entry is None:
            self.before.clear()
            self.after.clear()
            self._canvas_keys = {"before": None, "after": None}
            self._preview_target = None
            self.preview_note.setText("Use Batch actions to process the selection or copy stage settings."
                                      if len(self._selected_ids) > 1 else "")
            self.preview_retry.hide()
            self.page_title.setText(f"{len(self._selected_ids)} pages selected" if len(self._selected_ids) > 1
                                    else "Select one page to inspect or correct")
            return
        self.page_title.setText(f"Page {self.workspace.index_for_id(entry.entry_id) + 1} · {entry.name}")
        stage, mode = self.active_stage, self.view_mode.currentText()
        try:
            target = (entry.entry_id, stage, tuple(self.controller.stage_source_identity(entry.entry_id)))
        except OSError as exc:
            self.before.clear()
            self.after.clear()
            self._canvas_keys = {"before": None, "after": None}
            self._preview_target = None
            self.preview_note.setText(f"Source unavailable: {exc}")
            self.preview_retry.show()
            return
        for name, key in self._canvas_keys.items():
            if key != target:
                getattr(self, name).clear()
                self._canvas_keys[name] = None
        self._preview_target = target
        self.preview_note.setText("Updating preview…")
        self.preview_retry.hide()
        requests = stage_preview_requests(self._recipe(entry), stage)
        # Geometry tools edit source coordinates; the comparison remains processed output.
        source_path = entry.original_path
        editing = stage in {"boundary", "dewarp", "spread"} or (stage == "lighting" and self._region_editing)
        self.before.setVisible(mode != "Stage output" or editing)
        self.after.setVisible(mode != "Stage input")
        if self.before.image_size != (0, 0):
            self._load_canvas_geometry()

        def worker():
            try:
                if cancelled.is_set():
                    return generation, None, None, "Preview cancelled"
                source = imread_unicode(source_path)
                before = process_document_page(
                    source, replace(requests.input, cancel_cb=cancelled.is_set)).image
                after = process_document_page(
                    source, replace(requests.output, cancel_cb=cancelled.is_set)).image
                return generation, before, after, None
            except Exception as exc:
                return generation, None, None, str(exc)

        future = self._preview_executor.submit(worker)
        future.add_done_callback(lambda job: self._preview_results.put(job.result()) if not job.cancelled() else None)

    def _load_canvas_geometry(self):
        entry = self._entry()
        if entry is None:
            return
        request = self._recipe(entry)
        stage = self.active_stage
        self.before.set_mode("corners" if stage == "boundary" else "waves" if stage == "dewarp" else "view")
        corners = request.perspective_points
        if corners is not None:
            width, height = self.before.image_size
            corners = tuple((x / max(1, width - 1), y / max(1, height - 1)) for x, y in corners)
        self.before.set_geometry(
            corners=corners if stage == "boundary" else None,
            curves=request.dewarp_model.control_curves if request.dewarp_model else None)
        self.before.set_split_ratio(self.split_ratio.value() / 100 if stage == "spread" else None)
        if stage == "lighting" and self._region_editing:
            self.before.set_mode("region")
            self.before.set_region(request.shadow_protected_region)

    @staticmethod
    def _clear_form(form):
        while form.rowCount():
            form.removeRow(0)

    def _build_stage_controls(self):
        self._loading = True
        self._clear_form(self.stage_form)
        self._clear_form(self.stage_advanced_form)
        stage = self.active_stage
        self.stage_title.setText(STAGE_TITLES[self.stages.currentIndex()])
        entry = self._entry()
        request = self._recipe(entry) if entry else PageProcessingRequest()
        self.stage_controls.setEnabled(entry is not None or (stage == "result" and bool(self._selected_ids)))
        self.stage_controls.setVisible(entry is not None)
        self.auto_button.setEnabled(entry is not None and stage not in {"spread", "result"})
        self.off_button.setEnabled(entry is not None and stage not in {"spread", "result"})
        self.auto_button.setVisible(entry is not None and stage not in {"spread", "result"})
        self.off_button.setVisible(entry is not None and stage not in {"spread", "result"})
        self.reset_button.setVisible(entry is not None and stage not in {"spread", "result"})
        self.reset_button.setEnabled(entry is not None)
        self.undo_button.setVisible(entry is not None)
        self.advanced_toggle.setVisible(entry is not None)
        self.advanced.setVisible(entry is not None and self.advanced_toggle.isChecked())

        def action(text, callback):
            button = QPushButton(text)
            if text in {"Process selected pages", "Create two pages"}:
                button.setProperty("primary", True)
            button.clicked.connect(callback)
            button.setEnabled(bool(self._selected_ids) if text == "Process selected pages" else entry is not None)
            self.stage_form.addRow(button)
            return button

        def choice(label, value, options, callback, *, advanced=False):
            combo = QComboBox()
            for title, key in options:
                combo.addItem(title, key)
            combo.setCurrentIndex(max(0, combo.findData(value)))
            combo.currentIndexChanged.connect(lambda _index: callback(combo.currentData()))
            (self.stage_advanced_form if advanced else self.stage_form).addRow(label, combo)
            return combo

        def number(label, value, low, high, step, callback):
            spin = QDoubleSpinBox()
            spin.setKeyboardTracking(False)
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setValue(value)
            spin.valueChanged.connect(callback)
            self.stage_form.addRow(label, spin)
            return spin

        if stage == "boundary":
            self.stage_form.addRow(QLabel("Drag the four corners on the source image."))
            action("Keep full source", lambda: self._change(perspective_points=None))
        elif stage == "spread":
            self.split_ratio = number("Split position (%)",
                                     self.controller.pending_splits.get(entry.entry_id, .5) * 100 if entry else 50,
                                     5, 95, 0.5, self._split_position_changed)
            action("Create two pages", self._split)
        elif stage == "orientation":
            choice("Orientation", request.orientation_method, [("Automatic", "auto"), ("Off", "none")],
                   lambda value: self._change(orientation_method=value))
            action("Rotate left", lambda: self._rotate(False))
            action("Rotate right", lambda: self._rotate(True))
        elif stage == "dewarp":
            self.stage_form.addRow(QLabel("Adjust the three curves on the source image."))
            choice("Method", request.dewarp_method,
                   [("Automatic", "auto"), ("UVDoc", "uvdoc"), ("Text lines", "textline"), ("Off", "none")],
                   lambda value: self._change(dewarp_method=value), advanced=True)
        elif stage == "deskew":
            number("Angle (degrees)", request.deskew_angle_degrees or 0, -20, 20, 0.1,
                   lambda value: self._change(deskew_method="manual", deskew_angle_degrees=value))
            choice("Method", request.deskew_method,
                   [("Automatic", "hybrid"), ("Hough lines", "hough"), ("Off", "none")],
                   lambda value: self._change(deskew_method=value), advanced=True)
        elif stage == "lighting":
            number("Correction strength", request.shadow_strength, 0, 1, 0.05,
                   lambda value: self._change(shadow_strength=value))
            action("Protect an area", self._protect_region)
            action("Clear protected area", lambda: self._change(shadow_protected_region=None))
            choice("Method", request.shadow_method,
                   [("Automatic", "auto"), ("Classical", "classical"), ("DocShadow", "docshadow"), ("Off", "none")],
                   lambda value: self._change(shadow_method=value), advanced=True)
        elif stage == "cleanup":
            choice("Output", request.postprocess_name,
                   [("Original color", "None"), ("Sharpen", "Sharpen"),
                    ("Grayscale", "Grayscale"), ("Black and white", "Black and White")],
                   lambda value: self._change(postprocess_name=value))
            settings = request.preprocess_settings or PreprocessSettings()
            number("Contrast", settings.contrast, 0.5, 2.5, 0.05,
                   lambda value: self._change_preprocess(contrast=value))
            number("Brightness", settings.brightness, -80, 80, 1,
                   lambda value: self._change_preprocess(brightness=int(value)))
            number("Denoise", settings.denoise, 0, 15, 1,
                   lambda value: self._change_preprocess(denoise=int(value)))
            choice("Binarization", settings.binarization_method,
                   [("None", "none"), ("Otsu", "otsu"), ("Sauvola", "sauvola"), ("Wolf", "wolf")],
                   lambda value: self._change_preprocess(binarization_method=value), advanced=True)
            choice("Despeckle", settings.despeckle_strength,
                   [("None", "none"), ("Light", "light"), ("Medium", "medium"), ("Strong", "strong")],
                   lambda value: self._change_preprocess(despeckle_strength=value), advanced=True)
        elif stage == "layout":
            choice("Paper", request.page_layout,
                   [("Keep source", "none"), ("A4", "a4"), ("Letter", "letter")],
                   lambda value: self._change(page_layout=value))
            number("Margins (mm)", request.page_margin_mm, 0, 40, 1,
                   lambda value: self._change(page_margin_mm=value))
            number("Output DPI", request.page_dpi, 72, 1200, 25,
                   lambda value: self._change(page_dpi=int(value)))
            choice("Horizontal position", request.horizontal_alignment,
                   [("Left", "left"), ("Center", "center"), ("Right", "right")],
                   lambda value: self._change(horizontal_alignment=value), advanced=True)
            choice("Vertical position", request.vertical_alignment,
                   [("Top", "top"), ("Center", "center"), ("Bottom", "bottom")],
                   lambda value: self._change(vertical_alignment=value), advanced=True)
        else:
            action("Process selected pages", self._process_automatically)
            action("Replace from file", self._replace_from_file)
            action("Retake with camera", self._retake)
        # Persistent acquisition preference stays visible regardless of stage.
        if not hasattr(self, "automatic_new"):
            self.automatic_new = QCheckBox("Automatic processing")
            self.automatic_new.setToolTip("Automatically process newly imported or captured pages")
            self.automatic_new.setChecked(True)
            self.acquisition_layout.insertWidget(3, self.automatic_new)
        self._loading = False
        for label in self.stage_controls.findChildren(QLabel):
            label.setWordWrap(True)
        self._update_stage_state()
        self._update_batch_controls()

    def _update_stage_state(self):
        entry = self._entry()
        failed = bool(entry and entry.entry_id in self.controller.errors)
        pending = bool(entry and entry.entry_id in self.controller.drafts)
        self.retry.setText("Retry changes" if failed else "Apply pending changes")
        self.retry.setVisible(failed or (pending and not self.controller.busy))
        self.discard.setVisible(bool(entry and (entry.entry_id in self.controller.drafts or
                                               entry.entry_id in self.controller.pending_splits)))
        can_undo = bool(entry and self.controller.can_undo(entry.entry_id))
        self.undo_button.setEnabled(can_undo)
        self.undo_action.setEnabled(can_undo)
        self._update_export_state()
        if entry is None:
            self.stage_state.setText(f"{len(self._selected_ids)} pages selected"
                                     if len(self._selected_ids) > 1 else "Choose one page to inspect this stage")
            self.scope.hide()
            return
        self.scope.show()
        self.scope.setText("Edits affect the current page")
        summary = stage_status(
            self.active_stage, self._recipe(entry),
            entry.committed_processing.diagnostics if entry.committed_processing else None,
            crop_state=entry.crop_state, pending=entry.entry_id in self.controller.drafts,
            error=self.controller.errors.get(entry.entry_id))
        state_text = {"pending": "Changes pending" if pending else "Needs review",
                      "applied": "Applied", "not needed": "No correction needed",
                      "rejected": "Correction not applied", "edited": "Manually adjusted",
                      "off": "Disabled", "error": "Needs attention"}[summary.status]
        detail = {"crop_missing": "Set the page edges or keep the full image.",
                  "crop_proposed": "Check the proposed page corners.",
                  "disabled": "", "already_upright": "The page is already upright.",
                  "no_shadow_detected": "No shadow was detected.",
                  "angle_below_threshold": "The page is already straight."}.get(
                      summary.detail, summary.detail.replace("_", " "))
        self.stage_state.setText(state_text + (f"\n{detail}" if detail else ""))
        if self.active_stage == "spread" and entry.entry_id in self.controller.pending_splits:
            self.stage_state.setText("Split position saved. Create two pages or discard this change.")

    def _advanced_changed(self, checked):
        self.advanced.setVisible(checked)
        self.advanced_toggle.setText("Fewer options" if checked else "More options")

    def _change(self, **fields):
        if self._loading:
            return
        entry = self._entry()
        if entry is None:
            return
        request = replace(self._recipe(entry), **fields)
        if self._safe(lambda: self.controller.set_stage_recipe(entry.entry_id, request)) is not False:
            self._edit_timer.start()
            self._update_stage_state()
            self._request_preview()

    def _change_preprocess(self, **fields):
        entry = self._entry()
        if entry is not None:
            settings = self._recipe(entry).preprocess_settings or PreprocessSettings()
            self._change(preprocess_settings=replace(settings, **fields))

    def _stage_intent(self, automatic):
        entry = self._entry()
        if entry is None:
            return
        if automatic and QMessageBox.question(
            self, "Reset stage settings",
            f"Reset {self.stage_title.text()} for page {self.workspace.index_for_id(entry.entry_id) + 1}?\n"
            "Manual settings for this stage will be removed. Other stages are kept.\n"
            "You can undo this change during the current session.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Yes:
            return
        self._edit_timer.stop()
        method = self.controller.reset_stage if automatic else self.controller.disable_stage
        if self._safe(lambda: method(entry.entry_id, self.active_stage)) is not False:
            self._process_selected()
        self._build_stage_controls()

    def _recalculate_stage(self):
        self._edit_timer.stop()
        self._process_selected()

    def _undo_edit(self):
        entry = self._entry()
        if entry is None:
            return
        self._edit_timer.stop()
        if self._safe(lambda: self.controller.undo_edit(entry.entry_id)):
            if (entry.entry_id in self.controller.drafts
                    and entry.entry_id not in self.controller.pending_splits):
                self._safe(lambda: self.controller.process_pages([entry.entry_id]))
            self._build_stage_controls()
            self._request_preview()

    def _process_selected(self):
        if self._selected_ids:
            self._safe(lambda: self.controller.process_pages(tuple(self._selected_ids)))

    def _discard_changes(self):
        self._edit_timer.stop()
        self._safe(lambda: self.controller.discard_drafts(tuple(self._selected_ids)))
        self._build_stage_controls()
        self._request_preview()

    def _review_legacy_recovery(self):
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Recovered edits need review")
        dialog.setText("Some previous edits could not be matched safely to their source pages.")
        dialog.setInformativeText(
            "Export is paused. Review the details before discarding these unverified edits. "
            f"The original recovery file will remain at {self.controller.legacy_drafts_path}.")
        dialog.setDetailedText(json.dumps(self.controller.legacy_recovery, ensure_ascii=False, indent=2))
        dialog.setStandardButtons(QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if dialog.exec() == QMessageBox.StandardButton.Discard:
            self._safe(self.controller.discard_legacy_recovery)
            self._refresh_document()

    def _split_position_changed(self, value):
        if not self._loading and self._entry() is not None:
            self._safe(lambda: self.controller.set_split_position(self._entry().entry_id, value / 100))
            self.before.set_split_ratio(value / 100)
            self._update_stage_state()

    def _process_automatically(self):
        if self._selected_ids and not self.controller.busy:
            self._safe(lambda: self.controller.process_pages(tuple(self._selected_ids), automatic=True))

    def _corners_changed(self, points):
        if self.active_stage == "boundary":
            width, height = self.before.image_size
            self._change(perspective_points=tuple((x * (width - 1), y * (height - 1))
                                                  for x, y in points))

    def _curves_changed(self, curves):
        if self.active_stage != "dewarp":
            return
        model = curves if isinstance(curves, DewarpModel) else DewarpModel(
            method="textline", source="user", control_points=curves["control_points"],
            control_curves=curves["control_curves"])
        self._change(dewarp_method="textline", dewarp_model=model)

    def _region_changed(self, region):
        if self.active_stage == "lighting":
            self._change(shadow_protected_region=tuple(region))

    def _protect_region(self):
        entry = self._entry()
        if entry:
            self._region_editing = True
            self._request_preview()
            self._set_status("Drag a rectangle on the source image to protect that area")

    def _update_batch_controls(self):
        entries = self.controller.session.entries
        signature = tuple((page.entry_id, page.name) for page in entries), tuple(self._selected_ids)
        if getattr(self, "_batch_signature", None) != signature:
            previous = self.batch_source.currentData()
            self.batch_source.blockSignals(True)
            self.batch_source.clear()
            for index, page in enumerate(entries):
                self.batch_source.addItem(f"{index + 1} · {page.name}", page.entry_id)
            wanted = previous or (self._selected_ids[0] if self._selected_ids else None)
            self.batch_source.setCurrentIndex(max(0, self.batch_source.findData(wanted)))
            self.batch_source.blockSignals(False)
            self._batch_signature = signature
        self.batch_process.setText(f"Process selected pages ({len(self._selected_ids)})")
        self.batch_process.setToolTip("Process each selected page using its own saved settings; manual corrections are kept")
        self.batch_process.setEnabled(bool(self._selected_ids) and not self.controller.busy)
        self._update_batch_summary()
        self.batch_panel.setVisible(bool(entries))

    def _batch_targets(self):
        source_id = self.batch_source.currentData()
        ids = self.workspace.targets(self._selected_ids, all_pages=self.batch_scope.currentIndex() == 1)
        return tuple(identity for identity in ids if identity != source_id)

    def _update_batch_summary(self, *_args):
        if not hasattr(self, "batch_copy"):
            return
        reusable = self.active_stage not in {"boundary", "spread", "result"}
        source_id = self.batch_source.currentData()
        targets = self._batch_targets()
        visible = {row.entry_id for row in self.workspace.rows(error_ids=self.controller.errors)}
        hidden = sum(identity not in visible for identity in targets)
        source_index = self.workspace.index_for_id(source_id) if source_id else None
        self.batch_summary.setText(
            f"Copy {self.stage_title.text()} from page {source_index + 1} to {len(targets)} page(s)."
            + (f" {hidden} target page(s) are hidden by the filter." if hidden else "")
            + " Only this stage's settings are replaced."
            if reusable and source_index is not None else
            "Choose a reusable stage. Boundaries, splitting and Result are not copied."
        )
        self.batch_copy.setEnabled(bool(source_id and targets and reusable) and not self.controller.busy)
        for widget in (self.batch_source_label, self.batch_source, self.batch_scope, self.batch_copy):
            widget.setVisible(reusable)
        self.batch_source.setEnabled(reusable and not self.controller.busy)
        self.batch_scope.setEnabled(not self.controller.busy)
        self.batch_source.setToolTip(self.batch_source.currentText())

    def _copy_stage(self):
        from uniscan.application.stage_workflow import override_stage_request
        source_id = self.batch_source.currentData()
        entry = next((page for page in self.controller.session.entries if page.entry_id == source_id), None)
        if entry is None or self.active_stage in {"boundary", "spread", "result"}:
            self._set_status("Choose a reusable stage and its source page")
            return
        ids = self._batch_targets()
        if not ids or self.controller.busy:
            return
        if QMessageBox.question(
            self, "Copy stage settings", self.batch_summary.text() + "\nContinue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Yes:
            return
        self._edit_timer.stop()
        source = self._recipe(entry)
        for page in self.controller.session.entries:
            if page.entry_id in ids:
                if self._safe(lambda page=page: self.controller.set_stage_recipe(
                    page.entry_id, override_stage_request(self._recipe(page), source, self.active_stage))) is False:
                    self._refresh_document()
                    return
        self._safe(lambda: self.controller.process_pages(ids))
        self._refresh_document()

    def _update_export_state(self):
        blockers = self.controller.export_blockers()
        enabled = self.controller.can_export
        signature = blockers, tuple(page.entry_id for page in self.controller.session.entries), enabled
        if getattr(self, "_export_signature", None) == signature:
            return
        self._export_signature = signature
        self.export_action.setEnabled(enabled)
        self.export_images_action.setEnabled(enabled)
        identities = {issue.entry_id for issue in blockers if issue.entry_id is not None}
        if enabled:
            text = "Ready to export"
        elif not self.controller.session.entries:
            text = "Add pages before exporting"
        else:
            parts = []
            if self.controller.busy:
                parts.append("Task running")
            if identities:
                parts.append(f"{len(identities)} page(s) need changes resolved")
            if self.controller.legacy_recovery:
                parts.append("Recovered edits need review")
            text = "Export paused: " + (" · ".join(parts) or "Document unavailable")
        self.export_status.setText(text)
        self.export_review.setVisible(bool(blockers) and bool(self.controller.session.entries))
        indices = {page.entry_id: index + 1 for index, page in enumerate(self.controller.session.entries)}
        details = "\n".join(
            f"Page {indices[issue.entry_id]}: {issue.message}"
            if issue.entry_id in indices else issue.message for issue in blockers
        )
        self.export_status.setToolTip(details)
        self.export_action.setToolTip(text + ("\n" + details if details else ""))
        self.export_images_action.setToolTip(self.export_action.toolTip())

    def _export_issue_text(self, issue):
        if issue.entry_id is not None:
            index = self.workspace.index_for_id(issue.entry_id)
            if index is not None:
                return f"Page {index + 1}: {issue.message}"
        return issue.message

    def _show_export_issues(self):
        blockers = self.controller.export_blockers()
        if not blockers:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Resolve export issues")
        dialog.resize(560, 360)
        layout = QVBoxLayout(dialog)
        help_text = QLabel("Open an affected page to apply, retry or discard its pending changes. "
                           "For running tasks, wait or use Cancel task in the workspace.")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        issues = QListWidget()
        for issue in blockers:
            item = QListWidgetItem(self._export_issue_text(issue))
            item.setData(Qt.ItemDataRole.UserRole, issue)
            item.setToolTip(item.text())
            issues.addItem(item)
        layout.addWidget(issues)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        navigate = buttons.addButton("Open selected issue", QDialogButtonBox.ButtonRole.ActionRole)
        buttons.rejected.connect(dialog.reject)

        def open_selected():
            item = issues.currentItem()
            if item and self._focus_export_issue(item.data(Qt.ItemDataRole.UserRole)):
                dialog.accept()

        def update_navigation():
            item = issues.currentItem()
            issue = item.data(Qt.ItemDataRole.UserRole) if item else None
            navigate.setEnabled(bool(issue and (issue.entry_id or issue.code.startswith("legacy"))))

        navigate.clicked.connect(open_selected)
        issues.itemDoubleClicked.connect(lambda _item: open_selected())
        issues.currentItemChanged.connect(lambda *_args: update_navigation())
        if issues.count():
            issues.setCurrentRow(0)
        layout.addWidget(buttons)
        dialog.exec()

    def _focus_export_issue(self, issue):
        if issue.code.startswith("legacy") and self.controller.legacy_recovery:
            self._review_legacy_recovery()
            return True
        if issue.entry_id is None:
            return False
        if not any(page.entry_id == issue.entry_id for page in self.controller.session.entries):
            return False
        self._flush_edits()
        self.tabs.setCurrentIndex(0)
        self.filter.setCurrentIndex(0)
        self._loading = True
        self.pages.clearSelection()
        for row in range(self.pages.count()):
            item = self.pages.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == issue.entry_id:
                item.setSelected(True)
                self.pages.setCurrentItem(item)
                self.pages.scrollToItem(item)
        self._loading = False
        self._selected_ids = [issue.entry_id]
        self.controller.select_pages(self._selected_ids)
        self._region_editing = False
        stage = "spread" if issue.entry_id in self.controller.pending_splits else "result"
        self.stages.blockSignals(True)
        self.stages.setCurrentIndex(next(i for i, definition in enumerate(STAGES) if definition.key == stage))
        self.stages.blockSignals(False)
        self.controller.active_stage = stage
        self._build_stage_controls()
        self._request_preview()
        return True

    def _split(self):
        entry = self._entry()
        if entry is None:
            return
        self._safe(lambda: self.controller.split_page(
            entry.entry_id, self.split_ratio.value() / 100))
        self._refresh_document()

    def _rotate(self, clockwise):
        entry = self._entry()
        if entry:
            rotated = cv2.rotate(entry.original_image, cv2.ROTATE_90_CLOCKWISE if clockwise
                                 else cv2.ROTATE_90_COUNTERCLOCKWISE)
            self._safe(lambda: self.controller.replace_source(entry.entry_id, rotated))
            self._safe(lambda: self.controller.process_pages([entry.entry_id]))
            self._refresh_document()

    def _replace_from_file(self):
        from uniscan.io.loaders import imread_unicode
        entry = self._entry()
        if entry is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Replace page", "", "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)")
        if path:
            self._safe(lambda: self.controller.replace_source(entry.entry_id, imread_unicode(Path(path))))
            self._safe(lambda: self.controller.process_pages([entry.entry_id]))
            self._refresh_document()

    def _retake(self):
        if self.capture.has_pending_delivery:
            self.tabs.setCurrentIndex(1)
            self._set_status("Retry adding or discard the captured frame before choosing another page to replace.")
            return
        entry = self._entry()
        if entry:
            self._flush_edits()
            self._retake_id = entry.entry_id
            self.capture.set_retake_target(
                f"Page {self.workspace.index_for_id(entry.entry_id) + 1} · {entry.name}",
                str(entry.preview_current_path),
            )
            self.tabs.setCurrentIndex(1)
            self._set_status("The next capture will replace the selected page")

    def _delete(self):
        if self._retake_id in self._selected_ids and self.capture.has_pending_delivery:
            self.tabs.setCurrentIndex(1)
            self._set_status("Retry adding or discard the captured frame before deleting its target page.")
            return
        if self._selected_ids:
            if QMessageBox.question(self, "Delete pages", f"Remove {len(self._selected_ids)} selected pages?") == QMessageBox.StandardButton.Yes:
                self._edit_timer.stop()
                self._safe(lambda: self.controller.delete_pages(self._selected_ids))
                self._refresh_document()

    def _move(self, distance):
        ids = self._selected_ids.copy()
        indices = self.workspace.indices_for_ids(ids)
        if not indices:
            return
        index = min(indices) - 1 if distance < 0 else max(indices) + 1
        if 0 <= index < len(self.controller.session):
            target = self.controller.session.entries[index].entry_id
            self._safe(lambda: self.controller.reorder(ids, target, after=distance > 0))
            self._refresh_document()

    def export_pdf(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export PDF", "document.pdf", "PDF (*.pdf)")
        if path:
            layout_dpis = {self._recipe(entry).page_dpi for entry in self.controller.session.entries
                           if self._recipe(entry).page_layout != "none"}
            preferred = next(iter(layout_dpis)) if len(layout_dpis) == 1 else 300
            dpi, accepted = QInputDialog.getInt(self, "Export PDF", "Resolution (DPI)",
                                               preferred, 72, 1200)
            if accepted:
                self._safe(lambda: self.controller.export_pdf(Path(path), dpi=dpi))

    def export_images(self):
        path = QFileDialog.getExistingDirectory(self, "Export page images")
        if path:
            self._safe(lambda: self.controller.export_images(Path(path)))

    def closeEvent(self, event):
        if self.capture.has_pending_delivery and QMessageBox.question(
            self, "Captured pages not yet added",
            "A captured batch has not been added to the document. Closing will discard those frames.\n"
            "Return to Camera to retry, or discard and close.",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) != QMessageBox.StandardButton.Discard:
            event.ignore()
            return
        self._flush_edits()
        self._poll_timer.stop()
        self._edit_timer.stop()
        self._preview_cancel.set()
        self._preview_executor.shutdown(wait=False, cancel_futures=True)
        self.capture.shutdown()
        self.controller.close()
        event.accept()


def run_app():
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("UniScan")
    apply_theme(app)
    try:
        window = UniScanWindow()
    except Exception as exc:
        print(f"UniScan startup failed: {exc}", file=sys.stderr)
        return 2
    window.show()
    return app.exec()
