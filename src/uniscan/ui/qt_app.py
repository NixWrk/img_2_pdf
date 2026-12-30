"""Portable document workspace. Qt owns presentation, application owns document state."""

from __future__ import annotations

import queue
import json
import sys
import threading
from bisect import bisect_left
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, QSize
from PySide6.QtGui import QAction, QIcon, QImage, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QDialog,
    QDialogButtonBox,
    QSizePolicy,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import uniscan
from uniscan.application.controller import ApplicationController
from uniscan.application.document_workspace import DocumentWorkspace, needs_attention
from uniscan.application.stage_workflow import STAGES, stage_preview_requests, stage_status
from uniscan.core.boundary_review import AMBIGUOUS_SPREAD_REASON
from uniscan.core.cleanup import (
    BINARIZATION_FIXED,
    BINARIZATION_NONE,
    DESPECKLE_CONSERVATIVE,
    DESPECKLE_NONE,
    DESPECKLE_NORMAL,
    DESPECKLE_STRONG,
)
from uniscan.core.dewarp import DewarpModel
from uniscan.session.photo_binding import bind_photo
from uniscan.core.layout import auto_resolution_limits
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.core.spread import detect_spread_gutter
from uniscan.io.loaders import IMG_EXTS, PDF_EXTS, imread_unicode
from uniscan.session import default_state_dir
from uniscan.ui.qt_canvas import ImageCanvas
from uniscan.ui.qt_capture import QtCaptureWidget
from uniscan.ui.qt_theme import apply_theme
from uniscan.ui.qt_icons import icon, scanner_mark
from uniscan.ui.qt_page_delegate import PageDelegate, THUMBNAIL_ROLE, STATE_ROLE
from uniscan.ui.qt_photo_book import PhotoBookDialog
from uniscan.ui.qt_review import (
    BOOK_REASONS,
    LAYOUT_REASONS,
    RECOVERY_NOTE as _RECOVERY_NOTE,
    SPREAD_REASONS,
    ExportDialog,
    quality_warnings,
    review_note as _review_note,
)


STAGE_TITLES = [
    "Boundaries",
    "Spread",
    "Orientation",
    "Page waves",
    "Deskew",
    "Lighting",
    "Cleanup",
    "Layout",
    "Result",
]

_OUTPUT_STYLES = (
    ("Natural", "None"),
    ("Clean text", "Clean Text"),
    ("Book", "Book"),
    ("Black & white", "Black and White"),
)


def _output_style(request):
    # A manual threshold can turn even the unmodified colour mode into binary output.
    settings = request.preprocess_settings
    if (
        request.postprocess_name != "Black and White"
        and settings
        and (settings.apply_threshold or settings.binarization_method != BINARIZATION_NONE)
    ):
        return "Custom"
    return request.postprocess_name


class PageTitle(QLabel):
    """Fit a filename to the preview header while exposing its full text to Qt."""

    def setText(self, title):
        self.setAccessibleName(title)
        self.setToolTip(title)
        super().setText(
            self.fontMetrics().elidedText(title, Qt.TextElideMode.ElideMiddle, self.width())
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.setText(self.toolTip())


_COMPACT_WORKSPACE_WIDTH = 980


class UniScanWindow(QMainWindow):
    def __init__(self, controller=None):
        super().__init__()
        self.controller = controller or ApplicationController(default_state_dir())
        self.workspace = DocumentWorkspace(self.controller.session)
        self._page_numbers = self.controller.session.available_page_numbers
        self._loading = False
        self._selected_ids = self.controller.selected_ids.copy()
        self._automatic_imports: set[str] = set()
        self._book_imports: set[str] = set()
        self._photo_imports: set[str] = set()
        self._photo_dialog = None
        self._column_guides = False
        self._capture_automatic: bool | None = None
        self._row_signature = None
        self._preview_generation = 0
        self._preview_cancel = threading.Event()
        self._preview_results = queue.SimpleQueue()
        self._preview_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="page-preview"
        )
        self._retake_id = None
        self._view_states = OrderedDict()
        self._canvas_keys = {"before": None, "after": None}
        self._preview_target = None
        self._suggested_split = None
        self._region_editing = False
        self._correcting = False
        self._problem_ids = ()
        self._last_unavailable_problem = None
        self.setWindowTitle("UniScan")
        self.setWindowIcon(QIcon(scanner_mark(64)))
        self.resize(1360, 860)
        self.setMinimumSize(720, 520)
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

    def _show_about(self):
        frozen = getattr(sys, "frozen", False)
        location = sys.executable if frozen else Path(uniscan.__file__).resolve().parent
        dialog = QMessageBox(self)
        dialog.setWindowTitle("About UniScan")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setIconPixmap(scanner_mark(56, dark=self.theme.currentText() == "Dark"))
        dialog.setText(f"UniScan {uniscan.__version__}  ·  Qt · Book edition")
        dialog.setInformativeText(
            "Prepare scans and photos, correct individual pages and export images or PDF.\n\n"
            f"{'Executable' if frozen else 'Package folder'}\n{location}"
        )
        dialog.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        dialog.exec()

    def _build(self):
        menu = self.menuBar()
        menu.setObjectName("documentMenu")
        file_menu = menu.addMenu("&File")
        self.new_action = file_menu.addAction("New project…")
        self.new_action.setShortcut(QKeySequence.StandardKey.New)
        self.new_action.triggered.connect(self._new_document)
        self.open_project_action = file_menu.addAction("Open project…")
        self.open_project_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_project_action.triggered.connect(self._open_project)
        self.save_project_action = file_menu.addAction("Save project as…")
        self.save_project_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.save_project_action.triggered.connect(self._save_project_as)
        self.reopen_menu = file_menu.addMenu("Reopen preserved document")
        file_menu.addSeparator()
        self.book_action = file_menu.addAction("Add book… (automatic splitting and A5 cleanup)")
        self.book_action.setShortcut(QKeySequence("Ctrl+Shift+B"))
        self.book_action.setToolTip(
            "Add book always processes new pages, even when automatic processing is off. "
            "It splits detected spreads, cleans the pages and sets the paper size to A5."
        )
        self.book_action.triggered.connect(lambda: self.add_files(book=True))
        self.photo_book_action = file_menu.addAction("Import book photographs…")
        self.photo_book_action.setToolTip(
            "Prepare a PDF and editable pages from camera photos or already framed pages."
        )
        self.photo_book_action.triggered.connect(self.import_book_photographs)
        file_menu.addSeparator()
        self.next_problem_action = file_menu.addAction("Next problem")
        self.next_problem_action.setShortcut(QKeySequence("F8"))
        self.next_problem_action.triggered.connect(self._next_problem)
        self.addAction(self.next_problem_action)
        self.restore_spread_action = file_menu.addAction("Restore original spread…")
        self.restore_spread_action.triggered.connect(self._restore_spread)
        self.copy_spread_action = file_menu.addAction("Append original spread as a new page")
        self.copy_spread_action.triggered.connect(self._append_original_spread)
        file_menu.addSeparator()
        about = QAction("About UniScan…", self)
        about.setMenuRole(QAction.MenuRole.NoRole)
        about.triggered.connect(self._show_about)
        file_menu.aboutToShow.connect(self._update_preserved_menu)
        toolbar = QToolBar("Document", self)
        self._document_toolbar = toolbar
        toolbar.setMovable(False)
        toolbar.setObjectName("documentToolbar")
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toolbar.setIconSize(QSize(18, 18))
        identity = QWidget(menu)
        identity_layout = QHBoxLayout(identity)
        identity_layout.setContentsMargins(14, 0, 10, 0)
        identity_layout.setSpacing(8)
        mark = QLabel()
        mark.setObjectName("scannerMark")
        identity_layout.addWidget(mark)
        brand = QLabel("UniScan")
        self.brand = brand
        brand.setObjectName("brand")
        identity_layout.addWidget(brand)
        # Share a single header while keeping the platform's File menu and shortcuts.
        if menu.isNativeMenuBar():
            self.addToolBar(toolbar)
            toolbar.addWidget(identity)
        else:
            menu.setCornerWidget(identity, Qt.Corner.TopLeftCorner)
            menu.setCornerWidget(toolbar, Qt.Corner.TopRightCorner)
        add_files = toolbar.addAction(icon("add"), "Add files")
        add_files.triggered.connect(self.add_files)
        add_files.setShortcut(QKeySequence("Ctrl+I"))
        add_button = toolbar.widgetForAction(add_files)
        add_button.setObjectName("addFilesAction")
        add_button.setProperty("iconName", "add")
        add_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        sources = QMenu(add_button)
        sources.addAction(self.book_action)
        sources.addAction(self.photo_book_action)
        for title, callback, shortcut in (
            ("Add folder", self.add_folder, "Ctrl+Shift+O"),
            ("Paste", self.paste, QKeySequence.StandardKey.Paste),
            ("Camera", lambda: self.tabs.setCurrentIndex(1), "Ctrl+Shift+C"),
        ):
            action = sources.addAction(title)
            action.triggered.connect(callback)
            action.setShortcut(QKeySequence(shortcut))
            self.addAction(action)
        add_button.setMenu(sources)
        toolbar.addSeparator()
        self.export_images_action = toolbar.addAction(icon("images"), "Export images")
        images_button = toolbar.widgetForAction(self.export_images_action)
        images_button.setProperty("iconName", "images")
        images_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.export_images_action.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.export_images_action.triggered.connect(self.export_images)
        self.export_action = toolbar.addAction("Export PDF")
        self.export_action.setIcon(icon("export"))
        toolbar.widgetForAction(self.export_action).setObjectName("primaryAction")
        toolbar.widgetForAction(self.export_action).setProperty("iconName", "export")
        toolbar.widgetForAction(self.export_action).setProperty("iconPrimary", True)
        self.export_action.triggered.connect(self.export_pdf)
        self.export_action.setShortcut(QKeySequence("Ctrl+E"))
        file_menu.addAction(self.export_action)
        file_menu.addAction(self.export_images_action)
        file_menu.addSeparator()
        file_menu.addAction(about)
        self.theme = QComboBox()
        self.theme.setObjectName("themePicker")
        self.theme.setAccessibleName("Color theme")
        self.theme.addItems(["Light", "Dark"])
        self.theme.currentTextChanged.connect(
            lambda value: apply_theme(QApplication.instance(), dark=value == "Dark")
        )
        toolbar.addWidget(self.theme)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("workspaceTabs")
        self.tabs.setIconSize(QSize(18, 18))
        self.tabs.tabBar().setAccessibleName("Workspace or camera")
        self.setCentralWidget(self.tabs)
        document = QWidget()
        document.setObjectName("documentPage")
        self.tabs.addTab(document, "Workspace")
        self.capture = QtCaptureWidget(on_pages=self._camera_pages, on_status=self._set_status)
        self.capture.capture_one_button.clicked.connect(self._remember_capture_mode)
        self.capture.capture_burst_button.clicked.connect(self._remember_capture_mode)
        self.capture.retakeCancelled.connect(self._cancel_retake)
        self.tabs.addTab(self.capture, "Camera")
        self.tabs.currentChanged.connect(self._tab_changed)
        self.automatic_new = QCheckBox("Automatically process new pages")
        self.automatic_new.setChecked(True)
        self.automatic_new.setToolTip(
            "Detect page edges and improve new imports and captures. "
            "Add book always processes its pages, even when this option is off."
        )
        import_options = QWidget()
        import_layout = QHBoxLayout(import_options)
        import_layout.setContentsMargins(8, 3, 16, 5)
        import_layout.addWidget(self.automatic_new)
        self.tabs.setCornerWidget(import_options)
        root = QVBoxLayout(document)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.stages = QTabBar()
        self.stages.setAccessibleName("Correction stages")
        self.stages.setObjectName("stageNavigation")
        self.stages.setExpanding(True)
        self.stages.setUsesScrollButtons(True)
        for label in STAGE_TITLES:
            self.stages.addTab(label)
        self.stages.setCurrentIndex(len(STAGES) - 1)
        self.stages.currentChanged.connect(self._stage_changed)
        root.addWidget(self.stages)
        self.recovery_banner = QPushButton(
            "Review unverified edits recovered from the previous interface"
        )
        self.recovery_banner.clicked.connect(self._review_legacy_recovery)
        root.addWidget(self.recovery_banner)
        self.page_recovery_banner = QPushButton()
        self.page_recovery_banner.clicked.connect(self._review_page_recovery)
        root.addWidget(self.page_recovery_banner)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)
        rail = QWidget()
        self.page_rail = rail
        rail.setMinimumWidth(210)
        rail.setObjectName("pageRail")
        rail_layout = QVBoxLayout(rail)
        rail_layout.setContentsMargins(10, 12, 10, 10)
        rail_layout.setSpacing(8)
        rail_header = QHBoxLayout()
        self.rail_header = rail_header
        rail_title = QLabel("Pages")
        self.rail_title = rail_title
        rail_title.setObjectName("panelHeading")
        rail_header.addWidget(rail_title, 1)
        self.page_count = QLabel("No pages")
        self.page_count.setObjectName("pageCount")
        rail_header.addWidget(self.page_count)
        rail_layout.addLayout(rail_header)
        self.filter = QComboBox()
        self.filter.setAccessibleName("Filter pages")
        self.filter.addItems(["All pages", "Needs review", "Custom settings", "Problems (0)"])
        self.filter.currentIndexChanged.connect(self._filter_changed)
        rail_layout.addWidget(self.filter)
        self.next_problem = QPushButton("Next problem")
        self.next_problem.setAccessibleName("Next problem")
        self.next_problem.setToolTip("Open the next page with a problem in document order (F8)")
        self.next_problem.clicked.connect(self.next_problem_action.trigger)
        rail_layout.addWidget(self.next_problem)
        self.pages = QListWidget()
        self.pages.setObjectName("pageList")
        self.pages.setAccessibleName("Pages in export order")
        self.pages.setItemDelegate(PageDelegate(self.pages))
        self.pages.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pages.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.pages.setSpacing(0)
        self.pages.setMouseTracking(True)
        self.pages.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.pages.itemSelectionChanged.connect(self._selection_changed)
        rail_layout.addWidget(self.pages, 1)
        rail_actions = QHBoxLayout()
        self.page_actions = {}
        for text, callback in (
            ("Up", lambda: self._move(-1)),
            ("Down", lambda: self._move(1)),
            ("Delete", self._delete),
        ):
            button = QPushButton(text)
            button.setAccessibleName(
                {
                    "Up": "Move selected pages up",
                    "Down": "Move selected pages down",
                    "Delete": "Delete selected pages",
                }[text]
            )
            self.page_actions[text] = button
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
        self.preview_toolbar = preview_toolbar
        preview_toolbar.setObjectName("previewToolbar")
        self.preview_layout = QVBoxLayout(preview_toolbar)
        self.preview_layout.setContentsMargins(14, 5, 12, 5)
        self.preview_layout.setSpacing(4)
        preview_bar = QHBoxLayout()
        preview_bar.setSpacing(6)
        self.preview_bar = preview_bar
        self.preview_layout.addLayout(preview_bar)
        self.rail_toggle = QPushButton("Pages")
        self.rail_toggle.setAccessibleName("Show page list")
        self.rail_toggle.setCheckable(True)
        self.rail_toggle.toggled.connect(self._update_workspace_layout)
        preview_bar.addWidget(self.rail_toggle)
        self.page_title = PageTitle()
        self.page_title.setObjectName("pageTitle")
        self.page_title.setTextFormat(Qt.TextFormat.PlainText)
        self.page_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        preview_bar.addWidget(self.page_title, 1)
        self.style_tools = QWidget()
        style_layout = QHBoxLayout(self.style_tools)
        style_layout.setContentsMargins(0, 0, 0, 0)
        style_layout.setSpacing(8)
        self.style_label = QLabel("Appearance")
        self.style_label.setObjectName("styleLabel")
        self.output_style = QComboBox()
        self.output_style.setAccessibleName("Output style")
        self.style_label.setBuddy(self.output_style)
        for title, key in _OUTPUT_STYLES:
            self.output_style.addItem(title, key)
        self.output_style.setItemData(
            self.output_style.findData("Book"),
            "Clean the binding and even out the paper. Pages without a fixed size use A5.",
            Qt.ItemDataRole.ToolTipRole,
        )
        self.output_style.currentIndexChanged.connect(self._style_changed)
        style_layout.addWidget(self.style_label)
        style_layout.addWidget(self.output_style)
        self.style_all = QPushButton("Apply to all…")
        self.style_all.setAccessibleName("Apply output style to the whole document")
        self.style_all.clicked.connect(lambda: self._apply_output_style(all_pages=True))
        style_layout.addWidget(self.style_all)
        self.restore_spread = QPushButton(self.restore_spread_action.text())
        self.restore_spread.clicked.connect(self.restore_spread_action.trigger)
        style_layout.addWidget(self.restore_spread)
        preview_bar.addWidget(self.style_tools)
        self.compare = QPushButton("Compare")
        self.compare.setProperty("iconName", "compare")
        self.compare.setCheckable(True)
        self.compare.setToolTip("Show the original and the result side by side")
        self.compare.clicked.connect(
            lambda checked: self.view_mode.setCurrentText("Compare" if checked else "Stage output")
        )
        preview_bar.addWidget(self.compare)
        self.view_mode = QComboBox()
        self.view_mode.setAccessibleName("Preview view")
        self.view_mode.addItems(["Stage output", "Stage input", "Compare"])
        self.view_mode.currentTextChanged.connect(lambda _value: self._request_preview())
        preview_bar.addWidget(self.view_mode)
        fit = QPushButton("Fit")
        self.fit_button = fit
        fit.setAccessibleName("Fit page to preview")
        fit.setToolTip("Fit page to preview")
        fit.setProperty("iconName", "fit")
        fit.clicked.connect(lambda: (self.before.fit_image(), self.after.fit_image()))
        preview_bar.addWidget(fit)
        self.correct_page = QPushButton("Correct page")
        self.correct_page.setObjectName("correctPage")
        self.correct_page.clicked.connect(self._toggle_correction)
        preview_bar.addWidget(self.correct_page)
        root.insertWidget(root.indexOf(splitter), preview_toolbar)
        self.review_bar = QWidget()
        self.review_bar.setObjectName("boundaryReview")
        review_layout = QHBoxLayout(self.review_bar)
        review_layout.setContentsMargins(12, 4, 12, 4)
        self.review_note = QLabel()
        self.review_note.setObjectName("reviewNote")
        self.review_note.setTextFormat(Qt.TextFormat.PlainText)
        self.review_note.setWordWrap(True)
        review_layout.addWidget(self.review_note, 1)
        self.edit_boundaries = QPushButton("Edit boundaries")
        self.edit_boundaries.clicked.connect(lambda: self._set_stage("boundary", correcting=True))
        review_layout.addWidget(self.edit_boundaries)
        self.check_split = QPushButton("Adjust split")
        self.check_split.clicked.connect(self._inspect_split)
        review_layout.addWidget(self.check_split)
        self.edit_cleanup = QPushButton("Adjust cleanup")
        self.edit_cleanup.clicked.connect(lambda: self._set_stage("cleanup", correcting=True))
        review_layout.addWidget(self.edit_cleanup)
        self.edit_layout = QPushButton("Check size")
        self.edit_layout.clicked.connect(lambda: self._set_stage("layout", correcting=True))
        review_layout.addWidget(self.edit_layout)
        self.keep_source = QPushButton("Keep full source")
        self.keep_source.clicked.connect(self._keep_full_source)
        review_layout.addWidget(self.keep_source)
        self.reprocess = QPushButton("Reprocess page")
        self.reprocess.clicked.connect(self._process_selected)
        review_layout.addWidget(self.reprocess)
        root.insertWidget(root.indexOf(splitter), self.review_bar)
        self.preview_note = QLabel("")
        self.preview_note.setObjectName("previewNote")
        self.preview_note.setWordWrap(True)
        self.preview_note.setContentsMargins(20, 0, 12, 0)
        self.statusBar().addPermanentWidget(self.preview_note)
        self.preview_retry = QPushButton("Retry preview")
        self.preview_retry.clicked.connect(self._request_preview)
        self.preview_retry.hide()
        self.statusBar().addPermanentWidget(self.preview_retry)
        self.center_stack = QStackedWidget()
        center_layout.addWidget(self.center_stack, 1)
        empty = QWidget()
        empty.setObjectName("emptyState")
        empty_layout = QVBoxLayout(empty)
        empty_layout.setSpacing(8)
        empty_layout.addStretch(4)
        illustration = QLabel()
        illustration.setObjectName("welcomeScanner")
        empty_layout.addWidget(illustration, alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addSpacing(6)
        title = QLabel("Start a document")
        title.setObjectName("emptyHeading")
        title.setWordWrap(True)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(title)
        hint = QLabel("Drop photos, scans or PDFs here, or paste from the clipboard.")
        hint.setObjectName("emptyHint")
        hint.setWordWrap(True)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(hint)
        empty_layout.addSpacing(12)
        actions = QHBoxLayout()
        actions.setSpacing(10)
        actions.addStretch()
        for text, symbol, callback in (
            ("Add files", "add", self.add_files),
            ("Add book", "book", self.book_action.trigger),
            ("Add folder", "folder", self.add_folder),
            ("Camera", "camera", lambda: self.tabs.setCurrentIndex(1)),
        ):
            button = QPushButton(text)
            button.setProperty("iconName", symbol)
            button.setIconSize(QSize(20, 20))
            if text == "Add files":
                button.setProperty("primary", True)
                button.setProperty("iconPrimary", True)
            elif symbol == "book":
                button.setToolTip(self.book_action.toolTip())
                button.setAccessibleDescription(self.book_action.toolTip())
            button.clicked.connect(callback)
            actions.addWidget(button)
        actions.addStretch()
        empty_layout.addLayout(actions)
        book_hint = QLabel(
            "Add book always processes pages, even with automatic processing off.\n"
            "It splits clear spreads, keeps uncertain ones whole and cleans pages for A5."
        )
        book_hint.setObjectName("emptyHint")
        book_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        book_hint.setWordWrap(True)
        empty_layout.addWidget(book_hint)
        empty_layout.addStretch(5)
        self.center_stack.addWidget(empty)
        self.preview_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.preview_splitter.setObjectName("comparison")
        self.preview_splitter.setChildrenCollapsible(False)
        self.before = ImageCanvas(fit_margin=18)
        self.after = ImageCanvas(fit_margin=18)
        self.before_caption = QLabel()
        self.after_caption = QLabel()
        for canvas, caption in (
            (self.before, self.before_caption),
            (self.after, self.after_caption),
        ):
            pane = QWidget()
            pane_layout = QVBoxLayout(pane)
            pane_layout.setContentsMargins(0, 0, 0, 0)
            pane_layout.setSpacing(0)
            caption.setObjectName("previewCaption")
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pane_layout.addWidget(caption)
            canvas.setObjectName("pageCanvas")
            pane_layout.addWidget(canvas, 1)
            self.preview_splitter.addWidget(pane)
        self.center_stack.addWidget(self.preview_splitter)
        no_match = QWidget()
        no_match_layout = QVBoxLayout(no_match)
        no_match_layout.addStretch()
        no_match_layout.addWidget(
            QLabel("No pages match this filter"), alignment=Qt.AlignmentFlag.AlignCenter
        )
        show_all = QPushButton("Show all pages")
        show_all.clicked.connect(lambda: self.filter.setCurrentIndex(0))
        no_match_layout.addWidget(show_all, alignment=Qt.AlignmentFlag.AlignCenter)
        no_match_layout.addStretch()
        self.center_stack.addWidget(no_match)
        selection = QWidget()
        selection_layout = QVBoxLayout(selection)
        selection_layout.addStretch()
        self.selection_summary = QLabel()
        self.selection_summary.setObjectName("panelHeading")
        selection_layout.addWidget(self.selection_summary, alignment=Qt.AlignmentFlag.AlignCenter)
        self.process_selection = QPushButton("Process selected pages")
        self.process_selection.clicked.connect(self._process_automatically)
        selection_layout.addWidget(self.process_selection, alignment=Qt.AlignmentFlag.AlignCenter)
        selection_layout.addStretch()
        self.center_stack.addWidget(selection)
        self.before.cornersChanged.connect(self._corners_changed)
        self.before.curvesChanged.connect(self._curves_changed)
        self.before.regionChanged.connect(self._region_changed)
        self.before.geometryRejected.connect(self._set_status)
        splitter.addWidget(center)

        scroll = QScrollArea()
        self.inspector_scroll = scroll
        scroll.setObjectName("inspectorScroll")
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(245)
        scroll.setMaximumWidth(360)
        inspector = QWidget()
        inspector.setObjectName("inspector")
        self.inspector_layout = QVBoxLayout(inspector)
        self.inspector_layout.setContentsMargins(14, 12, 14, 12)
        self.inspector_layout.setSpacing(9)
        self.stage_title = QLabel("Result")
        self.stage_title.setObjectName("inspectorHeading")
        font = self.stage_title.font()
        font.setPointSize(font.pointSize() + 3)
        font.setBold(True)
        self.stage_title.setFont(font)
        self.inspector_layout.addWidget(self.stage_title)
        self.stage_state = QLabel("Choose a page")
        self.stage_state.setObjectName("stageState")
        self.stage_state.setTextFormat(Qt.TextFormat.PlainText)
        self.stage_state.setWordWrap(True)
        self.inspector_layout.addWidget(self.stage_state)
        self.export_status = QLabel()
        self.export_status.setObjectName("scopeNote")
        self.export_status.setWordWrap(True)
        rail_layout.addWidget(self.export_status)
        self.export_review = QPushButton("Review export issues")
        self.export_review.clicked.connect(self._show_export_issues)
        rail_layout.addWidget(self.export_review)
        self.scope = QLabel("Edits affect the current page")
        self.scope.setObjectName("scopeNote")
        self.scope.setWordWrap(True)
        self.inspector_layout.addWidget(self.scope)
        modes = QHBoxLayout()
        self.auto_button = QPushButton("Reprocess")
        self.auto_button.setAccessibleName("Reprocess page with current settings")
        self.auto_button.setToolTip(
            "Reprocess this page using saved settings; manual corrections are kept"
        )
        self.auto_button.clicked.connect(self._recalculate_stage)
        self.off_button = QPushButton("Turn off")
        self.off_button.setAccessibleName("Turn off this stage")
        self.off_button.setToolTip("Skip this correction on the current page")
        self.off_button.clicked.connect(lambda: self._stage_intent(False))
        modes.addWidget(self.auto_button)
        modes.addWidget(self.off_button)
        self.inspector_layout.addLayout(modes)
        self.reset_button = QPushButton("Reset stage to automatic…")
        self.reset_button.clicked.connect(lambda: self._stage_intent(True))
        self.inspector_layout.addWidget(self.reset_button)
        self.undo_button = QPushButton("Undo last page edit")
        self.undo_button.clicked.connect(self._undo_edit)
        self.undo_button.setToolTip(
            "Undo page settings and split positions, including edits from earlier sessions"
        )
        self.undo_action = QAction("Undo last page edit", self)
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.triggered.connect(self._undo_edit)
        self.redo_button = QPushButton("Redo page edit")
        self.redo_button.clicked.connect(self._redo_edit)
        self.redo_action = QAction("Redo page edit", self)
        self.redo_action.setShortcuts(QKeySequence.StandardKey.Redo)
        self.redo_action.triggered.connect(self._redo_edit)
        edit_menu = self.menuBar().addMenu("&Edit")
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)
        self.stage_controls = QWidget()
        self.stage_form = QFormLayout(self.stage_controls)
        self.stage_form.setVerticalSpacing(10)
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
        advanced_layout.addWidget(self.undo_button)
        advanced_layout.addWidget(self.redo_button)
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
        self.batch_scope.setAccessibleName("Pages receiving stage settings")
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
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 800, 295])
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
        return next(
            (
                entry
                for entry in self.controller.session.entries
                if entry.entry_id == self._selected_ids[0]
            ),
            None,
        )

    def _recipe(self, entry):
        if entry.recovery_required:
            return self.controller.recipe(entry.entry_id)
        return self.controller.drafts.get(entry.entry_id) or (
            entry.committed_processing.recipe.to_request()
            if entry.committed_processing
            else PageProcessingRequest()
        )

    def _page_number(self, identity):
        return self._page_numbers[self.workspace.index_for_id(identity)]

    def _set_status(self, message):
        self.statusBar().showMessage(str(message))

    def _safe(self, callback):
        try:
            return callback()
        except Exception as exc:
            self._set_status(str(exc))
            QMessageBox.warning(self, "UniScan", str(exc))
            return False

    def add_files(self, *, book=False):
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add book — automatic splitting and cleanup for A5"
            if book
            else "Add photos, scans or PDF",
            "",
            "Documents (*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)",
        )
        if paths:
            self._import_paths([Path(path) for path in paths], book=book)

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Add folder")
        if folder:
            self._import_paths([Path(folder)])

    def import_book_photographs(self):
        patterns = " ".join(f"*{ext}" for ext in sorted(IMG_EXTS))
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Import book photographs", "", f"Photographs ({patterns})"
        )
        if not paths:
            return
        dialog = PhotoBookDialog(self, [Path(path) for path in paths])
        self._photo_dialog = dialog
        self.photo_book_action.setEnabled(False)

        def finish(result):
            self._photo_dialog = None
            self.photo_book_action.setEnabled(True)
            dialog.deleteLater()
            if result == QDialog.DialogCode.Accepted:
                # Import selected proofs in source order. Even with automatic
                # processing enabled, their geometry and tone are already final.
                job = self._safe(
                    lambda: self.controller.import_paths(
                        dialog.pages,
                        detect_document=False,
                        photo_groups=dialog.photo_groups,
                        photo_placed=dialog.placed,
                    )
                )
                if job:
                    self._photo_imports.add(job)

        dialog.finished.connect(finish)
        dialog.open()

    def _import_paths(self, paths, *, book=False):
        automatic = book or self.automatic_new.isChecked()
        job = self._safe(
            lambda: self.controller.import_paths(
                paths, detect_document=automatic, split_spreads=book
            )
        )
        if automatic and job:
            (self._book_imports if book else self._automatic_imports).add(job)

    def paste(self):
        clipboard = QApplication.clipboard()
        mime = clipboard.mimeData()
        if mime.hasUrls():
            paths = [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()]
            self._import_paths(paths)
        elif mime.hasImage():
            image = clipboard.image().convertToFormat(QImage.Format.Format_RGB888)
            data = np.frombuffer(image.bits(), dtype=np.uint8).reshape(
                image.height(), image.bytesPerLine()
            )
            rgb = data[:, : image.width() * 3].reshape(image.height(), image.width(), 3)
            self._safe(
                lambda: self._add_new_images(
                    [("Pasted image", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))]
                )
            )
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
            self._import_paths(paths)
            event.acceptProposedAction()

    def _add_new_images(self, items, *, automatic=None):
        if automatic is None:
            automatic = self.automatic_new.isChecked()
        if automatic:
            job = self.controller.add_images(items, detect_document=True)
            self._automatic_imports.add(job)
            return job
        self.controller.add_images(items)
        # Frame publication is the acknowledgement boundary. UI refresh errors
        # must not make the camera retry an already published batch.
        self._safe(self._refresh_document)
        return True

    def _remember_capture_mode(self):
        # A timed burst can finish long after the shutter was pressed. Retried
        # deliveries keep that same choice until the next capture starts.
        self._capture_automatic = self.automatic_new.isChecked()

    def _camera_pages(self, items):
        if self._capture_automatic is None:
            self._remember_capture_mode()
        automatic = self._capture_automatic
        if self._retake_id:
            if len(items) != 1:
                raise ValueError(
                    "Retake accepts exactly one frame. Use normal capture to add a series."
                )
            identity = self._retake_id
            if automatic:
                return self.controller.replace_source(identity, items[0][1], detect_document=True)
            self.controller.replace_source(identity, items[0][1])
            self._safe(lambda: self._finish_retake(identity, automatic=False))
            accepted = True
        else:
            accepted = self._add_new_images(items, automatic=automatic)
        if accepted is True:
            self._capture_automatic = None
        return accepted

    def _finish_retake(self, identity, *, automatic):
        # Publication succeeded. Subsequent processing/UI failures cannot cause
        # a second replacement of an already acknowledged frame.
        self._retake_id = None
        self.capture.set_retake_target(None)
        self._invalidate_page_views(identity)
        self._process_pages([identity], automatic=automatic)
        self._selected_ids = [identity]
        self._safe(lambda: self.controller.select_pages([identity]))
        self.tabs.setCurrentIndex(0)
        self._refresh_document()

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
        self.workspace.set_filter(("all", "attention", "custom", "attention")[index])
        self._refresh_document()

    def _visible_rows(self):
        problems = self._problem_ids if self.filter.currentIndex() == 3 else self.controller.errors
        return self.workspace.rows(error_ids=problems)

    def _next_problem(self):
        if not self._problem_ids:
            return
        session = self.controller.session
        missing = {page.entry_id: page.position for page in session.quarantined_pages}
        positions = {
            entry.entry_id: position
            for entry, position in zip(session.entries, self._page_numbers, strict=True)
        }
        positions.update(missing)
        ordered = sorted(self._problem_ids, key=positions.__getitem__)
        selected = self._selected_ids[-1] if self._selected_ids else None
        start = positions.get(self._last_unavailable_problem or selected, 0)
        identity = next(
            (entry_id for entry_id in ordered if positions[entry_id] > start), ordered[0]
        )
        if identity in missing:
            self._last_unavailable_problem = identity
            self._review_page_recovery()
            return
        issue = next(
            (issue for issue in self.controller.export_blockers() if issue.entry_id == identity),
            None,
        )
        if issue is not None:
            self._focus_export_issue(issue)
        elif (SPREAD_REASONS | BOOK_REASONS | LAYOUT_REASONS).intersection(
            self.controller.entry(identity).review_reasons
        ):
            self._open_page_stage(identity, "result", compare=True)
        else:
            self._open_page_stage(identity, "boundary")

    def _inspect_split(self):
        with QSignalBlocker(self.view_mode):
            self.view_mode.setCurrentText("Stage input")
        self.rail_toggle.setChecked(False)
        self._set_stage("spread", correcting=True)
        self.split_ratio.setFocus()

    def _toggle_correction(self):
        if self._correcting:
            self._set_stage("result", correcting=False)
            self.correct_page.setFocus()
        elif self._selected_ids:
            self._set_stage("boundary", correcting=True)
            self.stages.setFocus()

    def _set_stage(self, stage, *, correcting):
        self._flush_edits()
        compact_boundary = (
            correcting
            and not self._correcting
            and stage == "boundary"
            and self.width() < _COMPACT_WORKSPACE_WIDTH
        )
        self._correcting = correcting
        self._region_editing = False
        self.stages.blockSignals(True)
        self.stages.setCurrentIndex(next(i for i, item in enumerate(STAGES) if item.key == stage))
        self.stages.blockSignals(False)
        self.controller.active_stage = stage
        if (
            not correcting
            or compact_boundary
            or (stage == "result" and self.view_mode.currentText() == "Stage input")
        ):
            self.view_mode.blockSignals(True)
            self.view_mode.setCurrentText("Stage input" if compact_boundary else "Stage output")
            self.view_mode.blockSignals(False)
        if not correcting:
            self.rail_toggle.setChecked(False)
        self._build_stage_controls()
        self._request_preview()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "inspector_scroll"):
            self._layout_header()
            self._update_workspace_layout()
            self._update_export_state()
            QTimer.singleShot(0, self, self._show_selected_page)

    def _layout_header(self):
        # A large system font may need two rows even at the minimum window width.
        menu = self.menuBar()
        if menu.isNativeMenuBar():
            return
        narrow = self.width() < 780
        if self.brand.isHidden() != narrow:
            self.brand.setHidden(narrow)
            menu.cornerWidget(Qt.Corner.TopLeftCorner).layout().activate()
        toolbar = self._document_toolbar
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        # A combo embedded in a toolbar is lost in Qt's overflow menu. Measure
        # with named icons before deciding whether a second row is necessary.
        if toolbar.sizeHint().width() > self.width():
            toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        corner = Qt.Corner.TopRightCorner
        # QMenuBar can report the old corner geometry until the next event.
        # Size each participant independently to avoid covering File on resize.
        left = menu.cornerWidget(Qt.Corner.TopLeftCorner).sizeHint().width()
        file_width = max(
            menu.actionGeometry(menu.actions()[0]).width(),
            menu.fontMetrics().horizontalAdvance("File") + 36,
        )
        available = self.width() - left - file_width - 16
        if toolbar.sizeHint().width() > available:
            toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            toolbar.layout().activate()
        fits = toolbar.sizeHint().width() <= available
        if fits:
            if menu.cornerWidget(corner) is not toolbar:
                self.removeToolBar(toolbar)
            # Reassign even when already docked. QMenuBar caches the old
            # dimensions after a font change or a switch to icon-only mode.
            menu.setCornerWidget(toolbar, corner)
            toolbar.show()
        elif menu.cornerWidget(corner) is toolbar:
            menu.setCornerWidget(None, corner)
            self.addToolBar(toolbar)
            toolbar.show()

    def _update_workspace_layout(self):
        entries = self.controller.session.entries
        # Leave space for a readable thumbnail when the review banner is visible.
        short = self.height() < 630
        self.page_rail.layout().setSpacing(4 if short else 8)
        self.page_rail.layout().setContentsMargins(10, 6 if short else 12, 10, 6 if short else 10)
        if short != (self.rail_header.indexOf(self.next_problem) >= 0):
            self.page_count.setVisible(not short)
            self.next_problem.setText("Next (F8)" if short else "Next problem")
            if short:
                self.rail_header.addWidget(self.next_problem)
            else:
                self.page_rail.layout().insertWidget(2, self.next_problem)
        selected = len(self._selected_ids)
        editing = bool(selected and self._correcting)
        compact = editing and self.width() < _COMPACT_WORKSPACE_WIDTH
        show_rail = not compact or self.rail_toggle.isChecked()
        self.page_rail.setVisible(self.controller.session.has_recoverable_state and show_rail)
        self.rail_toggle.setVisible(compact)
        self.inspector_scroll.setVisible(editing and not (compact and show_rail))
        self.stages.setVisible(editing)
        self.preview_toolbar.setVisible(bool(selected))
        self.preview_note.setVisible(selected == 1)
        result = bool(selected and self.active_stage == "result")
        self.style_tools.setVisible(result)
        self.style_all.setVisible(result and len(entries) > selected)
        self.compare.setVisible(result and not editing and selected == 1)
        self.view_mode.setVisible(editing and selected == 1)
        self.fit_button.setVisible(selected == 1)
        self.fit_button.setText("" if compact else "Fit")
        self.correct_page.setText(
            "Back to result" if editing else "Correct pages" if selected > 1 else "Correct page"
        )
        symbol = "back" if editing else "edit"
        if self.correct_page.property("iconName") != symbol:
            self.correct_page.setProperty("iconName", symbol)
            self.correct_page.setIcon(icon(symbol, dark=self.theme.currentText() == "Dark"))
        if result:
            self._layout_style_tools()
        self.center_stack.setCurrentIndex(
            0 if not entries else 2 if not selected else 3 if selected > 1 else 1
        )
        self.selection_summary.setText(f"{selected} pages selected")
        indices = self.workspace.indices_for_ids(self._selected_ids)
        self.page_actions["Up"].setEnabled(bool(indices) and indices[0] > 0)
        self.page_actions["Down"].setEnabled(bool(indices) and indices[-1] < len(entries) - 1)
        self.page_actions["Delete"].setEnabled(bool(indices))

    def _layout_style_tools(self):
        # Reserve enough of the first row for a recognisable, middle-elided filename.
        tools = (self.rail_toggle, self.compare, self.view_mode, self.fit_button, self.correct_page)
        spacing = self.preview_bar.spacing()
        # QFontMetrics balances middle elision by character count. Leave room
        # for the page number and a useful filename suffix with wide fonts.
        required = (
            26 + spacing + self.page_title.fontMetrics().horizontalAdvance("Page 123 · …-024.png")
        )
        required += sum(item.sizeHint().width() + spacing for item in tools if not item.isHidden())
        wrap = (
            self.width() < _COMPACT_WORKSPACE_WIDTH
            or required + self.style_tools.sizeHint().width() > self.width()
        )
        if wrap and self.preview_bar.indexOf(self.style_tools) >= 0:
            self.preview_layout.addWidget(self.style_tools, alignment=Qt.AlignmentFlag.AlignLeft)
        elif not wrap and self.preview_bar.indexOf(self.style_tools) < 0:
            self.preview_bar.insertWidget(
                self.preview_bar.indexOf(self.page_title) + 1, self.style_tools
            )

    def _show_selected_page(self):
        # A review notice or a changed inspector can shrink the list after selection.
        selected = self.pages.selectedItems()
        if len(selected) == 1:
            self.pages.scrollToItem(selected[0])

    def _selection_changed(self):
        if self._loading:
            return
        self._last_unavailable_problem = None
        self._flush_edits()
        self._region_editing = False
        self._selected_ids = [
            item.data(Qt.ItemDataRole.UserRole) for item in self.pages.selectedItems()
        ]
        self.controller.select_pages(self._selected_ids)
        self._build_stage_controls()
        self._request_preview()
        QTimer.singleShot(0, self, self._show_selected_page)

    def _stage_changed(self, _index):
        self._flush_edits()
        self._correcting = True
        self._region_editing = False
        self.controller.active_stage = self.active_stage
        if self.active_stage == "result" and self.view_mode.currentText() == "Stage input":
            with QSignalBlocker(self.view_mode):
                self.view_mode.setCurrentText("Stage output")
        self._build_stage_controls()
        self._request_preview()

    def _flush_edits(self):
        if self._edit_timer.isActive():
            self._edit_timer.stop()
            self._process_selected()

    def _refresh_document(self):
        entries = self.controller.session.entries
        missing = self.controller.session.quarantined_pages
        total = len(entries) + len(missing)
        self._page_numbers = self.controller.session.available_page_numbers
        shown_missing = missing if self.filter.currentIndex() != 2 else ()
        blocked_ids = {issue.entry_id for issue in self.controller.export_blockers()}
        self._problem_ids = tuple(
            page.entry_id
            for page in entries
            if page.entry_id in blocked_ids or needs_attention(page)
        ) + tuple(page.entry_id for page in missing)
        problem_count = len(self._problem_ids)
        self.filter.setItemText(3, f"Problems ({problem_count})")
        self.next_problem.setEnabled(bool(problem_count))
        self.next_problem_action.setEnabled(bool(problem_count))
        self.next_problem.setVisible(bool(problem_count))
        rows = self._visible_rows()
        signature = tuple(
            (
                row.entry_id,
                row.document_index,
                row.name,
                row.needs_attention,
                entries[row.document_index].review_reasons,
                entries[row.document_index].recovery_required,
                self.controller.session.entries[row.document_index].revision,
                row.entry_id in self.controller.drafts,
                row.entry_id in self.controller.pending_splits,
                self.controller.errors.get(row.entry_id),
            )
            for row in rows
        )
        signature = signature, shown_missing
        if signature != self._row_signature:
            # A split can replace a selected row with two selected children.
            self._selected_ids = self.controller.selected_ids.copy()
            self._loading = True
            self.pages.clear()
            for row in rows:
                entry = entries[row.document_index]
                state = (
                    "Changes need attention"
                    if row.entry_id in self.controller.errors
                    else "Unverified result"
                    if entry.recovery_required
                    else "Split pending"
                    if row.entry_id in self.controller.pending_splits
                    else "Changes pending"
                    if row.entry_id in self.controller.drafts
                    else "Needs review"
                    if row.needs_attention
                    else ""
                )
                item = QListWidgetItem(
                    f"{self._page_numbers[row.document_index]:03d}  {row.name}"
                    + (f"\n{state}" if state else "")
                )
                item.setData(Qt.ItemDataRole.UserRole, row.entry_id)
                tooltip = row.name + (f"\n{state}" if state else "")
                if needs_attention(entry):
                    tooltip += f"\n{_review_note(entry)}"
                item.setToolTip(tooltip)
                item.setData(THUMBNAIL_ROLE, str(entry.preview_current_path))
                item.setData(
                    STATE_ROLE,
                    "error"
                    if row.entry_id in self.controller.errors or entry.recovery_required
                    else "pending"
                    if row.entry_id in self.controller.drafts
                    or row.entry_id in self.controller.pending_splits
                    else "review"
                    if row.needs_attention
                    else "ready",
                )
                self.pages.addItem(item)
                item.setSelected(row.entry_id in self._selected_ids)
            first_available = self.pages.item(0)
            if shown_missing:
                positions = [self._page_numbers[row.document_index] for row in rows]
                for offset, page in enumerate(shown_missing):
                    item = QListWidgetItem(
                        f"{page.position:03d}  {page.name}\nUnavailable · {page.reason}"
                    )
                    item.setToolTip(item.text())
                    item.setFlags(Qt.ItemFlag.NoItemFlags)
                    item.setData(STATE_ROLE, "error")
                    self.pages.insertItem(bisect_left(positions, page.position) + offset, item)
            self._loading = False
            self._row_signature = signature
            visible_ids = {row.entry_id for row in rows}
            self._selected_ids = [
                identity for identity in self._selected_ids if identity in visible_ids
            ]
            if not self._selected_ids and rows:
                first_available.setSelected(True)
            else:
                if self.controller.selected_ids != self._selected_ids:
                    self.controller.select_pages(self._selected_ids)
                self._build_stage_controls()
                self._request_preview()
                QTimer.singleShot(0, self, self._show_selected_page)
        count = len(self.controller.session)
        shown = len(rows) + len(shown_missing)
        self.rail_title.setText(
            f"Pages ({total})" if shown == total else f"Pages ({shown} of {total})"
        )
        self.page_count.setText(f"{problem_count} problem" + ("" if problem_count == 1 else "s"))
        self.recovery_banner.setVisible(bool(self.controller.legacy_recovery))
        unavailable = len(missing)
        self.page_recovery_banner.setVisible(bool(unavailable))
        self.page_recovery_banner.setText(
            f"Review document recovery · {unavailable} unavailable of {count + unavailable} pages"
        )
        if not count and self._correcting:
            self._set_stage("result", correcting=False)
        self._update_workspace_layout()
        self._update_export_state()
        self._update_batch_controls()
        self.cancel_button.setVisible(self.controller.busy)

    def _poll(self):
        events = self.controller.poll()
        first_proof = None
        for event in events:
            if event.kind == "completed" and isinstance(event.result, Path):
                count = len(self.controller.session)
                self._set_status(
                    f"Exported {count} page{'s' if count != 1 else ''} to {event.result}"
                )
            elif event.message:
                self._set_status(event.message)
            if event.job_id and event.kind in {"completed", "error", "stale", "cancelled"}:
                error = None if event.kind == "completed" else event.message
                automatic = event.job_id in self._automatic_imports
                book = event.job_id in self._book_imports
                if event.job_id in self._photo_imports:
                    self._photo_imports.discard(event.job_id)
                    if error is None and event.result:
                        first_proof = event.result[0]
                self._automatic_imports.discard(event.job_id)
                self._book_imports.discard(event.job_id)
                if self.capture.finish_delivery(event.job_id, error) and error is None:
                    self._capture_automatic = None
                    if self._retake_id:
                        self._safe(lambda: self._finish_retake(self._retake_id, automatic=True))
                # Only this acquisition's published pages belong to its original mode.
                if error is None and event.result:
                    if book:
                        self._safe(lambda: self.controller.process_pages(event.result, book=True))
                    elif automatic:
                        self._process_pages(event.result, automatic=True)
        if events:
            self._refresh_document()
            if first_proof:
                self._open_page_stage(first_proof, "result")
            self._update_stage_state()
        while not self._preview_results.empty():
            generation, before, after, suggestion, error = self._preview_results.get()
            if generation != self._preview_generation:
                continue
            if error:
                self._set_status(f"Preview failed: {error}")
                self.preview_note.setText(
                    "Preview could not be updated. Previous image is retained."
                )
                self.preview_retry.show()
                continue
            self._suggested_split = suggestion
            if suggestion is not None and (entry := self._entry()) is not None:
                if self.active_stage == "result":
                    self.before_caption.setText("Original · suggested split")
                elif entry.entry_id not in self.controller.pending_splits:
                    with QSignalBlocker(self.split_ratio):
                        self.split_ratio.setValue(suggestion * 100)
            for name, pixels in (("before", before), ("after", after)):
                if pixels is None:
                    continue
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
        self._update_export_state()
        self._update_batch_controls()
        self.cancel_button.setVisible(self.controller.busy)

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
        self._suggested_split = None
        entry = self._entry()
        self._remember_views()
        if entry is None:
            self.before.clear()
            self.after.clear()
            self._canvas_keys = {"before": None, "after": None}
            self._preview_target = None
            self.preview_note.setText(
                "Use Batch actions to process the selection or copy stage settings."
                if len(self._selected_ids) > 1
                else ""
            )
            self.preview_retry.hide()
            self.page_title.setText(
                f"{len(self._selected_ids)} pages selected"
                if len(self._selected_ids) > 1
                else "Select one page to inspect or correct"
            )
            return
        self.page_title.setText(f"Page {self._page_number(entry.entry_id)} · {entry.name}")
        stage, mode = self.active_stage, self.view_mode.currentText()
        self.compare.setChecked(mode == "Compare")
        try:
            target = (
                entry.entry_id,
                stage,
                tuple(self.controller.stage_source_identity(entry.entry_id)),
            )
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
        # A saved result is the actual export image, including pages without a recipe.
        # Result input is always the source, never a replay of the full pipeline.
        draft = None
        if stage == "result" and (
            entry.recovery_required or entry.entry_id in self.controller.drafts
        ):
            draft = self._recipe(entry)
        original_path, current_path = entry.original_path, entry.current_path
        photo_parents = entry.spread_sources
        photo_id = entry.entry_id
        requests = None if stage == "result" else stage_preview_requests(self._recipe(entry), stage)
        editing = stage in {"boundary", "dewarp", "spread"} or (
            stage == "lighting" and self._region_editing
        )
        show_input = mode != "Stage output" or editing
        show_output = mode != "Stage input"
        left, right = "Stage input", "Stage output"
        if stage == "dewarp" and requests.output.dewarp_method in ("auto", "uvdoc"):
            # Draw residual guides in the coordinate system they will be applied to.
            requests = requests._replace(input=replace(requests.output, dewarp_model=None))
            left = "Before manual adjustment"
        if stage == "result":
            left = "Original"
            right = "Draft result" if draft is not None else "Result"
        for canvas, caption, title, visible in (
            (self.before, self.before_caption, left, show_input),
            (self.after, self.after_caption, right, show_output),
        ):
            canvas.parentWidget().setVisible(visible)
            canvas.setVisible(visible)
            canvas.setAccessibleName(title)
            caption.setText(title)
            caption.setVisible(show_input and show_output)
        if self.before.image_size != (0, 0):
            self._load_canvas_geometry()

        def read(path):
            pixels = imread_unicode(path)
            if pixels is None:
                raise OSError(f"Cannot read preview image: {path}")
            return pixels

        suggest_split = (
            AMBIGUOUS_SPREAD_REASON in entry.review_reasons
            and stage in {"spread", "result"}
            and show_input
        )

        def preview(before, after):
            # Re-evaluate the displayed frame. A suggestion must never create a pending edit.
            ratio = None
            if suggest_split and before is not None and not cancelled.is_set():
                candidate = detect_spread_gutter(before)
                if candidate is not None:
                    ratio = candidate.x / before.shape[1]
            return generation, before, after, ratio, None

        def worker():
            try:
                if cancelled.is_set():
                    return generation, None, None, None, "Preview cancelled"
                if stage == "result" and draft is None:
                    before = read(original_path) if show_input else None
                    after = read(current_path) if show_output and not cancelled.is_set() else None
                    return preview(before, after)
                source = read(original_path)

                def render(request):
                    if request.photo_disabled:
                        request = bind_photo(request, photo_id, photo_parents, original_path)
                        request = replace(request, stage_cache=self.controller.processing_cache)
                    pixels = process_document_page(
                        source,
                        replace(
                            request,
                            cancel_cb=cancelled.is_set,
                            docshadow_gain=self.controller.docshadow_gain,
                        ),
                    ).image
                    if pixels.ndim == 2 or pixels.shape[2] == 1:
                        return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
                    return pixels

                if stage == "result":
                    before = source if show_input else None
                    after = render(draft) if show_output else None
                    return preview(before, after)

                before = render(requests.input) if show_input else None
                after = None
                if show_output:
                    after = (
                        before
                        if show_input and requests.input == requests.output
                        else render(requests.output)
                    )
                return preview(before, after)
            except Exception as exc:
                return generation, None, None, None, str(exc)

        future = self._preview_executor.submit(worker)
        future.add_done_callback(
            lambda job: self._preview_results.put(job.result()) if not job.cancelled() else None
        )

    def _load_canvas_geometry(self):
        entry = self._entry()
        if entry is None or self.before.image_size == (0, 0):
            return
        request = self._recipe(entry)
        stage = self.active_stage
        self.before.set_mode(
            "corners" if stage == "boundary" else "waves" if stage == "dewarp" else "view"
        )
        outline = stage == "result" and self.view_mode.currentText() == "Compare"
        corners = request.perspective_points if stage == "boundary" or outline else None
        if corners is not None:
            width, height = self.before.image_size
            corners = tuple((x / max(1, width - 1), y / max(1, height - 1)) for x, y in corners)
        model = request.dewarp_model
        columns = stage == "dewarp" and self._column_guides
        self.before.set_geometry(
            corners=corners,
            curves=(model.column_curves if columns else model) if model else None,
            columns=columns,
            outline=outline,
        )
        self.before.set_split_ratio(
            self.split_ratio.value() / 100 if stage == "spread" else self._suggested_split
        )
        if stage == "lighting" and self._region_editing:
            self.before.set_mode("region")
            self.before.set_region(request.shadow_protected_region)

    @staticmethod
    def _clear_form(form):
        while form.rowCount():
            form.removeRow(0)

    def _change_photo_flag(self, flag, checkbox):
        entry = self._entry()
        if not (
            entry and entry.spread_sources and getattr(entry.spread_sources[0], "photo_order", ())
        ):
            return
        request = self._recipe(entry)
        flags = request.photo_disabled
        # A corner drag can create a frame after the controls were built.
        if flag in {"raw", "layout"} and request.perspective_points is not None:
            checkbox.setChecked(flag in flags if flag == "raw" else flag not in flags)
            checkbox.setEnabled(False)
            self._set_status(checkbox.toolTip())
            return
        disabled = checkbox.isChecked() if flag == "raw" else not checkbox.isChecked()
        if disabled != (flag in flags):
            updated = (*flags, flag) if disabled else tuple(f for f in flags if f != flag)
            self._change(photo_disabled=updated)

    def _build_stage_controls(self):
        self._loading = True
        self._clear_form(self.stage_form)
        self._clear_form(self.stage_advanced_form)
        stage = self.active_stage
        self.stage_title.setText(STAGE_TITLES[self.stages.currentIndex()])
        # Give the two boundary decisions priority over recalculation and resets.
        self.inspector_layout.removeWidget(self.stage_controls)
        anchor = self.scope if stage in {"boundary", "spread"} else self.retry
        self.inspector_layout.insertWidget(
            self.inspector_layout.indexOf(anchor), self.stage_controls
        )
        entry = self._entry()
        request = self._recipe(entry) if entry else PageProcessingRequest()
        self.stage_controls.setEnabled(
            entry is not None or (stage == "result" and bool(self._selected_ids))
        )
        self.stage_controls.setVisible(entry is not None)
        self.auto_button.setEnabled(entry is not None and stage not in {"spread", "result"})
        self.off_button.setEnabled(entry is not None and stage not in {"spread", "result"})
        self.auto_button.setVisible(entry is not None and stage not in {"spread", "result"})
        self.off_button.setVisible(entry is not None and stage not in {"spread", "result"})
        self.reset_button.setVisible(entry is not None and stage not in {"spread", "result"})
        self.reset_button.setEnabled(entry is not None)
        self.undo_button.setVisible(entry is not None)
        self.redo_button.setVisible(entry is not None)
        self.advanced_toggle.setVisible(entry is not None)
        self.advanced.setVisible(entry is not None and self.advanced_toggle.isChecked())

        def action(text, callback):
            button = QPushButton(text)
            if text in {"Process selected pages", "Create two pages"}:
                button.setProperty("primary", True)
            button.clicked.connect(callback)
            button.setEnabled(
                bool(self._selected_ids) if text == "Process selected pages" else entry is not None
            )
            self.stage_form.addRow(button)
            return button

        def choice(label, value, options, callback, *, advanced=False):
            combo = QComboBox()
            combo.setAccessibleName(label)
            for title, key in options:
                combo.addItem(title, key)
            combo.setCurrentIndex(max(0, combo.findData(value)))
            combo.currentIndexChanged.connect(lambda _index: callback(combo.currentData()))
            (self.stage_advanced_form if advanced else self.stage_form).addRow(label, combo)
            return combo

        def number(label, value, low, high, step, callback):
            spin = QDoubleSpinBox()
            spin.setAccessibleName(label)
            spin.setKeyboardTracking(False)
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setValue(value)
            spin.valueChanged.connect(callback)
            self.stage_form.addRow(label, spin)
            return spin

        if entry and entry.spread_sources and getattr(entry.spread_sources[0], "photo_order", ()):
            photo_controls = {
                "boundary": ("raw", "Use full photograph"),
                "dewarp": ("waves", "Photo wave correction"),
                "deskew": ("tilt", "Photo tilt"),
                "lighting": ("tone_adjust", "Photo tone"),
                "layout": ("layout", "Photo framing"),
            }
            if stage in photo_controls:
                flag, label = photo_controls[stage]
                checkbox = QCheckBox(label)
                flags = request.photo_disabled
                checkbox.setChecked(flag in flags if flag == "raw" else flag not in flags)
                if flag in {"raw", "layout"}:
                    checkbox.setToolTip("Reset the boundary corners before changing the frame.")
                    checkbox.setEnabled(request.perspective_points is None)
                checkbox.clicked.connect(lambda: self._change_photo_flag(flag, checkbox))
                self.stage_form.addRow(checkbox)

        if stage == "boundary":
            self.stage_form.addRow(QLabel("Drag the four corners on the source image."))
            keep = action("Keep full source", self._keep_full_source)
            if entry is not None and entry.entry_id in self.controller.pending_splits:
                keep.setEnabled(False)
                keep.setToolTip("Finish or discard the pending split first.")
        elif stage == "spread":
            self.split_ratio = number(
                "Split position (%)",
                self.controller.pending_splits.get(entry.entry_id, 0.5) * 100 if entry else 50,
                5,
                95,
                0.5,
                self._split_position_changed,
            )
            split_note = QLabel(
                "Splitting resets shape corrections. Use File to restore the original spread."
            )
            split_note.setObjectName("reviewNote")
            self.stage_form.addRow(split_note)
            split = action("Create two pages", self._split)
            split.setAccessibleDescription(split_note.text())
            if entry and SPREAD_REASONS.intersection(entry.review_reasons):
                keep = action("Keep whole", self._keep_full_source)
                keep.setEnabled(entry.entry_id not in self.controller.pending_splits)
                keep.setToolTip("Discard a pending split first to keep the image whole.")
            if entry and self.controller.can_restore_spread(entry.entry_id):
                action(self.restore_spread_action.text(), self.restore_spread_action.trigger)
        elif stage == "orientation":
            options = [("Automatic", "auto"), ("Off", "none")]
            if request.orientation_method in {"90", "180", "270"}:
                options.append(
                    (f"{request.orientation_method}° clockwise", request.orientation_method)
                )
            choice(
                "Orientation",
                request.orientation_method,
                options,
                lambda value: self._change(orientation_method=value, manual_rotation_degrees=0),
            )
            self.stage_form.addRow(
                "Manual rotation", QLabel(f"{request.manual_rotation_degrees}° clockwise")
            )
            action("Rotate left", lambda: self._rotate(False))
            action("Rotate right", lambda: self._rotate(True))
        elif stage == "dewarp":
            hint = QLabel(
                "Drag guides along printed lines. Alt+click adds a point. Right-click removes it."
            )
            hint.setWordWrap(True)
            self.stage_form.addRow(hint)
            self.wave_method = choice(
                "Method",
                request.dewarp_method,
                [
                    ("Automatic", "auto"),
                    ("UVDoc", "uvdoc"),
                    ("Text lines", "textline"),
                    ("Off", "none"),
                ],
                lambda value: self._change(dewarp_method=value, dewarp_model=None),
            )
            self.wave_axis = choice(
                "Guides",
                self._column_guides,
                [("Rows", False), ("Columns", True)],
                self._switch_guides,
            )
            action("Detect editable guides", self._detect_guides)
            action("Reset this axis", self._reset_guides)
        elif stage == "deskew":
            number(
                "Angle (degrees)",
                request.deskew_angle_degrees or 0,
                -20,
                20,
                0.1,
                lambda value: self._change(deskew_method="manual", deskew_angle_degrees=value),
            )
            choice(
                "Method",
                request.deskew_method,
                [("Automatic", "hybrid"), ("Hough lines", "hough"), ("Off", "none")],
                lambda value: self._change(deskew_method=value),
                advanced=True,
            )
        elif stage == "lighting":
            number(
                "Correction strength",
                request.shadow_strength,
                0,
                1,
                0.05,
                lambda value: self._change(shadow_strength=value),
            )
            action("Protect an area", self._protect_region)
            action("Clear protected area", lambda: self._change(shadow_protected_region=None))
            choice(
                "Method",
                request.shadow_method,
                [
                    ("Automatic", "auto"),
                    ("Classical", "classical"),
                    ("DocShadow", "docshadow"),
                    ("Off", "none"),
                ],
                lambda value: self._change(shadow_method=value),
                advanced=True,
            )
        elif stage == "cleanup":
            choice(
                "Output",
                request.postprocess_name,
                [*_OUTPUT_STYLES, ("Grayscale", "Grayscale"), ("Sharpen", "Sharpen")],
                lambda value: self._change(postprocess_name=value),
            )
            settings = request.preprocess_settings or PreprocessSettings()
            number(
                "Contrast",
                settings.contrast,
                0.5,
                2.5,
                0.05,
                lambda value: self._change_preprocess(contrast=value),
            )
            number(
                "Brightness",
                settings.brightness,
                -80,
                80,
                1,
                lambda value: self._change_preprocess(brightness=int(value)),
            )
            number(
                "Denoise",
                settings.denoise,
                0,
                15,
                1,
                lambda value: self._change_preprocess(denoise=int(value)),
            )
            binarization = settings.binarization_method
            if settings.apply_threshold and binarization == BINARIZATION_NONE:
                binarization = BINARIZATION_FIXED
            choice(
                "Binarization",
                binarization,
                [
                    ("None", BINARIZATION_NONE),
                    ("Fixed", BINARIZATION_FIXED),
                    ("Otsu", "otsu"),
                    ("Sauvola", "sauvola"),
                    ("Wolf", "wolf"),
                ],
                lambda value: self._change_preprocess(
                    binarization_method=value, apply_threshold=False
                ),
                advanced=True,
            )
            choice(
                "Despeckle",
                settings.despeckle_strength,
                [
                    ("None", DESPECKLE_NONE),
                    ("Light", DESPECKLE_CONSERVATIVE),
                    ("Medium", DESPECKLE_NORMAL),
                    ("Strong", DESPECKLE_STRONG),
                ],
                lambda value: self._change_preprocess(despeckle_strength=value),
                advanced=True,
            )
        elif stage == "layout":
            paper = choice(
                "Paper",
                request.page_layout,
                [
                    ("Keep source", "none"),
                    ("Auto · enlarge small pages", "auto"),
                    ("A4", "a4"),
                    ("A5", "a5"),
                    ("Letter", "letter"),
                ],
                lambda value: self._change(page_layout=value),
            )
            note = QLabel()
            self.stage_form.addRow(note)
            margins = number(
                "Margins (mm)",
                request.page_margin_mm,
                0,
                40,
                1,
                lambda value: self._change(page_margin_mm=value),
            )
            dpi = number(
                "Output DPI",
                request.page_dpi,
                72,
                1200,
                25,
                lambda value: self._change(page_dpi=int(value)),
            )
            horizontal = choice(
                "Horizontal position",
                request.horizontal_alignment,
                [("Left", "left"), ("Center", "center"), ("Right", "right")],
                lambda value: self._change(horizontal_alignment=value),
                advanced=True,
            )
            vertical = choice(
                "Vertical position",
                request.vertical_alignment,
                [("Top", "top"), ("Center", "center"), ("Bottom", "bottom")],
                lambda value: self._change(vertical_alignment=value),
                advanced=True,
            )

            def describe_layout():
                auto = paper.currentData() == "auto"
                for widget in (margins, horizontal, vertical):
                    widget.setEnabled(not auto)
                note.setVisible(auto)
                if auto:
                    threshold, target = auto_resolution_limits(int(dpi.value()))
                    note.setText(
                        f"If the long edge is below {threshold:,} px, enlarge it toward "
                        f"{target:,} px, up to 2×. Keep larger pages at their original resolution."
                    )

            paper.currentIndexChanged.connect(describe_layout)
            dpi.valueChanged.connect(describe_layout)
            describe_layout()
        else:
            if not entry or not entry.recovery_required:
                action("Process selected pages", self._process_automatically)
            action("Replace from file", self._replace_from_file)
            action("Retake with camera", self._retake)
        self._loading = False
        for label in self.stage_controls.findChildren(QLabel):
            label.setWordWrap(True)
        self._update_stage_state()
        self._update_batch_controls()
        self._update_workspace_layout()

    def _update_stage_state(self):
        entry = self._entry()
        restorable = self._restorable_entry() is not None
        self.restore_spread_action.setEnabled(restorable)
        self.copy_spread_action.setEnabled(restorable)
        if self.restore_spread.isHidden() == restorable:
            self.restore_spread.setVisible(restorable)
            if not self.style_tools.isHidden():
                self._layout_style_tools()
        failed = bool(entry and entry.entry_id in self.controller.errors)
        pending = bool(entry and entry.entry_id in self.controller.drafts)
        review = bool(entry and self.active_stage == "result" and needs_attention(entry))
        self.review_bar.setVisible(review)
        if review:
            self.review_note.setText(_review_note(entry))
            cleanup = bool(BOOK_REASONS.intersection(entry.review_reasons))
            resolution = bool(LAYOUT_REASONS.intersection(entry.review_reasons))
            output_only = (cleanup or resolution) and (BOOK_REASONS | LAYOUT_REASONS).issuperset(
                entry.review_reasons
            )
            boundary = (not entry.recovery_required or entry.needs_review) and not output_only
            spread = bool(SPREAD_REASONS.intersection(entry.review_reasons))
            self.check_split.setVisible(spread)
            self.edit_cleanup.setVisible(cleanup)
            self.edit_layout.setVisible(resolution)
            self.edit_boundaries.setVisible(boundary and not spread)
            self.keep_source.setText("Keep whole" if spread else "Keep full source")
            self.keep_source.setVisible(boundary)
            self.reprocess.setVisible(entry.recovery_required)
            ready = (
                not self.controller.busy and entry.entry_id not in self.controller.pending_splits
            )
            self.keep_source.setEnabled(ready)
            self.reprocess.setEnabled(ready)
        self._sync_output_style()
        self.retry.setText("Retry changes" if failed else "Apply pending changes")
        self.retry.setVisible(failed or (pending and not self.controller.busy))
        self.discard.setVisible(
            bool(
                entry
                and (
                    entry.entry_id in self.controller.drafts
                    or entry.entry_id in self.controller.pending_splits
                )
            )
        )
        can_undo = bool(entry and self.controller.can_undo(entry.entry_id))
        self.undo_button.setEnabled(can_undo)
        self.undo_action.setEnabled(can_undo)
        can_redo = bool(entry and self.controller.can_redo(entry.entry_id))
        self.redo_button.setEnabled(can_redo)
        self.redo_action.setEnabled(can_redo)
        self._update_export_state()
        if entry is None:
            self.stage_state.setText(
                f"{len(self._selected_ids)} pages selected"
                if len(self._selected_ids) > 1
                else "Choose one page to inspect this stage"
            )
            self.scope.hide()
            return
        self.scope.show()
        self.scope.setText("Edits affect the current page")
        summary = stage_status(
            self.active_stage,
            self._recipe(entry),
            entry.committed_processing.diagnostics if entry.committed_processing else None,
            crop_state=entry.crop_state,
            pending=entry.entry_id in self.controller.drafts,
            error=self.controller.errors.get(entry.entry_id),
        )
        state_text = {
            "pending": "Changes pending" if pending else "Needs review",
            "applied": "Applied",
            "not needed": "No correction needed",
            "rejected": "Correction not applied",
            "edited": "Manually adjusted",
            "off": "Disabled",
            "error": "Needs attention",
        }[summary.status]
        detail = {
            "crop_missing": "Set the page edges or keep the full image.",
            "crop_proposed": "Check the proposed page corners.",
            "full_source_confirmed": "Full source kept.",
            "disabled": "",
            "already_upright": "The page is already upright.",
            "no_shadow_detected": "No shadow was detected.",
            "angle_below_threshold": "The page is already straight.",
            "binding_curl_left": "Straightened text near the left binding.",
            "binding_curl_right": "Straightened text near the right binding.",
            "local_text_flow": "Straightened the page using the direction of nearby words.",
        }.get(summary.detail, summary.detail.replace("_", " "))
        if (
            self.active_stage == "layout"
            and not pending
            and not failed
            and entry.committed_processing
        ):
            layout = entry.committed_processing.diagnostics.get("layout")
            if isinstance(layout, dict) and type(layout.get("effective_dpi")) is int:
                labels = {
                    "detail_upscale": "Enlarged with edge refinement",
                    "detail_reduce": "Reduced with edge refinement",
                    "area": "Reduced",
                    "cubic": "Enlarged",
                    "nearest": "Enlarged · two-tone",
                    "source": "Original size",
                }
                mode = labels.get(str(layout.get("sampling")), "Original size")
                detail = (
                    f"{mode} · about {layout['effective_dpi']} source pixels per inch on paper."
                )
        if self.active_stage in {"boundary", "result"} and needs_attention(entry) and not failed:
            if not pending:
                state_text = "Needs review"
            detail = _review_note(entry) if self.active_stage == "boundary" else ""
        if self.active_stage == "spread" and not failed:
            state_text, detail = "Move the dashed line between the pages.", ""
        self.stage_state.setText(state_text + (f"\n{detail}" if detail else ""))
        if self.active_stage == "spread" and entry.entry_id in self.controller.pending_splits:
            self.stage_state.setText(
                "Split position saved. Create two pages or discard this change."
            )

    def _advanced_changed(self, checked):
        self.advanced.setVisible(checked)
        self.advanced_toggle.setText("Fewer options" if checked else "More options")
        self._update_batch_controls()

    def _change(self, **fields):
        if self._loading:
            return
        entry = self._entry()
        if entry is None:
            return
        request = replace(self._recipe(entry), **fields)
        if (
            self._safe(lambda: self.controller.set_stage_recipe(entry.entry_id, request))
            is not False
        ):
            self._edit_timer.start()
            self._update_stage_state()
            self._request_preview()

    def _change_preprocess(self, **fields):
        entry = self._entry()
        if entry is not None:
            settings = self._recipe(entry).preprocess_settings or PreprocessSettings()
            self._change(preprocess_settings=replace(settings, **fields))

    def _keep_full_source(self):
        entry = self._entry()
        if entry is None or entry.entry_id in self.controller.pending_splits:
            return
        if self._safe(lambda: self.controller.keep_full_source(entry.entry_id)) is not False:
            self._edit_timer.stop()
            self._process_pages([entry.entry_id])
            self._refresh_document()

    def _sync_output_style(self):
        if self.active_stage != "result" or not self._selected_ids:
            return
        selected = set(self._selected_ids)
        styles = {
            _output_style(self._recipe(page))
            for page in self.controller.session.entries
            if page.entry_id in selected
        }
        name = next(iter(styles)) if len(styles) == 1 else "Mixed styles"
        # Manual-only modes and a mixed selection have no equivalent preset. Do not
        # show Natural or write a recipe just because the user navigated to Result.
        with QSignalBlocker(self.output_style):
            self.output_style.setPlaceholderText(name)
            self.output_style.setCurrentIndex(self.output_style.findData(name))
        can_change = not self.controller.busy
        split = bool(selected.intersection(self.controller.pending_splits))
        self.output_style.setEnabled(can_change and not split)
        scope = "this page" if len(selected) == 1 else f"{len(selected)} selected pages"
        self.output_style.setToolTip(
            "Finish or discard the pending split before changing appearance."
            if split
            else f"Change the appearance of {scope}. Book cleans binding marks and defaults to A5."
        )
        self.style_all.setEnabled(
            can_change
            and self.output_style.currentIndex() >= 0
            and not self.controller.pending_splits
        )
        self.style_all.setToolTip(
            "Finish or discard pending splits before applying a style to all pages."
            if self.controller.pending_splits
            else "Apply this appearance to every page, including pages hidden by the filter."
        )

    def _style_changed(self, index):
        if index >= 0 and not self._loading:
            self._apply_output_style(all_pages=False)

    def _apply_output_style(self, *, all_pages):
        name = self.output_style.currentData()
        if not name or not self._selected_ids or self.active_stage != "result":
            return
        ids = self.workspace.targets(self._selected_ids, all_pages=all_pages)
        if self.controller.busy or set(ids).intersection(self.controller.pending_splits):
            self._sync_output_style()
            return
        if len(ids) > 1:
            scope = (
                f"all {len(ids)} available pages in this document"
                if all_pages
                else f"{len(ids)} selected pages"
            )
            text = f"Apply {self.output_style.currentText()} to {scope}?"
            if all_pages:
                hidden = len(ids) - len(self._visible_rows())
                if hidden:
                    text += f"\nThis includes {hidden} hidden by the current filter."
            text += "\nEach page keeps its geometry, lighting and margins."
            if name == "Book":
                text += "\nBook cleans the binding and sets pages without a paper size to A5."
            if name != "Black and White":
                text += " Manual binarization will be turned off."
            if (
                QMessageBox.question(
                    self,
                    "Apply appearance",
                    text,
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                != QMessageBox.StandardButton.Yes
                or self.controller.busy
                or ids != self.workspace.targets(self._selected_ids, all_pages=all_pages)
            ):
                self._sync_output_style()
                return
        if self._safe(lambda: self.controller.set_output_style(ids, name)) is not False:
            self._edit_timer.stop()
            if self.view_mode.currentText() == "Stage input":
                with QSignalBlocker(self.view_mode):
                    self.view_mode.setCurrentText("Stage output")
            self._process_pages(ids)
            self._refresh_document()
        self._sync_output_style()

    def _stage_intent(self, automatic):
        entry = self._entry()
        if entry is None:
            return
        if (
            automatic
            and QMessageBox.question(
                self,
                "Reset stage settings",
                f"Reset {self.stage_title.text()} for page {self._page_number(entry.entry_id)}?\n"
                "Manual settings for this stage will be removed. Other stages are kept.\n"
                "You can undo this change later.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            != QMessageBox.StandardButton.Yes
        ):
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
        self._step_edit(self.controller.undo_edit)

    def _redo_edit(self):
        self._step_edit(self.controller.redo_edit)

    def _step_edit(self, operation):
        entry = self._entry()
        if entry is None:
            return
        self._edit_timer.stop()
        if self._safe(lambda: operation(entry.entry_id)):
            draft = self.controller.drafts.get(entry.entry_id)
            if draft is not None and entry.entry_id not in self.controller.pending_splits:
                self._process_pages([entry.entry_id])
            self._build_stage_controls()
            self._request_preview()

    def _process_pages(self, identities, *, automatic=False):
        self._safe(lambda: self.controller.process_pages(identities, automatic=automatic))

    def _process_selected(self):
        if self._selected_ids:
            self._process_pages(tuple(self._selected_ids))

    def _discard_changes(self):
        self._edit_timer.stop()
        self._safe(lambda: self.controller.discard_drafts(tuple(self._selected_ids)))
        self._build_stage_controls()
        self._request_preview()

    def _update_preserved_menu(self):
        self.reopen_menu.clear()
        preserved = self.controller.preserved_documents
        self.reopen_menu.setEnabled(bool(preserved))
        for key, name in reversed(preserved.items()):
            action = self.reopen_menu.addAction(name.replace("&", "&&"))
            action.triggered.connect(lambda _checked=False, key=key: self._reopen_document(key))

    def _document_switch_ready(self):
        if self.capture.has_pending_delivery or self.capture.service.snapshot().busy:
            self._set_status(
                "Finish the camera task or resolve the captured pages before switching documents."
            )
            return False
        if self.controller.busy:
            self._set_status("Wait for the current task or cancel it before switching documents.")
            return False
        return True

    def _new_document(self):
        self._choose_document("New project", "Preserve and start new", self.controller.new_project)

    def _open_project(self):
        if not self._document_switch_ready():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", "", "UniScan project (*.uniscan)"
        )
        if path:
            self._choose_document(
                "Open project",
                "Preserve and open",
                lambda: self.controller.open_project(Path(path)),
            )

    def _save_project_as(self):
        if not self._document_switch_ready():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save project as", "Project.uniscan", "UniScan project (*.uniscan)"
        )
        if not path or not self._document_switch_ready():
            return
        target = Path(path)
        if target.suffix.lower() != ".uniscan":
            target = Path(path + ".uniscan")
            if (
                target.exists()
                and QMessageBox.question(self, "Save project as", f"Replace {target.name}?")
                != QMessageBox.StandardButton.Yes
            ):
                return
        if self._safe(lambda: self.controller.save_project_as(target)) is not False:
            self._set_status(f"Project copy saved to {target}")

    def _reopen_document(self, key):
        self._choose_document(
            "Reopen preserved document",
            "Preserve and reopen",
            lambda: self.controller.reopen_document(key),
        )

    def _choose_document(self, title, action, switch):
        if not self._document_switch_ready():
            return
        if self.controller.session.has_recoverable_state or self.controller.legacy_recovery:
            dialog = QMessageBox(self)
            dialog.setWindowTitle(title)
            dialog.setText("Preserve the current document before switching?")
            dialog.setInformativeText(
                "Pages, pending edits and recovery records can be reopened "
                "from File → Reopen preserved document."
            )
            proceed = dialog.addButton(action, QMessageBox.ButtonRole.AcceptRole)
            cancel = dialog.addButton(QMessageBox.StandardButton.Cancel)
            dialog.setDefaultButton(cancel)
            dialog.exec()
            if dialog.clickedButton() != proceed:
                return
        self._activate_document(switch)

    def _activate_document(self, switch):
        # A modal dialog can deliver timers, camera frames and controller results.
        if not self._document_switch_ready() or self._safe(switch) is False:
            return
        self._edit_timer.stop()
        self._preview_cancel.set()
        self._preview_generation += 1
        self._view_states.clear()
        self._last_unavailable_problem = None
        self._canvas_keys = {"before": None, "after": None}
        self.before.clear()
        self.after.clear()
        self._row_signature = None
        self._retake_id = None
        self.tabs.setCurrentIndex(0)
        self.capture.set_retake_target(None)
        self.workspace = self.controller.workspace
        self.filter.blockSignals(True)
        self.filter.setCurrentIndex(0)
        self.filter.blockSignals(False)
        self._selected_ids = self.controller.selected_ids.copy()
        self._automatic_imports.clear()
        self._book_imports.clear()
        self._capture_automatic = None
        self._refresh_document()
        self._set_stage("result", correcting=False)

    def _review_page_recovery(self):
        session = self.controller.session
        missing = session.quarantined_pages
        if not missing:
            return
        revision = self.controller.recovery_revision
        available = len(session)
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Document recovery")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"{available} of {available + len(missing)} pages are available for export.")
        dialog.setInformativeText(
            "\n".join(f"Page {p.position} · {p.name} — {p.reason}" for p in missing)
            + "\n\nRetry after repairing the files listed in Details. "
            "A partial export omits the unavailable pages and keeps their recovery data."
        )
        dialog.setDetailedText(
            f"Page metadata: {self.controller.autosave_path}\n"
            + "\n".join(
                f"Page {p.position} · {session.store.pages_dir / p.entry_id}" for p in missing
            )
        )
        retry = dialog.addButton("Retry recovery", QMessageBox.ButtonRole.ActionRole)
        allow = None
        if available and not self.controller.partial_export_allowed:
            allow = dialog.addButton(
                f"Allow export of {available} available page(s)", QMessageBox.ButtonRole.AcceptRole
            )
            allow.setEnabled(not self.controller.busy)
        cancel = dialog.addButton(QMessageBox.StandardButton.Close)
        dialog.setDefaultButton(cancel)
        dialog.exec()
        if dialog.clickedButton() == retry:
            self._activate_document(self.controller.retry_recovery)
        elif allow is not None and dialog.clickedButton() == allow:
            self._safe(lambda: self.controller.allow_partial_export(revision))
            self._refresh_document()

    def _review_legacy_recovery(self):
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Recovered edits need review")
        dialog.setText("Some previous edits could not be matched safely to their source pages.")
        dialog.setInformativeText(
            "Export is paused. Review the details before discarding these unverified edits. "
            f"The original recovery file will remain at {self.controller.legacy_drafts_path}."
        )
        dialog.setDetailedText(
            json.dumps(self.controller.legacy_recovery, ensure_ascii=False, indent=2)
        )
        dialog.setStandardButtons(
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel
        )
        dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if dialog.exec() == QMessageBox.StandardButton.Discard:
            self._safe(self.controller.discard_legacy_recovery)
            self._refresh_document()

    def _split_position_changed(self, value):
        if not self._loading and self._entry() is not None:
            self._safe(
                lambda: self.controller.set_split_position(self._entry().entry_id, value / 100)
            )
            self.before.set_split_ratio(value / 100)
            self._update_stage_state()

    def _process_automatically(self):
        if self._selected_ids and not self.controller.busy:
            self._process_pages(tuple(self._selected_ids), automatic=True)

    def _corners_changed(self, points):
        if self.active_stage == "boundary":
            width, height = self.before.image_size
            self._change(
                perspective_points=tuple((x * (width - 1), y * (height - 1)) for x, y in points),
                full_source_confirmed=False,
            )

    def _switch_guides(self, columns):
        self._column_guides = columns
        self._load_canvas_geometry()

    def _save_guides(self, model):
        method = self._recipe(self._entry()).dewarp_method
        if method not in ("auto", "uvdoc"):
            method = "textline" if model else "none"
        self._change(dewarp_method=method, dewarp_model=model)
        with QSignalBlocker(self.wave_method):
            self.wave_method.setCurrentIndex(self.wave_method.findData(method))
        self._load_canvas_geometry()

    def _detect_guides(self):
        from uniscan.core.axis_guides import detect_guides
        from uniscan.core.dewarp import estimate_textline_dewarp_model

        gray = self.before.analysis_gray()
        if gray is None:
            self._set_status("Wait for the stage input to load.")
            return
        model = detect_guides(gray)
        if model is None:
            model, _ = estimate_textline_dewarp_model(gray)
        if model is None:
            self._set_status("No reliable curved guides found. Existing guides kept.")
            return
        self.wave_axis.setCurrentIndex(int(model.column_curves is not None))
        self._save_guides(model)

    def _reset_guides(self):
        model = self._recipe(self._entry()).dewarp_model
        if model is None:
            return
        if self._column_guides:
            model = replace(model, column_curves=None)
            if model.control_curves is None and not any(y for _, y in model.control_points):
                model = None
        elif model.column_curves:
            model = replace(
                model, control_curves=None, control_points=((0.0, 0.0), (0.5, 0.0), (1.0, 0.0))
            )
        else:
            model = None
        self._save_guides(model)

    def _curves_changed(self, curves):
        if self.active_stage != "dewarp":
            return
        model = (
            curves
            if isinstance(curves, DewarpModel)
            else DewarpModel(
                method="textline",
                source="user",
                control_points=curves["control_points"],
                control_curves=curves["control_curves"],
            )
        )
        previous = self._recipe(self._entry()).dewarp_model
        if self._column_guides:
            base = previous or DewarpModel("textline", ((0.0, 0.0), (0.5, 0.0), (1.0, 0.0)))
            model = replace(base, source="user", column_curves=model.control_curves)
        elif previous is not None:
            model = replace(
                model, column_curves=previous.column_curves, pin_edges=previous.pin_edges
            )
        self._save_guides(model)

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
        signature = (
            tuple((page.entry_id, page.name) for page in entries),
            self._page_numbers,
            tuple(self._selected_ids),
        )
        if getattr(self, "_batch_signature", None) != signature:
            previous = self.batch_source.currentData()
            self.batch_source.blockSignals(True)
            self.batch_source.clear()
            for number, page in zip(self._page_numbers, entries, strict=True):
                self.batch_source.addItem(f"{number} · {page.name}", page.entry_id)
            wanted = previous or (self._selected_ids[0] if self._selected_ids else None)
            self.batch_source.setCurrentIndex(max(0, self.batch_source.findData(wanted)))
            self.batch_source.blockSignals(False)
            self._batch_signature = signature
        self.batch_process.setText(f"Process selected pages ({len(self._selected_ids)})")
        self.batch_process.setToolTip(
            "Process each selected page using its own saved settings; manual corrections are kept"
        )
        self.batch_process.setEnabled(bool(self._selected_ids) and not self.controller.busy)
        self._update_batch_summary()
        self.process_selection.setEnabled(not self.controller.busy)
        self.batch_panel.setVisible(
            self._correcting and (len(self._selected_ids) > 1 or self.advanced_toggle.isChecked())
        )
        self.batch_process.setVisible(len(self._selected_ids) > 1)

    def _batch_targets(self):
        source_id = self.batch_source.currentData()
        ids = self.workspace.targets(
            self._selected_ids, all_pages=self.batch_scope.currentIndex() == 1
        )
        return tuple(identity for identity in ids if identity != source_id)

    def _update_batch_summary(self, *_args):
        if not hasattr(self, "batch_copy"):
            return
        reusable = self.active_stage not in {"boundary", "spread", "result"}
        source_id = self.batch_source.currentData()
        targets = self._batch_targets()
        visible = {row.entry_id for row in self._visible_rows()}
        hidden = sum(identity not in visible for identity in targets)
        source_index = self.workspace.index_for_id(source_id) if source_id else None
        self.batch_summary.setText(
            f"Copy {self.stage_title.text()} from page {self._page_numbers[source_index]} "
            f"to {len(targets)} page(s)."
            + (f" {hidden} target page(s) are hidden by the filter." if hidden else "")
            + " Only this stage's settings are replaced."
            if reusable and source_index is not None
            else "Choose a reusable stage. Boundaries, splitting and Result are not copied."
        )
        self.batch_copy.setEnabled(
            bool(source_id and targets and reusable) and not self.controller.busy
        )
        for widget in (
            self.batch_source_label,
            self.batch_source,
            self.batch_scope,
            self.batch_copy,
        ):
            widget.setVisible(reusable)
        self.batch_source.setEnabled(reusable and not self.controller.busy)
        self.batch_scope.setEnabled(not self.controller.busy)
        self.batch_source.setToolTip(self.batch_source.currentText())

    def _copy_stage(self):
        from uniscan.application.stage_workflow import override_stage_request

        source_id = self.batch_source.currentData()
        entry = next(
            (page for page in self.controller.session.entries if page.entry_id == source_id), None
        )
        if entry is None or self.active_stage in {"boundary", "spread", "result"}:
            self._set_status("Choose a reusable stage and its source page")
            return
        ids = self._batch_targets()
        if not ids or self.controller.busy:
            return
        if (
            QMessageBox.question(
                self,
                "Copy stage settings",
                self.batch_summary.text() + "\nContinue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self._edit_timer.stop()
        source = self._recipe(entry)
        for page in self.controller.session.entries:
            if page.entry_id in ids:
                if (
                    self._safe(
                        lambda page=page: self.controller.set_stage_recipe(
                            page.entry_id,
                            override_stage_request(self._recipe(page), source, self.active_stage),
                        )
                    )
                    is False
                ):
                    self._refresh_document()
                    return
        self._process_pages(ids)
        self._refresh_document()

    def _update_export_state(self):
        blockers = self.controller.export_blockers()
        enabled = self.controller.can_export
        session = self.controller.session
        partial = self.controller.partial_export_allowed
        short = self.height() < 560
        signature = (
            blockers,
            tuple((page.entry_id, needs_attention(page)) for page in session.entries),
            self._page_numbers,
            partial,
            short,
            enabled,
        )
        if getattr(self, "_export_signature", None) == signature:
            return
        self._export_signature = signature
        self.export_action.setEnabled(enabled)
        self.export_images_action.setEnabled(enabled)
        identities = {issue.entry_id for issue in blockers if issue.entry_id is not None}
        warnings = quality_warnings(session) if enabled else ()
        if enabled:
            parts = []
            if partial:
                parts.append(f"Partial export · {len(session)} available")
            if warnings:
                count = len(warnings)
                parts.append(f"{count} page{'s need' if count != 1 else ' needs'} review")
            text = "\n".join(parts) or "Ready to export"
        elif not session.entries and session.has_quarantined_pages:
            text = "Export paused: all pages are unavailable"
        elif not session.entries:
            text = "Add pages before exporting"
        else:
            parts = []
            if self.controller.busy:
                parts.append("Task running")
            if identities:
                count = len(identities)
                parts.append(f"{count} page" + ("" if count == 1 else "s"))
            if self.controller.legacy_recovery:
                parts.append("Recovered edits need review")
            text = "Export paused: " + (" · ".join(parts) or "Document unavailable")
        self.export_status.setText(text)
        # Combine the warning count and action if a separate row would hide the thumbnails.
        compact = bool(short and warnings and not partial)
        self.export_status.setVisible(not compact)
        if compact:
            label = f"Review {len(warnings)} page{'s' if len(warnings) != 1 else ''}…"
        else:
            label = "Review warnings…" if warnings else "Review export issues"
        self.export_review.setText(label)
        self.export_review.setVisible(bool(warnings or blockers) and session.has_recoverable_state)
        indices = {
            page.entry_id: position
            for page, position in zip(self.controller.session.entries, self._page_numbers)
        }
        details = "\n".join(
            self._export_issue_text(issue, indices.get(issue.entry_id)) for issue in blockers
        )
        self.export_status.setToolTip(details)
        for action in (self.export_action, self.export_images_action):
            action.setToolTip(
                f"{action.text()} ({action.shortcut().toString()})\n{text}"
                + ("\n" + details if details else "")
            )

    def _export_issue_text(self, issue, page_number=None):
        message = {
            "unverified_result": _RECOVERY_NOTE,
            "drafts": "Apply or discard the pending changes.",
            "pending_splits": "Create two pages or discard the split position.",
            "busy": "Wait for the current task to finish or cancel it.",
        }.get(issue.code, issue.message)
        if page_number is None and issue.entry_id is not None:
            index = self.workspace.index_for_id(issue.entry_id)
            if index is not None:
                page_number = self._page_numbers[index]
        return f"Page {page_number}: {message}" if page_number is not None else message

    def _show_export_issues(self):
        blockers = self.controller.export_blockers()
        if not blockers:
            warnings = quality_warnings(self.controller.session)
            if warnings:
                dialog = self._export_dialog("Review pages", warnings, review_only=True)
                self._run_export_dialog(dialog)
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Resolve export issues")
        dialog.resize(560, 360)
        layout = QVBoxLayout(dialog)
        help_text = QLabel(
            "Open an affected page to apply, retry or discard its pending changes. "
            "For running tasks, wait or use Cancel task in the workspace."
        )
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        issues = QListWidget()
        issues.setAccessibleName("Export issues")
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
        if issue.code == "quarantined":
            self._review_page_recovery()
            return True
        if issue.code.startswith("legacy") and self.controller.legacy_recovery:
            self._review_legacy_recovery()
            return True
        if issue.entry_id is None:
            return False
        if not any(page.entry_id == issue.entry_id for page in self.controller.session.entries):
            return False
        stage = "spread" if issue.entry_id in self.controller.pending_splits else "result"
        self._open_page_stage(issue.entry_id, stage)
        return True

    def _open_page_stage(self, identity, stage, *, compare=False):
        self._last_unavailable_problem = None
        self._flush_edits()
        self.tabs.setCurrentIndex(0)
        if all(row.entry_id != identity for row in self._visible_rows()):
            self.filter.setCurrentIndex(0)
        self._loading = True
        self.pages.clearSelection()
        for row in range(self.pages.count()):
            item = self.pages.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == identity:
                item.setSelected(True)
                self.pages.setCurrentItem(item)
                self.pages.scrollToItem(item)
                break
        self._loading = False
        self._selected_ids = [identity]
        self.controller.select_pages(self._selected_ids)
        self.rail_toggle.setChecked(False)
        if compare:
            with QSignalBlocker(self.view_mode):
                self.view_mode.setCurrentText("Compare")
        self._set_stage(stage, correcting=True)
        self.stages.setFocus()

    def _restorable_entry(self):
        if len(self._selected_ids) not in (1, 2) or self._retake_id:
            return None
        identity = self._selected_ids[0]
        if not self.controller.can_restore_spread(identity):
            return None
        entry = self.controller.entry(identity)
        if len(self._selected_ids) == 2:
            siblings = self.controller.session.spread_siblings(entry)
            if set(self._selected_ids) != {page.entry_id for page in siblings}:
                return None
        return entry

    def _confirm_destructive(self, title, message):
        return (
            QMessageBox.question(
                self,
                title,
                message + "\nThis cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            == QMessageBox.StandardButton.Yes
        )

    def _append_original_spread(self):
        entry = self._restorable_entry()
        if entry is not None:
            job = self._safe(lambda: self.controller.append_original_spread(entry.entry_id))
            if job:
                self._photo_imports.add(job)

    def _restore_spread(self):
        entry = self._restorable_entry()
        if entry is None:
            return
        siblings = self.controller.session.spread_siblings(entry)
        numbers = " and ".join(str(self._page_number(page.entry_id)) for page in siblings)
        scope = f"pages {numbers}" if len(siblings) > 1 else f"page {numbers}"
        if not self._confirm_destructive(
            "Restore original spread",
            f"Replace {scope} with the original spread? All edits on {scope} will be lost.",
        ):
            return
        restored = self._safe(lambda: self.controller.restore_spread(entry.entry_id))
        if not restored:
            return
        self._edit_timer.stop()
        for page in siblings:
            self._invalidate_page_views(page.entry_id)
        self._invalidate_page_views(restored)
        self.filter.setCurrentIndex(0)
        self._refresh_document()
        self._open_page_stage(restored, "result", compare=True)

    def _split(self):
        entry = self._entry()
        if entry is None:
            return
        automatic = self.automatic_new.isChecked()
        job = self._safe(
            lambda: self.controller.split_page(entry.entry_id, self.split_ratio.value() / 100)
        )
        if automatic and job:
            self._automatic_imports.add(job)
        self._refresh_document()

    def _rotate(self, clockwise):
        entry = self._entry()
        if entry is None:
            return
        turn = self._recipe(entry).manual_rotation_degrees + (90 if clockwise else -90)
        self._change(manual_rotation_degrees=turn % 360)
        self._build_stage_controls()

    def _replace_from_file(self):
        from uniscan.io.loaders import imread_unicode

        entry = self._entry()
        if entry is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Replace page", "", "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp)"
        )
        if path and self._confirm_destructive(
            "Replace page",
            f"Replace the source image for page {self._page_number(entry.entry_id)}? "
            "The current image, page boundaries and edit history will be lost.",
        ):
            replaced = self._safe(
                lambda: self.controller.replace_source(entry.entry_id, imread_unicode(Path(path)))
            )
            if replaced is False:
                return
            self._invalidate_page_views(entry.entry_id)
            self._process_pages([entry.entry_id])
            self._refresh_document()

    def _retake(self):
        if self.capture.has_pending_delivery:
            self.tabs.setCurrentIndex(1)
            self._set_status(
                "Retry adding or discard the captured frame before choosing another page to replace."
            )
            return
        entry = self._entry()
        if entry:
            self._flush_edits()
            self._retake_id = entry.entry_id
            self.capture.set_retake_target(
                f"Page {self._page_number(entry.entry_id)} · {entry.name}",
                str(entry.preview_current_path),
            )
            self.tabs.setCurrentIndex(1)
            self._set_status("The next capture will replace the selected page")

    def _delete(self):
        if self._retake_id in self._selected_ids and self.capture.has_pending_delivery:
            self.tabs.setCurrentIndex(1)
            self._set_status(
                "Retry adding or discard the captured frame before deleting its target page."
            )
            return
        selected = tuple(self._selected_ids)
        if selected and self._confirm_destructive(
            "Delete pages",
            f"Remove {len(selected)} selected page{'s' if len(selected) != 1 else ''} "
            "and all associated edits from the document?",
        ):
            self._edit_timer.stop()
            self._safe(lambda: self.controller.delete_pages(selected))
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

    def _export_dialog(self, title, warnings, *, review_only=False):
        return ExportDialog(
            self,
            title,
            warnings,
            selected=self._selected_ids[0] if len(self._selected_ids) == 1 else None,
            skipped=len(self.controller.session.quarantined_pages),
            review_only=review_only,
        )

    def _run_export_dialog(self, dialog):
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            if dialog.review_id is not None:
                if self.workspace.index_for_id(dialog.review_id) is not None:
                    identity = dialog.review_id
                    if dialog.keep_original:
                        self._open_page_stage(identity, "result", compare=True)
                        original = PageProcessingRequest(full_source_confirmed=True)
                        saved = self._safe(
                            lambda: self.controller.set_stage_recipe(identity, original)
                        )
                        if saved is not False:
                            self._process_pages([identity])
                            self._refresh_document()
                    else:
                        self._open_page_stage(identity, dialog.review_stage, compare=True)
                return False
            return accepted and self.controller.can_export
        finally:
            dialog.deleteLater()

    def _export_unchanged(self, revision, warnings):
        # A modal picker can process events. Consent applies only to this document.
        if (
            self.controller.can_export
            and revision == self.controller.recovery_revision
            and warnings == quality_warnings(self.controller.session)
        ):
            return True
        self._refresh_document()
        self._set_status("The document changed. Review it before exporting again.")
        return False

    def export_pdf(self):
        from uniscan.ui.qt_pdf_profiles import PdfProfiles

        if not self.controller.can_export:
            return
        layout_dpis = {
            recipe.page_dpi
            for entry in self.controller.session.entries
            if (recipe := self._recipe(entry)).page_layout != "none"
        }
        if len(layout_dpis) > 1:
            QMessageBox.warning(
                self,
                "Export PDF",
                "Pages use different layout resolutions. Use the Layout stage to "
                "apply the same output DPI to those pages before exporting.",
            )
            return
        revision = self.controller.recovery_revision
        warnings = quality_warnings(self.controller.session)
        dialog = self._export_dialog("Export PDF", warnings)
        form = dialog.form
        profiles = PdfProfiles(form, next(iter(layout_dpis), None))
        if any(".pdf" in entry.name.lower() for entry in self.controller.session.entries):
            raster_note = QLabel(
                "Exported pages are images. The original searchable text and links are lost."
            )
            raster_note.setWordWrap(True)
            form.addRow(raster_note)
        if not self._run_export_dialog(dialog):
            return
        resolution, quality = profiles.values()
        # Confirm once, after appending the extension, against the exact controller target.
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export PDF — .pdf will be added if missing",
            "document.pdf",
            "PDF (*.pdf)",
            "",
            QFileDialog.Option.DontConfirmOverwrite,
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".pdf":
            target = Path(path + ".pdf")
        overwrite = target.exists()
        if overwrite and not self._confirm_destructive(
            "Replace existing PDF", f"Replace the existing PDF at this location?\n{target}"
        ):
            return
        if self._export_unchanged(revision, warnings):
            self._set_status(f"Exporting PDF to {target}")
            self._safe(
                lambda: self.controller.export_pdf(
                    target, dpi=resolution, jpeg_quality=quality, overwrite=overwrite
                )
            )

    def export_images(self):
        if not self.controller.can_export:
            return
        revision = self.controller.recovery_revision
        warnings = quality_warnings(self.controller.session)
        if warnings and not self._run_export_dialog(self._export_dialog("Export images", warnings)):
            return
        path = QFileDialog.getExistingDirectory(self, "Export page images")
        if path and self._export_unchanged(revision, warnings):
            self._safe(lambda: self.controller.export_images(Path(path)))

    def closeEvent(self, event):
        if self._photo_dialog is not None:
            self._photo_dialog.reject()
            if self._photo_dialog is not None:
                event.ignore()
                return
        if (
            self.capture.has_pending_delivery
            and QMessageBox.question(
                self,
                "Captured pages not yet added",
                "A captured batch has not been added to the document. Closing will discard those frames.\n"
                "Return to Camera to retry, or discard and close.",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            != QMessageBox.StandardButton.Discard
        ):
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
