"""Qt camera presentation; acquisition and cancellation live in CameraCapture.

The shell may call set_active() on tab changes and shutdown() on application
close. on_pages is invoked only by the GUI-thread poll, after a complete capture.
Connect it to the main controller's add_images command, not directly to sessions.
Return None/True to acknowledge delivery, or False to retain the batch for retry.
A returned job ID defers acknowledgement until finish_delivery receives its outcome.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from uniscan.application.camera_capture import CameraCapture, CameraConfig, CameraEvent
from uniscan.io.camera_service import MAX_BURST_SHOTS, REALTIME_FPS_THRESHOLD
from uniscan.ui.live_detect import LIVE_BACKEND_CHOICES, LiveContourDetector
from uniscan.ui.qt_page_delegate import PageDelegate


class LiveImageLabel(QWidget):
    """Aspect-fit copied pixels with a separate, palette-driven detection quad."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName("Live camera preview")
        self.setObjectName("captureCanvas")
        self._image = QImage()
        self._overlay_quad = None
        self._message = "Select a camera to begin"

    def set_frame(self, frame: np.ndarray) -> None:
        frame = np.ascontiguousarray(frame)
        if frame.dtype != np.uint8:
            raise ValueError("Camera preview expects an 8-bit image.")
        if frame.ndim == 2:
            image_format = QImage.Format.Format_Grayscale8
        elif frame.ndim == 3 and frame.shape[2] == 3:
            image_format = QImage.Format.Format_BGR888
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = np.ascontiguousarray(frame[:, :, [2, 1, 0, 3]])
            image_format = QImage.Format.Format_RGBA8888
        else:
            raise ValueError("Camera preview expects grayscale, BGR or BGRA pixels.")
        self._image = QImage(
            frame.data, frame.shape[1], frame.shape[0], frame.strides[0], image_format
        ).copy()
        self._overlay_quad = None
        self.update()

    def set_overlay_quad(self, quad: np.ndarray | None) -> None:
        """Copy four detector points in source pixel coordinates, or hide the guide."""
        if quad is not None:
            points = np.asarray(quad, dtype=float)
            if points.size != 8 or not np.isfinite(points).all():
                raise ValueError("Camera overlay expects four finite source-pixel points.")
            points = points.reshape(4, 2)
            quad = tuple((float(x), float(y)) for x, y in points)
        self._overlay_quad = quad
        self.update()

    def clear(self, message: str) -> None:
        self._image = QImage()
        self._overlay_quad = None
        self._message = message
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().brush(QPalette.ColorRole.Base))
        bounds = self.rect().adjusted(8, 8, -8, -8)
        if self._image.isNull():
            painter.setPen(self.palette().color(QPalette.ColorRole.Text))
            painter.drawText(
                bounds, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._message
            )
        else:
            size = self._image.size().scaled(bounds.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(bounds.center())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, self._image)
            if self._overlay_quad is not None:
                # Detector coordinates are source pixel centres, not normalized values.
                locations = [
                    QPointF(
                        target.x() + (x + 0.5) * target.width() / self._image.width(),
                        target.y() + (y + 0.5) * target.height() / self._image.height(),
                    )
                    for x, y in self._overlay_quad
                ]
                painter.setClipRect(QRectF(target))
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                path = QPainterPath()
                path.moveTo(locations[0])
                for location in locations[1:]:
                    path.lineTo(location)
                path.closeSubpath()
                palette = self.palette()
                accent = palette.color(QPalette.ColorRole.Highlight)
                edge = palette.color(QPalette.ColorRole.Light)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for color, width in ((edge, 4), (accent, 2)):
                    painter.setPen(
                        QPen(
                            color,
                            width,
                            Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.FlatCap,
                            Qt.PenJoinStyle.RoundJoin,
                        )
                    )
                    painter.drawPath(path)
                painter.setBrush(accent)
                for location in locations:
                    for color, width in ((accent, 4), (edge, 2)):
                        painter.setPen(QPen(color, width))
                        painter.drawEllipse(location, 6, 6)


class QtCaptureWidget(QWidget):
    """Native controls, async camera operations and GUI-thread page delivery."""

    retakeCancelled = Signal()

    def __init__(
        self,
        on_pages: Callable[[list[tuple[str, np.ndarray]]], str | bool | None],
        on_status: Callable[[str], None],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._on_pages = on_pages
        self._on_status = on_status
        self.service = CameraCapture()
        self._active = False
        self._shutdown = False
        self._last_frame = None
        self._capture_id = None
        self._retake_target: str | None = None
        self._undelivered_pages: list[tuple[str, np.ndarray]] | None = None
        self._delivery_in_progress = False
        self._delivery_job: str | None = None
        self._retake_preview_loader = PageDelegate(self)
        self._device_job = None
        self._devices_requested = False
        self._mode_job = None
        self._reported_error = None
        self._detector = LiveContourDetector()
        # Detector.stop() joins its worker: serialize it off the GUI thread too.
        self._detector_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LiveEdges")
        self._build_ui()
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._update_controls()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)
        preview_column = QVBoxLayout()
        heading = QLabel("Camera preview")
        heading.setObjectName("panelHeading")
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        preview_column.addWidget(heading)
        self.health_label = QLabel("Camera closed")
        self.health_label.setWordWrap(True)
        preview_column.addWidget(self.health_label)
        self.preview = LiveImageLabel()
        preview_column.addWidget(self.preview, 1)
        hint = QLabel(
            "Keep the whole page in view. Use Find cameras or Reconnect if no frame appears."
        )
        hint.setWordWrap(True)
        preview_column.addWidget(hint)
        layout.addLayout(preview_column, 1)

        self.controls_scroll = QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setFixedWidth(300)
        self.controls_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        controls = QWidget()
        panel = QVBoxLayout(controls)
        panel.setContentsMargins(8, 0, 8, 8)
        panel.setSpacing(8)
        title = QLabel("Capture")
        title.setObjectName("inspectorHeading")
        title_font = title.font()
        title_font.setPointSize(title_font.pointSize() + 3)
        title_font.setBold(True)
        title.setFont(title_font)
        panel.addWidget(title)
        self.retake_panel = QWidget()
        retake = QVBoxLayout(self.retake_panel)
        retake.setContentsMargins(0, 0, 0, 0)
        self.retake_label = QLabel()
        self.retake_label.setTextFormat(Qt.TextFormat.PlainText)
        self.retake_label.setWordWrap(True)
        retake.addWidget(self.retake_label)
        warning = QLabel(
            "The next capture replaces this image and clears its edit history. "
            "This cannot be undone."
        )
        warning.setObjectName("reviewNote")
        warning.setWordWrap(True)
        retake.addWidget(warning)
        self.retake_thumbnail = QLabel()
        self.retake_thumbnail.setFixedSize(70, 90)
        self.retake_thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.retake_thumbnail.setAccessibleName("Page to replace")
        retake.addWidget(self.retake_thumbnail)
        self.retake_cancel_button = QPushButton("Cancel retake")
        self.retake_cancel_button.clicked.connect(self._cancel_retake)
        retake.addWidget(self.retake_cancel_button)
        self.retake_panel.hide()
        panel.addWidget(self.retake_panel)
        panel.addWidget(QLabel("Device"))
        self.device_combo = QComboBox()
        self.device_combo.setAccessibleName("Camera device")
        self.device_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.device_combo.setMinimumContentsLength(10)
        for index in range(10):
            self.device_combo.addItem(f"Camera {index}", index)
        self.device_combo.currentIndexChanged.connect(self._configuration_changed)
        panel.addWidget(self.device_combo)
        device_actions = QHBoxLayout()
        self.find_button = QPushButton("Find cameras")
        self.find_button.clicked.connect(self._find_cameras)
        self.reconnect_button = QPushButton("Reconnect")
        self.reconnect_button.clicked.connect(self._reconnect)
        device_actions.addWidget(self.find_button)
        device_actions.addWidget(self.reconnect_button)
        panel.addLayout(device_actions)
        panel.addWidget(QLabel("Capture resolution"))
        self.resolution_combo = QComboBox()
        self.resolution_combo.setAccessibleName("Capture resolution")
        self.resolution_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        for resolution in (
            (1920, 1080),
            (3264, 2448),
            (2592, 1944),
            (1600, 1200),
            (1280, 720),
            (640, 480),
        ):
            self.resolution_combo.addItem(f"{resolution[0]}x{resolution[1]}", resolution)
        self.resolution_combo.currentIndexChanged.connect(self._configuration_changed)
        panel.addWidget(self.resolution_combo)
        self.capture_one_button = QPushButton("Capture Page")
        self.capture_one_button.setMinimumHeight(42)
        self.capture_one_button.setDefault(True)
        self.capture_one_button.setProperty("primary", True)
        self.capture_one_button.clicked.connect(lambda: self._capture(1, 0))
        panel.addWidget(self.capture_one_button)
        panel.addSpacing(8)
        panel.addWidget(QLabel("Series capture"))
        series = QFormLayout()
        self.shots_spin = QSpinBox()
        self.shots_spin.setRange(1, MAX_BURST_SHOTS)
        self.shots_spin.setValue(3)
        self.shots_spin.setAccessibleName("Number of shots")
        self.delay_spin = QDoubleSpinBox()
        self.delay_spin.setRange(0, 3600)
        self.delay_spin.setDecimals(2)
        self.delay_spin.setValue(1)
        self.delay_spin.setSuffix(" sec")
        self.delay_spin.setAccessibleName("Delay between shots")
        series.addRow("Shots", self.shots_spin)
        series.addRow("Interval", self.delay_spin)
        panel.addLayout(series)
        self.capture_burst_button = QPushButton("Capture Burst")
        self.capture_burst_button.setMinimumHeight(36)
        self.capture_burst_button.clicked.connect(
            lambda: self._capture(self.shots_spin.value(), self.delay_spin.value())
        )
        panel.addWidget(self.capture_burst_button)
        self.cancel_button = QPushButton("Cancel capture")
        self.cancel_button.clicked.connect(lambda: self.service.cancel(self._capture_id))
        panel.addWidget(self.cancel_button)
        series_hint = QLabel("Set the next page between shots. Captured pages go to Workspace.")
        series_hint.setWordWrap(True)
        panel.addWidget(series_hint)
        self.recent_label = QLabel("Latest capture: none")
        panel.addWidget(self.recent_label)
        self.delivery_panel = QWidget()
        delivery = QVBoxLayout(self.delivery_panel)
        delivery.setContentsMargins(0, 0, 0, 0)
        self.delivery_label = QLabel()
        self.delivery_label.setWordWrap(True)
        delivery.addWidget(self.delivery_label)
        self.retry_button = QPushButton("Retry adding captured pages")
        self.retry_button.setProperty("primary", True)
        self.retry_button.clicked.connect(self._retry_delivery)
        delivery.addWidget(self.retry_button)
        self.discard_button = QPushButton("Discard captured pages")
        self.discard_button.clicked.connect(self._discard_delivery)
        delivery.addWidget(self.discard_button)
        self.delivery_panel.hide()
        panel.addWidget(self.delivery_panel)
        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        panel.addWidget(self.warning_label)
        self.status_label = QLabel("Camera closed")
        self.status_label.setWordWrap(True)
        panel.addWidget(self.status_label)

        self.advanced_button = QToolButton()
        self.advanced_button.setText("Advanced camera")
        self.advanced_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_button.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_button.setCheckable(True)
        self.advanced_button.toggled.connect(self._toggle_advanced)
        panel.addWidget(self.advanced_button)
        self.advanced_panel = QWidget()
        advanced = QVBoxLayout(self.advanced_panel)
        advanced.setContentsMargins(0, 0, 0, 0)
        advanced.setSpacing(8)
        self.detect_modes_button = QPushButton("Detect capture modes")
        self.detect_modes_button.clicked.connect(self._detect_modes)
        advanced.addWidget(self.detect_modes_button)
        advanced.addWidget(QLabel("Custom resolution (width x height)"))
        custom = QHBoxLayout()
        self.custom_resolution = QLineEdit("1920x1080")
        self.custom_resolution.setAccessibleName("Custom capture resolution")
        self.custom_resolution.setMinimumWidth(0)
        self.custom_resolution.returnPressed.connect(self._apply_custom_resolution)
        self.custom_apply_button = QPushButton("Apply")
        self.custom_apply_button.clicked.connect(self._apply_custom_resolution)
        custom.addWidget(self.custom_resolution, 1)
        custom.addWidget(self.custom_apply_button)
        advanced.addLayout(custom)
        self.live_edges = QCheckBox("Live edges (experimental)")
        self.live_edges.toggled.connect(self._update_detector)
        advanced.addWidget(self.live_edges)
        advanced.addWidget(QLabel("Detection backend"))
        self.backend_combo = QComboBox()
        self.backend_combo.addItems(list(LIVE_BACKEND_CHOICES))
        self.backend_combo.currentTextChanged.connect(self._update_detector)
        advanced.addWidget(self.backend_combo)
        self.detector_status = QLabel("Detector off")
        self.detector_status.setWordWrap(True)
        advanced.addWidget(self.detector_status)
        self.advanced_panel.hide()
        panel.addWidget(self.advanced_panel)
        panel.addStretch()
        self.controls_scroll.setWidget(controls)
        layout.addWidget(self.controls_scroll)

    def _status(self, text: str) -> None:
        self.status_label.setText(text)
        self._on_status(text)

    def _config(self) -> CameraConfig:
        return CameraConfig(
            self.device_combo.currentData(), tuple(self.resolution_combo.currentData())
        )

    def _configuration_changed(self, *_args) -> None:
        if not self._shutdown:
            try:
                self.service.configure(self._config())
                self._last_frame = None
                self.preview.clear("Opening camera…" if self._active else "Camera closed")
                self._update_controls()
            except (RuntimeError, ValueError) as exc:
                self._status(str(exc))

    def _reconnect(self) -> None:
        if self._active and self._device_job is None:
            try:
                self.service.start(self._config(), reconnect=True)
                self._last_frame = None
                self.preview.clear("Reconnecting camera…")
                self._update_controls()
            except RuntimeError as exc:
                self._status(str(exc))

    def _find_cameras(self) -> None:
        if not self._active or self._device_job is not None:
            return
        try:
            # An active service restores its old index inside discovery. If that
            # camera was unplugged, the restore error masks the new device list.
            if self.service.snapshot().active:
                self.service.stop()
            self._device_job = self.service.discover_devices()
            self._devices_requested = True
            self._last_frame = None
            self.preview.clear("Finding cameras…")
            self._status("Finding cameras…")
            self._update_controls()
        except RuntimeError as exc:
            self._status(str(exc))

    def _detect_modes(self) -> None:
        try:
            self._mode_job = self.service.probe_modes()
            self._last_frame = None
            self._status("Detecting capture modes…")
            self._update_controls()
        except RuntimeError as exc:
            self._status(str(exc))

    def _apply_custom_resolution(self) -> None:
        match = re.fullmatch(r"\s*(\d+)\s*[xX×]\s*(\d+)\s*", self.custom_resolution.text())
        if match is None or min(int(match[1]), int(match[2])) <= 0:
            self._status("Enter a resolution such as 1920x1080, with positive dimensions.")
            return
        resolution = (int(match[1]), int(match[2]))
        index = self.resolution_combo.findData(resolution)
        if index < 0:
            self.resolution_combo.addItem(f"{resolution[0]}x{resolution[1]}", resolution)
            index = self.resolution_combo.count() - 1
        self.resolution_combo.setCurrentIndex(index)

    def _toggle_advanced(self, expanded: bool) -> None:
        self.advanced_panel.setVisible(expanded)
        self.advanced_button.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.advanced_panel.layout().activate()
        controls = self.controls_scroll.widget()
        controls.layout().activate()
        controls.adjustSize()

    def _update_detector(self, *_args) -> None:
        enabled = self._active and self.live_edges.isChecked()
        if not enabled:
            self.preview.set_overlay_quad(None)
        backend = self.backend_combo.currentText()

        def update():
            if enabled:
                self._detector.set_backend(backend)
                self._detector.start()
            else:
                self._detector.stop()

        if not self._shutdown:
            self._detector_executor.submit(update)
        self.detector_status.setText("Detector searching" if enabled else "Detector off")

    def _capture(self, shots: int, delay: float) -> None:
        if not self._active or self._capture_id is not None:
            return
        if self._undelivered_pages is not None or self._delivery_in_progress:
            self._status("Retry adding or discard the captured pages before capturing again.")
            return
        if self._retake_target is not None and shots != 1:
            self._status("Replace one page at a time. Cancel retake to capture a series.")
            return
        try:
            self._capture_id = self.service.capture_burst(shots=shots, delay_sec=delay)
            self._status("Capturing…")
            self._update_controls()
        except (RuntimeError, ValueError) as exc:
            self._status(str(exc))

    @property
    def has_pending_delivery(self) -> bool:
        return self._undelivered_pages is not None or self._delivery_in_progress

    def set_retake_target(self, label: str | None, thumbnail_path: str | None = None) -> None:
        """Show the shell-owned replacement intent and an optional small preview.

        Pending delivery keeps its target until retry succeeds or the user
        explicitly discards the batch. The shell may clear it inside a successful
        on_pages callback. Changing intent invalidates queued capture events.
        """
        changed = label != self._retake_target
        if (
            changed
            and self._undelivered_pages is not None
            and (self._delivery_job is not None or not self._delivery_in_progress)
        ):
            self._status("Discard the captured pages before changing the page to replace.")
            return
        if changed and self._active and self._capture_id is not None:
            self.service.cancel(self._capture_id)
            self._capture_id = None
            self.service.start(self._config())
            self._last_frame = None
        self._retake_target = label
        self.retake_label.setText(f"Replacing page: {label}" if label is not None else "")
        self.retake_panel.setVisible(label is not None)
        self.retake_thumbnail.clear()
        # Use the same file/header limits and scaled QImageReader path as the rail.
        pixmap = (
            self._retake_preview_loader._thumbnail(thumbnail_path) if label is not None else None
        )
        if pixmap is not None and not pixmap.isNull():
            self.retake_thumbnail.setPixmap(
                pixmap.scaled(
                    self.retake_thumbnail.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        self.retake_thumbnail.setVisible(pixmap is not None and not pixmap.isNull())
        self.capture_one_button.setText("Replace page" if label is not None else "Capture Page")
        self._update_controls()

    def _cancel_retake(self) -> None:
        if (
            not self._shutdown
            and self._retake_target is not None
            and self._undelivered_pages is None
            and not self._delivery_in_progress
        ):
            self.retakeCancelled.emit()

    def _deliver_pages(self, pages: list[tuple[str, np.ndarray]]) -> None:
        self._delivery_in_progress = True
        self._update_controls()
        try:
            accepted = self._on_pages(pages)
        except Exception as exc:
            self._finish_delivery(pages, str(exc))
            return
        if isinstance(accepted, str):
            self._delivery_job = accepted
            self._undelivered_pages = pages
            self._status("Checking captured page boundaries…")
            self._update_controls()
            return
        self._finish_delivery(
            pages, "Workspace did not accept the captured pages." if accepted is False else None
        )

    def finish_delivery(self, job_id: str, error: str | None = None) -> bool:
        if self._shutdown or self._delivery_job != job_id or self._undelivered_pages is None:
            return False
        self._delivery_job = None
        self._finish_delivery(self._undelivered_pages, error)
        return True

    def _finish_delivery(self, pages, error: str | None):
        self._delivery_in_progress = False
        if error is not None:
            # Completed event arrays are already detached from camera buffers.
            self._undelivered_pages = pages
            self.delivery_label.setText(
                f"{len(pages)} captured page(s) waiting to be added. Retry or discard to continue."
            )
            self._update_controls()
            self._status(f"Could not add captured pages to Workspace: {error}")
        else:
            self._undelivered_pages = None
            count = len(pages)
            self.recent_label.setText(
                f"Latest capture: {count} {'page' if count == 1 else 'pages'}"
            )
            self._update_controls()
            self._status(f"Captured {count} {'page' if count == 1 else 'pages'}.")

    def _retry_delivery(self) -> None:
        if (
            not self._shutdown
            and not self._delivery_in_progress
            and self._undelivered_pages is not None
        ):
            self._deliver_pages(self._undelivered_pages)

    def _discard_delivery(self) -> None:
        if (
            not self._shutdown
            and not self._delivery_in_progress
            and self._undelivered_pages is not None
        ):
            self._undelivered_pages = None
            self._update_controls()
            self._status("Captured pages discarded. No pages were added.")

    def set_active(self, active: bool) -> None:
        if self._shutdown or self._active == active:
            return
        self._active = active
        self._last_frame = None
        self._timer.setInterval(33 if active else 100)
        if active:
            if not self._devices_requested:
                self._find_cameras()
            elif self._device_job is None:
                self.preview.clear("Opening camera…")
            self._poll()
        else:
            self.service.stop()
            self._capture_id = None
            self.preview.clear("Camera closed")
        self._update_detector()
        self._update_controls()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.set_active(True)

    def hideEvent(self, event) -> None:
        self.set_active(False)
        super().hideEvent(event)

    def _handle_event(self, event: CameraEvent) -> None:
        if event.operation == "capture":
            # Also guard already-drained events: a status callback can navigate
            # away while _poll is delivering a batch of progress/completion events.
            if (
                not self._active
                or self._shutdown
                or event.job_id != self._capture_id
                or event.generation != self.service.snapshot().generation
            ):
                return
            if event.kind != "progress":
                self._capture_id = None
            if event.kind == "done":
                if self._undelivered_pages is None and not self._delivery_in_progress:
                    self._deliver_pages(event.payload)
            elif event.kind == "progress":
                self._status(f"Capturing shot {event.payload[0]}/{event.payload[1]}…")
            elif event.kind == "cancelled":
                self._status("Capture cancelled. No pages were added.")
            else:
                self._status(f"Capture failed: {event.error}")
        elif event.operation == "devices" and event.kind == "done":
            selected = self.device_combo.currentData()
            self.device_combo.blockSignals(True)
            if event.payload:
                self.device_combo.clear()
                for device in event.payload:
                    self.device_combo.addItem(f"{device.name} ({device.index})", device.index)
                index = self.device_combo.findData(selected)
                self.device_combo.setCurrentIndex(max(0, index))
            self.device_combo.blockSignals(False)
            self._status(
                "Cameras found."
                if event.payload
                else "No cameras found. Connect a camera and try Find cameras again."
            )
        elif event.operation == "modes" and event.kind == "done":
            selected = self.resolution_combo.currentData()
            self.resolution_combo.blockSignals(True)
            for mode in event.payload:
                index = self.resolution_combo.findData(mode.granted)
                if index < 0:
                    self.resolution_combo.addItem(mode.label, mode.granted)
                else:
                    self.resolution_combo.setItemText(index, mode.label)
            self.resolution_combo.setCurrentIndex(self.resolution_combo.findData(selected))
            self.resolution_combo.blockSignals(False)
            self._status(
                "Capture modes detected."
                if event.payload
                else "No capture modes detected; current resolution was kept."
            )
        elif event.kind == "error":
            self._status(f"Camera {event.operation} failed: {event.error}")
            self._sync_config()
        if event.kind != "progress":
            if event.job_id == self._device_job:
                self._device_job = None
            if event.job_id == self._mode_job:
                self._mode_job = None

    def _sync_config(self) -> None:
        config = self.service.snapshot().config
        for combo, value in (
            (self.device_combo, config.index),
            (self.resolution_combo, config.resolution),
        ):
            index = combo.findData(value)
            if index >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(index)
                combo.blockSignals(False)

    def _update_controls(self) -> None:
        snapshot = self.service.snapshot()
        capturing = self._capture_id is not None or snapshot.busy
        busy = capturing or snapshot.state in {"opening", "probing", "closing"}
        pending = self._undelivered_pages is not None
        delivery_busy = pending or self._delivery_in_progress
        retaking = self._retake_target is not None
        ready = self._active and not busy and not delivery_busy and snapshot.state == "streaming"
        self.capture_one_button.setEnabled(ready)
        self.capture_burst_button.setEnabled(ready and not retaking)
        self.retake_cancel_button.setEnabled(not self._shutdown and not delivery_busy)
        self.retake_cancel_button.setToolTip(
            "Discard captured pages before cancelling retake." if pending else ""
        )
        self.delivery_panel.setVisible(pending and not self._delivery_in_progress)
        self.retry_button.setEnabled(
            pending and not self._delivery_in_progress and not self._shutdown
        )
        self.discard_button.setEnabled(
            pending and not self._delivery_in_progress and not self._shutdown
        )
        self.cancel_button.setEnabled(snapshot.busy)
        for widget in (
            self.device_combo,
            self.resolution_combo,
            self.custom_apply_button,
            self.custom_resolution,
        ):
            widget.setEnabled(not capturing)
        for widget in (self.shots_spin, self.delay_spin):
            widget.setEnabled(not snapshot.busy and not retaking and not delivery_busy)
        maintenance_ready = self._active and not busy and self._device_job is None
        self.find_button.setEnabled(maintenance_ready)
        self.detect_modes_button.setEnabled(maintenance_ready)
        self.reconnect_button.setEnabled(maintenance_ready)

    def _poll(self) -> None:
        if self._shutdown:
            return
        # Discovery queues its result before the worker becomes idle. Observing
        # idle and then an empty queue means the selected index is up to date.
        snapshot = self.service.snapshot()
        events = self.service.poll()
        if events:
            for event in events:
                self._handle_event(event)
            snapshot = self.service.snapshot()
        elif self._active and not snapshot.active and snapshot.state == "closed":
            self.service.start(self._config())
            snapshot = self.service.snapshot()
        details = []
        if snapshot.effective_resolution:
            details.append(f"{snapshot.effective_resolution[0]}x{snapshot.effective_resolution[1]}")
        if snapshot.fps is not None:
            details.append(f"{snapshot.fps:.0f} fps")
        self.health_label.setText(
            f"Camera: {snapshot.state}" + (" · " + " · ".join(details) if details else "")
        )
        warnings = []
        if (
            snapshot.effective_resolution
            and snapshot.effective_resolution != snapshot.config.resolution
        ):
            warnings.append("The device is delivering a different resolution than requested.")
        if snapshot.fps is not None and snapshot.fps < REALTIME_FPS_THRESHOLD:
            warnings.append("Measured preview rate is low. Try a smaller resolution.")
        self.warning_label.setText("\n".join(warnings))
        if snapshot.error and snapshot.error != self._reported_error:
            self._reported_error = snapshot.error
            self._status(f"Camera error: {snapshot.error}. Try Reconnect.")
        if not snapshot.error:
            self._reported_error = None
        info = self.service.latest_frame_info() if self._active else None
        if info is not None and (snapshot.generation, info.seq) != self._last_frame:
            self._last_frame = (snapshot.generation, info.seq)
            frame = info.frame
            contour = None
            if self.live_edges.isChecked():
                self._detector.submit(frame)
                contour, _age = self._detector.latest()
                detector = self._detector.status()
                self.detector_status.setText(
                    f"Detector error: {detector.error}"
                    if detector.error
                    else "Boundaries detected"
                    if contour is not None
                    else "Detector searching"
                )
            self.preview.set_frame(frame)
            self.preview.set_overlay_quad(contour)
        elif snapshot.error:
            self.preview.clear("Camera unavailable. Try Reconnect or Find cameras.")
        self._update_controls()

    def shutdown(self) -> None:
        """Bounded, nonblocking close: no joins, sleeps or device calls on the GUI."""
        if self._shutdown:
            return
        self._shutdown = True
        self._active = False
        self._timer.stop()
        self.service.shutdown()
        self._update_controls()
        self._detector_executor.submit(self._detector.stop)
        self._detector_executor.shutdown(wait=False)

    def closeEvent(self, event) -> None:
        self.shutdown()
        super().closeEvent(event)
