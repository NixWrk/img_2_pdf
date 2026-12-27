"""GUI delivery acknowledgements and shell-owned retake intent, without camera I/O."""

import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from uniscan.application.camera_capture import CameraConfig, CameraEvent, CameraSnapshot
from uniscan.ui import qt_capture, qt_page_delegate


class CameraStub:
    """Deterministic acquisition boundary; exercise the real widget and GUI poll."""

    def __init__(self):
        self.state = CameraSnapshot(0, "closed", False, False, CameraConfig())
        self.events = []
        self.captures = []
        self.cancelled = []
        self.job_id = 0

    def _job(self):
        self.job_id += 1
        return self.job_id

    def snapshot(self):
        return self.state

    def discover_devices(self):
        return self._job()

    def start(self, config, **_kwargs):
        self.state = replace(
            self.state,
            generation=self.state.generation + 1,
            state="streaming",
            active=True,
            busy=False,
            config=config,
        )
        return self._job()

    def configure(self, config):
        self.state = replace(self.state, generation=self.state.generation + 1, config=config)
        return self._job()

    def stop(self):
        self.state = replace(
            self.state,
            generation=self.state.generation + 1,
            state="closed",
            active=False,
            busy=False,
        )
        return self._job()

    def capture_burst(self, *, shots, delay_sec):
        self.captures.append((shots, delay_sec))
        self.state = replace(self.state, state="capturing", busy=True)
        return self._job()

    def cancel(self, job_id=None):
        self.cancelled.append(job_id)

    def complete(self, pages):
        event = CameraEvent(self.job_id, "capture", "done", self.state.generation, pages)
        self.state = replace(self.state, state="streaming", busy=False)
        self.events.append(event)
        return event

    def poll(self):
        events, self.events = self.events, []
        return events

    def latest_frame_info(self):
        return None

    def shutdown(self):
        self.state = replace(
            self.state,
            generation=self.state.generation + 1,
            state="shutdown",
            active=False,
            busy=False,
        )


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def camera_widget(qt_app, monkeypatch):
    service = CameraStub()
    monkeypatch.setattr(qt_capture, "CameraCapture", lambda: service)
    calls, statuses = [], []
    widget = qt_capture.QtCaptureWidget(lambda pages: calls.append(pages), statuses.append)
    widget._timer.stop()
    widget.resize(1280, 900)
    widget.show()
    qt_app.processEvents()
    try:
        yield widget, service, calls, statuses
    finally:
        widget.shutdown()
        widget.close()
        qt_app.processEvents()


def batch(count=2):
    return [(f"page-{i}", np.full((8, 12, 3), i + 1, dtype=np.uint8)) for i in range(count)]


def capture_and_deliver(widget, service, pages):
    widget._capture(len(pages), 0)
    event = service.complete(pages)
    widget._poll()
    return event


@pytest.mark.parametrize("acknowledgement", [None, True])
def test_accepted_delivery_counts_only_acknowledged_pages(camera_widget, acknowledgement):
    widget, service, calls, statuses = camera_widget

    def accept(pages):
        calls.append(pages)
        # Submission has not yet been acknowledged, including during reentrant UI work.
        assert widget.recent_label.text() == "Latest capture: none"
        assert not widget.capture_one_button.isEnabled()
        widget._capture(1, 0)
        return acknowledgement

    widget._on_pages = accept
    pages = batch(2)
    capture_and_deliver(widget, service, pages)
    assert len(calls) == 1 and calls[0] is pages
    assert service.captures == [(2, 0)]
    assert widget._undelivered_pages is None
    assert widget._capture_id is None
    assert widget.recent_label.text() == "Latest capture: 2 pages"
    assert statuses[-1] == "Captured 2 pages."
    assert not widget.delivery_panel.isVisible()
    assert widget.capture_one_button.isEnabled()


@pytest.mark.parametrize("failure", [False, RuntimeError("publication failed")])
def test_rejected_or_raised_delivery_retains_batch_and_retries_once(camera_widget, failure):
    widget, service, calls, statuses = camera_widget
    capture_and_deliver(widget, service, batch(1))
    assert widget.recent_label.text() == "Latest capture: 1 page"

    def reject(pages):
        calls.append(pages)
        if isinstance(failure, Exception):
            raise failure
        return failure

    widget._on_pages = reject
    pages = batch(3)
    capture_and_deliver(widget, service, pages)
    assert widget._undelivered_pages is pages
    assert widget._undelivered_pages[0][1] is pages[0][1]
    assert widget.recent_label.text() == "Latest capture: 1 page"
    assert "Could not add captured pages" in statuses[-1]
    assert widget.delivery_panel.isVisible()
    assert widget.retry_button.isEnabled() and widget.discard_button.isEnabled()
    assert widget.retry_button.property("primary") is True
    assert not widget.capture_one_button.isEnabled()
    assert not widget.capture_burst_button.isEnabled()
    widget.capture_one_button.click()
    widget._capture(1, 0)
    assert service.captures == [(1, 0), (3, 0)]

    widget.retry_button.click()
    assert len(calls) == 3 and calls[-1] is pages
    assert widget._undelivered_pages is pages
    assert widget.recent_label.text() == "Latest capture: 1 page"

    # A retry can succeed with the legacy None acknowledgement.
    widget._on_pages = lambda delivered: calls.append(delivered)
    widget.retry_button.click()
    assert len(calls) == 4 and calls[-1] is pages
    assert widget._undelivered_pages is None
    assert widget.recent_label.text() == "Latest capture: 3 pages"
    assert statuses[-1] == "Captured 3 pages."
    assert not widget.delivery_panel.isVisible()
    assert widget.capture_one_button.isEnabled()
    widget.retry_button.click()
    widget._retry_delivery()
    assert len(calls) == 4


def test_explicit_discard_releases_batch_without_acknowledging_capture(camera_widget):
    widget, service, calls, statuses = camera_widget
    widget._on_pages = lambda _pages: False
    capture_and_deliver(widget, service, batch())
    widget.discard_button.click()
    assert widget._undelivered_pages is None
    assert widget.recent_label.text() == "Latest capture: none"
    assert statuses[-1] == "Captured pages discarded. No pages were added."
    assert not widget.delivery_panel.isVisible()
    assert widget.capture_one_button.isEnabled() and widget.capture_burst_button.isEnabled()
    widget._retry_delivery()
    assert calls == []


def test_exact_retake_label_signal_and_single_page_constraint(camera_widget):
    widget, service, _calls, _statuses = camera_widget
    label = "004 — Invoice <draft> & attachment"
    widget.set_retake_target(label)
    assert widget.retake_panel.isVisible()
    assert widget.retake_label.text() == f"Replacing page: {label}"
    assert widget.retake_label.textFormat() == Qt.TextFormat.PlainText
    assert widget.capture_one_button.text() == "Replace page"
    assert widget.capture_one_button.property("primary") is True
    assert widget.capture_one_button.isEnabled()
    assert not widget.capture_burst_button.isEnabled()
    assert not widget.shots_spin.isEnabled() and not widget.delay_spin.isEnabled()
    assert not widget.retake_thumbnail.isVisible()
    widget._capture(3, 0)
    assert service.captures == []
    widget.capture_one_button.click()
    assert service.captures == [(1, 0)]

    # The shell owns clearing intent; the widget only requests it via a Qt signal.
    cancelled = []

    def clear_intent():
        cancelled.append(widget.retake_label.text())
        widget.set_retake_target(None)

    widget.retakeCancelled.connect(clear_intent)
    widget.retake_cancel_button.click()
    assert cancelled == [f"Replacing page: {label}"]
    assert not widget.retake_panel.isVisible()
    assert widget.capture_one_button.text() == "Capture Page"
    assert widget.capture_burst_button.isEnabled()
    assert widget.shots_spin.isEnabled() and widget.delay_spin.isEnabled()


def test_retake_failure_requires_discard_before_cancel(camera_widget):
    widget, service, _calls, statuses = camera_widget
    widget.set_retake_target("007 — Receipt")
    widget._on_pages = lambda _pages: False
    pages = batch(1)
    capture_and_deliver(widget, service, pages)
    cancelled = []
    widget.retakeCancelled.connect(lambda: cancelled.append(True))
    assert not widget.retake_cancel_button.isEnabled()
    widget.retake_cancel_button.click()
    widget._cancel_retake()
    widget.set_retake_target(None)
    widget.set_retake_target("008 — Another page")
    assert cancelled == []
    assert widget._undelivered_pages is pages
    assert widget.retake_label.text() == "Replacing page: 007 — Receipt"
    assert not widget.capture_burst_button.isEnabled()
    assert "Discard" in statuses[-1]
    widget.discard_button.click()
    assert widget.retake_cancel_button.isEnabled()
    widget.retakeCancelled.connect(lambda: widget.set_retake_target(None))
    widget.retake_cancel_button.click()
    assert cancelled == [True]
    assert widget.capture_burst_button.isEnabled()


def test_successful_retake_retry_allows_shell_to_clear_intent(camera_widget):
    widget, service, calls, _statuses = camera_widget
    widget.set_retake_target("003 — Contract")
    widget._on_pages = lambda _pages: False
    pages = batch(1)
    capture_and_deliver(widget, service, pages)

    def replace_page(delivered):
        calls.append(delivered)
        widget.set_retake_target(None)
        widget.set_active(False)
        return True

    widget._on_pages = replace_page
    widget.retry_button.click()
    assert len(calls) == 1 and calls[0] is pages
    assert widget._undelivered_pages is None
    assert not widget.retake_panel.isVisible()
    assert widget.recent_label.text() == "Latest capture: 1 page"
    widget.set_active(True)
    assert widget.capture_burst_button.isEnabled()


@pytest.mark.parametrize("next_target", [None, "009 — Different page"])
def test_retake_target_change_invalidates_already_queued_completion(camera_widget, next_target):
    widget, service, calls, _statuses = camera_widget
    widget.set_retake_target("002 — Old target")
    widget.capture_one_button.click()
    event = service.complete(batch(1))
    widget.set_retake_target(next_target)
    assert event.generation != service.snapshot().generation
    widget._poll()
    assert calls == []
    assert widget._undelivered_pages is None
    assert widget.recent_label.text() == "Latest capture: none"


def test_pending_delivery_survives_navigation_and_shutdown_has_no_callbacks(camera_widget):
    widget, service, calls, _statuses = camera_widget
    widget._on_pages = lambda _pages: False
    pages = batch()
    capture_and_deliver(widget, service, pages)
    widget.hide()
    assert widget._undelivered_pages is pages
    widget.show()
    assert widget._undelivered_pages is pages
    assert not widget.capture_one_button.isEnabled()
    widget.shutdown()
    widget.shutdown()
    widget._retry_delivery()
    widget._discard_delivery()
    widget._capture(1, 0)
    widget.close()
    assert widget._undelivered_pages is pages
    assert calls == []
    assert not widget.retry_button.isEnabled()
    assert not widget.discard_button.isEnabled()


def test_retake_thumbnail_uses_bounded_preview_reader(camera_widget, tmp_path, monkeypatch):
    widget, _service, _calls, _statuses = camera_widget
    reads = []
    original = qt_page_delegate.QImageReader

    class Reader(original):
        def read(self):
            reads.append(Path(self.fileName()))
            return super().read()

    monkeypatch.setattr(qt_page_delegate, "QImageReader", Reader)
    preview = tmp_path / "preview.png"
    image = QImage(140, 180, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.red)
    assert image.save(str(preview))
    widget.set_retake_target("001 — Cover", str(preview))
    assert widget.retake_thumbnail.isVisible()
    pixmap = widget.retake_thumbnail.pixmap()
    assert pixmap.width() <= 70 and pixmap.height() <= 90
    assert reads == [preview]

    oversized = tmp_path / "full-source.png"
    image = QImage(4000, 30, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    assert image.save(str(oversized))
    large_file = tmp_path / "too-large.png"
    with large_file.open("wb") as stream:
        stream.truncate(qt_page_delegate.PageDelegate.MAX_FILE_BYTES + 1)
    invalid = tmp_path / "invalid.png"
    invalid.write_text("not an image")
    for path in (oversized, large_file, invalid, tmp_path / "missing.png", tmp_path):
        widget.set_retake_target("001 — Cover", str(path))
        assert not widget.retake_thumbnail.isVisible()
        assert widget.retake_thumbnail.pixmap().isNull()
        assert widget.retake_label.text() == "Replacing page: 001 — Cover"
    assert reads == [preview]
    widget.set_retake_target(None)
    assert widget.retake_thumbnail.pixmap().isNull()
