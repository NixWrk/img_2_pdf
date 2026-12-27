"""Acquisition races and native Qt delivery, using synthetic OpenCV devices."""

from __future__ import annotations

import ast
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from uniscan.application.camera_capture import CameraCapture, CameraConfig
from uniscan.io.camera_service import CameraMode, CameraService


class SyntheticDevice:
    def __init__(self, index=0):
        self.index = index
        self.props = {}
        self.reads = 0
        self.releases = []
        self.failed = False

    def isOpened(self):
        return not self.releases

    def set(self, key, value):
        if key == cv2.CAP_PROP_FRAME_WIDTH and value == 777:
            raise RuntimeError("Unsupported test resolution")
        self.props[key] = value
        return True

    def get(self, key):
        return self.props.get(key, 0)

    def read(self):
        time.sleep(0.003)
        if self.releases or self.failed:
            return False, None
        self.reads += 1
        frame = np.zeros((8, 12, 3), dtype=np.uint8)
        frame[0, 0] = (self.reads & 255, self.reads >> 8 & 255, self.index)
        return True, frame

    def release(self):
        self.releases.append(threading.get_ident())


def stamp(frame):
    return int(frame[0, 0, 0]) + 256 * int(frame[0, 0, 1])


def wait_until(predicate, *, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("Timed out waiting for synthetic acquisition")


def terminal(service, job_id, *, timeout=4):
    result = []

    def collect():
        result.extend(service.poll())
        return any(event.job_id == job_id and event.kind != "progress" for event in result)

    wait_until(collect, timeout=timeout)
    return next(event for event in result if event.job_id == job_id and event.kind != "progress")


@pytest.fixture
def synthetic(monkeypatch):
    devices = []
    cameras = []
    opened = threading.Event()
    open_gate = threading.Event()
    open_gate.set()
    iteration_started = threading.Event()
    iteration_gate = threading.Event()
    iteration_gate.set()
    first_frames = []
    probe_threads = []
    indices = [0, 2]
    probe_gate = threading.Event()
    probe_gate.set()
    # Deterministic failure/rollback test, independent of platform backend count.
    monkeypatch.setattr("uniscan.io.camera_service.fallback_api_preferences", lambda _pref: ())

    def device_factory(index, _backend):
        opened.set()
        assert open_gate.wait(4)
        if index not in indices:
            raise RuntimeError(f"Synthetic camera {index} is disconnected")
        device = SyntheticDevice(index)
        devices.append(device)
        return device

    class TrackingCamera(CameraService):
        def iter_burst(self, **kwargs):
            first_frames.append(kwargs.get("first_frame"))
            iteration_started.set()
            assert iteration_gate.wait(4)
            yield from super().iter_burst(**kwargs)

    def camera_factory(**kwargs):
        camera = TrackingCamera(capture_factory=device_factory, **kwargs)
        cameras.append(camera)
        return camera

    def probe(**_kwargs):
        probe_threads.append(threading.get_ident())
        assert probe_gate.wait(4)
        return indices.copy()

    service = CameraCapture(
        camera_factory=camera_factory,
        device_names=lambda: ["Synthetic camera"],
        device_probe=probe,
        mode_probe=lambda **kwargs: [CameraMode((640, 480), (640, 480), 25)],
    )
    context = {
        "service": service,
        "devices": devices,
        "cameras": cameras,
        "opened": opened,
        "open_gate": open_gate,
        "iteration_started": iteration_started,
        "iteration_gate": iteration_gate,
        "first_frames": first_frames,
        "probe_threads": probe_threads,
        "indices": indices,
        "probe_gate": probe_gate,
    }
    try:
        yield context
    finally:
        probe_gate.set()
        open_gate.set()
        iteration_gate.set()
        assert service.shutdown(timeout=4)


def test_service_has_no_gui_imports():
    path = Path(__file__).resolve().parents[1] / "src/uniscan/application/camera_capture.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    assert not any(
        name.startswith(("tkinter", "customtkinter", "PySide", "uniscan.ui")) for name in imports
    )


def test_discovery_is_async_and_preserves_explicit_indices(synthetic):
    service = synthetic["service"]
    event = terminal(service, service.discover_devices())
    assert event.kind == "done"
    assert [(device.index, device.name) for device in event.payload] == [
        (0, "Synthetic camera"),
        (2, "Camera 2"),
    ]
    assert synthetic["probe_threads"] == [service._thread.ident]
    assert not synthetic["devices"]
    assert service.snapshot().state == "closed"


def test_start_stream_stop_and_release_are_executor_owned(synthetic):
    service = synthetic["service"]
    event = terminal(service, service.start(CameraConfig(2, (640, 480))))
    assert event.kind == "done"
    wait_until(lambda: service.latest_frame_info() is not None)
    snapshot = service.snapshot()
    assert snapshot.state == "streaming"
    assert snapshot.effective_resolution == (640, 480)
    assert service.latest_frame_info().frame[0, 0, 2] == 2
    event = terminal(service, service.stop())
    assert event.kind == "done"
    assert service.latest_frame_info() is None
    assert synthetic["devices"][0].releases == [service._thread.ident]
    assert not service.snapshot().active


def test_stop_during_slow_open_discards_late_handle_without_ui_poll(synthetic):
    service = synthetic["service"]
    synthetic["open_gate"].clear()
    old_job = service.start()
    assert synthetic["opened"].wait(1)
    stop_job = service.stop()
    assert service.latest_frame_info() is None
    synthetic["open_gate"].set()
    wait_until(lambda: service.snapshot().state == "closed")
    events = service.poll()
    assert not any(event.job_id == old_job for event in events)
    assert any(event.job_id == stop_job and event.kind == "done" for event in events)
    assert synthetic["devices"][0].releases == [service._thread.ident]


def test_latest_device_request_wins_over_blocked_open(synthetic):
    service = synthetic["service"]
    synthetic["open_gate"].clear()
    old_job = service.start(CameraConfig(0, (640, 480)))
    assert synthetic["opened"].wait(1)
    new_job = service.start(CameraConfig(2, (1280, 720)))
    synthetic["open_gate"].set()
    event = terminal(service, new_job)
    assert event.kind == "done"
    assert event.payload.config == CameraConfig(2, (1280, 720))
    assert synthetic["devices"][0].releases == [service._thread.ident]
    assert synthetic["devices"][-1].index == 2
    assert not any(event.job_id == old_job for event in service.poll())


def test_resolution_failure_rolls_back_working_camera(synthetic):
    service = synthetic["service"]
    terminal(service, service.start(CameraConfig(0, (640, 480))))
    event = terminal(service, service.configure(CameraConfig(0, (777, 480))))
    assert event.kind == "error"
    assert "Unsupported" in event.error
    assert service.snapshot().config.resolution == (640, 480)
    assert service.snapshot().state == "streaming"
    wait_until(lambda: service.latest_frame_info() is not None)
    assert synthetic["devices"][-1].get(cv2.CAP_PROP_FRAME_WIDTH) == 640


def test_single_capture_when_closed_uses_temporary_handle(synthetic):
    service = synthetic["service"]
    service.configure(CameraConfig(2, (640, 480)))
    assert not synthetic["devices"]
    event = terminal(service, service.capture_single())
    assert event.kind == "done"
    assert len(event.payload) == 1
    name, frame = event.payload[0]
    assert name.endswith("_001.png")
    assert frame[0, 0, 2] == 2
    assert synthetic["devices"][0].releases == [service._thread.ident]
    assert service.snapshot().state == "closed"


def test_every_burst_shot_is_fresh_after_capture_request(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    wait_until(lambda: service.latest_frame_info() is not None)
    pressed = service.latest_frame_info().frame
    synthetic["iteration_gate"].clear()
    job = service.capture_burst(shots=3, delay_sec=0.01)
    assert synthetic["iteration_started"].wait(1)
    first = synthetic["first_frames"][-1]
    wait_until(lambda: stamp(service.latest_frame_info().frame) > stamp(first))
    synthetic["iteration_gate"].set()
    event = terminal(service, job)
    frames = [frame for _name, frame in event.payload]
    assert stamp(frames[0]) > stamp(pressed)
    assert stamp(frames[0]) == stamp(first)
    assert stamp(frames[0]) < stamp(frames[1]) < stamp(frames[2])
    assert not np.shares_memory(frames[0], first)
    assert len({name for name, _frame in event.payload}) == 3
    assert len(synthetic["devices"]) == 1


def test_back_to_back_single_captures_never_repeat_preview_frame(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    wait_until(lambda: service.latest_frame_info() is not None)
    previous = service.latest_frame_info().frame
    for _ in range(3):
        event = terminal(service, service.capture_single())
        assert event.kind == "done"
        frame = event.payload[0][1]
        assert stamp(frame) > stamp(previous)
        previous = frame


def test_cancel_series_keeps_preview_and_never_publishes_partial_pages(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    wait_until(lambda: service.latest_frame_info() is not None)
    job = service.capture_burst(shots=3, delay_sec=20)
    wait_until(lambda: synthetic["iteration_started"].is_set())
    service.cancel(job)
    event = terminal(service, job)
    assert event.kind == "cancelled"
    assert event.payload is None
    assert service.snapshot().state == "streaming"
    assert service.latest_frame_info() is not None
    assert not synthetic["devices"][0].releases
    assert terminal(service, service.capture_single()).kind == "done"


def test_probe_pauses_and_restores_preview_without_touching_gui(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    event = terminal(service, service.probe_modes())
    assert event.kind == "done"
    assert event.payload[0].fps == 25
    assert len(synthetic["devices"]) == 2
    assert synthetic["devices"][0].releases == [service._thread.ident]
    wait_until(lambda: service.latest_frame_info() is not None)


def test_stop_then_start_during_series_reopens_latest_device(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    wait_until(lambda: service.latest_frame_info() is not None)
    service.capture_burst(shots=3, delay_sec=20)
    assert synthetic["iteration_started"].wait(1)
    service.stop()
    job = service.start(CameraConfig(2, (640, 480)))
    event = terminal(service, job)
    assert event.kind == "done"
    assert service.snapshot().active
    assert service.snapshot().config.index == 2
    assert synthetic["devices"][0].releases == [service._thread.ident]


def test_stop_during_long_burst_cancels_promptly_without_stale_completion(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    wait_until(lambda: service.latest_frame_info() is not None)
    old_job = service.capture_burst(shots=3, delay_sec=20)
    assert synthetic["iteration_started"].wait(1)
    started = time.monotonic()
    stop_job = service.stop()
    assert terminal(service, stop_job).kind == "done"
    assert time.monotonic() - started < 0.4
    assert not service.snapshot().busy
    assert not any(event.job_id == old_job for event in service.poll())
    assert all(device.releases for device in synthetic["devices"])


def test_discovery_releases_and_restores_live_handle(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    event = terminal(service, service.discover_devices())
    assert event.kind == "done"
    assert service.snapshot().state == "streaming"
    assert len(synthetic["devices"]) == 2
    assert synthetic["devices"][0].releases == [service._thread.ident]


def test_configuring_after_stop_cannot_leave_unpublished_stream_running(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    # Keep the owner in discovery while stop and configure supersede each other.
    probe_started = threading.Event()
    probe_gate = threading.Event()

    def probe(**_kwargs):
        probe_started.set()
        assert probe_gate.wait(2)
        return [0]

    service._device_probe = probe
    service.discover_devices()
    assert probe_started.wait(1)
    service.stop()
    cleanup = service.configure(CameraConfig(2, (640, 480)))
    probe_gate.set()
    assert terminal(service, cleanup).kind == "done"
    assert service._owned is None
    assert not service.snapshot().active
    assert all(device.releases for device in synthetic["devices"])


def test_probe_completion_after_stop_does_not_reopen_camera(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    probe_started = threading.Event()
    probe_gate = threading.Event()

    def mode_probe(**_kwargs):
        probe_started.set()
        assert probe_gate.wait(2)
        return [CameraMode((640, 480), (640, 480), 25)]

    service._mode_probe = mode_probe
    old_job = service.probe_modes()
    assert probe_started.wait(1)
    stop_job = service.stop()
    probe_gate.set()
    assert terminal(service, stop_job).kind == "done"
    assert len(synthetic["devices"]) == 1
    assert service._owned is None
    assert not any(event.job_id == old_job for event in service.poll())


def test_stream_loss_is_reported_and_reconnect_recovers(synthetic):
    service = synthetic["service"]
    terminal(service, service.start())
    synthetic["devices"][-1].failed = True
    wait_until(lambda: service.snapshot().state == "error")
    assert "stopped returning frames" in service.snapshot().error
    event = terminal(service, service.start(reconnect=True))
    assert event.kind == "done"
    assert service.snapshot().error is None
    wait_until(lambda: service.latest_frame_info() is not None)


def test_shutdown_is_nonblocking_during_open_and_cleans_up_after_return(synthetic):
    service = synthetic["service"]
    synthetic["open_gate"].clear()
    service.start()
    assert synthetic["opened"].wait(1)
    started = time.monotonic()
    assert service.shutdown() is False
    assert time.monotonic() - started < 0.15
    synthetic["open_gate"].set()
    assert service.shutdown(timeout=2)
    assert synthetic["devices"][0].releases == [service._thread.ident]
    assert service.snapshot().state == "shutdown"
    assert not service.poll()
    with pytest.raises(RuntimeError, match="shut down"):
        service.start()
    with pytest.raises(RuntimeError, match="shut down"):
        service.discover_devices()
    assert service.snapshot().state == "shutdown"


@pytest.mark.parametrize(
    "shots,delay", [(0, 0), (21, 0), (1, -1), (1, float("nan")), (1, float("inf"))]
)
def test_capture_validation_happens_before_io(synthetic, shots, delay):
    with pytest.raises(ValueError):
        synthetic["service"].capture_burst(shots=shots, delay_sec=delay)
    assert not synthetic["devices"]


@pytest.fixture
def qt_app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    return app


def pump(qt_app, predicate, *, timeout=4):
    def process():
        qt_app.processEvents()
        return predicate()

    wait_until(process, timeout=timeout)


@pytest.fixture
def qt_widget(qt_app, synthetic, monkeypatch):
    from uniscan.ui import qt_capture

    monkeypatch.setattr(qt_capture, "CameraCapture", lambda: synthetic["service"])
    pages = []
    statuses = []
    threads = []

    def on_pages(batch):
        threads.append(threading.get_ident())
        pages.append(batch)

    widget = qt_capture.QtCaptureWidget(on_pages, statuses.append)
    widget.resize(1280, 800)
    try:
        yield widget, pages, statuses, threads
    finally:
        widget.shutdown()
        widget.close()
        qt_app.processEvents()


def test_qt_discovers_on_first_open_and_explicit_find_only(qt_app, qt_widget, synthetic):
    widget, _pages, _statuses, _threads = qt_widget
    service = widget.service
    widget._poll()
    assert widget._device_job is None and not service.snapshot().active
    assert not widget.capture_one_button.isEnabled()
    assert not synthetic["probe_threads"] and not synthetic["opened"].is_set()
    assert not widget.advanced_panel.isVisible()

    synthetic["indices"][:] = [2, 4]
    synthetic["probe_gate"].clear()
    widget.show()
    pump(qt_app, lambda: bool(synthetic["probe_threads"]))
    assert not service.snapshot().active
    assert not widget.capture_one_button.isEnabled()
    assert not widget.find_button.isEnabled() and not widget.reconnect_button.isEnabled()
    widget.set_retake_target("Sheet to replace")
    assert not service.snapshot().active
    widget.set_retake_target(None)
    synthetic["probe_gate"].set()
    pump(qt_app, widget.capture_one_button.isEnabled)
    assert [widget.device_combo.itemData(i) for i in range(widget.device_combo.count())] == [2, 4]
    assert [device.index for device in synthetic["devices"]] == [2]

    widget.device_combo.setCurrentIndex(widget.device_combo.findData(4))
    pump(qt_app, widget.capture_one_button.isEnabled)
    widget.hide()
    pump(qt_app, lambda: service.snapshot().state == "closed")
    widget.show()
    pump(qt_app, widget.capture_one_button.isEnabled)
    assert [device.index for device in synthetic["devices"]] == [2, 4, 4]
    assert synthetic["probe_threads"] == [service._thread.ident]

    # Unplug the current device. Trying to restore it inside enumeration would
    # hide the successful probe behind an open failure.
    synthetic["indices"][:] = [7]
    widget.find_button.click()
    pump(qt_app, widget.capture_one_button.isEnabled)
    assert widget.device_combo.count() == 1 and widget.device_combo.currentData() == 7
    assert [device.index for device in synthetic["devices"]] == [2, 4, 4, 7]
    assert synthetic["probe_threads"] == [service._thread.ident] * 2
    assert all(device.releases == [service._thread.ident] for device in synthetic["devices"][:-1])


@pytest.mark.parametrize("reopen_during_probe", [False, True])
def test_qt_navigation_during_first_probe(qt_app, qt_widget, synthetic, reopen_during_probe):
    widget, *_ = qt_widget
    synthetic["indices"][:] = [4]
    synthetic["probe_gate"].clear()
    widget.show()
    pump(qt_app, lambda: bool(synthetic["probe_threads"]))
    widget.hide()
    if reopen_during_probe:
        widget.show()
    synthetic["probe_gate"].set()
    pump(qt_app, lambda: widget._device_job is None)
    if not reopen_during_probe:
        assert not synthetic["opened"].is_set()
        widget.show()
    pump(qt_app, widget.capture_one_button.isEnabled)
    assert [device.index for device in synthetic["devices"]] == [4]
    assert synthetic["probe_threads"] == [widget.service._thread.ident]


def test_qt_preview_copies_bgr_pixels_without_modifying_capture(qt_app):
    from uniscan.ui.qt_capture import LiveImageLabel

    preview = LiveImageLabel()
    pixels = np.zeros((8, 12, 3), dtype=np.uint8)
    pixels[:, :] = (20, 40, 200)
    preview.set_frame(pixels)
    pixels[:, :] = 0
    color = preview._image.pixelColor(0, 0)
    assert (color.red(), color.green(), color.blue()) == (200, 40, 20)
    assert preview._image.size().width() == 12
    preview.close()


def test_qt_delivers_raw_pages_on_gui_thread_and_stops_when_hidden(qt_app, qt_widget, synthetic):
    widget, pages, _statuses, threads = qt_widget
    widget.show()
    pump(
        qt_app, lambda: widget.capture_one_button.isEnabled() and not widget.preview._image.isNull()
    )
    widget.capture_one_button.click()
    pump(qt_app, lambda: len(pages) == 1)
    assert threads == [threading.get_ident()]
    assert pages[0][0][1].shape == (8, 12, 3)
    assert widget.recent_label.text() == "Latest capture: 1 page"
    assert widget.preview.width() > 2 * widget.controls_scroll.width()
    widget.hide()
    pump(qt_app, lambda: synthetic["service"].snapshot().state == "closed")
    assert not synthetic["service"].snapshot().active
    assert synthetic["devices"][-1].releases == [synthetic["service"]._thread.ident]


def test_qt_advanced_custom_modes_and_series_options_are_reachable(qt_app, qt_widget, synthetic):
    widget, pages, _statuses, _threads = qt_widget
    widget.show()
    pump(qt_app, lambda: widget.capture_one_button.isEnabled())
    widget.advanced_button.click()
    assert widget.advanced_panel.isVisible()
    widget.controls_scroll.ensureWidgetVisible(widget.backend_combo)
    qt_app.processEvents()
    viewport = widget.controls_scroll.viewport()
    backend_top = widget.backend_combo.mapTo(viewport, widget.backend_combo.rect().topLeft()).y()
    assert 0 <= backend_top < viewport.height()
    synthetic["open_gate"].clear()
    widget.custom_resolution.setText("1600x1200")
    widget.custom_apply_button.click()
    # Submission must synchronously refresh action state; a later timer tick is
    # too late for a user who presses Capture immediately after applying a mode.
    assert not widget.capture_one_button.isEnabled()
    assert not widget.capture_burst_button.isEnabled()
    synthetic["open_gate"].set()
    pump(qt_app, lambda: widget.capture_one_button.isEnabled())
    assert widget.service.snapshot().config.resolution == (1600, 1200)
    widget.shots_spin.setValue(2)
    widget.delay_spin.setValue(0)
    widget.capture_burst_button.click()
    pump(qt_app, lambda: len(pages) == 1)
    assert len(pages[0]) == 2
    assert widget.recent_label.text() == "Latest capture: 2 pages"


def test_qt_publication_failure_does_not_claim_pages_added(qt_app, qt_widget):
    widget, _pages, statuses, _threads = qt_widget
    widget.show()
    pump(qt_app, lambda: widget.capture_one_button.isEnabled())

    def fail(_pages):
        raise RuntimeError("publication failed")

    widget._on_pages = fail
    widget.capture_one_button.click()
    pump(qt_app, lambda: any("Could not add captured" in text for text in statuses))
    assert widget.recent_label.text() == "Latest capture: none"


def test_qt_late_publication_acknowledgement_after_shutdown(qt_app, qt_widget):
    widget, _, statuses, _ = qt_widget
    widget._on_pages = lambda _pages: "pending-job"
    widget.show()
    pump(qt_app, widget.capture_one_button.isEnabled)
    widget.capture_one_button.click()
    pump(qt_app, lambda: widget._delivery_job == "pending-job")
    widget.shutdown()
    status_count = len(statuses)
    assert not widget.finish_delivery("pending-job")
    assert len(statuses) == status_count and widget.recent_label.text() == "Latest capture: none"


@pytest.mark.parametrize("retry", [True, False], ids=["retry", "discard"])
def test_qt_cancel_detached_camera_publication(
    qt_app, synthetic, tmp_path_factory, monkeypatch, retry
):
    from PySide6.QtWidgets import QMessageBox

    from uniscan.application.controller import ApplicationController
    from uniscan.core import pipeline
    from uniscan.ui import qt_capture
    from uniscan.ui.qt_app import UniScanWindow

    pixels = np.full((201, 301, 3), (30, 45, 50), np.uint8)
    cv2.rectangle(pixels, (40, 20), (260, 180), (220, 235, 245), -1)
    buffer = pixels.copy()

    def read(_device):
        time.sleep(0.003)
        return True, buffer

    # Hold the real detector until the user can navigate away and cancel.
    gate = threading.Event()
    entered = threading.Event()
    detect = pipeline.scan_with_document_detector

    def detect_when_released(image, **kwargs):
        entered.set()
        assert gate.wait(10)
        return detect(image, **kwargs)

    monkeypatch.setattr(pipeline, "scan_with_document_detector", detect_when_released)
    monkeypatch.setattr(SyntheticDevice, "read", read)
    monkeypatch.setattr(qt_capture, "CameraCapture", lambda: synthetic["service"])
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, message: warnings.append(message))
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Discard)
    controller = ApplicationController(tmp_path_factory.mktemp("cam"))
    window = UniScanWindow(controller)
    camera = window.capture
    try:
        window.show()
        qt_app.processEvents()
        assert not synthetic["probe_threads"] and not synthetic["opened"].is_set()
        window.tabs.setCurrentWidget(camera)
        pump(qt_app, camera.capture_one_button.isEnabled)
        camera.capture_one_button.click()
        pump(qt_app, entered.is_set)
        (first_job,) = controller.job_ids
        frames = camera._undelivered_pages
        assert len(frames) == 1 and not np.shares_memory(frames[0][1], buffer)
        window.tabs.setCurrentIndex(0)
        pump(
            qt_app,
            lambda: (
                camera.service.snapshot().state == "closed" and window.cancel_button.isVisible()
            ),
        )
        buffer.fill(0)
        window.cancel_button.click()
        gate.set()
        pump(qt_app, lambda: not controller.busy)
        assert len(controller.session) == 0
        assert camera._undelivered_pages is frames
        np.testing.assert_array_equal(frames[0][1], pixels)
        assert camera.recent_label.text() == "Latest capture: none"

        window.tabs.setCurrentWidget(camera)
        assert not camera.capture_one_button.isEnabled()
        if retry:
            camera.retry_button.click()
            camera.retry_button.click()
            (second_job,) = controller.job_ids
            assert second_job != first_job
            assert not camera.finish_delivery(first_job)
            pump(qt_app, lambda: not controller.busy, timeout=15)
            (entry,) = controller.session.entries
            np.testing.assert_array_equal(entry.raw_image, pixels)
            assert camera.recent_label.text() == "Latest capture: 1 page"
        else:
            camera.discard_button.click()
            assert not controller.busy and len(controller.session) == 0
            assert camera.recent_label.text() == "Latest capture: none"
        assert not camera.has_pending_delivery and len(synthetic["first_frames"]) == 1
        assert not controller.errors and not warnings
    finally:
        gate.set()
        window.close()
        window._preview_executor.shutdown(wait=True, cancel_futures=True)
        camera._detector_executor.shutdown(wait=True)
        assert controller.wait_closed(5)
        window.deleteLater()
        qt_app.processEvents()


def test_qt_leaving_tab_mid_burst_cancels_and_never_delivers_pages(qt_app, qt_widget):
    widget, pages, statuses, _threads = qt_widget
    widget.show()
    pump(qt_app, lambda: widget.capture_one_button.isEnabled())
    widget.shots_spin.setValue(3)
    widget.delay_spin.setValue(20)
    widget.capture_burst_button.click()
    pump(qt_app, lambda: any("shot 1/3" in text for text in statuses))
    started = time.monotonic()
    widget.set_active(False)
    assert time.monotonic() - started < 0.15
    pump(qt_app, lambda: widget.service.snapshot().state == "closed")
    assert time.monotonic() - started < 0.5
    widget._poll()
    assert pages == []
    assert widget.recent_label.text() == "Latest capture: none"
    assert widget._capture_id is None


def test_qt_hiding_before_queued_completion_discards_pages(qt_app, qt_widget):
    widget, pages, _statuses, _threads = qt_widget
    widget.show()
    pump(qt_app, lambda: widget.capture_one_button.isEnabled())
    # Stop GUI delivery, let acquisition finish, then leave before polling done.
    widget._timer.stop()
    widget.capture_one_button.click()
    wait_until(lambda: not widget.service.snapshot().busy)
    widget.hide()
    widget._poll()
    assert pages == []
    assert widget.recent_label.text() == "Latest capture: none"


def test_qt_reentrant_navigation_during_progress_discards_drained_completion(qt_app, qt_widget):
    widget, pages, _statuses, _threads = qt_widget
    widget.show()
    pump(qt_app, lambda: widget.capture_one_button.isEnabled())
    widget._timer.stop()
    widget.capture_one_button.click()
    wait_until(lambda: not widget.service.snapshot().busy)
    widget._on_status = lambda _text: widget.set_active(False)
    widget._poll()
    assert pages == []


def test_qt_invalid_custom_resolution_and_shutdown_are_nonblocking(qt_app, qt_widget, synthetic):
    widget, _pages, statuses, _threads = qt_widget
    widget.custom_resolution.setText("0x480")
    widget.custom_apply_button.click()
    assert "positive dimensions" in statuses[-1]
    synthetic["open_gate"].clear()
    widget.set_active(True)
    pump(qt_app, synthetic["opened"].is_set)
    started = time.monotonic()
    widget.shutdown()
    assert time.monotonic() - started < 0.15
    assert not widget._timer.isActive()
    synthetic["open_gate"].set()
