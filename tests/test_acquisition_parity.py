"""Production boundary detection through Qt file, clipboard and still acquisition."""

import os
import threading
import time
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QMessageBox

from uniscan.application.camera_capture import CameraCapture
from uniscan.application.controller import ApplicationController
from uniscan.core import pipeline
from uniscan.io.loaders import imwrite_unicode
from uniscan.ui.qt_app import UniScanWindow


@pytest.fixture
def window(tmp_path_factory, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(CameraCapture, "discover_devices", lambda self: 1)
    monkeypatch.setattr(CameraCapture, "start", lambda self, *_args, **_kwargs: 1)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, _t, msg: warnings.append(msg))
    controller = ApplicationController(tmp_path_factory.mktemp("acq"))
    shell = UniScanWindow(controller)
    shell._poll_timer.stop()
    shell.capture._timer.stop()
    try:
        yield shell
    finally:
        app.clipboard().clear()
        monkeypatch.setattr(
            QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Discard
        )
        shell.close()
        shell._preview_executor.shutdown(wait=True, cancel_futures=True)
        shell.capture._detector_executor.shutdown(wait=True)
        shell.capture.service.shutdown(timeout=2)
        assert controller.wait_closed(5)
        shell.deleteLater()
        app.processEvents()
    assert not warnings


def finish(window):
    deadline = time.monotonic() + 30
    while window.controller.busy:
        window._poll()
        assert time.monotonic() < deadline, "Acquisition or processing timed out"
        time.sleep(0.005)
    assert not window.controller.errors


def document():
    # Odd width exercises Qt's row padding. Colour detects RGB/BGR mixups.
    image = np.full((480, 641, 3), (29, 35, 47), dtype=np.uint8)
    cv2.rectangle(image, (69, 50), (569, 419), (228, 240, 246), -1)
    for y in range(111, 375, 40):
        cv2.line(image, (132, y), (503, y), (22, 39, 58), 3)
    return image


def paste(window, image):
    qimage = QImage(
        image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format.Format_BGR888
    )
    QApplication.clipboard().setImage(qimage.copy())
    window.paste()


def test_file_clipboard_still_and_retake_match_real_detector_and_result(window, monkeypatch):
    controller = window.controller
    pixels = document()
    path = controller.state_dir / "photo.png"
    assert imwrite_unicode(path, pixels)
    detect = pipeline.scan_with_document_detector
    calls = []

    def traced(image, **kwargs):
        calls.append(threading.get_ident())
        np.testing.assert_array_equal(image, pixels)
        return detect(image, **kwargs)

    monkeypatch.setattr(pipeline, "scan_with_document_detector", traced)
    window._import_paths([path])
    finish(window)
    (reference,) = controller.session.entries
    corners = controller.recipe(reference.entry_id).perspective_points
    assert corners is not None and reference.detected_backend == "cv_hybrid"
    output = reference.current_image.copy()
    assert output.size < pixels.size

    paste(window, pixels)
    finish(window)
    window.capture.preview.set_overlay_quad(np.zeros((4, 2)))
    window.capture._deliver_pages([("camera still", pixels)])
    assert window.capture.has_pending_delivery and len(controller.session) == 2
    finish(window)
    assert not window.capture.has_pending_delivery
    assert len(controller.session) == 3

    def check(entry):
        assert controller.recipe(entry.entry_id).perspective_points == corners
        assert entry.detected_backend == reference.detected_backend
        np.testing.assert_array_equal(entry.raw_image, pixels)
        np.testing.assert_array_equal(entry.current_image, output)

    for entry in controller.session.entries:
        check(entry)
    window._retake()
    target = window._retake_id
    window.capture._deliver_pages([("retake", pixels)])
    assert window.capture.has_pending_delivery and window._retake_id == target
    finish(window)
    assert not window.capture.has_pending_delivery and window._retake_id is None
    assert len(controller.session) == 3
    check(controller.entry(target))
    assert len(calls) == 4 and threading.get_ident() not in calls


def test_disabled_acquisition_keeps_full_frame_including_retake(window, monkeypatch):
    window.automatic_new.setChecked(False)
    monkeypatch.setattr(
        pipeline,
        "scan_with_document_detector",
        lambda *_a, **_kw: pytest.fail("Detector called with automatic acquisition off"),
    )
    pixels = document()
    path = window.controller.state_dir / "photo.png"
    assert imwrite_unicode(path, pixels)
    window._import_paths([path])
    finish(window)
    paste(window, pixels)
    window.capture._deliver_pages([("still", pixels)])
    window._retake()
    window.capture._deliver_pages([("retake", pixels)])
    finish(window)
    assert len(window.controller.session) == 3
    for entry in window.controller.session.entries:
        assert entry.detected_contour is None
        assert window.controller.recipe(entry.entry_id).perspective_points is None
        np.testing.assert_array_equal(entry.current_image, pixels)


def test_rejected_automatic_burst_retains_originals_and_retries_once(window, monkeypatch):
    controller = window.controller
    publish = controller.session.add_entry
    attempts = []

    def fail_second(entry):
        attempts.append(entry.name)
        if len(attempts) == 2:
            raise OSError("storage unavailable")
        return publish(entry)

    monkeypatch.setattr(controller.session, "add_entry", fail_second)
    pixels = np.full((83, 99, 3), 200, dtype=np.uint8)
    frames = [("first", pixels), ("second", pixels)]
    window.capture.preview.set_overlay_quad(np.full((4, 2), 42))
    window.capture._deliver_pages(frames)
    window.capture._retry_delivery()
    assert len(controller.job_ids) == 1
    finish(window)
    assert len(controller.session) == 0
    assert window.capture._undelivered_pages is frames
    assert window.capture.retry_button.isEnabled()
    window.capture._retry_delivery()
    finish(window)
    assert not window.capture.has_pending_delivery
    assert attempts == ["first", "second", "first", "second"]
    for entry in controller.session.entries:
        assert entry.detected_contour is None and entry.detected_backend is None
        np.testing.assert_array_equal(entry.current_image, pixels)


@pytest.mark.parametrize("manual", [False, True], ids=["keep-full-source", "manual-corners"])
def test_changed_target_rejects_retake_and_retry_respects_explicit_geometry(window, manual):
    controller = window.controller
    old = np.full((95, 101, 3), 155, dtype=np.uint8)
    window.automatic_new.setChecked(False)
    window._add_new_images([("old", old)])
    window._poll()
    window.automatic_new.setChecked(True)
    window._retake()
    identity = window._retake_id
    frames = [("new", document())]
    window.capture._deliver_pages(frames)
    corners = ((2.0, 4.0), (96.0, 2.0), (95.0, 90.0), (3.0, 88.0)) if manual else None
    controller.set_stage_recipe(
        identity,
        replace(controller.recipe(identity), perspective_points=corners, shadow_strength=0.4),
    )
    finish(window)
    assert window.capture._undelivered_pages is frames and window._retake_id == identity
    np.testing.assert_array_equal(controller.entry(identity).original_image, old)
    window.capture._retry_delivery()
    finish(window)
    entry = controller.entry(identity)
    assert not window.capture.has_pending_delivery and len(controller.session) == 1
    assert entry.automatic_contour is not None  # Fresh proposal available for manual review.
    assert controller.recipe(identity).perspective_points is None
    assert controller.recipe(identity).shadow_strength == 0.4
    assert entry.current_image.shape[:2] == frames[0][1].shape[:2]
