"""Page turns, editor coordinate frames and independent boundary evidence."""

import json
import os
import time
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from uniscan.application.controller import ApplicationController
from uniscan.application.stage_workflow import stage_preview_requests
from uniscan.core.dewarp import DewarpModel
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.session import ProcessingRecipe


DETECTED = ((6, 8), (151, 6), (154, 96), (8, 97))
MANUAL = ((19, 16), (125, 13), (130, 86), (17, 81))


def image():
    y, x = np.indices((107, 161))
    return np.stack((x, y, (x + 3 * y) % 256), axis=-1).astype(np.uint8)


def edited_recipe():
    return PageProcessingRequest(
        perspective_points=MANUAL,
        dewarp_method="textline",
        dewarp_model=DewarpModel("textline", ((0, 0), (0.4, 0.09), (1, -0.04)), source="user"),
        deskew_method="manual",
        deskew_angle_degrees=3.5,
        shadow_method="classical",
        shadow_strength=0.65,
        shadow_protected_region=(0.1, 0.3, 0.5, 0.75),
        preprocess_settings=PreprocessSettings(brightness=5),
        page_margin_mm=8,
        horizontal_alignment="left",
    )


@pytest.fixture
def state(tmp_path_factory):
    return tmp_path_factory.mktemp("geo")


@contextmanager
def opened(state):
    controller = ApplicationController(state)
    try:
        yield controller
    finally:
        controller.close()
        assert controller.wait_closed(10)


def proposed_page(controller):
    source = image()
    return controller.session.add_image_with_contour(
        name="page",
        raw_image=source[::-1].copy(),
        warped_image=source,
        contour=np.array(DETECTED, np.float32),
        backend="test-detector",
        crop_state="proposed",
    )


def commit(controller, identity):
    controller.process_pages([identity])
    deadline = time.monotonic() + 10
    while controller.busy:
        controller.poll()
        assert time.monotonic() < deadline
        time.sleep(0.005)
    assert not controller.errors and identity not in controller.drafts
    return controller.entry(identity).current_image


@pytest.mark.parametrize("turn", [90, 180, 270])
@pytest.mark.parametrize("base", ["none", "90", "auto"])
def test_turn_keeps_the_same_corrected_pixels_and_editor_coordinates(base, turn):
    original = replace(edited_recipe(), orientation_method=base)
    rotated = replace(original, manual_rotation_degrees=turn)
    pixels = image()
    before = process_document_page(pixels, original)
    after = process_document_page(pixels, rotated)
    np.testing.assert_array_equal(after.image, np.rot90(before.image, -(turn // 90)))
    assert (
        after.diagnostics.orientation.angle_degrees
        == (before.diagnostics.orientation.angle_degrees + turn) % 360
    )
    for stage in ("boundary", "spread", "dewarp", "lighting"):
        # Coordinates used by all four canvas tools still refer to their inputs.
        assert (
            stage_preview_requests(rotated, stage).input
            == stage_preview_requests(original, stage).input
        )
    orientation = stage_preview_requests(rotated, "orientation")
    expected = process_document_page(
        pixels, stage_preview_requests(original, "orientation").output
    ).image
    np.testing.assert_array_equal(
        process_document_page(pixels, orientation.output).image, np.rot90(expected, -(turn // 90))
    )


def test_cache_and_layout_follow_turned_content(state):
    from uniscan.core.layout import layout_document_page
    from uniscan.storage.stage_cache import ProcessingStageCache

    pixels = image()
    base = edited_recipe()
    corrected = process_document_page(pixels, base).image
    cache = ProcessingStageCache(state)
    for turn in (0, 90, 0, 270, 90):
        request = replace(
            base, page_layout="a4", page_dpi=72, stage_cache=cache, manual_rotation_degrees=turn
        )
        result = process_document_page(pixels, request)
        expected, _ = layout_document_page(
            np.rot90(corrected, -(turn // 90)),
            method="a4",
            dpi=72,
            margin_mm=8,
            horizontal_alignment="left",
        )
        np.testing.assert_array_equal(result.image, expected)


def test_qt_turn_commits_undoes_and_reopens_with_identical_sources(state, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton
    from uniscan.ui.qt_app import UniScanWindow

    application = QApplication.instance() or QApplication([])
    warnings = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda _window, _title, message: warnings.append(message)
    )
    with opened(state) as controller:
        entry = proposed_page(controller)
        identity = entry.entry_id
        sources = [entry.raw_path.read_bytes(), entry.original_path.read_bytes()]
        controller.set_stage_recipe(identity, edited_recipe())
        original = commit(controller, identity)
        controller.select_pages([identity])
        window = UniScanWindow(controller)
        try:
            window.automatic_new.setChecked(False)
            window.stages.setCurrentIndex(
                next(
                    index
                    for index in range(window.stages.count())
                    if window.stages.tabText(index) == "Orientation"
                )
            )

            def settle():
                deadline = time.monotonic() + 10
                while controller.busy or identity in controller.drafts:
                    application.processEvents()
                    window._poll()
                    assert time.monotonic() < deadline, (warnings, controller.errors)
                    QTest.qWait(5)

            for label, turns in (("Rotate right", 1), ("Rotate right", 2), ("Rotate left", 1)):
                next(
                    button
                    for button in window.stage_controls.findChildren(QPushButton)
                    if button.text() == label
                ).click()
                settle()
                np.testing.assert_array_equal(entry.current_image, np.rot90(original, -turns))
            window.undo_action.trigger()
            settle()
            np.testing.assert_array_equal(entry.current_image, np.rot90(original, -2))
            assert entry.committed_processing.recipe.manual_rotation_degrees == 180
            assert [entry.raw_path.read_bytes(), entry.original_path.read_bytes()] == sources
            assert not warnings
        finally:
            window.close()
            window._preview_executor.shutdown(wait=True)

    with opened(state) as restored:
        entry = restored.entry(identity)
        assert [entry.raw_path.read_bytes(), entry.original_path.read_bytes()] == sources
        recipe = restored.recipe(identity)
        assert recipe.perspective_points == MANUAL and recipe.manual_rotation_degrees == 180
        np.testing.assert_array_equal(commit(restored, identity), np.rot90(original, -2))


def test_manual_commit_recalculate_full_source_and_automatic_reset(state, monkeypatch):
    def unexpected_detection(*args, **kwargs):
        pytest.fail("The page already has a trusted proposal")

    monkeypatch.setattr(
        "uniscan.core.scanner_adapter.scan_with_document_detector", unexpected_detection
    )
    with opened(state) as controller:
        entry = proposed_page(controller)
        identity = entry.entry_id
        manual = PageProcessingRequest(perspective_points=MANUAL, manual_rotation_degrees=90)
        controller.set_stage_recipe(identity, manual)
        cropped = commit(controller, identity)
        np.testing.assert_array_equal(entry.detected_contour, DETECTED)
        assert entry.detected_backend == "test-detector"
        np.testing.assert_array_equal(commit(controller, identity), cropped)
        controller.disable_stage(identity, "boundary")
        np.testing.assert_array_equal(commit(controller, identity), np.rot90(image(), -1))

    with opened(state) as restored:
        restored.reset_stage(identity, "boundary")
        assert restored.recipe(identity).perspective_points == DETECTED
        auto = commit(restored, identity)
        assert auto.shape != cropped.shape and auto.shape != np.rot90(image()).shape
        assert restored.entry(identity).detected_backend == "test-detector"
        assert restored.undo_edit(identity)
        np.testing.assert_array_equal(commit(restored, identity), np.rot90(image(), -1))


@pytest.mark.parametrize("found", [False, True])
def test_legacy_applied_contour_needs_fresh_evidence(state, monkeypatch, found):
    with opened(state) as controller:
        entry = proposed_page(controller)
        identity = entry.entry_id
        controller.set_stage_recipe(identity, PageProcessingRequest(perspective_points=MANUAL))
        commit(controller, identity)
        manifest_path = controller.autosave_path
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = manifest["entries"][0]
    record.pop("automaticContour")
    record.pop("automaticBackend")
    record["detectedContour"] = MANUAL  # Old writer kept the detector name on these manual points.
    record["committedProcessing"]["recipe"].pop("manual_rotation_degrees")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def detect(source, *, proposal_only, backends):
        np.testing.assert_array_equal(source, image())
        assert proposal_only and backends
        return SimpleNamespace(detected=found, contour=np.array(DETECTED), backend="new-detector")

    monkeypatch.setattr("uniscan.core.scanner_adapter.scan_with_document_detector", detect)
    with opened(state) as restored:
        assert restored.recipe(identity).manual_rotation_degrees == 0
        assert restored.entry(identity).automatic_contour is None
        if found:
            restored.reset_stage(identity, "boundary")
            assert restored.recipe(identity).perspective_points == DETECTED
            commit(restored, identity)
            assert restored.entry(identity).detected_backend == "new-detector"
        else:
            with pytest.raises(ValueError, match="No trusted boundary"):
                restored.reset_stage(identity, "boundary")
            assert identity not in restored.drafts
            assert restored.recipe(identity).perspective_points == MANUAL


def test_automatic_processing_does_not_repeat_a_legacy_baked_crop(state):
    with opened(state) as controller:
        raw = image()
        cropped = raw[8:-8, 12:-12].copy()
        entry = controller.session.add_image_with_contour(
            name="legacy crop",
            raw_image=raw,
            warped_image=cropped,
            contour=np.array(DETECTED, dtype=np.float32),
            backend="old-detector",
            crop_state="applied",
        )
        identity = entry.entry_id
        manifest_path = controller.autosave_path

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schemaVersion"] = 4
    (record,) = manifest["entries"]
    record.pop("automaticContour")
    record.pop("automaticBackend")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with opened(state) as controller:
        controller.process_pages([identity], automatic=True)
        assert controller.recipe(identity).perspective_points is None
        assert controller.entry(identity).crop_state == "applied"
        np.testing.assert_array_equal(controller.entry(identity).original_image, cropped)


@pytest.mark.parametrize("invalid", [True, "90", -90, 45, 360])
def test_recipe_rejects_invalid_turn(invalid):
    payload = ProcessingRecipe.from_request(edited_recipe()).to_payload()
    payload["manual_rotation_degrees"] = invalid
    with pytest.raises(ValueError, match="Manual rotation"):
        ProcessingRecipe.from_payload(payload)
