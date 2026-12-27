"""Recovery and document switching with isolated autosaves and real staged exports."""

import json
import time
from functools import partial

import numpy as np
import pytest

import uniscan.application.controller as service
from uniscan.application.controller import ApplicationController
from uniscan.core.processing import PageProcessingRequest
from uniscan.io.loaders import imread_unicode
from uniscan.session import SessionInUseError, acquire_autosave_lock, default_autosave_path


@pytest.fixture
def documents(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("doc")
    monkeypatch.setenv("UNISCAN_STATE_DIR", str(root))
    controllers = []

    def open_document():
        controller = ApplicationController(root)
        controllers.append(controller)
        return controller

    yield open_document
    for controller in reversed(controllers):
        controller.close()
        assert controller.wait_closed(10)


def pixels(value):
    return np.full((24, 32, 3), value, dtype=np.uint8)


def damaged_document(documents, *, all_missing=False):
    original = documents()
    first, middle, last = original.add_images(
        [
            ("Cover", pixels(30)),
            ("Signed sheet", pixels(80)),
            ("Appendix", pixels(140)),
        ]
    )
    original.set_stage_recipe(middle.entry_id, PageProcessingRequest(shadow_strength=0.3))
    original.set_split_position(middle.entry_id, 0.6)
    original.close()
    manifest = original.autosave_path
    data = json.loads(manifest.read_text("utf-8"))
    for page in data["entries"]:
        if all_missing or page["entryId"] == middle.entry_id:
            page["detectedContour"] = [[1, 2]]
    manifest.write_text(json.dumps(data), encoding="utf-8")
    return documents(), (first, middle, last)


def finish(controller, job):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        for event in controller.poll():
            if event.job_id == job and event.kind in {"completed", "stale", "cancelled", "error"}:
                return event
        time.sleep(0.005)
    pytest.fail("Timed out waiting for publication")


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_repaired_crop_and_rotation_export_the_same_pixels_after_two_opens(documents, damage):
    controller = documents()
    source = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    (page,) = controller.add_images([("Table", source)])
    request = PageProcessingRequest(
        perspective_points=((7, 4), (54, 6), (57, 40), (5, 37)),
        manual_rotation_degrees=90,
    )
    controller.set_stage_recipe(page.entry_id, request)
    assert finish(controller, controller.process_pages([page.entry_id])).kind == "completed"
    expected, committed = page.current_image, page.committed_processing
    assert expected.shape != source.shape
    controller.close()
    assert controller.wait_closed(10)
    if damage == "missing":
        page.current_path.unlink()
    else:
        page.current_path.write_bytes(b"damaged")

    for attempt in range(2):
        reopened = documents()
        restored = reopened.entry(page.entry_id)
        assert reopened.can_export and not restored.recovery_required
        assert restored.committed_processing == committed
        assert reopened.recipe(page.entry_id) == request
        np.testing.assert_array_equal(restored.original_image, source)
        np.testing.assert_array_equal(restored.current_image, expected)
        output = reopened.state_dir / f"export-{attempt}"
        assert finish(reopened, reopened.export_images(output)).kind == "completed"
        np.testing.assert_array_equal(imread_unicode(output / "page_00001.png"), expected)
        reopened.close()
        assert reopened.wait_closed(10)


@pytest.mark.parametrize(
    "recipe",
    [
        None,
        PageProcessingRequest(full_source_confirmed=True),
        PageProcessingRequest(postprocess_name="Grayscale"),
    ],
)
def test_repaired_identical_original_does_not_block_export(documents, recipe):
    controller = documents()
    (page,) = controller.add_images([("Sheet", pixels(70))])
    if recipe is not None:
        controller.set_stage_recipe(page.entry_id, recipe)
        assert finish(controller, controller.process_pages([page.entry_id])).kind == "completed"
    controller.close()
    assert controller.wait_closed(10)
    page.current_path.write_bytes(b"damaged")

    for _ in range(2):
        reopened = documents()
        entry = reopened.entry(page.entry_id)
        assert reopened.can_export and not reopened.export_blockers()
        assert not entry.recovery_required
        assert reopened.recipe(page.entry_id) == (recipe or PageProcessingRequest())
        np.testing.assert_array_equal(entry.current_image, pixels(70))
        reopened.close()
        assert reopened.wait_closed(10)


@pytest.mark.parametrize("format", ["pdf", "images"])
def test_partial_export_preserves_quarantine_and_pending_edits_through_repair(documents, format):
    controller, (first, missing, last) = damaged_document(documents)
    original_pixels = missing.original_path.read_bytes()
    sidecar = json.loads(controller.drafts_path.read_text("utf-8"))
    (blocker,) = controller.export_blockers()
    assert (blocker.code, blocker.entry_id) == ("quarantined", missing.entry_id)
    assert all(
        value in blocker.message for value in ("Page 2", "Signed sheet", "invalid detected contour")
    )
    assert not controller.can_export
    export = controller.export_pdf if format == "pdf" else controller.export_images
    output = controller.state_dir / ("partial.pdf" if format == "pdf" else "out")
    with pytest.raises(ValueError, match="Cannot export"):
        export(output)
    controller.allow_partial_export(controller.recovery_revision)
    assert controller.can_export and not controller.export_blockers()
    assert finish(controller, export(output)).kind == "completed"
    if format == "pdf":
        import pypdfium2 as pdfium

        with pdfium.PdfDocument(output) as pdf:
            assert len(pdf) == 2
    else:
        assert len(list(output.glob("page_*.png"))) == 2
    controller.close()

    restored = documents()
    assert not restored.can_export and not restored.partial_export_allowed
    assert json.loads(restored.drafts_path.read_text("utf-8")) == sidecar
    assert missing.original_path.read_bytes() == original_pixels
    data = json.loads(restored.autosave_path.read_text("utf-8"))
    (record,) = data["quarantinedEntries"]
    assert record["documentPosition"] == 1 and record["detectedContour"] == [[1, 2]]
    record["detectedContour"] = None
    restored.autosave_path.write_text(json.dumps(data), encoding="utf-8")
    restored.retry_recovery()
    assert [page.entry_id for page in restored.session.entries] == [
        first.entry_id,
        missing.entry_id,
        last.entry_id,
    ]
    assert restored.drafts[missing.entry_id].shadow_strength == 0.3
    assert restored.pending_splits == {missing.entry_id: 0.6}
    assert {issue.code for issue in restored.export_blockers()} == {"drafts", "pending_splits"}


def test_all_unavailable_still_lists_recovery_and_cannot_authorize(documents):
    controller, _ = damaged_document(documents, all_missing=True)
    assert [issue.code for issue in controller.export_blockers()] == ["no_pages"] + [
        "quarantined"
    ] * 3
    with pytest.raises(ValueError, match="available"):
        controller.allow_partial_export(controller.recovery_revision)
    controller.new_document()
    (key,) = controller.preserved_documents
    controller.reopen_document(key)
    assert len(controller.session.quarantined_pages) == 3
    assert not controller.can_export


def test_inflight_partial_export_and_stale_dialog_cannot_publish_after_edit(documents):
    controller, (first, _, last) = damaged_document(documents)
    revision = controller.recovery_revision
    controller.allow_partial_export(revision)
    output = controller.state_dir / "existing.pdf"
    output.write_bytes(b"previous export")
    job = controller.export_pdf(output)
    controller._jobs[job].future.result(timeout=10)
    for command in (controller.new_document, controller.retry_recovery):
        with pytest.raises(ValueError, match="current task"):
            command()
    assert controller.reorder([last.entry_id], first.entry_id)
    assert finish(controller, job).kind == "stale"
    assert output.read_bytes() == b"previous export"
    with pytest.raises(ValueError, match="Review recovery"):
        controller.allow_partial_export(revision)
    assert not controller.can_export


def test_new_document_and_resume_survive_restarts_with_independent_sidecars(documents):
    previous, (_, missing, _) = damaged_document(documents)
    previous.legacy_drafts_path.write_bytes(b"unreadable legacy edits")
    previous.close()
    controller = documents()
    assert controller.legacy_recovery
    controller.allow_partial_export(controller.recovery_revision)
    assert not controller.can_export  # Legacy gate still applies.
    controller.new_document()
    (key,) = controller.preserved_documents
    assert not controller.session.has_recoverable_state and not controller.partial_export_allowed
    assert not controller.legacy_recovery and not controller.legacy_drafts_path.exists()
    assert default_autosave_path() == controller.autosave_path
    with pytest.raises(SessionInUseError):
        acquire_autosave_lock(default_autosave_path())
    (fresh,) = controller.add_images([("New cover", pixels(90))])
    controller.close()

    reopened = documents()
    assert reopened.entry(fresh.entry_id).name == "New cover"
    reopened.reopen_document(key)
    assert reopened.session.quarantined_entry_ids == (missing.entry_id,)
    assert reopened.legacy_drafts_path.read_bytes() == b"unreadable legacy edits"
    assert not reopened.partial_export_allowed and reopened.legacy_recovery
    reopened.close()
    resumed = documents()
    assert resumed.session.quarantined_entry_ids == (missing.entry_id,)
    (next_key,) = resumed.preserved_documents
    resumed.reopen_document(next_key)
    np.testing.assert_array_equal(resumed.entry(fresh.entry_id).current_image, pixels(90))
    assert resumed.can_export


@pytest.mark.parametrize("failure", ["checkpoint", "candidate", "index"])
def test_failed_switch_leaves_original_live_and_restartable(documents, monkeypatch, failure):
    controller = documents()
    (page,) = controller.add_images([("Original", pixels(84))])
    controller.set_split_position(page.entry_id, 0.4)
    previous = controller.session
    write = service._atomic_json

    def fail_at(path, payload):
        fail = {
            "checkpoint": path == controller.state_dir / "application_drafts.json",
            "candidate": path.name == "application_drafts.json"
            and path.parent != controller.state_dir,
            "index": path.name == "documents.json",
        }[failure]
        if fail:
            raise OSError("disk full")
        write(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(service, "_atomic_json", fail_at)
        with pytest.raises(OSError, match="disk full"):
            controller.new_document()
    assert controller.session is previous and controller.can_undo(page.entry_id)
    assert not controller.preserved_documents
    controller.close()
    reopened = documents()
    assert reopened.pending_splits == {page.entry_id: 0.4}
    np.testing.assert_array_equal(reopened.entry(page.entry_id).original_image, pixels(84))


@pytest.mark.parametrize("all_missing", [False, True])
def test_qt_recovery_and_file_menu(documents, monkeypatch, all_missing):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QMessageBox
    from uniscan.application.camera_capture import CameraCapture
    from uniscan.ui import qt_capture
    from uniscan.ui.qt_app import UniScanWindow

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        qt_capture,
        "CameraCapture",
        partial(CameraCapture, device_names=lambda: [], device_probe=lambda **kwargs: []),
    )
    controller, _ = damaged_document(documents, all_missing=all_missing)
    window = UniScanWindow(controller)
    window.show()
    app.processEvents()
    captured = []

    def click_button(label):
        def execute(dialog):
            captured.append(dialog.informativeText())
            (button,) = [b for b in dialog.buttons() if label in b.text()]
            button.click()
            return dialog.result()

        monkeypatch.setattr(QMessageBox, "exec", execute)

    try:
        assert window.page_recovery_banner.isVisible() and window.export_review.isVisible()
        assert not window.export_action.isEnabled()
        click_button("Close" if all_missing else "Allow export")
        window.page_recovery_banner.click()
        assert (
            "Page 2 · Signed sheet" in captured[-1] and "invalid detected contour" in captured[-1]
        )
        assert window.export_action.isEnabled() == (not all_missing)
        click_button("Cancel")
        window.new_action.trigger()
        assert controller.session.has_quarantined_pages
        click_button("Preserve and start new")
        window.new_action.trigger()
        assert not controller.session.has_recoverable_state
        assert not window.page_recovery_banner.isVisible() and not window.export_action.isEnabled()
        window._update_preserved_menu()
        (action,) = window.reopen_menu.actions()
        action.trigger()
        assert window.page_recovery_banner.isVisible() and not window.export_action.isEnabled()
        assert window.workspace.session is controller.session
    finally:
        window.close()


def test_next_problem_visits_unavailable_page_in_document_order(documents, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from uniscan.ui.qt_app import UniScanWindow

    app = QApplication.instance() or QApplication([])
    controller, (first, _, last) = damaged_document(documents)
    window = UniScanWindow(controller)
    opened = []
    monkeypatch.setattr(window, "_review_page_recovery", lambda: opened.append("recovery"))
    try:
        app.processEvents()
        assert controller.selected_ids == [first.entry_id]
        window.next_problem.click()
        assert opened == ["recovery"]
        window.next_problem.click()
        assert controller.selected_ids == [last.entry_id]
        window.next_problem.click()
        assert controller.selected_ids == [first.entry_id]
        assert opened == ["recovery"]
    finally:
        window.close()
