"""Page identity, durable edits, and navigation contracts of the stage UI."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import cv2
import pytest

from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.session import CommittedPageProcessing, ProcessingRecipe
from uniscan.ui.stage_workspace import StageWorkspaceMixin
from uniscan.ui.stage_workflow import stage_preview_requests


gui = pytest.mark.skipif(
    os.name != "nt" and not os.environ.get("DISPLAY"),
    reason="Live Tk tests need a Windows desktop or Xvfb",
)


def pump(app, predicate, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.update()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for stage workspace events")


def select_page(app, index):
    app.page_listbox.selection_clear(0, "end")
    app.page_listbox.selection_set(index)
    app.on_page_select()
    app.update()


def assert_rendered_pixels(actual, expected):
    # Disk-backed pages may decode grayscale PNGs as three identical channels.
    if actual.ndim == 3 and expected.ndim == 2:
        expected = cv2.cvtColor(expected, cv2.COLOR_GRAY2BGR)
    np.testing.assert_array_equal(actual, expected)


@pytest.fixture
def workspace(tmp_path, monkeypatch, quiet_tk):
    monkeypatch.setenv("UNISCAN_STATE_DIR", str(tmp_path / "состояние"))
    from uniscan.ui import app as app_module

    monkeypatch.setattr(app_module.UnifiedScanApp, "_start_startup_diagnostics", lambda self: None)
    monkeypatch.setattr(app_module, "list_camera_device_names", lambda: [])
    monkeypatch.setattr(app_module.CameraService, "get_available_device_indices", lambda **kw: [])
    monkeypatch.setattr(
        app_module,
        "estimate_textline_dewarp_model",
        lambda image: (None, SimpleNamespace(reason="test neutral model")),
    )
    errors = []
    monkeypatch.setattr(app_module.messagebox, "showerror", lambda *args, **kw: errors.append(args))
    app = app_module.UnifiedScanApp()
    app.report_callback_exception = lambda *args: errors.append(args)
    try:
        app.geometry("1200x800")
        # Seed durable recipes so no preview or editor can launch model inference.
        for index in range(2):
            image = np.full((160, 220, 3), 220 - index * 30, np.uint8)
            image[25:135:15, 20:200] = 40
            image[:, :, 0] = np.minimum(image[:, :, 0], np.arange(220, dtype=np.uint8))
            entry = app.session.add_image(name=f"page-{index}.png", image=image)
            request = PageProcessingRequest(
                orientation_method="180" if index == 0 else "none",
                postprocess_name="Grayscale",
                page_margin_mm=13,
                horizontal_alignment="right",
            )
            result = process_document_page(image, request)
            entry.current_image = result.image
            entry.committed_processing = CommittedPageProcessing.from_result(
                request,
                result.diagnostics,
                result.image,
            )
        app.refresh_page_list(keep_index=0)
        app.update()
        if quiet_tk:
            assert app.winfo_ismapped()
            assert float(app.wm_attributes("-alpha")) == 0.0
            assert app.wm_attributes("-disabled") and app.wm_attributes("-toolwindow")
        yield app
        assert not errors, f"Unexpected UI errors: {errors}"
    finally:
        app._on_close()
        pump(app, lambda: app._close_wait_job is None)


@gui
def test_stage_bar_exposes_every_stage_and_only_its_controls(workspace):
    app = workspace
    expected = {
        "boundary": "Boundaries",
        "spread": "Spread",
        "orientation": "Orientation",
        "dewarp": "Page waves",
        "deskew": "Deskew",
        "lighting": "Lighting",
        "cleanup": "Cleanup",
        "layout": "Layout",
        "result": "Result",
    }
    assert list(app.stage_buttons) == list(expected)
    for key, label in expected.items():
        assert app.stage_buttons[key].cget("text") == label
        app.stage_buttons[key].invoke()
        app.update()
        assert app.active_stage == key
        assert app.stage_title_var.get() == label
        assert app.stage_buttons[key].winfo_ismapped()
        assert app.stage_control_frames[key].winfo_ismapped()
        assert all(
            not frame.winfo_ismapped()
            for other, frame in app.stage_control_frames.items()
            if other != key
        )
    assert not app._stage_drafts, "Reading stages must not create edits"


@gui
def test_autosave_recalculates_in_background_and_follows_page_identity(workspace, monkeypatch):
    app = workspace
    first, second = app.session.entries
    originals = [entry.original_image.copy() for entry in (first, second)]
    second_pixels = second.current_image.copy()
    baseline = first.committed_processing.recipe.to_payload()
    second_recipe = second.committed_processing.recipe.to_payload()
    entered, release = threading.Event(), threading.Event()
    real_apply = app._stage_apply_pages
    worker_threads = []

    def held_apply(snapshots, **kwargs):
        worker_threads.append(threading.get_ident())
        entered.set()
        if not release.wait(5):
            raise AssertionError("Test did not release stage worker")
        return real_apply(snapshots, **kwargs)

    monkeypatch.setattr(app, "_stage_apply_pages", held_apply)
    try:
        app.stage_buttons["deskew"].invoke()
        from uniscan.ui.app import DESKEW_UI_METHODS

        app.deskew_method_var.set(next(k for k, v in DESKEW_UI_METHODS.items() if v == "manual"))
        app.manual_deskew_angle_var.set(3.0)
        saved = json.loads(
            app.autosave_path.with_name("stage_drafts.json").read_text(encoding="utf-8")
        )
        recovered = ProcessingRecipe.from_payload(saved["pages"][first.entry_id]["recipe"])
        assert recovered.deskew_angle_degrees == 3.0
        with pytest.raises(ValueError, match="pending or failed"):
            app._entries_for_export()
        pump(app, entered.is_set)
        assert len(worker_threads) == 1
        assert worker_threads[0] != threading.get_ident()
        # Tk remains responsive while full-resolution publication is blocked.
        app.stage_buttons["layout"].invoke()
        select_page(app, 1)
        assert app._single_selected_entry()[1] is second
        assert app.active_stage == "layout"
        release.set()
        pump(
            app,
            lambda: (
                not app._stage_drafts and (app.job_thread is None or not app.job_thread.is_alive())
            ),
        )
        changed = first.committed_processing.recipe.to_payload()
        assert changed != baseline
        expected = ProcessingRecipe.from_request(
            replace(
                ProcessingRecipe.from_payload(baseline).to_request(),
                deskew_method="manual",
                deskew_angle_degrees=3.0,
            )
        ).to_payload()
        assert changed == expected, "Saving deskew must preserve every unrelated stage"
        assert second.committed_processing.recipe.to_payload() == second_recipe
        np.testing.assert_array_equal(second.current_image, second_pixels)
        assert app._single_selected_entry()[1] is second
        for entry, original in zip((first, second), originals):
            np.testing.assert_array_equal(entry.original_image, original)
        expected_pixels = process_document_page(
            originals[0], first.committed_processing.recipe.to_request()
        ).image
        assert_rendered_pixels(first.current_image, expected_pixels)
        assert app.autosave_path.exists()
        assert (
            json.loads(
                app.autosave_path.with_name("stage_drafts.json").read_text(encoding="utf-8")
            )["pages"]
            == {}
        )
        assert app._entries_for_export() == app.session.entries
        select_page(app, 0)
        app.stage_buttons["deskew"].invoke()
        assert app.manual_deskew_angle_var.get() == 3.0
    finally:
        release.set()
        pump(app, lambda: app.job_thread is None or not app.job_thread.is_alive())


def drag_geometry(app, kind):
    if kind == "corner":
        state, canvas = app.corner_editor_state, app.corner_source_canvas
        point = state["points"][0]
        x = int(point[0] / state["scale_x"] + state["offset_x"])
        y = int(point[1] / state["scale_y"] + state["offset_y"])
    else:
        state, canvas = app.dewarp_editor_state, app.dewarp_source_canvas
        curve = state["curves"][1]
        point = curve["points"][len(curve["points"]) // 2]
        x = int(state["offset_x"] + point[0] * state["display_width"])
        y = int(state["offset_y"] + (curve["anchor"] + point[1]) * state["display_height"])
    canvas.event_generate("<ButtonPress-1>", x=x, y=y)
    app.update()
    canvas.event_generate(
        "<B1-Motion>", x=x + (8 if kind == "corner" else 0), y=y + 6, state=0x0100
    )
    canvas.event_generate("<ButtonRelease-1>", x=x + (8 if kind == "corner" else 0), y=y + 6)
    app.update()


@gui
@pytest.mark.parametrize("kind", ["corner", "wave"])
@pytest.mark.parametrize("exit_action", ["stage", "page", "cancel"])
def test_geometry_sidebar_and_navigation_save_or_cancel(workspace, kind, exit_action):
    app = workspace
    app._stage_ready = False
    entry = app.session.entries[0]
    app.lightweight_preview_var.set(False)
    original, pixels = entry.original_image.copy(), entry.current_image.copy()
    recipe = entry.committed_processing.recipe.to_payload()
    app.stage_buttons["boundary" if kind == "corner" else "dewarp"].invoke()
    if kind == "corner":
        app.open_manual_corners_editor()
        pump(
            app,
            lambda: app.corner_resize_job is None and app.corner_source_canvas.bbox("source-image"),
        )
    else:
        app.open_dewarp_points_editor()
        pump(
            app,
            lambda: (
                app.dewarp_resize_job is None and app.dewarp_source_canvas.bbox("dewarp-source")
            ),
        )
    assert app.workspace_page_list_frame.winfo_ismapped()
    assert app.page_listbox.winfo_ismapped()
    assert app.page_listbox.winfo_width() > 50
    assert app.inline_editor_host.winfo_ismapped()
    drag_geometry(app, kind)
    if exit_action == "stage":
        app.stage_buttons["cleanup"].invoke()
        assert app.active_stage == "cleanup"
    elif exit_action == "page":
        select_page(app, 1)
        assert app._single_selected_entry()[1] is app.session.entries[1]
    else:
        if kind == "corner":
            cancel = next(
                widget
                for widget in app.corner_close_button.master.winfo_children()
                if isinstance(widget, type(app.corner_close_button))
                and widget.cget("text") == "Cancel"
            )
            cancel.invoke()
        else:
            app.dewarp_close_button.invoke()
    app.update()
    assert app.inline_editor_close_callback is None
    assert not app.inline_editor_host.winfo_ismapped()
    np.testing.assert_array_equal(entry.original_image, original)
    if exit_action == "cancel":
        assert entry.committed_processing.recipe.to_payload() == recipe
        np.testing.assert_array_equal(entry.current_image, pixels)
        assert entry.dewarp_control_curves is None
    else:
        assert entry.committed_processing.recipe.to_payload() != recipe
        request = entry.committed_processing.recipe.to_request()
        assert request.orientation_method == "180"
        assert request.postprocess_name == "Grayscale"
        assert request.page_margin_mm == 13
        if kind == "corner":
            assert request.perspective_points is not None
        else:
            assert entry.dewarp_control_curves is not None
        assert_rendered_pixels(entry.current_image, process_document_page(original, request).image)


class DraftHarness(StageWorkspaceMixin):
    """Headless persistence/job host; processing and publication are test-controlled."""

    def __init__(self, tmp_path, entries):
        self.autosave_path = tmp_path / "autosave.json"
        self.session = SimpleNamespace(entries=entries, save_manifest=lambda path: None)
        self.processing_cache = None
        self._stage_drafts = {}
        self._stage_draft_versions = {}
        self._stage_errors = {}
        self._stage_split_positions = {}
        self._stage_commit_job = None
        self._closing = False
        self.job_thread = None
        self.scheduled = []

    def after(self, delay, callback):
        self.scheduled.append(callback)
        return len(self.scheduled)

    def _refresh_stage_status(self):
        pass

    def update_page_preview(self):
        pass

    def _sync_split_stage_preview(self):
        pass


@gui
def test_split_position_follows_page_and_survives_recovery(workspace):
    app = workspace
    first, second = app.session.entries
    app.select_processing_stage("spread")
    app._activate_split_preview(first, 0.37)
    select_page(app, 1)
    assert app.pending_split_entry_id is None
    app._activate_split_preview(second, 0.62)
    select_page(app, 0)
    assert app.pending_split_entry_id == first.entry_id
    assert app.pending_split_ratio == 0.37
    app._stage_split_positions.clear()
    app._restore_stage_drafts()
    assert app._stage_split_positions[first.entry_id] == (first.revision, 0.37)
    assert app._stage_split_positions[second.entry_id] == (second.revision, 0.62)
    first.current_image = first.current_image.copy()
    app._sync_split_stage_preview()
    assert app.pending_split_entry_id is None, "Changed geometry must invalidate the old line"


@gui
def test_original_mode_shows_input_of_selected_stage(workspace):
    app = workspace
    entry = app.session.entries[0]
    app.lightweight_preview_var.set(False)
    app.select_processing_stage("lighting")
    app.preview_mode_var.set("Original")
    app._on_preview_mode_change()
    pump(app, lambda: app.page_preview_after_image is not None)
    before, _after = stage_preview_requests(app._page_stage_request(entry), "lighting")
    expected = process_document_page(entry.original_image, before).image
    assert_rendered_pixels(app.page_preview_before_image, expected)


@gui
def test_new_page_automation_respects_review_gate_and_opt_out(workspace, monkeypatch):
    app = workspace
    first, second = app.session.entries
    contour = np.array([[1, 1], [218, 1], [218, 158], [1, 158]], dtype=np.float32)
    for entry in (first, second):
        entry.detected_contour = contour
        entry.crop_state = "proposed"
    second.needs_review = True
    queued = {}
    monkeypatch.setattr(
        app, "_queue_stage_request", lambda entry, request: queued.update({entry.entry_id: request})
    )
    app._automate_new_entries([first, second])
    assert queued[first.entry_id].perspective_points is not None
    assert queued[second.entry_id].perspective_points is None
    assert queued[first.entry_id].orientation_method == "auto"
    queued.clear()
    app.automatic_processing_var.set(False)
    app._automate_new_entries([first])
    assert not queued


@gui
def test_lighting_editor_preparation_cannot_open_on_another_page(workspace, monkeypatch):
    app = workspace
    app.select_processing_stage("lighting")
    callbacks, shown = [], []
    monkeypatch.setattr(
        app, "_start_background_job", lambda name, worker, done: callbacks.append(done) or True
    )
    monkeypatch.setattr(app, "_show_lighting_region_editor", shown.append)
    app._open_lighting_region_editor()
    select_page(app, 1)
    callbacks[0](np.zeros((20, 20, 3), dtype=np.uint8))
    assert not shown


@pytest.mark.parametrize("source_change", ["unchanged", "path", "size", "mtime"])
def test_draft_recovery_requires_same_page_and_source_identity(tmp_path, source_change):
    source = tmp_path / "original.png"
    source.write_bytes(b"source pixels")
    entry = SimpleNamespace(entry_id="stable-page", original_path=source)
    host = DraftHarness(tmp_path, [entry])
    request = PageProcessingRequest(deskew_method="manual", deskew_angle_degrees=4)
    host._stage_drafts[entry.entry_id] = request
    host._save_stage_drafts()
    if source_change == "path":
        other = tmp_path / "replacement.png"
        other.write_bytes(source.read_bytes())
        entry.original_path = other
    elif source_change == "size":
        source.write_bytes(b"replacement of different size")
    elif source_change == "mtime":
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    recovered = DraftHarness(
        tmp_path, [entry, SimpleNamespace(entry_id="different-page", original_path=source)]
    )
    recovered._restore_stage_drafts()
    assert "different-page" not in recovered._stage_drafts
    if source_change == "unchanged":
        assert recovered._stage_drafts[entry.entry_id].deskew_angle_degrees == 4
        assert len(recovered.scheduled) == 1
    else:
        assert recovered._stage_drafts == {}
        assert not recovered.scheduled


@pytest.mark.parametrize("stale_outcome", ["success", "failure"])
def test_stale_worker_result_never_publishes_and_newest_draft_remains(
    tmp_path, monkeypatch, stale_outcome
):
    entry = SimpleNamespace(entry_id="page")
    host = DraftHarness(tmp_path, [entry])
    host._stage_drafts["page"] = PageProcessingRequest(deskew_angle_degrees=1)
    host._stage_draft_versions["page"] = 1
    snapshot = SimpleNamespace(entry_id="page", request=PageProcessingRequest())
    staged = SimpleNamespace(entry_id="page")
    cleaned, published, callbacks = [], [], []
    monkeypatch.setattr(
        host,
        "_snapshot_apply_pages",
        lambda targets: (SimpleNamespace(cleanup=lambda: cleaned.append(True)), [snapshot]),
        raising=False,
    )
    monkeypatch.setattr(
        host,
        "_commit_staged_apply",
        lambda snapshots, results: published.extend(results),
        raising=False,
    )
    monkeypatch.setattr(host, "_save_stage_drafts", lambda: None)

    def start(name, worker, done, on_error):
        callbacks.append((done, on_error))
        return True

    monkeypatch.setattr(host, "_start_background_job", start, raising=False)
    host._commit_stage_drafts()
    newest = PageProcessingRequest(deskew_angle_degrees=7)
    host._stage_drafts["page"] = newest
    host._stage_draft_versions["page"] = 2
    done, failed = callbacks.pop()
    if stale_outcome == "success":
        done([staged])
    else:
        failed()
    assert not host._stage_errors, "An obsolete failure must not block the newest draft"
    assert published == [], "An obsolete render must never replace stable pixels"
    assert host._stage_drafts["page"] is newest
    assert cleaned == [True]
    assert host.scheduled, "Newest draft must be retried after stale work finishes"
    host._commit_stage_drafts()
    callbacks.pop()[0]([staged])
    assert published == [staged]
    assert host._stage_drafts == {}
    assert cleaned == [True, True]


@gui
def test_failed_stage_changes_block_export_even_without_pending_work(workspace):
    app = workspace
    app._stage_errors[app.session.entries[0].entry_id] = "Recalculation failed"
    for scope in ("All pages", "Selected pages"):
        app.export_scope_var.set(scope)
        with pytest.raises(ValueError, match="pending or failed"):
            app._entries_for_export()


@gui
def test_failed_background_save_preserves_stable_page_and_can_retry(workspace, monkeypatch):
    app = workspace
    from uniscan.ui import app as app_module

    failures = []
    monkeypatch.setattr(
        app_module.messagebox, "showerror", lambda *args, **kw: failures.append(args)
    )
    entry = app.session.entries[0]
    pixels = entry.current_image.copy()
    original = entry.original_image.copy()
    committed = entry.committed_processing.recipe.to_payload()
    real_apply = app._stage_apply_pages

    def fail_apply(snapshots, **kwargs):
        raise RuntimeError("Injected stage rendering failure")

    monkeypatch.setattr(app, "_stage_apply_pages", fail_apply)
    app.stage_buttons["orientation"].invoke()
    from uniscan.ui.app import ORIENTATION_UI_METHODS

    app.orientation_method_var.set(next(k for k, v in ORIENTATION_UI_METHODS.items() if v == "90"))
    pump(
        app,
        lambda: (
            entry.entry_id in app._stage_errors
            and (app.job_thread is None or not app.job_thread.is_alive())
        ),
    )
    assert len(failures) == 1
    assert "Injected stage rendering failure" in failures[0][1]
    assert entry.entry_id in app._stage_drafts
    assert entry.committed_processing.recipe.to_payload() == committed
    np.testing.assert_array_equal(entry.current_image, pixels)
    np.testing.assert_array_equal(entry.original_image, original)
    assert "Needs attention" in app.stage_status_var.get()
    with pytest.raises(ValueError, match="pending or failed"):
        app._entries_for_export()
    saved = json.loads(app.autosave_path.with_name("stage_drafts.json").read_text(encoding="utf-8"))
    assert (
        ProcessingRecipe.from_payload(saved["pages"][entry.entry_id]["recipe"]).orientation_method
        == "90"
    )
    monkeypatch.setattr(app, "_stage_apply_pages", real_apply)
    app.apply_processing_button.invoke()
    pump(
        app,
        lambda: (
            not app._stage_drafts
            and not app._stage_errors
            and (app.job_thread is None or not app.job_thread.is_alive())
        ),
    )
    assert entry.committed_processing.recipe.orientation_method == "90"
    assert_rendered_pixels(
        entry.current_image,
        process_document_page(original, entry.committed_processing.recipe.to_request()).image,
    )
    np.testing.assert_array_equal(entry.original_image, original)
    assert app._entries_for_export() == app.session.entries


@pytest.mark.parametrize(
    "contents",
    [
        "{broken json",
        "[]",
        '{"schemaVersion": 999, "pages": {}}',
        '{"schemaVersion": 1, "pages": {"page": {"source": [], "recipe": {}}}}',
    ],
)
def test_invalid_recovery_file_does_not_break_startup_or_schedule_work(tmp_path, contents):
    source = tmp_path / "original.png"
    source.write_bytes(b"pixels")
    host = DraftHarness(tmp_path, [SimpleNamespace(entry_id="page", original_path=source)])
    host.autosave_path.with_name("stage_drafts.json").write_text(contents, encoding="utf-8")
    host._restore_stage_drafts()
    assert not host._stage_drafts
    assert not host.scheduled
