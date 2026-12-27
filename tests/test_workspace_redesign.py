"""Independent UX contracts for the redesigned desktop workspace.

Rows are a view of a document, not document indices. Duplicate names and distinct
pixels deliberately make wrong-page selection, preview, and edits observable.
All persistent state is disposable; no device discovery or real camera is used.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from uniscan.core.dewarp import DewarpModel
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.session import CaptureSession, CommittedPageProcessing, ProcessingRecipe
from uniscan.storage import PageStore


class FakeCamera:
    """The streaming/still API used by the real tab lifecycle, without hardware."""

    MAX_BURST_SHOTS = 20
    instances = []

    def __init__(self, index=0, resolution=(1920, 1080), **_kwargs):
        self.index = index
        self.resolution = resolution
        self.effective_resolution = resolution
        self.measured_fps = 30.0
        self.stream_error = None
        self.is_streaming = False
        self.open_calls = 0
        self.release_calls = 0
        self.frame = np.full((90, 120, 3), 155, dtype=np.uint8)
        self.instances.append(self)

    @staticmethod
    def get_available_device_indices(**_kwargs):
        return [0]

    def open(self):
        self.open_calls += 1

    def start_stream(self):
        self.is_streaming = True

    def release(self):
        self.release_calls += 1
        self.is_streaming = False

    def set_resolution(self, resolution):
        self.resolution = self.effective_resolution = resolution

    def latest_frame_info(self):
        return SimpleNamespace(frame=self.frame.copy(), seq=1, timestamp=time.monotonic())

    def latest_frame(self, **_kwargs):
        return self.frame.copy()

    def read_frame(self):
        return self.frame.copy()


def pump(app, predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        app.update()
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for the workspace contract")


@pytest.fixture
def desktop(monkeypatch, quiet_tk):
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("Desktop UX tests need a Windows desktop or Xvfb")
    from uniscan.ui import app as app_module

    # Short paths also avoid Windows' limit for page-store staging generations.
    with tempfile.TemporaryDirectory(prefix="us-ux-") as state_dir:
        state_path = Path(state_dir)
        session = CaptureSession(PageStore(state_path / "pages"))
        monkeypatch.setenv("UNISCAN_STATE_DIR", state_dir)
        monkeypatch.setattr(
            app_module, "default_autosave_path", lambda: state_path / "autosave.json"
        )
        monkeypatch.setattr(app_module, "load_or_create_session", lambda _path: (session, False))
        monkeypatch.setattr(CaptureSession, "save_manifest", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(app_module.UnifiedScanApp, "_save_stage_drafts", lambda self: None)
        monkeypatch.setattr(app_module.UnifiedScanApp, "_restore_stage_drafts", lambda self: None)
        monkeypatch.setattr(
            app_module.UnifiedScanApp, "_start_startup_diagnostics", lambda self: None
        )
        FakeCamera.instances = []
        monkeypatch.setattr(app_module, "CameraService", FakeCamera)
        monkeypatch.setattr(app_module, "list_camera_device_names", lambda: ["Test camera"])
        # The camera redesign may own these imports in its new mixin module.
        capture_module = sys.modules.get("uniscan.ui.capture_workspace")
        if capture_module is not None:
            for name, value in (
                ("CameraService", FakeCamera),
                ("list_camera_device_names", lambda: ["Test camera"]),
            ):
                if hasattr(capture_module, name):
                    monkeypatch.setattr(capture_module, name, value)
        monkeypatch.setattr(
            app_module,
            "estimate_textline_dewarp_model",
            lambda _image: (None, SimpleNamespace(reason="Neutral test geometry")),
        )
        errors = []
        monkeypatch.setattr(
            app_module.messagebox, "showerror", lambda *args, **kw: errors.append(args)
        )
        monkeypatch.setattr(
            app_module.messagebox, "showwarning", lambda *args, **kw: errors.append(args)
        )
        monkeypatch.setattr(
            app_module.messagebox, "showinfo", lambda *args, **kw: errors.append(args)
        )
        app = app_module.UnifiedScanApp()
        app.report_callback_exception = lambda *args: errors.append(args)
        # No camera mode probing or detector inference is needed for tab behavior.
        app._camera_modes_probed_index = int(app.camera_index_var.get())
        app.live_edge_var.set(False)
        app.lightweight_preview_var.set(False)
        app.geometry("1280x800")
        app.update()
        try:
            yield app
            assert not errors, f"Unexpected UI callbacks/dialogs: {errors}"
            assert not (state_path / "autosave.json").exists()
        finally:
            # Tk/CTk timers otherwise leak stale commands into the next root.
            for timer in app.tk.call("after", "info"):
                app.tk.call("after", "cancel", timer)
            app._on_close()
            pump(app, lambda: app._close_wait_job is None)


def seed_pages(app):
    entries = []
    for index in range(4):
        image = np.full((160, 220, 3), 210 - index * 35, dtype=np.uint8)
        image[20:140:20, 20:200] = 25 + index * 10
        entry = app.session.add_image(name="same-name.png", image=image)
        # These pages have already accepted their full-source boundary. New
        # imports with crop_state='none' legitimately all need crop review.
        entry.crop_state = "applied"
        request = PageProcessingRequest()
        result = process_document_page(image, request)
        entry.current_image = result.image
        entry.committed_processing = CommittedPageProcessing.from_result(
            request,
            result.diagnostics,
            result.image,
        )
        entries.append(entry)
    # Hidden pages before and between matching rows expose row/index confusion.
    entries[1].needs_review = entries[3].needs_review = True
    app.refresh_page_list(keep_index=1)
    app.update()
    return entries


def select_rows(app, *rows):
    app.page_listbox.selection_clear(0, "end")
    for row in rows:
        app.page_listbox.selection_set(row)
    app.on_page_select()
    app.update()


def selected_ids(app):
    return [app.session.entries[index].entry_id for index in app._selected_entry_indices()]


def assert_visible(app, entries):
    assert list(app._visible_page_ids) == [entry.entry_id for entry in entries]
    assert app.page_listbox.size() == len(entries)


def commit_manual_deskew(entry):
    request = replace(
        entry.committed_processing.recipe.to_request(),
        deskew_method="manual",
        deskew_angle_degrees=3.0,
    )
    result = process_document_page(entry.original_image, request)
    entry.current_image = result.image
    entry.committed_processing = CommittedPageProcessing.from_result(
        request,
        result.diagnostics,
        result.image,
    )


@pytest.mark.parametrize(
    "processing_request,expected",
    [
        pytest.param(None, False, id="unprocessed-source"),
        pytest.param(PageProcessingRequest(), False, id="plain-recipe"),
        pytest.param(PageProcessingRequest(dewarp_method="auto"), False, id="auto-without-model"),
        pytest.param(
            PageProcessingRequest(perspective_points=((0, 0), (9, 0), (9, 9), (0, 9))),
            True,
            id="persisted-boundaries",
        ),
        pytest.param(
            PageProcessingRequest(deskew_method="manual", deskew_angle_degrees=3),
            True,
            id="explicit-angle",
        ),
        pytest.param(
            PageProcessingRequest(shadow_protected_region=(0.1, 0.1, 0.3, 0.4)),
            True,
            id="protected-region",
        ),
        *[
            pytest.param(
                PageProcessingRequest(
                    dewarp_model=DewarpModel(
                        method="textline",
                        control_points=((0, 0), (0.5, 0.03), (1, 0)),
                        source=source,
                    )
                ),
                True,
                id=f"persisted-model-{source}",
            )
            for source in ("automatic", "user")
        ],
    ],
)
def test_custom_settings_predicate_describes_recipe_without_claiming_edit_origin(
    processing_request, expected
):
    from uniscan.ui.workspace_presentation import page_has_manual_edits

    entry = SimpleNamespace(
        committed_processing=(
            None
            if processing_request is None
            else SimpleNamespace(
                recipe=ProcessingRecipe.from_request(processing_request),
            )
        )
    )
    assert page_has_manual_edits(entry) is expected


def test_shell_preserves_explicit_workspace_camera_tabs(desktop):
    app = desktop
    assert app.tab_review_name == "Workspace"
    assert app.tab_camera_name == "Camera"
    assert app.tabs.get() == app.tab_review_name
    assert app.tabs.tab(app.tab_review_name) is app.pages_tab
    assert app.tabs.tab(app.tab_camera_name) is app.camera_tab
    assert app.toolbar_add_files_button.winfo_ismapped()
    assert app.toolbar_add_folder_button.winfo_ismapped()
    assert app.toolbar_paste_button.winfo_ismapped()
    assert FakeCamera.instances == [], "Opening Workspace must not acquire a camera"


def test_empty_state_tracks_document_emptiness_and_not_selection(desktop):
    app = desktop
    assert app.workspace_empty_state.winfo_ismapped()
    assert app.workspace_empty_files_button.winfo_ismapped()
    assert app.workspace_empty_camera_button.winfo_ismapped()
    assert app.toolbar_export_pdf_button.cget("state") == "disabled"
    seed_pages(app)
    assert not app.workspace_empty_state.winfo_ismapped()
    app.clear_page_selection()
    app.update()
    assert not app.workspace_empty_state.winfo_ismapped()
    app.session.clear()
    app.refresh_page_list()
    app.update()
    assert app.workspace_empty_state.winfo_ismapped()
    assert app.toolbar_export_pdf_button.cget("state") == "disabled"


def test_empty_state_file_action_dispatches_selected_sources(desktop, monkeypatch, tmp_path):
    from uniscan.ui import app as app_module

    sources = [tmp_path / "one.png", tmp_path / "two.pdf"]
    for source in sources:
        source.touch()
    imported = []
    monkeypatch.setattr(
        app_module.filedialog, "askopenfilenames", lambda **kw: tuple(map(str, sources))
    )
    monkeypatch.setattr(desktop, "_import_paths", lambda *, paths: imported.append(paths))
    desktop.workspace_empty_files_button.invoke()
    assert imported == [sources], "The empty-state action must actually invoke file import"


@pytest.mark.parametrize("entry_action", ["toolbar", "empty_state"])
def test_folder_action_dispatches_folder_import(desktop, monkeypatch, tmp_path, entry_action):
    from uniscan.ui import app as app_module

    imported = []
    sources = [tmp_path / "one.png", tmp_path / "two.pdf"]
    for source in sources:
        source.touch()
    monkeypatch.setattr(app_module.filedialog, "askdirectory", lambda **kw: str(tmp_path))
    monkeypatch.setattr(desktop, "_import_paths", lambda *, paths: imported.append(paths))
    if entry_action == "toolbar":
        button = desktop.toolbar_add_folder_button
    else:

        def descendants(parent):
            for child in parent.winfo_children():
                yield child
                yield from descendants(child)

        buttons = [
            widget
            for widget in descendants(desktop.workspace_empty_state)
            if isinstance(widget, type(desktop.workspace_empty_files_button))
            and "folder" in widget.cget("text").lower()
        ]
        assert len(buttons) == 1, "The empty document needs a working folder action"
        button = buttons[0]
        assert button.winfo_ismapped()
    button.invoke()
    assert imported == [sources]


def test_filter_maps_rows_to_document_indices_and_real_preview(desktop):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    assert app.page_filter_var.get() == "Needs review"
    assert_visible(app, [entries[1], entries[3]])
    select_rows(app, 1)
    assert list(app._selected_entry_indices()) == [3]
    assert app._single_selected_entry() == (3, entries[3])
    assert [entry.selected for entry in entries] == [False, False, False, True]
    pump(app, lambda: app.page_preview_after_image is not None)
    np.testing.assert_array_equal(app.page_preview_after_image, entries[3].current_image)
    app.stage_buttons["deskew"].invoke()
    assert app.active_stage == "deskew"
    assert app._single_selected_entry()[1] is entries[3]


def test_filter_changes_keep_matching_selection_by_identity(desktop):
    app = desktop
    entries = seed_pages(app)
    select_rows(app, 1, 3)
    app._set_page_filter("Needs review")
    assert selected_ids(app) == [entries[1].entry_id, entries[3].entry_id]
    app._set_page_filter("All pages")
    assert_visible(app, entries)
    assert selected_ids(app) == [entries[1].entry_id, entries[3].entry_id]


def test_filter_deselects_hidden_pages_and_select_all_only_selects_visible(desktop):
    app = desktop
    entries = seed_pages(app)
    select_rows(app, 0, 3)
    app._set_page_filter("Needs review")
    assert selected_ids(app) == [entries[3].entry_id]
    assert not entries[0].selected
    app.select_all_pages()
    assert selected_ids(app) == [entries[1].entry_id, entries[3].entry_id]
    assert app.session.selected_entries() == [entries[1], entries[3]]
    app.clear_page_selection()
    assert list(app._selected_entry_indices()) == []
    assert app.session.selected_entries() == []


def test_keep_index_remains_a_session_index_in_filtered_view(desktop):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    app.refresh_page_list(keep_index=3)
    assert selected_ids(app) == [entries[3].entry_id]
    assert tuple(app.page_listbox.curselection()) == (1,)
    app.refresh_page_list(keep_index=2)
    assert selected_ids(app) == [], "A hidden document index must not select an unrelated row"


@pytest.mark.parametrize("direction", ["up", "down"])
def test_filtered_reorder_moves_the_selected_document_page(desktop, direction):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    if direction == "up":
        select_rows(app, 1)
        app.move_selected_up()
        expected = [entries[0], entries[1], entries[3], entries[2]]
        moved = entries[3]
    else:
        select_rows(app, 0)
        app.move_selected_down()
        expected = [entries[0], entries[2], entries[1], entries[3]]
        moved = entries[1]
    assert [entry.entry_id for entry in app.session.entries] == [
        entry.entry_id for entry in expected
    ]
    assert_visible(app, [entries[1], entries[3]])
    assert selected_ids(app) == [moved.entry_id]
    assert app._single_selected_entry()[1] is moved


def test_filtered_delete_removes_only_selected_page_identity(desktop):
    app = desktop
    entries = seed_pages(app)
    original_pixels = {entry.entry_id: entry.original_image.copy() for entry in entries}
    app._set_page_filter("Needs review")
    select_rows(app, 1)
    app.delete_selected_pages()
    assert [entry.entry_id for entry in app.session.entries] == [
        entry.entry_id for entry in entries[:3]
    ]
    assert_visible(app, [entries[1]])
    for entry in app.session.entries:
        np.testing.assert_array_equal(entry.original_image, original_pixels[entry.entry_id])


def test_filtered_refresh_reorders_selection_and_removes_stale_ids(desktop):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    select_rows(app, 1)
    assert app.session.move(entries[3].entry_id, -3)
    app.refresh_page_list(keep_entry_ids=[entries[3].entry_id])
    assert_visible(app, [entries[3], entries[1]])
    assert selected_ids(app) == [entries[3].entry_id]
    assert list(app._selected_entry_indices()) == [0]
    assert app.session.remove_entry(entries[3].entry_id)
    app.refresh_page_list(keep_entry_ids=[entries[3].entry_id])
    assert_visible(app, [entries[1]])
    assert selected_ids(app) == []
    assert app._single_selected_entry() == (None, None)


def row_bounds(app, row):
    app.update()
    bounds = app.page_listbox.bbox(row)
    assert bounds is not None
    return bounds


def test_filtered_drag_uses_page_id_for_both_source_and_drop_target(desktop):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    select_rows(app, 1)
    _x, y, _width, height = row_bounds(app, 1)
    source_y = y + height // 2
    assert app._visible_page_ids[app._page_index_at_y(source_y)] == entries[3].entry_id
    app._on_page_drag_start(SimpleNamespace(y=source_y))
    assert app.page_drag_state["entry_ids"] == (entries[3].entry_id,)
    _x, y, _width, height = row_bounds(app, 0)
    target_y = y + 1
    row, place_after = app._page_drop_position(target_y)
    assert app._visible_page_ids[row] == entries[1].entry_id
    assert not place_after
    assert app._on_page_drag_motion(SimpleNamespace(y=target_y)) == "break"
    assert app._on_page_drag_end(SimpleNamespace(y=target_y)) == "break"
    assert [entry.entry_id for entry in app.session.entries] == [
        entries[index].entry_id for index in (0, 3, 1, 2)
    ]
    assert_visible(app, [entries[3], entries[1]])
    assert selected_ids(app) == [entries[3].entry_id]
    assert app.page_drag_state is None
    assert app.page_listbox.cget("cursor") == ""


def test_filtered_context_menu_selects_and_moves_the_clicked_page(desktop, monkeypatch):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    select_rows(app, 0)
    _x, y, _width, height = row_bounds(app, 1)
    calls = []
    monkeypatch.setattr(app.page_context_menu, "tk_popup", lambda x, y: calls.append((x, y)))
    monkeypatch.setattr(app.page_context_menu, "grab_release", lambda: calls.append("released"))
    assert (
        app._show_page_context_menu(SimpleNamespace(y=y + height // 2, x_root=10, y_root=20))
        == "break"
    )
    assert calls == [(10, 20), "released"]
    assert selected_ids(app) == [entries[3].entry_id]
    assert app._single_selected_entry()[1] is entries[3]
    app.page_context_menu.invoke(0)  # Existing Move up action.
    assert [entry.entry_id for entry in app.session.entries] == [
        entries[index].entry_id for index in (0, 1, 3, 2)
    ]
    assert selected_ids(app) == [entries[3].entry_id]


def test_review_membership_changes_never_retarget_the_selected_row(desktop):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    select_rows(app, 0)
    entries[1].needs_review = False
    entries[2].needs_review = True
    app.refresh_page_list(keep_entry_ids=[entries[1].entry_id])
    assert_visible(app, [entries[2], entries[3]])
    assert selected_ids(app) == []
    assert not any(entry.selected for entry in entries)
    assert not app.workspace_empty_state.winfo_ismapped()


def test_custom_settings_filter_updates_from_durable_edits_across_reorder(desktop):
    app = desktop
    entries = seed_pages(app)
    commit_manual_deskew(entries[3])
    app._set_page_filter("Custom settings")
    assert app.page_filter_var.get() == "Custom settings"
    assert_visible(app, [entries[3]])
    select_rows(app, 0)
    assert list(app._selected_entry_indices()) == [3]
    assert app.manual_deskew_angle_var.get() == pytest.approx(3.0)
    commit_manual_deskew(entries[1])
    assert app.session.move(entries[3].entry_id, -3)
    app.refresh_page_list(keep_entry_ids=[entries[3].entry_id])
    assert_visible(app, [entries[3], entries[1]])
    assert selected_ids(app) == [entries[3].entry_id]
    assert list(app._selected_entry_indices()) == [0]


def test_no_filter_matches_is_not_an_empty_document(desktop):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Custom settings")
    app.update()
    assert_visible(app, [])
    assert list(app._selected_entry_indices()) == []
    assert not any(entry.selected for entry in entries)
    assert not app.workspace_empty_state.winfo_ismapped()
    assert app.toolbar_export_pdf_button.cget("state") == "normal"
    app._set_page_filter("All pages")
    assert_visible(app, entries)


def test_stage_advanced_disclosure_follows_stage_without_creating_edits(desktop):
    app = desktop
    entries = seed_pages(app)
    before = [entry.committed_processing.recipe.to_payload() for entry in entries]
    app.stage_buttons["deskew"].invoke()
    app.update()
    assert not app.stage_advanced_open
    assert not any(frame.winfo_ismapped() for frame in app.stage_advanced_frames.values())
    assert not app.stage_advanced_common.winfo_ismapped()
    app.stage_advanced_toggle.invoke()
    app.update()
    assert app.stage_advanced_open
    assert app.stage_advanced_frames["deskew"].winfo_ismapped()
    assert app.stage_advanced_common.winfo_ismapped()
    app.stage_buttons["lighting"].invoke()
    app.update()
    assert app.stage_advanced_frames["lighting"].winfo_ismapped()
    assert not app.stage_advanced_frames["deskew"].winfo_ismapped()
    assert all(
        not frame.winfo_ismapped()
        for stage, frame in app.stage_advanced_frames.items()
        if stage != "lighting"
    )
    app.stage_advanced_toggle.invoke()
    app.update()
    assert not any(frame.winfo_ismapped() for frame in app.stage_advanced_frames.values())
    assert not app.stage_advanced_common.winfo_ismapped()
    assert not app._stage_drafts
    assert [entry.committed_processing.recipe.to_payload() for entry in entries] == before


def test_retry_and_discard_are_contextual_to_failed_selected_page(desktop):
    app = desktop
    entries = seed_pages(app)
    app.stage_buttons["deskew"].invoke()
    app.update()
    assert not app.apply_processing_button.winfo_ismapped()
    assert not app.stage_discard_button.winfo_ismapped()
    app._stage_errors[entries[1].entry_id] = "Test recalculation failure"
    app._refresh_stage_status()
    app.update()
    assert app.apply_processing_button.winfo_ismapped()
    assert app.stage_discard_button.winfo_ismapped()
    assert "Test recalculation failure" in app.stage_status_var.get()
    select_rows(app, 3)
    assert not app.apply_processing_button.winfo_ismapped()
    assert not app.stage_discard_button.winfo_ismapped()
    assert "Test recalculation failure" not in app.stage_status_var.get()


@pytest.mark.parametrize("intent,expected_method", [("Automatic", "hybrid"), ("Disable", "none")])
def test_stage_intent_changes_only_filtered_page_and_current_stage(
    desktop, monkeypatch, intent, expected_method
):
    app = desktop
    entries = seed_pages(app)
    commit_manual_deskew(entries[3])
    app._set_page_filter("Needs review")
    select_rows(app, 1)
    app.stage_buttons["deskew"].invoke()
    before = entries[3].committed_processing.recipe.to_request()
    queued = []
    monkeypatch.setattr(
        app, "_queue_stage_request", lambda entry, request: queued.append((entry, request))
    )
    button = next(
        widget
        for widget in app.stage_mode_actions.winfo_children()
        if widget.cget("text") == intent
    )
    button.invoke()
    assert len(queued) == 1
    entry, processing_request = queued[0]
    assert entry is entries[3]
    assert processing_request.deskew_method == expected_method
    assert processing_request.deskew_angle_degrees is None
    assert ProcessingRecipe.from_request(processing_request) == ProcessingRecipe.from_request(
        replace(before, deskew_method=expected_method, deskew_angle_degrees=None),
    )


@pytest.mark.parametrize("entry_action", ["toolbar", "empty_state", "tabs_api"])
def test_camera_workspace_round_trip_releases_fake_camera_and_keeps_selection(
    desktop, entry_action
):
    app = desktop
    if entry_action != "empty_state":
        entries = seed_pages(app)
        select_rows(app, 3)
        before_ids = [entry.entry_id for entry in entries]
    else:
        before_ids = []
    before_selection = tuple(app.page_listbox.curselection())
    before_stage = app.active_stage
    if entry_action == "toolbar":
        app.toolbar_camera_button.invoke()
    elif entry_action == "empty_state":
        app.workspace_empty_camera_button.invoke()
    else:
        app.tabs.set(app.tab_camera_name)
        app._sync_camera_to_active_tab()
    pump(app, lambda: app.camera is not None and app.preview_job is not None)
    camera = app.camera
    assert isinstance(camera, FakeCamera)
    assert camera.open_calls == 1
    assert camera.is_streaming
    assert app.tabs.get() == app.tab_camera_name
    app.go_to_review_tab()
    app.update()
    assert app.tabs.get() == app.tab_review_name
    assert app.camera is None
    assert app.preview_job is None
    assert camera.release_calls >= 1
    assert not camera.is_streaming
    assert [entry.entry_id for entry in app.session.entries] == before_ids
    assert tuple(app.page_listbox.curselection()) == before_selection
    assert app.active_stage == before_stage


def open_geometry_editor(app, editor):
    if editor == "corners":
        app.open_manual_corners_editor()
        pump(
            app,
            lambda: (
                app.corner_resize_job is None
                and app.corner_source_canvas.bbox("source-image") is not None
            ),
        )
        return app.corner_editor_state, app.corner_source_canvas
    else:
        app.open_dewarp_points_editor()
        pump(
            app,
            lambda: (
                app.dewarp_resize_job is None
                and app.dewarp_source_canvas.bbox("dewarp-source") is not None
            ),
        )
        return app.dewarp_editor_state, app.dewarp_source_canvas


@pytest.mark.parametrize("stage,editor", [("boundary", "corners"), ("dewarp", "waves")])
def test_geometry_stage_navigation_keeps_filtered_page_identity(desktop, stage, editor):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    select_rows(app, 1)
    app.stage_buttons[stage].invoke()
    before_recipes = [entry.committed_processing.recipe.to_payload() for entry in entries]
    state, _canvas = open_geometry_editor(app, editor)
    if editor == "corners":
        assert state["source_entry_id"] == entries[3].entry_id
        np.testing.assert_array_equal(state["source_image"], entries[3].original_image)
    app.update()
    assert app.inline_editor_host.winfo_ismapped()
    assert app.page_listbox.winfo_ismapped(), "Pages must remain navigable while editing geometry"
    assert not app.workspace_empty_state.winfo_ismapped()
    app.stage_buttons["cleanup"].invoke()
    app.update()
    assert app.active_stage == "cleanup"
    assert app.inline_editor_close_callback is None
    assert not app.inline_editor_host.winfo_ismapped()
    assert app.workspace_preview_frame.winfo_ismapped()
    assert app.workspace_processing_frame.winfo_ismapped()
    assert app._single_selected_entry()[1] is entries[3]
    assert [entry.committed_processing.recipe.to_payload() for entry in entries] == before_recipes


@pytest.mark.parametrize("stage,editor", [("boundary", "corners"), ("dewarp", "waves")])
def test_leaving_dirty_geometry_saves_old_identity_and_selects_clicked_filtered_page(
    desktop, stage, editor
):
    app = desktop
    entries = seed_pages(app)
    app._set_page_filter("Needs review")
    select_rows(app, 1)
    app.stage_buttons[stage].invoke()
    # This test isolates editor publication from debounced slider autosaving.
    app._stage_ready = False
    before_recipes = [entry.committed_processing.recipe.to_payload() for entry in entries]
    before_sources = [entry.original_image.copy() for entry in entries]
    state, canvas = open_geometry_editor(app, editor)
    if editor == "corners":
        point = state["points"][0]
        x = int(point[0] / state["scale_x"] + state["offset_x"])
        y = int(point[1] / state["scale_y"] + state["offset_y"])
    else:
        curve = state["curves"][1]
        point = curve["points"][len(curve["points"]) // 2]
        x = int(state["offset_x"] + point[0] * state["display_width"])
        y = int(state["offset_y"] + (curve["anchor"] + point[1]) * state["display_height"])
    canvas.event_generate("<ButtonPress-1>", x=x, y=y)
    app.update()
    canvas.event_generate("<B1-Motion>", x=x + 8, y=y + 6, state=0x0100)
    app.update()
    canvas.event_generate("<ButtonRelease-1>", x=x + 8, y=y + 6)
    app.update()
    select_rows(app, 0)
    assert app.inline_editor_close_callback is None
    assert not app.inline_editor_host.winfo_ismapped()
    assert app._single_selected_entry()[1] is entries[1]
    assert selected_ids(app) == [entries[1].entry_id]
    assert entries[3].committed_processing.recipe.to_payload() != before_recipes[3]
    assert [
        entry.committed_processing.recipe.to_payload() for entry in entries[:3]
    ] == before_recipes[:3]
    for entry, original in zip(entries, before_sources):
        np.testing.assert_array_equal(entry.original_image, original)
    expected = process_document_page(
        before_sources[3],
        entries[3].committed_processing.recipe.to_request(),
    ).image
    np.testing.assert_array_equal(entries[3].current_image, expected)
