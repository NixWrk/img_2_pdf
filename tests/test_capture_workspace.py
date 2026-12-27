"""Exercise the replacement builder independently of the app and camera hardware."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tkinter as tk
from pathlib import Path
from types import ModuleType

import customtkinter as ctk
import pytest


@pytest.fixture
def workspace_module(monkeypatch):
    """Allow isolated development before the shared theme module is integrated."""
    if importlib.util.find_spec("uniscan.ui.design_system") is not None:
        return importlib.import_module("uniscan.ui.capture_workspace")

    theme = ModuleType("uniscan.ui.design_system")
    for name, colors in {
        "SURFACE": ("#f5f6f8", "#202227"),
        "PANEL": ("#ffffff", "#292b30"),
        "CANVAS": ("#f0f1f3", "#17191d"),
        "TEXT": ("#20242b", "#eef0f4"),
        "MUTED": ("#69717d", "#a4aab4"),
        "BORDER": ("#dce0e6", "#40444c"),
        "ACCENT": ("#2563eb", "#3b82f6"),
        "ACCENT_HOVER": ("#1d4ed8", "#2563eb"),
    }.items():
        setattr(theme, name, colors)
    theme.ui_font = lambda size=13, weight="normal": ctk.CTkFont(
        family="Segoe UI", size=size, weight=weight
    )
    monkeypatch.setitem(sys.modules, "uniscan.ui.design_system", theme)
    # Load under a private name so a temporary theme never contaminates app imports.
    path = Path(__file__).resolve().parents[1] / "src/uniscan/ui/capture_workspace.py"
    spec = importlib.util.spec_from_file_location("_capture_workspace_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def harness(workspace_module, quiet_tk):
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        pytest.skip("Native Tk construction needs Windows desktop or Xvfb")

    class Harness(workspace_module.CaptureWorkspaceMixin, ctk.CTk):
        def __init__(self):
            super().__init__()
            # Tk otherwise caps test geometry at the CI desktop's work area.
            self.maxsize(3000, 2000)
            self.geometry("1280x800")
            self.calls = []
            self.camera = None
            self.camera_resolution = (1920, 1080)
            self.camera_health_var = tk.StringVar(self, "Camera: Closed")
            self.camera_index_var = tk.IntVar(self, 0)
            self.camera_shots_var = tk.IntVar(self, 3)
            self.camera_delay_var = tk.DoubleVar(self, 1.5)
            self.page_count_var = tk.StringVar(self, "7 pages")
            self.status_var = tk.StringVar(self, "Restored 7 autosaved page(s).")
            self.live_edge_var = tk.BooleanVar(self, False)
            self.live_backend_var = tk.StringVar(self, "opencv_quad")
            self.live_status_var = tk.StringVar(self, "Detector: Idle")
            # Reserve space for the real app's toolbar, tabs and status footer.
            self.grid_rowconfigure(1, weight=1)
            self.grid_columnconfigure(0, weight=1)
            ctk.CTkFrame(self, height=110).grid(row=0, column=0, sticky="ew")
            self.tab = ctk.CTkFrame(self)
            self.tab.grid(row=1, column=0, sticky="nsew")
            ctk.CTkFrame(self, height=50).grid(row=2, column=0, sticky="ew")
            self._build_capture_tab(self.tab)

        def _refresh_camera_device_names(self):
            self.calls.append(("refresh_devices",))

        def _device_menu_values(self):
            # Match the app's index fallback when no system names are available.
            return [f"Camera {index}" for index in range(10)]

        def _device_menu_selection(self):
            return "Camera 0"

        def _resolution_menu_values(self):
            return ["1920x1080", "1280x720", "640x480"]

        def _resolution_menu_selection(self):
            return "1920x1080"

        def _on_camera_device_selected(self, value):
            self.calls.append(("device", value))

        def _apply_resolution_string(self, value):
            self.calls.append(("resolution", value))

        def _identify_cameras_async(self):
            self.calls.append(("identify",))

        def _detect_camera_modes_async(self):
            self.calls.append(("detect_modes",))

        def start_preview(self):
            self.calls.append(("preview",))

        def capture_one(self):
            self.calls.append(("one",))

        def capture_burst(self):
            self.calls.append(("burst", self.camera_shots_var.get(), self.camera_delay_var.get()))

        def go_to_review_tab(self):
            self.calls.append(("workspace",))

        def _on_live_edge_toggle(self):
            self.calls.append(("live_edges", self.live_edge_var.get()))

        def _on_live_backend_change(self, value):
            self.calls.append(("backend", value))

    app = Harness()
    try:
        app.update()
        yield app
    finally:
        # CTk schedules appearance/DPI/icon callbacks on the interpreter. Cancel
        # them before destroying this isolated root to avoid stale Tcl commands.
        for callback in app.tk.splitlist(app.tk.call("after", "info")):
            app.after_cancel(callback)
        app.destroy()


def _bounds(widget):
    return (
        widget.winfo_rootx(),
        widget.winfo_rooty(),
        widget.winfo_rootx() + widget.winfo_width(),
        widget.winfo_rooty() + widget.winfo_height(),
    )


def test_constructs_without_opening_camera_and_preserves_shared_vars(harness):
    app = harness
    assert app.calls == [("refresh_devices",)]
    assert app.camera is None
    assert app.camera_index_menu.get() == "Camera 0"
    assert app.camera_resolution_menu.get() == "1920x1080"
    assert app.camera_custom_resolution_var.get() == "1920x1080"
    assert app.shots_entry.get() == "3"
    assert float(app.delay_entry.get()) == 1.5
    assert app.live_edge_var.get() is False
    assert app.capture_recent_var.get() == "Latest capture: —"
    assert app.preview_label.cget("text") == "Waiting for a camera frame"
    assert str(app.capture_page_count_label.cget("textvariable")) == str(app.page_count_var)
    assert str(app.camera_health_label.cget("textvariable")) == str(app.camera_health_var)
    app.camera_health_var.set("Camera: Error")
    app.preview_label.configure(text="No camera frame", image=None)
    app.update()
    assert app.camera_health_var.get() == "Camera: Error"
    assert app.capture_one_button.cget("state") == "normal"
    assert app.camera_identify_button.cget("state") == "normal"


@pytest.mark.parametrize("appearance", ["Light", "Dark"])
def test_preview_dominates_and_essential_actions_fit_at_1280x800(harness, appearance):
    app = harness
    previous = ctk.get_appearance_mode()
    try:
        ctk.set_appearance_mode(appearance)
        app.update()
        preview = _bounds(app.capture_preview_area)
        host = _bounds(app.capture_controls_host)
        viewport = _bounds(app.capture_controls._parent_canvas)
        assert preview[2] < host[0]
        assert app.preview_label.winfo_width() > 2 * app.capture_controls_host.winfo_width()
        scaling = app.capture_controls_host._get_widget_scaling()
        logical_width = app.capture_controls_host.winfo_width() / scaling
        assert 290 <= logical_width <= 310
        assert app.preview_label.winfo_height() > 350 * scaling
        for widget in (
            app.camera_index_menu,
            app.camera_identify_button,
            app.camera_reconnect_button,
            app.camera_resolution_menu,
            app.capture_one_button,
            app.shots_entry,
            app.delay_entry,
            app.capture_burst_button,
            app.capture_workspace_button,
            app.capture_advanced.button,
        ):
            left, top, right, bottom = _bounds(widget)
            assert viewport[0] <= left < right <= viewport[2]
            assert viewport[1] <= top < bottom <= viewport[3]
    finally:
        ctk.set_appearance_mode(previous)


def test_disclosure_keeps_options_and_makes_advanced_controls_reachable(harness):
    app = harness
    disclosure = app.capture_advanced
    assert not disclosure.expanded
    assert not disclosure.content.winfo_manager()
    assert not app.camera_detect_modes_button.winfo_ismapped()
    disclosure.button.invoke()
    app.update()
    assert disclosure.expanded
    assert disclosure.content.winfo_manager() == "pack"
    assert app.capture_controls.winfo_height() > app.capture_controls._parent_canvas.winfo_height()
    app.camera_custom_resolution_var.set("1600x1200")
    app.live_edge_var.set(True)
    app.live_backend_var.set("cv_hybrid")
    app.capture_controls._parent_canvas.yview_moveto(1.0)
    app.update()
    viewport = _bounds(app.capture_controls._parent_canvas)
    backend = _bounds(app.live_backend_menu)
    assert viewport[0] <= backend[0] < backend[2] <= viewport[2]
    assert viewport[1] <= backend[1] < backend[3] <= viewport[3]
    for widget in (
        app.camera_custom_resolution_entry,
        app.camera_custom_resolution_button,
        app.live_edge_checkbox,
        app.live_backend_menu,
    ):
        bounds = _bounds(widget)
        assert viewport[0] <= bounds[0] < bounds[2] <= viewport[2]
    disclosure.button.invoke()
    app.update()
    assert not disclosure.expanded
    assert app.camera_custom_resolution_var.get() == "1600x1200"
    assert app.live_edge_var.get() is True
    assert app.live_backend_var.get() == "cv_hybrid"
    assert app.calls == [("refresh_devices",)]


def test_buttons_and_menus_use_existing_callbacks(harness):
    app = harness
    app.capture_one_button.invoke()
    app.camera_shots_var.set(5)
    app.camera_delay_var.set(2.25)
    app.capture_burst_button.invoke()
    app.capture_workspace_button.invoke()
    app.camera_identify_button.invoke()
    app.camera_reconnect_button.invoke()
    app.camera_detect_modes_button.invoke()
    app.camera_custom_resolution_var.set("2048x1536")
    app.camera_custom_resolution_button.invoke()
    app.camera_index_menu.cget("command")("Camera 2")
    app.camera_resolution_menu.cget("command")("1280x720")
    app.live_edge_checkbox.toggle()
    app.live_backend_menu.cget("command")("cv_hybrid")
    assert app.calls == [
        ("refresh_devices",),
        ("one",),
        ("burst", 5, 2.25),
        ("workspace",),
        ("identify",),
        ("preview",),
        ("detect_modes",),
        ("resolution", "2048x1536"),
        ("device", "Camera 2"),
        ("resolution", "1280x720"),
        ("live_edges", True),
        ("backend", "cv_hybrid"),
    ]


def test_recent_count_tracks_completed_captures_without_counting_imports(harness):
    app = harness
    app.status_var.set("Captured 1 page(s): detected 1. Session pages: 8")
    assert app.capture_recent_var.get() == "Latest capture: 1 page"
    app.status_var.set("Burst captured 3 page(s): detected 3. Session pages: 11")
    assert app.capture_recent_var.get() == "Latest capture: 3 pages"
    app.page_count_var.set("13 pages")
    for status in ("Imported 2 pages", "Shot 2/5", "Capture failed", "Ready"):
        app.status_var.set(status)
        assert app.capture_recent_var.get() == "Latest capture: 3 pages"
    assert app.page_count_var.get() == "13 pages"


def test_view_destruction_removes_status_trace_and_rebuild_preserves_custom_state(harness):
    app = harness
    assert len(app.status_var.trace_info()) == 1
    app.camera_custom_resolution_var.set("1600x900")
    app.capture_controls_host.destroy()
    app.capture_preview_area.destroy()
    assert not app.status_var.trace_info()
    app.status_var.set("Captured 2 page(s): detected 2.")
    app._build_capture_tab(app.tab)
    app.update()
    assert len(app.status_var.trace_info()) == 1
    assert app.camera_custom_resolution_var.get() == "1600x900"
    assert app.capture_recent_var.get() == "Latest capture: 2 pages"
