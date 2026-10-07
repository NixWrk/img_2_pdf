"""Camera workspace presentation; capture and device lifecycle stay with the app.

Place ``CaptureWorkspaceMixin`` before the app's Tk base and remove the app's
local ``_build_capture_tab`` override when integrating this builder.
"""

from __future__ import annotations

import re
import tkinter as tk

import customtkinter as ctk

from uniscan.io.camera_service import MAX_BURST_SHOTS
from uniscan.ui.design_system import (
    ACCENT,
    ACCENT_HOVER,
    BORDER,
    CANVAS,
    MUTED,
    PANEL,
    SURFACE,
    TEXT,
    ui_font,
)
from uniscan.ui.live_detect import LIVE_BACKEND_CHOICES


class _CaptureDisclosure(ctk.CTkFrame):
    """An eagerly built section that hides controls without resetting their state."""

    def __init__(self, master, title: str) -> None:
        super().__init__(master, fg_color="transparent", corner_radius=0)
        self.title = title
        self.expanded = False
        self.button = ctk.CTkButton(
            self,
            text=f"{title}  +",
            anchor="w",
            height=32,
            fg_color="transparent",
            hover_color=SURFACE,
            text_color=TEXT,
            font=ui_font(size=13),
            command=self.toggle,
        )
        self.button.pack(fill="x")
        self.content = ctk.CTkFrame(self, fg_color="transparent", corner_radius=0)

    def toggle(self) -> None:
        self.set_expanded(not self.expanded)

    def set_expanded(self, expanded: bool) -> None:
        self.expanded = expanded
        self.button.configure(text=f"{self.title}  {'−' if expanded else '+'}")
        if expanded:
            self.content.pack(fill="x", pady=(8, 0))
        else:
            self.content.pack_forget()


class CaptureWorkspaceMixin:
    """Build the native capture tab using the app's existing variables/callbacks."""

    def _build_capture_tab(self, tab: ctk.CTkFrame) -> None:
        tab.configure(fg_color=SURFACE)
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_columnconfigure(1, weight=0, minsize=300)
        tab.grid_rowconfigure(0, weight=1)

        self.capture_preview_area = preview = ctk.CTkFrame(
            tab, fg_color=CANVAS, corner_radius=8, border_width=1, border_color=BORDER
        )
        preview.grid(row=0, column=0, sticky="nsew", padx=(8, 6), pady=8)
        preview.grid_columnconfigure(0, weight=1)
        preview.grid_rowconfigure(2, weight=1)
        ctk.CTkLabel(
            preview,
            text="Camera preview",
            anchor="w",
            text_color=TEXT,
            font=ui_font(size=15, weight="bold"),
        ).grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 0))
        self.camera_health_label = ctk.CTkLabel(
            preview,
            textvariable=self.camera_health_var,
            anchor="w",
            justify="left",
            width=1,
            wraplength=640,
            text_color=MUTED,
            font=ui_font(size=12),
        )
        self.camera_health_label.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 4))
        self.preview_label = ctk.CTkLabel(
            preview,
            text="Waiting for a camera frame",
            anchor="center",
            width=1,
            text_color=MUTED,
            font=ui_font(size=15),
        )
        self.preview_label.grid(row=2, column=0, sticky="nsew", padx=12, pady=8)
        ctk.CTkLabel(
            preview,
            text="Keep the whole page in view. If no frame appears, select a device, "
            "find cameras or reconnect.",
            anchor="w",
            justify="left",
            width=1,
            wraplength=680,
            text_color=MUTED,
            font=ui_font(size=12),
        ).grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 12))

        # Constrain the scroll viewport, not its children: long menus and expanded
        # advanced controls must never steal width from the live preview.
        self.capture_controls_host = host = ctk.CTkFrame(
            tab, width=300, fg_color=PANEL, corner_radius=8
        )
        host.grid(row=0, column=1, sticky="ns", padx=(6, 8), pady=8)
        host.grid_propagate(False)
        host.grid_columnconfigure(0, weight=1)
        host.grid_rowconfigure(0, weight=1)
        self.capture_controls = controls = ctk.CTkScrollableFrame(
            host,
            width=276,
            fg_color=PANEL,
            corner_radius=0,
            scrollbar_button_color=BORDER,
            scrollbar_button_hover_color=MUTED,
        )
        controls.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        def label(parent, text: str, *, muted: bool = False, **kwargs):
            return ctk.CTkLabel(
                parent,
                text=text,
                anchor="w",
                justify="left",
                height=22,
                text_color=MUTED if muted else TEXT,
                font=ui_font(size=13),
                **kwargs,
            )

        def button(parent, text: str, command, *, primary: bool = False, **kwargs):
            return ctk.CTkButton(
                parent,
                text=text,
                command=command,
                height=32,
                font=ui_font(size=13),
                fg_color=ACCENT if primary else "transparent",
                hover_color=ACCENT_HOVER if primary else SURFACE,
                text_color=("#ffffff", "#ffffff") if primary else TEXT,
                border_width=0 if primary else 1,
                border_color=BORDER,
                **kwargs,
            )

        def menu(parent, **kwargs):
            return ctk.CTkOptionMenu(
                parent,
                height=32,
                width=1,
                fg_color=SURFACE,
                text_color=TEXT,
                button_color=BORDER,
                button_hover_color=MUTED,
                dropdown_fg_color=PANEL,
                dropdown_text_color=TEXT,
                dropdown_hover_color=SURFACE,
                font=ui_font(size=13),
                dropdown_font=ui_font(size=13),
                dynamic_resizing=False,
                **kwargs,
            )

        ctk.CTkLabel(
            controls,
            text="Capture",
            anchor="w",
            text_color=TEXT,
            font=ui_font(size=18, weight="bold"),
        ).pack(fill="x", padx=12, pady=(6, 8))
        label(controls, "Device").pack(fill="x", padx=12)
        self._refresh_camera_device_names()
        self.camera_index_menu = menu(
            controls, values=self._device_menu_values(), command=self._on_camera_device_selected
        )
        self.camera_index_menu.set(self._device_menu_selection())
        self.camera_index_menu.pack(fill="x", padx=12, pady=(0, 6))
        device_actions = ctk.CTkFrame(controls, fg_color="transparent")
        device_actions.pack(fill="x", padx=12, pady=(0, 8))
        device_actions.grid_columnconfigure((0, 1), weight=1, uniform="device-actions")
        self.camera_identify_button = button(
            device_actions, "Find cameras", self._identify_cameras_async, width=1
        )
        self.camera_identify_button.grid(row=0, column=0, sticky="ew", padx=(0, 3))
        self.camera_reconnect_button = button(
            device_actions, "Reconnect", self.start_preview, width=1
        )
        self.camera_reconnect_button.grid(row=0, column=1, sticky="ew", padx=(3, 0))
        label(controls, "Capture resolution").pack(fill="x", padx=12)
        self.camera_resolution_menu = menu(
            controls, values=self._resolution_menu_values(), command=self._apply_resolution_string
        )
        self.camera_resolution_menu.set(self._resolution_menu_selection())
        self.camera_resolution_menu.pack(fill="x", padx=12, pady=(0, 12))

        self.capture_one_button = button(controls, "Capture Page", self.capture_one, primary=True)
        self.capture_one_button.configure(height=42, font=ui_font(size=14, weight="bold"))
        self.capture_one_button.pack(fill="x", padx=12, pady=(0, 8))
        label(controls, "Series capture").pack(fill="x", padx=12)
        series = ctk.CTkFrame(controls, fg_color="transparent")
        series.pack(fill="x", padx=12, pady=(0, 8))
        series.grid_columnconfigure((0, 1), weight=1, uniform="series-options")
        label(series, f"Shots (1–{MAX_BURST_SHOTS})").grid(row=0, column=0, sticky="w", padx=(0, 6))
        label(series, "Delay (sec)").grid(row=0, column=1, sticky="w", padx=(6, 0))
        self.shots_entry = ctk.CTkEntry(
            series,
            textvariable=self.camera_shots_var,
            width=1,
            height=32,
            fg_color=SURFACE,
            text_color=TEXT,
            border_color=BORDER,
            font=ui_font(),
        )
        self.shots_entry.grid(row=1, column=0, sticky="ew", padx=(0, 6))
        self.delay_entry = ctk.CTkEntry(
            series,
            textvariable=self.camera_delay_var,
            width=1,
            height=32,
            fg_color=SURFACE,
            text_color=TEXT,
            border_color=BORDER,
            font=ui_font(),
        )
        self.delay_entry.grid(row=1, column=1, sticky="ew", padx=(6, 0))
        self.capture_burst_button = button(controls, "Capture Burst", self.capture_burst)
        self.capture_burst_button.configure(height=38)
        self.capture_burst_button.pack(fill="x", padx=12, pady=(0, 4))
        label(controls, "Set the next page between shots.", muted=True, wraplength=248).pack(
            fill="x", padx=12, pady=(0, 8)
        )

        ctk.CTkFrame(controls, height=1, fg_color=BORDER, corner_radius=0).pack(
            fill="x", padx=12, pady=(0, 8)
        )
        label(controls, "Pages in Workspace", muted=True).pack(fill="x", padx=12)
        self.capture_page_count_label = ctk.CTkLabel(
            controls,
            textvariable=self.page_count_var,
            anchor="w",
            text_color=TEXT,
            font=ui_font(size=15, weight="bold"),
        )
        self.capture_page_count_label.pack(fill="x", padx=12)
        self.capture_recent_var = tk.StringVar(master=tab, value="Latest capture: —")
        self.capture_recent_label = ctk.CTkLabel(
            controls,
            textvariable=self.capture_recent_var,
            anchor="w",
            height=22,
            text_color=MUTED,
            font=ui_font(size=12),
        )
        self.capture_recent_label.pack(fill="x", padx=12, pady=(0, 4))
        self._bind_capture_summary(controls)
        self.capture_workspace_button = button(controls, "Open Workspace", self.go_to_review_tab)
        self.capture_workspace_button.pack(fill="x", padx=12, pady=(0, 4))
        label(
            controls,
            "Captured pages appear in Workspace.\nReview processing there.",
            muted=True,
            wraplength=248,
        ).pack(fill="x", padx=12, pady=(0, 8))

        self.capture_advanced = advanced = _CaptureDisclosure(controls, "Advanced camera")
        advanced.pack(fill="x", padx=12, pady=(0, 8))
        content = advanced.content
        self.camera_detect_modes_button = button(
            content, "Detect capture modes", self._detect_camera_modes_async
        )
        self.camera_detect_modes_button.pack(fill="x", pady=(0, 8))
        label(content, "Custom resolution (width x height)").pack(fill="x")
        custom = ctk.CTkFrame(content, fg_color="transparent")
        custom.pack(fill="x", pady=(0, 12))
        custom.grid_columnconfigure(0, weight=1)
        # Reuse a restored/custom variable if integration already supplied it.
        if self.__dict__.get("camera_custom_resolution_var") is None:
            self.camera_custom_resolution_var = tk.StringVar(
                master=tab, value=f"{self.camera_resolution[0]}x{self.camera_resolution[1]}"
            )
        self.camera_custom_resolution_entry = ctk.CTkEntry(
            custom,
            textvariable=self.camera_custom_resolution_var,
            width=1,
            height=32,
            fg_color=SURFACE,
            text_color=TEXT,
            border_color=BORDER,
            font=ui_font(),
        )
        self.camera_custom_resolution_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        self.camera_custom_resolution_button = button(
            custom,
            "Set custom",
            lambda: self._apply_resolution_string(self.camera_custom_resolution_var.get()),
            width=96,
        )
        self.camera_custom_resolution_button.grid(row=0, column=1, sticky="ew")
        label(content, "Live edges (experimental)").pack(fill="x", pady=(0, 4))
        self.live_edge_checkbox = ctk.CTkCheckBox(
            content,
            text="Show document boundaries",
            variable=self.live_edge_var,
            command=self._on_live_edge_toggle,
            text_color=TEXT,
            font=ui_font(size=12),
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            border_color=BORDER,
        )
        self.live_edge_checkbox.pack(fill="x", pady=(0, 8))
        label(content, "Detection backend").pack(fill="x")
        self.live_backend_menu = menu(
            content,
            values=list(LIVE_BACKEND_CHOICES),
            variable=self.live_backend_var,
            command=self._on_live_backend_change,
        )
        self.live_backend_menu.pack(fill="x", pady=(0, 4))
        ctk.CTkLabel(
            content,
            textvariable=self.live_status_var,
            anchor="w",
            justify="left",
            wraplength=248,
            text_color=MUTED,
            font=ui_font(size=12),
        ).pack(fill="x", pady=(0, 8))

    def _bind_capture_summary(self, owner: ctk.CTkFrame) -> None:
        """Observe actual completion messages, without counting imports as captures.

        The shared page count includes imports/restored pages. The last completed
        capture is a separate display-only value; errors/progress never replace it.
        Tie the trace to the view lifetime so rebuilding the tab cannot leak it.
        """
        status = self.__dict__.get("status_var")
        if status is None:
            return
        summary = self.capture_recent_var

        def update_summary(*_args) -> None:
            match = re.match(r"^(?:Captured|Burst captured) (\d+) page\(s\):", status.get())
            if match:
                count = int(match.group(1))
                summary.set(f"Latest capture: {count} {'page' if count == 1 else 'pages'}")

        update_summary()
        trace = status.trace_add("write", update_summary)

        def remove_trace(event) -> None:
            if event.widget is owner:
                status.trace_remove("write", trace)

        owner.bind("<Destroy>", remove_trace, add="+")
