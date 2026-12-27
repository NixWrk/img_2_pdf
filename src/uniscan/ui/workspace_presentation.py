"""Document shell, acquisition empty state and identity-safe review navigation."""

from __future__ import annotations

import tkinter as tk

import customtkinter as ctk
from uniscan.application.document_workspace import DocumentWorkspace, has_custom_settings

from uniscan.ui.design_system import (
    ACCENT,
    ACCENT_HOVER,
    BORDER,
    CANVAS,
    MUTED,
    PANEL,
    SURFACE,
    TEXT,
    theme_color,
    ui_font,
)

PAGE_FILTERS = ("All pages", "Needs review", "Custom settings")


def page_has_manual_edits(entry) -> bool:
    """Identify explicit geometric/region settings, without claiming who created them."""
    return has_custom_settings(entry)


class WorkspacePresentationMixin:
    def _build_ui(self):
        self.configure(fg_color=SURFACE)
        self.page_filter_var = tk.StringVar(value=PAGE_FILTERS[0])
        self.document_workspace = DocumentWorkspace(self.session)
        self._visible_page_ids = []
        self.workspace_selection_var = tk.StringVar(value="No page selected")
        self.workspace_scope_var = tk.StringVar(value="Changes affect the current page")
        container = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=0)
        container.pack(fill="both", expand=True, padx=12, pady=8)

        header = ctk.CTkFrame(container, fg_color="transparent")
        header.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(header, text="UniScan", font=ui_font(20, "bold"), text_color=TEXT).pack(
            side="left", padx=(4, 16)
        )
        ctk.CTkLabel(
            header, textvariable=self.page_count_var, text_color=MUTED, font=ui_font()
        ).pack(side="left")
        self.theme_selector = ctk.CTkOptionMenu(
            header,
            values=["System", "Light", "Dark"],
            width=100,
            height=32,
            fg_color=PANEL,
            text_color=TEXT,
            button_color=PANEL,
            command=self._change_workspace_theme,
        )
        self.theme_selector.set("System")
        self.theme_selector.pack(side="right", padx=4)

        toolbar = ctk.CTkFrame(container, fg_color=PANEL, corner_radius=8)
        toolbar.pack(fill="x", pady=(0, 4))

        def action(name, text, command, width, *, primary=False, right=False):
            button = ctk.CTkButton(
                toolbar,
                text=text,
                command=command,
                width=width,
                height=40,
                corner_radius=6,
                font=ui_font(),
                fg_color=ACCENT if primary else "transparent",
                hover_color=ACCENT_HOVER if primary else SURFACE,
                text_color="white" if primary else TEXT,
            )
            button.pack(side="right" if right else "left", padx=3, pady=6)
            setattr(self, name, button)
            return button

        action("toolbar_add_files_button", "+ Add files", self.quick_add_files, 110)
        action("toolbar_add_folder_button", "Add folder", self.quick_add_folder, 98)
        action("toolbar_paste_button", "Paste", self.import_from_clipboard, 68)
        action("toolbar_camera_button", "Camera", self.go_to_camera_tab, 80)
        action(
            "toolbar_import_options_button",
            "Import options...",
            self.open_import_options_dialog,
            115,
        )
        action(
            "toolbar_export_pdf_button",
            "Export PDF",
            self.quick_export_pdf,
            118,
            primary=True,
            right=True,
        )
        action(
            "toolbar_export_options_button",
            "Export options...",
            self.open_export_dialog,
            126,
            right=True,
        )

        self.status_frame = ctk.CTkFrame(container, fg_color="transparent")
        self.status_frame.pack(side="bottom", fill="x", pady=(4, 0))
        ctk.CTkLabel(
            self.status_frame,
            textvariable=self.status_var,
            anchor="w",
            text_color=MUTED,
            font=ui_font(12),
        ).pack(side="left", fill="x", expand=True, padx=4)
        self.cancel_task_button = ctk.CTkButton(
            self.status_frame,
            text="Cancel task",
            width=100,
            height=32,
            fg_color="transparent",
            hover_color=PANEL,
            text_color=TEXT,
            state="disabled",
            command=self.cancel_current_job,
        )
        self.cancel_task_button.pack(side="right", padx=4)
        self.tabs = ctk.CTkTabview(
            container,
            fg_color=SURFACE,
            corner_radius=0,
            segmented_button_fg_color=PANEL,
            segmented_button_selected_color=ACCENT,
            segmented_button_selected_hover_color=ACCENT_HOVER,
            segmented_button_unselected_color=PANEL,
            segmented_button_unselected_hover_color=SURFACE,
            command=self._sync_camera_to_active_tab,
        )
        self.tabs.pack(fill="both", expand=True)
        self.pages_tab = self.tabs.add(self.tab_review_name)
        self.camera_tab = self.tabs.add(self.tab_camera_name)
        self._build_pages_tab(self.pages_tab)
        self._build_capture_tab(self.camera_tab)
        self.tabs.set(self.tab_review_name)

    def _change_workspace_theme(self, value):
        ctk.set_appearance_mode(value)
        self.page_listbox.configure(
            bg=theme_color(PANEL),
            fg=theme_color(TEXT),
            selectbackground=theme_color(ACCENT),
            highlightbackground=theme_color(BORDER),
            highlightcolor=theme_color(ACCENT),
        )

    def _build_workspace_empty_state(self, preview):
        self.workspace_empty_state = ctk.CTkFrame(preview, fg_color=CANVAS, corner_radius=0)
        content = ctk.CTkFrame(self.workspace_empty_state, fg_color="transparent")
        content.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(
            content, text="Start your document", text_color=TEXT, font=ui_font(22, "bold")
        ).pack(pady=(0, 10))
        ctk.CTkLabel(
            content,
            text="Add photos, scans or a PDF.\nOr capture pages with a connected camera.",
            text_color=MUTED,
            font=ui_font(13),
            justify="center",
        ).pack(pady=(0, 20))
        self.workspace_empty_files_button = ctk.CTkButton(
            content,
            text="Add files",
            command=self.quick_add_files,
            height=40,
            width=210,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
        )
        self.workspace_empty_files_button.pack(pady=4)
        ctk.CTkButton(
            content,
            text="Add a folder",
            command=self.quick_add_folder,
            height=40,
            width=210,
            fg_color=PANEL,
            text_color=TEXT,
            hover_color=SURFACE,
        ).pack(pady=4)
        self.workspace_empty_camera_button = ctk.CTkButton(
            content,
            text="Use a camera",
            command=self.go_to_camera_tab,
            height=40,
            width=210,
            fg_color=PANEL,
            text_color=TEXT,
            hover_color=SURFACE,
        )
        self.workspace_empty_camera_button.pack(pady=4)
        ctk.CTkLabel(
            content,
            text="You can also paste or drop files into this window.",
            text_color=MUTED,
            font=ui_font(12),
        ).pack(pady=(18, 0))

    def _sync_workspace_summary(self):
        if "workspace_selection_var" not in self.__dict__:
            return
        indices = self._selected_entry_indices()
        if len(indices) == 1:
            index = indices[0]
            self.workspace_selection_var.set(
                f"Page {index + 1} of {len(self.session)} · {self.session.entries[index].name}"
            )
        elif indices:
            self.workspace_selection_var.set(f"{len(indices)} pages selected")
        else:
            self.workspace_selection_var.set(
                "Select a page" if len(self.session) else "No pages yet"
            )
        if hasattr(self, "workspace_empty_state"):
            if not len(self.session):
                self.workspace_empty_state.grid(row=1, column=0, columnspan=2, sticky="nsew")
                self.workspace_empty_state.tkraise()
            else:
                self.workspace_empty_state.grid_remove()

    def _set_page_filter(self, value):
        if value not in PAGE_FILTERS:
            raise ValueError(f"Unknown page filter: {value}")
        # Commit a valid editor before changing which rows are visible.
        close = self.inline_editor_close_callback
        if close is not None:
            close()
            if self.inline_editor_close_callback is close:
                return
        identities = tuple(self.session.entries[i].entry_id for i in self._selected_entry_indices())
        self.page_filter_var.set(value)
        self.refresh_page_list(keep_entry_ids=identities)

    def _session_index_for_row(self, row):
        ids = self.__dict__.get("_visible_page_ids")
        if ids is None:
            return row if 0 <= row < len(self.session.entries) else None
        if not 0 <= row < len(ids):
            return None
        workspace = self.__dict__.get("document_workspace")
        if workspace is None:
            workspace = DocumentWorkspace(self.session)
        return workspace.index_for_id(ids[row])

    def _select_visible_identities(self, identities):
        identities = set(identities)
        for row, identity in enumerate(self._visible_page_ids):
            if identity in identities:
                self.page_listbox.selection_set(row)
