"""Desktop page/stage workspace and debounced recipe publication."""

from __future__ import annotations

import json
import os
import tempfile
import tkinter as tk
from dataclasses import replace

import customtkinter as ctk
import numpy as np

from uniscan.core.processing import PageProcessingRequest
from uniscan.session import ProcessingRecipe
from uniscan.application.stage_workflow import override_stage_request, stage_preview_requests
from uniscan.ui.design_system import (
    ACCENT,
    ACCENT_HOVER,
    ERROR,
    MUTED,
    PANEL,
    SURFACE,
    TEXT,
    WARNING,
    ui_font,
)


STAGE_LABELS = {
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


class StageWorkspaceMixin:
    """Keeps pending changes attached to page identities, never global controls."""

    def _init_stage_workspace(self):
        self.active_stage = "result"
        self._stage_ready = False
        self._stage_drafts = {}
        self._stage_draft_versions = {}
        self._stage_errors = {}
        self._stage_split_positions = {}
        self._stage_commit_job = None
        self._stage_navigation = False
        self.stage_title_var = tk.StringVar(value="Result")
        self.stage_status_var = tk.StringVar(value="Select a page to begin")
        self.shadow_strength_var = tk.DoubleVar(value=1.0)
        self.shadow_protected_region_var = tk.StringVar(value="")
        self.stage_save_var = tk.StringVar(value="Changes save automatically")
        self.automatic_processing_var = tk.BooleanVar(value=True)

    def _build_stage_navigation(self, tab):
        bar = ctk.CTkFrame(tab, fg_color="transparent")
        bar.grid(row=0, column=0, columnspan=3, sticky="ew", padx=10, pady=(8, 0))
        self.stage_buttons = {}
        self.stage_badges = {}
        for column, (key, label) in enumerate(STAGE_LABELS.items()):
            bar.grid_columnconfigure(column, weight=1, uniform="stage")
            button = ctk.CTkButton(
                bar,
                text=label,
                width=70,
                height=40,
                corner_radius=6,
                fg_color=ACCENT if key == self.active_stage else PANEL,
                hover_color=ACCENT_HOVER if key == self.active_stage else SURFACE,
                text_color="white" if key == self.active_stage else TEXT,
                border_width=0,
                font=ui_font(12),
                command=lambda stage=key: self.select_processing_stage(stage),
            )
            button.grid(row=0, column=column, sticky="ew", padx=2)
            self.stage_buttons[key] = button
            badge = ctk.CTkLabel(bar, text="", height=18, font=ui_font(11), text_color=MUTED)
            badge.grid(row=1, column=column, sticky="ew")
            self.stage_badges[key] = badge

    def _build_stage_controls(self, processing):
        from uniscan.ui.app import (
            BINARIZATION_UI_METHODS,
            DESKEW_UI_METHODS,
            DESPECKLE_UI_STRENGTHS,
            DEWARP_UI_METHODS,
            LENS_MODE_VALUES,
            ORIENTATION_UI_METHODS,
            PAGE_LAYOUT_UI_METHODS,
            PREPROCESS_PRESETS,
            SHADOW_UI_METHODS,
        )
        from uniscan.core.postprocess import POSTPROCESSING_OPTIONS

        ctk.CTkLabel(
            processing,
            textvariable=self.stage_title_var,
            font=ui_font(18, "bold"),
            text_color=TEXT,
            anchor="w",
        ).pack(fill="x", padx=8, pady=(10, 4))
        ctk.CTkLabel(
            processing,
            textvariable=self.stage_status_var,
            anchor="w",
            justify="left",
            wraplength=238,
            text_color=MUTED,
        ).pack(fill="x", padx=8, pady=(0, 12))
        self.stage_control_frames = {}
        self.stage_advanced_frames = {}
        for key in STAGE_LABELS:
            self.stage_control_frames[key] = ctk.CTkFrame(processing, fg_color="transparent")
            self.stage_advanced_frames[key] = ctk.CTkFrame(
                self.stage_control_frames[key], fg_color="transparent"
            )

        def button(stage, text, command, **kwargs):
            widget = ctk.CTkButton(
                self.stage_control_frames[stage],
                text=text,
                height=40,
                fg_color=SURFACE,
                hover_color=PANEL,
                text_color=TEXT,
                font=ui_font(),
                command=command,
                **kwargs,
            )
            widget.pack(fill="x", padx=6, pady=(0, 8))
            return widget

        def menu(stage, label, variable, values, command=None, *, advanced=False):
            frame = (self.stage_advanced_frames if advanced else self.stage_control_frames)[stage]
            ctk.CTkLabel(frame, text=label, anchor="w").pack(fill="x", padx=6, pady=(2, 2))
            ctk.CTkOptionMenu(frame, variable=variable, values=list(values), command=command).pack(
                fill="x", padx=6, pady=(0, 10)
            )

        def slider(stage, label, variable, minimum, maximum, steps, command=None):
            frame = self.stage_control_frames[stage]
            ctk.CTkLabel(frame, text=label, anchor="w").pack(fill="x", padx=6, pady=(4, 2))
            ctk.CTkSlider(
                frame,
                variable=variable,
                from_=minimum,
                to=maximum,
                number_of_steps=steps,
                command=command,
            ).pack(fill="x", padx=6, pady=(0, 10))

        button("boundary", "Edit page corners", self.open_manual_corners_editor)
        button("boundary", "Detect boundaries", self.open_auto_crop_editor)
        button("boundary", "Keep full source", self._disable_boundary_stage)
        button("spread", "Adjust split line", self.open_split_editor)
        self.apply_split_button = button(
            "spread", "Create 2 pages", self.apply_previewed_spread_split, state="disabled"
        )
        ctk.CTkLabel(
            self.stage_control_frames["spread"],
            textvariable=self.split_preview_var,
            wraplength=238,
            justify="left",
        ).pack(fill="x", padx=6, pady=4)
        menu(
            "orientation",
            "Page orientation",
            self.orientation_method_var,
            ORIENTATION_UI_METHODS,
            advanced=True,
        )
        button("orientation", "Detect orientation", self.auto_orient_selected)
        menu(
            "dewarp", "Correction method", self.dewarp_method_var, DEWARP_UI_METHODS, advanced=True
        )
        button("dewarp", "Refine page curves", self.open_dewarp_points_editor)
        ctk.CTkLabel(
            self.stage_control_frames["dewarp"],
            textvariable=self.geometry_summary_var,
            wraplength=238,
            justify="left",
        ).pack(fill="x", padx=6, pady=4)
        menu("deskew", "Alignment method", self.deskew_method_var, DESKEW_UI_METHODS, advanced=True)
        slider(
            "deskew",
            "Manual angle",
            self.manual_deskew_angle_var,
            -20,
            20,
            400,
            self._on_manual_deskew_angle_change,
        )
        ctk.CTkLabel(
            self.stage_control_frames["deskew"], textvariable=self.manual_deskew_summary_var
        ).pack(fill="x", padx=6)
        menu(
            "lighting",
            "Shadow correction",
            self.shadow_method_var,
            SHADOW_UI_METHODS,
            advanced=True,
        )
        slider("lighting", "Correction strength", self.shadow_strength_var, 0, 1, 100)
        menu(
            "lighting",
            "Protect an area",
            self.shadow_protected_region_var,
            ["", "Left binding", "Right binding", "Top", "Bottom", "Custom area"],
        )
        button("lighting", "Select protected area", self._open_lighting_region_editor)
        button("lighting", "Analyze lighting", self.analyze_selected_page_lighting)
        ctk.CTkLabel(
            self.stage_control_frames["lighting"],
            textvariable=self.lighting_summary_var,
            wraplength=238,
            justify="left",
        ).pack(fill="x", padx=6, pady=4)
        menu(
            "cleanup",
            "Document type",
            self.lens_mode_var,
            LENS_MODE_VALUES,
            self.on_lens_mode_change,
        )
        menu("cleanup", "Output style", self.postprocess_var, POSTPROCESSING_OPTIONS)
        menu(
            "cleanup",
            "Cleanup preset",
            self.preprocess_preset_var,
            PREPROCESS_PRESETS,
            self.on_preprocess_preset_change,
        )
        slider("cleanup", "Contrast", self.preprocess_contrast_var, 0.5, 2.5, 100)
        slider("cleanup", "Brightness", self.preprocess_brightness_var, -80, 80, 160)
        slider("cleanup", "Denoise", self.preprocess_denoise_var, 0, 15, 15)
        menu(
            "cleanup",
            "Binarization",
            self.binarization_method_var,
            BINARIZATION_UI_METHODS,
            self._on_binarization_method_change,
            advanced=True,
        )
        menu(
            "cleanup",
            "Despeckle",
            self.despeckle_strength_var,
            DESPECKLE_UI_STRENGTHS,
            advanced=True,
        )
        menu("layout", "Paper size", self.page_layout_var, PAGE_LAYOUT_UI_METHODS)
        slider("layout", "Margins (mm)", self.page_margin_mm_var, 0, 40, 80)
        menu("layout", "Horizontal position", self.page_align_x_var, ["left", "center", "right"])
        menu("layout", "Vertical position", self.page_align_y_var, ["top", "center", "bottom"])
        ctk.CTkLabel(self.stage_control_frames["layout"], text="Output DPI", anchor="w").pack(
            fill="x", padx=6
        )
        ctk.CTkEntry(
            self.stage_control_frames["layout"], textvariable=self.export_pdf_dpi_var
        ).pack(fill="x", padx=6, pady=(0, 10))
        self.stage_automatic_button = button(
            "result", "Automatically process selected", self._automate_stage_pages
        )
        ctk.CTkCheckBox(
            self.stage_control_frames["result"],
            text="Automatically process new pages",
            variable=self.automatic_processing_var,
        ).pack(anchor="w", padx=6, pady=8)
        ctk.CTkLabel(
            self.stage_control_frames["result"],
            text="Choose any stage above to inspect or refine this page.\n\n"
            "Automatic processing preserves existing manual corrections.",
            justify="left",
            wraplength=238,
        ).pack(fill="x", padx=6, pady=8)
        button("result", "Replace source...", self.replace_selected_page_from_file)
        button("result", "Retake with camera", self.retake_selected_page_from_camera)
        self.stage_advanced_open = False
        self.stage_common_controls = ctk.CTkFrame(processing, fg_color="transparent")
        self.stage_common_controls.pack(fill="x", padx=6, pady=12)
        ctk.CTkLabel(
            self.stage_common_controls,
            textvariable=self.stage_save_var,
            wraplength=238,
            justify="left",
            anchor="w",
        ).pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            self.stage_common_controls,
            textvariable=self.workspace_scope_var,
            text_color=MUTED,
            font=ui_font(12),
            wraplength=238,
            anchor="w",
        ).pack(fill="x", pady=(0, 8))
        self.stage_mode_actions = ctk.CTkFrame(self.stage_common_controls, fg_color="transparent")
        self.stage_mode_actions.pack(fill="x", pady=4)
        ctk.CTkButton(
            self.stage_mode_actions,
            text="Automatic",
            width=112,
            height=40,
            fg_color=SURFACE,
            text_color=TEXT,
            hover_color=PANEL,
            command=self._reset_active_stage,
        ).pack(side="left", padx=(0, 4))
        ctk.CTkButton(
            self.stage_mode_actions,
            text="Disable",
            width=112,
            height=40,
            fg_color=SURFACE,
            text_color=TEXT,
            hover_color=PANEL,
            command=self._turn_active_stage_off,
        ).pack(side="left")
        self.apply_processing_button = ctk.CTkButton(
            self.stage_common_controls,
            text="Save / retry changes",
            height=40,
            fg_color=ACCENT,
            hover_color=ACCENT_HOVER,
            command=self._commit_stage_drafts,
        )
        self.stage_discard_button = ctk.CTkButton(
            self.stage_common_controls,
            text="Discard pending changes",
            height=40,
            fg_color=SURFACE,
            text_color=TEXT,
            hover_color=PANEL,
            command=self._discard_stage_changes,
        )
        self.stage_advanced_toggle = ctk.CTkButton(
            self.stage_common_controls,
            text="More options",
            height=40,
            fg_color="transparent",
            text_color=TEXT,
            hover_color=SURFACE,
            command=self._toggle_stage_advanced,
        )
        self.stage_advanced_toggle.pack(fill="x", pady=(8, 4))
        self.stage_advanced_common = ctk.CTkFrame(
            self.stage_common_controls, fg_color="transparent"
        )
        ctk.CTkCheckBox(
            self.stage_advanced_common,
            text="Fast preview (approximate)",
            variable=self.lightweight_preview_var,
            command=self.update_page_preview,
        ).pack(anchor="w", pady=6)
        ctk.CTkButton(
            self.stage_advanced_common,
            text="All processing settings",
            height=40,
            fg_color=SURFACE,
            text_color=TEXT,
            hover_color=PANEL,
            command=self.open_review_processing_dialog,
        ).pack(fill="x", pady=4)
        ctk.CTkLabel(
            self.stage_advanced_common,
            text="Copy this stage's settings",
            font=ui_font(13, "bold"),
            text_color=TEXT,
        ).pack(anchor="w", pady=(12, 4))
        ctk.CTkCheckBox(
            self.stage_advanced_common,
            text="Batch actions: all pages",
            variable=self.apply_changes_to_all_var,
        ).pack(anchor="w", pady=8)
        self.stage_copy_button = ctk.CTkButton(
            self.stage_advanced_common,
            text="Copy to selected pages",
            height=40,
            fg_color=SURFACE,
            text_color=TEXT,
            hover_color=PANEL,
            command=self._copy_active_stage,
        )
        self.stage_copy_button.pack(fill="x", pady=4)
        self.apply_changes_to_all_var.trace_add("write", lambda *_args: self._sync_batch_scope())
        self._show_stage_controls()

    def _sync_batch_scope(self):
        if "stage_copy_button" not in self.__dict__:
            return
        all_pages = self.apply_changes_to_all_var.get()
        self.stage_copy_button.configure(
            text="Copy to all pages" if all_pages else "Copy to selected pages"
        )
        self.stage_automatic_button.configure(
            text="Automatically process all" if all_pages else "Automatically process selected"
        )
        self.workspace_scope_var.set(
            "Edits: current page\nBatch actions: all pages"
            if all_pages
            else "Edits: current page\nBatch actions: selected pages"
        )

    def _toggle_stage_advanced(self):
        self.stage_advanced_open = not self.stage_advanced_open
        self.stage_advanced_toggle.configure(
            text="Fewer options" if self.stage_advanced_open else "More options"
        )
        for key, frame in self.stage_advanced_frames.items():
            frame.pack_forget()
            if self.stage_advanced_open and key == self.active_stage:
                frame.pack(fill="x", pady=(12, 0))
        self.stage_advanced_common.pack_forget()
        if self.stage_advanced_open:
            self.stage_advanced_common.pack(fill="x", pady=4)

    def _activate_stage_workspace(self):
        stage_variables = {
            "orientation": ["orientation_method_var"],
            "deskew": ["deskew_method_var", "manual_deskew_angle_var"],
            "dewarp": ["dewarp_method_var"],
            "lighting": ["shadow_method_var", "shadow_strength_var", "shadow_protected_region_var"],
            "cleanup": [
                "postprocess_var",
                "preprocess_preset_var",
                "preprocess_contrast_var",
                "preprocess_brightness_var",
                "preprocess_denoise_var",
                "preprocess_threshold_var",
                "binarization_method_var",
                "binarization_window_var",
                "binarization_k_var",
                "despeckle_strength_var",
            ],
            "layout": [
                "page_layout_var",
                "page_margin_mm_var",
                "page_align_x_var",
                "page_align_y_var",
                "export_pdf_dpi_var",
            ],
        }
        for stage, names in stage_variables.items():
            for name in names:
                getattr(self, name).trace_add(
                    "write", lambda *_args, key=stage: self._stage_control_changed(key)
                )
        self._stage_ready = True
        self._restore_stage_drafts()

    def _show_stage_controls(self):
        for key, frame in self.stage_control_frames.items():
            frame.pack_forget()
            self.stage_buttons[key].configure(
                fg_color=ACCENT if key == self.active_stage else PANEL,
                hover_color=ACCENT_HOVER if key == self.active_stage else SURFACE,
                text_color="white" if key == self.active_stage else TEXT,
            )
        self.stage_control_frames[self.active_stage].pack(
            fill="x", before=self.stage_common_controls, pady=4
        )
        self.stage_title_var.set(STAGE_LABELS[self.active_stage])
        for key, frame in self.stage_advanced_frames.items():
            frame.pack_forget()
            if self.stage_advanced_open and key == self.active_stage:
                frame.pack(fill="x", pady=(12, 0))
        self._refresh_stage_status()

    def select_processing_stage(self, stage):
        if stage not in STAGE_LABELS:
            raise ValueError(f"Unknown page stage: {stage}")
        close = self.inline_editor_close_callback
        if close is not None:
            close()
            if self.inline_editor_close_callback is close:
                return
        self.active_stage = stage
        self._show_stage_controls()
        self._sync_controls_from_single_committed_page()
        self.update_page_preview()

    def _page_stage_request(self, entry):
        draft = self._stage_drafts.get(entry.entry_id)
        if draft is not None:
            return draft
        if entry.committed_processing is not None:
            return entry.committed_processing.recipe.to_request()
        return PageProcessingRequest()

    def _discard_stage_changes(self):
        for index in self._selected_entry_indices():
            entry = self.session.entries[index]
            self._stage_drafts.pop(entry.entry_id, None)
            self._stage_errors.pop(entry.entry_id, None)
            self._stage_draft_versions[entry.entry_id] = (
                self._stage_draft_versions.get(entry.entry_id, 0) + 1
            )
        self._save_stage_drafts()
        self._sync_controls_from_single_committed_page()
        self._refresh_stage_status()
        self.update_page_preview()

    def _ensure_stage_ready_for_editor(self, callback):
        if not self.__dict__.get("_stage_ready", False):
            return True
        _index, entry = self._single_selected_entry()
        if entry is None or entry.entry_id not in self._stage_drafts:
            return True
        if entry.entry_id in self._stage_errors:
            self._set_status("Retry or discard the pending changes before editing geometry.")
            return False
        identity = entry.entry_id
        self._set_status("Saving the page before opening its editor…")

        def open_when_ready():
            if self._closing:
                return
            _index, current = self._single_selected_entry()
            if current is None or current.entry_id != identity:
                return
            if identity in self._stage_errors:
                return
            if identity in self._stage_drafts:
                self.after(100, open_when_ready)
            else:
                callback()

        self.after(100, open_when_ready)
        return False

    def _lighting_region(self):
        value = self.shadow_protected_region_var.get()
        presets = {
            "": None,
            "Left binding": (0, 0, 0.12, 1),
            "Right binding": (0.88, 0, 1, 1),
            "Top": (0, 0, 1, 0.12),
            "Bottom": (0, 0.88, 1, 1),
        }
        if value == "Custom area":
            return getattr(self, "_custom_lighting_region", None)
        return presets.get(value)

    def _stage_control_changed(self, stage):
        if not self._stage_ready or self._loading_page_recipe or stage != self.active_stage:
            return
        _index, entry = self._single_selected_entry()
        if entry is None:
            return
        try:
            proposed = self._processing_request(entry=entry, preview=False, use_stage_draft=False)
            draft = override_stage_request(self._page_stage_request(entry), proposed, stage)
            self._queue_stage_request(entry, draft)
        except (ValueError, tk.TclError) as exc:
            self._stage_errors[entry.entry_id] = str(exc)
            self._refresh_stage_status()

    def _queue_stage_request(self, entry, request):
        self._stage_drafts[entry.entry_id] = replace(
            request, stage_cache=self.processing_cache, source_fingerprint=None, cancel_cb=None
        )
        self._stage_draft_versions[entry.entry_id] = (
            self._stage_draft_versions.get(entry.entry_id, 0) + 1
        )
        self._stage_errors.pop(entry.entry_id, None)
        self._save_stage_drafts()
        self._refresh_stage_status()
        self.update_page_preview()
        if self._stage_commit_job is not None:
            self.after_cancel(self._stage_commit_job)
        self._stage_commit_job = self.after(450, self._commit_stage_drafts)

    def _commit_stage_drafts(self):
        self._stage_commit_job = None
        if self._closing or not self._stage_drafts:
            return
        if self.job_thread is not None and self.job_thread.is_alive():
            self._stage_commit_job = self.after(150, self._commit_stage_drafts)
            return
        targets = [
            (i, entry)
            for i, entry in enumerate(self.session.entries)
            if entry.entry_id in self._stage_drafts
        ]
        if not targets:
            self._stage_drafts.clear()
            self._save_stage_drafts()
            return
        versions = {
            entry.entry_id: self._stage_draft_versions[entry.entry_id] for _i, entry in targets
        }
        try:
            directory, snapshots = self._snapshot_apply_pages(targets)
        except Exception as exc:
            for _i, entry in targets:
                self._stage_errors[entry.entry_id] = str(exc)
            self._refresh_stage_status()
            return

        def worker(emit, cancelled):
            return self._stage_apply_pages(snapshots, emit=emit, is_cancelled=cancelled)

        def done(staged):
            try:
                fresh_ids = {
                    snapshot.entry_id
                    for snapshot in snapshots
                    if self._stage_draft_versions.get(snapshot.entry_id)
                    == versions[snapshot.entry_id]
                }
                fresh_snapshots = [s for s in snapshots if s.entry_id in fresh_ids]
                fresh_staged = [s for s in staged if s.entry_id in fresh_ids]
                self._commit_staged_apply(fresh_snapshots, fresh_staged)
                for snapshot in fresh_snapshots:
                    self._stage_drafts.pop(snapshot.entry_id, None)
                    self._stage_errors.pop(snapshot.entry_id, None)
                    entry = next(
                        page for page in self.session.entries if page.entry_id == snapshot.entry_id
                    )
                    if snapshot.request.perspective_points is not None:
                        entry.crop_state = "applied"
                self._save_stage_drafts()
                self.session.save_manifest(self.autosave_path)
                self._refresh_stage_status()
                self.update_page_preview()
            except Exception as exc:
                for snapshot in snapshots:
                    if (
                        self._stage_draft_versions.get(snapshot.entry_id)
                        == versions[snapshot.entry_id]
                    ):
                        self._stage_errors[snapshot.entry_id] = str(exc)
                self._refresh_stage_status()
                raise
            finally:
                directory.cleanup()
                if self._stage_drafts and not self._stage_errors:
                    self._stage_commit_job = self.after(100, self._commit_stage_drafts)

        def failed():
            directory.cleanup()
            for snapshot in snapshots:
                if self._stage_draft_versions.get(snapshot.entry_id) == versions[snapshot.entry_id]:
                    self._stage_errors[snapshot.entry_id] = (
                        "Recalculation failed or cancelled; retry or discard changes."
                    )
            self._refresh_stage_status()
            if self._stage_drafts and not self._stage_errors:
                self._stage_commit_job = self.after(100, self._commit_stage_drafts)

        if not self._start_background_job("Update page stages", worker, done, on_error=failed):
            directory.cleanup()
            self._stage_commit_job = self.after(150, self._commit_stage_drafts)

    def _refresh_stage_status(self):
        if "stage_status_var" not in self.__dict__:
            return
        _index, entry = self._single_selected_entry()
        if entry is None:
            self.stage_status_var.set("Select one page to inspect this stage")
            for badge in self.__dict__.get("stage_badges", {}).values():
                badge.configure(text="")
            if "stage_discard_button" in self.__dict__:
                self.apply_processing_button.pack_forget()
                self.stage_discard_button.pack_forget()
                self.stage_mode_actions.pack_forget()
            return
        request = self._page_stage_request(entry)
        error = self._stage_errors.get(entry.entry_id)
        pending = entry.entry_id in self._stage_drafts
        if error:
            status = "Needs attention: " + error
        elif pending:
            status = "Recalculating — edits saved"
        elif entry.committed_processing is None:
            status = "Source ready — choose automatic processing or edit a stage"
        else:
            from uniscan.application.stage_workflow import stage_status

            status = stage_status(
                self.active_stage,
                request,
                entry.committed_processing.diagnostics,
                crop_state=entry.crop_state,
            )
            status = status.status + (f" · {status.detail}" if status.detail else "")
        from uniscan.application.stage_workflow import stage_status

        diagnostics = (
            entry.committed_processing.diagnostics
            if entry.committed_processing is not None
            else None
        )
        for key, badge in self.__dict__.get("stage_badges", {}).items():
            summary = stage_status(
                key, request, diagnostics, crop_state=entry.crop_state, pending=pending, error=error
            )
            text = (
                summary.status
                if entry.committed_processing is not None or pending or error
                else "ready"
            )
            badge.configure(text=text, text_color=ERROR if error else WARNING if pending else MUTED)
        self.stage_status_var.set(f"{entry.name}\n{status}")
        self.stage_save_var.set(
            "Changes need attention"
            if error
            else "Saving full-resolution result…"
            if pending
            else "Changes save automatically"
        )
        if "stage_discard_button" in self.__dict__:
            self.apply_processing_button.pack_forget()
            self.stage_discard_button.pack_forget()
            self.stage_mode_actions.pack_forget()
            if self.active_stage != "result":
                self.stage_mode_actions.pack(fill="x", pady=4, before=self.stage_advanced_toggle)
            if error:
                self.apply_processing_button.pack(
                    fill="x", pady=4, before=self.stage_advanced_toggle
                )
                self.stage_discard_button.pack(fill="x", pady=4, before=self.stage_advanced_toggle)
            self._sync_batch_scope()

    def _stage_source_identity(self, entry):
        path = entry.original_path
        stat = path.stat()
        return [str(path), stat.st_size, stat.st_mtime_ns]

    def _save_stage_drafts(self):
        path = self.autosave_path.with_name("stage_drafts.json")
        entries = {entry.entry_id: entry for entry in self.session.entries}
        payload = {
            "schemaVersion": 1,
            "pages": {
                key: {
                    "source": self._stage_source_identity(entries[key]),
                    "recipe": ProcessingRecipe.from_request(request).to_payload(),
                }
                for key, request in self._stage_drafts.items()
                if key in entries
            },
            "splits": {
                key: {
                    "source": self._stage_source_identity(entries[key]),
                    "revision": revision,
                    "ratio": ratio,
                }
                for key, (revision, ratio) in self._stage_split_positions.items()
                if key in entries and entries[key].revision == revision
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish source/page identities first, so a crash can recover the draft.
        self.session.save_manifest(self.autosave_path)
        fd, temporary = tempfile.mkstemp(prefix=".stage-drafts-", suffix=".json", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _restore_stage_drafts(self):
        path = self.autosave_path.with_name("stage_drafts.json")
        try:
            if path.stat().st_size > 4 * 1024 * 1024:
                return
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schemaVersion") != 1:
                return
            for entry in self.session.entries:
                split = payload.get("splits", {}).get(entry.entry_id)
                if (
                    isinstance(split, dict)
                    and split.get("source") == self._stage_source_identity(entry)
                    and split.get("revision") == entry.revision
                ):
                    ratio = split.get("ratio")
                    if isinstance(ratio, (int, float)) and 0.05 <= ratio <= 0.95:
                        self._stage_split_positions[entry.entry_id] = (entry.revision, float(ratio))
                saved = payload.get("pages", {}).get(entry.entry_id)
                if not saved or saved.get("source") != self._stage_source_identity(entry):
                    continue
                try:
                    request = ProcessingRecipe.from_payload(saved["recipe"]).to_request()
                except (ValueError, KeyError, TypeError):
                    continue
                self._stage_drafts[entry.entry_id] = replace(
                    request, stage_cache=self.processing_cache
                )
                self._stage_draft_versions[entry.entry_id] = 1
            if self._stage_drafts:
                self._stage_commit_job = self.after(500, self._commit_stage_drafts)
            self._sync_split_stage_preview()
        except (OSError, ValueError, TypeError, AttributeError):
            return

    def _sync_split_stage_preview(self):
        _index, entry = self._single_selected_entry()
        saved = self._stage_split_positions.get(entry.entry_id) if entry is not None else None
        if saved is not None and saved[0] == entry.revision:
            revision, ratio = saved
            self.pending_split_entry_id = entry.entry_id
            self.pending_split_revision = revision
            self.pending_split_ratio = ratio
            self.split_preview_var.set(f"Split: 2 pages at {ratio * 100:.1f}%")
            self.apply_split_button.configure(state=tk.NORMAL)
        else:
            self.pending_split_entry_id = None
            self.pending_split_revision = None
            self.pending_split_ratio = None
            self.split_preview_var.set("Split: not previewed")
            self.apply_split_button.configure(state=tk.DISABLED)

    def _reset_active_stage(self):
        _index, entry = self._single_selected_entry()
        if entry is None:
            return
        defaults = PageProcessingRequest(
            orientation_method="auto",
            dewarp_method="auto",
            deskew_method="hybrid",
            shadow_method="auto",
        )
        if self.active_stage == "boundary":
            self.open_auto_crop_editor()
            return
        if self.active_stage == "spread":
            self.open_split_editor()
            return
        if self.active_stage == "result":
            self._automate_stage_pages()
            return
        self._queue_stage_request(
            entry,
            override_stage_request(self._page_stage_request(entry), defaults, self.active_stage),
        )
        self._sync_controls_from_single_committed_page()

    def _turn_active_stage_off(self):
        _index, entry = self._single_selected_entry()
        if entry is None:
            return
        if self.active_stage == "boundary":
            self._disable_boundary_stage()
        elif self.active_stage == "spread":
            self._clear_pending_split_preview()
            self.update_page_preview()
        elif self.active_stage == "result":
            self._set_status("Choose a processing stage to turn it off.")
        else:
            self._queue_stage_request(
                entry,
                override_stage_request(
                    self._page_stage_request(entry), PageProcessingRequest(), self.active_stage
                ),
            )
            self._sync_controls_from_single_committed_page()

    def _disable_boundary_stage(self):
        _index, entry = self._single_selected_entry()
        if entry is not None:
            self._queue_stage_request(
                entry, replace(self._page_stage_request(entry), perspective_points=None)
            )

    def _automate_stage_pages(self):
        targets = (
            list(self.session.entries)
            if self.apply_changes_to_all_var.get()
            else [self.session.entries[index] for index in self._selected_entry_indices()]
        )
        for entry in targets:
            base = self._page_stage_request(entry)
            changes = {}
            if entry.committed_processing is None:
                changes.update(
                    orientation_method="auto",
                    deskew_method="hybrid",
                    dewarp_method="auto",
                    shadow_method="auto",
                )
            if (
                base.perspective_points is None
                and entry.detected_contour is not None
                and entry.crop_state == "proposed"
                and not entry.needs_review
            ):
                changes["perspective_points"] = tuple(
                    (float(x), float(y))
                    for x, y in np.asarray(entry.detected_contour).reshape(4, 2)
                )
            self._queue_stage_request(entry, replace(base, **changes))

    def _automate_new_entries(self, entries):
        if not self.__dict__.get("_stage_ready", False) or not self.automatic_processing_var.get():
            return
        for entry in entries:
            request = PageProcessingRequest(
                orientation_method="auto",
                deskew_method="hybrid",
                dewarp_method="auto",
                shadow_method="auto",
            )
            if entry.detected_contour is not None and not entry.needs_review:
                request.perspective_points = tuple(
                    (float(x), float(y))
                    for x, y in np.asarray(entry.detected_contour).reshape(4, 2)
                )
            self._queue_stage_request(entry, request)

    def _copy_active_stage(self):
        if self.active_stage in {"boundary", "spread", "result"}:
            self._set_status("Page corners and split positions must be adjusted for each source.")
            return
        selected = self._selected_entry_indices()
        if not selected:
            return
        source = self._processing_request(preview=False, use_stage_draft=False)
        entries = (
            list(self.session.entries)
            if self.apply_changes_to_all_var.get()
            else [self.session.entries[index] for index in selected]
        )
        for entry in entries:
            self._queue_stage_request(
                entry,
                override_stage_request(self._page_stage_request(entry), source, self.active_stage),
            )

    def _open_lighting_region_editor(self):
        """Select a normalized rectangle in the lighting stage's input coordinates."""
        if not self._ensure_stage_ready_for_editor(self._open_lighting_region_editor):
            return
        _index, entry = self._single_selected_entry()
        if entry is None:
            return
        before, _after = stage_preview_requests(self._page_stage_request(entry), "lighting")
        from uniscan.core.processing import process_document_page

        identity, revision = entry.entry_id, entry.revision
        source = entry.original_image.copy()

        def worker(_emit, _cancelled):
            return process_document_page(source, before).image

        def done(image):
            _index, current = self._single_selected_entry()
            if (
                current is not None
                and current.entry_id == identity
                and current.revision == revision
                and self.active_stage == "lighting"
            ):
                self._show_lighting_region_editor(image)

        self._start_background_job("Prepare lighting editor", worker, done)

    def _show_lighting_region_editor(self, source):
        from uniscan.ui.app import _fit_image_to_box, _image_to_tk_photo

        close = self.inline_editor_close_callback
        if close is not None:
            close()
            if self.inline_editor_close_callback is close:
                return
        editor = self._show_inline_geometry_editor()
        ctk.CTkLabel(
            editor,
            text="Protect lighting area — drag a rectangle",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(pady=12)
        canvas = tk.Canvas(editor, bg="#202225", highlightthickness=0)
        canvas.pack(fill="both", expand=True, padx=12, pady=8)
        state = {"start": None, "region": self._lighting_region(), "box": None}

        def render(_event=None):
            image = _fit_image_to_box(
                source, max(100, canvas.winfo_width()), max(100, canvas.winfo_height())
            )
            photo = _image_to_tk_photo(image)
            state["photo"] = photo
            height, width = image.shape[:2]
            x = (canvas.winfo_width() - width) / 2
            y = (canvas.winfo_height() - height) / 2
            state["box"] = (x, y, width, height)
            canvas.delete("all")
            canvas.create_image(x, y, image=photo, anchor="nw")
            if state["region"]:
                x0, y0, x1, y1 = state["region"]
                canvas.create_rectangle(
                    x + x0 * width,
                    y + y0 * height,
                    x + x1 * width,
                    y + y1 * height,
                    outline="#59c6ff",
                    width=3,
                    tags="region",
                )

        def point(event):
            x, y, width, height = state["box"]
            return (
                float(np.clip((event.x - x) / width, 0, 1)),
                float(np.clip((event.y - y) / height, 0, 1)),
            )

        def down(event):
            if state["box"] is not None:
                state["start"] = point(event)

        def move(event):
            if state["start"] is None:
                return
            x0, y0 = state["start"]
            x1, y1 = point(event)
            if abs(x1 - x0) > 0.005 and abs(y1 - y0) > 0.005:
                state["region"] = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
                render()

        def close_editor(save=True):
            if save and state["region"] is not None:
                self._custom_lighting_region = state["region"]
                self.shadow_protected_region_var.set("Custom area")
                # A second custom rectangle need not change the StringVar value.
                self._stage_control_changed("lighting")
            self.inline_editor_close_callback = None
            editor.destroy()
            self._hide_inline_geometry_editor()

        canvas.bind("<Button-1>", down)
        canvas.bind("<B1-Motion>", move)
        canvas.bind("<Configure>", render)
        actions = ctk.CTkFrame(editor, fg_color="transparent")
        actions.pack(fill="x", padx=12, pady=12)
        ctk.CTkButton(actions, text="Done", command=close_editor).pack(side="right")
        ctk.CTkButton(actions, text="Cancel", command=lambda: close_editor(False)).pack(
            side="right", padx=8
        )
        self.inline_editor_close_callback = close_editor
        editor.after_idle(render)
