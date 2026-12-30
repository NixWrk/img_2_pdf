"""Toolkit-independent, single-owner document controller.

Call commands and poll() on the creating thread. Workers read immutable image
snapshots and stage results; only poll() changes the session or publishes a PDF.
Closing cancels promptly and retains storage and its lock until workers stop.
Neither Tk nor Qt is imported here.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import queue
import shutil
import tempfile
import threading
from uniscan.session.photo_binding import bind_photo
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable
from uuid import uuid4

import numpy as np

from uniscan.application.edit_history import EditState as _EditState, decode_history, encode_history
from uniscan.application.project_file import MAX_METADATA, load_snapshot, save_snapshot
from uniscan.application.docshadow_worker import DocShadowWorker
from uniscan.application.document_workspace import DocumentWorkspace
from uniscan.application.stage_workflow import (
    override_stage_request,
    stage_definition,
    stage_preview_requests,
)
from uniscan.core.boundary_review import crop_excludes_content, unsafe_crop_axis
from uniscan.core.book_layout import BookLayoutBatch, before_layout, place_leaf
from uniscan.core.layout import FIXED_LAYOUTS, PAGE_LAYOUT_A5, PAGE_LAYOUT_NONE
from uniscan.core.pipeline import PipelineOptions, process_loaded_items
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.core.scanner_adapter import DEFAULT_ACTIVE_DOCUMENT_BACKENDS
from uniscan.export import export_image_paths_as_files, export_image_paths_as_pdf
from uniscan.export.exporters import (
    _canonical_export_target,
    _cleanup_path_best_effort,
    _directory_export_lock,
    _new_staged_directory,
    _output_export_lock_path,
    _pdf_export_lock,
    _replace_directory_atomically,
)
from uniscan.export.safety import (
    PdfTarget,
    protect_originals,
    register_import_sources,
    require_pdf_path,
)
from uniscan.io.loaders import (
    compact_page_snapshot,
    imread_unicode,
    imwrite_unicode,
    iter_input_items,
    list_supported_in_folder,
)
from uniscan.session import (
    CaptureEntry,
    CommittedPageProcessing,
    ProcessingRecipe,
    AutosaveSessionLock,
    load_or_create_session,
)
from uniscan.session.autosave import document_directory, prepare_document_open, read_document_index
from uniscan.session.spread_source import SpreadSource
from uniscan.session.processing_transaction import (
    finish_processing,
    prepare_processing,
    recover_processing,
)
from uniscan.storage.stage_cache import ProcessingStageCache
from uniscan.io.atomic import replace_staged
from uniscan.storage.page_store import PreparedCurrent


@dataclass(frozen=True)
class ControllerEvent:
    kind: str
    message: str
    result: object = None
    job_id: str | None = None


@dataclass(frozen=True)
class ExportBlocker:
    code: str
    message: str
    entry_id: str | None = None


@dataclass(frozen=True)
class _Snapshot:
    entry_id: str
    revision: int
    version: int
    source_path: Path
    current_path: Path
    request: PageProcessingRequest
    source_identity: tuple[object, ...]


@dataclass(frozen=True)
class _Processed:
    snapshot: _Snapshot
    prepared: PreparedCurrent
    committed: CommittedPageProcessing


@dataclass(frozen=True)
class _Retake:
    raw_path: Path
    contour: np.ndarray | None
    backend: str | None
    crop_state: str
    needs_review: bool
    review_reasons: tuple[str, ...]


@dataclass(frozen=True)
class _Split:
    snapshot: _Snapshot
    left: CaptureEntry
    right: CaptureEntry
    request: PageProcessingRequest


def _link_spread(
    identity: str,
    name: str,
    raw: Path,
    left: CaptureEntry,
    right: CaptureEntry,
    parents: tuple[SpreadSource, ...] = (),
) -> None:
    """Seal both halves against the *input* frame before publishing any page."""
    digest = left.store.image_digest
    children = tuple(sorted((e.entry_id, digest(e.raw_path)) for e in (left, right)))
    source = SpreadSource(identity, name, digest(raw, verify_png=True), children)
    if parents and dict(parents[0].children).get(identity) != source.digest:
        raise ValueError("The split source has changed")
    left.spread_sources = right.spread_sources = (source, *parents)


@dataclass
class _Job:
    kind: str
    cancel: threading.Event
    directory: tempfile.TemporaryDirectory
    snapshots: tuple[_Snapshot, ...] = ()
    generation: int = 0
    future: Future | None = None
    output: Path | None = None
    staged_output: Path | None = None
    export_lock: object = None
    missing_inputs: list[tuple[_Snapshot, FileNotFoundError]] = field(default_factory=list)


@dataclass(frozen=True)
class _Done:
    job_id: str
    result: object = None
    error: BaseException | None = None


def _page_count(count: int) -> str:
    return f"{count} page" if count == 1 else f"{count} pages"


def _atomic_json(path: Path, payload: dict) -> None:
    descriptor, name = tempfile.mkstemp(prefix=".controller-", suffix=".json", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            if "history" in payload and stream.tell() > MAX_METADATA:
                raise ValueError("Page drafts and history exceed the recovery size limit")
            os.fsync(stream.fileno())
        replace_staged(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def _read(path: Path) -> np.ndarray:
    image = imread_unicode(path, preserve_channels=True)
    if image is None:
        raise RuntimeError(f"Cannot read image snapshot: {path}")
    return image


def _write(path: Path, image: np.ndarray) -> None:
    if not imwrite_unicode(path, image):
        raise RuntimeError(f"Cannot stage image: {path}")


class ApplicationController:
    """Persistent document commands and async import/process/export jobs.

    All job methods return a job ID. poll() returns progress, completed, stale,
    cancelled, error, and document events; completed.result is page IDs or a PDF
    path. busy remains true until completion is polled. selected_ids may be set
    through select_pages(); no selection is inferred from widget row numbers.
    """

    def __init__(self, state_dir: Path):
        self.state_dir = Path(state_dir).expanduser().resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._owner = threading.get_ident()
        self._closed = self._closing = False
        self._batch_recovery_failed = False
        self._released = threading.Event()
        self._generation = 0
        self._jobs: dict[str, _Job] = {}
        self._docshadow = DocShadowWorker()
        self._lock = AutosaveSessionLock.acquire(self.state_dir / "autosave.lock")
        try:
            self._document_key, self.preserved_documents = read_document_index(self.state_dir)
            self._open_document(self._document_key)
            self.processing_cache = ProcessingStageCache(self.state_dir / "stage_cache")
            (self.state_dir / "jobs").mkdir(exist_ok=True)
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="UniScan")
        except BaseException:
            self._lock.release()
            raise

    def _open_document(self, key: str, *, new=False, require_manifest=False):
        directory = document_directory(self.state_dir, key)
        self.autosave_path = directory / "autosave.json"
        if not new:
            prepare_document_open(
                self.state_dir, self.autosave_path, require_manifest=require_manifest
            )
        self.drafts_path = directory / "application_drafts.json"
        self.legacy_drafts_path = directory / "stage_drafts.json"
        self._partial_export_revision: int | None = None
        self._quarantined_drafts: dict = {}
        self._quarantined_splits: dict = {}
        self._quarantined_history: dict = {}
        self._versions: dict[str, int] = {}
        # Recipe/marker history only: no pixels, structural edits or recovery history.
        self._edit_history: dict[str, tuple[_EditState, ...]] = {}
        self._redo_history: dict[str, tuple[_EditState, ...]] = {}
        self._source_identities: dict[str, tuple[tuple, list[object]]] = {}
        self.drafts: dict[str, PageProcessingRequest] = {}
        self.errors: dict[str, str] = {}
        self.pending_splits: dict[str, float] = {}
        self.legacy_recovery: dict[str, object] = {}
        self._legacy_import_digest: str | None = None
        self.active_stage = "result"
        self._events: queue.SimpleQueue = queue.SimpleQueue()
        legacy, legacy_digest, trusted_sources = self._read_legacy_drafts()
        self.session, self.restored = load_or_create_session(self.autosave_path)
        self.session.requires_application_drafts = True
        self.workspace = DocumentWorkspace(self.session)
        self.selected_ids = [entry.entry_id for entry in self.session.entries if entry.selected]
        self._restore_drafts()
        self._import_legacy_drafts(legacy, legacy_digest, trusted_sources)

    def _check_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("Controller commands and poll() require the owner thread")

    def docshadow_gain(self, image: np.ndarray) -> np.ndarray:
        """Shared model execution for document and preview workers."""
        return self._docshadow.gain_map(image)

    def _check_open(self):
        self._check_owner()
        if self._closed or self._closing:
            raise RuntimeError("Application controller is closed")

    @property
    def busy(self) -> bool:
        return bool(self._jobs)

    @property
    def recovery_revision(self) -> int:
        """Owner-thread token for the document shown in a recovery dialog."""
        return self._generation

    @property
    def partial_export_allowed(self) -> bool:
        return self._partial_export_revision == self._generation

    def allow_partial_export(self, reviewed_revision: int):
        self._check_open()
        if self.busy or reviewed_revision != self._generation:
            raise ValueError("The document changed or has running tasks. Review recovery again.")
        if not self.session.entries or not self.session.has_quarantined_pages:
            raise ValueError("Partial export requires both available and unavailable pages")
        self._partial_export_revision = reviewed_revision

    @property
    def can_export(self) -> bool:
        return bool(self.session.entries) and not (
            self._closed
            or self._closing
            or self.busy
            or self.drafts
            or self.errors
            or self.pending_splits
            or self.legacy_recovery
            or any(entry.recovery_required for entry in self.session.entries)
            or (self.session.has_quarantined_pages and not self.partial_export_allowed)
        )

    def export_blockers(self) -> tuple[ExportBlocker, ...]:
        """Detached immutable reasons for every current can_export gate."""
        issues = []
        if self._closed or self._closing:
            issues.append(ExportBlocker("closed", "Application controller is closed"))
        if not self.session.entries:
            message = (
                "No pages are available for export"
                if self.session.has_quarantined_pages
                else "The document has no pages"
            )
            issues.append(ExportBlocker("no_pages", message))
        if not self.partial_export_allowed:
            for page in self.session.quarantined_pages:
                issues.append(
                    ExportBlocker(
                        "quarantined",
                        f"Page {page.position} · {page.name} — {page.reason}",
                        page.entry_id,
                    )
                )
        if self.busy:
            issues.append(
                ExportBlocker("busy", "Document jobs are still running or awaiting publication")
            )
        for identity in sorted(self.drafts):
            issues.append(ExportBlocker("drafts", "Page recipe has unapplied changes", identity))
        for identity, message in sorted(self.errors.items()):
            issues.append(ExportBlocker("errors", f"Page processing failed: {message}", identity))
        for identity in sorted(self.pending_splits):
            issues.append(
                ExportBlocker("pending_splits", "Split position awaits apply or discard", identity)
            )
        for entry in self.session.entries:
            if entry.recovery_required:
                issues.append(
                    ExportBlocker(
                        "unverified_result",
                        "Saved result could not be verified. Review and reprocess this page.",
                        entry.entry_id,
                    )
                )
        known = {entry.entry_id for entry in self.session.entries}
        for identity in sorted(self.legacy_recovery):
            issues.append(
                ExportBlocker(
                    "legacy_recovery",
                    "Unverified legacy edits require explicit review",
                    identity if identity in known else None,
                )
            )
        return tuple(issues)

    @property
    def job_ids(self) -> tuple[str, ...]:
        return tuple(self._jobs)

    def entry(self, entry_id: str) -> CaptureEntry:
        index = self.workspace.index_for_id(entry_id)
        if index is None:
            raise KeyError(f"Unknown page: {entry_id}")
        return self.session.entries[index]

    def _ids(self, identities: Iterable[str] | str) -> tuple[str, ...]:
        chosen = (identities,) if isinstance(identities, str) else tuple(identities)
        for identity in chosen:
            self.entry(identity)
        return self.workspace.targets(chosen)

    def select_pages(self, identities: Iterable[str]):
        self._check_open()
        self.selected_ids = list(self._ids(identities))
        self._persist()

    def stage_source_identity(self, entry_id: str) -> list[object]:
        path = self.entry(entry_id).original_path
        stat = path.stat()
        stamp = (str(path), stat.st_size, stat.st_mtime_ns)
        cached = self._source_identities.get(entry_id)
        if cached is None or cached[0] != stamp:
            # Recovery rebuilds previews via page-set replacement, changing
            # source mtimes. Encoded-content identity survives that operation.
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(128 * 1024), b""):
                    digest.update(chunk)
            cached = stamp, [str(path), stat.st_size, digest.hexdigest()]
            self._source_identities[entry_id] = cached
        return cached[1][:]

    def recipe(self, entry_id: str) -> PageProcessingRequest:
        entry = self.entry(entry_id)
        request = self.drafts.get(entry_id)
        if request is None:
            recipe = (
                entry.committed_processing.recipe
                if entry.committed_processing is not None
                else entry.recovery_recipe
            )
            request = recipe.to_request() if recipe is not None else PageProcessingRequest()
        return ProcessingRecipe.from_request(request).to_request()

    def stage_preview(self, entry_id: str, stage: str):
        entry = self.entry(entry_id)
        request = bind_photo(
            self.recipe(entry_id), entry_id, entry.spread_sources, entry.original_path
        )
        return stage_preview_requests(request, stage)

    def _edit_state(self, entry_id: str) -> _EditState:
        return _EditState(
            ProcessingRecipe.from_request(self.recipe(entry_id)),
            entry_id in self.drafts,
            self.pending_splits.get(entry_id),
            tuple(self.stage_source_identity(entry_id)),
        )

    def _remember_edit(self, entry_id: str, previous: _EditState):
        current_recipe = ProcessingRecipe.from_request(self.recipe(entry_id))
        if (
            previous.recipe == current_recipe
            and previous.had_draft == (entry_id in self.drafts)
            and previous.split_ratio == self.pending_splits.get(entry_id)
        ):
            return
        history = self._edit_history.get(entry_id, ())
        if history and history[-1].source_identity != previous.source_identity:
            history = ()
        self._edit_history[entry_id] = (*history, previous)[-50:]
        self._redo_history.pop(entry_id, None)

    @contextmanager
    def _without_page_history(self, key):
        undo, redo = self._edit_history.pop(key, ()), self._redo_history.pop(key, ())
        try:
            yield
        except Exception:
            if undo:
                self._edit_history[key] = undo
            if redo:
                self._redo_history[key] = redo
            raise

    def _persist_edits(self, edits):
        undo, redo = self._edit_history.copy(), self._redo_history.copy()
        try:
            for identity, previous in edits.items():
                self._remember_edit(identity, previous)
            self._persist(drafts_first=True)
        except Exception:
            self._edit_history, self._redo_history = undo, redo
            raise

    def _can_step(self, entry_id, stack):
        self._check_owner()
        if self._closed or self._closing or self.workspace.index_for_id(entry_id) is None:
            return False
        history = stack.get(entry_id, ())
        if history and history[-1].source_identity != tuple(self.stage_source_identity(entry_id)):
            self._edit_history.pop(entry_id, None)
            self._redo_history.pop(entry_id, None)
            return False
        return bool(history)

    def can_undo(self, entry_id: str) -> bool:
        return self._can_step(entry_id, self._edit_history)

    def can_redo(self, entry_id: str) -> bool:
        return self._can_step(entry_id, self._redo_history)

    def undo_edit(self, entry_id: str) -> bool:
        return self._step_edit(entry_id, self._edit_history, self._redo_history)

    def redo_edit(self, entry_id: str) -> bool:
        return self._step_edit(entry_id, self._redo_history, self._edit_history)

    def _step_edit(self, entry_id, source, destination):
        """Restore settings as pending edits without replacing committed pixels."""
        self._check_open()
        if not self._can_step(entry_id, source):
            return False
        history = source[entry_id]
        previous = history[-1]
        current = self._edit_state(entry_id)
        reverse = destination.get(entry_id, ())
        entry = self.entry(entry_id)
        committed = ProcessingRecipe.from_request(
            entry.committed_processing.recipe.to_request()
            if entry.committed_processing is not None
            else PageProcessingRequest()
        )
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        splits, generation = self.pending_splits.copy(), self._generation
        try:
            if previous.had_draft or previous.recipe != committed:
                self.drafts[entry_id] = previous.recipe.to_request()
            else:
                self.drafts.pop(entry_id, None)
            if previous.split_ratio is None:
                self.pending_splits.pop(entry_id, None)
            else:
                self.pending_splits[entry_id] = previous.split_ratio
            self.errors.pop(entry_id, None)
            self._versions[entry_id] = self._versions.get(entry_id, 0) + 1
            self._generation += 1
            if len(history) > 1:
                source[entry_id] = history[:-1]
            else:
                source.pop(entry_id)
            destination[entry_id] = (*reverse, current)[-50:]
            self._persist(drafts_first=True)
        except Exception:
            source[entry_id] = history
            if reverse:
                destination[entry_id] = reverse
            else:
                destination.pop(entry_id, None)
            self.drafts, self.errors, self._versions = drafts, errors, versions
            self.pending_splits, self._generation = splits, generation
            self._persist(drafts_first=True)
            raise
        self._events.put(
            ControllerEvent("document", "Page recipe and split position restored", entry_id)
        )
        return True

    def _persist(self, *, drafts_first=False):
        known = {entry.entry_id for entry in self.session.entries}
        self.selected_ids = [identity for identity in self.selected_ids if identity in known]
        selected = set(self.selected_ids)
        for entry in self.session.entries:
            entry.selected = entry.entry_id in selected
        pages = self._quarantined_drafts.copy()
        for identity in known.intersection(self.drafts.keys() | self.errors.keys()):
            pages[identity] = {
                "source": self.stage_source_identity(identity),
                "version": self._versions.get(identity, 0),
                "recipe": (
                    ProcessingRecipe.from_request(self.drafts[identity]).to_payload()
                    if identity in self.drafts
                    else None
                ),
                "error": self.errors.get(identity),
            }
        payload = {
            "schemaVersion": 2,
            "pages": pages,
            "history": {
                **self._quarantined_history,
                **encode_history(self._edit_history, self._redo_history, known),
            },
            "splits": {
                **self._quarantined_splits,
                **{
                    identity: {"source": self.stage_source_identity(identity), "ratio": ratio}
                    for identity, ratio in self.pending_splits.items()
                    if identity in known
                },
            },
            "legacyImportDigest": self._legacy_import_digest,
            "legacyRecovery": self.legacy_recovery,
        }
        if drafts_first:
            _atomic_json(self.drafts_path, payload)
        self.session.save_manifest(self.autosave_path)
        if not drafts_first:
            _atomic_json(self.drafts_path, payload)

    def save(self):
        self._check_open()
        self._persist()

    def _check_document_switch(self):
        self._check_open()
        if self.busy:
            raise ValueError("Wait for the current task or cancel it before switching documents")

    def new_project(self):
        self.new_document()

    def save_project_as(self, path: Path):
        self._check_document_switch()
        self._persist()
        save_snapshot(Path(path), self.autosave_path.parent)

    def open_project(self, path: Path):
        self._check_document_switch()
        key = uuid4().hex[:16]
        directory = document_directory(self.state_dir, key)
        directory.mkdir(parents=True, exist_ok=False)
        try:
            load_snapshot(Path(path), directory)
            self._switch_document(key)
        except Exception:
            if self._document_key != key:
                shutil.rmtree(directory, ignore_errors=True)
            raise

    def new_document(self):
        """Checkpoint the current document and activate an independent empty store."""
        self._check_document_switch()
        key = uuid4().hex[:16]
        directory = document_directory(self.state_dir, key)
        directory.mkdir(parents=True, exist_ok=False)
        self._switch_document(key, new=True)

    def reopen_document(self, key: str):
        self._check_document_switch()
        if key not in self.preserved_documents:
            raise ValueError("Choose a preserved document")
        self._switch_document(key)

    def retry_recovery(self):
        """Retry the durable page records, including repairs made since startup."""
        self._check_document_switch()
        self._switch_document(self._document_key)

    def _switch_document(self, key: str, *, new=False):
        switching = key != self._document_key
        preserved = self.preserved_documents.copy()
        if switching:
            self._persist()
            if self.session.has_recoverable_state or self.legacy_recovery:
                entries = self.session.entries
                missing = self.session.quarantined_pages
                name = (
                    entries[0].name
                    if entries
                    else (missing[0].name if missing else "Recovered edits")
                )
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
                preserved[self._document_key] = (
                    f"{name} · {len(entries) + len(missing)} pages · {stamp}"
                )
            preserved.pop(key, None)

        # _open_document binds fresh per-document containers, including its event
        # queue. Keep the live objects (and Undo history) until the index commits.
        previous = vars(self).copy()
        try:
            self._open_document(key, new=new, require_manifest=not new)
            if new:
                self._persist()
            if switching:
                _atomic_json(
                    self.state_dir / "documents.json",
                    {
                        "schemaVersion": 1,
                        "active": key,
                        "preserved": preserved,
                    },
                )
        except BaseException:
            vars(self).update(previous)
            raise
        self._document_key, self.preserved_documents = key, preserved
        self._generation += 1
        self._events.put(
            ControllerEvent("document", "New document" if new else "Document reopened")
        )

    def _restore_drafts(self):
        if not self.drafts_path.exists():
            return
        if self.drafts_path.stat().st_size > MAX_METADATA:
            raise ValueError("Draft recovery file is too large")
        try:
            payload = json.loads(self.drafts_path.read_text(encoding="utf-8"))
            if payload.get("schemaVersion") != 2 or not isinstance(payload.get("pages"), dict):
                raise ValueError("Unsupported draft recovery schema")
        except (ValueError, AttributeError) as exc:
            raise ValueError("Cannot read draft recovery state") from exc
        self._legacy_import_digest = payload.get("legacyImportDigest")
        unresolved = payload.get("legacyRecovery", {})
        if not isinstance(unresolved, dict):
            raise ValueError("Invalid legacy recovery records")
        self.legacy_recovery = unresolved
        missing = self.session.quarantined_entry_ids
        self._quarantined_drafts = {
            k: payload["pages"][k] for k in missing if k in payload["pages"]
        }
        splits = payload.get("splits", {})
        self._quarantined_splits = {k: splits[k] for k in missing if k in splits}
        records = payload.get("history")
        if not isinstance(records, dict):
            records = {}
        self._quarantined_history = {k: records[k] for k in missing if k in records}
        for entry in self.session.entries:
            if entry.entry_id in records:
                key = entry.entry_id
                undo, redo = decode_history(records, key, self.stage_source_identity(key))
                if undo:
                    self._edit_history[key] = undo
                if redo:
                    self._redo_history[key] = redo
            saved = payload["pages"].get(entry.entry_id)
            split = payload.get("splits", {}).get(entry.entry_id)
            if isinstance(split, dict) and split.get("source") == self.stage_source_identity(
                entry.entry_id
            ):
                ratio = split.get("ratio")
                if isinstance(ratio, (int, float)) and math.isfinite(ratio) and 0 < ratio < 1:
                    self.pending_splits[entry.entry_id] = float(ratio)
            if not isinstance(saved, dict) or saved.get("source") != self.stage_source_identity(
                entry.entry_id
            ):
                continue
            try:
                if saved.get("recipe") is not None:
                    self.drafts[entry.entry_id] = ProcessingRecipe.from_payload(
                        saved["recipe"]
                    ).to_request()
                self._versions[entry.entry_id] = max(1, int(saved.get("version", 1)))
                if saved.get("error"):
                    self.errors[entry.entry_id] = str(saved["error"])
            except (ValueError, TypeError, KeyError) as exc:
                self.errors[entry.entry_id] = f"Cannot recover page draft: {exc}"

    def _read_legacy_drafts(self):
        """Verify legacy timestamp identities before restoration rewrites assets."""
        path = self.legacy_drafts_path
        if not path.exists():
            return None, None, {}
        if path.stat().st_size > 4 * 1024 * 1024:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            return {"unreadable": "Legacy sidecar exceeds the recovery size limit"}, digest, {}
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        try:
            payload = json.loads(data)
            if payload.get("schemaVersion") != 1 or not isinstance(payload.get("pages"), dict):
                raise ValueError("Unsupported legacy sidecar schema")
            if not isinstance(payload.get("splits", {}), dict):
                raise ValueError("Invalid legacy split records")
        except (ValueError, TypeError, AttributeError) as exc:
            return {"unreadable": str(exc)}, digest, {}
        trusted = {}
        for identity in payload["pages"].keys() | payload.get("splits", {}).keys():
            records = [
                mapping[identity]
                for mapping in (payload["pages"], payload.get("splits", {}))
                if identity in mapping
            ]
            source = records[0].get("source") if isinstance(records[0], dict) else None
            if not isinstance(source, list) or len(source) != 3:
                continue
            try:
                original = Path(source[0]).resolve()
                original.relative_to(self.autosave_path.parent / "sessions")
                if original.parent.name != identity:
                    continue
                stat = original.stat()
                content = hashlib.sha256(original.read_bytes()).hexdigest()
                stamp = [str(original), stat.st_size, stat.st_mtime_ns]
                stable = [str(original), stat.st_size, content]
                if all(
                    isinstance(record, dict) and record.get("source") in (stamp, stable)
                    for record in records
                ):
                    trusted[identity] = [str(original), stat.st_size, content]
            except (OSError, TypeError, ValueError):
                continue
        return payload, digest, trusted

    def _import_legacy_drafts(self, payload, digest, trusted):
        if payload is not None and (digest is None or digest != self._legacy_import_digest):
            if "unreadable" in payload:
                self.legacy_recovery["sidecar"] = payload
            else:
                for identity in payload["pages"].keys() | payload.get("splits", {}).keys():
                    page, split = (
                        payload["pages"].get(identity),
                        payload.get("splits", {}).get(identity),
                    )
                    try:
                        if trusted.get(identity) != self.stage_source_identity(identity):
                            raise ValueError("Source identity could not be verified")
                        if page is not None:
                            # An existing service draft takes precedence; retain
                            # the conflicting legacy request for explicit review.
                            if identity in self.drafts or identity in self.errors:
                                raise ValueError(
                                    "Existing controller changes conflict with legacy draft"
                                )
                            request = ProcessingRecipe.from_payload(page["recipe"]).to_request()
                            self.drafts[identity] = request
                            self._versions[identity] = self._versions.get(identity, 0) + 1
                        if split is not None:
                            ratio = split.get("ratio")
                            if (
                                not isinstance(ratio, (int, float))
                                or not math.isfinite(ratio)
                                or not 0 < ratio < 1
                            ):
                                raise ValueError("Invalid legacy split ratio")
                            self.pending_splits[identity] = float(ratio)
                    except (KeyError, ValueError, TypeError, AttributeError) as exc:
                        self.legacy_recovery[identity] = {
                            "page": page,
                            "split": split,
                            "reason": str(exc),
                        }
                if payload["pages"] or payload.get("splits"):
                    self._events.put(
                        ControllerEvent(
                            "recovery",
                            "Legacy pending edits recovered; review recipes and split positions before export",
                            {
                                "draft_ids": tuple(self.drafts),
                                "split_positions": self.pending_splits.copy(),
                            },
                        )
                    )
            self._legacy_import_digest = digest
            # The legacy file is never rewritten, renamed or deleted.
            self._persist(drafts_first=True)
        if self.legacy_recovery:
            self._events.put(
                ControllerEvent(
                    "recovery",
                    f"Unverified legacy edits retained in {self.legacy_drafts_path}; export blocked until reviewed",
                    self.legacy_recovery.copy(),
                )
            )
        elif self.pending_splits:
            self._events.put(
                ControllerEvent(
                    "recovery",
                    "Recovered split positions await split_page or discard_drafts",
                    self.pending_splits.copy(),
                )
            )

    def discard_legacy_recovery(self):
        """Explicitly acknowledge unverified legacy edits; retain the old file."""
        self._check_open()
        self.legacy_recovery.clear()
        self._generation += 1
        self._persist(drafts_first=True)

    def legacy_recovery_details(self) -> dict:
        """JSON-compatible records for a recovery banner/details dialog."""
        return {
            "path": str(self.legacy_drafts_path),
            "records": json.loads(json.dumps(self.legacy_recovery)),
            "pending_splits": self.pending_splits.copy(),
        }

    def archive_legacy_recovery(self) -> Path:
        """Durably archive the unchanged original before acknowledging records."""
        self._check_open()
        data = self.legacy_drafts_path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if self._legacy_import_digest is not None and digest != self._legacy_import_digest:
            raise ValueError("Legacy recovery file changed; reopen the document before archiving")
        archive = self.state_dir / f"legacy-drafts-archive-{uuid4().hex}.json"
        with archive.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        self.discard_legacy_recovery()
        self._events.put(
            ControllerEvent("recovery", f"Legacy records archived at {archive}", archive)
        )
        return archive

    def set_stage_recipe(self, entry_id: str, request: PageProcessingRequest):
        """Save a detached recipe, recording a changed recipe for per-page Undo."""
        self._save_recipe_drafts({entry_id: request})

    def keep_full_source(self, entry_id: str):
        """Record a deliberate full frame even when no automatic crop was found."""
        self.set_stage_recipe(
            entry_id,
            replace(self.recipe(entry_id), perspective_points=None, full_source_confirmed=True),
        )

    def set_output_style(self, identities: Iterable[str], postprocess_name: str):
        """Apply a preset with one durable batch save, respecting existing paper sizes."""
        self._check_open()
        if postprocess_name not in ("None", "Clean Text", "Book", "Black and White"):
            raise ValueError(f"Unknown output style: {postprocess_name}")
        chosen = self._ids(identities)
        if not chosen or set(chosen).intersection(self.pending_splits):
            raise ValueError("Select pages without pending splits before applying a style")
        requests = {}
        for identity in chosen:
            request = self.recipe(identity)
            settings = request.preprocess_settings
            if settings and postprocess_name != "Black and White":
                # A prior manual threshold would silently turn both colour and
                # continuous-tone output into a binary image.
                settings = replace(settings, apply_threshold=False, binarization_method="none")
            layout = request.page_layout
            if postprocess_name == "Book" and layout == PAGE_LAYOUT_NONE:
                layout = PAGE_LAYOUT_A5
            requests[identity] = replace(
                request,
                postprocess_name=postprocess_name,
                preprocess_settings=settings,
                page_layout=layout,
            )
        self._save_recipe_drafts(requests)

    def _save_recipe_drafts(self, requests: dict[str, PageProcessingRequest]):
        self._check_open()
        detached = {
            identity: ProcessingRecipe.from_payload(
                ProcessingRecipe.from_request(request).to_payload()
            ).to_request()
            for identity, request in requests.items()
        }
        edits = {identity: self._edit_state(identity) for identity in detached}
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        generation = self._generation
        try:
            self.drafts.update(detached)
            for identity in detached:
                self._versions[identity] = self._versions.get(identity, 0) + 1
                self.errors.pop(identity, None)
            self._generation += 1
            self._persist_edits(edits)
        except Exception:
            self.drafts, self.errors, self._versions = drafts, errors, versions
            self._generation = generation
            self._persist(drafts_first=True)
            raise
        self._events.put(
            ControllerEvent(
                "document",
                "Page settings saved as pending changes",
                next(iter(edits)) if len(edits) == 1 else tuple(edits),
            )
        )

    def discard_drafts(self, identities: Iterable[str]):
        """Discard pending state, retaining each page's recipe/marker for Undo.

        A successful discard records one step per page with a draft or split
        marker. Clearing only errors/recovery records creates no recipe step.
        Save failures restore pending state and guards without changing history.
        """
        self._check_open()
        chosen = self._ids(identities)
        edits = {
            identity: self._edit_state(identity)
            for identity in chosen
            if identity in self.drafts or identity in self.pending_splits
        }
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        splits, recovery = self.pending_splits.copy(), self.legacy_recovery.copy()
        generation = self._generation
        try:
            for identity in chosen:
                self.drafts.pop(identity, None)
                self.errors.pop(identity, None)
                self.pending_splits.pop(identity, None)
                self.legacy_recovery.pop(identity, None)
                self._versions[identity] = self._versions.get(identity, 0) + 1
            self._generation += 1
            self._persist_edits(edits)
        except Exception:
            self.drafts, self.errors, self._versions = drafts, errors, versions
            self.pending_splits, self.legacy_recovery = splits, recovery
            self._generation = generation
            self._persist(drafts_first=True)
            raise
        self._events.put(ControllerEvent("document", "Pending page changes discarded", chosen))

    def discard_changes(self, identities: Iterable[str]):
        """Discard failed/pending recipes, keeping durable current images."""
        self.discard_drafts(identities)

    def set_split_ratio(self, entry_id: str, ratio: float):
        """Persist an unapplied split marker; split/discard explicitly resolves it."""
        self._check_open()
        self.entry(entry_id)
        ratio = float(ratio)
        if not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError("Split ratio must be finite and strictly between zero and one")
        edit = self._edit_state(entry_id)
        previous = self.pending_splits.copy()
        versions, generation = self._versions.copy(), self._generation
        try:
            self.pending_splits[entry_id] = ratio
            self._versions[entry_id] = self._versions.get(entry_id, 0) + 1
            self._generation += 1
            self._persist_edits({entry_id: edit})
        except Exception:
            self.pending_splits, self._versions = previous, versions
            self._generation = generation
            self._persist(drafts_first=True)
            raise
        self._events.put(
            ControllerEvent("document", "Split position saved; awaiting apply or discard", entry_id)
        )

    def set_split_position(self, entry_id: str, ratio: float):
        """Public shell command; changing the marker invalidates pending splits."""
        self.set_split_ratio(entry_id, ratio)

    def reset_stage(self, entry_id: str, stage: str):
        self._check_open()
        definition = stage_definition(stage)
        if not definition.request_fields:
            raise ValueError(f"{stage} has no resettable recipe settings")
        defaults = PageProcessingRequest(
            orientation_method="auto",
            deskew_method="hybrid",
            dewarp_method="auto",
            shadow_method="auto",
        )
        if stage == "boundary":
            entry = self.entry(entry_id)
            proposal = entry.automatic_contour
            backend = entry.automatic_backend
            source = entry.original_image
            if proposal is None:
                # Older applied contours may be manual or measured on a baked
                # source. Obtain fresh evidence in the editable source frame.
                from uniscan.core.scanner_adapter import scan_with_document_detector

                detection = scan_with_document_detector(
                    source,
                    proposal_only=True,
                    backends=DEFAULT_ACTIVE_DOCUMENT_BACKENDS,
                )
                if not detection.detected or detection.contour is None:
                    raise ValueError("No trusted boundary proposal; detect or edit corners first")
                proposal = detection.contour
                backend = detection.backend
            if unsafe_crop_axis(proposal):
                raise ValueError(
                    "The suggested boundary may turn the page sideways. Check the corners."
                )
            if crop_excludes_content(source, proposal):
                raise ValueError(
                    "Content outside the suggested boundary. Keep the full source or adjust the corners."
                )
            defaults.perspective_points = tuple(map(tuple, proposal.tolist()))
            request = override_stage_request(self.recipe(entry_id), defaults, stage)
            previous = entry.automatic_contour, entry.automatic_backend
            entry.automatic_contour, entry.automatic_backend = proposal, backend
            try:
                self.set_stage_recipe(entry_id, request)
            except Exception:
                entry.automatic_contour, entry.automatic_backend = previous
                self._persist(drafts_first=True)
                raise
            return
        self.set_stage_recipe(
            entry_id, override_stage_request(self.recipe(entry_id), defaults, stage)
        )

    def disable_stage(self, entry_id: str, stage: str):
        self._check_open()
        if not stage_definition(stage).request_fields:
            raise ValueError(f"{stage} has no disableable recipe settings")
        self.set_stage_recipe(
            entry_id,
            override_stage_request(
                self.recipe(entry_id),
                PageProcessingRequest(),
                stage,
            ),
        )

    def _add(self, create: Callable[[], CaptureEntry], added: list[CaptureEntry]):
        entry = create()
        added.append(entry)
        return entry

    def add_images(
        self, items: list[tuple[str, np.ndarray]], *, detect_document: bool = False
    ) -> list[CaptureEntry] | str:
        """Add raw pages immediately, or return an import job for boundary detection."""
        self._check_open()
        for name, _image in items:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Page name must be nonempty")
        if detect_document:
            frames = [(name, image.copy()) for name, image in items]
            return self._submit(
                "import",
                lambda job, progress: self._stage_acquisition(
                    frames,
                    job,
                    progress,
                ),
            )
        added = []
        previous_selection = self.selected_ids[:]
        generation = self._generation
        try:
            for name, image in items:
                self._add(lambda: self.session.add_image(name=name, image=image), added)
            self._generation += 1
            self._persist()
        except Exception:
            for entry in added:
                self.session.remove_entry(entry.entry_id)
            self.selected_ids = previous_selection
            self._generation = generation
            self._persist()
            raise
        self._events.put(
            ControllerEvent(
                "document", f"Added {_page_count(len(added))}", tuple(e.entry_id for e in added)
            )
        )
        return added

    def replace_source(
        self, entry_id: str, image: np.ndarray, *, detect_document: bool = False
    ) -> str | None:
        """Replace immediately, or stage an automatic retake tied to this page version."""
        self._check_open()
        entry = self.entry(entry_id)
        if detect_document:
            snapshot = _Snapshot(
                entry_id,
                entry.revision,
                self._versions.get(entry_id, 0),
                entry.original_path,
                entry.current_path,
                self.recipe(entry_id),
                tuple(self.stage_source_identity(entry_id)),
            )
            frames = [(entry.name, image.copy())]
            return self._submit(
                "retake",
                lambda job, progress: self._stage_acquisition(
                    frames,
                    job,
                    progress,
                ),
                snapshots=(snapshot,),
            )
        self._replace_acquired_source(entry, image)

    def _replace_acquired_source(self, entry, image, proposal: _Retake | None = None):
        entry_id = entry.entry_id
        previous = self.recipe(entry_id)
        request = self._without_source_geometry(previous)
        pristine = entry.committed_processing is None and entry_id not in self.drafts
        # Coordinates from a manual crop belong to the old source. Carry a crop
        # forward only if the old recipe was using its detector's proposal.
        auto_crop = (
            previous.perspective_points is not None
            and entry.automatic_contour is not None
            and np.array_equal(previous.perspective_points, entry.automatic_contour)
        )
        if (
            proposal is not None
            and auto_crop
            and not proposal.needs_review
            and proposal.contour is not None
        ):
            request = replace(
                request, perspective_points=tuple(map(tuple, proposal.contour.tolist()))
            )
        backup = replace(entry)
        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        splits = self.pending_splits.copy()
        generation = self._generation
        with tempfile.TemporaryDirectory(
            prefix="retake-", dir=self.state_dir / "jobs"
        ) as temporary:
            root = Path(temporary)
            for name, path in (
                ("raw", entry.raw_path),
                ("original", entry.original_path),
                ("current", entry.current_path),
            ):
                self.session.store.snapshot_image(path, root / f"{name}.png")
            try:
                self.session.replace_entry_image(
                    entry_id,
                    original_image=image,
                    raw_image=image,
                    contour=proposal.contour if proposal else None,
                    backend=proposal.backend if proposal else None,
                    crop_state=proposal.crop_state if proposal else None,
                    needs_review=proposal.needs_review if proposal else True,
                    review_reasons=proposal.review_reasons if proposal else (),
                )
                if proposal is None or not pristine:
                    self.drafts[entry_id] = request
                self.errors.pop(entry_id, None)
                self.pending_splits.pop(entry_id, None)
                self._versions[entry_id] = self._versions.get(entry_id, 0) + 1
                self._generation += 1
                # The last surviving leaf may be retaken. A failed checkpoint
                # must still be able to reference every archived ancestor.
                with self.session.edit_reading_order(
                    retain=(parent.entry_id for parent in backup.spread_sources)
                ):
                    with self._without_page_history(entry_id):
                        self._persist(drafts_first=True)
            except Exception:
                self.session.store.replace_page_set(
                    entry_id,
                    raw_image=_read(root / "raw.png"),
                    original_image=_read(root / "original.png"),
                    current_image=_read(root / "current.png"),
                )
                for field in fields(CaptureEntry):
                    setattr(entry, field.name, getattr(backup, field.name))
                self.drafts, self.errors, self._versions = drafts, errors, versions
                self.pending_splits = splits
                self._generation = generation
                self._persist(drafts_first=True)
                raise
        self._events.put(ControllerEvent("document", "Replacement source saved", entry_id))

    @staticmethod
    def _without_source_geometry(request):
        return replace(
            request,
            photo_disabled=(),
            photo_input=None,
            perspective_points=None,
            full_source_confirmed=False,
            dewarp_model=None,
            dewarp_already_applied=False,
            deskew_angle_degrees=None,
            deskew_method="none" if request.deskew_method == "manual" else request.deskew_method,
            shadow_protected_region=None,
        )

    def split_page(self, entry_id: str, ratio: float) -> str:
        """Split boundary-stage input in a worker; poll atomically replaces its row.

        The fraction is measured from the left, after perspective and before
        orientation/cleanup. Child sources have new IDs; downstream settings
        remain pending and coordinate-dependent overrides are cleared.
        """
        self._check_open()
        ratio = float(ratio)
        if not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError("Split ratio must be finite and strictly between zero and one")
        entry = self.entry(entry_id)
        request = self.recipe(entry_id)
        snapshot = _Snapshot(
            entry_id,
            entry.revision,
            self._versions.get(entry_id, 0),
            entry.original_path,
            entry.current_path,
            request,
            tuple(self.stage_source_identity(entry_id)),
        )
        store = self.session.store
        raw_path = entry.raw_path
        name, parents = entry.name, entry.spread_sources
        request = bind_photo(request, entry_id, parents, entry.original_path)

        def worker(job, progress):
            root = Path(job.directory.name)
            source = root / "source.png"
            store.snapshot_image(snapshot.source_path, source)
            raw = store.snapshot_image(raw_path, root / "raw.png")
            before = stage_preview_requests(request, "spread").input
            before = replace(before, cancel_cb=job.cancel.is_set, stage_cache=self.processing_cache)
            image = process_document_page(_read(source), before).image
            if image.shape[1] < 2:
                raise ValueError("Page must have at least two columns to split")
            column = max(1, min(image.shape[1] - 1, round(image.shape[1] * ratio)))

            def half(side, pixels):
                if job.cancel.is_set():
                    raise RuntimeError("Split cancelled")
                return CaptureEntry.from_raw_and_warped(
                    name=f"{name} [{side}]",
                    raw_image=pixels,
                    warped_image=pixels,
                    contour=None,
                    backend=None,
                    crop_state="applied",
                    store=store,
                    staging_root=root,
                )

            left = half("L", image[:, :column])
            right = half("R", image[:, column:])
            _link_spread(entry_id, name, raw, left, right, parents)
            progress("Split prepared; awaiting document commit")
            return _Split(snapshot, left, right, self._without_source_geometry(request))

        return self._submit("split", worker, snapshots=(snapshot,))

    @contextmanager
    def _replace_spread_rows(self, removed, added):
        """Keep both checkpoints and the previous rows usable until the journal commits."""
        old_ids = tuple(e.entry_id for e in removed)
        store = self.session.store
        directory = self.autosave_path.parent
        if not self.drafts_path.exists():
            self._persist()  # First edit of a standalone pre-controller session.
        selection = self.selected_ids[:]
        drafts, errors = self.drafts.copy(), self.errors.copy()
        splits, versions = self.pending_splits.copy(), self._versions.copy()
        with self.session.edit_reading_order(retain=old_ids):
            try:
                prepare_processing(directory, store, old_ids)
                yield
                after = old_ids[0]
                for page in added:
                    if not self.session.insert_entry_after(after, page):
                        raise RuntimeError("Cannot insert spread page")
                    after = page.entry_id
                for identity in old_ids:
                    self.session.remove_entry(identity)
                    self.drafts.pop(identity, None)
                    self.errors.pop(identity, None)
                    self.pending_splits.pop(identity, None)
                    self._versions[identity] = self._versions.get(identity, 0) + 1
                selected = set(selection)
                if selected.intersection(old_ids):
                    selected.update(e.entry_id for e in added)
                self.selected_ids = list(self.workspace.targets(selected))
                self._persist(drafts_first=True)
                finish_processing(directory, store, old_ids)
            except Exception:
                self.selected_ids = selection
                self.drafts, self.errors = drafts, errors
                self.pending_splits, self._versions = splits, versions
                try:
                    recover_processing(directory, store)
                except Exception:
                    self._batch_recovery_failed = True
                    self.close()
                    raise
                raise
        for identity in old_ids:
            self._edit_history.pop(identity, None)
            self._redo_history.pop(identity, None)
            self._source_identities.pop(identity, None)
        self._generation += 1

    def _publish_split(self, split: _Split, job_dir: Path) -> tuple[str, ...]:
        if not self._fresh(split.snapshot):
            return ()
        source = self.entry(split.snapshot.entry_id)
        store = self.session.store
        children = (split.left, split.right)
        spread = split.left.spread_sources[0]
        store.check_raw(source.entry_id, spread.digest)
        adopted = []
        try:
            with self._replace_spread_rows((source,), children):
                for child in children:
                    child.paths = store.adopt_page(job_dir, child.entry_id)
                    adopted.append(child.entry_id)
                    store.check_raw(child.entry_id, dict(spread.children)[child.entry_id])
                    self.drafts[child.entry_id] = ProcessingRecipe.from_request(
                        split.request
                    ).to_request()
                    self._versions[child.entry_id] = 1
        except Exception:
            if not self._batch_recovery_failed:
                for identity in adopted:
                    store.remove_page(identity)
                    self._source_identities.pop(identity, None)
            raise
        return tuple(adopted)

    def can_restore_spread(self, entry_id: str) -> bool:
        """Whether the idle document has a restorable split for this live page."""
        self._check_owner()
        if self._closed or self._closing or self.busy:
            return False
        try:
            entry = self.entry(entry_id)
            siblings = self.session.spread_siblings(entry)
            if not siblings or any(e.entry_id in self.legacy_recovery for e in siblings):
                return False
            self.session.store.check_raw(entry.spread_sources[0].entry_id)
        except (KeyError, OSError, RuntimeError, ValueError):
            return False
        return True

    def append_original_spread(self, entry_id: str) -> str:
        """Create a fresh editable copy without replacing either finished leaf."""
        self._check_open()
        if not self.can_restore_spread(entry_id):
            raise ValueError("The original spread is unavailable")
        source = self.entry(entry_id).spread_sources[0]
        store = self.session.store

        def worker(job, progress):
            with store.locked_page_paths(source.entry_id) as paths:
                snapshot = store.snapshot_image(paths.raw, Path(job.directory.name) / "spread.png")
            if store.image_digest(snapshot, verify_png=True) != source.digest:
                raise ValueError("The original spread has changed")
            return self._stage_acquisition(
                [(source.name, _read(snapshot))], job, progress, detect_document=False
            )

        return self._submit("import", worker)

    def restore_spread(self, entry_id: str) -> str:
        """Replace this split's surviving leaves with its full input, returning its ID.

        The first surviving leaf determines the position. Edits on the replaced
        leaves are discarded. A retaken page is no longer a leaf of this split.
        """
        self._check_open()
        if not self.can_restore_spread(entry_id):
            raise ValueError("This spread cannot be restored in the current document state")
        entry = self.entry(entry_id)
        siblings = self.session.spread_siblings(entry)
        source, *parents = entry.spread_sources
        store = self.session.store
        for sibling in siblings:
            store.check_raw(sibling.entry_id, dict(source.children)[sibling.entry_id])
        restored = CaptureEntry(
            name=source.name,
            store=store,
            paths=store.paths_for_entry(source.entry_id),
            entry_id=source.entry_id,
            spread_sources=tuple(parents),
            needs_review=True,
            review_reasons=("spread_restored",),
        )
        with self._replace_spread_rows(siblings, (restored,)):
            restored.paths = store.restore_spread(source.entry_id, source.digest)
        for sibling in siblings:
            store.remove_page(sibling.entry_id)
        self._events.put(ControllerEvent("document", "Original spread restored", source.entry_id))
        return source.entry_id

    def delete_pages(self, identities: Iterable[str]) -> int:
        self._check_open()
        chosen = self._ids(identities)
        for identity in chosen:
            self.session.remove_entry(identity)
            self.drafts.pop(identity, None)
            self.errors.pop(identity, None)
            self.pending_splits.pop(identity, None)
            self.legacy_recovery.pop(identity, None)
            self._versions[identity] = self._versions.get(identity, 0) + 1
        self._generation += 1
        self._persist()
        for identity in chosen:
            self._edit_history.pop(identity, None)
            self._redo_history.pop(identity, None)
        self._events.put(ControllerEvent("document", f"Deleted {_page_count(len(chosen))}", chosen))
        return len(chosen)

    def reorder(self, identities: Iterable[str], target: str, after: bool = False) -> bool:
        self._check_open()
        chosen = self._ids(identities)
        self.entry(target)
        moved = self.session.reorder_entries(chosen, target, place_after=after)
        if moved:
            self._generation += 1
            self._persist()
            self._events.put(ControllerEvent("document", "Page order changed", chosen))
        return moved

    def _submit(self, kind: str, worker: Callable, *, snapshots=(), output=None) -> str:
        identity = uuid4().hex
        job = _Job(
            kind,
            threading.Event(),
            tempfile.TemporaryDirectory(prefix="j-", dir=self.state_dir / "jobs"),
            tuple(snapshots),
            self._generation,
            output=output,
        )
        self._jobs[identity] = job

        def progress(message, result=None):
            self._events.put(ControllerEvent("progress", str(message), result, identity))

        def completed(future):
            try:
                self._events.put(_Done(identity, future.result()))
            except BaseException as exc:
                self._events.put(_Done(identity, error=exc))

        def run():
            self._events.put(
                ControllerEvent("started", f"{kind.capitalize()} started", job_id=identity)
            )
            return worker(job, progress)

        try:
            job.future = self._executor.submit(run)
            job.future.add_done_callback(completed)
        except BaseException:
            self._jobs.pop(identity)
            job.directory.cleanup()
            raise
        return identity

    def _stage_acquisition(
        self, items, job, progress, *, detect_document=True, split_spreads=False
    ):
        options = PipelineOptions(
            detect_document=detect_document,
            detect_proposal_only=detect_document and not split_spreads,
            two_page_mode=split_spreads,
            rectify_split_pages=False,
            detector_backends=DEFAULT_ACTIVE_DOCUMENT_BACKENDS,
        )
        imported = []
        root = Path(job.directory.name)
        for name, image in items:
            if job.cancel.is_set():
                raise RuntimeError("Import cancelled")
            pages = process_loaded_items(
                [(name, image)], options=options, cancel_cb=job.cancel.is_set
            )
            split = split_spreads and any(page.spread_detected for page in pages)
            if split and (len(pages) != 2 or not all(page.spread_detected for page in pages)):
                raise ValueError(f"Incomplete spread split: {name}")
            for page in pages:
                if job.cancel.is_set():
                    raise RuntimeError("Import cancelled")
                # Keep the entire editable source for single pages mixed into
                # a book. Only a genuine split has already changed its frame.
                contour = None if split else page.contour
                backend = page.backend if contour is not None else None
                crop_state = "proposed" if contour is not None else ("applied" if split else "none")
                if job.kind == "retake":
                    raw_path = root / "retake.png"
                    _write(raw_path, page.raw)
                    imported.append(
                        _Retake(
                            raw_path,
                            contour,
                            backend,
                            crop_state,
                            page.needs_review,
                            page.review_reasons,
                        )
                    )
                else:
                    imported.append(
                        CaptureEntry.from_raw_and_warped(
                            name=page.name,
                            raw_image=page.raw,
                            warped_image=page.warped if split else page.raw,
                            contour=contour,
                            backend=backend,
                            crop_state=crop_state,
                            needs_review=page.needs_review,
                            review_reasons=page.review_reasons,
                            store=self.session.store,
                            staging_root=root,
                        )
                    )
            if split:
                if job.cancel.is_set():
                    raise RuntimeError("Import cancelled")
                identity = uuid4().hex
                raw = self.session.store.prepare_spread(root, identity, image)
                _link_spread(identity, name, raw, imported[-2], imported[-1])
            progress(f"Loaded {name}", len(imported))
        return imported

    def import_paths(
        self,
        paths: Iterable[Path],
        pdf_dpi: int = 300,
        split_spreads: bool = False,
        *,
        detect_document: bool = True,
        photo_groups: Iterable[tuple[Path | None, int]] | None = None,
        photo_placed: bool = False,
    ) -> str:
        self._check_open()
        if int(pdf_dpi) <= 0:
            raise ValueError("PDF import DPI must be positive")
        sources = tuple(Path(path) for path in paths)
        if not sources:
            raise ValueError("No import paths")
        # Each photograph contributes one proof or two cuts. None denotes
        # a photograph opened directly, which already has its original.
        groups = tuple(photo_groups) if photo_groups is not None else None
        if groups is not None and (
            split_spreads
            or any(count not in (1, 2) for _, count in groups)
            or sum(count for _, count in groups) != len(sources)
        ):
            raise ValueError("Invalid photograph groups")

        def worker(job, progress):
            if groups is not None:
                originals = [path for path, _ in groups if path is not None]
                register_import_sources(
                    self.state_dir, [*sources, *originals], write_json=_atomic_json
                )
                imported = []
                offset = 0
                for original, count in groups:
                    items = iter_input_items(
                        sources[offset : offset + count],
                        pdf_dpi=int(pdf_dpi),
                        cancel_cb=job.cancel.is_set,
                    )
                    pages = self._stage_acquisition(items, job, progress, detect_document=False)
                    offset += count
                    if original is not None:
                        if len(pages) != count:
                            raise ValueError(f"Unexpected proof count for {original}")
                        if job.cancel.is_set():
                            raise RuntimeError("Import cancelled")
                        image = imread_unicode(original)
                        if image is None:
                            raise ValueError(f"Cannot read original photograph: {original}")
                        identity = uuid4().hex
                        store = self.session.store
                        raw = store.prepare_spread(Path(job.directory.name), identity, image)
                        del image
                        children = tuple(
                            sorted((p.entry_id, store.image_digest(p.raw_path)) for p in pages)
                        )
                        source = SpreadSource(
                            identity,
                            original.name,
                            store.image_digest(raw, verify_png=True),
                            children,
                            photo_order=() if photo_placed else tuple(p.entry_id for p in pages),
                        )
                        for page in pages:
                            page.spread_sources = (source,)
                    imported.extend(pages)
                return imported
            expanded = []
            for path in sources:
                expanded.extend(list_supported_in_folder(path) if path.is_dir() else [path])
            if not expanded:
                raise ValueError("No supported images or PDFs in import sources")
            register_import_sources(self.state_dir, expanded, write_json=_atomic_json)
            items = iter_input_items(expanded, pdf_dpi=int(pdf_dpi), cancel_cb=job.cancel.is_set)
            return self._stage_acquisition(
                items, job, progress, detect_document=detect_document, split_spreads=split_spreads
            )

        return self._submit("import", worker)

    def process_pages(
        self,
        identities: Iterable[str] | None = None,
        automatic: bool = False,
        *,
        book: bool = False,
    ) -> str:
        from uniscan.application.page_workers import page_slot, run_pages

        self._check_open()
        chosen = self._ids(self.selected_ids if identities is None else identities)
        if not chosen:
            raise ValueError("No pages selected for processing")
        if set(chosen).intersection(self.pending_splits):
            raise ValueError(
                "Recovered split position awaits split_page or explicit discard_drafts"
            )
        snapshots = []
        planned_drafts = {}
        for identity in chosen:
            entry = self.entry(identity)
            request = self.recipe(identity)
            if (
                (automatic or book)
                and entry.committed_processing is None
                and not entry.recovery_required
                and identity not in self.drafts
            ):
                request = replace(
                    request,
                    orientation_method="auto",
                    deskew_method="hybrid",
                    dewarp_method="auto",
                    shadow_method="auto",
                )
                if book:
                    request = replace(request, postprocess_name="Book", page_layout=PAGE_LAYOUT_A5)
                if entry.automatic_contour is not None and not entry.needs_review:
                    request.perspective_points = tuple(map(tuple, entry.automatic_contour.tolist()))
            recipe = ProcessingRecipe.from_payload(
                ProcessingRecipe.from_request(request).to_payload()
            )
            planned_drafts[identity] = recipe.to_request()
            snapshots.append(
                _Snapshot(
                    identity,
                    entry.revision,
                    self._versions.get(identity, 0) + 1,
                    entry.original_path,
                    entry.current_path,
                    bind_photo(
                        recipe.to_request(), identity, entry.spread_sources, entry.original_path
                    ),
                    tuple(self.stage_source_identity(identity)),
                )
            )
        store = self.session.store
        cache = self.processing_cache

        def worker(job, progress):
            root = Path(job.directory.name)
            processed = {}
            batch = BookLayoutBatch()
            staging_lock = threading.Lock()
            deferred = {}

            def prepare(snapshot, request, diagnostics, pixels):
                committed = CommittedPageProcessing.from_result(request, diagnostics, pixels)
                prepared = store.prepare_current(root / snapshot.entry_id, pixels)
                if (
                    CommittedPageProcessing.fingerprint_image(_read(prepared.current))
                    != committed.current_fingerprint
                ):
                    raise RuntimeError(
                        "Staged processing pixels do not match their committed recipe"
                    )
                return _Processed(snapshot, prepared, committed)

            def needs_profile(snapshot):
                return (
                    len(job.snapshots) > 1
                    and snapshot.request.postprocess_name == "Book"
                    and snapshot.request.page_layout in FIXED_LAYOUTS
                )

            def process(number, snapshot, cancelled):
                source, previous = root / f"{number}-source.png", root / f"{number}-previous.png"
                try:
                    store.snapshot_image(snapshot.source_path, source)
                    store.snapshot_image(snapshot.current_path, previous)
                except FileNotFoundError as exc:
                    # A split or deletion can remove the directory while this
                    # batch is queued. The owner checks whether the page is
                    # obsolete before treating a missing input as a failure.
                    return exc
                request = replace(
                    snapshot.request,
                    cancel_cb=cancelled,
                    stage_cache=cache,
                    source_fingerprint=None,
                    docshadow_gain=self.docshadow_gain,
                )
                book_page = needs_profile(snapshot)
                first_pass = before_layout(request) if book_page else request
                memory_source = (
                    first_pass.photo_input.path
                    if first_pass.photo_disabled and first_pass.photo_input
                    else source
                )
                with page_slot(memory_source, first_pass, cancelled):
                    result = process_document_page(_read(source), first_pass)
                    if cancelled():
                        raise RuntimeError("Processing cancelled")
                    if book_page:
                        # The raw-file quota is shared. Only staging needs serialization.
                        with staging_lock:
                            leaf = batch.stage(root / f"{number}-clean.png", result.image, request)
                            deferred[number] = (leaf, snapshot, request, result.diagnostics, source)
                        return None
                    return prepare(snapshot, request, result.diagnostics, result.image)

            def collect(number, outcome):
                snapshot = job.snapshots[number]
                if isinstance(outcome, FileNotFoundError):
                    job.missing_inputs.append((snapshot, outcome))
                    return
                if outcome is not None:
                    processed[snapshot.entry_id] = outcome
                progress(f"Processing page {number + 1} of {len(job.snapshots)}", snapshot.entry_id)

            run_pages(job.snapshots, process, collect, job.cancel)
            # The common scale depends on the full group. Restore document order
            # before applying the profile associated with each individual file.
            profiles = dict(batch.profiles())
            for index, number in enumerate(sorted(deferred), 1):
                if job.cancel.is_set():
                    raise RuntimeError("Processing cancelled")
                leaf, snapshot, request, diagnostics, source = deferred[number]
                profile = profiles[leaf]
                request = replace(request, book_profile=profile)
                with page_slot(source, request, job.cancel.is_set):
                    image, layout, elapsed = place_leaf(leaf, request, profile)
                    diagnostics = replace(
                        diagnostics,
                        layout=layout,
                        book_warnings=diagnostics.book_warnings + layout.warnings,
                        stage_durations_ms={**diagnostics.stage_durations_ms, "layout": elapsed},
                    )
                    processed[snapshot.entry_id] = prepare(snapshot, request, diagnostics, image)
                    del image
                progress(f"Laying out page {index} of {len(deferred)}", snapshot.entry_id)
            return [processed[s.entry_id] for s in job.snapshots if s.entry_id in processed]

        drafts, errors, versions = self.drafts.copy(), self.errors.copy(), self._versions.copy()
        generation = self._generation
        try:
            self.drafts.update(planned_drafts)
            for snapshot in snapshots:
                identity = snapshot.entry_id
                self._versions[identity] = snapshot.version
                self.errors.pop(identity, None)
            self._generation += 1
            self._persist(drafts_first=True)
            return self._submit("process", worker, snapshots=snapshots)
        except Exception:
            self.drafts, self.errors, self._versions = drafts, errors, versions
            self._generation = generation
            self._persist(drafts_first=True)
            raise

    def _same_revision(self, snapshot: _Snapshot) -> bool:
        index = self.workspace.index_for_id(snapshot.entry_id)
        return (
            index is not None
            and self.session.entries[index].revision == snapshot.revision
            and (self._versions.get(snapshot.entry_id, 0) == snapshot.version)
        )

    def _fresh(self, snapshot: _Snapshot) -> bool:
        if not self._same_revision(snapshot):
            return False
        try:
            return tuple(self.stage_source_identity(snapshot.entry_id)) == snapshot.source_identity
        except FileNotFoundError:
            return False

    def _publish_processed(self, processed: list[_Processed], job_dir: Path) -> tuple[str, ...]:
        fresh = [page for page in processed if self._fresh(page.snapshot)]
        if not fresh:
            return ()

        backups = {}
        previous_drafts, previous_errors = self.drafts.copy(), self.errors.copy()
        generation = self._generation
        directory = self.autosave_path.parent
        identities = tuple(page.snapshot.entry_id for page in fresh)
        try:
            prepare_processing(directory, self.session.store, identities)
            for page in fresh:
                identity = page.snapshot.entry_id
                entry = self.entry(identity)
                backups[identity] = replace(entry)
                previous_warnings = (
                    set(entry.committed_processing.diagnostics.get("book_warnings", ()))
                    if entry.committed_processing
                    else set()
                )
                self.session.store.adopt_current(identity, page.prepared, job_dir)
                entry.revision += 1
                entry.committed_processing = page.committed
                entry.clear_recovery()
                request = page.committed.recipe.to_request()
                if request.perspective_points is not None:
                    if entry.automatic_contour is not None:
                        entry.detected_contour = entry.automatic_contour.copy()
                        entry.detected_backend = entry.automatic_backend
                    elif entry.detected_contour is None or entry.detected_backend == "recipe":
                        entry.detected_contour = np.asarray(
                            request.perspective_points, dtype=np.float32
                        )
                        entry.detected_backend = "recipe"
                    entry.crop_state, entry.needs_review, entry.review_reasons = (
                        "applied",
                        False,
                        (),
                    )
                elif request.full_source_confirmed:
                    entry.detected_contour = entry.detected_backend = None
                    entry.crop_state, entry.needs_review, entry.review_reasons = "none", False, ()
                elif entry.crop_state == "proposed" or (
                    backups[identity].committed_processing is not None
                    and backups[identity].committed_processing.recipe.perspective_points is not None
                ):
                    entry.detected_contour = entry.detected_backend = None
                    entry.crop_state = "none"
                warnings = page.committed.diagnostics.get("book_warnings", ())
                if previous_warnings or warnings:
                    retained = tuple(r for r in entry.review_reasons if r not in previous_warnings)
                    entry.review_reasons = tuple(dict.fromkeys((*retained, *warnings)))
                    entry.needs_review = bool(entry.review_reasons)
                entry.dewarp_control_points = (
                    request.dewarp_model.control_points if request.dewarp_model else None
                )
                entry.dewarp_control_curves = (
                    request.dewarp_model.control_curves if request.dewarp_model else None
                )
                self.drafts.pop(identity, None)
                self.errors.pop(identity, None)
            self._generation += 1
            self._persist()
            finish_processing(directory, self.session.store, identities)
            return identities
        except Exception:
            self._generation = generation
            self.drafts, self.errors = previous_drafts, previous_errors
            for identity, backup in backups.items():
                entry = self.entry(identity)
                for field in fields(CaptureEntry):
                    setattr(entry, field.name, getattr(backup, field.name))
            try:
                recover_processing(directory, self.session.store)
            except Exception:
                # Leave the journal authoritative. Closing must release the root
                # lock without checkpointing a partially recovered document.
                self._batch_recovery_failed = True
                self.close()
                raise
            # poll persists the restored state together with fresh pages' errors.
            raise

    def _publish_imported(self, imported: list[CaptureEntry], job_dir: Path) -> tuple[str, ...]:
        generation = self._generation
        adopted = []
        archived = set()
        checkpoint_started = False
        try:
            with self.session.edit_reading_order():
                for entry in imported:
                    if entry.spread_sources:
                        source = entry.spread_sources[0]
                        if source.entry_id not in archived:
                            self.session.store.adopt_page(
                                job_dir, source.entry_id, spread_digest=source.digest
                            )
                            archived.add(source.entry_id)
                    entry.paths = self.session.store.adopt_page(job_dir, entry.entry_id)
                    adopted.append(entry.entry_id)
                    if entry.spread_sources:
                        self.session.store.check_raw(
                            entry.entry_id, dict(source.children)[entry.entry_id]
                        )
                    self.session.add_entry(entry)
                self._generation += 1
                checkpoint_started = True
                self._persist(drafts_first=True)
        except Exception:
            self._generation = generation
            if checkpoint_started:
                # The manifest may already reference adopted pages. Revert it
                # before its pruning step releases any of their assets.
                self._persist(drafts_first=True)
            else:
                for identity in (*adopted, *archived):
                    self.session.store.remove_page(identity)
            raise
        return tuple(adopted)

    def export_pdf(
        self,
        path: Path,
        dpi: int = 300,
        *,
        jpeg_quality: int | None = None,
        overwrite: bool = False,
    ) -> str:
        """Publish the exact selected PDF. Only pass overwrite after confirming that path."""
        self._check_open()
        if not self.can_export:
            raise ValueError("Cannot export an empty document or pending/failed/busy page changes")
        if int(dpi) <= 0:
            raise ValueError("PDF export DPI must be positive")
        if jpeg_quality is not None and not 1 <= jpeg_quality <= 100:
            raise ValueError("PDF JPEG quality must be between 1 and 100")
        output = _canonical_export_target(require_pdf_path(path), description="PDF output path")
        protect_originals(self.state_dir, output)
        target = PdfTarget.select(output, overwrite=overwrite)
        snapshots = []
        for entry in self.session.entries:
            request = self.recipe(entry.entry_id)
            if request.page_layout != "none" and request.page_dpi != int(dpi):
                raise ValueError(
                    "Rendered layout DPI differs from export DPI; reprocess layout first"
                )
            snapshots.append(
                _Snapshot(
                    entry.entry_id,
                    entry.revision,
                    self._versions.get(entry.entry_id, 0),
                    entry.original_path,
                    entry.current_path,
                    request,
                    tuple(self.stage_source_identity(entry.entry_id)),
                )
            )
        store = self.session.store

        def worker(job, progress):
            if target.revision is not None and not target.overwrite:
                # Defer the refusal to the normal job result, without rendering any pages.
                return target
            output.parent.mkdir(parents=True, exist_ok=True)
            guard = _pdf_export_lock(output)
            guard.__enter__()
            job.export_lock = guard
            job.staged_output = output.with_name(f".{output.stem}.controller-{uuid4().hex}.pdf")
            images = []
            for number, snapshot in enumerate(job.snapshots):
                if job.cancel.is_set():
                    raise RuntimeError("Export cancelled")
                snapshot_path = Path(job.directory.name) / f"{number}.png"
                store.snapshot_image(snapshot.current_path, snapshot_path)
                if jpeg_quality is None:
                    compact_page_snapshot(snapshot_path)
                images.append(snapshot_path)
            progress("Building PDF from durable current images")
            export_image_paths_as_pdf(
                images,
                out_pdf=job.staged_output,
                dpi=int(dpi),
                jpeg_quality=jpeg_quality,
                cancel_cb=job.cancel.is_set,
            )
            return target

        return self._submit("export", worker, snapshots=snapshots, output=output)

    def export_images(self, path: Path) -> str:
        """Export durable current pages as PNGs, preserving unrelated target files."""
        self._check_open()
        if not self.can_export:
            raise ValueError("Cannot export an empty document or pending/failed/busy page changes")
        output = _canonical_export_target(Path(path), description="Images output path")
        protect_originals(self.state_dir, output, directory=True)
        snapshots = tuple(
            _Snapshot(
                entry.entry_id,
                entry.revision,
                self._versions.get(entry.entry_id, 0),
                entry.original_path,
                entry.current_path,
                self.recipe(entry.entry_id),
                tuple(self.stage_source_identity(entry.entry_id)),
            )
            for entry in self.session.entries
        )
        store = self.session.store

        def worker(job, progress):
            output.parent.mkdir(parents=True, exist_ok=True)
            guard = _directory_export_lock(output)
            guard.__enter__()
            job.export_lock = guard
            names = tuple(f"page_{number:05d}.png" for number in range(1, len(snapshots) + 1))
            _target, job.staged_output, revision = _new_staged_directory(
                output,
                desired_names=names,
                protect=lambda path: protect_originals(self.state_dir, path, directory=True),
            )
            images = []
            for number, snapshot in enumerate(snapshots):
                if job.cancel.is_set():
                    raise RuntimeError("Export cancelled")
                snapshot_path = Path(job.directory.name) / f"{number}.png"
                store.snapshot_image(snapshot.current_path, snapshot_path)
                compact_page_snapshot(snapshot_path)
                images.append(snapshot_path)
            progress("Exporting durable current images")
            export_image_paths_as_files(
                images,
                output_dir=job.staged_output,
                ext="png",
                base_name="page",
                cancel_cb=job.cancel.is_set,
            )
            return revision

        return self._submit("export_images", worker, snapshots=snapshots, output=output)

    def cancel_job(self, job_id: str | None = None):
        self._check_open()
        jobs = self._jobs.values() if job_id is None else (self._jobs[job_id],)
        for job in jobs:
            job.cancel.set()
            if job.future is not None:
                job.future.cancel()

    def cancel(self):
        self.cancel_job()

    def _cleanup_job(self, job: _Job):
        try:
            if job.staged_output is not None:
                # Only clean the generated sibling, never the requested destination.
                if job.staged_output.parent != job.output.parent or job.staged_output == job.output:
                    raise RuntimeError("Unsafe export staging cleanup path")
                _cleanup_path_best_effort(job.staged_output)
                _output_export_lock_path(job.staged_output).unlink(missing_ok=True)
        finally:
            try:
                if job.export_lock is not None:
                    job.export_lock.__exit__(None, None, None)
            finally:
                job.directory.cleanup()

    def poll(self) -> list[ControllerEvent]:
        self._check_owner()
        events = []
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            if isinstance(event, ControllerEvent):
                events.append(event)
                continue
            job = self._jobs.pop(event.job_id, None)
            if job is None:
                continue
            try:
                cancelled = job.cancel.is_set() or self._closing
                if cancelled or event.error is not None:
                    message = (
                        "Job cancelled; pending edits retained" if cancelled else str(event.error)
                    )
                    for snapshot in job.snapshots if job.kind == "process" else ():
                        if self._fresh(snapshot):
                            self.errors[snapshot.entry_id] = message
                    if job.kind not in {"import", "retake", "split"}:
                        self._persist()
                    events.append(
                        ControllerEvent(
                            "cancelled" if cancelled else "error", message, job_id=event.job_id
                        )
                    )
                elif job.kind == "process":
                    for snapshot, error in job.missing_inputs:
                        if self._same_revision(snapshot):
                            raise error
                    identities = self._publish_processed(event.result, Path(job.directory.name))
                    events.append(
                        ControllerEvent(
                            "completed" if identities else "stale",
                            f"Processed {_page_count(len(identities))}",
                            identities,
                            event.job_id,
                        )
                    )
                elif job.kind == "import":
                    identities = self._publish_imported(event.result, Path(job.directory.name))
                    events.append(
                        ControllerEvent(
                            "completed",
                            f"Imported {_page_count(len(identities))}",
                            identities,
                            event.job_id,
                        )
                    )
                elif job.kind == "retake":
                    (snapshot,) = job.snapshots
                    if self._fresh(snapshot):
                        (page,) = event.result
                        self._replace_acquired_source(
                            self.entry(snapshot.entry_id), _read(page.raw_path), page
                        )
                        events.append(
                            ControllerEvent(
                                "completed",
                                "Replacement frame published",
                                (snapshot.entry_id,),
                                event.job_id,
                            )
                        )
                    else:
                        events.append(
                            ControllerEvent(
                                "stale",
                                "Page changed while preparing the retake",
                                job_id=event.job_id,
                            )
                        )
                elif job.kind == "split":
                    identities = self._publish_split(event.result, Path(job.directory.name))
                    events.append(
                        ControllerEvent(
                            "completed" if identities else "stale",
                            f"Split into {_page_count(len(identities))}",
                            identities,
                            event.job_id,
                        )
                    )
                elif job.kind in {"export", "export_images"}:
                    if (
                        job.generation != self._generation
                        or not self.can_export
                        or any(not self._fresh(snapshot) for snapshot in job.snapshots)
                    ):
                        events.append(
                            ControllerEvent(
                                "stale",
                                "Document changed; export was not published",
                                job_id=event.job_id,
                            )
                        )
                    else:
                        if job.kind == "export":
                            protect_originals(self.state_dir, job.output)
                            event.result.publish(job.staged_output)
                        else:
                            protect_originals(
                                self.state_dir,
                                job.output,
                                directory=True,
                                members=event.result.values(),
                            )
                            _replace_directory_atomically(
                                job.staged_output,
                                job.output,
                                cancel_cb=job.cancel.is_set,
                                revision=event.result,
                            )
                        events.append(
                            ControllerEvent(
                                "completed", "Document exported", job.output, event.job_id
                            )
                        )
            except Exception as exc:
                for snapshot in job.snapshots if job.kind == "process" and not self._closed else ():
                    if self._fresh(snapshot):
                        self.errors[snapshot.entry_id] = str(exc)
                # Acquisition publication already rolls back. A second save on
                # a full disk must not swallow the camera's failure acknowledgement.
                if job.kind not in {"import", "retake", "split"} and not self._closed:
                    self._persist()
                events.append(ControllerEvent("error", str(exc), job_id=event.job_id))
            finally:
                self._cleanup_job(job)
        return events

    def close(self):
        """Cancel promptly; keep storage and its lock until workers actually stop."""
        self._check_owner()
        if self._closed:
            return
        self._closing = True
        jobs = tuple(self._jobs.values())
        try:
            for job in jobs:
                job.cancel.set()
                if job.future is not None:
                    job.future.cancel()
                if job.kind == "process" and not self._batch_recovery_failed:
                    for snapshot in job.snapshots:
                        if self._fresh(snapshot):
                            self.errors[snapshot.entry_id] = (
                                "Cancelled on close; pending edits retained"
                            )
            if not self._batch_recovery_failed:
                self._persist()
        finally:
            self._closed = True
            self._jobs.clear()
            shadow_started = self._docshadow.stop()
            self._executor.shutdown(wait=False, cancel_futures=True)

            def release_resources():
                try:
                    self._executor.shutdown(wait=True, cancel_futures=True)
                    self._docshadow.wait_closed()
                    for job in jobs:
                        self._cleanup_job(job)
                    self.session.close(preserve=True)
                finally:
                    self._lock.release()
                    self._released.set()

            if not shadow_started and all(job.future is None or job.future.done() for job in jobs):
                release_resources()
            else:
                threading.Thread(
                    target=release_resources, name="UniScan-close", daemon=True
                ).start()

    def wait_closed(self, timeout: float | None = None) -> bool:
        """Optional lifecycle barrier for tests/hosts; close itself never waits."""
        return self._released.wait(timeout)
