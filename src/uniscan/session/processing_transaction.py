"""Rollback journal for controller publication across page directories and both JSON files."""

import json
import os
import shutil
from pathlib import Path

from uniscan.storage import PageStore
from uniscan.io.atomic import replace_staged


_STAGE = ".processing-stage"
_PENDING = ".processing-pending"
_CHECKPOINTS = ("autosave.json", "application_drafts.json")


def _sync_directory(path: Path):
    # Windows does not expose directory fsync through the Python file API.
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _backup(source: Path, destination: Path):
    # PageStore and the JSON writers publish by replacement, so a link freezes
    # the exact encoded bytes, even while the next generation is being written.
    try:
        os.link(source, destination)
    except OSError:
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
            dst.flush()
            os.fsync(dst.fileno())


def _restore(source: Path, destination: Path):
    if destination.exists() and source.samefile(destination):
        return
    # Keep every backup intact until the complete rollback has been checkpointed.
    staged = source.with_suffix(".restore")
    staged.unlink(missing_ok=True)
    _backup(source, staged)
    replace_staged(staged, destination)


def prepare_processing(directory: Path, store: PageStore, identities: tuple[str, ...]):
    pending = directory / _PENDING
    if pending.exists():
        raise RuntimeError(f"Unfinished processing recovery in {pending}")
    stage = directory / _STAGE
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    try:
        for name in _CHECKPOINTS:
            _backup(directory / name, stage / name)
        for identity in identities:
            backup = stage / identity
            backup.mkdir()
            with store.locked_page_paths(identity) as paths:
                for path in paths.current_assets():
                    _backup(path, backup / path.name)
            _sync_directory(backup)
        with (stage / "plan.json").open("x", encoding="utf-8") as stream:
            json.dump({"session": store.session_id, "pages": identities}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        _sync_directory(stage)
        replace_staged(stage, pending)
        _sync_directory(directory)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def finish_processing(directory: Path, store: PageStore, identities):
    # The rename is the commit point. An interruption during deletion leaves
    # only disposable stage files, which the next open or prepare can remove.
    stage = directory / _STAGE
    for identity in identities:
        _sync_directory(store.pages_dir / identity)
    _sync_directory(store.pages_dir)
    _sync_directory(directory)
    replace_staged(directory / _PENDING, stage)
    try:
        _sync_directory(directory)
    except OSError:
        # Keep the backup usable if the filesystem rejects the commit barrier.
        replace_staged(stage, directory / _PENDING)
        raise
    shutil.rmtree(stage, ignore_errors=True)


def recover_processing(directory: Path, store: PageStore | None = None):
    """Run under the catalog lock, before restore_manifest repairs or prunes anything."""
    pending = directory / _PENDING
    if not pending.exists():
        stage = directory / _STAGE
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        return
    plan = json.loads((pending / "plan.json").read_text(encoding="utf-8"))
    session_id = PageStore._validate_session_id(plan["session"])
    identities = plan["pages"]
    if not isinstance(identities, list) or not identities:
        raise ValueError(f"Invalid processing journal: {pending}")
    for identity in identities:
        PageStore._validate_entry_id(identity)
    session_dir = directory / "sessions" / session_id
    if session_dir.resolve() != directory.resolve() / "sessions" / session_id:
        raise ValueError(f"Invalid processing journal session: {session_dir}")
    if store is None:
        store = PageStore.from_session_dir(session_dir)
    elif store.session_dir != session_dir:
        raise ValueError("Processing journal belongs to another page store")
    for identity in identities:
        with store.locked_page_paths(identity) as paths:
            for path in paths.current_assets():
                _restore(pending / identity / path.name, path)
    for name in _CHECKPOINTS:
        _restore(pending / name, directory / name)
    finish_processing(directory, store, identities)
