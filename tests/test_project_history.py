import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from uniscan.application.controller import ApplicationController
from uniscan.core.processing import PageProcessingRequest


@pytest.fixture
def projects():
    with tempfile.TemporaryDirectory(prefix="usp") as root:
        opened = []

        def create(name="a"):
            controller = ApplicationController(Path(root) / name)
            opened.append(controller)
            return controller

        try:
            yield create, Path(root) / "book.uniscan"
        finally:
            for controller in opened:
                controller.close()
                assert controller.wait_closed(5)


def add(controller):
    return controller.add_images([("book", np.full((32, 48, 3), 91, np.uint8))])[0]


def test_restart_branch_and_redo_failure(projects, monkeypatch):
    create, _ = projects
    c = create()
    key = add(c).entry_id
    c.set_stage_recipe(key, PageProcessingRequest(shadow_strength=0.25))
    c.set_split_ratio(key, 0.6)
    assert c.undo_edit(key)
    c.close()
    c = create()
    assert c.can_undo(key) and c.can_redo(key)
    with monkeypatch.context() as patch:

        def fail(*args):
            raise OSError("full")

        patch.setattr(c.session, "save_manifest", fail)
        with pytest.raises(OSError, match="full"):
            c.redo_edit(key)
    assert not c.pending_splits and c.redo_edit(key)
    assert c.pending_splits[key] == 0.6
    assert c.undo_edit(key) and c.undo_edit(key)
    assert c.redo_edit(key) and c.recipe(key).shadow_strength == 0.25
    c.set_split_ratio(key, 0.4)
    c.close()
    c = create()
    assert not c.redo_edit(key)
    assert c.pending_splits[key] == 0.4


def test_portable_project_is_independent(projects):
    create, path = projects
    c = create()
    page = add(c)
    key = page.entry_id
    original = page.original_path.read_bytes()
    c.set_split_ratio(key, 0.35)
    c.set_stage_recipe(key, PageProcessingRequest(shadow_strength=0.75))
    assert c.undo_edit(key)
    c.save_project_as(path)
    snapshot = path.read_bytes()
    c.new_project()
    assert not c.session.entries
    c = create("b")
    c.open_project(path)
    assert c.pending_splits[key] == 0.35
    assert c.entry(key).original_path != page.original_path
    assert c.entry(key).original_path.read_bytes() == original
    assert c.can_undo(key) and c.redo_edit(key)
    c.close()
    c = create("b")
    assert c.recipe(key).shadow_strength == 0.75
    c.delete_pages([key])
    assert page.original_path.read_bytes() == original
    assert path.read_bytes() == snapshot


def test_bad_archive_preserves_live_state(projects):
    create, path = projects
    c = create()
    page = add(c)
    c.set_split_ratio(page.entry_id, 0.3)
    c.save_project_as(path)
    with ZipFile(path, "a") as archive:
        archive.writestr("../escaped", b"x")
    with pytest.raises(ValueError):
        c.open_project(path)
    assert c.entry(page.entry_id) is page
    assert c.undo_edit(page.entry_id)
    assert not (c.state_dir / "documents" / "escaped").exists()
    with pytest.raises(ValueError):
        c.save_project_as(page.original_path)


def test_failed_save_as_keeps_previous_empty_project(projects, monkeypatch):
    create, path = projects
    c = create()
    c.save_project_as(path)
    previous = path.read_bytes()
    page = add(c)

    def fail(*args):
        raise OSError("locked")

    monkeypatch.setattr("uniscan.application.project_file.replace_staged", fail)
    with pytest.raises(OSError, match="locked"):
        c.save_project_as(path)
    assert path.read_bytes() == previous
    c.open_project(path)
    assert not c.session.entries
    c.reopen_document("original")
    assert c.entry(page.entry_id).original_path == page.original_path


def test_project_carries_unresolved_legacy_file(projects):
    create, path = projects
    c = create()
    add(c)
    c.legacy_drafts_path.write_bytes(b"damaged")
    c.close()
    c = create()
    c.save_project_as(path)
    c.open_project(path)
    assert c.legacy_recovery
    assert c.archive_legacy_recovery().read_bytes() == b"damaged"
