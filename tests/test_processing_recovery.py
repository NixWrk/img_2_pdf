"""Process-death and missing-checkpoint integration tests using synthetic documents."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from uniscan.application.controller import ApplicationController
from uniscan.core.processing import PageProcessingRequest
from uniscan.session import acquire_autosave_lock, create_persistent_session, load_or_create_session
from uniscan.session import processing_transaction as transaction
from uniscan.storage import PageStore


_EXIT = 73
_FILES = ("autosave.json", "application_drafts.json")


def _process_exit_at(root, point):
    if point == "after-repair":
        repair = PageStore.repair_page_assets

        def interrupt_repair(store, identity):
            paths, rebuilt = repair(store, identity)
            if rebuilt:
                os._exit(_EXIT)
            return paths, rebuilt

        with patch.object(PageStore, "repair_page_assets", interrupt_repair):
            ApplicationController(root)
        raise AssertionError("No current image was repaired")

    if point == "during-rollback":
        restore = transaction._restore

        def interrupt_restore(source, target):
            restore(source, target)
            if target.name == "current.png":
                os._exit(_EXIT)

        with patch.object(transaction, "_restore", interrupt_restore):
            ApplicationController(root)
        raise AssertionError("Rollback did not restore any current image")

    c = ApplicationController(root)
    original = np.arange(24 * 32 * 3, dtype=np.uint8).reshape((24, 32, 3))
    ids = [e.entry_id for e in c.add_images([(f"Page {i}", original + i) for i in range(3)])]
    for identity in ids:
        c.set_stage_recipe(identity, PageProcessingRequest(manual_rotation_degrees=90))
    job = c.process_pages(ids)
    c._jobs[job].future.result(timeout=10)
    for name in _FILES:
        (root / ("before-" + name)).write_bytes((root / name).read_bytes())

    store = c.session.store
    write = store.adopt_current
    first = c.entry(ids[0])
    for path in first.paths.current_assets():
        (root / ("before-" + path.name)).write_bytes(path.read_bytes())
    replace_file = os.replace

    def interrupt_page(*args, **kwargs):
        result = write(*args, **kwargs)
        if point == "first-swap":
            os._exit(_EXIT)
        return result

    def interrupt_replace(source, dest):
        dest = Path(dest)
        if point == "preparation" and dest == root / ".processing-pending":
            os._exit(_EXIT)
        replace_file(source, dest)
        if point == "first-png" and dest == first.current_path:
            os._exit(_EXIT)
        if point == "first-preview" and dest == first.preview_current_path:
            os._exit(_EXIT)
        boundaries = {
            "prepared": ".processing-pending",
            "manifest": "autosave.json",
            "drafts": "application_drafts.json",
            "committed": ".processing-stage",
        }
        if point in boundaries and dest == root / boundaries[point]:
            os._exit(_EXIT)

    with (
        patch.object(store, "adopt_current", interrupt_page),
        patch.object(os, "replace", interrupt_replace),
    ):
        deadline = time.monotonic() + 10
        while c.busy and time.monotonic() < deadline:
            c.poll()
    raise AssertionError(f"Crash boundary {point} was not reached. Processing errors: {c.errors}")


def _run_child(root, point):
    env = dict(
        os.environ,
        UNISCAN_STATE_DIR=str(root),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"),
    )
    process = subprocess.run(
        [sys.executable, "-B", __file__, str(root), point], env=env, capture_output=True, timeout=30
    )
    assert process.returncode == _EXIT, process.stderr.decode(errors="replace")


@pytest.mark.parametrize(
    "point",
    [
        "preparation",
        "prepared",
        "first-png",
        "first-preview",
        "first-swap",
        "manifest",
        "drafts",
        "committed",
        "during-rollback",
    ],
)
def test_restart_observes_one_batch_generation(tmp_path_factory, point):
    root = tmp_path_factory.mktemp("cr")
    _run_child(root, "first-swap" if point == "during-rollback" else point)
    if point == "during-rollback":
        _run_child(root, point)
    c = ApplicationController(root)
    try:
        committed = point == "committed"
        assert c.can_export == committed
        assert len(c.session.entries) == 3
        for page in c.session.entries:
            assert (page.entry_id in c.drafts) != committed
            assert (page.committed_processing is not None) == committed
            original = page.original_image
            np.testing.assert_array_equal(
                page.current_image, np.rot90(original, -1) if committed else original
            )
        if not committed:
            for path in c.session.entries[0].paths.current_assets():
                assert path.read_bytes() == (root / ("before-" + path.name)).read_bytes()
            for name in _FILES:
                assert (root / name).read_bytes() == (root / ("before-" + name)).read_bytes()
            c.discard_drafts([e.entry_id for e in c.session.entries])
            assert c.can_export
        assert not (root / ".processing-pending").exists()
    finally:
        c.close()
        assert c.wait_closed(5)


def test_legacy_frontend_lock_recovers_before_loading_pixels(tmp_path_factory):
    root = tmp_path_factory.mktemp("lk")
    _run_child(root, "first-swap")
    manifest = root / "autosave.json"
    with acquire_autosave_lock(manifest):
        session, restored = load_or_create_session(manifest)
        assert restored and len(session.entries) == 3
        for page in session.entries:
            np.testing.assert_array_equal(page.current_image, page.original_image)
        session.close(preserve=True)


def test_process_death_after_original_was_substituted_still_requires_recovery(tmp_path_factory):
    root = tmp_path_factory.mktemp("rp")
    _run_child(root, "committed")
    manifest = root / "autosave.json"
    checkpoint = manifest.read_bytes()
    data = json.loads(checkpoint)
    first = data["entries"][0]
    directory = Path(data["sessionDir"]) / "pages" / first["entryId"]
    (directory / "current.png").write_bytes(b"damaged")
    _run_child(root, "after-repair")
    assert manifest.read_bytes() == checkpoint

    for _ in range(2):
        with acquire_autosave_lock(manifest):
            session, restored = load_or_create_session(manifest)
            assert restored and not session.has_quarantined_pages
            page, *others = session.entries
            assert page.entry_id == first["entryId"]
            np.testing.assert_array_equal(page.current_image, page.original_image)
            assert page.committed_processing is None and page.recovery_required
            assert page.recovery_recipe.manual_rotation_degrees == 90
            assert all(p.committed_processing and not p.recovery_required for p in others)
            session.save_manifest(manifest)
            session.close(preserve=True)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("missing", _FILES)
def test_missing_controller_checkpoint_preserves_surviving_state(
    tmp_path_factory, indexed, missing
):
    root = tmp_path_factory.mktemp("ms")
    c = ApplicationController(root)
    if indexed:
        c.new_document()
    (page,) = c.add_images([("Signed sheet", np.zeros((24, 32, 3), np.uint8))])
    c.set_split_position(page.entry_id, 0.4)
    directory = c.autosave_path.parent
    c.close()
    assert c.wait_closed(5)
    (directory / missing).unlink()
    (survivor,) = [directory / name for name in _FILES if name != missing]
    expected = survivor.read_bytes(), page.original_path.read_bytes()
    with pytest.raises(ValueError, match="missing"):
        ApplicationController(root)
    with pytest.raises(ValueError, match="missing"):
        acquire_autosave_lock(directory / "autosave.json")
    assert (survivor.read_bytes(), page.original_path.read_bytes()) == expected
    assert not (directory / missing).exists()


@pytest.mark.parametrize("missing", _FILES)
def test_failed_reopen_of_indexed_original_keeps_active_document(tmp_path_factory, missing):
    root = tmp_path_factory.mktemp("sw")
    c = ApplicationController(root)
    try:
        c.add_images([("First", np.zeros((24, 32, 3), np.uint8))])
        c.new_document()
        (fresh,) = c.add_images([("Second", np.ones((24, 32, 3), np.uint8))])
        index = (root / "documents.json").read_bytes()
        (root / missing).unlink()
        with pytest.raises(ValueError, match="missing"):
            c.reopen_document("original")
        assert c.session.entries == [fresh]
        assert (root / "documents.json").read_bytes() == index
        assert not (root / missing).exists()
    finally:
        c.close()
        assert c.wait_closed(5)


def test_original_legacy_manifest_can_open_without_controller_sidecar(tmp_path_factory):
    root = tmp_path_factory.mktemp("lg")
    s = create_persistent_session(root)
    s.add_image(name="Legacy", image=np.zeros((24, 32, 3), np.uint8))
    s.save_manifest(root / "autosave.json")
    s.close(preserve=True)
    assert not (root / "application_drafts.json").exists()
    c = ApplicationController(root)
    try:
        assert c.restored and c.can_export and c.session.entries[0].name == "Legacy"
    finally:
        c.close()
        assert c.wait_closed(5)


@pytest.mark.parametrize("pending", [False, True])
def test_original_legacy_sidecar_without_manifest(tmp_path_factory, pending):
    root = tmp_path_factory.mktemp("ld")
    legacy = root / "stage_drafts.json"
    data = {
        "schemaVersion": 1,
        "pages": {},
        "splits": {"untouched": {"ratio": 0.4}} if pending else {},
    }
    encoded = json.dumps(data).encode()
    legacy.write_bytes(encoded)
    if pending:
        with pytest.raises(ValueError, match="missing"):
            ApplicationController(root)
    else:
        c = ApplicationController(root)
        assert not c.session.entries
        c.close()
        assert c.wait_closed(5)
    assert legacy.read_bytes() == encoded


if __name__ == "__main__":
    _process_exit_at(Path(sys.argv[1]), sys.argv[2])
