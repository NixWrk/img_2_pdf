"""Reversible book imports and manual splits in isolated, disk-backed documents."""

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from uniscan.application import controller as service
from uniscan.application.controller import ApplicationController
from uniscan.core.pipeline import PageResult
from uniscan.core.processing import PageProcessingRequest
from uniscan.io.loaders import imwrite_unicode


@pytest.fixture
def document(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="us-sp-") as directory:
        root = Path(directory)
        monkeypatch.setenv("UNISCAN_STATE_DIR", str(root))
        opened = []

        def reopen():
            if opened:
                opened[-1].close()
                assert opened[-1].wait_closed(10)
            opened.append(ApplicationController(root))
            return opened[-1]

        try:
            yield reopen
        finally:
            for controller in reversed(opened):
                controller.close()
                assert controller.wait_closed(10)


def frame():
    y, x = np.indices((64, 117))
    pixels = np.stack((x, y, x + y), axis=-1).astype(np.uint8)
    pixels[:3, :8] = (251, 17, 143)  # Note outside both the crop and the halves.
    return pixels


def finish(c, job, expected="completed"):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        for event in c.poll():
            if event.job_id == job and event.kind not in {"progress", "started"}:
                assert event.kind == expected, event
                return event.result
        time.sleep(0.005)
    pytest.fail("Missing terminal job event")


def ids(c):
    return [entry.entry_id for entry in c.session.entries]


def book_import(c, monkeypatch):
    path = c.state_dir / "book.png"
    assert imwrite_unicode(path, frame())

    def pipeline(items, **kwargs):
        ((name, image),) = items
        pages = []
        for side, raw in zip(("L", "R"), (image[7:, 4:51], image[7:, 51:-3]), strict=True):
            warped = raw[2:, 1:]
            pages.append(
                PageResult(
                    f"{name} [{side}]",
                    raw,
                    warped,
                    warped,
                    None,
                    None,
                    True,
                    None,
                    spread_detected=True,
                )
            )
        return pages

    monkeypatch.setattr(service, "process_loaded_items", pipeline)
    return c.import_paths([path], split_spreads=True)


def test_book_original_survives_processing_restart_and_missing_input(document, monkeypatch):
    c = document()
    left, right = finish(c, book_import(c, monkeypatch))
    np.testing.assert_array_equal(c.entry(left).raw_image, frame()[7:, 4:51])
    np.testing.assert_array_equal(c.entry(left).original_image, frame()[9:, 5:51])
    source = c.entry(left).spread_sources[0]
    archive = c.session.store.pages_dir / source.entry_id
    raw = archive / "raw.png"
    assert list(archive.iterdir()) == [raw]
    stamp = raw.stat()
    finish(c, c.process_pages([left, right]))
    (c.state_dir / "book.png").unlink()
    c = document()
    assert c.can_restore_spread(left) and c.can_restore_spread(right)
    assert raw.stat().st_ino == stamp.st_ino
    assert raw.stat().st_mtime_ns == stamp.st_mtime_ns
    assert list(archive.iterdir()) == [raw]
    result = c.restore_spread(right)
    assert ids(c) == [result] == [source.entry_id]
    assert not c.can_restore_spread(left) and not c.can_restore_spread(result)
    assert any(e.kind == "document" and e.result == result for e in c.poll())
    c = document()
    page = c.entry(result)
    assert page.name == "book.png" and page.needs_review and page.crop_state == "none"
    assert page.committed_processing is None and not c.pending_splits
    for image in (page.raw_image, page.original_image, page.current_image):
        np.testing.assert_array_equal(image, frame())
    assert list(c.session.store.pages_dir.iterdir()) == [archive]


def test_identical_book_inputs_are_separate_splits_and_prune_independently(document, monkeypatch):
    c = document()
    left, right = finish(c, book_import(c, monkeypatch))
    a, b = finish(c, book_import(c, monkeypatch))
    other_source = c.entry(a).spread_sources[0]
    archive = c.session.store.pages_dir / other_source.entry_id
    c.reorder([b], right)
    c = document()
    restored = c.restore_spread(left)
    assert ids(c) == [restored, b, a]
    assert c.can_restore_spread(b)
    c.delete_pages([b, a])
    assert not archive.exists() and c.entry(restored).raw_path.exists()


def test_quarantine_keeps_original_until_last_leaf_can_be_repaired(document):
    c = document()
    (source,) = c.add_images([("book", frame())])
    left, right = finish(c, c.split_page(source.entry_id, 0.5))
    missing = c.entry(right).raw_path
    saved = missing.read_bytes()
    missing.unlink()
    c = document()
    assert c.session.quarantined_entry_ids == (right,)
    assert not c.can_restore_spread(left)
    c.delete_pages([left])
    c = document()
    assert source.raw_path.is_file()
    missing.write_bytes(saved)
    c.retry_recovery()
    assert c.restore_spread(right) == source.entry_id


def test_manual_restore_ignores_crop_and_preserves_unrelated_changes(document):
    c = document()
    other, source, last = c.add_images([("same", frame())] * 3)
    c.set_stage_recipe(
        source.entry_id,
        PageProcessingRequest(perspective_points=((9, 8), (108, 8), (108, 58), (9, 58))),
    )
    c.set_split_position(source.entry_id, 0.6)
    left, right = finish(c, c.split_page(source.entry_id, 0.6))
    assert c.entry(left).raw_image.shape[0] < frame().shape[0]
    assert source.raw_path.is_file()
    c = document()
    c.reorder([right], other.entry_id)
    c.set_split_position(other.entry_id, 0.2)
    c.set_stage_recipe(other.entry_id, PageProcessingRequest(shadow_strength=0.25))
    c.set_split_position(left, 0.7)
    c.select_pages([left, last.entry_id])
    restored = c.restore_spread(left)
    assert restored == source.entry_id
    assert ids(c) == [restored, other.entry_id, last.entry_id]
    assert c.selected_ids == [restored, last.entry_id]
    assert c.can_undo(other.entry_id) and not c.can_undo(restored)
    assert c.recipe(restored).perspective_points is None
    assert not c.can_export
    c = document()
    assert set(c.drafts) == {other.entry_id}
    assert c.recipe(other.entry_id).shadow_strength == 0.25
    assert c.pending_splits == {other.entry_id: 0.2}
    np.testing.assert_array_equal(c.entry(restored).current_image, frame())


@pytest.mark.parametrize("operation", ["retake", "delete"])
def test_restore_one_survivor_never_consumes_replacement(document, operation):
    c = document()
    (original,) = c.add_images([("scan", frame())])
    left, right = finish(c, c.split_page(original.entry_id, 0.5))
    replacement = 255 - frame()
    if operation == "retake":
        c.replace_source(left, replacement)
    else:
        c.delete_pages([left])
    c = document()
    assert not c.can_restore_spread(left)
    assert c.restore_spread(right) == original.entry_id
    if operation == "retake":
        assert ids(c) == [left, original.entry_id] and left in c.drafts
        np.testing.assert_array_equal(c.entry(left).current_image, replacement)
    else:
        assert ids(c) == [original.entry_id]


def test_nested_split_restores_inside_out_and_keeps_quarantined_slot(document):
    c = document()
    first, missing, last = c.add_images([("same", frame())] * 3)
    left, right = finish(c, c.split_page(first.entry_id, 0.5))
    nested, _ = finish(c, c.split_page(left, 0.4))
    c.close()
    manifest = json.loads(c.autosave_path.read_text(encoding="utf-8"))
    manifest["entries"][-2]["detectedContour"] = [[0, 0]]
    c.autosave_path.write_text(json.dumps(manifest), encoding="utf-8")
    c = document()
    assert not c.can_restore_spread(right)
    assert c.restore_spread(nested) == left
    c = document()
    assert c.restore_spread(right) == first.entry_id
    c = document()
    assert ids(c) == [first.entry_id, last.entry_id]
    (unavailable,) = c.session.quarantined_pages
    assert (unavailable.entry_id, unavailable.position) == (missing.entry_id, 2)


@pytest.mark.parametrize("action", ["cancel", "damage_archive", "damage_child"])
def test_book_failure_never_publishes_partial_pair_or_original(document, monkeypatch, action):
    c = document()
    (prior,) = c.add_images([("prior", frame())])
    job = book_import(c, monkeypatch)
    left, right = c._jobs[job].future.result(timeout=10)
    assert ids(c) == [prior.entry_id]
    if action == "cancel":
        c.cancel_job(job)
    elif action == "damage_archive":
        (left.raw_path.parents[1] / left.spread_sources[0].entry_id / "raw.png").write_bytes(b"x")
    else:
        right.thumb_path.unlink()
    finish(c, job, "cancelled" if action == "cancel" else "error")
    assert ids(c) == [prior.entry_id]
    assert list(c.session.store.pages_dir.iterdir()) == [prior.raw_path.parent]
    assert not list((c.state_dir / "jobs").iterdir())


def test_cancel_manual_split_and_reject_restore_during_processing(document):
    c = document()
    (page,) = c.add_images([("spread", frame())])
    job = c.split_page(page.entry_id, 0.5)
    c._jobs[job].future.result(timeout=10)
    c.cancel_job(job)
    finish(c, job, "cancelled")
    assert ids(c) == [page.entry_id] and not c.can_restore_spread(page.entry_id)
    left, right = finish(c, c.split_page(page.entry_id, 0.5))
    job = c.process_pages([left, right])
    assert not c.can_restore_spread(right)
    with pytest.raises(ValueError):
        c.restore_spread(right)
    finish(c, job)
    assert c.can_restore_spread(left)
    c.close()
    assert not c.can_restore_spread(left)


@pytest.mark.parametrize("damage", ["source", "child"])
def test_changed_png_never_discards_children(document, damage):
    c = document()
    (page,) = c.add_images([("scan", frame())])
    left, right = finish(c, c.split_page(page.entry_id, 0.5))
    target = page.raw_path if damage == "source" else c.entry(right).raw_path
    assert imwrite_unicode(target, 255 - frame())
    with pytest.raises(ValueError, match="changed"):
        c.restore_spread(left)
    assert ids(c) == [left, right] and set(c.drafts) == {left, right}
    np.testing.assert_array_equal(c.session.store.read_image(target), 255 - frame())


def test_unreadable_raw_cannot_be_promoted_to_split_source(document):
    c = document()
    (page,) = c.add_images([("book", frame())])
    page.raw_path.write_bytes(b"truncated")
    finish(c, c.split_page(page.entry_id, 0.5), "error")
    assert ids(c) == [page.entry_id]
    np.testing.assert_array_equal(page.original_image, frame())


def test_failed_retake_of_last_leaf_preserves_its_spread(document, monkeypatch):
    c = document()
    (page,) = c.add_images([("book", frame())])
    left, right = finish(c, c.split_page(page.entry_id, 0.5))
    c.delete_pages([left])
    save = c.session.save_manifest

    def fail_once(*args):
        save(*args)
        monkeypatch.setattr(c.session, "save_manifest", save)
        raise OSError("retake failed")

    monkeypatch.setattr(c.session, "save_manifest", fail_once)
    with pytest.raises(OSError, match="retake failed"):
        c.replace_source(right, 255 - frame())
    c = document()
    assert c.restore_spread(right) == page.entry_id
    np.testing.assert_array_equal(c.entry(page.entry_id).raw_image, frame())


@pytest.mark.parametrize("fault", ["draft", "after_manifest", "interrupted_rollback"])
def test_restore_failure_keeps_both_halves_and_drafts(document, monkeypatch, fault):
    c = document()
    (page,) = c.add_images([("scan", frame())])
    left, right = finish(c, c.split_page(page.entry_id, 0.5))
    c.set_split_position(left, 0.3)
    c.select_pages([right])
    saved = [path.read_bytes() for path in (c.autosave_path, c.drafts_path)]
    save = c.session.save_manifest

    def fail(*args, **kwargs):
        if fault != "draft":
            save(*args, **kwargs)
        raise OSError("write failed")

    def fail_recovery(*args):
        raise OSError("write failed during rollback")

    with monkeypatch.context() as patch:
        if fault == "draft":
            patch.setattr(service, "_atomic_json", fail)
        else:
            patch.setattr(c.session, "save_manifest", fail)
        if fault == "interrupted_rollback":
            patch.setattr(service, "recover_processing", fail_recovery)
        with pytest.raises(OSError, match="write failed"):
            c.restore_spread(left)
    if fault != "interrupted_rollback":
        assert c.can_undo(left) and c.can_restore_spread(right)
        assert [path.read_bytes() for path in (c.autosave_path, c.drafts_path)] == saved
    c = document()
    assert ids(c) == [left, right] and c.selected_ids == [right]
    assert c.pending_splits == {left: 0.3} and set(c.drafts) == {left, right}
    assert c.restore_spread(left) == page.entry_id
