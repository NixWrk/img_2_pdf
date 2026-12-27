"""Batch setup, staged publication and preview costs at their normal entry points."""

import json
import threading
import time
import weakref
from dataclasses import replace

import numpy as np
import pytest

from uniscan.application import controller as service
from uniscan.core.processing import PageProcessingRequest


@pytest.fixture
def controller(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("s")
    controller = service.ApplicationController(root)
    prototype = service.process_document_page(
        np.zeros((24, 32, 3), np.uint8), PageProcessingRequest()
    )

    def process(pixels, request):
        return replace(prototype, image=pixels ^ round(255 * request.shadow_strength))

    monkeypatch.setattr(service, "process_document_page", process)
    try:
        yield controller
    finally:
        controller.close()
        assert controller.wait_closed(15)


def add_pages(controller, count, size=(24, 32)):
    y, x = np.indices(size, dtype=np.uint16)
    image = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype(np.uint8)
    entries = [controller.session.add_image(name=str(i), image=image) for i in range(count)]
    controller.save()
    return tuple(entry.entry_id for entry in entries)


def finish(controller, job):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        for event in controller.poll():
            if event.job_id == job and event.kind in {"completed", "stale", "error", "cancelled"}:
                return event
        time.sleep(0.001)
    pytest.fail("Timed out waiting for publication")


def fail_once_after(monkeypatch, obj, name):
    original = getattr(obj, name)

    def fail(*args, **kwargs):
        monkeypatch.setattr(obj, name, original)
        original(*args, **kwargs)
        raise OSError("injected failure after write")

    monkeypatch.setattr(obj, name, fail)


@pytest.mark.parametrize("count", [3, 12])
def test_single_setup_and_bounded_publication(controller, monkeypatch, count):
    identities = add_pages(controller, count, size=(768, 1024))
    writes, reads, page_writes, refs = [], [], [], []
    peak_bytes = 0
    read = service._read
    save = controller.session.save_manifest
    replace_page = controller.session.store.adopt_current
    owner = threading.get_ident()

    def count_save(*args, **kwargs):
        writes.append(threading.get_ident())
        return save(*args, **kwargs)

    def count_replace(*args, **kwargs):
        page_writes.append(threading.get_ident())
        return replace_page(*args, **kwargs)

    def count_read(path):
        nonlocal peak_bytes
        pixels = read(path)
        if path.name == "current.png":
            reads.append(threading.get_ident())
            refs.append(weakref.ref(pixels))
            peak_bytes = max(peak_bytes, pixels.nbytes * sum(ref() is not None for ref in refs))
        return pixels

    monkeypatch.setattr(controller.session, "save_manifest", count_save)
    monkeypatch.setattr(controller.session.store, "adopt_current", count_replace)
    monkeypatch.setattr(service, "_read", count_read)
    start = time.perf_counter()
    job = controller.process_pages(identities)
    setup_ms = (time.perf_counter() - start) * 1000
    assert writes == [owner]
    assert set(json.loads(controller.drafts_path.read_text("utf-8"))["pages"]) == set(identities)
    controller._jobs[job].future.result(timeout=30)
    assert page_writes == []
    start = time.perf_counter()
    assert finish(controller, job).result == identities
    poll_ms = (time.perf_counter() - start) * 1000
    assert writes == [owner, owner] and page_writes == [owner] * count
    assert len(reads) == count and owner not in reads
    assert peak_bytes <= 2 * 768 * 1024 * 3
    assert not any(ref() is not None for ref in refs)
    print(
        f"{count} RGB 1024x768: setup {setup_ms:.1f} ms (1 manifest), publication poll "
        f"{poll_ms:.1f} ms, peak live decoded results {peak_bytes / 2**20:.2f} MiB"
    )


@pytest.mark.parametrize("fault", ["plan", "drafts", "manifest", "submit"])
def test_rejected_setup_restores_entire_batch_and_prior_job(controller, monkeypatch, fault):
    first, second = ids = add_pages(controller, 2)
    controller.set_stage_recipe(first, PageProcessingRequest(shadow_strength=0.3))
    prior = controller.process_pages([first])
    controller._jobs[prior].future.result(timeout=10)
    controller.errors[second] = "previous error"
    controller.save()
    previous = (
        controller.drafts.copy(),
        controller.errors.copy(),
        controller._versions.copy(),
        controller._generation,
        controller._edit_history.copy(),
    )
    durable = json.loads(controller.drafts_path.read_text("utf-8"))
    with monkeypatch.context() as patch:
        if fault == "plan":
            recipe = controller.recipe

            def fail_second(identity):
                if identity == second:
                    raise ValueError("invalid second recipe")
                return recipe(identity)

            patch.setattr(controller, "recipe", fail_second)
        elif fault == "drafts":
            fail_once_after(patch, service, "_atomic_json")
        elif fault == "manifest":
            fail_once_after(patch, controller.session, "save_manifest")
        else:

            def reject(*args):
                raise RuntimeError("executor rejected batch")

            patch.setattr(controller._executor, "submit", reject)
        with pytest.raises((ValueError, OSError, RuntimeError)):
            controller.process_pages(ids, automatic=True)

    assert (
        controller.drafts,
        controller.errors,
        controller._versions,
        controller._generation,
        controller._edit_history,
    ) == previous
    assert json.loads(controller.drafts_path.read_text("utf-8")) == durable
    assert controller.job_ids == (prior,)
    assert len(list((controller.state_dir / "jobs").iterdir())) == 1
    events = controller.poll()
    assert [e.job_id for e in events if e.kind == "started"] == [prior]
    assert any(e.kind == "completed" and e.result == (first,) for e in events)
    assert controller.errors == {second: "previous error"}


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_pixels",
        "unreadable",
        "preview",
        "thumb",
        "after_page",
        "after_manifest",
        "after_drafts",
    ],
)
def test_late_failure_restores_fresh_pages_and_preserves_stale_edits(
    controller, monkeypatch, fault
):
    stale, first, last = ids = add_pages(controller, 3)
    assert finish(controller, controller.process_pages(ids)).result == ids
    for identity in ids:
        controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.5))
    job = controller.process_pages(ids)
    processed = controller._jobs[job].future.result(timeout=10)
    controller.set_stage_recipe(stale, PageProcessingRequest(shadow_strength=0.2))
    generation = controller._generation
    entries = [controller.entry(identity) for identity in ids]
    backups = [(e.current_image, e.committed_processing, e.revision) for e in entries]
    if fault == "wrong_pixels":
        service._write(processed[-1].prepared.current, np.zeros_like(backups[-1][0]))
    elif fault == "unreadable":
        processed[-1].prepared.current.write_bytes(b"truncated png")
    elif fault in {"preview", "thumb"}:
        name = "preview_current.jpg" if fault == "preview" else "thumb.jpg"
        processed[-1].prepared.current.with_name(name).write_bytes(b"damaged preview")
    elif fault == "after_page":
        store = controller.session.store
        original = store.adopt_current

        def fail_last(identity, prepared, job_dir):
            original(identity, prepared, job_dir)
            if identity == last:
                raise OSError("late setter failure")

        monkeypatch.setattr(store, "adopt_current", fail_last)
    elif fault == "after_manifest":
        fail_once_after(monkeypatch, controller.session, "save_manifest")
    else:
        fail_once_after(monkeypatch, service, "_atomic_json")
    assert finish(controller, job).kind == "error"
    assert controller._generation == generation
    assert set(controller.errors) == {first, last}
    assert set(controller.drafts) == set(ids)
    assert [e.revision for e in entries] == [backup[2] for backup in backups]
    controller.close()
    assert controller.wait_closed(10)
    restored = service.ApplicationController(controller.state_dir)
    try:
        assert not restored.can_export and set(restored.errors) == {first, last}
        assert set(restored.drafts) == set(ids) and restored.drafts[stale].shadow_strength == 0.2
        for identity, (pixels, committed, _revision) in zip(ids, backups):
            entry = restored.entry(identity)
            np.testing.assert_array_equal(entry.current_image, pixels)
            assert entry.committed_processing == committed
    finally:
        restored.close()
        assert restored.wait_closed(10)


def test_partially_stale_batch_verifies_only_fresh_files(controller):
    stale, fresh = ids = add_pages(controller, 2)
    job = controller.process_pages(ids)
    processed = controller._jobs[job].future.result(timeout=10)
    controller.set_stage_recipe(stale, PageProcessingRequest(shadow_strength=0.3))
    processed[0].prepared.current.unlink()
    event = finish(controller, job)
    assert event.kind == "completed" and event.result == (fresh,)
    assert controller.entry(stale).committed_processing is None
    assert controller.entry(fresh).committed_processing is not None
    assert set(controller.drafts) == {stale} and not controller.errors
    assert set(json.loads(controller.drafts_path.read_text("utf-8"))["pages"]) == {stale}


def test_deleted_input_does_not_cancel_other_pages_in_the_batch(controller, monkeypatch):
    first, removed, last = add_pages(controller, 3)
    entered = threading.Event()
    resume = threading.Event()
    process = service.process_document_page

    def wait_on_first(pixels, request):
        if not entered.is_set():
            entered.set()
            assert resume.wait(10)
        return process(pixels, request)

    monkeypatch.setattr(service, "process_document_page", wait_on_first)
    job = controller.process_pages([first, removed, last])
    try:
        assert entered.wait(10)
        removed_path = controller.entry(removed).current_path
        controller.delete_pages([removed])
        assert not removed_path.exists()
    finally:
        resume.set()

    event = finish(controller, job)
    assert event.kind == "completed" and event.result == (first, last)
    assert all(controller.entry(identity).committed_processing for identity in (first, last))
    assert not controller.errors and not controller.drafts


@pytest.mark.parametrize("cancel", [True, False])
def test_failed_worker_records_only_fresh_errors(controller, monkeypatch, cancel):
    stale, fresh = ids = add_pages(controller, 2)

    def fail(*args):
        raise OSError("processing failed")

    if not cancel:
        monkeypatch.setattr(service, "process_document_page", fail)
    job = controller.process_pages(ids)
    if cancel:
        controller.cancel_job(job)
    controller.discard_drafts([stale])
    assert finish(controller, job).kind == ("cancelled" if cancel else "error")
    assert set(controller.errors) == set(controller.drafts) == {fresh}
    assert set(json.loads(controller.drafts_path.read_text("utf-8"))["pages"]) == {fresh}
    assert all(controller.entry(identity).committed_processing is None for identity in ids)


def test_qt_preview_uses_visible_views_and_preserves_manual_grayscale(controller, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    import cv2
    from PySide6.QtWidgets import QApplication
    from uniscan.ui import qt_app

    application = QApplication.instance() or QApplication([])
    (identity,) = add_pages(controller, 1)
    assert finish(controller, controller.process_pages([identity])).result == (identity,)
    controller.select_pages([identity])
    entry = controller.entry(identity)
    source, published = entry.original_image, entry.current_image
    # The fixture inverts the published pixels. Replaying a default recipe
    # or duplicating either input would make a visibly different comparison.
    assert not np.array_equal(source, published)
    window = qt_app.UniScanWindow(controller)
    process, read = qt_app.process_document_page, qt_app.imread_unicode
    calls, paths = [], []
    owner = threading.get_ident()

    def record_render(source, request):
        assert threading.get_ident() != owner
        calls.append(request.postprocess_name)
        return process(source, request)

    def record_read(path):
        assert threading.get_ident() != owner
        paths.append(path)
        return read(path)

    def settle():
        # Polling a document event can enqueue another preview generation.
        for _ in range(3):
            generation = window._preview_generation
            window._preview_executor.submit(lambda: None).result(timeout=10)
            window._poll()
            if generation == window._preview_generation:
                return
        pytest.fail("Preview generation did not settle")

    def preview(stage, mode):
        window.stages.setCurrentIndex(
            next(i for i, s in enumerate(qt_app.STAGES) if s.key == stage)
        )
        window.view_mode.setCurrentText(mode)
        settle()
        calls.clear()
        paths.clear()
        window._request_preview()
        settle()
        assert not window.preview_note.text()

    def check_result_views(mode, output):
        for canvas, visible, pixels in (
            (window.before, mode != "Stage output", source),
            (window.after, mode != "Stage input", output),
        ):
            assert canvas.isHidden() != visible
            if visible:
                np.testing.assert_array_equal(canvas._source, pixels)

    try:
        settle()
        monkeypatch.setattr(qt_app, "process_document_page", record_render)
        monkeypatch.setattr(qt_app, "imread_unicode", record_read)
        for mode, expected_paths in (
            ("Stage output", [entry.current_path]),
            ("Stage input", [entry.original_path]),
            ("Compare", [entry.original_path, entry.current_path]),
        ):
            preview("result", mode)
            assert paths == expected_paths and calls == []
            check_result_views(mode, published)

        controller.set_stage_recipe(identity, PageProcessingRequest(postprocess_name="Grayscale"))
        grayscale = cv2.cvtColor(cv2.cvtColor(source, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        for mode, expected_calls in (
            ("Stage output", ["Grayscale"]),
            ("Stage input", []),
            ("Compare", ["Grayscale"]),
        ):
            preview("result", mode)
            assert paths == [entry.original_path] and calls == expected_calls
            check_result_views(mode, grayscale)

        for mode, expected in (
            ("Stage input", ["None"]),
            ("Stage output", ["Grayscale"]),
            ("Compare", ["None", "Grayscale"]),
        ):
            preview("cleanup", mode)
            assert paths == [entry.original_path] and calls == expected
        np.testing.assert_array_equal(window.before._source, source)
        np.testing.assert_array_equal(window.after._source, grayscale)

        preview("boundary", "Stage output")
        assert not window.before.isHidden() and not window.after.isHidden()
        assert calls == ["None"]
        np.testing.assert_array_equal(window.before._source, source)
    finally:
        window.close()
        window._preview_executor.shutdown(wait=True, cancel_futures=True)
        window.deleteLater()
        application.processEvents()
