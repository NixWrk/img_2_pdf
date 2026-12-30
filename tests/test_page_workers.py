"""Controller page concurrency, with deterministic worker gates."""

from pathlib import Path
import tempfile
import threading
import time

import numpy as np
import pytest

from uniscan.application import controller, page_workers
from uniscan.core.processing import PageProcessingRequest


@pytest.fixture
def document():
    with tempfile.TemporaryDirectory(prefix="us-p-") as root:
        app = controller.ApplicationController(Path(root))
        try:
            pages = app.add_images([(str(i), np.full((32, 32, 3), i, np.uint8)) for i in range(5)])
            yield app, tuple(page.entry_id for page in pages)
        finally:
            app.close()
            assert app.wait_closed(10)


def finish(app, job):
    events = []
    deadline = time.monotonic() + 10
    while app.busy:
        events.extend(e for e in app.poll() if e.job_id == job)
        assert time.monotonic() < deadline
        time.sleep(0.005)
    return events


def test_book_analysis_overlaps_but_layout_follows_page_order(document, monkeypatch):
    app, ids = document
    ids = ids[:2]
    original = controller.process_document_page
    both = threading.Barrier(2, timeout=5)

    def together(image, request):
        assert request.page_layout == "none"
        both.wait()
        return original(image, request)

    monkeypatch.setattr(controller, "process_document_page", together)
    events = finish(app, app.process_pages(ids, book=True))
    assert events[-1].kind == "completed", events[-1]
    assert events[-1].result == ids
    assert tuple(e.result for e in events if e.kind == "progress") == ids + ids


def test_reverse_finish_keeps_progress_and_publication_order(document, monkeypatch):
    app, ids = document
    second_prepared = threading.Event()
    original = app.session.store.prepare_current

    def prepare(directory, pixels):
        if directory.name == ids[0]:
            assert second_prepared.wait(5)
        result = original(directory, pixels)
        if directory.name == ids[1]:
            second_prepared.set()
        return result

    monkeypatch.setattr(app.session.store, "prepare_current", prepare)
    events = finish(app, app.process_pages(ids))
    assert tuple(e.result for e in events if e.kind == "progress") == ids
    assert events[-1].kind == "completed"
    assert events[-1].result == ids


@pytest.mark.parametrize("fail", [False, True])
def test_stop_drains_both_workers_without_partial_publication(document, monkeypatch, fail):
    app, ids = document
    barrier = threading.Barrier(3, timeout=5)
    release = threading.Event()
    stopping = threading.Event()
    calls = []

    def process(pixels, request):
        number = int(pixels[0, 0, 0])
        calls.append(number)
        barrier.wait()
        if fail and number == 1:
            raise ValueError("page failed")
        deadline = time.monotonic() + 5
        while not request.cancel_cb():
            assert time.monotonic() < deadline
            time.sleep(0.005)
        stopping.set()
        assert release.wait(5)
        raise RuntimeError("sibling stopped")

    monkeypatch.setattr(controller, "process_document_page", process)
    job = app.process_pages(ids)
    try:
        barrier.wait()
        if not fail:
            app.cancel_job(job)
        assert stopping.wait(5)
        assert not app._jobs[job].future.done()
        assert Path(app._jobs[job].directory.name).exists()
    finally:
        release.set()
    event = finish(app, job)[-1]
    assert event.kind == ("error" if fail else "cancelled")
    if fail:
        assert event.message == "page failed"
    assert sorted(calls) == [0, 1]
    assert all(app.entry(i).committed_processing is None and i in app.drafts for i in ids)
    assert not list((app.state_dir / "jobs").iterdir())


def test_oversize_reservation_excludes_other_pages_and_releases(document, monkeypatch):
    app, ids = document
    source = app.entry(ids[0]).original_path
    monkeypatch.setattr(page_workers, "_BUDGET", 1024)
    request = PageProcessingRequest()
    blocked = threading.Event()

    def cancel_on_retry():
        if blocked.is_set():
            return True
        blocked.set()
        return False

    with page_workers.page_slot(source, request, lambda: False):
        with pytest.raises(RuntimeError, match="cancelled"):
            with page_workers.page_slot(source, request, cancel_on_retry):
                pytest.fail("overcommitted")
    with page_workers.page_slot(source, request, lambda: False):
        assert blocked.is_set()
