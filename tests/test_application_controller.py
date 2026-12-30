"""Service regressions: durable identities, job races, recovery and publication.

No GUI, camera, user state directory or model download is involved. Worker gates
make race ordering deterministic rather than relying on machine timing.
"""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import json
import tempfile
import threading
import time

import numpy as np
import pytest

import uniscan.application.controller as service
from uniscan.application.controller import ApplicationController, ExportBlocker
from uniscan.core.dewarp import DewarpModel
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.io.loaders import imread_unicode, imwrite_unicode
from uniscan.session import ProcessingRecipe


def image(value=120, width=40):
    return np.full((24, width, 3), value, dtype=np.uint8)


@pytest.fixture
def controllers():
    # Short paths also avoid Windows MAX_PATH artefacts in generated page trees.
    with tempfile.TemporaryDirectory(prefix="us-ctl-") as temporary:
        root = Path(temporary)
        opened = []

        def create(name="state"):
            controller = ApplicationController(root / name)
            opened.append(controller)
            return controller

        yield create, root
        for controller in reversed(opened):
            controller.close()
            assert controller.wait_closed(10), "Worker did not release isolated state"


@pytest.fixture
def controller(controllers):
    return controllers[0]()


@pytest.fixture
def processor(monkeypatch):
    prototype = process_document_page(image(), PageProcessingRequest())
    calls = []

    def fake(pixels, request):
        calls.append((pixels.copy(), request))
        return replace(prototype, image=np.full_like(pixels, round(request.shadow_strength * 100)))

    monkeypatch.setattr(service, "process_document_page", fake)
    return fake, calls


def add(controller, count=1):
    return [
        entry.entry_id
        for entry in controller.add_images(
            [(f"page-{number}", image(number + 120)) for number in range(count)]
        )
    ]


def finish(controller):
    events = []
    deadline = time.monotonic() + 10
    while controller.busy:
        events.extend(controller.poll())
        assert time.monotonic() < deadline, "Controller job timed out"
        time.sleep(0.005)
    events.extend(controller.poll())
    return events


def terminal(events, job_id):
    return next(
        event
        for event in reversed(events)
        if event.job_id == job_id and event.kind in {"completed", "stale", "cancelled", "error"}
    )


def test_add_is_durable_and_does_not_start_processing(controllers):
    create, _root = controllers
    controller = create()
    identities = add(controller, 3)
    controller.select_pages(identities[1:])
    controller.reorder([identities[2]], identities[0])
    assert not controller.busy
    assert controller.can_export
    controller.close()
    restored = create()
    assert [entry.entry_id for entry in restored.session.entries] == [
        identities[2],
        *identities[:2],
    ]
    assert set(restored.selected_ids) == set(identities[1:])
    assert restored.entry(identities[1]).current_image[0, 0, 0] == 121


def test_worker_cannot_publish_until_owner_polls(controller, processor):
    (identity,) = add(controller)
    job = controller.process_pages([identity])
    controller._jobs[job].future.result(timeout=10)
    assert controller.entry(identity).committed_processing is None
    assert controller.entry(identity).current_image[0, 0, 0] == 120
    assert controller.busy and not controller.can_export
    event = terminal(finish(controller), job)
    assert event.kind == "completed" and event.result == (identity,)
    assert controller.entry(identity).committed_processing is not None
    assert not controller.drafts and controller.can_export


@pytest.mark.parametrize("old_fails", [False, True])
def test_old_completion_cannot_overwrite_new_recipe_or_error(
    controller, processor, monkeypatch, old_fails
):
    fake, _calls = processor
    started, release = threading.Event(), threading.Event()

    def gated(pixels, request):
        if request.shadow_strength == 0.2:
            started.set()
            assert release.wait(5)
            if old_fails:
                raise RuntimeError("old job failure")
        return fake(pixels, request)

    monkeypatch.setattr(service, "process_document_page", gated)
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.2))
    old = controller.process_pages([identity])
    assert started.wait(5)
    try:
        controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.8))
        new = controller.process_pages([identity])
        controller._jobs[new].future.result(timeout=5)
        for _ in range(100):
            controller.poll()
            if controller.entry(identity).committed_processing is not None:
                break
            time.sleep(0.005)
        assert controller.entry(identity).current_image[0, 0, 0] == 80
    finally:
        release.set()
    event = terminal(finish(controller), old)
    assert event.kind == ("error" if old_fails else "stale")
    assert controller.entry(identity).current_image[0, 0, 0] == 80
    assert controller.recipe(identity).shadow_strength == 0.8
    assert not controller.drafts and not controller.errors


def test_processing_preserves_identity_across_reorder_and_selection(controller, processor):
    identities = add(controller, 3)
    controller.select_pages([identities[1]])
    controller.set_stage_recipe(identities[1], PageProcessingRequest(shadow_strength=0.3))
    job = controller.process_pages()
    controller._jobs[job].future.result(timeout=5)
    controller.reorder([identities[1]], identities[0])
    controller.select_pages([identities[2]])
    assert terminal(finish(controller), job).result == (identities[1],)
    assert controller.session.entries[0].entry_id == identities[1]
    assert controller.entry(identities[1]).current_image[0, 0, 0] == 30
    assert controller.entry(identities[2]).current_image[0, 0, 0] == 122
    assert controller.selected_ids == [identities[2]]


@pytest.mark.parametrize("mutation", ["replace", "delete", "discard"])
def test_changed_or_deleted_source_cannot_receive_pending_result(controller, processor, mutation):
    (identity,) = add(controller)
    job = controller.process_pages([identity])
    controller._jobs[job].future.result(timeout=5)
    if mutation == "replace":
        controller.replace_source(identity, image(210))
    elif mutation == "delete":
        controller.delete_pages([identity])
    else:
        controller.discard_changes([identity])
    assert terminal(finish(controller), job).kind == "stale"
    if mutation != "delete":
        assert controller.entry(identity).committed_processing is None
        assert controller.entry(identity).current_image[0, 0, 0] == (
            210 if mutation == "replace" else 120
        )


def test_failed_draft_and_committed_pixels_survive_recovery(controllers, processor, monkeypatch):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.6))
    controller.process_pages([identity])
    finish(controller)
    fingerprint = controller.entry(identity).committed_processing.current_fingerprint

    def fail(_pixels, _request):
        raise RuntimeError("synthetic processing failure")

    monkeypatch.setattr(service, "process_document_page", fail)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.4))
    job = controller.process_pages([identity])
    assert terminal(finish(controller), job).kind == "error"
    controller.close()
    restored = create()
    assert restored.drafts[identity].shadow_strength == 0.4
    assert "synthetic" in restored.errors[identity]
    assert restored.entry(identity).committed_processing.current_fingerprint == fingerprint
    assert restored.entry(identity).current_image[0, 0, 0] == 60
    with pytest.raises(ValueError, match="Cannot export"):
        restored.export_pdf(restored.state_dir / "bad.pdf")
    restored.discard_drafts([identity])
    assert restored.recipe(identity).shadow_strength == 0.6
    assert restored.can_export


def test_recovery_rejects_draft_with_changed_source_identity(controllers):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.4))
    path = controller.entry(identity).original_path
    controller.close()
    assert imwrite_unicode(path, image(230, width=47))
    restored = create()
    assert identity not in restored.drafts


def test_cancel_retains_draft_until_explicit_discard(controller, processor):
    (identity,) = add(controller)
    job = controller.process_pages([identity])
    controller._jobs[job].future.result(timeout=5)
    controller.cancel()
    assert terminal(finish(controller), job).kind == "cancelled"
    assert identity in controller.errors and identity in controller.drafts
    assert controller.entry(identity).committed_processing is None
    controller.discard_changes([identity])
    assert controller.can_export


def test_close_returns_without_waiting_but_holds_lock_and_assets(
    controllers, processor, monkeypatch
):
    create, _root = controllers
    controller = create()
    fake, _calls = processor
    started, release = threading.Event(), threading.Event()

    def gated(pixels, request):
        started.set()
        assert release.wait(5)
        return fake(pixels, request)

    monkeypatch.setattr(service, "process_document_page", gated)
    (identity,) = add(controller)
    original = controller.entry(identity).original_path
    controller.process_pages([identity])
    assert started.wait(5)
    try:
        before = time.monotonic()
        controller.close()
        assert time.monotonic() - before < 0.5
        assert not controller.wait_closed(0)
        assert original.exists()
        with pytest.raises(Exception, match="(?i)lock|another|already"):
            ApplicationController(controller.state_dir)
        controller.close()
    finally:
        release.set()
    assert controller.wait_closed(5)
    restored = create()
    assert identity in restored.drafts and identity in restored.errors
    assert restored.entry(identity).committed_processing is None
    assert original.exists()


def test_invalid_recovery_releases_constructor_lock(controllers):
    create, root = controllers
    state = root / "state"
    state.mkdir()
    (state / "application_drafts.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="autosave is missing"):
        create()
    (state / "application_drafts.json").unlink()
    assert not create().busy


def test_owner_thread_required(controller):
    with service.ThreadPoolExecutor(max_workers=1) as executor:
        with pytest.raises(RuntimeError, match="owner thread"):
            executor.submit(controller.add_images, [("wrong-thread", image())]).result()
    assert not controller.session.entries


def test_stage_commands_preserve_other_scopes_and_queue_only(controller):
    (identity,) = add(controller)
    request = PageProcessingRequest(
        deskew_method="manual",
        deskew_angle_degrees=3,
        shadow_method="auto",
        shadow_strength=0.3,
        preprocess_settings=PreprocessSettings(contrast=1.2),
    )
    controller.set_stage_recipe(identity, request)
    controller.disable_stage(identity, "deskew")
    assert controller.recipe(identity).deskew_method == "none"
    assert controller.recipe(identity).deskew_angle_degrees is None
    assert controller.recipe(identity).shadow_strength == 0.3
    controller.reset_stage(identity, "deskew")
    assert controller.recipe(identity).deskew_method == "hybrid"
    assert controller.recipe(identity).preprocess_settings.contrast == 1.2
    pair = controller.stage_preview(identity, "deskew")
    assert pair.input.deskew_method == "none"
    assert pair.output.deskew_method == "hybrid"
    assert pair.output.shadow_method == "none"
    assert not controller.busy
    with pytest.raises(ValueError, match="trusted boundary"):
        controller.reset_stage(identity, "boundary")


def test_retake_invalidates_manual_geometry_retains_photometric_settings(controller):
    (identity,) = add(controller)
    request = PageProcessingRequest(
        perspective_points=((0, 0), (39, 0), (39, 23), (0, 23)),
        deskew_method="manual",
        deskew_angle_degrees=4,
        dewarp_model=DewarpModel("textline", ((0.0, 0.0), (0.5, 0.1), (1.0, 0.0))),
        shadow_strength=0.3,
        shadow_protected_region=(0.1, 0.1, 0.4, 0.4),
        preprocess_settings=PreprocessSettings(contrast=1.2),
    )
    controller.set_stage_recipe(identity, request)
    old_source = controller.stage_source_identity(identity)
    controller.replace_source(identity, image(220, width=50))
    recipe = controller.recipe(identity)
    assert recipe.perspective_points is None and recipe.dewarp_model is None
    assert recipe.deskew_angle_degrees is None and recipe.deskew_method == "none"
    assert recipe.shadow_protected_region is None
    assert recipe.shadow_strength == 0.3 and recipe.preprocess_settings.contrast == 1.2
    assert controller.stage_source_identity(identity) != old_source
    assert identity in controller.drafts and not controller.can_export


def test_split_uses_boundary_input_then_replaces_original_position(controller):
    before, source, after = add(controller, 3)
    pixels = np.tile(np.arange(40, dtype=np.uint8)[None, :, None], (24, 1, 3))
    controller.replace_source(source, pixels)
    controller.set_stage_recipe(
        source,
        PageProcessingRequest(
            preprocess_settings=PreprocessSettings(brightness=30),
            shadow_strength=0.4,
        ),
    )
    controller.select_pages([source])
    job = controller.split_page(source, 0.25)
    controller._jobs[job].future.result(timeout=5)
    assert [entry.entry_id for entry in controller.session.entries] == [before, source, after]
    event = terminal(finish(controller), job)
    assert event.kind == "completed"
    left, right = event.result
    assert [entry.entry_id for entry in controller.session.entries] == [before, left, right, after]
    assert controller.selected_ids == [left, right]
    np.testing.assert_array_equal(controller.entry(left).original_image, pixels[:, :10])
    np.testing.assert_array_equal(controller.entry(right).original_image, pixels[:, 10:])
    assert controller.recipe(left).preprocess_settings.brightness == 30
    assert controller.recipe(right).shadow_strength == 0.4
    assert source not in controller.drafts and not controller.can_export
    manifest = json.loads(controller.autosave_path.read_text(encoding="utf-8"))
    assert [page["entryId"] for page in manifest["entries"]] == [before, left, right, after]


@pytest.mark.parametrize("failure", ["insert", "draft_save", "manifest_after_save"])
def test_split_failure_preserves_original_document_source_and_draft(
    controller, monkeypatch, failure
):
    identities = add(controller, 3)
    source = identities[1]
    controller.set_stage_recipe(source, PageProcessingRequest(shadow_strength=0.3))
    controller.select_pages([source])
    pixels = controller.entry(source).original_image.copy()
    job = controller.split_page(source, 0.5)
    controller._jobs[job].future.result(timeout=5)
    if failure == "insert":
        original = controller.session.insert_entry_after
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            return False if calls == 2 else original(*args, **kwargs)

        monkeypatch.setattr(controller.session, "insert_entry_after", fail_second)
    else:
        owner = service if failure == "draft_save" else controller.session
        name = "_atomic_json" if failure == "draft_save" else "save_manifest"
        original = getattr(owner, name)
        failed = False

        def fail_once(*args, **kwargs):
            nonlocal failed
            if not failed:
                failed = True
                if failure == "manifest_after_save":
                    original(*args, **kwargs)
                raise OSError("synthetic durable write failure")
            return original(*args, **kwargs)

        monkeypatch.setattr(owner, name, fail_once)
    assert terminal(finish(controller), job).kind == "error"
    assert [entry.entry_id for entry in controller.session.entries] == identities
    assert controller.selected_ids == [source]
    np.testing.assert_array_equal(controller.entry(source).original_image, pixels)
    assert controller.recipe(source).shadow_strength == 0.3
    assert set(controller.drafts) == {source}
    manifest = json.loads(controller.autosave_path.read_text(encoding="utf-8"))
    assert [page["entryId"] for page in manifest["entries"]] == identities


def test_split_stale_if_source_changes_before_poll(controller):
    (source,) = add(controller)
    job = controller.split_page(source, 0.5)
    controller._jobs[job].future.result(timeout=5)
    controller.replace_source(source, image(210))
    assert terminal(finish(controller), job).kind == "stale"
    assert [entry.entry_id for entry in controller.session.entries] == [source]
    assert controller.entry(source).original_image[0, 0, 0] == 210


@pytest.mark.parametrize("ratio", [0, 1, -0.5, float("nan"), float("inf")])
def test_invalid_split_ratio_is_rejected_before_creating_job(controller, ratio):
    (source,) = add(controller)
    with pytest.raises(ValueError, match="ratio"):
        controller.split_page(source, ratio)
    assert not controller.busy


def test_pdf_publication_is_delayed_and_uses_document_order(controller):
    import pypdfium2 as pdfium

    identities = add(controller, 2)
    controller.reorder([identities[1]], identities[0])
    output = controller.state_dir / "result.pdf"
    job = controller.export_pdf(output)
    controller._jobs[job].future.result(timeout=10)
    assert not output.exists()
    assert terminal(finish(controller), job).kind == "completed"
    with pdfium.PdfDocument(output) as document:
        assert len(document) == 2
        for number, value in enumerate((121, 120)):
            page = document[number]
            bitmap = page.render(scale=4)
            assert abs(float(np.median(bitmap.to_numpy())) - value) < 2
            bitmap.close()
            page.close()


@pytest.mark.parametrize("mutation", ["draft", "reorder", "add", "cancel"])
def test_changed_document_never_publishes_stale_pdf(controller, mutation):
    identities = add(controller, 2)
    output = controller.state_dir / "result.pdf"
    output.write_bytes(b"previous export")
    job = controller.export_pdf(output)
    controller._jobs[job].future.result(timeout=10)
    if mutation == "draft":
        controller.set_stage_recipe(identities[0], PageProcessingRequest(shadow_strength=0.2))
    elif mutation == "reorder":
        controller.reorder([identities[1]], identities[0])
    elif mutation == "add":
        add(controller)
    else:
        controller.cancel()
    assert terminal(finish(controller), job).kind == (
        "cancelled" if mutation == "cancel" else "stale"
    )
    assert output.read_bytes() == b"previous export"
    assert not list(output.parent.glob("*.controller-*.pdf"))


def test_image_export_preserves_unrelated_files_and_updates_owned_pages(controller):
    identities = add(controller, 2)
    output = controller.state_dir / "output"
    output.mkdir()
    (output / "notes.txt").write_text("keep", encoding="utf-8")
    job = controller.export_images(output)
    assert terminal(finish(controller), job).kind == "completed"
    assert (output / "notes.txt").read_text() == "keep"
    assert imread_unicode(output / "page_00002.png")[0, 0, 0] == 121
    controller.delete_pages([identities[1]])
    job = controller.export_images(output)
    assert terminal(finish(controller), job).kind == "completed"
    assert (output / "notes.txt").exists()
    assert not (output / "page_00002.png").exists()


def test_image_export_refuses_unowned_collision(controller):
    add(controller)
    output = controller.state_dir / "output"
    output.mkdir()
    collision = output / "page_00001.png"
    collision.write_bytes(b"unrelated original")
    job = controller.export_images(output)
    assert terminal(finish(controller), job).kind == "error"
    assert collision.read_bytes() == b"unrelated original"


def test_process_publication_rolls_back_entire_batch_on_second_write_failure(
    controller, processor, monkeypatch
):
    identities = add(controller, 2)
    job = controller.process_pages(identities)
    controller._jobs[job].future.result(timeout=5)
    store = controller.session.store
    original = store.adopt_current
    failed = False

    def fail_second(identity, prepared, job_dir):
        nonlocal failed
        if identity == identities[1] and not failed:
            failed = True
            raise OSError("second page cannot be written")
        original(identity, prepared, job_dir)

    monkeypatch.setattr(store, "adopt_current", fail_second)
    assert terminal(finish(controller), job).kind == "error"
    for number, identity in enumerate(identities):
        assert controller.entry(identity).current_image[0, 0, 0] == number + 120
        assert controller.entry(identity).committed_processing is None
        assert identity in controller.drafts and identity in controller.errors


def test_import_uses_pipeline_proposals_and_waits_for_poll(controller, monkeypatch):
    from types import SimpleNamespace

    calls = []
    corners = np.array([[0, 0], [39, 0], [39, 23], [0, 23]], dtype=np.float32)

    def loaded(paths, **kwargs):
        calls.append((paths, kwargs))
        yield "rasterized.pdf#1", image(200)

    def pipeline(items, *, options, cancel_cb):
        assert options.detect_document and options.detect_proposal_only
        assert not options.two_page_mode
        name, pixels = items[0]
        return [
            SimpleNamespace(
                name=name,
                raw=pixels,
                warped=image(10),
                contour=corners,
                backend="test",
                needs_review=False,
                review_reasons=(),
            )
        ]

    monkeypatch.setattr(service, "iter_input_items", loaded)
    monkeypatch.setattr(service, "process_loaded_items", pipeline)
    job = controller.import_paths([controller.state_dir / "input.pdf"], pdf_dpi=144)
    (staged,) = controller._jobs[job].future.result(timeout=5)
    assert not controller.session.entries
    assert not list(controller.session.store.pages_dir.iterdir())
    assert staged.thumb_path.is_file() and staged.preview_current_path.is_file()
    with monkeypatch.context() as publish:
        publish.setattr(
            controller.session.store,
            "_write_page_set",
            lambda *_a, **_kw: pytest.fail("Publication re-encoded a staged page"),
        )
        publish.setattr(
            service, "_read", lambda *_a: pytest.fail("Publication decoded a staged page")
        )
        assert terminal(finish(controller), job).kind == "completed"
    assert calls[0][1]["pdf_dpi"] == 144
    (entry,) = controller.session.entries
    assert entry.original_image[0, 0, 0] == 200
    assert entry.crop_state == "proposed"
    assert entry.committed_processing is None and not controller.busy


def test_import_failure_never_commits_partial_document(controller, monkeypatch):
    (before,) = add(controller)

    def loaded(_paths, **_kwargs):
        yield "first.png", image(200)
        raise OSError("second input unreadable")

    monkeypatch.setattr(service, "iter_input_items", loaded)
    # Keep detection local and lightweight; the publication failure is the target.
    from types import SimpleNamespace

    monkeypatch.setattr(
        service,
        "process_loaded_items",
        lambda items, **kwargs: [
            SimpleNamespace(
                name=items[0][0],
                raw=items[0][1],
                warped=items[0][1],
                contour=None,
                backend=None,
                needs_review=True,
                review_reasons=("test",),
            )
        ],
    )
    job = controller.import_paths([controller.state_dir / "input.png"])
    assert terminal(finish(controller), job).kind == "error"
    assert [entry.entry_id for entry in controller.session.entries] == [before]


def test_automatic_processing_preserves_saved_manual_and_lens_choices(controller, processor):
    _fake, calls = processor
    (identity,) = add(controller)
    request = PageProcessingRequest(
        deskew_method="manual",
        deskew_angle_degrees=2,
        shadow_method="none",
        postprocess_name="Grayscale",
        preprocess_settings=PreprocessSettings(contrast=1.25, brightness=10),
    )
    controller.set_stage_recipe(identity, request)
    controller.process_pages([identity], automatic=True)
    finish(controller)
    applied = calls[-1][1]
    assert applied.deskew_method == "manual" and applied.deskew_angle_degrees == 2
    assert applied.shadow_method == "none" and applied.postprocess_name == "Grayscale"
    assert applied.preprocess_settings.contrast == 1.25
    # Automatic rerun also preserves the now-committed recipe.
    controller.process_pages([identity], automatic=True)
    finish(controller)
    assert calls[-1][1].deskew_angle_degrees == 2


def test_draft_save_failure_rolls_back_recipe_and_keeps_previous_error(controller, monkeypatch):
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.3))
    controller.errors[identity] = "previous failure"
    controller.save()
    previous = service._atomic_json
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("draft disk full")
        return previous(*args, **kwargs)

    monkeypatch.setattr(service, "_atomic_json", fail_once)
    with pytest.raises(OSError, match="disk full"):
        controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.8))
    assert controller.recipe(identity).shadow_strength == 0.3
    assert controller.errors[identity] == "previous failure"
    saved = json.loads(controller.drafts_path.read_text(encoding="utf-8"))
    assert saved["pages"][identity]["error"] == "previous failure"


def test_disabling_committed_boundary_removes_stale_contour_metadata(controller, processor):
    (identity,) = add(controller)
    controller.set_stage_recipe(
        identity,
        PageProcessingRequest(
            perspective_points=((0, 0), (39, 0), (39, 23), (0, 23)),
        ),
    )
    controller.process_pages([identity])
    finish(controller)
    assert controller.entry(identity).detected_contour is not None
    controller.disable_stage(identity, "boundary")
    controller.process_pages([identity])
    finish(controller)
    entry = controller.entry(identity)
    assert entry.detected_contour is None and entry.detected_backend is None
    assert entry.crop_state == "none" and not entry.needs_review


def test_split_applies_perspective_before_cut_and_keeps_cleanup_pending(controller):
    (source,) = add(controller)
    pixels = np.tile(np.arange(40, dtype=np.uint8)[None, :, None], (24, 1, 3))
    controller.replace_source(source, pixels)
    request = PageProcessingRequest(
        perspective_points=((5, 0), (35, 0), (35, 23), (5, 23)),
        preprocess_settings=PreprocessSettings(brightness=30),
    )
    controller.set_stage_recipe(source, request)
    expected = process_document_page(pixels, controller.stage_preview(source, "spread").input).image
    job = controller.split_page(source, 0.5)
    left, right = terminal(finish(controller), job).result
    combined = np.concatenate(
        [controller.entry(left).original_image, controller.entry(right).original_image], axis=1
    )
    np.testing.assert_array_equal(combined, expected)
    assert controller.recipe(left).perspective_points is None
    assert controller.recipe(left).preprocess_settings.brightness == 30


def test_split_children_and_drafts_survive_recovery_in_document_order(controllers):
    create, _root = controllers
    controller = create()
    before, source, after = add(controller, 3)
    controller.set_stage_recipe(source, PageProcessingRequest(shadow_strength=0.3))
    job = controller.split_page(source, 0.4)
    left, right = terminal(finish(controller), job).result
    controller.close()
    restored = create()
    assert [entry.entry_id for entry in restored.session.entries] == [before, left, right, after]
    assert restored.recipe(left).shadow_strength == 0.3
    assert restored.recipe(right).shadow_strength == 0.3
    assert set(restored.drafts) == {left, right}


def test_book_import_keeps_single_page_boundaries_editable(controller, monkeypatch):
    from uniscan.core.pipeline import PageResult

    original = np.full((600, 400, 3), 205, np.uint8)
    original[14:16, 5:12] = (101, 51, 185)
    crop = original[30:-30, 30:-30]
    points = np.float32([[30, 30], [369, 30], [369, 569], [30, 569]])
    path = controller.state_dir / "leaf.png"
    assert imwrite_unicode(path, original)
    page = PageResult("leaf", original, crop, crop, points, "cv_hybrid", True, None)
    monkeypatch.setattr(service, "process_loaded_items", lambda *_args, **_kw: [page])
    job = controller.import_paths([path], split_spreads=True)
    (entry_id,) = terminal(finish(controller), job).result
    entry = controller.entry(entry_id)
    np.testing.assert_array_equal(entry.original_image, original)
    np.testing.assert_array_equal(entry.automatic_contour, points)
    assert entry.crop_state == "proposed"


def test_pdf_import_actually_rasterizes_pages(controller, monkeypatch):
    from types import SimpleNamespace
    from uniscan.export import export_pages_as_pdf

    source = controller.state_dir / "input.pdf"
    export_pages_as_pdf([image(130), image(210)], out_pdf=source, dpi=100)
    calls = []

    def pipeline(items, **_kwargs):
        name, pixels = items[0]
        calls.append(pixels.copy())
        return [
            SimpleNamespace(
                name=name,
                raw=pixels,
                warped=pixels,
                contour=None,
                backend=None,
                needs_review=True,
                review_reasons=(),
            )
        ]

    monkeypatch.setattr(service, "process_loaded_items", pipeline)
    job = controller.import_paths([source], pdf_dpi=100)
    assert terminal(finish(controller), job).kind == "completed"
    assert len(controller.session.entries) == 2
    assert [round(float(np.median(pixels))) for pixels in calls] == [130, 210]
    assert all(pixels.shape[1] >= 39 for pixels in calls)


def test_import_publication_rolls_back_if_second_page_cannot_persist(controller, monkeypatch):
    from types import SimpleNamespace

    (before,) = add(controller)
    monkeypatch.setattr(
        service,
        "iter_input_items",
        lambda *args, **kwargs: iter(
            [
                ("first", image(130)),
                ("second", image(210)),
            ]
        ),
    )
    monkeypatch.setattr(
        service,
        "process_loaded_items",
        lambda items, **kwargs: [
            SimpleNamespace(
                name=items[0][0],
                raw=items[0][1],
                warped=items[0][1],
                contour=None,
                backend=None,
                needs_review=True,
                review_reasons=(),
            )
        ],
    )
    original = controller.session.add_entry
    calls = 0

    def fail_second(entry):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("second page disk full")
        return original(entry)

    monkeypatch.setattr(controller.session, "add_entry", fail_second)
    job = controller.import_paths([controller.state_dir / "input.png"])
    assert terminal(finish(controller), job).kind == "error"
    assert [entry.entry_id for entry in controller.session.entries] == [before]
    saved = json.loads(controller.autosave_path.read_text(encoding="utf-8"))
    assert [entry["entryId"] for entry in saved["entries"]] == [before]


@pytest.mark.parametrize("fault", ["cancel", "missing_thumb", "occupied_target"])
def test_staged_import_rollback_and_retry_preserve_existing_pages(controller, fault):
    (before,) = add(controller)
    sources = []
    for i, value in enumerate((58, 240)):
        path = controller.state_dir / f"scan-{i}.png"
        assert imwrite_unicode(path, image(value))
        sources.append(path)
    job = controller.import_paths(sources, detect_document=False)
    staged = controller._jobs[job].future.result(timeout=10)
    target = controller.session.store.pages_dir / staged[-1].entry_id
    if fault == "cancel":
        controller.cancel_job(job)
    elif fault == "missing_thumb":
        staged[-1].thumb_path.unlink()
    else:
        target.mkdir()
        (target / "marker").write_bytes(b"occupied")
    event = terminal(finish(controller), job)
    assert event.kind == ("cancelled" if fault == "cancel" else "error")
    assert [entry.entry_id for entry in controller.session.entries] == [before]
    assert not (controller.session.store.pages_dir / staged[0].entry_id).exists()
    if fault == "occupied_target":
        assert (target / "marker").read_bytes() == b"occupied"
    assert not list((controller.state_dir / "jobs").iterdir())
    retry = controller.import_paths(sources, detect_document=False)
    assert terminal(finish(controller), retry).kind == "completed"
    assert [e.name for e in controller.session.entries] == ["page-0", "scan-0.png", "scan-1.png"]


def test_images_export_reorder_before_poll_preserves_previous_target(controller):
    identities = add(controller, 2)
    output = controller.state_dir / "output"
    job = controller.export_images(output)
    assert terminal(finish(controller), job).kind == "completed"
    original = (output / "page_00001.png").read_bytes()
    job = controller.export_images(output)
    controller._jobs[job].future.result(timeout=10)
    controller.reorder([identities[1]], identities[0])
    assert terminal(finish(controller), job).kind == "stale"
    assert (output / "page_00001.png").read_bytes() == original


def test_failed_retake_restores_source_committed_pixels_and_recipe(
    controller, processor, monkeypatch
):
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.3))
    controller.process_pages([identity])
    finish(controller)
    source = controller.entry(identity).original_image.copy()
    current = controller.entry(identity).current_image.copy()
    committed = controller.entry(identity).committed_processing
    previous = service._atomic_json
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("retake draft disk full")
        return previous(*args, **kwargs)

    monkeypatch.setattr(service, "_atomic_json", fail_once)
    with pytest.raises(OSError, match="disk full"):
        controller.replace_source(identity, image(230, width=60))
    np.testing.assert_array_equal(controller.entry(identity).original_image, source)
    np.testing.assert_array_equal(controller.entry(identity).current_image, current)
    assert controller.entry(identity).committed_processing == committed
    assert not controller.drafts and controller.can_export


def legacy_sidecar(controller, identity, *, recipe=None, ratio=None, stale=False):
    path = controller.entry(identity).original_path
    stat = path.stat()
    source = [str(path), stat.st_size, stat.st_mtime_ns + int(stale)]
    payload = {"schemaVersion": 1, "pages": {}, "splits": {}}
    if recipe is not None:
        payload["pages"][identity] = {
            "source": source,
            "recipe": ProcessingRecipe.from_request(recipe).to_payload(),
        }
    if ratio is not None:
        payload["splits"][identity] = {"source": source, "revision": 0, "ratio": ratio}
    # Capture the stamp after the last save, as the legacy app does.
    controller.close()
    data = json.dumps(payload).encode("utf-8")
    controller.legacy_drafts_path.write_bytes(data)
    return data


def test_legacy_manual_draft_migrates_without_changing_sidecar(controllers):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    recipe = PageProcessingRequest(
        deskew_method="manual",
        deskew_angle_degrees=3,
        preprocess_settings=PreprocessSettings(contrast=1.3),
    )
    legacy = legacy_sidecar(controller, identity, recipe=recipe)
    restored = create()
    assert restored.drafts_path.name == "application_drafts.json"
    assert restored.legacy_drafts_path.read_bytes() == legacy
    assert restored.recipe(identity).deskew_angle_degrees == 3
    assert restored.recipe(identity).preprocess_settings.contrast == 1.3
    assert not restored.can_export
    assert any(event.kind == "recovery" for event in restored.poll())
    restored.discard_drafts([identity])
    restored.close()
    reopened = create()
    assert not reopened.drafts  # An acknowledged legacy file is not replayed.
    assert reopened.legacy_drafts_path.read_bytes() == legacy
    assert reopened.can_export


def test_legacy_split_only_survives_restarts_and_blocks_export_until_applied(controllers):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    legacy = legacy_sidecar(controller, identity, ratio=0.3)
    restored = create()
    assert restored.pending_splits == {identity: 0.3}
    assert not restored.can_export
    with pytest.raises(ValueError, match="Recovered split"):
        restored.process_pages([identity])
    restored.close()
    reopened = create()
    assert reopened.pending_splits == {identity: 0.3}
    job = reopened.split_page(identity, reopened.pending_splits[identity])
    assert terminal(finish(reopened), job).kind == "completed"
    assert not reopened.pending_splits
    assert reopened.legacy_drafts_path.read_bytes() == legacy


def test_unverified_legacy_source_is_retained_and_requires_explicit_review(controllers):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    legacy = legacy_sidecar(
        controller, identity, recipe=PageProcessingRequest(deskew_angle_degrees=4), stale=True
    )
    restored = create()
    assert identity not in restored.drafts
    assert identity in restored.legacy_recovery
    assert not restored.can_export
    assert any("Unverified" in event.message for event in restored.poll())
    restored.close()
    reopened = create()
    assert identity in reopened.legacy_recovery and not reopened.can_export
    reopened.discard_legacy_recovery()
    assert reopened.can_export
    assert reopened.legacy_drafts_path.read_bytes() == legacy


def test_new_service_recipe_wins_legacy_conflict_without_losing_either(controllers):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.8))
    legacy = legacy_sidecar(controller, identity, recipe=PageProcessingRequest(shadow_strength=0.3))
    restored = create()
    assert restored.recipe(identity).shadow_strength == 0.8
    assert identity in restored.legacy_recovery
    saved_legacy = restored.legacy_recovery[identity]["page"]["recipe"]
    assert ProcessingRecipe.from_payload(saved_legacy).to_request().shadow_strength == 0.3
    assert restored.legacy_drafts_path.read_bytes() == legacy


def test_corrupt_legacy_file_is_never_overwritten_or_silently_ignored(controllers):
    create, _root = controllers
    controller = create()
    add(controller)
    controller.close()
    data = b"{ broken pending settings"
    controller.legacy_drafts_path.write_bytes(data)
    restored = create()
    assert restored.legacy_drafts_path.read_bytes() == data
    assert "sidecar" in restored.legacy_recovery and not restored.can_export
    assert any(event.kind == "recovery" for event in restored.poll())
    restored.save()
    assert restored.legacy_drafts_path.read_bytes() == data


def test_processing_source_with_baked_crop_retains_its_crop_metadata(controller, processor):
    (identity,) = add(controller)
    entry = controller.entry(identity)
    entry.crop_state = "applied"
    entry.detected_backend = "baked-source"
    entry.detected_contour = np.array([[0, 0], [39, 0], [39, 23], [0, 23]], dtype=np.float32)
    controller.process_pages([identity])
    finish(controller)
    assert entry.crop_state == "applied" and entry.detected_backend == "baked-source"
    assert entry.detected_contour is not None


def test_set_split_ratio_persists_without_invisible_permanent_gate(controllers):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    controller.set_split_ratio(identity, 0.4)
    assert controller.pending_splits == {identity: 0.4}
    assert not controller.can_export and not controller.busy
    controller.close()
    restored = create()
    assert restored.pending_splits == {identity: 0.4}
    assert any("split" in event.message.lower() for event in restored.poll())
    restored.discard_drafts([identity])
    assert restored.can_export


def test_legacy_archive_is_exact_and_details_are_detached(controllers):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    legacy = legacy_sidecar(
        controller, identity, recipe=PageProcessingRequest(deskew_angle_degrees=4), stale=True
    )
    restored = create()
    details = restored.legacy_recovery_details()
    assert details["path"] == str(restored.legacy_drafts_path)
    details["records"].clear()
    assert identity in restored.legacy_recovery
    archived = restored.archive_legacy_recovery()
    assert archived.read_bytes() == legacy
    assert restored.legacy_drafts_path.read_bytes() == legacy
    assert not restored.legacy_recovery and restored.can_export
    restored.close()
    reopened = create()
    assert reopened.can_export and not reopened.legacy_recovery


def test_split_position_change_invalidates_inflight_split_and_persists(controller):
    (source,) = add(controller)
    controller.set_split_position(source, 0.3)
    job = controller.split_page(source, 0.3)
    controller._jobs[job].future.result(timeout=5)
    controller.set_split_position(source, 0.7)
    assert terminal(finish(controller), job).kind == "stale"
    assert [entry.entry_id for entry in controller.session.entries] == [source]
    assert controller.pending_splits == {source: 0.7}
    saved = json.loads(controller.drafts_path.read_text(encoding="utf-8"))
    assert saved["splits"][source]["ratio"] == 0.7
    assert not controller.can_export
    controller.discard_drafts([source])
    assert controller.can_export


def test_undo_after_commit_restores_recipe_as_durable_draft_without_replacing_pixels(
    controller, processor
):
    (identity,) = add(controller)
    baseline = controller.recipe(identity)
    controller.set_stage_recipe(identity, replace(baseline, shadow_strength=0.3))
    job = controller.process_pages([identity])
    assert terminal(finish(controller), job).kind == "completed"
    entry = controller.entry(identity)
    committed, pixels = entry.committed_processing, entry.current_image.copy()
    version = controller._versions[identity]

    assert controller.can_undo(identity)
    assert controller.undo_edit(identity)
    assert controller.recipe(identity) == baseline
    assert identity in controller.drafts and not controller.can_export
    assert controller._versions[identity] > version
    assert entry.committed_processing == committed
    np.testing.assert_array_equal(entry.current_image, pixels)
    saved = json.loads(controller.drafts_path.read_text(encoding="utf-8"))
    assert (
        ProcessingRecipe.from_payload(saved["pages"][identity]["recipe"]).to_request() == baseline
    )
    assert any(event.kind == "document" and event.result == identity for event in controller.poll())
    assert not controller.can_undo(identity)
    assert not controller.undo_edit(identity)

    job = controller.process_pages([identity])
    assert terminal(finish(controller), job).kind == "completed"
    assert controller.can_export
    assert not controller.can_undo(identity)
    assert controller.entry(identity).current_image[0, 0, 0] == 100


def test_processing_and_automatic_reruns_do_not_create_undo_steps(controller, processor):
    (identity,) = add(controller)
    for automatic in (True, False, True):
        job = controller.process_pages([identity], automatic=automatic)
        assert terminal(finish(controller), job).kind == "completed"
        assert not controller.can_undo(identity)
    controller.set_stage_recipe(identity, replace(controller.recipe(identity), shadow_strength=0.4))
    history = controller._edit_history.copy()
    for automatic in (False, True):
        job = controller.process_pages([identity], automatic=automatic)
        assert terminal(finish(controller), job).kind == "completed"
        assert controller._edit_history == history
    assert controller.undo_edit(identity)
    assert controller.recipe(identity).shadow_strength == 1.0
    assert not controller.can_undo(identity)


def test_undo_reset_and_disable_preserves_other_stages_and_detaches_settings(controller):
    (identity,) = add(controller)
    request = PageProcessingRequest(
        deskew_method="manual",
        deskew_angle_degrees=3,
        shadow_strength=0.3,
        preprocess_settings=PreprocessSettings(contrast=1.2),
    )
    controller.set_stage_recipe(identity, request)
    controller.disable_stage(identity, "deskew")
    controller.reset_stage(identity, "deskew")
    request.preprocess_settings.contrast = 2.0
    assert controller.undo_edit(identity)
    assert controller.recipe(identity).deskew_method == "none"
    assert controller.undo_edit(identity)
    restored = controller.recipe(identity)
    assert restored.deskew_method == "manual" and restored.deskew_angle_degrees == 3
    assert restored.shadow_strength == 0.3 and restored.preprocess_settings.contrast == 1.2
    restored.preprocess_settings.contrast = 4.0
    assert controller.recipe(identity).preprocess_settings.contrast == 1.2
    assert controller.undo_edit(identity)
    assert controller.recipe(identity) == PageProcessingRequest()
    assert controller.can_export and not controller.can_undo(identity)


def test_undo_history_is_per_page_and_independent_of_reorder_and_selection(controller):
    first, second = add(controller, 2)
    controller.set_stage_recipe(first, PageProcessingRequest(shadow_strength=0.2))
    controller.set_stage_recipe(second, PageProcessingRequest(shadow_strength=0.8))
    controller.set_stage_recipe(first, PageProcessingRequest(shadow_strength=0.4))
    controller.reorder([second], first)
    controller.select_pages([second])
    second_version = controller._versions[second]
    assert controller.undo_edit(first)
    assert controller.recipe(first).shadow_strength == 0.2
    assert controller.recipe(second).shadow_strength == 0.8
    assert controller._versions[second] == second_version
    assert controller.selected_ids == [second]
    assert [entry.entry_id for entry in controller.session.entries] == [second, first]
    assert controller.undo_edit(second)
    assert controller.recipe(second) == PageProcessingRequest()
    assert not controller.can_undo(second)
    assert controller.undo_edit(first)
    assert not controller.can_undo(first)


def test_undo_retains_only_the_last_50_changed_edits_per_page(controller):
    first, second = add(controller, 2)
    controller.set_stage_recipe(second, PageProcessingRequest(shadow_strength=0.8))
    for number in range(1, 61):
        controller.set_stage_recipe(first, PageProcessingRequest(shadow_strength=number / 100))
    # Re-saving unchanged settings must not evict a useful edit.
    controller.set_stage_recipe(first, controller.recipe(first))
    for number in range(59, 9, -1):
        assert controller.undo_edit(first)
        assert controller.recipe(first).shadow_strength == number / 100
    assert not controller.can_undo(first) and not controller.undo_edit(first)
    assert controller.recipe(first).shadow_strength == 0.1
    assert controller.can_undo(second)
    assert controller.undo_edit(second)


def test_undo_restores_recipe_and_split_marker_together_without_spurious_drafts(controller):
    (identity,) = add(controller)
    controller.set_split_position(identity, 0.3)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.4))
    controller.set_split_ratio(identity, 0.7)
    assert controller.undo_edit(identity)
    assert controller.pending_splits == {identity: 0.3}
    assert controller.recipe(identity).shadow_strength == 0.4
    assert controller.undo_edit(identity)
    assert controller.pending_splits == {identity: 0.3}
    assert not controller.drafts
    assert controller.undo_edit(identity)
    assert not controller.pending_splits and not controller.drafts
    assert controller.can_export
    saved = json.loads(controller.drafts_path.read_text(encoding="utf-8"))
    assert not saved["pages"] and not saved["splits"]


def test_discard_undo_restores_latest_recipe_and_split_once_per_page(controller):
    first, second = add(controller, 2)
    baseline = PageProcessingRequest(
        deskew_method="manual",
        deskew_angle_degrees=3,
        shadow_strength=0.3,
        preprocess_settings=PreprocessSettings(contrast=1.2),
    )
    controller.set_stage_recipe(first, baseline)
    latest = replace(baseline, deskew_angle_degrees=4)
    controller.set_stage_recipe(first, latest)
    controller.set_split_position(first, 0.6)
    controller.set_stage_recipe(second, replace(baseline, deskew_angle_degrees=7))
    controller.set_split_position(second, 0.3)
    previous = controller._edit_history.copy()

    controller.discard_drafts([second, first, first])
    assert not controller.drafts and not controller.pending_splits and controller.can_export
    assert all(
        len(controller._edit_history[identity]) == len(previous[identity]) + 1
        for identity in (first, second)
    )
    second_history, second_version = controller._edit_history[second], controller._versions[second]
    assert controller.undo_edit(first)
    assert controller.recipe(first) == latest and first in controller.drafts
    assert controller.pending_splits == {first: 0.6}
    assert controller.recipe(second) == PageProcessingRequest() and second not in controller.drafts
    assert controller._edit_history[second] == second_history
    assert controller._versions[second] == second_version
    assert controller.undo_edit(second)
    assert controller.recipe(second).deskew_angle_degrees == 7
    assert controller.pending_splits == {first: 0.6, second: 0.3}
    assert controller.undo_edit(first)  # The previous split-marker edit.
    assert controller.recipe(first) == latest and first not in controller.pending_splits
    assert controller.undo_edit(first)  # The previous recipe edit, 4 -> 3.
    assert controller.recipe(first) == baseline
    saved = json.loads(controller.drafts_path.read_text(encoding="utf-8"))
    assert ProcessingRecipe.from_payload(saved["pages"][first]["recipe"]).to_request() == baseline
    assert saved["splits"][second]["ratio"] == 0.3


def test_discard_without_recipe_or_split_changes_adds_no_undo_step(controller, processor):
    first, second = add(controller, 2)
    controller.set_stage_recipe(first, PageProcessingRequest(deskew_angle_degrees=3))
    controller.process_pages([first])
    finish(controller)
    previous = controller._edit_history.copy()
    controller.discard_drafts([first, second])
    assert controller._edit_history == previous
    controller.errors[first] = "previous failure"
    controller.legacy_recovery[first] = {"reason": "untrusted legacy record"}
    controller.discard_drafts([first, second])
    assert not controller.errors and not controller.legacy_recovery
    assert controller._edit_history == previous
    assert not controller.can_undo(second)
    assert controller.undo_edit(first)
    assert controller.recipe(first) == PageProcessingRequest()


def test_discard_matching_recipe_draft_is_undoable(controller):
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, controller.recipe(identity))
    controller.discard_drafts([identity])
    assert not controller.drafts and controller.can_export
    assert controller.undo_edit(identity)
    assert controller.recipe(identity) == PageProcessingRequest()
    assert identity in controller.drafts and not controller.can_export
    assert controller.undo_edit(identity)
    assert not controller.drafts and controller.can_export
    assert not controller.can_undo(identity)


def test_discard_split_only_is_undoable_without_creating_a_recipe_draft(controller):
    (identity,) = add(controller)
    controller.set_split_position(identity, 0.4)
    controller.discard_changes([identity])
    assert not controller.pending_splits and controller.can_export
    assert controller.undo_edit(identity)
    assert controller.pending_splits == {identity: 0.4}
    assert not controller.drafts and not controller.can_export
    assert controller.undo_edit(identity)
    assert not controller.pending_splits and controller.can_export
    assert not controller.can_undo(identity)


@pytest.mark.parametrize("failure", ["draft_save", "manifest_after_save"])
def test_failed_batch_discard_restores_all_pending_state_guards_and_history(
    controller,
    monkeypatch,
    failure,
):
    first, second = add(controller, 2)
    controller.set_stage_recipe(
        first, PageProcessingRequest(deskew_method="manual", deskew_angle_degrees=3)
    )
    controller.set_stage_recipe(
        first, PageProcessingRequest(deskew_method="manual", deskew_angle_degrees=4)
    )
    controller.set_stage_recipe(second, PageProcessingRequest(shadow_strength=0.7))
    controller.set_split_position(first, 0.4)
    controller.errors[first] = "first failure"
    controller.errors[second] = "second failure"
    controller.legacy_recovery[first] = {"reason": "untrusted legacy record"}
    controller.save()
    drafts, errors = controller.drafts.copy(), controller.errors.copy()
    splits, recovery = controller.pending_splits.copy(), controller.legacy_recovery.copy()
    versions, generation = controller._versions.copy(), controller._generation
    history = controller._edit_history.copy()
    durable = json.loads(controller.drafts_path.read_text(encoding="utf-8"))
    owner = service if failure == "draft_save" else controller.session
    name = "_atomic_json" if failure == "draft_save" else "save_manifest"
    original = getattr(owner, name)
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            if failure == "manifest_after_save":
                original(*args, **kwargs)
            raise OSError("discard persistence failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, fail_once)
    with pytest.raises(OSError, match="discard persistence"):
        controller.discard_drafts([first, second])
    assert controller.drafts == drafts and controller.errors == errors
    assert controller.pending_splits == splits and controller.legacy_recovery == recovery
    assert controller._versions == versions and controller._generation == generation
    assert controller._edit_history == history
    assert json.loads(controller.drafts_path.read_text(encoding="utf-8")) == durable
    controller.discard_drafts([first, second])
    assert controller.undo_edit(first)
    assert controller.recipe(first).deskew_angle_degrees == 4
    assert controller.pending_splits == {first: 0.4}
    assert first in controller.drafts and second not in controller.drafts
    assert not controller.errors and not controller.legacy_recovery


@pytest.mark.parametrize("old_fails", [False, True])
def test_undo_invalidates_running_processing_and_rejects_its_pixels_or_error(
    controller,
    processor,
    monkeypatch,
    old_fails,
):
    fake, _calls = processor
    started, release = threading.Event(), threading.Event()

    def gated(pixels, request):
        started.set()
        assert release.wait(5)
        if old_fails:
            raise RuntimeError("obsolete processing failure")
        return fake(pixels, request)

    monkeypatch.setattr(service, "process_document_page", gated)
    (identity,) = add(controller)
    pixels = controller.entry(identity).current_image.copy()
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.2))
    job = controller.process_pages([identity])
    assert started.wait(5)
    try:
        snapshot = controller._jobs[job].snapshots[0]
        assert controller.undo_edit(identity)
        assert controller._versions[identity] > snapshot.version
        assert not controller._fresh(snapshot)
    finally:
        release.set()
    assert terminal(finish(controller), job).kind == ("error" if old_fails else "stale")
    assert controller.entry(identity).committed_processing is None
    np.testing.assert_array_equal(controller.entry(identity).current_image, pixels)
    assert controller.recipe(identity) == PageProcessingRequest()
    assert not controller.drafts and not controller.errors and controller.can_export


def test_undo_split_position_rejects_prepared_split_publication(controller):
    (identity,) = add(controller)
    controller.set_split_position(identity, 0.3)
    job = controller.split_page(identity, 0.3)
    controller._jobs[job].future.result(timeout=5)
    assert controller.undo_edit(identity)
    assert terminal(finish(controller), job).kind == "stale"
    assert [entry.entry_id for entry in controller.session.entries] == [identity]
    assert not controller.pending_splits and controller.can_export


def test_undo_one_page_still_publishes_other_page_in_processing_batch(controller, processor):
    first, second = add(controller, 2)
    controller.set_stage_recipe(first, PageProcessingRequest(shadow_strength=0.2))
    controller.set_stage_recipe(second, PageProcessingRequest(shadow_strength=0.8))
    job = controller.process_pages([first, second])
    controller._jobs[job].future.result(timeout=5)
    assert controller.undo_edit(first)
    event = terminal(finish(controller), job)
    assert event.kind == "completed" and event.result == (second,)
    assert controller.entry(first).committed_processing is None
    assert controller.entry(first).current_image[0, 0, 0] == 120
    assert controller.entry(second).current_image[0, 0, 0] == 80
    assert controller.can_undo(second) and not controller.can_undo(first)


def test_failed_undo_does_not_invalidate_prepared_processing(controller, processor, monkeypatch):
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.3))
    history = controller._edit_history.copy()
    job = controller.process_pages([identity])
    controller._jobs[job].future.result(timeout=5)
    original = service._atomic_json
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("undo write failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_atomic_json", fail_once)
    with pytest.raises(OSError, match="undo write"):
        controller.undo_edit(identity)
    assert terminal(finish(controller), job).kind == "completed"
    assert controller.entry(identity).current_image[0, 0, 0] == 30
    assert controller._edit_history == history
    assert controller.undo_edit(identity)
    assert controller.recipe(identity) == PageProcessingRequest()


def test_undo_rejects_prepared_export_and_preserves_existing_target(controller, processor):
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.3))
    controller.process_pages([identity])
    finish(controller)
    output = controller.state_dir / "existing.pdf"
    output.write_bytes(b"previous PDF")
    job = controller.export_pdf(output)
    controller._jobs[job].future.result(timeout=5)
    assert controller.undo_edit(identity)
    assert terminal(finish(controller), job).kind == "stale"
    assert output.read_bytes() == b"previous PDF"
    assert not controller.can_export


@pytest.mark.parametrize("mutation", ["replace", "delete", "split"])
def test_structural_edits_clear_only_the_affected_page_undo_history(controller, mutation):
    identity, other = add(controller, 2)
    request = PageProcessingRequest(
        perspective_points=((0, 0), (39, 0), (39, 23), (0, 23)),
        shadow_strength=0.3,
    )
    controller.set_stage_recipe(identity, request)
    controller.set_stage_recipe(other, PageProcessingRequest(shadow_strength=0.8))
    controller.set_split_position(identity, 0.4)
    if mutation == "replace":
        controller.replace_source(identity, image(210, width=60))
        assert controller.recipe(identity).perspective_points is None
        assert not controller.pending_splits
        controller.set_stage_recipe(
            identity, replace(controller.recipe(identity), shadow_strength=0.6)
        )
        assert controller.undo_edit(identity)
        assert controller.recipe(identity).shadow_strength == 0.3
        assert controller.recipe(identity).perspective_points is None
    elif mutation == "delete":
        controller.delete_pages([identity])
    else:
        job = controller.split_page(identity, 0.4)
        children = terminal(finish(controller), job).result
        assert len(children) == 2
        assert all(not controller.can_undo(child) for child in children)
    assert identity not in controller._edit_history
    assert not controller.can_undo(identity) and not controller.undo_edit(identity)
    assert controller.can_undo(other)


def test_undo_refuses_history_when_source_changes_outside_controller(controller):
    (identity,) = add(controller)
    controller.set_stage_recipe(
        identity,
        PageProcessingRequest(
            perspective_points=((0, 0), (39, 0), (39, 23), (0, 23)),
        ),
    )
    assert imwrite_unicode(controller.entry(identity).original_path, image(210, width=60))
    assert not controller.can_undo(identity)
    assert identity not in controller._edit_history
    assert not controller.undo_edit(identity)


def test_undo_and_redo_survive_restart_after_processing(controllers, processor):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.3))
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.8))
    controller.process_pages([identity])
    finish(controller)
    assert controller.undo_edit(identity)
    assert controller.can_undo(identity)
    controller.close()
    assert not controller.can_undo(identity)
    with pytest.raises(RuntimeError, match="closed"):
        controller.undo_edit(identity)
    restored = create()
    assert restored.recipe(identity).shadow_strength == 0.3
    assert identity in restored.drafts
    assert restored.can_undo(identity) and restored.can_redo(identity)
    assert restored.redo_edit(identity)
    assert identity not in restored.drafts
    assert restored.recipe(identity).shadow_strength == 0.8
    assert not restored.can_undo("unknown") and not restored.undo_edit("unknown")


@pytest.mark.parametrize("operation", ["recipe", "reset", "disable", "split", "undo", "replace"])
@pytest.mark.parametrize("failure", ["draft_save", "manifest_after_save"])
def test_failed_edit_preserves_undo_history_state_and_durable_recovery(
    controller,
    monkeypatch,
    operation,
    failure,
):
    (identity,) = add(controller)
    controller.set_stage_recipe(
        identity,
        PageProcessingRequest(
            deskew_method="manual",
            deskew_angle_degrees=3,
            shadow_strength=0.3,
        ),
    )
    controller.set_split_position(identity, 0.4)
    controller.errors[identity] = "previous failure"
    controller.save()
    history = controller._edit_history.copy()
    drafts, errors = controller.drafts.copy(), controller.errors.copy()
    versions, generation = controller._versions.copy(), controller._generation
    splits = controller.pending_splits.copy()
    source = controller.entry(identity).original_image.copy()
    durable = json.loads(controller.drafts_path.read_text(encoding="utf-8"))
    owner = service if failure == "draft_save" else controller.session
    name = "_atomic_json" if failure == "draft_save" else "save_manifest"
    original = getattr(owner, name)
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            if failure == "manifest_after_save":
                original(*args, **kwargs)
            raise OSError("synthetic edit persistence failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, fail_once)
    actions = {
        "recipe": lambda: controller.set_stage_recipe(
            identity, PageProcessingRequest(shadow_strength=0.8)
        ),
        "reset": lambda: controller.reset_stage(identity, "deskew"),
        "disable": lambda: controller.disable_stage(identity, "deskew"),
        "split": lambda: controller.set_split_position(identity, 0.7),
        "undo": lambda: controller.undo_edit(identity),
        "replace": lambda: controller.replace_source(identity, image(210, width=60)),
    }
    with pytest.raises(OSError, match="edit persistence"):
        actions[operation]()
    assert controller._edit_history == history
    assert controller.drafts == drafts and controller.errors == errors
    assert controller._versions == versions and controller._generation == generation
    assert controller.pending_splits == splits
    np.testing.assert_array_equal(controller.entry(identity).original_image, source)
    assert json.loads(controller.drafts_path.read_text(encoding="utf-8")) == durable
    # Retry consumes exactly the failed Undo step and clears its obsolete error.
    assert controller.undo_edit(identity)
    assert controller.recipe(identity).shadow_strength == 0.3
    assert not controller.pending_splits and not controller.errors
    assert controller.can_undo(identity)


def test_failed_split_publication_preserves_undo_history(controller, monkeypatch):
    (identity,) = add(controller)
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.3))
    controller.set_split_position(identity, 0.4)
    history = controller._edit_history.copy()
    job = controller.split_page(identity, 0.4)
    controller._jobs[job].future.result(timeout=5)
    original = service._atomic_json
    failed = False

    def fail_once(*args, **kwargs):
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("split publication failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_atomic_json", fail_once)
    assert terminal(finish(controller), job).kind == "error"
    assert controller._edit_history == history
    assert controller.can_undo(identity) and controller.undo_edit(identity)
    assert not controller.pending_splits


@pytest.mark.parametrize(
    "gate", ["no_pages", "busy", "drafts", "errors", "pending_splits", "legacy_recovery", "closed"]
)
def test_export_blockers_report_each_actual_gate_and_exports_stay_guarded(controller, gate):
    identity = None if gate == "no_pages" else add(controller)[0]
    if gate == "busy":
        job = controller.export_images(controller.state_dir / "prepared")
        controller._jobs[job].future.result(timeout=5)
    elif gate == "drafts":
        controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.3))
    elif gate == "errors":
        controller.errors[identity] = "disk full"
    elif gate == "pending_splits":
        controller.set_split_position(identity, 0.4)
    elif gate == "legacy_recovery":
        controller.legacy_recovery[identity] = {"reason": "untrusted source"}
    elif gate == "closed":
        controller.close()
    issues = controller.export_blockers()
    assert isinstance(issues, tuple)
    assert len(issues) == 1
    assert isinstance(issues[0], ExportBlocker)
    assert issues[0].code == gate and issues[0].message
    assert issues[0].entry_id == (
        identity if gate in {"drafts", "errors", "pending_splits", "legacy_recovery"} else None
    )
    assert not controller.can_export
    if gate == "errors":
        assert "disk full" in issues[0].message
    expected = RuntimeError if gate == "closed" else ValueError
    for export in (controller.export_pdf, controller.export_images):
        with pytest.raises(expected, match="closed" if gate == "closed" else "Cannot export"):
            export(controller.state_dir / "blocked")


def test_export_blockers_include_all_issues_and_are_detached_and_immutable(controller):
    first, second = add(controller, 2)
    assert controller.export_blockers() == () and controller.can_export
    controller.set_stage_recipe(first, PageProcessingRequest(shadow_strength=0.3))
    controller.errors[second] = "failed worker"
    controller.set_split_position(second, 0.4)
    controller.legacy_recovery["sidecar"] = {"reason": "corrupt"}
    issues = controller.export_blockers()
    assert {(issue.code, issue.entry_id) for issue in issues} == {
        ("drafts", first),
        ("errors", second),
        ("pending_splits", second),
        ("legacy_recovery", None),
    }
    with pytest.raises(FrozenInstanceError):
        issues[0].message = "changed"
    assert all(issue.message for issue in issues)
    controller.discard_drafts([first, second])
    controller.discard_legacy_recovery()
    assert controller.export_blockers() == () and controller.can_export
    assert len(issues) == 4  # Previously returned issues remain a snapshot.


def test_can_export_uses_direct_guards_without_constructing_export_issues(controller, monkeypatch):
    (identity,) = add(controller)

    def unexpected_issue_construction():
        pytest.fail("can_export must not construct or sort detailed export issues")

    monkeypatch.setattr(controller, "export_blockers", unexpected_issue_construction)
    assert controller.can_export
    controller.set_stage_recipe(identity, PageProcessingRequest(shadow_strength=0.3))
    assert not controller.can_export
    controller.discard_drafts([identity])
    assert controller.can_export


def test_export_blockers_report_closing_before_worker_release(controllers, processor, monkeypatch):
    create, _root = controllers
    controller = create()
    (identity,) = add(controller)
    fake, _calls = processor
    started, release = threading.Event(), threading.Event()

    def gated(pixels, request):
        started.set()
        assert release.wait(5)
        return fake(pixels, request)

    monkeypatch.setattr(service, "process_document_page", gated)
    controller.process_pages([identity])
    assert started.wait(5)
    try:
        controller.close()
        assert not controller.wait_closed(0)
        assert "closed" in {issue.code for issue in controller.export_blockers()}
        assert not controller.can_export
    finally:
        release.set()
    assert controller.wait_closed(5)
