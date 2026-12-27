"""Persistence of explicit boundary choices and unverified processing results."""

import json
import os

import numpy as np
import pytest

from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.session import (
    CaptureSession,
    CommittedPageProcessing,
    ProcessingRecipe,
    create_persistent_session,
)


def test_full_frame_confirmation_is_explicit_and_excludes_a_crop():
    request = PageProcessingRequest(full_source_confirmed=True)
    payload = ProcessingRecipe.from_request(request).to_payload()
    assert ProcessingRecipe.from_payload(payload).to_request().full_source_confirmed is True
    del payload["full_source_confirmed"]
    assert ProcessingRecipe.from_payload(payload).to_request().full_source_confirmed is False

    request.perspective_points = ((2, 1), (20, 1), (20, 18), (2, 18))
    cropped = ProcessingRecipe.from_request(request)
    assert cropped.full_source_confirmed is False
    conflicting = dict(cropped.to_payload(), full_source_confirmed=True)
    assert ProcessingRecipe.from_payload(conflicting).to_request().full_source_confirmed is False


@pytest.mark.parametrize("invalid", [0, 1, None, "false"])
def test_invalid_full_frame_confirmation_is_rejected(invalid):
    payload = ProcessingRecipe.from_request(PageProcessingRequest()).to_payload()
    payload["full_source_confirmed"] = invalid
    with pytest.raises(ValueError, match="full_source_confirmed"):
        ProcessingRecipe.from_payload(payload)


@pytest.mark.parametrize("permanent", [False, True])
def test_manifest_lock_preserves_previous_checkpoint_until_rename(tmp_path, monkeypatch, permanent):
    session = create_persistent_session(tmp_path)
    manifest = session.save_manifest(tmp_path / "autosave.json")
    previous = manifest.read_bytes()
    session.requires_application_drafts = True
    replace = os.replace
    attempts = []

    def locked(stage, target):
        assert target == manifest and target.read_bytes() == previous
        attempts.append(stage)
        if permanent or len(attempts) == 1:
            error = PermissionError("locked")
            error.winerror = 5
            raise error
        replace(stage, target)

    monkeypatch.setattr(os, "replace", locked)
    if permanent:
        with pytest.raises(PermissionError):
            session.save_manifest(manifest)
        assert manifest.read_bytes() == previous
    else:
        session.save_manifest(manifest)
        assert json.loads(manifest.read_bytes())["applicationDraftsRequired"] is True
    assert 1 < len(attempts) <= 3 and len(set(attempts)) == 1
    assert not attempts[0].exists()
    session.close(preserve=True)


@pytest.mark.parametrize("damage", ["mismatch", "diagnostics", "recipe", "failure", "model"])
def test_unverified_result_keeps_evidence_and_original_across_checkpoints(
    tmp_path, monkeypatch, damage
):
    manifest = tmp_path / "autosave.json"
    session = create_persistent_session(tmp_path)
    source = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    page = session.add_image(name="Sheet", image=source)
    request = PageProcessingRequest(manual_rotation_degrees=90, full_source_confirmed=True)
    result = process_document_page(source, request)
    page.current_image = result.image
    page.committed_processing = CommittedPageProcessing.from_result(
        request, result.diagnostics, result.image
    )
    session.save_manifest(manifest)
    session.close(preserve=True)
    page.current_path.write_bytes(b"broken")
    data = json.loads(manifest.read_text("utf-8"))
    evidence = data["entries"][0]["committedProcessing"]
    if damage == "mismatch":
        evidence["currentFingerprint"] = "0" * 64
    elif damage == "diagnostics":
        evidence["diagnostics"] = None
    elif damage == "recipe":
        evidence["recipe"]["manual_rotation_degrees"] = 45
    elif damage == "model":
        evidence["recipe"]["shadow_method"] = "auto"

    def unexpected_replay(*args):
        if damage == "failure":
            raise RuntimeError("Processing unavailable")
        pytest.fail("Model-backed or pending recipes should wait for the worker")

    if damage in {"model", "failure"}:
        monkeypatch.setattr(
            "uniscan.session.capture_session.process_document_page", unexpected_replay
        )
    manifest.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(2):
        restored = CaptureSession.restore_manifest(manifest)
        assert not restored.has_quarantined_pages, restored.restore_warnings
        (entry,) = restored.entries
        assert entry.recovery_required and entry.committed_processing is None
        assert any("before export" in warning for warning in restored.restore_warnings)
        np.testing.assert_array_equal(entry.original_image, source)
        np.testing.assert_array_equal(entry.current_image, source)
        if damage == "recipe":
            assert entry.recovery_recipe is None
        else:
            assert entry.recovery_recipe == ProcessingRecipe.from_payload(evidence["recipe"])
        restored.save_manifest(manifest)
        record = json.loads(manifest.read_text("utf-8"))["entries"][0]
        assert record["committedProcessing"] is None
        assert record["recoveryProcessing"] == evidence
        restored.close(preserve=True)

    restored = CaptureSession.restore_manifest(manifest)
    restored.replace_entry_image(page.entry_id, raw_image=source, original_image=source)
    assert not restored.entries[0].recovery_required
    assert restored.entries[0].recovery_recipe is None
    restored.save_manifest(manifest)
    assert "recoveryProcessing" not in json.loads(manifest.read_text("utf-8"))["entries"][0]
    restored.close(preserve=True)


@pytest.mark.parametrize("replace_source", [False, True])
def test_edited_pixels_without_recipe_are_distinct_from_an_untouched_page(tmp_path, replace_source):
    session = create_persistent_session(tmp_path)
    source = np.full((24, 32, 3), (10, 70, 90), np.uint8)
    page = session.add_image(name="Sheet", image=source)
    if replace_source:
        session.replace_entry_image(
            page.entry_id, original_image=source, current_image=255 - source
        )
    else:
        session.apply_postprocess("Grayscale")
    expected = page.current_image
    manifest = session.save_manifest(tmp_path / "autosave.json")
    session.close(preserve=True)

    intact = CaptureSession.restore_manifest(manifest)
    assert not intact.entries[0].recovery_required
    np.testing.assert_array_equal(intact.entries[0].current_image, expected)
    intact.save_manifest(manifest)
    intact.close(preserve=True)

    page.current_path.write_bytes(b"damaged")
    for _ in range(2):
        restored = CaptureSession.restore_manifest(manifest)
        (entry,) = restored.entries
        assert entry.recovery_required and entry.recovery_recipe is None
        np.testing.assert_array_equal(entry.original_image, source)
        restored.save_manifest(manifest)
        restored.close(preserve=True)
