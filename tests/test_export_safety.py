"""Export regressions use real, disposable files and a private controller state."""

import os
import time

import numpy as np
import pytest

from uniscan.application.controller import ApplicationController
from uniscan.export import (
    export_image_paths_as_files,
    export_image_paths_as_pdf,
    export_pages_as_files,
    export_pages_as_pdf,
)
from uniscan.tools import batch_pipeline
from uniscan.tools.batch_pipeline import run_batch_pipeline


PAGE = np.full((40, 60, 3), 165, np.uint8)


@pytest.fixture
def open_controller(tmp_path):
    controllers = []

    def create():
        controller = ApplicationController(tmp_path / "state")
        controllers.append(controller)
        return controller

    yield create
    for controller in reversed(controllers):
        controller.close()
        assert controller.wait_closed(10)


def finish(controller, job):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        for event in controller.poll():
            if event.job_id == job and event.kind in {"error", "completed", "cancelled", "stale"}:
                return event
        time.sleep(0.005)
    pytest.fail("Controller job timed out")


def test_review_draft_v2_and_confirmed_original_are_safe_after_restart(open_controller, tmp_path):
    original = export_pages_as_pdf([PAGE], out_pdf=tmp_path / "draft.pdf", dpi=100)
    before = original.read_bytes()
    controller = open_controller()
    job = controller.import_paths([original], pdf_dpi=100, detect_document=False)
    assert finish(controller, job).kind == "completed"
    with pytest.raises(ValueError, match=r"\.pdf"):
        controller.export_pdf(tmp_path / "draft.v2", jpeg_quality=85)
    assert not controller.busy and not (tmp_path / "draft.v2").exists()
    controller.close()
    assert controller.wait_closed(10)

    restored = open_controller()
    for overwrite in (False, True):
        with pytest.raises(ValueError, match="imported original"):
            restored.export_pdf(original, overwrite=overwrite)
    output = tmp_path / "draft.v2.PDF"
    result = finish(restored, restored.export_pdf(output, jpeg_quality=85))
    assert result.kind == "completed" and result.result.name == output.name
    assert output.read_bytes().startswith(b"%PDF")
    assert original.read_bytes() == before


def test_folder_import_protects_owned_pages_and_parent_even_after_restart(
    open_controller, tmp_path
):
    folder = tmp_path / "scans" / "pages"
    (original,) = export_pages_as_files([PAGE], output_dir=folder)
    before = original.read_bytes()
    controller = open_controller()
    assert (
        finish(controller, controller.import_paths([folder], detect_document=False)).kind
        == "completed"
    )
    controller.close()
    assert controller.wait_closed(10)
    restored = open_controller()
    for target in (folder, folder.parent):
        with pytest.raises(ValueError, match="imported original"):
            restored.export_images(target)
    assert original.read_bytes() == before
    assert not restored.busy


def test_imported_file_identity_survives_rename_and_hard_link(open_controller, tmp_path):
    source = export_pages_as_pdf([PAGE], out_pdf=tmp_path / "source.pdf")
    controller = open_controller()
    assert (
        finish(controller, controller.import_paths([source], detect_document=False)).kind
        == "completed"
    )
    alias = source.rename(tmp_path / "renamed.pdf")
    with pytest.raises(ValueError, match="imported original"):
        controller.export_pdf(alias, overwrite=True)
    try:
        os.link(alias, source)
    except OSError as exc:
        pytest.skip(str(exc))
    with pytest.raises(ValueError, match="imported original"):
        controller.export_pdf(alias, overwrite=True)
    assert alias.samefile(source)


def test_renamed_export_tree_cannot_replace_an_imported_page(open_controller, tmp_path):
    folder = tmp_path / "scans"
    (source,) = export_pages_as_files([PAGE], output_dir=folder)
    original = source.read_bytes()
    controller = open_controller()
    job = controller.import_paths([source], detect_document=False)
    assert finish(controller, job).kind == "completed"
    renamed = folder.rename(tmp_path / "renamed")
    event = finish(controller, controller.export_images(renamed))
    assert event.kind == "error" and "imported original" in event.message
    assert (renamed / source.name).read_bytes() == original


def test_pdf_overwrite_is_opt_in_and_does_not_transfer_to_new_file(open_controller, tmp_path):
    controller = open_controller()
    controller.add_images([("leaf", PAGE)])
    output = tmp_path / "existing.pdf"
    output.write_bytes(b"old")
    refusal = finish(controller, controller.export_pdf(output))
    assert refusal.kind == "error" and "Confirm replacement" in refusal.message
    assert output.read_bytes() == b"old"
    assert finish(controller, controller.export_pdf(output, overwrite=True)).kind == "completed"
    assert output.read_bytes().startswith(b"%PDF")

    job = controller.export_pdf(output, overwrite=True)
    controller._jobs[job].future.result(timeout=10)
    output.write_bytes(b"another program saved this file")
    assert finish(controller, job).kind == "error"
    assert output.read_bytes() == b"another program saved this file"
    assert not list(tmp_path.glob("*.controller-*.pdf"))


@pytest.mark.parametrize("kind", ["pdf", "images"])
def test_publish_preserves_files_created_after_staging(kind, open_controller, tmp_path):
    controller = open_controller()
    controller.add_images([("leaf", PAGE)])
    if kind == "pdf":
        late = tmp_path / "new.pdf"
        job = controller.export_pdf(late, overwrite=True)
    else:
        late = tmp_path / "pages" / "notes.txt"
        late.parent.mkdir()
        job = controller.export_images(late.parent)
    controller._jobs[job].future.result(timeout=10)
    late.write_bytes(b"appeared while exporting")
    assert finish(controller, job).kind == "error"
    assert late.read_bytes() == b"appeared while exporting"


def test_source_metadata_failure_blocks_replacement(open_controller, tmp_path):
    controller = open_controller()
    controller.add_images([("leaf", PAGE)])
    output = tmp_path / "existing.pdf"
    output.write_bytes(b"original")
    (controller.state_dir / "imported_sources.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="verify imported originals"):
        controller.export_pdf(output, overwrite=True)
    assert output.read_bytes() == b"original"


@pytest.mark.parametrize("from_paths", [False, True])
def test_legacy_pdf_export_preserves_exact_path_and_requires_consent(tmp_path, from_paths):
    pages = export_pages_as_files([PAGE], output_dir=tmp_path / "scans") if from_paths else [PAGE]
    export = export_image_paths_as_pdf if from_paths else export_pages_as_pdf
    output = tmp_path / "draft.pdf"
    output.write_bytes(b"unrelated")
    for name in ("draft.v2", "draft"):
        with pytest.raises(ValueError, match=r"\.pdf"):
            export(pages, out_pdf=tmp_path / name, overwrite=True)
    with pytest.raises(FileExistsError, match="Confirm replacement"):
        export(pages, out_pdf=output)
    assert output.read_bytes() == b"unrelated"
    export(pages, out_pdf=output, overwrite=True)
    assert output.read_bytes().startswith(b"%PDF")


def test_image_export_refuses_to_delete_an_owned_input_page(tmp_path):
    folder = tmp_path / "owned"
    sources = export_pages_as_files([PAGE, 255 - PAGE], output_dir=folder)
    before = [path.read_bytes() for path in sources]
    with pytest.raises(ValueError, match="input files"):
        export_image_paths_as_files([sources[1]], output_dir=folder)
    assert [path.read_bytes() for path in sources] == before


@pytest.mark.skipif(os.name != "nt", reason="Windows path aliases")
def test_windows_export_rejects_streams_and_trailing_dot_aliases(tmp_path):
    source = tmp_path / "draft.pdf"
    source.write_bytes(b"untouched")
    with pytest.raises(ValueError, match="Invalid Windows"):
        export_pages_as_pdf([PAGE], out_pdf=tmp_path / "draft.pdf:extra.pdf", overwrite=True)
    with pytest.raises(ValueError, match="Invalid Windows"):
        export_pages_as_files([PAGE], output_dir=tmp_path / "scans.")
    with pytest.raises(ValueError, match="base_name"):
        export_pages_as_files([PAGE], output_dir=tmp_path, base_name="draft.pdf:extra")
    assert source.read_bytes() == b"untouched"


@pytest.mark.parametrize("name", ["draft.v2", "draft"])
def test_cli_cannot_redirect_output_over_an_existing_pdf(tmp_path, name):
    original = tmp_path / "draft.pdf"
    original.write_bytes(b"never replace")
    inputs = export_pages_as_files([PAGE], output_dir=tmp_path / "input")
    with pytest.raises(ValueError, match=r"\.pdf"):
        run_batch_pipeline(inputs=inputs, output_pdf=tmp_path / name)
    assert original.read_bytes() == b"never replace"


def test_batch_rejects_input_alias_for_pdf_or_report(tmp_path):
    (source,) = export_pages_as_files([PAGE], output_dir=tmp_path / "input")
    alias = tmp_path / "output.pdf"
    try:
        os.link(source, alias)
    except OSError as exc:
        pytest.skip(str(exc))
    for options in (
        {"output_pdf": alias},
        {"output_pdf": tmp_path / "new.pdf", "report_path": alias},
    ):
        with pytest.raises(ValueError, match="hard-linked"):
            run_batch_pipeline(inputs=[source], **options)
    assert alias.samefile(source)


def test_batch_recovery_does_not_replace_a_new_input_before_validation(tmp_path, monkeypatch):
    output = tmp_path / "result.pdf"
    output.write_bytes(b"previous")
    staged = tmp_path / ".result.pdf.stage-crash"
    staged.write_bytes(b"selected as input")
    report = tmp_path / "report.json"
    staged_report = tmp_path / ".report.json.stage-crash"
    staged_report.write_bytes(b"report")
    journal = batch_pipeline._transaction_journal_path(output)
    targets = [
        batch_pipeline._StagedTarget(staged, output),
        batch_pipeline._StagedTarget(staged_report, report),
    ]
    replace = os.replace

    def interrupt(source, target):
        if target == report:
            raise KeyboardInterrupt
        replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            batch_pipeline._publish_staged_targets(targets, journal_path=journal)
    with pytest.raises(ValueError, match="Cannot recover over an input"):
        run_batch_pipeline(inputs=[output], output_pdf=output, report_path=report)
    assert journal.is_file()
    assert output.read_bytes() == b"selected as input"
