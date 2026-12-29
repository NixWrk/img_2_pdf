from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from uniscan.io import imwrite_unicode
from uniscan.tools import docres_candidate as adapter
from uniscan.tools.model_tournament import (
    model_tournament_manifest_identity_sha256,
    run_model_tournament,
)
from uniscan.tools.standard_geometry import sha256_file


FAKE = """import argparse, json, os, shutil, sys, time
from pathlib import Path
p = argparse.ArgumentParser()
for flag in ('model_path', 'im_path', 'out_folder', 'task', 'save_dtsprompt'):
    p.add_argument('--' + flag, required=True)
a = p.parse_args()
assert a.save_dtsprompt == '0'
assert Path(a.im_path).stem.isascii() and Path(a.im_path).stem.isdigit()
assert Path(a.im_path).suffix == '.png'
assert 'PYTHONPATH' not in os.environ and 'VIRTUAL_ENV' not in os.environ
print(json.dumps({'argv': sys.argv, 'cwd': os.getcwd()}), flush=True)
mode = Path('mode.txt').read_text()
if mode == 'missing-dependency':
    import docres_missing_dependency_for_test
if mode == 'timeout':
    time.sleep(10)
if mode == 'second-fails' and Path(a.im_path).stem == '00001':
    sys.exit(7)
out = Path(a.out_folder) / (Path(a.im_path).stem + '_' + a.task + '.png')
if mode == 'corrupt':
    out.write_bytes(b'not an image')
elif mode != 'missing-output':
    shutil.copyfile(a.im_path, out)
"""


@pytest.fixture
def ascii_tmp(tmp_path):
    # Windows user temp roots may contain Unicode; test the real path guard below.
    if str(tmp_path).isascii():
        yield tmp_path
    else:
        with tempfile.TemporaryDirectory(prefix="docres-test-", dir=Path.cwd()) as directory:
            yield Path(directory)


@pytest.fixture
def setup(ascii_tmp):
    tmp_path = ascii_tmp
    corpus = tmp_path / "corpus"
    repo = tmp_path / "repo"
    corpus.mkdir()
    repo.mkdir()
    (repo / "inference.py").write_text(FAKE, encoding="utf-8")
    (repo / "mode.txt").write_text("success")
    weights = tmp_path / "checkpoint.pkl"
    weights.write_bytes(b"pinned test checkpoint")
    cases = []
    for i in range(2):
        source = corpus / f"input-{i}.png"
        reference = corpus / f"reference-{i}.png"
        image = np.full((24, 32, 3), 120 + i, dtype=np.uint8)
        assert imwrite_unicode(source, image)
        assert imwrite_unicode(reference, image)
        cases.append(
            {
                "id": f"case-{i}",
                "input": source.name,
                "reference": reference.name,
                "output": f"case-{i}.png",
                "inputSha256": sha256_file(source),
                "referenceSha256": sha256_file(reference),
            }
        )
    manifest = {"schemaVersion": 1, "corpusVersion": "test-v1", "task": "lighting", "cases": cases}
    (corpus / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return dict(
        corpus_dir=corpus,
        output_dir=tmp_path / "candidate",
        repo_dir=repo,
        python_executable=Path(sys._base_executable),
        checkpoint=weights,
        expected_checkpoint_sha256=sha256_file(weights),
    )


def test_complete_metadata_argv_isolation_and_scoring(setup, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "do-not-inherit")
    monkeypatch.setenv("VIRTUAL_ENV", "do-not-inherit")
    original_read = Path.open

    def guarded_read(path, *args, **kwargs):
        assert not path.name.startswith("reference-"), "Runner read evaluator reference"
        return original_read(path, *args, **kwargs)

    progress = []
    with monkeypatch.context() as guard:
        guard.setattr(Path, "open", guarded_read)
        metadata_path = adapter.run_docres_candidate(
            **setup, on_progress=lambda *args: progress.append(args)
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    manifest_path = setup["corpus_dir"] / "manifest.json"
    assert metadata["sourceManifestSha256"] == sha256_file(manifest_path)
    assert metadata["sourceManifestIdentitySha256"] == model_tournament_manifest_identity_sha256(
        json.loads(manifest_path.read_text())
    )
    code_hash, files = adapter._code_identity(setup["repo_dir"])
    assert metadata["code"]["sha256"] == code_hash
    assert metadata["code"]["files"] == files
    assert metadata["checkpoint"]["sha256"] == setup["expected_checkpoint_sha256"]
    assert metadata["runtime"]["timing"] == "cold-process"
    assert progress == [(1, 2, "case-0"), (2, 2, "case-1")]
    for i, record in enumerate(metadata["outputs"].values()):
        assert record["latencyMs"] > 0
        assert record["outputSha256"] == sha256_file(setup["output_dir"] / record["path"])
        args = record["diagnostics"]["argv"]
        assert args[:3] == [str(setup["python_executable"].resolve()), "-E", "-s"]
        assert args[4:] == [
            "--model_path",
            str(setup["checkpoint"]),
            "--im_path",
            str(setup["output_dir"] / "inputs" / f"{i:05d}.png"),
            "--out_folder",
            str(setup["output_dir"] / "outputs"),
            "--task",
            "deshadowing",
            "--save_dtsprompt",
            "0",
        ]
        assert record["diagnostics"]["cwd"] == str(setup["repo_dir"])
        assert "reference" not in " ".join(args)
        assert (setup["output_dir"] / record["diagnostics"]["log"]).is_file()
    report = run_model_tournament(
        corpus_dir=setup["corpus_dir"],
        output_path=setup["output_dir"].parent / "score.json",
        candidates={"docres": setup["output_dir"]},
    )
    assert report.candidates[0].eligible
    assert report.candidates[0].quality_score == pytest.approx(1)


@pytest.mark.parametrize("pin", ["expected_checkpoint_sha256", "expected_code_sha256"])
@pytest.mark.parametrize("value", ["0" * 64, "invalid", None])
def test_pin_rejected_before_execution(setup, monkeypatch, pin, value):
    if pin == "expected_code_sha256" and value is None:
        return  # Optional code pin may be omitted.
    setup[pin] = value
    monkeypatch.setattr(
        adapter.subprocess, "run", lambda *a, **k: pytest.fail("Executed before pin")
    )
    with pytest.raises(ValueError, match="SHA256"):
        adapter.run_docres_candidate(**setup)
    assert not setup["output_dir"].exists()


@pytest.mark.parametrize(
    "mode, message",
    [
        ("missing-output", "Missing or undecodable"),
        ("corrupt", "Missing or undecodable"),
        ("missing-dependency", "docres_missing_dependency_for_test"),
        ("second-fails", "exited 7"),
        ("timeout", "timed out"),
    ],
)
def test_actual_subprocess_failures_leave_logs_without_metadata(setup, mode, message):
    (setup["repo_dir"] / "mode.txt").write_text(mode)
    if mode == "timeout":
        setup["timeout_seconds"] = 0.1
    with pytest.raises(RuntimeError, match=message):
        adapter.run_docres_candidate(**setup)
    assert not (setup["output_dir"] / "candidate.json").exists()
    assert (setup["output_dir"] / "logs/00000.log").is_file()
    if mode == "second-fails":
        assert (setup["output_dir"] / "outputs/00000_deshadowing.png").is_file()


@pytest.mark.parametrize("field", ["input", "reference", "output"])
@pytest.mark.parametrize("value", ["../escape.png", "C:\\escape.png", "/escape.png"])
def test_unsafe_manifest_paths_rejected(setup, field, value):
    path = setup["corpus_dir"] / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["cases"][0][field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="escapes|relative"):
        adapter.run_docres_candidate(**setup)
    assert not setup["output_dir"].exists()


def test_nonempty_destination_and_corpus_collision(setup):
    setup["output_dir"].mkdir()
    (setup["output_dir"] / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="empty"):
        adapter.run_docres_candidate(**setup)
    assert (setup["output_dir"] / "keep.txt").read_text() == "keep"
    setup["output_dir"] = setup["corpus_dir"] / "new-output"
    with pytest.raises(ValueError, match="collides"):
        adapter.run_docres_candidate(**setup)


def test_windows_unicode_full_output_path_rejected(setup, monkeypatch):
    setup["output_dir"] = setup["output_dir"].parent / "выход"
    # Patching os.name globally also changes the path class used by pytest on Linux.
    monkeypatch.setattr(adapter, "os", SimpleNamespace(name="nt"))
    with pytest.raises(ValueError, match="Unicode full paths"):
        adapter.run_docres_candidate(**setup)
    assert not setup["output_dir"].exists()


def test_external_python_required_and_end2end_rejected(setup):
    executable = setup["output_dir"].parent / ".venv" / "python.exe"
    executable.parent.mkdir()
    executable.write_bytes(b"not executed")
    with pytest.raises(ValueError, match="external Python"):
        adapter.run_docres_candidate(**(setup | {"python_executable": executable}))
    with pytest.raises(ValueError, match="Unsupported DocRes task"):
        adapter.run_docres_candidate(**setup, task="end2end")


@pytest.mark.parametrize("task", adapter.TASKS)
def test_all_allowed_tasks_and_optional_code_pin(setup, task):
    metadata_path = adapter.run_docres_candidate(
        **setup, task=task, expected_code_sha256=adapter._code_identity(setup["repo_dir"])[0]
    )
    metadata = json.loads(metadata_path.read_text())
    assert metadata["task"] == task
    assert metadata["outputs"]["case-0"]["path"] == f"outputs/00000_{task}.png"
