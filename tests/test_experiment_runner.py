"""Executable experiments must retain provenance, controls and honest failures."""

import json

import numpy as np
import pytest

from uniscan import cli
from uniscan.io import imwrite_unicode
from uniscan.tools import experiment_runner as runner


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    cases = []
    for index in range(2):
        image = np.full((40, 64, 3), 200, np.uint8)
        image[12:15, 8:55] = 20
        source = image.copy()
        if index:
            source = (image.astype(float) * 0.6).astype(np.uint8)
        assert imwrite_unicode(root / f"input{index}.png", source)
        assert imwrite_unicode(root / f"ref{index}.png", image)
        cases.append(
            {
                "id": f"case-{index}",
                "input": f"input{index}.png",
                "reference": f"ref{index}.png",
                "output": f"out{index}.png",
                "category": "clean" if index == 0 else "shadow",
            }
        )
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "schemaVersion": 1,
                "corpusVersion": "test-v1",
                "task": "lighting",
                "metricWeights": {"ssim": 0.4, "edgeF1": 0.4, "psnr": 0.2},
                "cases": cases,
            }
        )
    )
    return root


def test_identity_run_has_bound_outputs_and_preserves_clean_control(corpus, tmp_path):
    candidate = tmp_path / "identity"
    runner.run_experiment_candidate(corpus_dir=corpus, output_dir=candidate, profile="identity")
    metadata = json.loads((candidate / "candidate.json").read_text())
    assert len(metadata["outputs"]) == 2
    assert len(metadata["implementationSha256"]) == 64
    assert len(metadata["sourceManifestIdentitySha256"]) == 64
    assert (
        metadata["outputs"]["case-0"]["inputSha256"]
        == metadata["outputs"]["case-0"]["outputSha256"]
    )
    evidence = runner.preservation_evidence(corpus, {"identity": candidate})["candidates"][
        "identity"
    ]
    assert evidence[0]["cleanInputControl"] is True
    assert evidence[0]["cleanInputChangedPixelFraction"] == 0
    assert evidence[0]["darkPixelRecallProxy"] == 1
    assert evidence[1]["cleanInputControl"] is False


def test_failed_model_never_publishes_complete_metadata(corpus, tmp_path, monkeypatch):
    calls = []

    def fail_second(image, profile):
        calls.append(image.copy())
        if len(calls) == 2:
            raise RuntimeError("inference failed")
        return image, {}

    monkeypatch.setattr(runner, "_process", fail_second)
    with pytest.raises(RuntimeError, match="inference failed"):
        runner.run_experiment_candidate(
            corpus_dir=corpus, output_dir=tmp_path / "fail", profile="identity"
        )
    assert not (tmp_path / "fail/candidate.json").exists()
    assert calls[1].max() == 120, "Inference must receive distorted input, never paired reference"


@pytest.mark.parametrize(
    "profile", ["lighting-docshadow", "lighting-docshadow-half", "lighting-direct-rgb"]
)
def test_missing_model_cannot_be_reported_as_success(corpus, tmp_path, monkeypatch, profile):
    monkeypatch.setattr(runner.docshadow, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        runner.run_experiment_candidate(
            corpus_dir=corpus, output_dir=tmp_path / "missing", profile=profile
        )
    assert not (tmp_path / "missing").exists()


def test_experiment_keeps_failed_candidate_separate_from_winner(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.docshadow, "is_available", lambda: False)
    path = runner.run_experiment(
        corpus_dir=corpus, output_dir=tmp_path / "run", profiles=["identity", "lighting-docshadow"]
    )
    summary = json.loads(path.read_text())
    assert summary["metricWinner"] == "identity"
    assert "lighting-docshadow" in summary["failures"]
    assert summary["defaultChanged"] is False
    assert summary["productionDecision"].startswith("pending")
    assert (path.parent / summary["review"]).exists()
    assert (path.parent / "preservation.json").exists()
    report = json.loads((path.parent / "tournament.json").read_text())
    assert report["ranking"] == ["identity"]


@pytest.mark.parametrize("profiles", [[], ["unknown"], ["identity", "identity"]])
def test_invalid_experiment_is_rejected_before_writing(corpus, tmp_path, profiles):
    with pytest.raises(ValueError):
        runner.run_experiment(corpus_dir=corpus, output_dir=tmp_path / "run", profiles=profiles)
    assert not (tmp_path / "run").exists()


def test_cli_local_profiles_do_not_require_external_candidate(corpus, tmp_path):
    assert (
        cli.main(
            [
                "experiment",
                "--input",
                str(corpus),
                "--output",
                str(tmp_path / "run"),
                "--profile",
                "identity",
            ]
        )
        == 0
    )


def test_cli_failure_status_is_nonzero(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.docshadow, "is_available", lambda: False)
    assert (
        cli.main(
            [
                "experiment",
                "--input",
                str(corpus),
                "--output",
                str(tmp_path / "run"),
                "--profile",
                "lighting-docshadow",
            ]
        )
        == 1
    )


def test_candidate_refuses_existing_directory(corpus, tmp_path):
    destination = tmp_path / "used"
    destination.mkdir()
    (destination / "keep.txt").write_text("previous experiment")
    with pytest.raises(ValueError, match="empty"):
        runner.run_experiment_candidate(
            corpus_dir=corpus, output_dir=destination, profile="identity"
        )
    assert (destination / "keep.txt").read_text() == "previous experiment"


def test_classical_sharpening_preserves_constant_input():
    source = np.full((30, 48, 3), (202, 220, 240), dtype=np.uint8)
    result, _diagnostics = runner._process(source, "restoration-unsharp")
    np.testing.assert_array_equal(source, result)
