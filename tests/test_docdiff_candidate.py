"""Preflight must reject invalid experiment assets before importing upstream code."""

import hashlib
import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.fixture
def adapter(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts/run_docdiff_candidate.py"
    spec = importlib.util.spec_from_file_location("docdiff_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "external-python"))
    repo, corpus = tmp_path / "repo", tmp_path / "corpus"
    (repo / "checksave").mkdir(parents=True)
    corpus.mkdir()
    for name in ("init", "denoiser"):
        (repo / f"checksave/{name}.pth").write_bytes(b"not-executable-weights")
    (repo / "model.py").write_text("raise RuntimeError('must not execute')")
    digest = hashlib.sha256(b"not-executable-weights").hexdigest()
    argv = [
        str(path),
        "--repo",
        str(repo),
        "--corpus",
        str(corpus),
        "--output",
        str(tmp_path / "result"),
        "--init-sha256",
        digest,
        "--denoiser-sha256",
        digest,
        "--code-sha256",
        "0" * 64,
    ]
    return module, argv, tmp_path


@pytest.mark.parametrize("weight", ["init", "denoiser"])
def test_invalid_weight_pin_stops_before_upstream_import(adapter, monkeypatch, weight):
    module, argv, root = adapter
    argv[argv.index(f"--{weight}-sha256") + 1] = "0" * 64
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match=f"{weight} weight SHA256 mismatch"):
        module.main()
    assert not (root / "result").exists()


def test_invalid_code_pin_stops_before_upstream_import(adapter, monkeypatch):
    module, argv, root = adapter
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="code SHA256 mismatch"):
        module.main()
    assert not (root / "result").exists()


def test_invalid_linear_schedule_cannot_write_nan_as_valid_image(adapter, monkeypatch):
    module, argv, _root = adapter
    monkeypatch.setattr(sys, "argv", argv + ["--steps", "2"])
    with pytest.raises(ValueError, match="beta"):
        module.main()


def test_model_adapter_cannot_run_in_desktop_environment(adapter, monkeypatch):
    module, argv, root = adapter
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "executable", str(root / ".venv/python.exe"))
    with pytest.raises(ValueError, match="external"):
        module.main()
