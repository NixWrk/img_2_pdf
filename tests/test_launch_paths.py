"""Exercise the desktop entry points without starting a GUI or opening a session."""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import smoke_windows_artifact as smoke
from uniscan import __version__


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


@pytest.fixture
def stale_environment(tmp_path):
    # Older installs can precede an editable checkout. The caller's directory
    # can also shadow PYTHONPATH when Python is invoked with -m.
    for folder in (tmp_path, tmp_path / "old install"):
        package = folder / "uniscan"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        for module in ("cli.py", "__main__.py"):
            (package / module).write_text("raise SystemExit('old UniScan')\n", encoding="utf-8")
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(tmp_path / "old install"), str(SRC))),
        "PYTHONUTF8": "1",
        "UNISCAN_STATE_DIR": str(tmp_path / "state"),
        "QT_QPA_PLATFORM": "offscreen",
    }


def test_compat_prefers_checkout_even_when_src_is_already_on_path(tmp_path, stale_environment):
    result = subprocess.run(
        [sys.executable, str(ROOT / "camscan_hybrid_tool.py"), "--version"],
        cwd=tmp_path,
        env=stale_environment,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == __version__


@pytest.mark.skipif(sys.platform != "win32", reason="Windows source launcher")
def test_cmd_uses_checkout_and_resolves_cli_paths_from_caller(tmp_path, stale_environment):
    # Only use a provisioned checkout. A test must never bootstrap the user's venv.
    python = ROOT / ".venv/Scripts/python.exe"
    if not python.is_file() or not python.samefile(sys.executable):
        pytest.skip("requires the checkout's existing virtual environment")
    for name in ("cv2", "PySide6.QtWidgets", "img2pdf", "numpy", "onnxruntime", "PIL", "pypdfium2"):
        pytest.importorskip(name)

    smoke._write_test_png(tmp_path / "input page.png")
    result = subprocess.run(
        [
            os.environ["COMSPEC"],
            "/d",
            "/c",
            "call",
            str(ROOT / "run_uniscan.cmd"),
            "convert",
            "--input",
            "input page.png",
            "--output",
            "output page.pdf",
        ],
        cwd=tmp_path,
        env=stale_environment,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "output page.pdf").read_bytes().startswith(b"%PDF")


def _launch(monkeypatch, entry, args):
    monkeypatch.setattr(sys, "argv", ["uniscan", *args])
    with pytest.raises(SystemExit) as exit_info:
        if entry == "module":
            runpy.run_module("uniscan", run_name="__main__")
        elif entry == "frozen":
            # PyInstaller executes the spec's script directly, without a package context.
            monkeypatch.setattr(sys, "frozen", True, raising=False)
            runpy.run_path(str(SRC / "uniscan/__main__.py"), run_name="__main__")
        else:
            runpy.run_path(str(ROOT / "camscan_hybrid_tool.py"), run_name="__main__")
    return exit_info.value.code


@pytest.mark.parametrize("entry", ["module", "frozen", "compat"])
@pytest.mark.parametrize("args, expected", [([], 11), (["--ui", "qt"], 11), (["--ui", "tk"], 12)])
def test_desktop_frontend_and_exit_code(monkeypatch, entry, args, expected):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setitem(sys.modules, "uniscan.ui.qt_app", SimpleNamespace(run_app=lambda: 11))
    monkeypatch.setitem(sys.modules, "uniscan.ui.app", SimpleNamespace(run_app=lambda: 12))
    assert _launch(monkeypatch, entry, args) == expected


def test_missing_qt_does_not_start_tk(monkeypatch):
    monkeypatch.setitem(sys.modules, "uniscan.ui.qt_app", None)
    monkeypatch.setitem(
        sys.modules, "uniscan.ui.app", SimpleNamespace(run_app=lambda: pytest.fail("Tk fallback"))
    )
    with pytest.raises(ModuleNotFoundError, match="uniscan.ui.qt_app"):
        _launch(monkeypatch, "module", [])


@pytest.mark.parametrize("entry", ["module", "frozen"])
def test_worker_bypasses_cli_and_gui(monkeypatch, entry):
    from uniscan.application import docshadow_worker

    monkeypatch.setattr(docshadow_worker, "serve", lambda: 23)
    monkeypatch.setattr("uniscan.cli.main", lambda: pytest.fail("worker entered CLI"))
    assert _launch(monkeypatch, entry, [docshadow_worker.WORKER_ARG]) == 23


def test_frozen_smoke_isolates_cwd_imports_and_state(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path))
    monkeypatch.setenv("UNISCAN_STATE_DIR", str(tmp_path / "existing"))
    with smoke._isolated_launch() as (directory, environment):
        assert Path(directory).is_dir() and Path(directory) != ROOT
        assert "PYTHONPATH" not in environment
        assert "PYTHONHOME" not in environment
        assert Path(environment["UNISCAN_STATE_DIR"]).parent == Path(directory)
    assert os.environ["UNISCAN_STATE_DIR"] == str(tmp_path / "existing")


@pytest.mark.parametrize("checks", [[], [{"name": "gui-runtime", "ok": True, "detail": "Tk"}]])
def test_frozen_smoke_rejects_success_without_qt(tmp_path, monkeypatch, capsys, checks):
    (tmp_path / "uniscan.exe").touch()

    def fake_run(executable, *args):
        if args == ("--version",):
            output = __version__
        elif args == ("doctor", "--json"):
            output = '{"ok": true}'
        elif args == ("doctor", "--gui-runtime", "--json"):
            output = json.dumps({"ok": True, "checks": checks})
        else:
            pytest.fail("Smoke accepted a build without a working Qt workspace")
        return subprocess.CompletedProcess([executable, *args], 0, stdout=output, stderr="")

    monkeypatch.setattr(smoke, "_run", fake_run)
    assert smoke.main([str(tmp_path)]) == 1
    assert "Qt" in capsys.readouterr().err
