"""Run an explicitly provisioned DocRes checkout; never install or download models.

CLI contract: https://raw.githubusercontent.com/ZZZHANG-jx/DocRes/master/inference.py
The external process is environment-isolated, not a filesystem security sandbox.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
from time import perf_counter
from typing import Callable

from uniscan.io import imread_unicode, imwrite_unicode
from uniscan.tools.model_tournament import model_tournament_manifest_identity_sha256
from uniscan.tools.standard_geometry import sha256_file

TASKS = ("deshadowing", "appearance", "deblurring", "dewarping", "binarization")


def _pin(actual: str, expected: str, label: str) -> None:
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
        raise ValueError(f"Expected {label} SHA256 must be a 64-character digest")
    if actual != expected.lower():
        raise ValueError(f"{label} SHA256 mismatch: expected {expected.lower()}, got {actual}")


def _safe_path(root: Path, value: object) -> Path:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("Manifest paths must be nonempty relative paths")
    windows = PureWindowsPath(value)
    if windows.drive or windows.root or Path(value).is_absolute():
        raise ValueError(f"Manifest path must be relative: {value}")
    path = (root / value.replace("\\", "/")).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Manifest path escapes corpus: {value}")
    return path


def _code_identity(repo: Path) -> tuple[str, dict[str, str]]:
    files = {}
    for path in sorted(repo.rglob("*.py"), key=lambda p: p.relative_to(repo).as_posix()):
        if not path.resolve().is_relative_to(repo):
            raise ValueError(f"Repository Python source escapes checkout: {path}")
        files[path.relative_to(repo).as_posix()] = sha256_file(path)
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest(), files


def _check_windows_paths(*paths: Path) -> None:
    if os.name == "nt" and any(not str(path).isascii() for path in paths):
        raise ValueError(
            "DocRes upstream cv2.imread/cv2.imwrite may fail on Windows Unicode full paths; "
            "select an ASCII output/repository/checkpoint path (ordinal basenames alone are insufficient)"
        )


def run_docres_candidate(
    corpus_dir: Path,
    output_dir: Path,
    repo_dir: Path,
    python_executable: Path,
    checkpoint: Path,
    expected_checkpoint_sha256: str,
    task: str = "deshadowing",
    timeout_seconds: float = 300,
    on_progress: Callable[[int, int, str], None] | None = None,
    *,
    expected_code_sha256: str | None = None,
) -> Path:
    """Return candidate.json only after a complete run; failed runs retain case logs.

    Code-tree hash is SHA256 of compact sorted UTF-8 JSON mapping every checkout
    *.py relative POSIX name to its file SHA256. Optional pin uses this hash.
    Latency is cold-process wall time, including interpreter/model initialization.
    References are evaluator-only and are never opened by this runner.
    """
    if task not in TASKS:
        raise ValueError(f"Unsupported DocRes task: {task}; choose from {TASKS}")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be positive and finite")
    corpus = Path(corpus_dir).resolve(strict=True)
    destination = Path(output_dir).resolve()
    repo = Path(repo_dir).resolve(strict=True)
    python = Path(python_executable).resolve(strict=True)
    weights = Path(checkpoint).resolve(strict=True)
    if not python.is_file() or not weights.is_file() or not (repo / "inference.py").is_file():
        raise ValueError("Select existing Python executable, checkpoint and repo/inference.py")
    if ".venv" in {part.lower() for part in python.parts}:
        raise ValueError("DocRes must use an external Python, isolated from .venv")
    for protected in (corpus, repo, python, weights):
        if destination.is_relative_to(protected) or protected.is_relative_to(destination):
            raise ValueError(f"Destination collides with corpus or external assets: {protected}")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"DocRes candidate destination must be empty: {destination}")
    _check_windows_paths(destination, repo, weights)
    checkpoint_hash = sha256_file(weights)
    _pin(checkpoint_hash, expected_checkpoint_sha256, "checkpoint")
    code_hash, code_files = _code_identity(repo)
    if expected_code_sha256 is not None:
        _pin(code_hash, expected_code_sha256, "code-tree")

    manifest_path = _safe_path(corpus, "manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schemaVersion") != 1
        or manifest.get("task") not in {"lighting", "geometry", "restoration"}
        or not isinstance(manifest.get("corpusVersion"), str)
        or not isinstance(manifest.get("cases"), list)
        or not manifest["cases"]
    ):
        raise ValueError("Expected a nonempty paired tournament manifest")
    sources = []
    ids = set()
    references = set()
    for case in manifest["cases"]:
        if not isinstance(case, dict):
            raise ValueError("Manifest cases must be objects")
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError("Manifest case IDs must be nonempty and unique")
        ids.add(case_id)
        references.add(_safe_path(corpus, case.get("reference")))
        _safe_path(corpus, case.get("output", "output.png"))
        source = _safe_path(corpus, case.get("input"))
        input_hash = sha256_file(source)
        if "inputSha256" in case:
            _pin(input_hash, case["inputSha256"], "input")
        sources.append((case_id, source, input_hash))
    if any(source in references for _, source, _ in sources):
        raise ValueError("Manifest input aliases an evaluator reference")

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith("PYTHON") and key.upper() != "VIRTUAL_ENV"
    }
    env["PATH"] = os.pathsep.join(
        entry
        for entry in env.get("PATH", "").split(os.pathsep)
        if ".venv" not in {p.lower() for p in Path(entry).parts}
    )
    revision = None
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            shell=False,
            env=env,
        )
        if result.returncode == 0:
            revision = result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass

    destination.mkdir(parents=True, exist_ok=True)
    (destination / "inputs").mkdir()
    (destination / "outputs").mkdir()
    (destination / "logs").mkdir()
    outputs = {}
    for index, (case_id, source, input_hash) in enumerate(sources):
        ordinal = f"{index:05d}"
        staged = destination / "inputs" / f"{ordinal}.png"
        image = imread_unicode(source)
        if image is None:
            raise ValueError(f"Cannot decode DocRes input: {source}")
        if sha256_file(source) != input_hash:
            raise ValueError(f"Input changed during run: {source}")
        if not imwrite_unicode(staged, image):
            raise RuntimeError(f"Cannot stage input: {staged}")
        argv = [
            str(python),
            "-E",
            "-s",
            str(repo / "inference.py"),
            "--model_path",
            str(weights),
            "--im_path",
            str(staged),
            "--out_folder",
            str(destination / "outputs"),
            "--task",
            task,
            "--save_dtsprompt",
            "0",
        ]
        log = destination / "logs" / f"{ordinal}.log"
        started = perf_counter()
        with log.open("wb") as stream:
            try:
                result = subprocess.run(
                    argv,
                    cwd=repo,
                    env=env,
                    shell=False,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_seconds,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                stream.write(f"\nDocRes process failed: {exc}\n".encode("utf-8"))
                raise RuntimeError(f"DocRes case {case_id} failed: {exc}; log: {log}") from exc
        latency_ms = (perf_counter() - started) * 1000
        if result.returncode:
            detail = log.read_bytes()[-4096:].decode("utf-8", errors="replace")
            raise RuntimeError(
                f"DocRes case {case_id} exited {result.returncode}; log: {log}\n{detail}"
            )
        relative = f"outputs/{ordinal}_{task}.png"
        output = destination / relative
        if not output.is_file() or output.is_symlink() or imread_unicode(output) is None:
            raise RuntimeError(f"Missing or undecodable DocRes output: {output}; log: {log}")
        outputs[case_id] = {
            "path": relative,
            "latencyMs": latency_ms,
            "inputSha256": input_hash,
            "stagedInputSha256": sha256_file(staged),
            "outputSha256": sha256_file(output),
            "diagnostics": {
                "argv": argv,
                "cwd": str(repo),
                "returnCode": result.returncode,
                "log": f"logs/{ordinal}.log",
                "timing": "cold-process",
            },
        }
        if on_progress is not None:
            on_progress(index + 1, len(sources), case_id)

    if sha256_file(weights) != checkpoint_hash or _code_identity(repo)[0] != code_hash:
        raise RuntimeError("DocRes checkpoint or code changed during run; metadata not published")
    if manifest_path.read_bytes() != manifest_bytes:
        raise RuntimeError("Source manifest changed during run; metadata not published")
    metadata = {
        "schemaVersion": 1,
        "name": f"docres-{task}",
        "delivery": "experiment-only",
        "task": task,
        "modelIdentity": f"docres:sha256:{checkpoint_hash}:code:{code_hash}",
        "checkpoint": {"path": str(weights), "sha256": checkpoint_hash},
        "code": {
            "repo": str(repo),
            "sha256": code_hash,
            "files": code_files,
            "gitRevision": revision,
        },
        "runtime": {
            "pythonExecutable": str(python),
            "timing": "cold-process",
            "timeoutSeconds": timeout_seconds,
        },
        "sourceManifestSha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "sourceManifestIdentitySha256": model_tournament_manifest_identity_sha256(manifest),
        "outputs": outputs,
    }
    path = destination / "candidate.json"
    temporary = destination / "candidate.json.tmp"
    temporary.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    return path
