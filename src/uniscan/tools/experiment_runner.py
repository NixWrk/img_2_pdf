"""Execute reproducible model and pipeline experiments outside the desktop session."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from uniscan.core import docshadow, uvdoc
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.io import imread_unicode, imwrite_unicode
from uniscan.session import ProcessingRecipe
from uniscan.tools.model_tournament import (
    load_model_tournament_manifest,
    model_tournament_manifest_identity_sha256,
    run_model_tournament,
    _safe_relative_path,
    _candidate_metadata,
    _candidate_output,
)
from uniscan.tools.standard_geometry import sha256_file


PROFILES = {
    "identity": "Unchanged input: mandatory preservation control",
    "lighting-classical": "Classical illumination correction",
    "lighting-docshadow": "DocShadow smooth scalar gain on original pixels",
    "lighting-docshadow-half": "DocShadow gain with correction strength 0.5",
    "lighting-auto": "Production lighting acceptance gate",
    "lighting-direct-rgb": "Experimental direct low-resolution model pixels, resized",
    "restoration-unsharp": "Fixed classical unsharp mask, sigma1 and amount1",
    "geometry-auto": "Production conservative geometry selection",
    "geometry-uvdoc": "Explicit UVDoc grid",
    "geometry-textline": "Explicit classical textline dewarp",
    "pipeline-geometry-first": "Production geometry then lighting",
    "pipeline-lighting-first": "Experimental lighting then geometry, two controller calls",
}


def _json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _request(profile: str) -> PageProcessingRequest:
    if profile in {
        "lighting-classical",
        "lighting-docshadow",
        "lighting-docshadow-half",
        "lighting-auto",
    }:
        method = {"lighting-classical": "classical", "lighting-auto": "auto"}.get(
            profile, "docshadow"
        )
        return PageProcessingRequest(
            shadow_method=method, shadow_strength=0.5 if profile.endswith("-half") else 1
        )
    if profile.startswith("geometry-"):
        method = {
            "geometry-auto": "auto",
            "geometry-uvdoc": "uvdoc",
            "geometry-textline": "textline",
        }[profile]
        return PageProcessingRequest(dewarp_method=method, deskew_method="hybrid")
    if profile.startswith("pipeline-"):
        return PageProcessingRequest(
            dewarp_method="auto", deskew_method="hybrid", shadow_method="auto"
        )
    return PageProcessingRequest()


def _process(image: np.ndarray, profile: str) -> tuple[np.ndarray, object]:
    if profile == "identity":
        return image.copy(), {"applied": False, "reason": "identity_control"}
    if profile == "restoration-unsharp":
        source = image.astype(np.float32)
        smooth = cv2.GaussianBlur(source, (0, 0), 1)
        result = np.clip(source + (source - smooth), 0, 255).round().astype(np.uint8)
        return result, {"reason": "fixed_unsharp_control", "sigma": 1, "amount": 1}
    if profile == "lighting-direct-rgb":
        # This ablation deliberately tests the alternative to gain-map transfer.
        # Do not install it in the production UI without preservation evidence.
        session = docshadow._load_session()
        tensor = docshadow._prepare_input(image, docshadow.input_size(session))
        result = session.run(None, {session.get_inputs()[0].name: tensor})
        rgb = docshadow._output_to_rgb(result[0])
        bgr = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        if image.ndim == 2:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return bgr, {"applied": True, "reason": "experimental_direct_model_pixels"}
    if profile == "pipeline-lighting-first":
        lighting = process_document_page(image, PageProcessingRequest(shadow_method="auto"))
        geometry = process_document_page(
            lighting.image, PageProcessingRequest(dewarp_method="auto", deskew_method="hybrid")
        )
        return geometry.image, {
            "lighting": asdict(lighting.diagnostics),
            "geometry": asdict(geometry.diagnostics),
        }
    result = process_document_page(image, _request(profile))
    return result.image, asdict(result.diagnostics)


def _implementation_identity() -> str:
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), *sorted((root / "core").glob("*.py"))]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def preservation_evidence(corpus_dir: Path, candidates: dict[str, Path]) -> dict:
    """Evaluation-only proxies: never use paired references for inference or tuning."""
    corpus = Path(corpus_dir)
    manifest = load_model_tournament_manifest(corpus)
    results = {}
    for name, root in candidates.items():
        records = []
        metadata = _candidate_metadata(root)
        for case in manifest["cases"]:
            source = imread_unicode(corpus / case["input"])
            reference = imread_unicode(corpus / case["reference"])
            output_path, _latency = _candidate_output(root, metadata, case)
            output = imread_unicode(output_path)
            if source is None or reference is None or output is None:
                raise ValueError(f"Cannot decode preservation case {case['id']}")
            record = {
                "id": case["id"],
                "outputSha256": sha256_file(output_path),
                "cleanInputControl": bool(np.array_equal(source, reference)),
            }
            if output.shape != reference.shape:
                record["status"] = "not-comparable-without-registration"
            else:
                gray_reference = (
                    reference
                    if reference.ndim == 2
                    else cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
                )
                gray_output = (
                    output if output.ndim == 2 else cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
                )
                dark = gray_reference < 96
                record.update(
                    status="same-canvas-pixel-proxies",
                    darkPixelRecallProxy=float(np.mean(gray_output[dark] < 128))
                    if dark.any()
                    else None,
                    newlyClippedFraction=float(
                        np.mean((gray_output >= 254) & (gray_reference < 250))
                    ),
                )
                if reference.ndim == 3 and reference.shape[2] == 3:
                    ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)
                    out_lab = cv2.cvtColor(output, cv2.COLOR_BGR2LAB).astype(np.float32)
                    record["meanLabChromaAbsoluteError"] = float(
                        np.mean(np.abs(ref_lab[..., 1:] - out_lab[..., 1:]))
                    )
                if record["cleanInputControl"]:
                    delta = np.abs(output.astype(np.float32) - source.astype(np.float32))
                    record["cleanInputMeanAbsoluteChange"] = float(delta.mean())
                    record["cleanInputChangedPixelFraction"] = float(
                        np.mean(np.any(delta > 0, axis=2) if delta.ndim == 3 else delta > 0)
                    )
            records.append(record)
        results[name] = records
    return {
        "schemaVersion": 1,
        "candidates": results,
        "limitations": "Pixel proxies, not OCR correctness or proof of glyph preservation. "
        "Geometry requires registration and independent ground-truth text; "
        "human review and measured correction time remain required.",
    }


def run_experiment_candidate(
    *, corpus_dir: Path, output_dir: Path, profile: str, on_progress=None
) -> Path:
    """Publish a candidate only after every input was processed successfully."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown experimental profile: {profile}")
    corpus = Path(corpus_dir).resolve(strict=True)
    manifest = load_model_tournament_manifest(corpus)
    destination = Path(output_dir).resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Experiment candidate directory must be empty: {destination}")
    models = {}
    needs_shadow = profile in {
        "lighting-docshadow",
        "lighting-docshadow-half",
        "lighting-direct-rgb",
    }
    if needs_shadow:
        if not docshadow.is_available():
            raise RuntimeError("DocShadow model/runtime is unavailable; this candidate cannot run.")
        models["docshadow"] = docshadow.model_identity()
    if profile == "geometry-uvdoc":
        if not uvdoc.is_available():
            raise RuntimeError("UVDoc model/runtime is unavailable; this candidate cannot run.")
        models["uvdoc"] = uvdoc.model_identity()
    if profile in {
        "lighting-auto",
        "geometry-auto",
        "pipeline-geometry-first",
        "pipeline-lighting-first",
    }:
        models["docshadow"] = (
            docshadow.model_identity() if docshadow.is_available() else "unavailable"
        )
        models["uvdoc"] = uvdoc.model_identity() if uvdoc.is_available() else "unavailable"
    destination.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for index, case in enumerate(manifest["cases"]):
        source = _safe_relative_path(corpus, case["input"], field="experiment input")
        image = imread_unicode(source)
        if image is None:
            raise ValueError(f"Cannot decode experiment input: {source}")
        started = perf_counter()
        pixels, diagnostics = _process(image, profile)
        latency = (perf_counter() - started) * 1000
        relative = f"{index:05d}.png"
        path = destination / relative
        if not imwrite_unicode(path, pixels):
            raise RuntimeError(f"Cannot write experiment output: {path}")
        outputs[case["id"]] = {
            "path": relative,
            "latencyMs": latency,
            "inputSha256": sha256_file(source),
            "outputSha256": sha256_file(path),
            "diagnostics": diagnostics,
        }
        if on_progress:
            on_progress(index + 1, len(manifest["cases"]), case["id"])
    metadata = {
        "schemaVersion": 1,
        "name": profile,
        "delivery": "experiment-only",
        "license": "record-model-terms-separately",
        "modelIdentity": json.dumps(models, sort_keys=True) if models else "no-neural-weights",
        "models": models,
        "profile": profile,
        "description": PROFILES[profile],
        "executionOrder": "lighting,geometry"
        if profile == "pipeline-lighting-first"
        else "profile-defined",
        "recipe": ProcessingRecipe.from_request(_request(profile)).to_payload(),
        "implementationSha256": _implementation_identity(),
        "sourceManifestSha256": sha256_file(corpus / "manifest.json"),
        "sourceManifestIdentitySha256": model_tournament_manifest_identity_sha256(manifest),
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "timing": "wall-clock processing only; first case includes lazy model initialization",
            "memory": "not measured; Python allocation is not total model memory",
        },
        "outputs": outputs,
    }
    path = destination / "candidate.json"
    _json(path, metadata)
    return path


def run_experiment(
    *,
    corpus_dir: Path,
    output_dir: Path,
    profiles: list[str],
    external_candidates: dict[str, Path] | None = None,
    review_seed: int = 0,
    on_progress=None,
) -> Path:
    """Run profiles, attach external outputs, score, and prepare blind human review."""
    from uniscan.tools.experiment_review import create_experiment_review

    if len(set(profiles)) != len(profiles) or any(p not in PROFILES for p in profiles):
        raise ValueError("Experiment profiles must be known and unique.")
    external_candidates = external_candidates or {}
    if set(profiles) & external_candidates.keys():
        raise ValueError("External candidate names collide with local profiles.")
    if not profiles and not external_candidates:
        raise ValueError("At least one experimental candidate is required.")
    corpus = Path(corpus_dir).resolve(strict=True)
    load_model_tournament_manifest(corpus)
    destination = Path(output_dir).resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Experiment directory must be empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    candidates, failures = dict(external_candidates), {}
    for profile in profiles:
        path = destination / "candidates" / profile
        try:
            run_experiment_candidate(
                corpus_dir=corpus, output_dir=path, profile=profile, on_progress=on_progress
            )
            candidates[profile] = path
        except (OSError, RuntimeError, ValueError) as exc:
            failures[profile] = str(exc)
    report_path = destination / "tournament.json"
    review = None
    winner = None
    if candidates:
        report = run_model_tournament(
            corpus_dir=corpus, output_path=report_path, candidates=candidates
        )
        winner = report.winner
        eligible = {
            candidate.name: candidates[candidate.name]
            for candidate in report.candidates
            if candidate.eligible
        }
        failures.update(
            {
                candidate.name: candidate.error
                for candidate in report.candidates
                if not candidate.eligible
            }
        )
        if eligible:
            _json(destination / "preservation.json", preservation_evidence(corpus, eligible))
            review = create_experiment_review(
                corpus_dir=corpus,
                candidates=eligible,
                output_dir=destination / "review",
                seed=review_seed,
            )
    summary = {
        "schemaVersion": 1,
        "corpus": str(corpus),
        "profiles": profiles,
        "externalCandidates": {name: str(path) for name, path in external_candidates.items()},
        "failures": failures,
        "metricWinner": winner,
        "tournament": "tournament.json" if candidates else None,
        "review": str(review.relative_to(destination)) if review else None,
        "preservation": "preservation.json" if review else None,
        "productionDecision": "pending-human-review-and-representative-holdout",
        "defaultChanged": False,
    }
    path = destination / "experiment.json"
    _json(path, summary)
    return path
