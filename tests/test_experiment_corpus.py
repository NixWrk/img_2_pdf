from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
import pytest

from uniscan.tools.experiment_corpus import generate_experiment_corpus
from uniscan.tools.model_tournament import load_model_tournament_manifest


@pytest.fixture
def corpus(tmp_path: Path):
    root = tmp_path / "corpus"
    manifest_path = generate_experiment_corpus(root)
    return root, json.loads(manifest_path.read_text(encoding="utf-8"))


def _read(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    return image


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_byte_identical_across_destinations_and_global_rng_state(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    generate_experiment_corpus(first)
    np.random.seed(123)
    np.random.random(100)
    second.mkdir()
    assert generate_experiment_corpus(second) == second / "manifest.json"
    assert _tree(first) == _tree(second)
    third = tmp_path / "third"
    generate_experiment_corpus(third, seed=17)
    assert _tree(first) != _tree(third)
    assert _tree(first)["references/lighting-02.png"] != _tree(third)["references/lighting-02.png"]


def test_manifest_loader_hashes_safe_paths_and_coverage(corpus) -> None:
    root, manifest = corpus
    assert load_model_tournament_manifest(root) == manifest
    assert manifest["schemaVersion"] == 1
    assert manifest["task"] == "lighting"
    assert manifest["metricWeights"] == {"ssim": 0.45, "edgeF1": 0.3, "psnr": 0.25}
    assert sum(manifest["metricWeights"].values()) == 1.0
    cases = manifest["cases"]
    assert len(cases) == 12
    assert len({case["id"] for case in cases}) == len(cases)
    assert {case["category"] for case in cases} == {
        "flat-text",
        "shaded-gradient",
        "spine-shadow",
        "hard-shadow",
        "colored-paper",
        "colored-small-marks",
        "colored-seal",
        "photograph-panel-text",
        "table-fine-lines",
        "sparse-control",
        "blank-control",
        "unrecoverable-blackout",
    }
    for case in cases:
        assert re.fullmatch(r"[a-z0-9-]+", case["id"])
        assert case["weight"] > 0
        assert case["input"] != case["reference"]
        for key in ("input", "reference", "output"):
            path = root / case[key]
            assert path.resolve().is_relative_to(root.resolve())
        assert not (root / case["output"]).exists()
        for key in ("input", "reference"):
            path = root / case[key]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == case[key + "Sha256"]
            image = _read(path)
            assert image.dtype == np.uint8 and image.shape[2] == 3
            assert image.shape[0] <= 480 and image.shape[1] <= 640
    assert len(_tree(root)) == 25


def test_known_illumination_inverse_has_only_bounded_rounding_loss(corpus) -> None:
    root, manifest = corpus
    for case in manifest["cases"]:
        truth = case["generationTruth"]
        reference = _read(root / case["reference"]).astype(np.float64)
        distorted = _read(root / case["input"]).astype(np.float64)
        h, w = reference.shape[:2]
        y, x = np.indices((h, w))
        kind = truth["illumination"]
        if kind == "gradient":
            field = 0.55 + 0.30 * x / (w - 1) + 0.15 * y / (h - 1)
        elif kind == "spine":
            field = 1 - 0.65 * np.exp(-(((x - 80) / 42) ** 2) / 2)
        elif kind in {"hard", "blackout"}:
            field = np.where(
                (x > 180 + y * 0.30) & (x < 340 + y * 0.15), 0 if kind == "blackout" else 0.45, 1
            )
        else:
            assert kind == "identity"
            field = np.ones((h, w))
        np.testing.assert_array_equal(distorted, np.rint(reference * field[..., None]))
        assert truth["minIllumination"] == pytest.approx(field.min())
        assert truth["maxIllumination"] == pytest.approx(field.max())
        assert truth["saturationClippedSamples"] == 0
        assert reference.max() < 255 and distorted.max() < 255
        if kind == "blackout":
            lost = field == 0
            assert np.count_nonzero(lost) == truth["zeroIlluminationPixels"] > 0
            assert np.all(distorted[lost] == 0)
            assert np.unique(reference[lost]).size > 1  # Content truly erased.
            assert truth["inverseMaxAbsoluteError"] is None
            assert truth["recoverability"] == "information-lost"
            continue
        recovered = np.rint(distorted / field[..., None])
        assert np.max(np.abs(recovered - reference)) <= truth["inverseMaxAbsoluteError"]
        if kind != "identity":
            assert truth["recoverability"] == "bounded-quantization"
            assert np.mean(np.abs(recovered - reference)) < np.mean(abs(distorted - reference))


def test_noop_controls_preserve_exact_pixels_and_png_bytes(corpus) -> None:
    root, manifest = corpus
    noops = [case for case in manifest["cases"] if case["generationTruth"]["noop"]]
    assert {case["category"] for case in noops} == {"flat-text", "colored-seal", "blank-control"}
    for case in noops:
        assert case["inputSha256"] == case["referenceSha256"]
        assert (root / case["input"]).read_bytes() == (root / case["reference"]).read_bytes()
        np.testing.assert_array_equal(_read(root / case["input"]), _read(root / case["reference"]))


def test_references_preserve_color_stamps_fine_tables_and_controls(corpus) -> None:
    root, manifest = corpus
    references = {case["category"]: _read(root / case["reference"]) for case in manifest["cases"]}
    for category in ("colored-small-marks", "colored-seal"):
        rgb = cv2.cvtColor(references[category], cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(rgb[314, 44], [45, 55, 190])
        np.testing.assert_array_equal(rgb[314, 84], [60, 160, 45])
        np.testing.assert_array_equal(rgb[314, 124], [195, 50, 45])
    seal = references["colored-seal"]
    assert np.any(seal[237:314, 352:429, 2] > seal[237:314, 352:429, 0])
    table = references["table-fine-lines"]
    assert np.all(table[150, 25:456] == 32)
    assert np.all(table[151:325, 111] == 32)
    np.testing.assert_array_equal(table[152, 112], [240, 240, 240])
    np.testing.assert_array_equal(references["colored-paper"][0, 0], [205, 228, 240])
    photo = references["photograph-panel-text"]
    assert np.unique(photo[150:320, 40:440].reshape(-1, 3), axis=0).shape[0] > 1000
    assert np.all(references["blank-control"] == 240)
    sparse = references["sparse-control"]
    assert (
        0
        < np.count_nonzero(np.any(sparse != 240, axis=2))
        < sparse.shape[0] * sparse.shape[1] / 100
    )


def test_provenance_and_separate_information_loss_contract(corpus) -> None:
    _, manifest = corpus
    provenance = manifest["provenance"]
    assert provenance["type"] == "synthetic"
    assert provenance["generatorVersion"] and provenance["seed"] == 20261003
    assert "real-world benchmark" in " ".join(provenance["limitations"])
    assert manifest["runnerPolicy"]["referenceLeak"] is False
    assert manifest["runnerPolicy"]["allowedImageField"] == "input"
    assert "reference" in manifest["runnerPolicy"]["evaluationOnly"]
    lost_ids = {
        case["id"]
        for case in manifest["cases"]
        if case["generationTruth"]["recoverability"] == "information-lost"
    }
    assert lost_ids == {item["id"] for item in manifest["unrecoverableCases"]} == {"lighting-12"}


@pytest.mark.parametrize("entry", ["hidden", "directory", "file-root"])
def test_refuses_nonempty_or_file_without_modification(tmp_path: Path, entry: str) -> None:
    root = tmp_path / "occupied"
    if entry == "file-root":
        root.write_bytes(b"keep")
    else:
        root.mkdir()
        if entry == "hidden":
            (root / ".keep").write_bytes(b"keep")
        else:
            (root / "empty-child").mkdir()
    before = _tree(tmp_path)
    with pytest.raises(ValueError, match="must be empty"):
        generate_experiment_corpus(root)
    assert _tree(tmp_path) == before
    if entry == "directory":
        assert (root / "empty-child").is_dir()


@pytest.mark.parametrize("seed", [-1, True, 1.5, "17"])
def test_invalid_seed_does_not_create_destination(tmp_path: Path, seed) -> None:
    root = tmp_path / "absent"
    with pytest.raises(ValueError, match="seed"):
        generate_experiment_corpus(root, seed=seed)
    assert not root.exists()
