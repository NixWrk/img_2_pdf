import json

import numpy as np
import pytest

from uniscan.io import imread_unicode
from uniscan.tools.model_tournament import load_model_tournament_manifest
from uniscan.tools.restoration_corpus import generate_restoration_corpus


def test_blur_controls_and_deterministic_provenance(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    generate_restoration_corpus(first)
    generate_restoration_corpus(second)
    assert (first / "manifest.json").read_bytes() == (second / "manifest.json").read_bytes()
    manifest = load_model_tournament_manifest(first)
    assert manifest["task"] == "restoration"
    assert len(manifest["cases"]) == 6
    for case in manifest["cases"]:
        source, reference = (
            imread_unicode(first / case["input"]),
            imread_unicode(first / case["reference"]),
        )
        assert source.shape == reference.shape == (192, 256, 3)
        assert np.array_equal(source, reference) == (case["category"] in {"clean", "blank"})
        assert (first / case["input"]).read_bytes() == (second / case["input"]).read_bytes()


def test_blur_seed_changes_noise_only(tmp_path):
    generate_restoration_corpus(tmp_path / "a", seed=1)
    generate_restoration_corpus(tmp_path / "b", seed=2)
    manifest = json.loads((tmp_path / "a/manifest.json").read_text())
    for case in manifest["cases"]:
        same = (tmp_path / "a" / case["input"]).read_bytes() == (
            tmp_path / "b" / case["input"]
        ).read_bytes()
        assert same == (case["category"] != "blur-noise")


def test_blur_generator_does_not_overwrite_previous_run(tmp_path):
    generate_restoration_corpus(tmp_path / "corpus")
    with pytest.raises(ValueError, match="empty"):
        generate_restoration_corpus(tmp_path / "corpus")
