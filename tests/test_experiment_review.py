from __future__ import annotations

import copy
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path

from PIL import Image
import pytest

from uniscan.tools.experiment_review import create_experiment_review, validate_review
from uniscan.tools.model_tournament import model_tournament_manifest_identity_sha256


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def experiment(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    Image.new("RGB", (640, 720), "white").save(corpus / "input.png")
    Image.new("RGB", (640, 720), "gray").save(corpus / "reference.png")
    manifest = {
        "schemaVersion": 1,
        "corpusVersion": "review-test",
        "task": "geometry",
        "cases": [
            {"id": "page-1", "input": "input.png", "reference": "reference.png"},
            {
                "id": "page-2",
                "input": "input.png",
                "reference": "reference.png",
                "output": "second.png",
            },
        ],
    }
    write_json(corpus / "manifest.json", manifest)
    candidates = {}
    for name, color in (
        ("secret-alpha", "red"),
        ("secret-beta", "blue"),
        ("secret-gamma", "green"),
    ):
        root = tmp_path / name
        root.mkdir()
        Image.new("RGB", (630, 700), color).save(root / "input.png")
        Image.new("RGB", (650, 710), color).save(root / "second.png")
        candidates[name] = root
    return corpus, candidates, tmp_path / "review"


def generate(experiment, seed=0):
    corpus, candidates, output = experiment
    index = create_experiment_review(
        corpus_dir=corpus, candidates=candidates, output_dir=output, seed=seed
    )
    key = json.loads((output / "answer-key.json").read_text(encoding="utf-8"))
    return index, key


def review_from_key(key):
    return {
        "schemaVersion": 1,
        "experimentId": key["experimentId"],
        "labels": list(key["labels"]),
        "caseIds": [c["caseId"] for c in key["cases"]],
        "votes": [
            {
                "caseId": case["caseId"],
                "label": label,
                "outputSha256": output["outputSha256"],
                "ratings": {
                    "missingText": 0,
                    "changedText": 1,
                    "croppedContent": 2,
                    "artifacts": 3,
                },
                "comment": "",
            }
            for case in key["cases"]
            for label, output in case["outputs"].items()
        ],
    }


class BindingsParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_bindings = False
        self.payload = ""
        self.images = []
        self.control_ids = []
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            self.scripts.append(attrs)
            self.in_bindings = attrs.get("id") == "bindings"
        if tag == "img":
            self.images.append(attrs.get("src"))
        if tag in ("input", "select", "textarea"):
            self.control_ids.append(attrs["id"])

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_bindings = False

    def handle_data(self, data):
        if self.in_bindings:
            self.payload += data


def test_deterministic_blind_self_contained_html_and_provenance(experiment):
    index, key = generate(experiment, 42)
    original = index.read_bytes()
    original_key = (index.parent / "answer-key.json").read_bytes()
    corpus, candidates, output = experiment
    create_experiment_review(
        corpus_dir=corpus,
        candidates=dict(reversed(list(candidates.items()))),
        output_dir=output,
        seed=42,
    )
    assert index.read_bytes() == original
    assert (output / "answer-key.json").read_bytes() == original_key
    text = original.decode("utf-8")
    for name in candidates:
        assert name not in text
    assert str(corpus) not in text
    assert "answer-key.json" not in text
    assert key["manifestIdentity"] == model_tournament_manifest_identity_sha256(
        json.loads((corpus / "manifest.json").read_text())
    )
    for case in key["cases"]:
        assert case["sourceSha256"] == case["inputSha256"]
        assert case["inputSha256"] == hashlib.sha256(Path(case["source"]).read_bytes()).hexdigest()
        assert (
            case["referenceSha256"]
            == hashlib.sha256((corpus / case["reference"]).read_bytes()).hexdigest()
        )
        for output_record in case["outputs"].values():
            assert (
                output_record["outputSha256"]
                == hashlib.sha256(Path(output_record["source"]).read_bytes()).hexdigest()
            )
    parser = BindingsParser()
    parser.feed(text)
    bindings = json.loads(parser.payload)
    assert bindings["experimentId"] == key["experimentId"]
    assert bindings["caseIds"] == ["page-1", "page-2"]
    assert len(bindings["votes"]) == 6
    assert len(parser.images) == 11  # two inputs/references + three candidates per case + zoom
    assert all(src.startswith("data:image/png;base64,") for src in parser.images if src)
    assert len(parser.control_ids) == len(set(parser.control_ids)) == 42
    assert not any("src" in attrs for attrs in parser.scripts)
    assert "Download full resolution PNG" in text and "dialog.showModal()" in text
    assert 'link.download = "review.json"' in text
    _, other_key = generate(experiment, 1)
    assert other_key["labels"] != key["labels"]
    assert other_key["experimentId"] != key["experimentId"]


def test_candidate_string_and_object_paths_and_hashes(experiment):
    corpus, candidates, _ = experiment
    root = candidates["secret-alpha"]
    (root / "input.png").rename(root / "mapped.png")
    digest = hashlib.sha256((root / "second.png").read_bytes()).hexdigest()
    write_json(
        root / "candidate.json",
        {
            "schemaVersion": 1,
            "outputs": {"page-1": "mapped.png", "page-2": {"path": "second.png", "sha256": digest}},
        },
    )
    _, key = generate(experiment)
    label = next(label for label, name in key["labels"].items() if name == "secret-alpha")
    assert key["cases"][0]["outputs"][label]["source"].endswith("mapped.png")
    assert key["cases"][1]["outputs"][label]["outputSha256"] == digest


@pytest.mark.parametrize("kind", ["missing", "corrupt", "hash", "escape", "uri", "drive"])
def test_invalid_candidate_fails_before_writing(experiment, kind):
    _, candidates, output = experiment
    root = candidates["secret-alpha"]
    if kind == "missing":
        (root / "second.png").unlink()
    elif kind == "corrupt":
        (root / "second.png").write_text("<svg><script>alert(1)</script></svg>")
    else:
        record = {
            "hash": {"path": "second.png", "sha256": "0" * 64},
            "escape": "../outside.png",
            "uri": "https://example.com/image.png",
            "drive": "C:second.png",
        }[kind]
        write_json(root / "candidate.json", {"schemaVersion": 1, "outputs": {"page-2": record}})
    with pytest.raises(ValueError):
        generate(experiment)
    assert not output.exists()


@pytest.mark.parametrize("field", ["input", "reference"])
def test_corpus_hash_mismatch(experiment, field):
    corpus, _, output = experiment
    manifest = json.loads((corpus / "manifest.json").read_text())
    manifest["cases"][0][field + "Sha256"] = "0" * 64
    write_json(corpus / "manifest.json", manifest)
    with pytest.raises(ValueError, match="mismatch"):
        generate(experiment)
    assert not output.exists()


def test_html_escapes_case_ids_and_script_payload(experiment):
    corpus, _, _ = experiment
    manifest = json.loads((corpus / "manifest.json").read_text())
    case_id = '</script><script src="https://evil.invalid/x"></script>&\u2028'
    manifest["cases"][0]["id"] = case_id
    write_json(corpus / "manifest.json", manifest)
    index, _ = generate(experiment)
    text = index.read_text(encoding="utf-8")
    assert case_id not in text
    assert "&lt;/script&gt;" in text
    parser = BindingsParser()
    parser.feed(text)
    assert len(parser.scripts) == 2
    assert json.loads(parser.payload)["caseIds"][0] == case_id


def test_validator_accepts_complete_export_and_optional_values(experiment):
    index, key = generate(experiment)
    review = review_from_key(key)
    review["votes"][0]["ratings"].update(manualCorrections=2, timeSeconds=1.5)
    review["votes"][0]["comment"] = "Needs two text corrections"
    path = index.parent / "review.json"
    write_json(path, review)
    assert validate_review(path, index.parent / "answer-key.json") == review


@pytest.mark.parametrize(
    "mutation",
    [
        "experiment",
        "labels",
        "cases",
        "duplicate",
        "missing",
        "unknown_case",
        "unknown_label",
        "output_hash",
        "schema",
        "boolean",
        "float",
        "range",
        "negative",
        "nan",
        "infinity",
        "missing_rating",
        "extra_rating",
        "correction_fraction",
        "time_negative",
        "comment",
        "votes_object",
        "nonobject_vote",
    ],
)
def test_validator_rejects_invalid_exports(experiment, mutation):
    index, key = generate(experiment)
    review = review_from_key(key)
    vote = review["votes"][0]
    ratings = vote["ratings"]
    if mutation == "experiment":
        review["experimentId"] = "0" * 64
    elif mutation == "labels":
        review["labels"].append("Candidate 99")
    elif mutation == "cases":
        review["caseIds"].pop()
    elif mutation == "duplicate":
        review["votes"].append(copy.deepcopy(vote))
    elif mutation == "missing":
        review["votes"].pop()
    elif mutation == "unknown_case":
        vote["caseId"] = "unknown"
    elif mutation == "unknown_label":
        vote["label"] = "unknown"
    elif mutation == "output_hash":
        vote["outputSha256"] = "0" * 64
    elif mutation == "schema":
        review["schemaVersion"] = True
    elif mutation in ("boolean", "float", "range", "negative", "nan", "infinity"):
        ratings["artifacts"] = {
            "boolean": True,
            "float": 1.0,
            "range": 4,
            "negative": -1,
            "nan": float("nan"),
            "infinity": float("inf"),
        }[mutation]
    elif mutation == "missing_rating":
        del ratings["missingText"]
    elif mutation == "extra_rating":
        ratings["score"] = 1
    elif mutation == "correction_fraction":
        ratings["manualCorrections"] = 1.5
    elif mutation == "time_negative":
        ratings["timeSeconds"] = -1
    elif mutation == "comment":
        vote["comment"] = 42
    elif mutation == "votes_object":
        review["votes"] = {}
    elif mutation == "nonobject_vote":
        review["votes"][0] = None
    path = index.parent / "review.json"
    write_json(path, review)
    with pytest.raises(ValueError):
        validate_review(path, index.parent / "answer-key.json")


def test_validator_rejects_changed_key_and_duplicate_json(experiment):
    index, key = generate(experiment)
    review = review_from_key(key)
    path = index.parent / "review.json"
    key_path = index.parent / "answer-key.json"
    write_json(path, review)
    key["cases"][0]["outputs"][next(iter(key["labels"]))]["outputSha256"] = "0" * 64
    write_json(key_path, key)
    with pytest.raises(ValueError, match="experimentId"):
        validate_review(path, key_path)
    path.write_text('{"schemaVersion":1,"schemaVersion":1}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON"):
        validate_review(path, key_path)


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), "2"])
@pytest.mark.parametrize("field", ["manualCorrections", "timeSeconds"])
def test_validator_rejects_invalid_optional_numbers(experiment, field, value):
    index, key = generate(experiment)
    review = review_from_key(key)
    review["votes"][0]["ratings"][field] = value
    path = index.parent / "review.json"
    write_json(path, review)
    with pytest.raises(ValueError, match="Invalid rating"):
        validate_review(path, index.parent / "answer-key.json")


def test_image_changes_bind_a_new_experiment(experiment):
    _, first = generate(experiment)
    _, candidates, _ = experiment
    Image.new("RGB", (640, 720), "yellow").save(candidates["secret-alpha"] / "input.png")
    index, second = generate(experiment)
    assert first["experimentId"] != second["experimentId"]
    path = index.parent / "review.json"
    write_json(path, review_from_key(first))
    with pytest.raises(ValueError, match="experimentId"):
        validate_review(path, index.parent / "answer-key.json")


def test_no_candidates_or_invalid_seed_rejected(experiment):
    corpus, candidates, output = experiment
    with pytest.raises(ValueError, match="candidate"):
        create_experiment_review(corpus_dir=corpus, candidates={}, output_dir=output)
    with pytest.raises(ValueError, match="seed"):
        create_experiment_review(
            corpus_dir=corpus, candidates=candidates, output_dir=output, seed=True
        )
    assert not output.exists()
