"""Offline, anonymous human review; ratings never select or alter a model.

Required defect ratings are integers 0 (none), 1 (minor), 2 (major), 3
(unusable). Optional manualCorrections is a nonnegative integer and timeSeconds
is a finite nonnegative number. Every case/label pair must be rated once.
Keep answer-key.json separate from reviewers: it contains candidate identities.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import math
from pathlib import Path, PureWindowsPath
import random

from PIL import Image, UnidentifiedImageError

from uniscan.tools.model_tournament import (
    _candidate_metadata,
    _candidate_output,
    _safe_relative_path,
    load_model_tournament_manifest,
    model_tournament_manifest_identity_sha256,
)


RATING_FIELDS = ("missingText", "changedText", "croppedContent", "artifacts")
OPTIONAL_FIELDS = ("manualCorrections", "timeSeconds")


def _canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json(path: Path) -> dict:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"Duplicate JSON field: {name}")
            result[name] = value
        return result

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read review JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Review JSON must be an object.")
    return payload


def _safe_path(root: Path, relative: object) -> Path:
    # Reject Windows drives/ADS and URIs even when run on a POSIX test host.
    if (
        not isinstance(relative, str)
        or ":" in relative
        or PureWindowsPath(relative).is_absolute()
        or PureWindowsPath(relative).drive
    ):
        raise ValueError(f"Unsafe review relative path: {relative!r}")
    return _safe_relative_path(root, relative.replace("\\", "/"), field="review image")


def _image(path: Path) -> tuple[str, str, str]:
    """Hash original bytes, then rasterize to metadata-free, inert PNG data URLs."""
    try:
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            image = opened.convert("RGBA" if "A" in opened.getbands() else "RGB")
        full = io.BytesIO()
        image.save(full, format="PNG")
        image.thumbnail((480, 480))
        thumb = io.BytesIO()
        image.save(thumb, format="PNG")
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Missing or undecodable review image: {path}: {exc}") from exc

    def uri(content: bytes) -> str:
        return "data:image/png;base64," + base64.b64encode(content).decode("ascii")

    return _digest(data), uri(full.getvalue()), uri(thumb.getvalue())


def _bindings(key: dict) -> dict:
    return {
        "schemaVersion": 1,
        "manifestIdentity": key["manifestIdentity"],
        "seed": key["seed"],
        "labels": key["labels"],
        "cases": [
            {
                "caseId": case["caseId"],
                "sourceSha256": case["sourceSha256"],
                "inputSha256": case["inputSha256"],
                "referenceSha256": case["referenceSha256"],
                "outputs": {
                    label: record["outputSha256"] for label, record in case["outputs"].items()
                },
            }
            for case in key["cases"]
        ],
    }


def create_experiment_review(
    *,
    corpus_dir: Path,
    candidates: dict[str, Path],
    output_dir: Path,
    seed: int = 0,
) -> Path:
    """Return output_dir/index.html and write its separate answer-key.json.

    Raises ValueError before writing if any input/reference/candidate is unsafe,
    missing, corrupt, or hash-mismatched. Candidate maps follow model_tournament.
    Repeated runs with the same seed and bindings produce identical artifacts.
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer.")
    if not candidates or any(not isinstance(name, str) or not name.strip() for name in candidates):
        raise ValueError("At least one named candidate is required.")
    corpus = Path(corpus_dir)
    manifest = load_model_tournament_manifest(corpus)
    names = sorted(candidates)
    random.Random(seed).shuffle(names)
    labels = {f"Candidate {index + 1}": name for index, name in enumerate(names)}
    metadata = {name: _candidate_metadata(Path(candidates[name])) for name in names}
    key = {
        "schemaVersion": 1,
        "manifestIdentity": model_tournament_manifest_identity_sha256(manifest),
        "seed": seed,
        "labels": labels,
        "cases": [],
    }
    sections = []
    votes = []

    def picture(title: str, full: str, thumb: str, filename: str) -> str:
        return (
            f"<figure><figcaption>{html.escape(title)}</figcaption>"
            f'<button type="button" class="zoom" data-full="{full}">'
            f'<img src="{thumb}" alt="{html.escape(title, quote=True)}"></button>'
            f'<a href="{full}" download="{filename}">Download full resolution PNG</a>'
            "</figure>"
        )

    for case_index, case in enumerate(manifest["cases"]):
        case_id = case["id"]
        input_path = _safe_path(corpus, case["input"])
        reference_path = _safe_path(corpus, case["reference"])
        input_hash, input_full, input_thumb = _image(input_path)
        reference_hash, reference_full, reference_thumb = _image(reference_path)
        for field, actual in (("inputSha256", input_hash), ("referenceSha256", reference_hash)):
            if case.get(field) is not None and case[field].lower() != actual:
                raise ValueError(f"{field} mismatch for {case_id}")
        bound_case = {
            "caseId": case_id,
            "source": str(input_path),
            "input": case["input"],
            "reference": case["reference"],
            "sourceSha256": input_hash,
            "inputSha256": input_hash,
            "referenceSha256": reference_hash,
            "outputs": {},
        }
        panels = [
            picture("Input", input_full, input_thumb, f"input-{case_index}.png"),
            picture("Reference", reference_full, reference_thumb, f"reference-{case_index}.png"),
        ]
        for label_index, (label, name) in enumerate(labels.items()):
            root = Path(candidates[name])
            output_path, _ = _candidate_output(root, metadata[name], case)
            # Apply portable URI/drive checks to the original metadata path too.
            record = metadata[name].get("outputs", {}).get(case_id)
            default = case.get("output", Path(case["input"]).name)
            relative = (
                record.get("path", default)
                if isinstance(record, dict)
                else record
                if isinstance(record, str)
                else default
            )
            output_path = _safe_path(root, relative)
            try:
                output_hash, full, thumb = _image(output_path)
            except ValueError as exc:
                raise ValueError(f"Incomplete candidate {name!r}, case {case_id!r}: {exc}") from exc
            expected = (
                record.get("sha256", record.get("outputSha256"))
                if isinstance(record, dict)
                else None
            )
            if expected is not None and (
                not isinstance(expected, str) or expected.lower() != output_hash
            ):
                raise ValueError(f"Candidate output SHA256 mismatch: {name!r}, {case_id!r}")
            bound_case["outputs"][label] = {"source": str(output_path), "outputSha256": output_hash}
            vote_index = len(votes)
            votes.append({"caseId": case_id, "label": label, "outputSha256": output_hash})
            controls = []
            for field, title in zip(
                RATING_FIELDS, ("Missing text", "Changed text", "Cropped content", "Artifacts")
            ):
                control_id = f"vote-{vote_index}-{field}"
                controls.append(
                    f'<label for="{control_id}">{title}</label>'
                    f'<select id="{control_id}" data-field="{field}" required>'
                    '<option value="">Choose…</option>'
                    '<option value="0">0 — None</option><option value="1">1 — Minor</option>'
                    '<option value="2">2 — Major</option><option value="3">3 — Unusable</option>'
                    "</select>"
                )
            for field, title, step in (
                ("manualCorrections", "Manual corrections (count)", "1"),
                ("timeSeconds", "Correction time (seconds)", "any"),
            ):
                control_id = f"vote-{vote_index}-{field}"
                controls.append(
                    f'<label for="{control_id}">{title} (optional)</label>'
                    f'<input id="{control_id}" data-field="{field}" '
                    f'type="number" min="0" step="{step}">'
                )
            controls.append(
                f'<label for="vote-{vote_index}-comment">Comment (optional)</label>'
                f'<textarea id="vote-{vote_index}-comment" data-field="comment">'
                "</textarea>"
            )
            panels.append(
                f'<fieldset data-vote="{vote_index}"><legend>{label}</legend>'
                + picture(label, full, thumb, f"output-{case_index}-{label_index}.png")
                + "".join(controls)
                + "</fieldset>"
            )
        key["cases"].append(bound_case)
        sections.append(
            f'<section><h2>Case: {html.escape(case_id)}</h2><div class="panels">'
            + "".join(panels)
            + "</div></section>"
        )
    key["experimentId"] = _digest(_canonical(_bindings(key)).encode("utf-8"))
    public = {
        "schemaVersion": 1,
        "experimentId": key["experimentId"],
        "labels": list(labels),
        "caseIds": [case["caseId"] for case in key["cases"]],
        "votes": votes,
    }
    # JSON is embedded as inert text, with every HTML-significant delimiter escaped.
    encoded = (
        _canonical(public).replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    )
    document = (
        _HTML_START
        + "".join(sections)
        + (
            '<button type="submit">Export review.json</button></form>'
            '<dialog id="full"><button type="button" id="close">Close</button>'
            '<div><img id="full-image" alt="Full resolution"></div></dialog>'
            f'<script type="application/json" id="bindings">{encoded}</script>'
        )
        + _SCRIPT
        + "</body></html>\n"
    )
    destination = Path(output_dir)
    # Never overwrite corpus images, outputs, or metadata through an output collision.
    protected = {corpus.resolve() / "manifest.json"}
    for name in names:
        protected.add(Path(candidates[name]).resolve() / "candidate.json")
    for case in key["cases"]:
        protected.update((Path(case["source"]), _safe_path(corpus, case["reference"])))
        protected.update(Path(record["source"]) for record in case["outputs"].values())
    index = destination / "index.html"
    answer_key = destination / "answer-key.json"
    if any(path.resolve() in protected for path in (index, answer_key)):
        raise ValueError("Review destination would overwrite a source file.")
    destination.mkdir(parents=True, exist_ok=True)
    answer_key.write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    index.write_text(document, encoding="utf-8")
    return index


def validate_review(review_path: Path, key_path: Path) -> dict:
    """Return the validated schema-v1 review; raise ValueError on any invalid vote.

    Validation binds votes to the saved key, without accessing original images or
    computing scores, changing weights, or selecting candidates.
    """
    review, key = _read_json(review_path), _read_json(key_path)
    try:
        if type(key.get("schemaVersion")) is not int or key["schemaVersion"] != 1:
            raise ValueError("Unsupported answer-key schemaVersion.")
        labels = key["labels"]
        cases = key["cases"]
        if (
            not isinstance(labels, dict)
            or not labels
            or not isinstance(cases, list)
            or not cases
            or type(key["seed"]) is not int
        ):
            raise ValueError("Invalid answer-key bindings.")
        if any(
            not isinstance(label, str) or not label or not isinstance(name, str) or not name
            for label, name in labels.items()
        ) or len(set(labels.values())) != len(labels):
            raise ValueError("Invalid answer-key labels.")
        expected = {}
        case_ids = []

        def check_hash(value: object) -> None:
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
            ):
                raise ValueError("Invalid answer-key SHA256.")

        check_hash(key["manifestIdentity"])
        for case in cases:
            case_id = case["caseId"]
            if not isinstance(case_id, str) or not case_id or case_id in case_ids:
                raise ValueError("Duplicate or invalid answer-key caseId.")
            case_ids.append(case_id)
            check_hash(case["sourceSha256"])
            check_hash(case["inputSha256"])
            if case["sourceSha256"] != case["inputSha256"]:
                raise ValueError("Answer-key source/input SHA256 mismatch.")
            check_hash(case["referenceSha256"])
            if set(case["outputs"]) != set(labels):
                raise ValueError("Answer-key output labels mismatch.")
            for label, output in case["outputs"].items():
                check_hash(output["outputSha256"])
                expected[(case_id, label)] = output["outputSha256"]
        experiment_id = _digest(_canonical(_bindings(key)).encode("utf-8"))
        if key.get("experimentId") != experiment_id:
            raise ValueError("Answer-key experimentId mismatch.")
        if type(review.get("schemaVersion")) is not int or review["schemaVersion"] != 1:
            raise ValueError("Unsupported review schemaVersion.")
        if review.get("experimentId") != experiment_id:
            raise ValueError("Review experimentId mismatch.")
        if review.get("labels") != list(labels) or review.get("caseIds") != case_ids:
            raise ValueError("Review labels/caseIds mismatch.")
        votes = review.get("votes")
        if not isinstance(votes, list):
            raise ValueError("Review votes must be a list.")
        seen = set()
        for vote in votes:
            if not isinstance(vote, dict):
                raise ValueError("Vote must be an object.")
            pair = (vote.get("caseId"), vote.get("label"))
            if pair not in expected:
                raise ValueError("Unknown vote case/label binding.")
            if pair in seen:
                raise ValueError("Duplicate vote.")
            seen.add(pair)
            if vote.get("outputSha256") != expected[pair]:
                raise ValueError("Vote outputSha256 mismatch.")
            ratings = vote.get("ratings")
            if (
                not isinstance(ratings, dict)
                or not set(RATING_FIELDS).issubset(ratings)
                or not set(ratings).issubset((*RATING_FIELDS, *OPTIONAL_FIELDS))
            ):
                raise ValueError("Vote ratings fields mismatch.")
            for field in RATING_FIELDS:
                if type(ratings[field]) is not int or ratings[field] not in range(4):
                    raise ValueError(f"Invalid rating {field}: expected integer 0..3.")
            for field in OPTIONAL_FIELDS:
                value = ratings.get(field)
                if value is None:
                    continue
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                    or (field == "manualCorrections" and type(value) is not int)
                ):
                    raise ValueError(f"Invalid rating {field}.")
            if not isinstance(vote.get("comment", ""), str):
                raise ValueError("Vote comment must be text.")
        if seen != set(expected):
            raise ValueError("Missing votes: every case/label pair must be rated.")
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed review or answer-key bindings: {exc}") from exc
    return review


_HTML_START = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:;
style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none';
object-src 'none'; base-uri 'none'; form-action 'none'">
<title>Blind experiment review</title><style>
body{font:16px system-ui;margin:2rem;background:#f5f5f5;color:#222}
.panels{display:flex;flex-wrap:wrap;gap:1rem}figure,fieldset{margin:0;padding:1rem;
background:white;max-width:500px}img{max-width:100%;height:auto}label{display:block;
margin-top:.6rem}select,input,textarea{display:block;width:100%;box-sizing:border-box}
button,a{margin:.5rem 0;display:block}.zoom{border:0;background:none;cursor:zoom-in}
dialog{max-width:95vw;max-height:95vh}dialog div{overflow:auto;max-height:80vh}
dialog img{max-width:none}section{margin-bottom:2rem}
</style></head><body><h1>Blind experiment review</h1>
<p>Compare each output with the input and reference. Rate defects: 0 none,
1 minor, 2 major, 3 unusable. Every defect rating is required. Click an image
to inspect full resolution. Corrections, time and comments are optional.</p>
<p>Review records human judgments; it does not automatically select a model.
Keep the separate answer key private until review is complete.</p><form id="review">
"""

_SCRIPT = """<script>
"use strict";
const bindings = JSON.parse(document.getElementById("bindings").textContent);
const dialog = document.getElementById("full");
document.querySelectorAll(".zoom").forEach(button => button.addEventListener("click", () => {
  document.getElementById("full-image").src = button.dataset.full;
  dialog.showModal();
}));
document.getElementById("close").addEventListener("click", () => dialog.close());
document.getElementById("review").addEventListener("submit", event => {
  event.preventDefault();
  if (!event.target.reportValidity()) return;
  const votes = Array.from(document.querySelectorAll("[data-vote]"), panel => {
    const vote = {...bindings.votes[Number(panel.dataset.vote)], ratings: {}, comment: ""};
    panel.querySelectorAll("[data-field]").forEach(control => {
      const field = control.dataset.field;
      if (field === "comment") vote.comment = control.value;
      else if (control.value !== "") vote.ratings[field] = Number(control.value);
    });
    return vote;
  });
  const payload = {...bindings, votes};
  const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)],
                                         {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url; link.download = "review.json"; document.body.appendChild(link);
  link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
</script>"""
