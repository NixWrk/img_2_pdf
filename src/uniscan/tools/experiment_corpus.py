"""Small synthetic lighting experiments, not a real-world benchmark.

Images are BGR uint8 PNGs (decoded RGB colours are preserved). Distortion is
round(reference * scalar illumination), with no resampling or additive noise.
Positive fields are invertible before quantization, not exactly invertible after
8-bit rounding. The blackout case explicitly destroys information. References
and generation truth are evaluator-only: runners must read only ``case.input``
and write ``case.output`` beneath a separate candidate root.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


GENERATOR_VERSION = "1"
_WIDTH, _HEIGHT = 480, 360
# Stable, independent identifiers; neither input names nor reference names encode
# a processing recipe. The final item is a separate information-loss diagnostic.
_CASES = (
    ("lighting-01", "flat-text", "text", "identity"),
    ("lighting-02", "shaded-gradient", "text", "gradient"),
    ("lighting-03", "spine-shadow", "text", "spine"),
    ("lighting-04", "hard-shadow", "text", "hard"),
    ("lighting-05", "colored-paper", "paper", "gradient"),
    ("lighting-06", "colored-small-marks", "marks", "gradient"),
    ("lighting-07", "colored-seal", "seal", "identity"),
    ("lighting-08", "photograph-panel-text", "photo", "spine"),
    ("lighting-09", "table-fine-lines", "table", "hard"),
    ("lighting-10", "sparse-control", "sparse", "gradient"),
    ("lighting-11", "blank-control", "blank", "identity"),
    ("lighting-12", "unrecoverable-blackout", "text", "blackout"),
)


def _illumination(kind: str) -> np.ndarray:
    """Evaluator truth; deliberately not emitted as a runner input asset."""
    y, x = np.mgrid[:_HEIGHT, :_WIDTH].astype(np.float64)
    if kind == "identity":
        return np.ones((_HEIGHT, _WIDTH), dtype=np.float64)
    if kind == "gradient":
        return 0.55 + 0.30 * x / (_WIDTH - 1) + 0.15 * y / (_HEIGHT - 1)
    if kind == "spine":
        return 1.0 - 0.65 * np.exp(-0.5 * ((x - 80.0) / 42.0) ** 2)
    if kind in {"hard", "blackout"}:
        shadow = (x > 180 + 0.30 * y) & (x < 340 + 0.15 * y)
        return np.where(shadow, 0.45 if kind == "hard" else 0.0, 1.0)
    raise ValueError(f"Unknown illumination: {kind}")


def _reference(content: str, rng: np.random.Generator) -> np.ndarray:
    paper = (205, 228, 240) if content == "paper" else (240, 240, 240)
    image = np.full((_HEIGHT, _WIDTH, 3), paper, dtype=np.uint8)
    ink = (32, 32, 32)
    if content == "blank":
        return image
    if content == "sparse":
        cv2.putText(image, "7", (38, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, 1)
        cv2.circle(image, (398, 294), 2, (42, 84, 190), -1)
        return image

    token = int(rng.integers(1000, 9999))
    cv2.putText(
        image, f"LIGHTING / {token}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, 1, cv2.LINE_AA
    )
    rows = 3 if content in {"photo", "table"} else 9
    for row in range(rows):
        cv2.putText(
            image,
            f"Row {row + 1:02d}: paired clean page 0123",
            (25, 75 + row * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            ink,
            1,
            cv2.LINE_AA,
        )

    if content in {"marks", "seal"}:
        # Distinct blue, green and red marks; never whiten or desaturate truth.
        for x, color in zip((40, 80, 120), ((190, 55, 45), (45, 160, 60), (45, 50, 195))):
            cv2.rectangle(image, (x, 310), (x + 8, 318), color, -1)
        if content == "seal":
            cv2.circle(image, (390, 275), 36, (45, 50, 195), 2, cv2.LINE_AA)
            cv2.putText(
                image,
                "OK",
                (370, 281),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (45, 50, 195),
                2,
                cv2.LINE_AA,
            )
    elif content == "table":
        for x in range(25, 456, 86):
            cv2.line(image, (x, 150), (x, 325), ink, 1)
        for y in range(150, 326, 25):
            cv2.line(image, (25, y), (455, y), ink, 1)
        for row in range(6):
            cv2.putText(
                image,
                f"{row + 1}    12.50     7     87.50",
                (32, 169 + row * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                ink,
                1,
                cv2.LINE_AA,
            )
    elif content == "photo":
        # Synthetic textured landscape panel, not a photograph or external asset.
        y, x = np.mgrid[:170, :400]
        noise = rng.integers(-10, 11, size=(170, 400))
        panel = np.stack(
            (130 + y * 0.15 + noise, 100 + x * 0.12 + noise, 70 + y * 0.25 + noise), axis=-1
        ).astype(np.uint8)
        cv2.circle(panel, (320, 42), 23, (95, 185, 225), -1, cv2.LINE_AA)
        cv2.fillPoly(panel, [np.array([[0, 170], [100, 65], [210, 170]])], (65, 95, 75))
        cv2.fillPoly(panel, [np.array([[130, 170], [275, 78], [399, 170]])], (85, 120, 90))
        image[150:320, 40:440] = panel
    return image


def _write_png(path: Path, image: np.ndarray) -> str:
    success, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not success:
        raise OSError(f"Cannot encode corpus image: {path}")
    data = encoded.tobytes()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def generate_experiment_corpus(output_dir: Path, *, seed: int = 20261003) -> Path:
    """Write 12 paired cases into a new or empty directory; return manifest.json.

    Repeated runs with the same seed and NumPy/OpenCV runtime are byte identical,
    independent of destination. A nonempty directory (including hidden entries)
    is refused before any writes. No candidate outputs are generated.
    """
    root = Path(output_dir)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError(f"Corpus output directory must be empty: {root}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    rng = np.random.Generator(np.random.PCG64(seed))
    root.mkdir(parents=True, exist_ok=True)
    (root / "inputs").mkdir()
    (root / "references").mkdir()
    cases = []
    for case_id, category, content, kind in _CASES:
        reference = _reference(content, rng)
        field = _illumination(kind)
        # Attenuation only, max reference 240: no saturation clipping is needed.
        distorted = np.rint(reference.astype(np.float64) * field[..., None]).astype(np.uint8)
        input_name = f"inputs/{case_id}.png"
        reference_name = f"references/{case_id}.png"
        cases.append(
            {
                "id": case_id,
                "category": category,
                "input": input_name,
                "reference": reference_name,
                "output": f"{case_id}.png",
                "inputSha256": _write_png(root / input_name, distorted),
                "referenceSha256": _write_png(root / reference_name, reference),
                "weight": 1.0,
                "generationTruth": {
                    "content": content,
                    "illumination": kind,
                    "noop": kind == "identity",
                    "minIllumination": float(field.min()),
                    "maxIllumination": float(field.max()),
                    "saturationClippedSamples": 0,
                    "zeroIlluminationPixels": int(np.count_nonzero(field == 0)),
                    "recoverability": "information-lost"
                    if kind == "blackout"
                    else "identity"
                    if kind == "identity"
                    else "bounded-quantization",
                    "inverseMaxAbsoluteError": None
                    if kind == "blackout"
                    else 0.0
                    if kind == "identity"
                    else float(0.5 / field.min() + 0.5),
                },
            }
        )
    manifest = {
        "schemaVersion": 1,
        "corpusVersion": "synthetic-lighting-v1",
        "task": "lighting",
        "metricWeights": {"ssim": 0.45, "edgeF1": 0.30, "psnr": 0.25},
        "provenance": {
            "type": "synthetic",
            "generator": "uniscan.tools.experiment_corpus",
            "generatorVersion": GENERATOR_VERSION,
            "seed": seed,
            "numpyVersion": np.__version__,
            "opencvVersion": cv2.__version__,
            "randomGenerator": "PCG64",
            "imageSize": [_WIDTH, _HEIGHT],
            "distortion": "uint8(rint(reference * scalar illumination)); BGR channels",
            "limitations": [
                "Small synthetic experiment, not a real-world benchmark or model-quality claim.",
                "Positive illumination is invertible only before 8-bit quantization; inverse bounds "
                "assume the known field, not that a model can infer it from an input.",
                "No camera response, geometry, blur, sensor noise, JPEG artifacts or real photos.",
                "PNG bytes and drawing may vary across NumPy/OpenCV versions.",
                "Blackout is a separate information-loss diagnostic; do not claim recoverability "
                "from its reference or use it as evidence of reversible lighting correction.",
            ],
        },
        "runnerPolicy": {
            "referenceLeak": False,
            "allowedImageField": "input",
            "candidateOutputRoot": "separate-directory",
            "evaluationOnly": ["reference", "referenceSha256", "generationTruth"],
            "requirement": "Runner must never read references or generation truth. This manifest "
            "documents the contract; filesystem isolation must be enforced by runner.",
        },
        "unrecoverableCases": [
            {
                "id": "lighting-12",
                "reason": "Zero illumination erases text and paper values in the shadow.",
            }
        ],
        "cases": cases,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    )
    return manifest_path
