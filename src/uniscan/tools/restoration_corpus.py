"""Small paired blur pilot; synthetic controls cannot select a production model."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from uniscan.io import imwrite_unicode
from uniscan.tools.standard_geometry import sha256_file


def generate_restoration_corpus(output_dir: Path, *, seed: int = 20261003) -> Path:
    root = Path(output_dir)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Restoration corpus directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    reference = np.full((192, 256, 3), (239, 243, 247), np.uint8)
    for index, text in enumerate(
        (
            "SCAN 2026: 0123456789",
            "A+B=17; x/y=0.125",
            "Original text, NOT guesses",
            "Fine strokes & punctuation.",
        )
    ):
        cv2.putText(
            reference,
            text,
            (8, 22 + 24 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (25, 25, 25),
            1,
            cv2.LINE_AA,
        )
    for x in range(12, 176, 32):
        cv2.line(reference, (x, 115), (x, 181), (65, 65, 65), 1)
    for y in range(115, 182, 22):
        cv2.line(reference, (12, y), (172, y), (65, 65, 65), 1)
    cv2.circle(reference, (212, 145), 26, (40, 60, 180), 2, cv2.LINE_AA)
    cv2.putText(reference, "KEEP", (190, 149), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 50, 30), 1)
    cases = []
    conditions = [
        ("clean", 0, 0),
        ("mild-blur", 0.65, 0),
        ("blur", 1.1, 0),
        ("strong-blur", 1.8, 0),
        ("blur-noise", 1.1, 2),
        ("blank", 0, 0),
    ]
    for index, (category, sigma, noise) in enumerate(conditions):
        clean = reference.copy() if category != "blank" else np.full_like(reference, 243)
        distorted = cv2.GaussianBlur(clean, (0, 0), sigma) if sigma else clean.copy()
        if noise:
            distorted = (
                np.clip(distorted.astype(float) + rng.normal(0, noise, distorted.shape), 0, 255)
                .round()
                .astype(np.uint8)
            )
        for kind, image in (("inputs", distorted), ("references", clean)):
            (root / kind).mkdir(exist_ok=True)
            if not imwrite_unicode(root / kind / f"{index:03d}.png", image):
                raise RuntimeError("Cannot write restoration corpus")
        cases.append(
            {
                "id": f"blur-{index:03d}",
                "category": category,
                "input": f"inputs/{index:03d}.png",
                "reference": f"references/{index:03d}.png",
                "output": f"{index:03d}.png",
                "weight": 1,
                "inputSha256": sha256_file(root / f"inputs/{index:03d}.png"),
                "referenceSha256": sha256_file(root / f"references/{index:03d}.png"),
                "generationTruth": {"gaussianSigma": sigma, "noiseStdDev": noise},
            }
        )
    manifest = {
        "schemaVersion": 1,
        "corpusVersion": "synthetic-blur-pilot-v1",
        "task": "restoration",
        "metricWeights": {"ssim": 0.45, "edgeF1": 0.3, "psnr": 0.25},
        "cases": cases,
        "provenance": {
            "type": "synthetic",
            "seed": seed,
            "generator": "uniscan.tools.restoration_corpus",
            "version": 1,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "limitations": "Six small synthetic English pages, not camera scans or a holdout. "
            "Blur/noise destroy information; no claim of uniquely recoverable text. "
            "Cyrillic, photographs, geometry and real lighting are untested.",
        },
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path
