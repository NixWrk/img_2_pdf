"""GPU-only adapter for the author's DocDiff notebook, in an external Python.

Official API: https://github.com/Royalvice/DocDiff/blob/main/demo/inference.ipynb
Does not use seal-removal weights, resize inputs, train, or change production defaults.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uniscan.tools.model_tournament import (  # noqa: E402
    load_model_tournament_manifest,
    model_tournament_manifest_identity_sha256,
    _safe_relative_path,
)
from uniscan.tools.standard_geometry import sha256_file  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--init-sha256", required=True)
    parser.add_argument("--denoiser-sha256", required=True)
    parser.add_argument(
        "--code-sha256",
        required=True,
        help="SHA256 of compact sorted relative *.py -> file SHA256 JSON.",
    )
    parser.add_argument("--seed", type=int, default=20261003)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if ".venv" in {part.lower() for part in Path(sys.executable).parts}:
        raise ValueError("Use an external Python environment, not the desktop .venv")
    if not 21 <= args.steps <= 1000:
        raise ValueError(
            "Linear diffusion steps must be 21..1000 so beta stays below1; use100 for the author baseline"
        )
    repo, corpus, output = (
        args.repo.resolve(strict=True),
        args.corpus.resolve(strict=True),
        args.output.resolve(),
    )
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in (repo, corpus)):
        raise ValueError("Output must be separate from corpus and upstream checkout")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Candidate output directory must be empty")
    weights = {"init": repo / "checksave/init.pth", "denoiser": repo / "checksave/denoiser.pth"}
    hashes = {name: sha256_file(path) for name, path in weights.items()}
    for name in weights:
        expected = getattr(args, f"{name}_sha256").lower()
        if len(expected) != 64 or hashes[name] != expected:
            raise ValueError(f"DocDiff {name} weight SHA256 mismatch")
    code_files = {
        path.relative_to(repo).as_posix(): sha256_file(path) for path in sorted(repo.rglob("*.py"))
    }
    code_hash = hashlib.sha256(
        json.dumps(code_files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if code_hash != args.code_sha256.lower():
        raise ValueError("DocDiff code SHA256 mismatch")
    manifest = load_model_tournament_manifest(corpus)
    # Import upstream code only after all source and checkpoint pins are checked.
    import cv2
    import numpy as np

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torch.nn.functional as functional
    from uniscan.io import imread_unicode, imwrite_unicode

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Author DocDiff source has CUDA tensors at import; this adapter requires CUDA"
        )
    sys.path.insert(0, str(repo))
    from model.DocDiff import DocDiff
    from schedule.diffusionSample import GaussianDiffusion
    from schedule.schedule import Schedule

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    network = (
        DocDiff(
            input_channels=6, output_channels=3, n_channels=32, ch_mults=[1, 2, 3, 4], n_blocks=1
        )
        .cuda()
        .eval()
    )
    network.init_predictor.load_state_dict(
        torch.load(weights["init"], map_location="cpu", weights_only=True)
    )
    network.denoiser.load_state_dict(
        torch.load(weights["denoiser"], map_location="cpu", weights_only=True)
    )
    sampler = (
        GaussianDiffusion(network.denoiser, args.steps, Schedule("linear", args.steps))
        .cuda()
        .eval()
    )
    output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for index, case in enumerate(manifest["cases"]):
        source_path = _safe_relative_path(corpus, case["input"], field="DocDiff input")
        image = imread_unicode(source_path)
        if image is None:
            raise ValueError(f"Cannot decode input: {source_path}")
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).float()[None].cuda() / 255
        tensor = functional.pad(tensor, (0, (-width) % 8, 0, (-height) % 8), mode="replicate")
        torch.manual_seed(args.seed + index)
        torch.cuda.manual_seed_all(args.seed + index)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = perf_counter()
        with torch.inference_mode():
            prediction = network.init_predictor(tensor, 0)
            with redirect_stdout(io.StringIO()):
                residual = sampler(torch.randn_like(tensor), prediction, "True")
            restored = (prediction + residual).clamp(0, 1)[0, :, :height, :width]
            if not torch.isfinite(restored).all():
                raise RuntimeError("DocDiff returned non-finite output; candidate is incomplete")
        torch.cuda.synchronize()
        latency = (perf_counter() - started) * 1000
        peak = torch.cuda.max_memory_allocated()
        pixels = (restored.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        if image.ndim == 2:
            pixels = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        relative = f"{index:05d}.png"
        path = output / relative
        if not imwrite_unicode(path, pixels):
            raise RuntimeError(f"Cannot write output: {path}")
        outputs[case["id"]] = {
            "path": relative,
            "latencyMs": latency,
            "inputSha256": sha256_file(source_path),
            "outputSha256": sha256_file(path),
            "cudaPeakAllocatedBytes": peak,
            "seed": args.seed + index,
        }
        print(
            f"DocDiff {index + 1}/{len(manifest['cases'])}: {case['id']} {latency:.0f} ms",
            flush=True,
        )
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    metadata = {
        "schemaVersion": 1,
        "name": "docdiff-native",
        "license": "MIT-code; author published restoration weights",
        "delivery": "external-experiment",
        "modelIdentity": json.dumps(hashes, sort_keys=True),
        "sourceManifestSha256": sha256_file(corpus / "manifest.json"),
        "sourceManifestIdentitySha256": model_tournament_manifest_identity_sha256(manifest),
        "codeSha256": code_hash,
        "codeFiles": code_files,
        "outputs": outputs,
        "sourceRevision": revision.stdout.strip() if revision.returncode == 0 else None,
        "adapterSha256": sha256_file(Path(__file__)),
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "steps": args.steps,
            "schedule": "linear",
            "sampler": "author GaussianDiffusion pre_ori=True, float32 eval",
            "seed": args.seed,
            "preprocessing": "native RGB; replicate pad right/bottom to multiple of8; crop padding",
            "timing": "GPU-synchronized sampling; excludes startup, decode, upload and file write",
            "memory": "CUDA allocated peak per case; includes resident model, excludes driver/reserved/system",
        },
    }
    path = output / "candidate.json"
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
