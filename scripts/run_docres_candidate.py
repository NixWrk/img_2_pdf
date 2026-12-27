"""Generate DocRes tournament outputs using an existing external runtime.

Example (run wrapper from UniScan's environment):
  python scripts/run_docres_candidate.py --corpus CORPUS --output OUTPUT \
    --repo J:/models/DocRes --python J:/runtimes/docres/python.exe \
    --checkpoint J:/models/docres.pkl --expected-checkpoint-sha256 SHA256

No dependencies or checkpoints are downloaded. The selected external Python
must already support the official inference.py and its dependencies. On Windows,
use ASCII full output/repository/checkpoint paths for upstream OpenCV I/O.
Failures retain logs but do not publish candidate.json. Score completed outputs
with the existing model tournament separately. Each latency includes a fresh
Python process and model initialization. --expected-code-sha256 optionally pins
the code-tree digest documented by run_docres_candidate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from uniscan.tools.docres_candidate import TASKS, run_docres_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--expected-code-sha256")
    parser.add_argument("--task", choices=TASKS, default="deshadowing")
    parser.add_argument("--timeout-seconds", type=float, default=300)
    args = parser.parse_args()
    path = run_docres_candidate(
        args.corpus,
        args.output,
        args.repo,
        args.python,
        args.checkpoint,
        args.expected_checkpoint_sha256,
        task=args.task,
        timeout_seconds=args.timeout_seconds,
        expected_code_sha256=args.expected_code_sha256,
        on_progress=lambda current, total, case_id: print(
            f"DocRes {current}/{total}: {case_id}", flush=True
        ),
    )
    print(path)


if __name__ == "__main__":
    main()
