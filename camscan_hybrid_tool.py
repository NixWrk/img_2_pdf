#!/usr/bin/env python3
"""Compatibility launcher for the package-based UniScan application."""

from __future__ import annotations

import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if not (SRC_ROOT / "uniscan" / "__init__.py").is_file():
    raise SystemExit(f"Missing UniScan source package in {SRC_ROOT}")

# An editable install may have already added src *after* an older wheel.
if str(SRC_ROOT) in sys.path:
    sys.path.remove(str(SRC_ROOT))
sys.path.insert(0, str(SRC_ROOT))

from uniscan.cli import main  # noqa: E402


if __name__ == "__main__":
    # DocShadow starts a fresh interpreter with python -m uniscan.
    os.environ["PYTHONPATH"] = str(SRC_ROOT)
    os.environ["PYTHONSAFEPATH"] = "1"
    raise SystemExit(main())
