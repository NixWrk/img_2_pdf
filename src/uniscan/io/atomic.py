"""Publish a staged file or directory without repeating the write."""

import os
import time
from pathlib import Path


def replace_staged(source: Path, target: Path) -> None:
    """Keep the old generation intact during brief Windows sharing conflicts."""
    for delay in (0.01, 0.02):
        try:
            os.replace(source, target)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            time.sleep(delay)
    os.replace(source, target)
