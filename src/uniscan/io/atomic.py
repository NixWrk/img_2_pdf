"""Publish a staged file or directory without repeating the write."""

import os
import time
from pathlib import Path


def replace_staged(source: Path, target: Path) -> None:
    """Keep the old generation intact during brief Windows sharing conflicts."""
    _publish(source, target, os.replace, (0.01, 0.02))


def publish_new_directory(source: Path, target: Path) -> None:
    """Retry a transient directory lock without replacing an existing proof set."""

    def publish(folder, destination):
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Choose a new folder for the proofs: {destination}")
        folder.rename(destination)

    _publish(source, target, publish, (0.02, 0.05, 0.1, 0.2, 0.4))


def _publish(source, target, operation, delays):
    for delay in delays:
        try:
            operation(source, target)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            time.sleep(delay)
    operation(source, target)
