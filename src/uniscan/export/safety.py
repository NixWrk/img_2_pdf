"""Source provenance and final-path checks shared by export entry points."""

from __future__ import annotations

import json
import os
import stat
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from uniscan.io.atomic import replace_staged


_SOURCE_FILE = "imported_sources.json"
_registration_lock = threading.Lock()


def require_pdf_path(path: Path) -> Path:
    """The selected name is final. In particular, never turn draft.v2 into draft.pdf."""
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Choose a filename ending in .pdf: {path}")
    return path


def _read_sources(state_dir: Path) -> dict[str, list[int]]:
    metadata = state_dir / _SOURCE_FILE
    try:
        if metadata.is_symlink():
            raise ValueError("Invalid source metadata path")
        payload = json.loads(metadata.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}  # Older sessions did not record source names.
    except ValueError as exc:
        raise ValueError(f"Cannot verify imported originals: {metadata}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schemaVersion") != 1
        or not isinstance(payload.get("sources"), dict)
        or any(
            not Path(name).is_absolute()
            or not isinstance(identity, list)
            or len(identity) != 2
            or not all(type(number) is int for number in identity)
            for name, identity in payload["sources"].items()
        )
    ):
        raise ValueError(f"Cannot verify imported originals: {metadata}")
    return payload["sources"]


def register_import_sources(
    state_dir: Path, paths: Iterable[Path], *, write_json: Callable[[Path, dict], None]
) -> None:
    """Persist before decoding. Serialize concurrent imports within the same controller."""
    additions = {}
    for path in paths:
        try:
            info = path.stat()
            identity = [info.st_dev, info.st_ino]
        except FileNotFoundError:
            identity = [0, 0]  # The file can appear between registration and decoding.
        additions[str(path.absolute())] = identity
        additions[str(path.resolve())] = identity
    if additions:
        with _registration_lock:
            sources = _read_sources(state_dir)
            sources.update(additions)
            write_json(state_dir / _SOURCE_FILE, {"schemaVersion": 1, "sources": sources})


def protect_originals(
    state_dir: Path,
    output: Path,
    *,
    directory: bool = False,
    members: Iterable[tuple[int, ...]] = (),
) -> None:
    """Check the whole replaceable tree, including pages owned by a previous export."""
    if directory and state_dir.is_relative_to(output):
        raise ValueError(f"Cannot replace the UniScan state directory or its parent: {output}")
    if any(
        output.is_relative_to(state_dir / root)
        for root in ("sessions", "documents", "jobs", "stage_cache")
    ):
        raise ValueError(f"Cannot export into UniScan working storage: {output}")
    sources = _read_sources(state_dir)
    if any(Path(name).is_relative_to(output) for name in sources):
        raise ValueError(f"Cannot replace an imported original or its parent directory: {output}")
    if directory:
        # A previous export's owned pages can be renamed or linked imports.
        identities = {(dev, ino) for dev, ino in sources.values() if ino}
        if any(member[:2] in identities for member in members):
            raise ValueError(f"Cannot replace an imported original inside: {output}")
    elif output.exists():
        info = output.stat()
        if info.st_ino and [info.st_dev, info.st_ino] in sources.values():
            raise ValueError(f"Cannot replace an imported original: {output}")


def _pdf_revision(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError(f"PDF output must be a regular file without links: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class PdfTarget:
    """Consent applies only to the file observed when the export was requested."""

    path: Path
    revision: tuple[int, ...] | None
    overwrite: bool

    @classmethod
    def select(cls, path: Path, *, overwrite: bool) -> PdfTarget:
        return cls(path, _pdf_revision(require_pdf_path(path)), overwrite is True)

    def publish(self, staged: Path) -> None:
        if self.revision is not None and not self.overwrite:
            raise FileExistsError(f"Confirm replacement or choose a new PDF filename: {self.path}")
        if (
            self.path.parent.resolve() != self.path.parent
            or _pdf_revision(self.path) != self.revision
        ):
            raise ValueError(
                f"PDF output changed during export. Choose the file again: {self.path}"
            )
        if self.revision is not None:
            replace_staged(staged, self.path)
        elif os.name == "nt":
            # Windows rename fails atomically if another writer creates the destination.
            os.rename(staged, self.path)
        else:
            # POSIX rename would replace it. The caller cleans up the staging link.
            os.link(staged, self.path)
