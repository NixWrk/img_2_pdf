"""Disk-backed page storage to keep memory usage low."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import tempfile
import threading
import warnings
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from uniscan.io.loaders import (
    DEFAULT_MAX_INPUT_PIXELS,
    _validated_pixel_count,
    imread_unicode,
    imwrite_unicode,
)
from uniscan.io.atomic import replace_staged


_STORAGE_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
_PREVIEW_SIZE = (1920, 1080)
_THUMBNAIL_SIDE = 320
_PNG_END = b"\x00\x00\x00\x00IEND\xae\x42\x60\x82"


def _is_io_failure(exc: Exception) -> bool:
    # Pillow reports invalid images as OSError without an errno. A sharing
    # violation or disk error must not trigger replacement of a valid file.
    return (
        isinstance(exc, OSError)
        and exc.errno is not None
        and not isinstance(exc, FileNotFoundError)
    )


@dataclass(slots=True, frozen=True)
class PagePaths:
    """File paths for a single page entry on disk."""

    raw: Path
    original: Path
    current: Path
    preview_raw: Path
    preview_original: Path
    preview_current: Path
    thumb: Path

    def current_assets(self) -> tuple[Path, Path, Path]:
        return self.current, self.preview_current, self.thumb


@dataclass(slots=True, frozen=True)
class PreparedCurrent:
    current: Path
    digests: tuple[bytes, ...]


class PageStore:
    """Manage per-session page files (raw/original/current/previews/thumbnail)."""

    def __init__(
        self,
        root_dir: Path | None = None,
        *,
        keep_on_close: bool = False,
        session_id: str | None = None,
    ) -> None:
        base = (
            Path(root_dir)
            if root_dir is not None
            else Path(tempfile.gettempdir()) / "uniscan_cache"
        )
        self.session_id = (
            uuid4().hex if session_id is None else self._validate_session_id(session_id)
        )
        self.session_dir = base / self.session_id
        self.pages_dir = self.session_dir / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.keep_on_close = keep_on_close
        self._lock = threading.RLock()

    @classmethod
    def from_session_dir(cls, session_dir: Path) -> "PageStore":
        """Open an existing persistent session directory."""
        session_dir = Path(session_dir)
        if not session_dir.is_dir():
            raise ValueError(f"Session directory does not exist: {session_dir}")
        return cls(
            root_dir=session_dir.parent,
            keep_on_close=True,
            session_id=session_dir.name,
        )

    def paths_for_entry(self, entry_id: str) -> PagePaths:
        entry_id = self._validate_entry_id(entry_id)
        with self._lock:
            page_dir = self._recover_page_locked(entry_id)
            return self._paths_for_page_dir(page_dir)

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        """Return a canonical session ID or reject it before creating directories."""
        if not isinstance(session_id, str) or _STORAGE_ID_PATTERN.fullmatch(session_id) is None:
            raise ValueError("session_id must be exactly 32 lowercase hexadecimal characters")
        return session_id

    @staticmethod
    def _validate_entry_id(entry_id: str) -> str:
        """Return a canonical session entry ID or reject it before path creation."""
        if not isinstance(entry_id, str) or _STORAGE_ID_PATTERN.fullmatch(entry_id) is None:
            raise ValueError("entry_id must be exactly 32 lowercase hexadecimal characters")
        return entry_id

    def _page_directories(self, entry_id: str) -> tuple[Path, Path, Path]:
        entry_id = self._validate_entry_id(entry_id)
        return (
            self.pages_dir / entry_id,
            self.pages_dir / f".{entry_id}.stage",
            self.pages_dir / f".{entry_id}.backup",
        )

    @staticmethod
    def _paths_for_page_dir(page_dir: Path) -> PagePaths:
        return PagePaths(
            raw=page_dir / "raw.png",
            original=page_dir / "original.png",
            current=page_dir / "current.png",
            preview_raw=page_dir / "preview_raw.jpg",
            preview_original=page_dir / "preview_original.jpg",
            preview_current=page_dir / "preview_current.jpg",
            thumb=page_dir / "thumb.jpg",
        )

    @staticmethod
    def _read_image_file(path: Path) -> np.ndarray:
        image = imread_unicode(path, preserve_channels=True)
        if image is None:
            raise RuntimeError(f"Cannot read page image: {path}")
        return image

    def read_image(self, path: Path) -> np.ndarray:
        path = Path(path)
        with self._lock:
            if path.parent.parent == self.pages_dir and not path.parent.name.startswith("."):
                self._recover_page_locked(path.parent.name)
            return self._read_image_file(path)

    def write_image(self, path: Path, image: np.ndarray) -> None:
        with self._lock:
            self._atomic_image_write(path, image, kind="page image")

    @staticmethod
    def _atomic_image_write(path: Path, image: np.ndarray, *, kind: str) -> None:
        """Encode beside the destination, then atomically publish the complete file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Only the codec suffix is needed on the stage, even for a long target name.
        descriptor, stage_name = tempfile.mkstemp(prefix=".", suffix=path.suffix, dir=path.parent)
        stage = Path(stage_name)
        try:
            os.close(descriptor)
            if not imwrite_unicode(stage, image):
                raise RuntimeError(f"Cannot write {kind}: {path}")
            replace_staged(stage, path)
        finally:
            stage.unlink(missing_ok=True)

    @staticmethod
    def _display_size(size: tuple[int, int], max_width: int, max_height: int) -> tuple[int, int]:
        w, h = size
        scale = min(max_width / max(1, w), max_height / max(1, h), 1.0)
        return max(1, int(w * scale)), max(1, int(h * scale))

    def _resize_for_display(
        self,
        image: np.ndarray,
        *,
        max_width: int,
        max_height: int,
    ) -> np.ndarray:
        source_size = (image.shape[1], image.shape[0])
        size = self._display_size(source_size, max_width, max_height)
        preview = image
        if size != source_size:
            preview = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        if preview.ndim == 2:
            return cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        return preview

    def write_preview(
        self,
        path: Path,
        image: np.ndarray,
        *,
        max_width: int = _PREVIEW_SIZE[0],
        max_height: int = _PREVIEW_SIZE[1],
    ) -> None:
        preview = self._resize_for_display(image, max_width=max_width, max_height=max_height)
        self._atomic_image_write(path, preview, kind="page preview")

    def write_thumbnail(
        self, path: Path, image: np.ndarray, *, max_side: int = _THUMBNAIL_SIDE
    ) -> None:
        thumb = self._resize_for_display(image, max_width=max_side, max_height=max_side)
        self._atomic_image_write(path, thumb, kind="page thumbnail")

    def _write_page_set(
        self,
        page_dir: Path,
        *,
        raw_image: np.ndarray,
        warped_image: np.ndarray,
        current_image: np.ndarray,
    ) -> PagePaths:
        paths = self._paths_for_page_dir(page_dir)
        self._atomic_image_write(paths.raw, raw_image, kind="page image")
        self._atomic_image_write(paths.original, warped_image, kind="page image")
        self._atomic_image_write(paths.current, current_image, kind="page image")
        self.write_preview(paths.preview_raw, raw_image)
        self.write_preview(paths.preview_original, warped_image)
        self.write_preview(paths.preview_current, current_image)
        self.write_thumbnail(paths.thumb, current_image)
        return paths

    @staticmethod
    def _link_or_copy_file(source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)

    def _stage_page_set_update(
        self,
        existing: PagePaths,
        stage_dir: Path,
        *,
        raw_image: np.ndarray | None,
        original_image: np.ndarray | None,
        current_image: np.ndarray | None,
        display_repairs: frozenset[Path] = frozenset(),
    ) -> None:
        """A changed image invalidates its whole group. A bad JPEG only invalidates itself."""
        for source, image, displays in (
            (existing.raw, raw_image, (existing.preview_raw,)),
            (existing.original, original_image, (existing.preview_original,)),
            (existing.current, current_image, (existing.preview_current, existing.thumb)),
        ):
            target = stage_dir / source.name
            if image is None:
                self._link_or_copy_file(source, target)
            else:
                self._atomic_image_write(target, image, kind="page image")

            pixels = image
            for path in displays:
                target = stage_dir / path.name
                if image is None and path not in display_repairs:
                    self._link_or_copy_file(path, target)
                    continue
                if pixels is None:
                    pixels = self._read_image_file(source)
                if path == existing.thumb:
                    self.write_thumbnail(target, pixels)
                else:
                    self.write_preview(target, pixels)

    @staticmethod
    def _checked_exists(path: Path, *, directory: bool = False) -> bool:
        """Reject redirects and special files. Immutable snapshots may share a hard link."""
        try:
            info = path.lstat()
        except FileNotFoundError:
            return False
        expected = stat.S_ISDIR if directory else stat.S_ISREG
        if not expected(info.st_mode) or (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Unsafe page storage path: {path}")
        return True

    @staticmethod
    def _validated_png_size(path: Path) -> tuple[int, int]:
        """Validate all pixels and chunk checksums without making a second BGR buffer."""
        try:
            with path.open("rb") as stream, warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                with Image.open(stream, formats=("PNG",)) as png:
                    _validated_pixel_count(
                        png.size, source_name=path.name, max_pixels=DEFAULT_MAX_INPUT_PIXELS
                    )
                    # Decoding alone can miss bad IDAT checksums or a missing IEND.
                    png.verify()
                stream.seek(-len(_PNG_END), os.SEEK_END)
                if stream.read(len(_PNG_END)) != _PNG_END:
                    raise RuntimeError(f"Incomplete page image: {path}")
                # verify() checks the container, not the compressed pixels.
                with Image.open(stream, formats=("PNG",)) as png:
                    png.load()
                    return png.size
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            if _is_io_failure(exc):
                raise
            raise RuntimeError(f"Cannot read page image: {path}") from exc

    def _page_set_is_valid(self, page_dir: Path) -> bool:
        paths = self._paths_for_page_dir(page_dir)
        if not all(self._checked_exists(path) for path in astuple(paths)):
            return False
        try:
            self._validated_png_size(paths.raw)
            self._validated_png_size(paths.original)
            self._validated_png_size(paths.current)
        except RuntimeError:
            return False
        return True

    def _recover_page_locked(self, entry_id: str) -> Path:
        """Resolve an interrupted deterministic directory swap to one generation."""
        page_dir, stage_dir, backup_dir = self._page_directories(entry_id)
        self._checked_exists(self.session_dir, directory=True)
        self._checked_exists(self.pages_dir, directory=True)
        has_page = self._checked_exists(page_dir, directory=True)
        has_stage = self._checked_exists(stage_dir, directory=True)
        if self._checked_exists(backup_dir, directory=True):
            if has_page and self._page_set_is_valid(page_dir):
                # New generation was published; only backup cleanup was interrupted.
                shutil.rmtree(backup_dir, ignore_errors=True)
            else:
                # Publication did not complete (or the new generation is corrupt).
                shutil.rmtree(page_dir, ignore_errors=True)
                replace_staged(backup_dir, page_dir)
            shutil.rmtree(stage_dir, ignore_errors=True)
        elif has_stage:
            # Without a backup there is no committed update to finish.  The
            # manifest either references the intact target or no page yet.
            shutil.rmtree(stage_dir, ignore_errors=True)
        return page_dir

    def _replace_page_set_locked(
        self,
        entry_id: str,
        *,
        raw_image: np.ndarray | None,
        original_image: np.ndarray | None,
        current_image: np.ndarray | None,
        display_repairs: frozenset[Path] = frozenset(),
        restore_raw: bool = False,
    ) -> PagePaths:
        page_dir = self._recover_page_locked(entry_id)
        _page_dir, stage_dir, backup_dir = self._page_directories(entry_id)
        if not page_dir.is_dir():
            raise RuntimeError(f"Page does not exist: {entry_id}")
        shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.rmtree(backup_dir, ignore_errors=True)
        stage_dir.mkdir()
        try:
            existing = self._paths_for_page_dir(page_dir)
            if restore_raw:
                # Automatic splits archive only raw.png. Manual ones may
                # have cropped or processed derivatives. Reset both alike.
                new = self._paths_for_page_dir(stage_dir)
                self._link_or_copy_file(existing.raw, new.raw)
                shutil.copyfile(new.raw, new.original)
                shutil.copyfile(new.raw, new.current)
                pixels = self._read_image_file(new.raw)
                self.write_preview(new.preview_raw, pixels)
                shutil.copyfile(new.preview_raw, new.preview_original)
                shutil.copyfile(new.preview_raw, new.preview_current)
                self.write_thumbnail(new.thumb, pixels)
            else:
                self._stage_page_set_update(
                    existing,
                    stage_dir,
                    raw_image=raw_image,
                    original_image=original_image,
                    current_image=current_image,
                    display_repairs=display_repairs,
                )
            replace_staged(page_dir, backup_dir)
            try:
                replace_staged(stage_dir, page_dir)
            except Exception:
                replace_staged(backup_dir, page_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        finally:
            # If this is an ordinary exception (not process death), recover now.
            if backup_dir.exists():
                self._recover_page_locked(entry_id)
            shutil.rmtree(stage_dir, ignore_errors=True)
        return self._paths_for_page_dir(page_dir)

    def replace_page_set(
        self,
        entry_id: str,
        *,
        raw_image: np.ndarray | None = None,
        original_image: np.ndarray | None = None,
        current_image: np.ndarray | None = None,
    ) -> PagePaths:
        """Publish a complete page generation, recovering either side of a crash."""
        entry_id = self._validate_entry_id(entry_id)
        with self._lock:
            self._recover_page_locked(entry_id)
            return self._replace_page_set_locked(
                entry_id,
                raw_image=raw_image,
                original_image=original_image,
                current_image=current_image,
            )

    def add_page(
        self,
        entry_id: str,
        raw_image: np.ndarray,
        warped_image: np.ndarray | None = None,
    ) -> PagePaths:
        """
        Persist a page to disk.

        `raw_image` is the immutable source. `warped_image` is the rectified
        result (after document detection / UVDoc). If `warped_image` is None,
        the raw image is used for both (no rectification was applied).
        """
        entry_id = self._validate_entry_id(entry_id)
        if warped_image is None:
            warped_image = raw_image
        with self._lock:
            page_dir, stage_dir, backup_dir = self._page_directories(entry_id)
            self._recover_page_locked(entry_id)
            if page_dir.exists():
                raise RuntimeError(f"Page already exists: {entry_id}")
            shutil.rmtree(stage_dir, ignore_errors=True)
            shutil.rmtree(backup_dir, ignore_errors=True)
            try:
                self._write_page_set(
                    stage_dir,
                    raw_image=raw_image,
                    warped_image=warped_image,
                    current_image=warped_image,
                )
                # A manifest can only ever observe no page or a complete page set.
                replace_staged(stage_dir, page_dir)
            finally:
                shutil.rmtree(stage_dir, ignore_errors=True)
            return self._paths_for_page_dir(page_dir)

    def prepare_page(
        self, job_dir: Path, entry_id: str, raw: np.ndarray, original: np.ndarray
    ) -> PagePaths:
        """Encode a complete new page in a private job directory, outside the live store."""
        stage = job_dir / self._validate_entry_id(entry_id)
        stage.mkdir()
        return self._write_page_set(
            stage, raw_image=raw, warped_image=original, current_image=original
        )

    def prepare_spread(self, job_dir: Path, entry_id: str, image: np.ndarray) -> Path:
        """Store the input once, before either half's geometry or cleanup."""
        stage = job_dir / self._validate_entry_id(entry_id)
        stage.mkdir()
        raw = self._paths_for_page_dir(stage).raw
        self._atomic_image_write(raw, image, kind="spread source")
        return raw

    def check_raw(self, entry_id: str, digest: str | None = None) -> None:
        """Cheap availability check for commands, content verification before replacing."""
        with self.locked_page_paths(entry_id) as paths:
            if not self._checked_exists(paths.raw) or not paths.raw.stat().st_size:
                raise ValueError(f"Missing spread image: {entry_id}")
            if digest is not None and self.image_digest(paths.raw) != digest:
                raise ValueError(f"Spread image has changed: {entry_id}")

    def restore_spread(self, entry_id: str, digest: str) -> PagePaths:
        """Promote a hidden raw image to a full page, keeping its encoded bytes intact."""
        with self.locked_page_paths(entry_id) as paths:
            self.check_raw(entry_id, digest)
            self._validated_png_size(paths.raw)
            return self._replace_page_set_locked(
                entry_id, raw_image=None, original_image=None, current_image=None, restore_raw=True
            )

    @staticmethod
    def _check_staged_files(job_dir: Path, entry_id: str, files: tuple[Path, ...]) -> None:
        prepared = job_dir / entry_id
        if prepared.resolve() != job_dir.absolute() / entry_id:
            raise ValueError(f"Invalid staged page directory: {prepared}")
        if set(prepared.iterdir()) != set(files):
            raise ValueError(f"Incomplete staged page: {entry_id}")
        for path in files:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size == 0 or info.st_nlink != 1:
                raise ValueError(f"Invalid staged page asset: {path}")

    @staticmethod
    def _file_digest(path: Path) -> bytes:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()

    @classmethod
    def image_digest(cls, path: Path, *, verify_png: bool = False) -> str:
        if verify_png:
            cls._validated_png_size(path)
        return cls._file_digest(path).hex()

    def prepare_current(self, directory: Path, pixels: np.ndarray) -> PreparedCurrent:
        """Encode and seal just the assets changed by processing, in worker-owned storage."""
        directory.mkdir()
        paths = self._paths_for_page_dir(directory)
        self._atomic_image_write(paths.current, pixels, kind="processed image")
        self.write_preview(paths.preview_current, pixels)
        self.write_thumbnail(paths.thumb, pixels)
        return PreparedCurrent(
            paths.current, tuple(self._file_digest(p) for p in paths.current_assets())
        )

    def adopt_current(self, entry_id: str, prepared: PreparedCurrent, job_dir: Path) -> None:
        """Install verified current assets inside an owner-managed processing transaction."""
        staged = self._paths_for_page_dir(job_dir / self._validate_entry_id(entry_id))
        if prepared.current != staged.current:
            raise ValueError(
                f"Staged processing result belongs to a different page or job: {entry_id}"
            )
        sources = staged.current_assets()
        self._check_staged_files(job_dir, entry_id, sources)
        if tuple(self._file_digest(p) for p in sources) != prepared.digests:
            raise ValueError(f"Staged processing assets have changed: {entry_id}")
        with self.locked_page_paths(entry_id) as live:
            if live.current.parent.resolve() != self.pages_dir.resolve() / entry_id:
                raise ValueError(f"Invalid page directory: {live.current.parent}")
            for source, target in zip(sources, live.current_assets(), strict=True):
                replace_staged(source, target)

    def adopt_page(
        self, job_dir: Path, entry_id: str, *, spread_digest: str | None = None
    ) -> PagePaths:
        """Publish the new page by rename after checking the worker's complete file set."""
        target, stage, backup = self._page_directories(entry_id)
        prepared = job_dir / entry_id
        expected = self._paths_for_page_dir(prepared)
        with self._lock:
            if any(os.path.lexists(path) for path in (target, stage, backup)):
                raise RuntimeError(f"Page already exists: {entry_id}")
            if spread_digest is None:
                self._check_staged_files(job_dir, entry_id, astuple(expected))
            else:
                self._check_staged_files(job_dir, entry_id, (expected.raw,))
                if self.image_digest(expected.raw) != spread_digest:
                    raise ValueError(f"Staged spread image has changed: {entry_id}")
            os.rename(prepared, target)
            return self._paths_for_page_dir(target)

    def remove_page(self, entry_id: str) -> None:
        entry_id = self._validate_entry_id(entry_id)
        with self._lock:
            for page_dir in self._page_directories(entry_id):
                shutil.rmtree(page_dir, ignore_errors=True)

    def prune_pages(self, live_entry_ids: set[str]) -> None:
        """Remove pages only after a manifest no longer references them."""
        live_entry_ids = {self._validate_entry_id(entry_id) for entry_id in live_entry_ids}
        with self._lock:
            for entry_id in live_entry_ids:
                self._recover_page_locked(entry_id)
            for page_dir in self.pages_dir.iterdir():
                if not page_dir.is_dir():
                    continue
                if page_dir.name.startswith("."):
                    if page_dir.name.endswith((".stage", ".backup")):
                        shutil.rmtree(page_dir, ignore_errors=True)
                    continue
                if page_dir.name not in live_entry_ids:
                    shutil.rmtree(page_dir, ignore_errors=True)

    def ensure_derived_assets(self, paths: PagePaths) -> None:
        """Rebuild disposable previews after an interrupted write or old session restore."""
        self.repair_page_assets(paths.raw.parent.name)

    @staticmethod
    def _valid_display_file(path: Path, size: tuple[int, int]) -> bool:
        try:
            with Image.open(path, formats=("JPEG",)) as preview:
                if preview.size != size or preview.mode != "RGB":
                    return False
                # JPEG headers can survive a truncated scan. Decode at the expected size.
                preview.load()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            if _is_io_failure(exc):
                raise
            return False
        return True

    def repair_page_assets(self, entry_id: str) -> tuple[PagePaths, bool]:
        """Validate one generation, returning whether current fell back to original."""
        entry_id = self._validate_entry_id(entry_id)
        with self._lock:
            page_dir = self._recover_page_locked(entry_id)
            paths = self._paths_for_page_dir(page_dir)
            for path in astuple(paths):
                self._checked_exists(path)

            raw_size = self._validated_png_size(paths.raw)
            original_size = self._validated_png_size(paths.original)
            try:
                current_size = self._validated_png_size(paths.current)
            except RuntimeError:
                # A replacement current always needs both of its own derivatives.
                current_size = None

            displays = (
                (paths.preview_raw, raw_size, _PREVIEW_SIZE),
                (paths.preview_original, original_size, _PREVIEW_SIZE),
                (paths.preview_current, current_size, _PREVIEW_SIZE),
                (paths.thumb, current_size, (_THUMBNAIL_SIDE, _THUMBNAIL_SIDE)),
            )
            repairs = frozenset(
                path
                for path, size, bounds in displays
                if size is not None
                and not self._valid_display_file(path, self._display_size(size, *bounds))
            )
            current_rebuilt = current_size is None
            if not repairs and not current_rebuilt:
                return paths, False

            paths = self._replace_page_set_locked(
                entry_id,
                raw_image=None,
                original_image=None,
                current_image=self._read_image_file(paths.original) if current_rebuilt else None,
                display_repairs=repairs,
            )
            return paths, current_rebuilt

    @contextmanager
    def locked_page_paths(self, entry_id: str):
        """Recover an interrupted page swap and hold it stable while restoring assets."""
        with self._lock:
            yield self.paths_for_entry(entry_id)

    def snapshot_image(self, source: Path, destination: Path) -> Path:
        """Create an immutable hard-link/copy snapshot of one committed image."""
        source = Path(source)
        destination = Path(destination)
        with self._lock:
            if source.parent.parent == self.pages_dir:
                self._recover_page_locked(source.parent.name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
        return destination

    def close(self) -> None:
        with self._lock:
            if self.keep_on_close:
                return
            shutil.rmtree(self.session_dir, ignore_errors=True)

    def discard(self) -> None:
        """Remove the session directory even for persistent stores."""
        with self._lock:
            shutil.rmtree(self.session_dir, ignore_errors=True)
