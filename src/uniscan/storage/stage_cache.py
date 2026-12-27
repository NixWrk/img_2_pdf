"""Atomic bounded disk cache for deterministic document-processing stages."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
from uuid import uuid4
from zipfile import BadZipFile

import cv2
import numpy as np

from uniscan.io.atomic import replace_staged
from uniscan.io.loaders import imread_unicode


@dataclass(slots=True)
class StageCacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    evictions: int = 0


class ProcessingStageCache:
    """Store lossless stage images and JSON metadata with LRU-style bounds."""

    SCHEMA_VERSION = 1

    def __init__(
        self,
        root_dir: Path,
        *,
        max_bytes: int = 512 * 1024 * 1024,
        max_entries: int = 256,
    ) -> None:
        if int(max_bytes) < 1024 * 1024:
            raise ValueError("Stage cache max_bytes must be at least 1 MiB.")
        if int(max_entries) < 1:
            raise ValueError("Stage cache max_entries must be positive.")
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.max_entries = int(max_entries)
        self.stats = StageCacheStats()
        self._lock = threading.RLock()
        self._rejected_keys: set[str] = set()

    @staticmethod
    def fingerprint_image(image: np.ndarray) -> str:
        """Hash pixels plus shape/dtype so equal sources share downstream stage keys."""
        contiguous = np.ascontiguousarray(image)
        digest = hashlib.sha256()
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(memoryview(contiguous))
        return digest.hexdigest()

    @staticmethod
    def stage_key(upstream_key: str, stage: str, options: dict[str, object]) -> str:
        encoded = json.dumps(
            {
                "schema": ProcessingStageCache.SCHEMA_VERSION,
                "upstream": upstream_key,
                "stage": stage,
                "options": options,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _paths(self, key: str) -> tuple[Path, Path]:
        if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
            raise ValueError("Invalid stage cache key.")
        return self.root_dir / f"{key}.png", self.root_dir / f"{key}.json"

    @staticmethod
    def _discard_paths(*paths: Path) -> None:
        # Remove metadata first: one successful unlink immediately makes the
        # two-file entry invisible to readers even if the image is locked.
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # Cache cleanup must never break document processing. A later
                # successful put can still replace an entry that could not be
                # removed here (for example, during a transient file lock).
                pass

    def discard(self, key: str) -> None:
        """Best-effort removal of one cache entry and all of its files."""
        image_path, metadata_path = self._paths(key)
        with self._lock:
            self._discard_paths(metadata_path, image_path, self.root_dir / f"{key}.npz")
            self._rejected_keys.add(key)

    def reject_hit(self, key: str) -> None:
        """Discard a semantically invalid hit and correct cache telemetry."""
        image_path, metadata_path = self._paths(key)
        with self._lock:
            self._discard_paths(metadata_path, image_path, self.root_dir / f"{key}.npz")
            self._rejected_keys.add(key)
            if self.stats.hits > 0:
                self.stats.hits -= 1
            self.stats.misses += 1

    def get(self, key: str) -> tuple[np.ndarray, dict[str, object]] | None:
        image_path, metadata_path = self._paths(key)
        with self._lock:
            if key in self._rejected_keys:
                self.stats.misses += 1
                return None
            if not image_path.is_file() or not metadata_path.is_file():
                self.stats.misses += 1
                return None
            try:
                image = imread_unicode(image_path, preserve_channels=True)
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if (
                    image is None
                    or not isinstance(metadata, dict)
                    or metadata.get("schemaVersion") != self.SCHEMA_VERSION
                ):
                    raise ValueError("invalid cache entry")
                payload = metadata.get("metadata")
                if not isinstance(payload, dict):
                    raise ValueError("invalid cache metadata")
            except (OSError, RuntimeError, UnicodeError, ValueError, json.JSONDecodeError):
                self._discard_paths(metadata_path, image_path, self.root_dir / f"{key}.npz")
                self._rejected_keys.add(key)
                self.stats.misses += 1
                return None
            try:
                os.utime(image_path, None)
                os.utime(metadata_path, None)
            except OSError:
                pass
            self.stats.hits += 1
            return image, payload

    def put(self, key: str, image: np.ndarray, metadata: dict[str, object]) -> bool:
        if image.dtype != np.uint8 or image.ndim not in {2, 3}:
            return False
        image_path, metadata_path = self._paths(key)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            return False
        token = uuid4().hex
        temporary_image = self.root_dir / f".{key}.{token}.png.tmp"
        temporary_metadata = self.root_dir / f".{key}.{token}.json.tmp"
        payload = {
            "schemaVersion": self.SCHEMA_VERSION,
            "metadata": metadata,
        }
        with self._lock:
            try:
                temporary_image.write_bytes(memoryview(encoded))
                temporary_metadata.write_text(
                    json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False),
                    encoding="utf-8",
                )
                replace_staged(temporary_image, image_path)
                replace_staged(temporary_metadata, metadata_path)
            except (OSError, TypeError, ValueError):
                return False
            finally:
                self._discard_paths(temporary_image, temporary_metadata)
            self.stats.writes += 1
            self._rejected_keys.discard(key)
            self._prune_locked()
        return True

    def get_backward_map(self, key: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Read an optional geometry-map sidecar without changing hit telemetry."""
        self._paths(key)  # Validate the key consistently with image entries.
        map_path = self.root_dir / f"{key}.npz"
        with self._lock:
            if not map_path.is_file():
                return None
            try:
                with np.load(map_path, allow_pickle=False) as payload:
                    map_x = np.asarray(payload["map_x"], dtype=np.float32)
                    map_y = np.asarray(payload["map_y"], dtype=np.float32)
                if (
                    map_x.ndim != 2
                    or map_x.shape != map_y.shape
                    or not map_x.size
                    or not np.isfinite(map_x).all()
                    or not np.isfinite(map_y).all()
                ):
                    raise ValueError("invalid backward map")
                os.utime(map_path, None)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                self._discard_paths(map_path)
                return None
        return np.ascontiguousarray(map_x), np.ascontiguousarray(map_y)

    def put_backward_map(
        self,
        key: str,
        map_x: np.ndarray,
        map_y: np.ndarray,
    ) -> bool:
        """Atomically attach a dense output-to-input map to an existing stage key."""
        image_path, metadata_path = self._paths(key)
        if not image_path.is_file() or not metadata_path.is_file():
            return False
        x = np.asarray(map_x, dtype=np.float32)
        y = np.asarray(map_y, dtype=np.float32)
        if (
            x.ndim != 2
            or x.shape != y.shape
            or not x.size
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            return False
        map_path = self.root_dir / f"{key}.npz"
        temporary = self.root_dir / f".{key}.{uuid4().hex}.npz.tmp"
        with self._lock:
            try:
                with temporary.open("wb") as output:
                    np.savez_compressed(
                        output,
                        map_x=np.ascontiguousarray(x),
                        map_y=np.ascontiguousarray(y),
                    )
                    output.flush()
                    os.fsync(output.fileno())
                replace_staged(temporary, map_path)
            except OSError:
                return False
            finally:
                self._discard_paths(temporary)
            self._prune_locked()
        return True

    def _prune_locked(self) -> None:
        entries: list[tuple[float, Path, Path, Path, int]] = []
        for image_path in self.root_dir.glob("*.png"):
            metadata_path = image_path.with_suffix(".json")
            map_path = image_path.with_suffix(".npz")
            try:
                size = image_path.stat().st_size
                modified = image_path.stat().st_mtime
                if metadata_path.exists():
                    size += metadata_path.stat().st_size
                if map_path.exists():
                    size += map_path.stat().st_size
            except OSError:
                continue
            entries.append((modified, image_path, metadata_path, map_path, size))
        entries.sort(key=lambda item: item[0])
        total_bytes = sum(item[4] for item in entries)
        while entries and (len(entries) > self.max_entries or total_bytes > self.max_bytes):
            _modified, image_path, metadata_path, map_path, size = entries.pop(0)
            try:
                image_path.unlink(missing_ok=True)
                metadata_path.unlink(missing_ok=True)
                map_path.unlink(missing_ok=True)
            except OSError:
                continue
            total_bytes -= size
            self.stats.evictions += 1

    def clear(self) -> None:
        with self._lock:
            for pattern in ("*.png", "*.json", "*.npz", ".*.tmp"):
                for path in self.root_dir.glob(pattern):
                    path.unlink(missing_ok=True)
            self._rejected_keys.clear()
