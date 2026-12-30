"""Rebuild a camera proof from the verified photograph before editor adjustments."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from uniscan.io.loaders import imread_unicode

PHOTO_STAGES = ("raw", "waves", "tilt", "tone_adjust", "layout")


def photo_flags(values):
    if not isinstance(values, (tuple, list)) or any(v not in PHOTO_STAGES for v in values):
        raise ValueError("Invalid photo stage selection")
    return tuple(stage for stage in PHOTO_STAGES if stage in values)


@dataclass(frozen=True, slots=True)
class PhotoInput:
    path: Path
    digest: str
    leaf: int

    def render(self, disabled, cache=None):
        flags = photo_flags(disabled)
        if self.path.resolve(strict=True) != self.path.absolute():
            raise ValueError("Invalid photograph path")
        with self.path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.digest:
                raise ValueError("The original photograph has changed")
        if cache is not None:
            key = cache.stage_key(
                self.digest, "photo", {"version": 1, "leaf": self.leaf, "disabled": flags}
            )
            hit = cache.get(key)
            if hit is not None:
                return hit[0]
        original = imread_unicode(self.path)
        if original is None:
            raise ValueError("Cannot load original photograph")
        if "raw" in flags:
            return original
        from .photo_book import render_photo_leaf

        page = render_photo_leaf(original, leaf=self.leaf, **{stage: False for stage in flags})
        if cache is not None:
            cache.put(key, page, {})
        return page
