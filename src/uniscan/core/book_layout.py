"""Two-pass typesetting shared by book import and batch conversion.

Only measurements stay in memory between passes. Both callers already stage
lossless page files inside the job, so no processed page is rescaled twice.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import shutil
import time
from collections.abc import Iterator

import numpy as np

from .layout import (
    BookBody,
    PAGE_LAYOUT_NONE,
    PageLayoutDiagnostics,
    book_layout_profiles,
    layout_document_page,
    measure_book_body,
)
from .processing import PageProcessingRequest
from uniscan.io.loaders import imread_unicode, imwrite_unicode


class BookLayoutBatch:
    # Private, temporary first pass only. Bound extra disk usage independently
    # of page count and retain PNG on small volumes and for oversized books.
    _RAW_LIMIT = 256 * 1024**2

    def __init__(self) -> None:
        self._raw_bytes = 0
        self._groups: dict[tuple[str, float, int], list[tuple[Path, BookBody | None]]] = (
            defaultdict(list)
        )

    def stage(self, path: Path, image: np.ndarray, request: PageProcessingRequest) -> Path:
        """Skip a redundant PNG round trip when the job has space for raw pixels."""
        raw_size = image.nbytes + 256
        if self._raw_bytes + raw_size <= self._RAW_LIMIT:
            raw = path.with_suffix(".npy")
            try:
                if shutil.disk_usage(path.parent).free >= self._RAW_LIMIT * 2 + raw_size:
                    with raw.open("xb") as file:
                        np.save(file, image, allow_pickle=False)
                    self._raw_bytes += raw_size
                    path = raw
            except OSError:
                # The job owns the temporary directory and all partial files.
                self._raw_bytes = self._RAW_LIMIT
        if path.suffix == ".png" and not imwrite_unicode(path, image):
            raise RuntimeError(f"Cannot stage book page: {path}")
        self.measure(path, image, request)
        return path

    def measure(self, path: Path, image: np.ndarray, request: PageProcessingRequest) -> None:
        key = (request.page_layout, request.page_margin_mm, request.page_dpi)
        self._groups[key].append((path, measure_book_body(image)))

    def profiles(self) -> Iterator[tuple[Path, tuple[float, float] | None]]:
        for (method, margin, _), group in self._groups.items():
            profiles = book_layout_profiles([body for _, body in group], method, margin)
            for (path, _), profile in zip(group, profiles, strict=True):
                yield path, profile


def before_layout(request: PageProcessingRequest) -> PageProcessingRequest:
    """Defer only the last stage, leaving geometric edits and colour in place."""
    return replace(request, page_layout=PAGE_LAYOUT_NONE, book_profile=None)


def place_leaf(
    path: Path, request: PageProcessingRequest, profile: tuple[float, float] | None
) -> tuple[np.ndarray, PageLayoutDiagnostics, float]:
    start = time.perf_counter()
    image = (
        np.load(path, allow_pickle=False)
        if path.suffix == ".npy"
        else imread_unicode(path, preserve_channels=True)
    )
    if image is None:
        raise RuntimeError(f"Cannot read staged book page: {path}")
    placed, diagnostic = layout_document_page(
        image,
        method=request.page_layout,
        dpi=request.page_dpi,
        margin_mm=request.page_margin_mm,
        horizontal_alignment=request.horizontal_alignment,
        vertical_alignment=request.vertical_alignment,
        preserve_marks=True,
        book_profile=profile,
    )
    return placed, diagnostic, round((time.perf_counter() - start) * 1000, 3)
