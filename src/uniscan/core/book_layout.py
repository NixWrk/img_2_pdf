"""Two-pass typesetting shared by book import and batch conversion.

Only measurements stay in memory between passes. Both callers already stage
lossless page files inside the job, so no processed page is rescaled twice.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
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
from uniscan.io.loaders import imread_unicode


class BookLayoutBatch:
    def __init__(self) -> None:
        self._groups: dict[tuple[str, float, int], list[tuple[Path, BookBody | None]]] = (
            defaultdict(list)
        )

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
    image = imread_unicode(path, preserve_channels=True)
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
