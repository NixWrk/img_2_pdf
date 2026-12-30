"""Attach the archived camera frame to a transient processing request."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from uniscan.session.spread_source import SpreadSource

if TYPE_CHECKING:
    from uniscan.core.processing import PageProcessingRequest


def bind_photo(
    request: PageProcessingRequest,
    entry_id: str,
    parents: tuple[SpreadSource, ...],
    original_path: Path,
) -> PageProcessingRequest:
    """Follow immediate-to-root ancestry without guessing order for legacy pages."""
    for parent in parents:
        if parent.photo_order:
            from uniscan.core.photo_recipe import PhotoInput

            index = parent.photo_order.index(entry_id)
            return replace(
                request,
                photo_input=PhotoInput(
                    path=original_path.parent.parent / parent.entry_id / "raw.png",
                    digest=parent.digest,
                    leaf=0 if len(parent.photo_order) == 1 else index + 1,
                ),
            )
        entry_id = parent.entry_id
    return request
