"""Identity-based document navigation shared by desktop frontends.

Widgets display rows; application commands address stable page identities. A
filtered row must never become a session index by accident. This module imports
neither Tk nor Qt and does not own the session's pixels or persistence lifetime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from uniscan.session import CaptureSession

PageFilter = Literal["all", "attention", "custom"]


def has_custom_settings(entry) -> bool:
    committed = getattr(entry, "committed_processing", None)
    if committed is None:
        return False
    recipe = committed.recipe
    return bool(
        recipe.perspective_points is not None
        or recipe.deskew_method == "manual"
        or recipe.dewarp_model is not None
        or recipe.shadow_protected_region is not None
    )


def needs_attention(entry) -> bool:
    if getattr(entry, "needs_review", False) or getattr(entry, "recovery_required", False):
        return True
    if getattr(entry, "crop_state", "none") != "none":
        return False
    committed = getattr(entry, "committed_processing", None)
    return not (committed and getattr(committed.recipe, "full_source_confirmed", False))


@dataclass(frozen=True)
class PageRow:
    entry_id: str
    document_index: int
    name: str
    needs_attention: bool
    has_custom_settings: bool


class DocumentWorkspace:
    def __init__(self, session: CaptureSession):
        self.session = session
        self.page_filter: PageFilter = "all"

    def rows(self, *, error_ids: Iterable[str] = ()) -> tuple[PageRow, ...]:
        errors = set(error_ids)
        rows = []
        for index, entry in enumerate(self.session.entries):
            attention = needs_attention(entry) or entry.entry_id in errors
            custom = has_custom_settings(entry)
            if self.page_filter == "attention" and not attention:
                continue
            if self.page_filter == "custom" and not custom:
                continue
            rows.append(PageRow(entry.entry_id, index, entry.name, attention, custom))
        return tuple(rows)

    def set_filter(self, value: PageFilter):
        if value not in {"all", "attention", "custom"}:
            raise ValueError(f"Unknown page filter: {value}")
        self.page_filter = value

    def indices_for_ids(self, identities: Iterable[str]) -> list[int]:
        chosen = set(identities)
        return [
            index for index, entry in enumerate(self.session.entries) if entry.entry_id in chosen
        ]

    def index_for_id(self, identity: str) -> int | None:
        return next(
            (
                index
                for index, entry in enumerate(self.session.entries)
                if entry.entry_id == identity
            ),
            None,
        )

    def targets(self, identities: Iterable[str], *, all_pages: bool = False) -> tuple[str, ...]:
        chosen = set(identities)
        return tuple(
            entry.entry_id
            for entry in self.session.entries
            if all_pages or entry.entry_id in chosen
        )
