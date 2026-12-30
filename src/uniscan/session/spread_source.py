"""Durable provenance for split pages. No paths are accepted from the manifest."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SpreadSource:
    entry_id: str
    name: str
    digest: str
    children: tuple[tuple[str, str], ...]
    # Physical leaf order is independent of sorted fingerprints and later moves.
    photo_order: tuple[str, ...] = ()

    def to_payload(self) -> dict:
        return {
            "entryId": self.entry_id,
            "name": self.name,
            "sha256": self.digest,
            "children": dict(self.children),
            **({"photoOrder": list(self.photo_order)} if self.photo_order else {}),
        }


def spread_sources(item: dict) -> tuple[SpreadSource, ...]:
    """Validate the chain from the immediate split back to the full input frame."""
    records = item.get("spreadSources", [])
    if not isinstance(records, list):
        raise ValueError("Invalid spread history")
    child_id = item["entryId"]
    seen = {child_id}
    sources = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid spread source")
        identity = record.get("entryId")
        name = record.get("name")
        digest = record.get("sha256")
        children = record.get("children")
        if (
            not isinstance(identity, str)
            or not re.fullmatch(r"[a-f0-9]{32}", identity)
            or identity in seen
            or not isinstance(name, str)
            or not isinstance(children, dict)
            or len(children) not in (1, 2)
            or child_id not in children
            or identity in children
            or any(not re.fullmatch(r"[a-f0-9]{32}", key) for key in children)
            or any(
                not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
                for value in (digest, *children.values())
            )
            or (sources and children[child_id] != sources[-1].digest)
        ):
            raise ValueError("Invalid spread source identity or fingerprint")
        order = record.get("photoOrder", [])
        if not isinstance(order, list) or (
            order
            and (
                len(order) != len(children)
                or not all(isinstance(key, str) for key in order)
                or set(order) != children.keys()
            )
        ):
            raise ValueError("Invalid photo leaf order")
        sources.append(
            SpreadSource(identity, name, digest, tuple(sorted(children.items())), tuple(order))
        )
        child_id = identity
        seen.add(identity)
    return tuple(sources)
