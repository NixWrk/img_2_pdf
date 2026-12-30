"""Bounded per-page history stored in the same checkpoint as pending edits."""

from dataclasses import dataclass

from uniscan.session import ProcessingRecipe


@dataclass(frozen=True)
class EditState:
    recipe: ProcessingRecipe
    had_draft: bool
    split_ratio: float | None
    source_identity: tuple[object, ...]


def encode_history(undo, redo, known):
    def stack(items):
        return [[item.recipe.to_payload(), item.had_draft, item.split_ratio] for item in items]

    result = {}
    for key in known.intersection(undo.keys() | redo.keys()):
        back, forward = undo.get(key, ()), redo.get(key, ())
        if back or forward:
            result[key] = {
                "source": (back or forward)[-1].source_identity,
                "undo": stack(back),
                "redo": stack(forward),
            }
    return result


def decode_history(records, key, source):
    record = records.get(key) if isinstance(records, dict) else None
    if not isinstance(record, dict) or record.get("source") != source:
        return (), ()

    def stack(items):
        if not isinstance(items, list) or len(items) > 50:
            raise ValueError("Invalid history length")
        for recipe, draft, ratio in items:
            if type(draft) is not bool or (
                ratio is not None and (type(ratio) not in (int, float) or not 0 < ratio < 1)
            ):
                raise ValueError("Invalid history state")
            yield EditState(ProcessingRecipe.from_payload(recipe), draft, ratio, tuple(source))

    try:
        return tuple(stack(record["undo"])), tuple(stack(record["redo"]))
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, IndexError):
        # A damaged optional history must not prevent recovery of a page.
        return (), ()
