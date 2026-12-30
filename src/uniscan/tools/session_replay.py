"""Replay committed GUI pages without opening or repairing the live page store."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from uniscan.core.processing import process_document_page
from uniscan.io.loaders import imread_unicode, imwrite_unicode
from uniscan.session import CommittedPageProcessing
from uniscan.session.photo_binding import bind_photo
from uniscan.session.spread_source import spread_sources


def replay_session(manifest: Path, images_dir: Path) -> int:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schemaVersion") not in (4, 5, 6, 7):
        raise ValueError("Unsupported session manifest")
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries or data.get("quarantinedEntries"):
        raise ValueError("Session is empty or contains quarantined pages")
    directory = data.get("sessionDir")
    if not isinstance(directory, str) or not Path(directory).is_absolute():
        raise ValueError("Invalid session directory")
    root = Path(directory).resolve(strict=True)
    if images_dir.exists() or images_dir.resolve().is_relative_to(root):
        raise ValueError("Choose a new output directory outside the session")

    ordered = {}
    seen = set()
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("Invalid session entry")
        position = item.get("documentPosition")
        identity = item.get("entryId")
        if type(position) is not int or position not in range(len(entries)) or position in ordered:
            raise ValueError("Invalid session page order")
        if (
            not isinstance(identity, str)
            or not re.fullmatch("[0-9a-f]{32}", identity)
            or identity in seen
        ):
            raise ValueError("Invalid or duplicate session page ID")
        seen.add(identity)
        ordered[position] = item

    images_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=images_dir.parent) as temp:
        staged = Path(temp) / "pages"
        staged.mkdir()
        for index in range(len(entries)):
            item = ordered[index]
            source = root / "pages" / item["entryId"] / "original.png"
            target = staged / f"page_{index + 1:04d}.png"
            try:
                if not source.resolve(strict=True).is_relative_to(root):
                    raise ValueError("Source escapes session directory")
                original = imread_unicode(source, preserve_channels=True)
                if original is None:
                    raise ValueError("Cannot decode original.png")
                if item.get("committedProcessing"):
                    committed = CommittedPageProcessing.from_payload(item["committedProcessing"])
                    request = bind_photo(
                        committed.recipe.to_request(), item["entryId"], spread_sources(item), source
                    )
                    pixels = process_document_page(original, request).image
                    expected = committed.current_fingerprint
                elif not item.get("recoveryProcessing"):
                    # A pristine import, including a proof, has no processing recipe.
                    pixels = original
                    expected = item.get("currentFingerprint")
                    if not expected:
                        current = source.with_name("current.png")
                        if not current.resolve(strict=True).is_relative_to(root):
                            raise ValueError("Current page escapes session directory")
                        saved = imread_unicode(current, preserve_channels=True)
                        if saved is None:
                            raise ValueError("Cannot verify unprocessed page")
                        expected = CommittedPageProcessing.fingerprint_image(saved)
                        del saved
                else:
                    raise ValueError("Missing committed GUI recipe")
                if CommittedPageProcessing.fingerprint_image(pixels) != expected:
                    raise ValueError("Pixels differ from saved GUI result")
                if not imwrite_unicode(target, pixels, compact_png=True):
                    raise OSError("Cannot write page PNG")
            except (ValueError, TypeError, KeyError, RuntimeError, OSError, cv2.error) as exc:
                raise ValueError(f"Page {index + 1}: {exc}") from exc
        staged.rename(images_dir)
    return len(entries)
