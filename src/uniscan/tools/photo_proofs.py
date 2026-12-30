"""Generate review proofs for camera captures, without changing normal Book import."""

from collections.abc import Callable
from pathlib import Path
import json
import tempfile

from uniscan.core.photo_book import _frame, propose, relevel_placed
from uniscan.core.photo_zones import soften_frame, strengthen
from uniscan.core.pipeline import build_pdf_from_images
from uniscan.io.atomic import publish_new_directory, replace_staged
from uniscan.io.loaders import imread_unicode, imwrite_unicode


def photo_proofs(
    inputs: list[Path],
    destination: Path,
    *,
    placed: bool = False,
    relevel: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Report one-based inputs and then PDF assembly. A callback may cancel by raising."""
    if not inputs:
        raise ValueError("Select at least one photograph.")
    if relevel and not placed:
        raise ValueError("Use --relevel with --placed. Camera photos are checked automatically.")
    if destination.exists():
        raise FileExistsError(f"Choose a new folder for the proofs: {destination}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    records = []
    paths = []
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="photo-") as tmp:
        folder = Path(tmp) / "pages"
        folder.mkdir()
        for index, path in enumerate(inputs, 1):
            if progress:
                progress(index, len(inputs))
            image = imread_unicode(path)
            if image is None:
                raise ValueError(f"Could not read {path}")
            if placed:
                page = strengthen(image, placed=True)
                pages, reason = [relevel_placed(soften_frame(page)) if relevel else page], "placed"
            else:
                pages, reason = propose(image)
            # Keep speculative cuts out of the main PDF. The separate
            # candidates can be inspected without losing a narrow note.
            drafts = []
            if len(pages) > 1 and reason not in {
                "check_gutter",
                "support_occlusion",
                "checked_margins",
            }:
                (folder / "drafts").mkdir(exist_ok=True)
                for number, page in enumerate(pages, 1):
                    name = f"drafts/{index:03d}-{number}.png"
                    if not imwrite_unicode(folder / name, page, compact_png=True):
                        raise OSError(f"Could not save {name}")
                    drafts.append(name)
                pages = [_frame(strengthen(image, natural=True))]
            names = []
            for number, page in enumerate(pages, 1):
                name = f"{index:03d}-{number}.png"
                target = folder / name
                if not imwrite_unicode(target, page, compact_png=True):
                    raise OSError(f"Could not save {name}")
                paths.append(target)
                names.append(name)
            records.append(dict(input=path.name, pages=names, review=reason, drafts=drafts))
        if progress:
            progress(len(inputs) + 1, len(inputs))
        build_pdf_from_images(paths, Path(tmp) / "proofs.pdf", 300)
        replace_staged(Path(tmp) / "proofs.pdf", folder / "proofs.pdf")
        (folder / "review.json").write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        publish_new_directory(folder, destination)
    return len(paths)
