"""Safety checks for the experimental camera proof command."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from uniscan.cli import main
from uniscan.core.photo_book import _paper_margins, _soften_paper, _spread_risk, propose, tone
from uniscan.io.loaders import imwrite_unicode
from uniscan.io.atomic import publish_new_directory
from uniscan.tools import photo_proofs


def test_preserve_colour_and_isolated_ink_at_rim():
    page = np.full((1000, 700, 3), 255, np.uint8)
    page[400:460, 0:4] = 0
    page[140:920, 696:700] = (28, 15, 170)
    page[0:4, 160:560] = 0
    cleaned = _paper_margins(page, has_spine=True)
    assert np.all(cleaned[:4] == 255)
    assert np.array_equal(page[4:], cleaned[4:])
    assert page[0, 160, 0] == 0


def test_muted_red_footer_and_pencil_mark_survive():
    page = np.full((700, 500, 3), (175, 168, 169), np.uint8)
    page[590:599, 60:440] = (87, 78, 110)
    result = tone(page)
    assert tuple(result[594, 250]) == (87, 78, 110)
    plate = np.full_like(page, 244)
    plate[500, 70:90] = 196
    plate[525, 200:280] = (170, 170, 208)
    cleaned = _soften_paper(plate)
    assert np.array_equal(cleaned[500, 70:90], plate[500, 70:90])
    assert np.array_equal(cleaned[525, 200:280], plate[525, 200:280])


def test_blurred_spread_and_crowded_margin_are_not_safe():
    leaf = np.full((1000, 700, 3), 255, np.uint8)
    assert _spread_risk([leaf, leaf]) == "missing_detail"
    for y in range(130, 900, 60):
        leaf[y : y + 13, 200:430] = 0
    assert _spread_risk([leaf, leaf]) is None
    for y in range(130, 900, 60):
        leaf[y : y + 13, :7] = 0
    assert _spread_risk([leaf, leaf]) == "crowded_edge"


def test_tiny_photo_preserved_whole():
    source = np.full((150, 200, 3), 120, np.uint8)
    source[:20, :20] = (0, 0, 255)
    source[-20:, -20:] = (255, 0, 0)
    before = source.copy()
    (page,), reason = propose(source)
    assert np.array_equal(source, before)
    assert reason == "resolution_or_aspect"
    assert page.shape == (1748, 2480, 3)
    assert np.any(page[:, :, 2] > page[:, :, 0])
    assert np.any(page[:, :, 2] < page[:, :, 0])


def test_command_keeps_speculative_pages_separate(tmp_path, monkeypatch):
    photo = tmp_path / "книга.png"
    output = tmp_path / "batch"
    image = np.full((150, 200, 3), 130, np.uint8)
    assert imwrite_unicode(photo, image)
    original = photo.read_bytes()
    monkeypatch.setattr(photo_proofs, "propose", lambda src: ([src, src], "crowded_edge"))
    args = ["photo-book", "--input", str(photo), "--output", str(output)]
    assert main(args) == 0
    (record,) = json.loads((output / "review.json").read_text("utf8"))
    assert record["pages"] == ["001-1.png"]
    assert len(record["drafts"]) == 2 and all((output / f).exists() for f in record["drafts"])
    assert (output / "proofs.pdf").read_bytes().startswith(b"%PDF")
    assert main(args) == 1
    assert photo.read_bytes() == original


def test_partial_results_not_published(tmp_path):
    photo = tmp_path / "ok.png"
    assert imwrite_unicode(photo, np.zeros((100, 100, 3), np.uint8))
    output = tmp_path / "proofs"
    with pytest.raises((ValueError, OSError)):
        photo_proofs.photo_proofs([photo, tmp_path / "bad.png"], output)
    assert not output.exists()


def test_no_split_on_blank_sheet():
    src = np.full((550, 800, 3), 230, np.uint8)
    cv2.rectangle(src, (0, 0), (799, 549), (12, 12, 12), 40)
    pages, reason = propose(src)
    assert len(pages) == 1
    assert reason not in ("check_gutter", "support_occlusion")


def test_locked_directory_retries_but_never_replaces_another_batch(tmp_path, monkeypatch):
    source, target = tmp_path / "stage", tmp_path / "output"
    source.mkdir()
    original = Path.rename
    attempts = []

    def locked_once(folder, destination):
        attempts.append(folder)
        if len(attempts) == 1:
            error = PermissionError("directory busy")
            error.winerror = 5
            raise error
        return original(folder, destination)

    monkeypatch.setattr(Path, "rename", locked_once)
    publish_new_directory(source, target)
    assert target.is_dir() and len(attempts) == 2
    source.mkdir()
    with pytest.raises(FileExistsError):
        publish_new_directory(source, target)
    assert source.is_dir() and target.is_dir()
