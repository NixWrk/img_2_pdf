"""Rebuild a camera leaf from the original across edits, restart and CLI replay."""

from dataclasses import replace

import numpy as np
import pytest

from test_restore_spread import document as document, finish, frame
from uniscan.core import photo_book
from uniscan.io.loaders import imread_unicode, imwrite_unicode
from uniscan.tools.session_replay import replay_session


def test_hidden_frame_roundtrip(document, tmp_path, monkeypatch):
    gui = document()
    photo = tmp_path / "source.png"
    proof = tmp_path / "proof.png"
    source = frame()
    assert imwrite_unicode(photo, source)
    assert imwrite_unicode(proof, source[4:, 3:80])
    left, right = finish(
        gui, gui.import_paths([proof, proof], photo_groups=[(photo, 2)], detect_document=False)
    )
    calls = []

    def render(image, *, leaf, **flags):
        np.testing.assert_array_equal(image, source)
        calls.append((leaf, flags))
        return image[:, :52] if leaf == 1 else image[:, 52:]

    monkeypatch.setattr(photo_book, "render_photo_leaf", render)
    gui.set_stage_recipe(
        right,
        replace(gui.recipe(right), photo_disabled=("waves", "tilt"), manual_rotation_degrees=180),
    )
    finish(gui, gui.process_pages([right]))
    assert calls == [(2, {"waves": False, "tilt": False})]
    target = source[::-1, 52:][:, ::-1]
    np.testing.assert_array_equal(gui.entry(right).current_image, target)
    project = tmp_path / "editable.uniscan"
    assert gui.reorder([right], left)
    gui.save_project_as(project)
    photo.unlink()
    proof.unlink()
    gui = document()
    gui.open_project(project)
    assert gui.recipe(right).photo_disabled == ("waves", "tilt")
    assert replay_session(gui.autosave_path, tmp_path / "replay") == 2
    np.testing.assert_array_equal(imread_unicode(tmp_path / "replay/page_0001.png"), target)
    assert calls[-1] == (2, {"waves": False, "tilt": False})
    gui.set_stage_recipe(right, replace(gui.recipe(right), photo_disabled=("raw",)))
    finish(gui, gui.process_pages([right]))
    np.testing.assert_array_equal(gui.entry(right).current_image, source[::-1, ::-1])
    gui.set_stage_recipe(right, replace(gui.recipe(right), photo_disabled=()))
    finish(gui, gui.process_pages([right]))
    np.testing.assert_array_equal(gui.entry(right).current_image, source[4:, 3:80][::-1, ::-1])
    np.testing.assert_array_equal(gui.entry(left).current_image, source[4:, 3:80])


def test_photo_flags_cannot_inject_paths():
    from uniscan.core.photo_recipe import photo_flags

    with pytest.raises(ValueError):
        photo_flags(["../original.png"])
