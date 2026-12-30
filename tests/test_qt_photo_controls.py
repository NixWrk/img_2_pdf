from dataclasses import replace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QCheckBox
from test_qt_app import application as application, make_window as make_window
from uniscan.session.spread_source import SpreadSource


@pytest.mark.parametrize(
    "stage,label,flag",
    [
        ("boundary", "Use full photograph", "raw"),
        ("dewarp", "Photo wave correction", "waves"),
        ("deskew", "Photo tilt", "tilt"),
        ("lighting", "Photo tone", "tone_adjust"),
        ("layout", "Photo framing", "layout"),
    ],
)
def test_photo_controls(make_window, monkeypatch, stage, label, flag):
    window, _, ids = make_window(1)
    entry = window._entry()
    other = ("waves",) if flag == "tilt" else ("tilt",)
    recipe = replace(window._recipe(entry), photo_disabled=other, perspective_points=None)
    changes = []

    def change(**fields):
        nonlocal recipe
        changes.append(fields)
        recipe = replace(recipe, **fields)

    def control():
        return next(
            (box for box in window.stage_controls.findChildren(QCheckBox) if box.text() == label),
            None,
        )

    monkeypatch.setattr(window, "_change", change)
    monkeypatch.setattr(window, "_recipe", lambda entry: recipe)
    monkeypatch.setattr(window, "_request_preview", lambda: None)
    window._set_stage(stage, correcting=True)
    assert control() is None
    parent = SpreadSource("parent", "photo.jpg", "0" * 64, ())
    entry = replace(entry, spread_sources=(parent,))
    monkeypatch.setattr(window, "_entry", lambda: entry)
    window._build_stage_controls()
    assert control() is None
    entry.spread_sources = (replace(parent, photo_order=tuple(ids)),)
    window._build_stage_controls()
    assert control().isChecked() == (flag != "raw")
    control().click()
    assert changes == [{"photo_disabled": (*other, flag)}]
    window._build_stage_controls()
    assert control().isChecked() == (flag == "raw")
    control().click()
    assert changes[-1] == {"photo_disabled": other}

    if flag in {"raw", "layout"}:
        recipe = replace(recipe, perspective_points=((0, 0), (50, 0), (50, 50), (0, 50)))
        control().click()
        assert len(changes) == 2
        assert control().isChecked() == (flag != "raw")
        window._build_stage_controls()
        assert not control().isEnabled()
        assert "Reset" in control().toolTip()
