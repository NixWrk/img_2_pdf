from pathlib import Path
import runpy

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
audit = runpy.run_path(str(ROOT / "scripts/quality_review.py"))
analyse = audit["analyse"]


def text_page(color):
    page = np.full((500, 900, 3), 255, np.uint8)
    for y in range(50, 450, 50):
        cv2.putText(page, "Testing letters on the paper", (30, y), 0, 1, color, 2)
    return page


@pytest.mark.parametrize("name, expected", [("straight", False), ("curved", True), ("blank", None)])
def test_independent_geometry(name, expected):
    image = audit["load"](ROOT / "benchmarks/geometry_v1" / f"{name}.png")
    metrics, _, _ = analyse(image)
    assert metrics["wave"] is expected
    assert not metrics["color"]
    assert not metrics["faint_regions"]


def test_pale_text_and_straight_dark_text():
    dark, _, _ = analyse(text_page((0, 0, 0)))
    pale, weak, _ = analyse(text_page((195, 195, 195)))
    assert dark["wave"] is False and not dark["faint_regions"]
    assert pale["faint_regions"] and not pale["color"]
    assert audit["missing"](weak, np.zeros_like(weak)) > 0


def test_dark_core_retry_keeps_faint_evidence(monkeypatch):
    tracks = iter(
        [
            [(0.01, [20, 20, 480, 40])],
            [(0.5, [20, y, 480, 40]) for y in (120, 220)],
        ]
    )
    monkeypatch.setitem(analyse.__globals__, "text_rows", lambda *_: next(tracks))
    page = text_page((0, 0, 0))
    page[:80] = text_page((195, 195, 195))[:80]
    metrics, _, _ = analyse(page)
    assert metrics["wave"]
    assert any(box[1] == 20 for box in metrics["faint_examples"])


def test_coloured_mark_removed_or_shifted():
    page = text_page((0, 0, 0))
    _, _, clean = analyse(page)
    cv2.line(page, (10, 465), (300, 465), (30, 30, 200), 3)
    metrics, _, marks = analyse(page)
    assert metrics["color"]
    assert audit["missing"](marks, np.roll(marks, 1, axis=0)) == 0
    assert audit["missing"](marks, clean) == marks.sum() > 0


def test_uniform_coloured_paper():
    metrics, _, _ = analyse(np.full((500, 900, 3), (150, 200, 220), np.uint8))
    assert not metrics["color"] and not metrics["faint_regions"]
    assert metrics["wave"] is None


@pytest.mark.parametrize("bend", [0, 16, -16])
def test_staggered_print_columns_are_measured_independently(bend):
    page = np.full((1200, 1100), 255, np.uint8)
    for x in (20, 550, 1080):
        cv2.line(page, (x, 30), (x, 1170), 40, 2)
    for y in range(60, 1140, 27):
        cv2.putText(
            page, "Everything is written on this paper.", (39, y), 0, 0.76, 40, 2, cv2.LINE_AA
        )
        cv2.putText(
            page, "Separate column with other words.", (563, y + 10), 0, 0.76, 40, 2, cv2.LINE_AA
        )
    yy, xx = np.indices(page.shape, np.float32)
    shift = bend * np.where(xx < 550, ((xx - 285) / 265) ** 2, 0)
    warped = cv2.remap(page, xx, yy + shift, cv2.INTER_LINEAR, borderValue=255)
    metrics, _, _ = analyse(cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR))
    assert bool(metrics["column_bends"]) == bool(bend)
    assert all(x + w <= 555 for x, _, w, _ in metrics["column_bends"])
    assert bool(metrics["wave"]) == bool(bend)


def test_confusion_keeps_abstentions_separate():
    cases = [
        {"expected": {"wave": truth}, "actual": {"wave": result}}
        for truth, result in [(True, None), (True, False), (False, True), (False, False)]
    ]
    assert audit["confusion"](cases, "wave") == dict(tp=0, tn=1, fp=1, fn=1, unknown=1)


def test_strong_bends_do_not_silently_drop_pale_rows():
    cases = audit["validation"]()
    for metric in ("wave", "faint", "color"):
        counts = audit["confusion"](cases, metric)
        assert counts["tp"] >= 10 and counts["tn"] >= 10
        assert counts["fn"] == counts["fp"] == 0
