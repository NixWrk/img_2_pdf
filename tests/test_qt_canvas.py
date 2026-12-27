"""Offscreen native pointer gestures, source ownership and core replay contracts."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from uniscan.core.dewarp import DewarpModel, dewarp_model_backward_map
from uniscan.core.geometry import warp_perspective_from_points
from uniscan.ui.qt_canvas import ImageCanvas


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def canvas(qt_app):
    widget = ImageCanvas()
    widget.resize(640, 480)
    widget.show()
    widget.set_image(np.full((201, 301, 3), (30, 80, 170), dtype=np.uint8))
    qt_app.processEvents()
    yield widget
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()


def position(canvas, point):
    return canvas.normalized_to_widget(point).toPoint()


def drag(
    canvas, start, end, button=Qt.MouseButton.LeftButton, modifiers=Qt.KeyboardModifier.NoModifier
):
    QTest.mousePress(canvas, button, modifiers, start)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, button, modifiers, end)
    QApplication.processEvents()


def wheel(canvas, at, delta=120, modifiers=Qt.KeyboardModifier.ControlModifier):
    event = QWheelEvent(
        QPointF(at),
        QPointF(canvas.mapToGlobal(at)),
        QPoint(),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        modifiers,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(canvas, event)


def test_source_is_detached_and_bgr_colors_render_after_caller_mutates(canvas, qt_app):
    # A negative-stride crop exercises real camera/image views, not only C-order arrays.
    source = np.full((41, 63, 3), (12, 70, 210), dtype=np.uint8)[:, ::-1]
    canvas.set_image(source)
    source[:] = 0
    qt_app.processEvents()
    sample = position(canvas, (0.5, 0.5))
    color = canvas.grab().toImage().pixelColor(sample)
    assert (color.red(), color.green(), color.blue()) == (210, 70, 12)
    assert canvas.image_size == (63, 41)


def test_corner_drag_emits_on_release_and_replays_in_core_at_different_scales(canvas):
    canvas.set_mode("corners")
    emitted = QSignalSpy(canvas.cornersChanged)
    unchanged = canvas.corners[1:]
    for scale in (0.9, 1.7):
        canvas.set_zoom(scale)
        start = position(canvas, canvas.corners[0])
        target = position(canvas, (0.12, 0.17))
        QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(canvas, target)
        assert emitted.count() == (0 if scale == 0.9 else 1)
        QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=target)
        if scale == 0.9:
            canvas.set_geometry()  # reload for a fresh edit at the second zoom
    assert emitted.count() == 2
    for index in range(emitted.count()):
        corners = emitted.at(index)[0]
        np.testing.assert_allclose(corners[0], (0.12, 0.17), atol=0.005)
        np.testing.assert_allclose(corners[1:], unchanged)
        source = np.arange(201 * 301 * 3, dtype=np.uint8).reshape(201, 301, 3)
        output = warp_perspective_from_points(source, np.asarray(corners) * (300, 200))
        assert output.size
        assert not np.array_equal(output, source)


def test_corner_crossing_is_rejected_without_publishing_or_changing_previous_outline(canvas):
    canvas.set_mode("corners")
    saved = canvas.corners
    edits = QSignalSpy(canvas.cornersChanged)
    rejected = QSignalSpy(canvas.geometryRejected)
    drag(canvas, position(canvas, (0, 0)), position(canvas, (0.95, 0.95)))
    assert edits.count() == 0
    assert rejected.count() == 1
    assert canvas.corners == saved


def test_fit_resize_then_zoom_and_pan_preserve_anchor_and_geometry(canvas, qt_app):
    saved = canvas.corners, canvas.curves
    canvas.resize(800, 550)
    qt_app.processEvents()
    assert canvas.zoom_factor != 1.0
    at = QPoint(410, 260)
    source_under_pointer = canvas.widget_to_normalized(at, clamp=False)
    previous = canvas.zoom_factor
    wheel(canvas, at)
    assert canvas.zoom_factor > previous
    np.testing.assert_allclose(canvas.widget_to_normalized(at, clamp=False), source_under_pointer)
    location = canvas.normalized_to_widget((0.5, 0.5))
    drag(canvas, at, at + QPoint(35, 20), Qt.MouseButton.MiddleButton)
    np.testing.assert_allclose(
        (canvas.normalized_to_widget((0.5, 0.5)) - location).toTuple(), (35, 20)
    )
    scale = canvas.zoom_factor
    canvas.resize(820, 580)
    qt_app.processEvents()
    assert canvas.zoom_factor == scale  # resizing does not reset manually inspected zoom
    assert (canvas.corners, canvas.curves) == saved
    wheel(canvas, at, modifiers=Qt.KeyboardModifier.NoModifier)
    assert canvas.zoom_factor == scale
    canvas.fit_image()
    for corner in canvas.corners:
        assert canvas.rect().contains(position(canvas, corner))


def test_wave_drag_uses_height_displacements_and_emitted_recipe_replays(canvas):
    canvas.set_mode("waves")
    emitted = QSignalSpy(canvas.curvesChanged)
    canvas.set_zoom(1.6)
    # Screen placement uses an anchor on pixel centres plus displacement * HEIGHT.
    midpoint = position(canvas, (0.5, 0.5))
    target = midpoint + QPoint(0, 20)
    drag(canvas, midpoint, target)
    assert emitted.count() == 1
    payload = emitted.at(0)[0]
    anchor, middle = payload["control_curves"][1]
    assert anchor == 0.5
    assert middle[2][1] == pytest.approx(20 / (201 * 1.6), abs=0.002)
    assert payload["control_points"] == middle
    model = DewarpModel(method="textline", source="user", **payload)
    mapping = dewarp_model_backward_map(canvas.image_size, model)
    assert mapping.output_size == canvas.image_size
    assert np.all(np.diff(mapping.map_y, axis=0) > 0)
    # UI snapshot loading uses exactly the same persisted model, without reprocessing.
    canvas.set_geometry(curves=model)
    assert canvas.dewarp_model == model


def test_wave_points_can_be_added_removed_and_last_guide_endpoint_dragged(canvas):
    canvas.set_mode("waves")
    emitted = QSignalSpy(canvas.curvesChanged)
    at = position(canvas, (0.38, 0.5))
    drag(canvas, at, at + QPoint(0, 5), modifiers=Qt.KeyboardModifier.AltModifier)
    assert len(canvas.curves[1][1]) == 6
    assert emitted.count() == 1
    point = canvas.curves[1][1][2]
    height = canvas.image_size[1]
    at = position(canvas, (point[0], 0.5 + point[1] * height / (height - 1)))
    QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=at)
    assert len(canvas.curves[1][1]) == 5
    assert emitted.count() == 2
    drag(canvas, position(canvas, (1, 0.75)), position(canvas, (0.97, 0.8)))
    assert emitted.count() == 3
    assert canvas.curves[2][1][-1][1] > 0


def test_wave_anchor_is_editable_and_legacy_profile_keeps_three_guides(canvas):
    model = DewarpModel(method="textline", control_points=((0, 0), (0.5, 0.01), (1, 0)))
    canvas.set_geometry(curves=model)
    assert len(canvas.curves) == 3
    canvas.set_mode("waves")
    emitted = QSignalSpy(canvas.curvesChanged)
    at = position(canvas, (0, 0.75)) - QPoint(20, 0)
    drag(canvas, at, at + QPoint(0, 12))
    assert emitted.count() == 1
    assert canvas.curves[2][0] > 0.75
    assert canvas.curves[2][1] == model.control_points


@pytest.mark.parametrize(
    "mode,point", [("corners", (0, 0)), ("waves", (0.5, 0.5)), ("region", (0.2, 0.2))]
)
def test_selecting_a_handle_without_dragging_never_queues_processing(canvas, mode, point):
    canvas.set_region((0.2, 0.2, 0.8, 0.8))
    canvas.set_mode(mode)
    saved = canvas.corners, canvas.curves, canvas.region
    spies = [
        QSignalSpy(signal)
        for signal in (canvas.cornersChanged, canvas.curvesChanged, canvas.regionChanged)
    ]
    # Select slightly outside the visual 6px circle, still inside its forgiving hit area.
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=position(canvas, point) + QPoint(9, 0))
    assert all(spy.count() == 0 for spy in spies)
    assert (canvas.corners, canvas.curves, canvas.region) == saved


def test_near_handle_grab_moves_by_drag_distance_instead_of_jumping_to_cursor(canvas):
    canvas.set_mode("corners")
    canvas.set_zoom(1.0)
    at = position(canvas, (0, 0)) + QPoint(9, 3)
    drag(canvas, at, at + QPoint(30, 20))
    np.testing.assert_allclose(canvas.corners[0], (30 / 300, 20 / 200), atol=0.002)


def test_region_drag_backwards_clamps_to_source_and_resizes_after_zoom(canvas):
    canvas.set_mode("region")
    edits = QSignalSpy(canvas.regionChanged)
    drag(canvas, position(canvas, (0.8, 0.75)), position(canvas, (0.15, 0.2)))
    assert edits.count() == 1
    np.testing.assert_allclose(edits.at(0)[0], (0.15, 0.2, 0.8, 0.75), atol=0.005)
    previous = canvas.region
    canvas.set_zoom(1.7)
    x0, y0, _x1, _y1 = previous
    drag(canvas, position(canvas, (x0, y0)), position(canvas, (-0.1, -0.1)))
    assert edits.count() == 2
    assert canvas.region[:2] == (0.0, 0.0)
    assert canvas.region[2:] == previous[2:]


@pytest.mark.parametrize("exit_action", ["escape", "mode", "image", "clear", "snapshot"])
def test_page_or_stage_switch_cancels_edit_without_emitting_old_page(canvas, exit_action):
    canvas.set_mode("corners")
    edits = QSignalSpy(canvas.cornersChanged)
    saved = canvas.corners
    at, end = position(canvas, (0, 0)), position(canvas, (0.15, 0.15))
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=at)
    QTest.mouseMove(canvas, end)
    if exit_action == "escape":
        QTest.keyClick(canvas, Qt.Key.Key_Escape)
    elif exit_action == "mode":
        canvas.set_mode("region")
    elif exit_action == "image":
        canvas.set_image(np.zeros((51, 101, 3), dtype=np.uint8))
    elif exit_action == "clear":
        canvas.clear()
        assert canvas.image_size == (0, 0)
    else:
        canvas.set_geometry()
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    assert edits.count() == 0
    assert canvas.corners == saved


def test_setters_are_atomic_and_do_not_process_or_emit(canvas, monkeypatch):
    import uniscan.core.dewarp as dewarp
    import uniscan.core.geometry as geometry

    def forbidden(*_args, **_kwargs):
        pytest.fail("Image processing/dense map building must run in the backend worker")

    monkeypatch.setattr(dewarp, "apply_dewarp_model", forbidden)
    monkeypatch.setattr(dewarp, "dewarp_model_backward_map", forbidden)
    monkeypatch.setattr(geometry, "warp_perspective_from_points", forbidden)
    spies = [
        QSignalSpy(signal)
        for signal in (canvas.cornersChanged, canvas.curvesChanged, canvas.regionChanged)
    ]
    saved_curves = (
        (0.2, ((0, 0), (0.3, 0.02), (1, 0))),
        (0.5, ((0, 0), (0.5, 0.01), (1, 0))),
        (0.8, ((0, 0), (0.7, 0.02), (1, 0))),
    )
    corners = ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9))
    canvas.set_geometry(corners=corners, curves=saved_curves)
    canvas.set_region((0.1, 0.2, 0.3, 0.4))
    np.testing.assert_allclose(canvas.corners, corners)
    assert canvas.curves == saved_curves
    previous = canvas.corners, canvas.curves
    with pytest.raises(ValueError):
        canvas.set_geometry(corners=corners, curves=((0.5, ((0, 0), (0, 0), (1, 0))),))
    assert (canvas.corners, canvas.curves) == previous
    canvas.set_mode("waves")
    drag(canvas, position(canvas, (0.5, 0.51)), position(canvas, (0.5, 0.55)))
    assert spies[1].count() == 1
    assert spies[0].count() == spies[2].count() == 0


def test_reentrant_commit_slot_can_replace_page_without_undoing_new_geometry(canvas):
    canvas.set_mode("corners")

    def next_page(_corners):
        canvas.set_image(np.zeros((101, 101, 3), dtype=np.uint8))
        canvas.set_geometry(corners=((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)))

    canvas.cornersChanged.connect(next_page)
    drag(canvas, position(canvas, (0, 0)), position(canvas, (0.1, 0.1)))
    assert canvas.image_size == (101, 101)
    np.testing.assert_allclose(canvas.corners[0], (0.2, 0.2))


def test_invalid_image_or_geometry_preserves_previous_source(canvas):
    with pytest.raises(ValueError, match="BGR"):
        canvas.set_image(np.zeros((10, 10), dtype=np.uint8))
    assert canvas.image_size == (301, 201)
    with pytest.raises(ValueError, match="normalized"):
        canvas.set_region((0.4, 0.2, 0.1, 0.9))
    with pytest.raises(ValueError):
        canvas.set_geometry(corners=((float("nan"), 0), (1, 0), (1, 1), (0, 1)))
    with pytest.raises(ValueError, match="mode"):
        canvas.set_mode("decoration")


def test_split_seam_renders_at_source_ratio_after_zoom_and_pan_without_owning_pixels(canvas):
    source = np.full((201, 301, 3), (30, 80, 170), dtype=np.uint8)
    canvas.set_image(source)
    source[:] = 0  # retained canvas pixels must still be the original copied BGR
    saved = canvas.corners, canvas.curves, canvas.region, canvas.mode
    signals = [
        QSignalSpy(signal)
        for signal in (canvas.cornersChanged, canvas.curvesChanged, canvas.regionChanged)
    ]
    for zoom, ratio in ((0.8, 0.3), (1.6, 0.7)):
        canvas.set_zoom(zoom)
        drag(canvas, QPoint(320, 240), QPoint(335, 248), Qt.MouseButton.MiddleButton)
        canvas.set_split_ratio(None)
        original = canvas.grab().toImage()
        canvas.set_split_ratio(ratio)
        rendered = canvas.grab().toImage()
        assert canvas.split_ratio == ratio
        top = position(canvas, (ratio, 0.1))
        bottom = position(canvas, (ratio, 0.9))
        rows = range(top.y(), bottom.y())
        painted = sum(
            any(
                rendered.pixelColor(top.x() + dx, y) != original.pixelColor(top.x() + dx, y)
                for dx in (-1, 0, 1)
            )
            for y in rows
        )
        assert 0.2 * len(rows) < painted < 0.95 * len(rows)  # visible dashes and gaps
        elsewhere = position(canvas, (ratio - 0.1, 0.5))
        assert rendered.pixelColor(elsewhere) == original.pixelColor(elsewhere)
        color = rendered.pixelColor(elsewhere)
        assert (color.red(), color.green(), color.blue()) == (170, 80, 30)
        # Displaying the seam cannot become a correction handle or alter a recipe.
        assert (canvas.corners, canvas.curves, canvas.region, canvas.mode) == saved
        assert canvas.image_size == (301, 201)
        assert all(spy.count() == 0 for spy in signals)
        canvas.set_split_ratio(None)
        assert canvas.grab().toImage() == original


def test_split_ratio_validation_is_atomic_and_page_clear_removes_guide(canvas):
    assert canvas.split_ratio is None
    canvas.set_split_ratio(0.4)
    for invalid in (-0.1, 1.1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="normalized"):
            canvas.set_split_ratio(invalid)
        assert canvas.split_ratio == 0.4
    # Endpoints remain valid for a display guide; business split limits belong
    # to the controller, rather than this image-only widget.
    canvas.set_split_ratio(0)
    assert canvas.split_ratio == 0
    canvas.set_split_ratio(1)
    assert canvas.split_ratio == 1
    canvas.clear()
    assert canvas.split_ratio is None
    assert canvas.image_size == (0, 0)
    canvas.set_split_ratio(0.6)
    canvas.set_image(np.zeros((51, 101, 3), dtype=np.uint8))
    assert canvas.split_ratio is None


def view_signals(canvas):
    return [
        QSignalSpy(signal)
        for signal in (
            canvas.cornersChanged,
            canvas.curvesChanged,
            canvas.regionChanged,
            canvas.geometryRejected,
        )
    ]


def viewport_center(canvas):
    return QPointF(canvas.width() / 2, canvas.height() / 2)


@pytest.mark.parametrize("manual", [False, True])
def test_same_size_refresh_preserves_view_but_resets_geometry_and_copies_pixels(canvas, manual):
    signals = view_signals(canvas)
    if manual:
        wheel(canvas, QPoint(380, 190))
        drag(canvas, QPoint(320, 240), QPoint(357, 219), Qt.MouseButton.MiddleButton)
    canvas.set_geometry(
        corners=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
        curves=((0.5, ((0, 0), (0.5, 0.01), (1, 0))),),
    )
    canvas.set_region((0.2, 0.2, 0.8, 0.8))
    canvas.set_split_ratio(0.4)
    saved = canvas.view_state()
    source_point = canvas.widget_to_normalized(QPoint(300, 220), clamp=False)
    pixels = np.full((201, 301, 3), (12, 70, 210), dtype=np.uint8)
    canvas.set_image(pixels, preserve_view=True)
    pixels[:] = 0
    assert canvas.view_state() == saved
    assert canvas.widget_to_normalized(QPoint(300, 220), clamp=False) == source_point
    assert canvas.corners == ((0, 0), (1, 0), (1, 1), (0, 1))
    assert len(canvas.curves) == 3
    assert all(displacement == 0 for _, points in canvas.curves for _, displacement in points)
    assert canvas.region is canvas.split_ratio is None
    color = canvas.grab().toImage().pixelColor(position(canvas, (0.5, 0.5)))
    assert (color.red(), color.green(), color.blue()) == (210, 70, 12)
    assert all(spy.count() == 0 for spy in signals)


@pytest.mark.parametrize(
    "shape,preserve", [((201, 301), False), ((201, 302), True), ((202, 301), True)]
)
def test_default_refresh_and_changed_dimensions_fit(canvas, shape, preserve):
    canvas.set_zoom(3)
    drag(canvas, QPoint(320, 240), QPoint(355, 270), Qt.MouseButton.MiddleButton)
    signals = view_signals(canvas)
    canvas.set_image(np.zeros((*shape, 3), dtype=np.uint8), preserve_view=preserve)
    state = canvas.view_state()
    height, width = shape
    expected_scale = min((canvas.width() - 64) / width, (canvas.height() - 64) / height)
    assert state["fitted"] is True
    assert state["scale"] == pytest.approx(expected_scale)
    assert state["origin"] == pytest.approx(
        (
            (canvas.width() - width * expected_scale) / 2,
            (canvas.height() - height * expected_scale) / 2,
        )
    )
    assert all(spy.count() == 0 for spy in signals)


def test_manual_resize_and_cached_restore_keep_source_center(canvas, qt_app):
    canvas.set_zoom(2.4, QPointF(410, 175))
    drag(canvas, QPoint(320, 240), QPoint(351, 222), Qt.MouseButton.MiddleButton)
    state = canvas.view_state()
    center = canvas.widget_to_normalized(viewport_center(canvas), clamp=False)
    signals = view_signals(canvas)
    canvas.resize(823, 587)
    qt_app.processEvents()
    np.testing.assert_allclose(
        canvas.widget_to_normalized(viewport_center(canvas), clamp=False), center
    )
    assert canvas.zoom_factor == state["scale"]
    resized = canvas.view_state()
    canvas.set_image(np.zeros((201, 301, 3), dtype=np.uint8))
    assert canvas.restore_view_state(state) is True
    assert canvas.view_state() == resized
    # Resizing back and restoring the same snapshot recovers the exact origin.
    canvas.resize(640, 480)
    qt_app.processEvents()
    assert canvas.restore_view_state(state) is True
    assert canvas.view_state() == state
    assert all(spy.count() == 0 for spy in signals)


def test_cached_fitted_state_uses_current_widget_dimensions_and_keeps_auto_fit(canvas, qt_app):
    saved = canvas.view_state()
    canvas.set_zoom(3)
    canvas.resize(901, 623)
    qt_app.processEvents()
    signals = view_signals(canvas)
    assert canvas.restore_view_state(saved) is True
    restored = canvas.view_state()
    canvas.fit_image()
    assert canvas.view_state() == restored
    assert restored["scale"] != saved["scale"]
    canvas.resize(701, 501)
    qt_app.processEvents()
    assert canvas.view_state()["fitted"] is True
    assert canvas.zoom_factor != restored["scale"]
    assert all(spy.count() == 0 for spy in signals)


def test_view_snapshots_are_detached_and_do_not_restore_geometry_or_cross_cache_keys(canvas):
    signals = view_signals(canvas)
    cache = {}
    for page in ("page-a", "page-b"):
        for stage in ("boundary", "dewarp"):
            for side in ("input", "output"):
                index = len(cache)
                canvas.set_image(np.full((201, 301, 3), index, dtype=np.uint8))
                canvas.set_zoom(0.8 + index * 0.2)
                drag(
                    canvas,
                    QPoint(320, 240),
                    QPoint(323 + index, 244 + index),
                    Qt.MouseButton.MiddleButton,
                )
                cache[page, stage, side] = canvas.view_state()
    for key, state in reversed(tuple(cache.items())):
        canvas.set_image(np.full((201, 301, 3), 200, dtype=np.uint8))
        canvas.set_region((0.1, 0.2, 0.8, 0.9))
        geometry = canvas.corners, canvas.curves, canvas.region
        assert canvas.restore_view_state(cache[key]) is True
        assert canvas.view_state() == state
        assert (canvas.corners, canvas.curves, canvas.region) == geometry
    detached = canvas.view_state()
    detached["origin"] = (999, 888)
    detached["size"] = (5, 6)
    assert canvas.view_state() == cache[key]
    canvas.fit_image()
    assert cache[key] == state
    assert all(spy.count() == 0 for spy in signals)


@pytest.mark.parametrize(
    "patch",
    [
        {"size": (302, 201)},
        {"size": (301, 202)},
        {"size": (301,)},
        {"size": (301.0, 201.0)},
        {"scale": 0},
        {"scale": -1},
        {"scale": True},
        {"scale": float("nan")},
        {"scale": float("inf")},
        {"scale": None},
        {"origin": (float("nan"), 0)},
        {"origin": (0, float("inf"))},
        {"origin": (0,)},
        {"origin": None},
        {"fitted": "False"},
        {"fitted": 1},
        {"viewport_size": (-1, 480)},
        {"viewport_size": (640, float("nan"))},
        {"viewport_size": (640,)},
        {"viewport_size": None},
        {"scale": 1e-320, "origin": (1e308, 0)},
    ],
)
def test_invalid_cached_state_is_rejected_atomically_without_signals(canvas, patch):
    canvas.set_zoom(1.4)
    saved = canvas.view_state()
    state = {**saved, **patch}
    signals = view_signals(canvas)
    assert canvas.restore_view_state(state) is False
    assert canvas.view_state() == saved
    assert all(spy.count() == 0 for spy in signals)


@pytest.mark.parametrize("state", [None, [], {}, {"size": (301, 201)}])
def test_incomplete_cached_state_is_rejected(canvas, state):
    saved = canvas.view_state()
    assert canvas.restore_view_state(state) is False
    assert canvas.view_state() == saved


def test_empty_canvas_cannot_restore_and_equal_sized_reload_after_clear_fits(canvas):
    canvas.set_zoom(2)
    saved = canvas.view_state()
    canvas.clear()
    empty = canvas.view_state()
    assert canvas.restore_view_state(saved) is False
    assert canvas.restore_view_state(empty) is False
    assert canvas.view_state() == empty
    canvas.set_image(np.zeros((201, 301, 3), dtype=np.uint8), preserve_view=True)
    assert canvas.view_state()["fitted"] is True


@pytest.mark.parametrize("action", ["refresh", "restore"])
@pytest.mark.parametrize(
    "mode,point",
    [
        ("corners", (0, 0)),
        ("waves", (0.5, 0.5)),
        ("region", (0.2, 0.2)),
    ],
)
def test_refresh_or_restore_cancels_pending_geometry_edit(canvas, action, mode, point):
    canvas.set_region((0.2, 0.2, 0.8, 0.8))
    canvas.set_mode(mode)
    saved_geometry = canvas.corners, canvas.curves, canvas.region
    saved_view = canvas.view_state()
    signals = view_signals(canvas)
    at = position(canvas, point)
    end = at + QPoint(20, 15)
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=at)
    QTest.mouseMove(canvas, end)
    assert (canvas.corners, canvas.curves, canvas.region) != saved_geometry
    if action == "refresh":
        canvas.set_image(np.zeros((201, 301, 3), dtype=np.uint8), preserve_view=True)
        expected_geometry = canvas.corners, canvas.curves, canvas.region
    else:
        assert canvas.restore_view_state(saved_view) is True
        expected_geometry = saved_geometry
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=end)
    assert (canvas.corners, canvas.curves, canvas.region) == expected_geometry
    assert canvas.view_state() == saved_view
    assert all(spy.count() == 0 for spy in signals)


def test_refresh_and_restore_cancel_pan_so_old_release_cannot_move_new_view(canvas):
    canvas.set_zoom(1.3)
    state = canvas.view_state()
    for action in ("refresh", "restore"):
        at, end = QPoint(320, 240), QPoint(345, 260)
        QTest.mousePress(canvas, Qt.MouseButton.MiddleButton, pos=at)
        QTest.mouseMove(canvas, end)
        if action == "refresh":
            current = canvas.view_state()
            canvas.set_image(np.zeros((201, 301, 3), dtype=np.uint8), preserve_view=True)
        else:
            assert canvas.restore_view_state(state) is True
            current = state
        QTest.mouseRelease(canvas, Qt.MouseButton.MiddleButton, pos=end + QPoint(30, 20))
        assert canvas.view_state() == current
