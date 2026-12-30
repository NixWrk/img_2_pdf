"""Portable Qt image inspection and source-coordinate geometry editing.

Integration contract
--------------------
``ImageCanvas(parent=None)`` owns a detached copy of a uint8 BGR image. It never
warps, dewarps, detects or publishes pixels. Connect the release-time signals to
the application's backend worker, where the full-resolution core safety gates
must run. Calling setters (including after a worker completes) emits no edit.

``image_size`` is (width, height), or (0, 0) when empty. Corner/region coordinates
are normalized source pixel centres: multiply x/y by width-1/height-1 for core
perspective requests. Wave coordinates use the existing DewarpModel convention:
(normalized x, displacement/page height), with separate normalized vertical
anchors. Overlays refer to the supplied stage INPUT image, never sampled output.

``set_geometry(corners=None, curves=None, *, outline=False)`` loads a complete
geometry snapshot. None resets that part. In view mode, outline=True shows a
read-only crop guide. Curves accepts anchored core curves, a DewarpModel, or a
curvesChanged payload. A legacy single-profile model expands to three guides.
``set_region(rectangle_or_none)`` loads a saved protected rectangle separately.
``set_split_ratio(float_or_none)`` shows an optional dashed vertical spread seam
at normalized x in [0, 1]. It is display-only, emits no edit and adds no drag
mode. ``split_ratio`` exposes that state; clear/set_image reset it to None.
``corners``, ``curves`` and ``region`` return immutable tuples. ``dewarp_model``
builds DewarpModel(method='textline', source='user') without processing pixels.
curvesChanged emits {"control_curves": tuple, "control_points": middle_tuple}.

View: left-drag to pan. Any mode: middle-drag or Space+left-drag to pan;
Ctrl+wheel zooms under the pointer. ``set_zoom(scale, center=None)`` sets logical
display pixels/source pixel; ``fit_image()`` restores automatic fit on resize.
``set_image(image, *, preserve_view=False)`` always resets geometry and cancels
gestures. With preserve_view=True, equal image dimensions retain scale, origin
and fitted mode; different dimensions fit. ``view_state()`` returns a detached
dict (size, scale, origin, fitted, viewport_size), containing only view values.
``restore_view_state(state)`` returns False without changes for invalid/empty or
dimension-mismatched states. Fitted states fit the current widget; manual states
keep scale and the source point at the viewport centre across widget resizing.
The caller owns cache keys (page, stage, input/output) and must invalidate cached
states when the actual source identity changes, even if dimensions stay equal.
Corners: drag one of four handles. Waves: drag points or left-margin anchor
handles; Alt+left near a curve adds a point; right-click a point removes it
(minimum three per curve). Region: drag a rectangle or resize its corner handles.
Escape cancels a gesture. Mode/image/snapshot changes also cancel an active edit,
so a page switch can never emit the previous page's draft. Invalid gestures retain
the prior geometry and emit geometryRejected(str), not a processing request.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import QWidget

from uniscan.core.dewarp import (
    DEWARP_METHOD_TEXTLINE,
    DewarpModel,
    interpolate_control_curve,
    normalize_control_curves,
)
from uniscan.core.geometry import order_quad_points, prepare_perspective_warp


_FULL_CORNERS = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
_FLAT_POINTS = tuple((x, 0.0) for x in (0.0, 0.25, 0.5, 0.75, 1.0))
_DEFAULT_CURVES = tuple((anchor, _FLAT_POINTS) for anchor in (0.25, 0.5, 0.75))
_MODES = {"view", "corners", "waves", "region"}
_HIT_RADIUS = 14.0  # logical viewport pixels, independent of image zoom/DPI
_DRAW_RADIUS = 6.0
_FIT_MARGIN = 32.0


class ImageCanvas(QWidget):
    """An image and lightweight editable overlays, independent of app/Tk state."""

    cornersChanged = Signal(object)
    curvesChanged = Signal(object)
    regionChanged = Signal(object)
    geometryRejected = Signal(str)

    def __init__(self, parent=None, *, fit_margin=_FIT_MARGIN):
        super().__init__(parent)
        self._fit_margin = max(_HIT_RADIUS, float(fit_margin))
        self._source: np.ndarray | None = None
        self._image = QImage()
        self._fit_preview = QImage()
        self._mode = "view"
        self._corners = _FULL_CORNERS
        self._outline = False
        self._curves = _DEFAULT_CURVES
        self._columns = False
        self._region = None
        self._split_ratio = None
        self._scale = 1.0
        self._origin = QPointF()
        self._fitted = True
        self._drag = None
        self._snapshot = None
        self._press_position = QPointF()
        self._pan_origin = QPointF()
        self._grab_offset = QPointF()
        self._region_start = None
        self._space_down = False
        self._message = ""
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName("Document image and geometry editor")
        self.set_mode("view")

    def sizeHint(self):
        return QSize(640, 480)

    @property
    def image_size(self):
        return self._image.width(), self._image.height()

    @property
    def mode(self):
        return self._mode

    @property
    def corners(self):
        return self._corners

    @property
    def curves(self):
        return self._curves

    @property
    def region(self):
        return self._region

    @property
    def split_ratio(self):
        return self._split_ratio

    @property
    def zoom_factor(self):
        return self._scale

    @property
    def dewarp_model(self):
        middle = min(self._curves, key=lambda curve: abs(curve[0] - 0.5))[1]
        return DewarpModel(
            method=DEWARP_METHOD_TEXTLINE,
            control_points=middle,
            control_curves=self._curves,
            source="user",
        )

    def set_image(self, image, *, preserve_view=False):
        """Replace pixels/geometry silently; optionally keep an equal-sized view."""
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.shape[0]
            or not image.shape[1]
        ):
            raise ValueError("Canvas image must be a nonempty uint8 BGR array.")
        source = np.array(image, copy=True, order="C")
        height, width = source.shape[:2]
        display = QImage(
            source.data, width, height, source.strides[0], QImage.Format.Format_BGR888
        ).copy()
        if display.isNull():
            raise ValueError("Qt could not allocate the canvas image.")
        keep_view = preserve_view and self.image_size == (width, height)
        self._cancel_gesture()
        self._source, self._image = source, display
        self._fit_preview = QImage()
        self._corners, self._curves, self._region = _FULL_CORNERS, _DEFAULT_CURVES, None
        self._outline = False
        self._split_ratio = None
        self._message = ""
        if keep_view:
            self.update()
        else:
            self.fit_image()

    def view_state(self):
        """Return an independent view-only snapshot suitable for a caller's cache."""
        return {
            "size": self.image_size,
            "scale": self._scale,
            "origin": (self._origin.x(), self._origin.y()),
            "fitted": self._fitted,
            "viewport_size": (self.width(), self.height()),
        }

    def restore_view_state(self, state):
        """Restore a compatible snapshot silently, or return False atomically.

        A snapshot lacking viewport_size uses the current widget size, so its
        origin is restored exactly. Cached snapshots from view_state include it
        to retain the source-coordinate centre when the widget size differs.
        """
        if self._image.isNull() or not isinstance(state, Mapping):
            return False
        try:
            size = tuple(state["size"])
            if (
                len(size) != 2
                or any(isinstance(value, bool) or not isinstance(value, int) for value in size)
                or size != self.image_size
                or not isinstance(state["fitted"], bool)
            ):
                return False
            scale = float(state["scale"])
            origin = tuple(map(float, state["origin"]))
            viewport = tuple(map(float, state.get("viewport_size", (self.width(), self.height()))))
            if (
                isinstance(state["scale"], bool)
                or not math.isfinite(scale)
                or scale <= 0
                or len(origin) != 2
                or len(viewport) != 2
                or not all(math.isfinite(value) for value in (*origin, *viewport))
                or any(value < 0 for value in viewport)
            ):
                return False
            # Shift by half the viewport delta, preserving the image-relative
            # centre without clamping an intentionally panned/zoomed view.
            restored_origin = (
                origin[0] + (self.width() - viewport[0]) / 2,
                origin[1] + (self.height() - viewport[1]) / 2,
            )
            if not state["fitted"] and not all(
                math.isfinite(value)
                for value in (
                    *restored_origin,
                    (viewport[0] / 2 - origin[0]) / scale,
                    (viewport[1] / 2 - origin[1]) / scale,
                )
            ):
                return False
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        self._cancel_gesture()
        if state["fitted"]:
            self.fit_image()
        else:
            self._scale, self._origin, self._fitted = scale, QPointF(*restored_origin), False
            self.update()
        return True

    def clear(self):
        self._cancel_gesture()
        self._source = None
        self._image = QImage()
        self._fit_preview = QImage()
        self._corners, self._curves, self._region = _FULL_CORNERS, _DEFAULT_CURVES, None
        self._outline = False
        self._split_ratio = None
        self._origin, self._scale, self._fitted = QPointF(), 1.0, True
        self._message = ""
        self.update()

    def set_mode(self, mode):
        if mode not in _MODES:
            raise ValueError(f"Unknown image canvas mode: {mode!r}")
        self._cancel_gesture()
        refit = self._fitted and (self._mode == "view") != (mode == "view")
        self._mode = mode
        if refit:
            self.fit_image()
        instructions = {
            "view": "Drag to pan. Ctrl+wheel to zoom. F to fit.",
            "corners": "Drag page corners. Escape cancels. Middle-drag to pan.",
            "waves": "Drag points or margin anchors. Alt+click a curve to add a point; "
            "right-click a point to remove. Escape cancels.",
            "region": "Drag a protected rectangle or its corners. Escape cancels.",
        }
        self.setToolTip(instructions[mode])
        self.setAccessibleDescription(instructions[mode])
        self._message = ""
        self.unsetCursor()
        self.update()

    def analysis_gray(self):
        """Provide the current stage input without giving callers writable image storage."""
        if self._source is None:
            return None
        import cv2

        return cv2.cvtColor(self._source, cv2.COLOR_BGR2GRAY)

    def set_geometry(self, corners=None, curves=None, *, outline=False, columns=False):
        """Validate the whole snapshot before replacing any displayed geometry."""
        new_corners = _FULL_CORNERS if corners is None else self._validated_corners(corners)
        if isinstance(curves, DewarpModel):
            curves = curves.control_curves or tuple(
                (anchor, curves.control_points) for anchor in (0.25, 0.5, 0.75)
            )
        elif isinstance(curves, Mapping):
            curves = curves["control_curves"]
        new_curves = _DEFAULT_CURVES if curves is None else normalize_control_curves(curves)
        self._cancel_gesture()
        self._corners, self._curves = new_corners, new_curves
        self._columns = columns
        self._outline = outline and corners is not None
        self._message = ""
        self.update()

    def set_region(self, region):
        if region is not None:
            values = np.asarray(region, dtype=float)
            if values.shape != (4,) or not np.isfinite(values).all():
                raise ValueError("Protected region must contain four finite coordinates.")
            x0, y0, x1, y1 = map(float, values)
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("Protected region must be a nonempty normalized rectangle.")
            region = x0, y0, x1, y1
        self._cancel_gesture()
        self._region = region
        self._message = ""
        self.update()

    def fit_image(self):
        self._cancel_gesture()
        self._fitted = True
        width, height = self.image_size
        if width and height:
            self._scale = self._fit_scale()
            self._origin = QPointF(
                (self.width() - width * self._scale) / 2,
                (self.height() - height * self._scale) / 2,
            )
        self.update()

    def set_split_ratio(self, ratio: float | None):
        """Show a source-coordinate spread guide without altering pixels/geometry."""
        if ratio is not None:
            ratio = float(ratio)
            if not math.isfinite(ratio) or not 0 <= ratio <= 1:
                raise ValueError("Split ratio must be finite and normalized to [0, 1].")
        self._split_ratio = ratio
        self.update()

    def set_zoom(self, scale, center=None):
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Zoom scale must be finite and positive.")
        if self._image.isNull():
            return
        # Extremely large inputs still need their native fit scale as a lower bound.
        minimum = min(self._fit_scale(), 0.02)
        scale = min(32.0, max(minimum, scale))
        center = QPointF(self.rect().center()) if center is None else QPointF(center)
        source_position = (center - self._origin) / self._scale
        self._origin = center - source_position * scale
        self._scale, self._fitted = scale, False
        self.update()

    def _fit_scale(self):
        width, height = self.image_size
        # Preserve room for handles in edit modes. Narrow comparison panes only
        # need a small gutter between the page and the edge of the viewport.
        margin = self._fit_margin
        if self._mode == "view":
            margin = min(margin, max(10, min(self.width(), self.height()) * margin / 400))
        return min(
            max(1.0, self.width() - 2 * margin) / max(1, width),
            max(1.0, self.height() - 2 * margin) / max(1, height),
        )

    def normalized_to_widget(self, point):
        """Source-pixel-centre coordinates to logical QWidget coordinates."""
        width, height = self.image_size
        return (
            self._origin
            + QPointF(
                float(point[0]) * max(0, width - 1) + 0.5,
                float(point[1]) * max(0, height - 1) + 0.5,
            )
            * self._scale
        )

    def widget_to_normalized(self, point, *, clamp=True):
        width, height = self.image_size
        if not width or not height:
            raise ValueError("Load an image before converting coordinates.")
        pixel = (QPointF(point) - self._origin) / self._scale
        x = (pixel.x() - 0.5) / max(1, width - 1)
        y = (pixel.y() - 0.5) / max(1, height - 1)
        if clamp:
            x, y = max(0.0, min(1.0, x)), max(0.0, min(1.0, y))
        return x, y

    def _validated_corners(self, corners, *, preserve_order=False):
        values = np.asarray(corners, dtype=float)
        if (
            values.shape != (4, 2)
            or not np.isfinite(values).all()
            or np.any(values < 0)
            or np.any(values > 1)
        ):
            raise ValueError("Page corners must be four finite normalized x/y pairs.")
        width, height = self.image_size
        size = np.array((max(1, width - 1), max(1, height - 1)), dtype=float)
        pixels = values * size
        if preserve_order:
            edges = np.roll(pixels, -1, axis=0) - pixels
            cross = edges[:, 0] * np.roll(edges[:, 1], -1)
            cross -= edges[:, 1] * np.roll(edges[:, 0], -1)
            if np.any(cross <= 1e-3):
                raise ValueError("Keep the four page corners in a convex, uncrossed outline.")
        if self._source is None:
            # Validate shape before an image is present with useful pixel-scale tolerances.
            ordered = order_quad_points(values * 1000) / 1000
        else:
            ordered, _destination, _output_size = prepare_perspective_warp(self._source, pixels)
            ordered = ordered / size
        return tuple((float(x), float(y)) for x, y in ordered)

    def _wave_position(self, anchor, point):
        width, height = self.image_size
        if self._columns:
            return (
                self._origin
                + QPointF(
                    anchor * max(0, width - 1) + point[1] * width + 0.5,
                    point[0] * max(0, height - 1) + 0.5,
                )
                * self._scale
            )
        # Core displacements are fractions of HEIGHT, not height-1.
        return (
            self._origin
            + QPointF(
                point[0] * max(0, width - 1) + 0.5,
                anchor * max(0, height - 1) + point[1] * height + 0.5,
            )
            * self._scale
        )

    def _anchor_position(self, anchor):
        if self._columns:
            return self.normalized_to_widget((anchor, 0)) - QPointF(0, 20)
        return self.normalized_to_widget((0, anchor)) - QPointF(20, 0)

    def _handles(self):
        if self._mode == "corners":
            return [
                (("corner", index), self.normalized_to_widget(point))
                for index, point in enumerate(self._corners)
            ]
        if self._mode == "waves":
            handles = []
            for curve_index, (anchor, points) in enumerate(self._curves):
                handles.append((("anchor", curve_index), self._anchor_position(anchor)))
                handles.extend(
                    (("wave", curve_index, index), self._wave_position(anchor, point))
                    for index, point in enumerate(points)
                )
            return handles
        if self._mode == "region" and self._region is not None:
            x0, y0, x1, y1 = self._region
            return [
                (("region-corner", index), self.normalized_to_widget(point))
                for index, point in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
            ]
        return []

    def _hit_handle(self, position):
        handles = self._handles()
        if not handles:
            return None
        key, location = min(
            handles,
            key=lambda item: (item[1].x() - position.x()) ** 2 + (item[1].y() - position.y()) ** 2,
        )
        delta = location - position
        return key if math.hypot(delta.x(), delta.y()) <= _HIT_RADIUS else None

    def _near_curve(self, position):
        x, y = self.widget_to_normalized(position, clamp=False)
        if self._columns:
            x, y = y, x
        if not 0 <= x <= 1:
            return None
        height = self.image_size[0 if self._columns else 1]
        candidates = []
        for index, (anchor, points) in enumerate(self._curves):
            displacement = float(interpolate_control_curve(points, np.array([x]), extend=False)[0])
            location = self._wave_position(anchor, (x, displacement))
            delta = position - location
            distance = abs(delta.x() if self._columns else delta.y())
            if distance <= _HIT_RADIUS:
                candidates.append((distance, index, x, (y - anchor) * (height - 1) / height))
        return min(candidates) if candidates else None

    def _cancel_gesture(self):
        if self._snapshot is not None:
            self._corners, self._curves, self._region = self._snapshot
        self._drag, self._snapshot, self._region_start = None, None, None
        self._grab_offset = QPointF()
        self.unsetCursor()

    def mousePressEvent(self, event):
        if self._image.isNull():
            return super().mousePressEvent(event)
        position = event.position()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self._cancel_gesture()
        self._press_position, self._pan_origin = position, QPointF(self._origin)
        button = event.button()
        if button == Qt.MouseButton.MiddleButton or (
            button == Qt.MouseButton.LeftButton and (self._mode == "view" or self._space_down)
        ):
            self._drag = ("pan",)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            handle = self._hit_handle(position)
            self._snapshot = self._corners, self._curves, self._region
            if button == Qt.MouseButton.RightButton and handle and handle[0] == "wave":
                self._drag = ("remove", *handle[1:])
            elif button == Qt.MouseButton.LeftButton and handle:
                self._drag = handle
                self._grab_offset = dict(self._handles())[handle] - position
            elif (
                button == Qt.MouseButton.LeftButton
                and self._mode == "waves"
                and event.modifiers() & Qt.KeyboardModifier.AltModifier
            ):
                near = self._near_curve(position)
                if near is not None:
                    _distance, curve_index, x, displacement = near
                    anchor, points = self._curves[curve_index]
                    if all(abs(x - point[0]) > 0.005 for point in points) and len(points) < 32:
                        updated = tuple(sorted((*points, (x, displacement))))
                        curves = list(self._curves)
                        curves[curve_index] = anchor, updated
                        self._curves = normalize_control_curves(curves)
                        self._drag = ("new-wave", curve_index, updated.index((x, displacement)))
            elif button == Qt.MouseButton.LeftButton and self._mode == "region":
                x, y = self.widget_to_normalized(position, clamp=False)
                if 0 <= x <= 1 and 0 <= y <= 1:
                    self._region_start = (x, y)
                    self._drag = ("region",)
            if self._drag is None:
                self._snapshot = None
        self._message = ""
        event.accept()
        self.update()

    def _apply_drag(self, position):
        kind = self._drag[0]
        if kind == "pan":
            self._origin = self._pan_origin + position - self._press_position
            self._fitted = False
            return
        x, y = self.widget_to_normalized(position + self._grab_offset)
        if kind == "corner":
            points = list(self._corners)
            points[self._drag[1]] = x, y
            self._corners = self._validated_corners(points, preserve_order=True)
        elif kind in {"wave", "new-wave", "anchor"}:
            if self._columns:
                x, y = y, x
            curve_index = self._drag[1]
            anchor, points = self._curves[curve_index]
            curves = list(self._curves)
            if kind == "anchor":
                lower = self._curves[curve_index - 1][0] + 0.02 if curve_index else 0.0
                upper = (
                    self._curves[curve_index + 1][0] - 0.02
                    if curve_index + 1 < len(curves)
                    else 1.0
                )
                anchor = min(upper, max(lower, y))
            else:
                point_index = self._drag[2]
                points = list(points)
                # Keep point identity/order while allowing arbitrary nonuniform knots.
                lower = points[point_index - 1][0] + 0.005 if point_index else 0.0
                upper = points[point_index + 1][0] - 0.005 if point_index + 1 < len(points) else 1.0
                if lower > upper:
                    raise ValueError("Curve points are too close; separate adjacent points.")
                height = self.image_size[0 if self._columns else 1]
                displacement = (y - anchor) * max(0, height - 1) / height
                points[point_index] = min(upper, max(lower, x)), max(-0.25, min(0.25, displacement))
            curves[curve_index] = anchor, points
            self._curves = normalize_control_curves(curves)
        elif kind in {"region", "region-corner"}:
            if kind == "region":
                x0, y0 = self._region_start
                x1, y1 = x, y
            else:
                x0, y0, x1, y1 = self._snapshot[2]
                opposite = ((x1, y1), (x0, y1), (x0, y0), (x1, y0))[self._drag[1]]
                x0, y0 = opposite
                x1, y1 = x, y
            if abs(x1 - x0) > 0.002 and abs(y1 - y0) > 0.002:
                self._region = min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            try:
                self._apply_drag(event.position())
                self._message = ""
            except ValueError as exc:
                self._message = str(exc)
            self.update()
            event.accept()
        else:
            handle = self._hit_handle(event.position())
            self.setCursor(Qt.CursorShape.SizeAllCursor if handle else Qt.CursorShape.ArrowCursor)
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag is None:
            return super().mouseReleaseEvent(event)
        kind, snapshot = self._drag[0], self._snapshot
        if kind in {"corner", "wave", "anchor", "region-corner"}:
            delta = event.position() - self._press_position
            if math.hypot(delta.x(), delta.y()) < 2:
                self._cancel_gesture()
                self.update()
                event.accept()
                return
        try:
            if kind == "remove":
                curve_index, point_index = self._drag[1:]
                anchor, points = self._curves[curve_index]
                if len(points) <= 3:
                    raise ValueError("A page curve needs at least three control points.")
                curves = list(self._curves)
                curves[curve_index] = anchor, points[:point_index] + points[point_index + 1 :]
                self._curves = normalize_control_curves(curves)
            else:
                self._apply_drag(event.position())
            payload = None
            if snapshot is not None:
                if kind == "corner" and self._corners != snapshot[0]:
                    payload = self.cornersChanged, self._corners
                elif kind in {"wave", "new-wave", "anchor", "remove"}:
                    if self._curves == snapshot[1]:
                        self._cancel_gesture()
                        self.update()
                        event.accept()
                        return
                    model = self.dewarp_model
                    payload = (
                        self.curvesChanged,
                        {
                            "control_curves": model.control_curves,
                            "control_points": model.control_points,
                        },
                    )
                elif kind in {"region", "region-corner"} and self._region != snapshot[2]:
                    payload = self.regionChanged, self._region
            # Clear gesture ownership BEFORE notifying main: its slot may switch page.
            self._drag, self._snapshot, self._region_start = None, None, None
            self._message = ""
            if payload is not None:
                payload[0].emit(payload[1])
        except ValueError as exc:
            self._cancel_gesture()
            self._message = str(exc)
            self.geometryRejected.emit(self._message)
        self.unsetCursor()
        self.update()
        event.accept()

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and not self._image.isNull():
            delta = event.angleDelta().y()
            if not delta:
                delta = event.pixelDelta().y()
            factor = 1.2 ** max(-8.0, min(8.0, delta / 120.0))
            self.set_zoom(self._scale * factor, event.position())
            event.accept()
        else:
            # Leave normal wheel scrolling to the containing inspector/window.
            event.ignore()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self._cancel_gesture()
            self._message = ""
            self.update()
            event.accept()
        elif event.key() == Qt.Key.Key_Space:
            self._space_down = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
        elif event.key() == Qt.Key.Key_F:
            self.fit_image()
            event.accept()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self._space_down = False
            self.unsetCursor()
            event.accept()
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self._space_down = False
        self._cancel_gesture()
        self.update()
        super().focusOutEvent(event)

    def resizeEvent(self, event):
        if self._fitted:
            self.fit_image()
        elif event.oldSize().isValid():
            self._cancel_gesture()
            delta = event.size() - event.oldSize()
            self._origin += QPointF(delta.width() / 2, delta.height() / 2)
        super().resizeEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        palette = self.palette()
        painter.fillRect(self.rect(), palette.brush(QPalette.ColorRole.Base))
        if self._image.isNull():
            painter.setPen(palette.color(QPalette.ColorRole.Text))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select a page to inspect")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        width, height = self.image_size
        page = QRectF(self._origin, QSize(width, height).toSizeF() * self._scale)
        dark = palette.color(QPalette.ColorRole.Base).lightnessF() < 0.5
        edge_color = QColor(Qt.GlobalColor.white if dark else Qt.GlobalColor.black)
        edge_color.setAlphaF(0.1)
        painter.fillRect(page.adjusted(-1, -1, 1, 1), edge_color)
        display = self._image
        # A single bilinear sample can miss fine strokes when fitting a large
        # scan. Cache one area-downsampled view, never the interactive zooms.
        ratio = self.devicePixelRatioF()
        if self._fitted and self._scale * ratio < 0.5:
            size = (page.size() * ratio).toSize().expandedTo(QSize(1, 1))
            if self._fit_preview.size() != size:
                self._fit_preview = self._image.scaled(
                    size,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            if not self._fit_preview.isNull():
                display = self._fit_preview
        painter.drawImage(page, display)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        accent = palette.color(QPalette.ColorRole.Highlight)
        edge = palette.color(QPalette.ColorRole.Light)

        def draw_geometry(path, width=2, style=Qt.PenStyle.SolidLine):
            # Two contours keep guides visible on both light paper and dark scans.
            for color, stroke_width in ((edge, width + 2), (accent, width)):
                pen = QPen(
                    color, stroke_width, style, Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin
                )
                if style == Qt.PenStyle.DashLine:
                    # QPen dash lengths use stroke widths: align both contours' gaps.
                    pen.setDashPattern([4 * width / stroke_width, 2 * width / stroke_width])
                painter.setPen(pen)
                painter.drawPath(path)

        if self._split_ratio is not None:
            path = QPainterPath()
            path.moveTo(self.normalized_to_widget((self._split_ratio, 0)))
            path.lineTo(self.normalized_to_widget((self._split_ratio, 1)))
            draw_geometry(path, style=Qt.PenStyle.DashLine)
        if self._mode == "corners" or (self._mode == "view" and self._outline):
            path = QPainterPath()
            path.moveTo(self.normalized_to_widget(self._corners[0]))
            for point in self._corners[1:]:
                path.lineTo(self.normalized_to_widget(point))
            path.closeSubpath()
            draw_geometry(path)
        elif self._mode == "waves":
            samples = np.linspace(0, 1, 160)
            for anchor, points in self._curves:
                path = QPainterPath()
                profile = interpolate_control_curve(points, samples, extend=False)
                path.moveTo(self._wave_position(anchor, (samples[0], float(profile[0]))))
                for x, displacement in zip(samples[1:], profile[1:]):
                    path.lineTo(self._wave_position(anchor, (float(x), float(displacement))))
                draw_geometry(path)
                baseline = QPainterPath()
                baseline.moveTo(self._anchor_position(anchor))
                baseline.lineTo(
                    self.normalized_to_widget((anchor, 1) if self._columns else (1, anchor))
                )
                draw_geometry(baseline, width=1, style=Qt.PenStyle.DashLine)
        elif self._mode == "region" and self._region is not None:
            x0, y0, x1, y1 = self._region
            fill = QColor(accent)
            fill.setAlpha(40)
            path = QPainterPath()
            path.addRect(
                QRectF(self.normalized_to_widget((x0, y0)), self.normalized_to_widget((x1, y1)))
            )
            painter.fillPath(path, fill)
            draw_geometry(path)
        for key, location in self._handles():
            painter.setBrush(accent)
            radius = _DRAW_RADIUS + (2 if key == self._drag else 0)
            for color, stroke_width in ((accent, 4), (edge, 2)):
                painter.setPen(QPen(color, stroke_width))
                painter.drawEllipse(location, radius, radius)
        if self._message:
            painter.setPen(palette.color(QPalette.ColorRole.Text))
            painter.fillRect(
                QRectF(0, self.height() - 48, self.width(), 48),
                palette.brush(QPalette.ColorRole.Base),
            )
            painter.drawText(
                QRectF(12, self.height() - 44, self.width() - 24, 40),
                Qt.TextFlag.TextWordWrap,
                self._message,
            )
        if self.hasFocus():
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(accent, 1, Qt.PenStyle.DotLine))
            painter.drawRect(self.rect().adjusted(1, 1, -2, -2))
