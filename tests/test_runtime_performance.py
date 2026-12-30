"""Numerical and session invariants for the CPU fast paths."""

import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from uniscan.core import docshadow, orientation, uvdoc


@pytest.mark.parametrize(
    ("module", "cpus", "threads"), [(uvdoc, 16, 6), (uvdoc, 4, 0), (docshadow, 16, 0)]
)
def test_cpu_pool_options_are_local_to_the_cached_session(monkeypatch, module, cpus, threads):
    entries = {}
    options = SimpleNamespace(intra_op_num_threads=0, add_session_config_entry=entries.__setitem__)
    sessions = []

    def create_session(path, *, sess_options, providers):
        sessions.append((path, sess_options, providers))
        return object()

    runtime = SimpleNamespace(SessionOptions=lambda: options, InferenceSession=create_session)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    local_os = SimpleNamespace(environ={module.MODEL_ENV_VAR: __file__}, cpu_count=lambda: cpus)
    monkeypatch.setattr(module, "os", local_os)
    monkeypatch.setattr(module, "_session_cache", {})

    assert module._load_session() is module._load_session()
    assert sessions == [(__file__, options, ["CPUExecutionProvider"])]
    assert options.intra_op_num_threads == threads
    assert entries == {"session.intra_op.allow_spinning": "0"}


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_model_input_is_contiguous_and_preserves_rgb_values(channels):
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (83, 91, channels), dtype=np.uint8)
    if channels == 1:
        image = image[:, :, 0]
    image = image[:, ::-1]
    for module, size in [(uvdoc, uvdoc.UVDOC_INPUT_SIZE), (docshadow, (37, 31))]:
        if module is uvdoc:
            tensor = module._prepare_input(image)
            source = image
        else:
            tensor = module._prepare_input(image, size)
            source = module._to_bgr(image)
        resized = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB if resized.ndim == 2 else cv2.COLOR_BGR2RGB)
        reference = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        assert tensor.flags.c_contiguous
        np.testing.assert_array_equal(tensor, reference, strict=True)


@pytest.mark.parametrize("size", [(2, 2), (89, 64), (135, 131)])
def test_uvdoc_strips_match_full_bilinear_interpolation(size):
    grid = np.random.default_rng(7).uniform(-1.2, 1.2, (2, 9, 7)).astype(np.float32)
    width, height = size
    x = np.linspace(0, grid.shape[2] - 1, width, dtype=np.float32)
    y = np.linspace(0, grid.shape[1] - 1, height, dtype=np.float32)
    left, top = x.astype(np.intp), y.astype(np.intp)
    right = np.minimum(left + 1, grid.shape[2] - 1)
    bottom = np.minimum(top + 1, grid.shape[1] - 1)
    wx = (x - left).astype(np.float32)
    wy = (y - top).astype(np.float32)[:, None]

    maps = uvdoc.grid_to_backward_map(grid[None], size=size)
    for channel, actual, extent in zip(grid, maps, size, strict=True):
        horizontal = channel[:, left] * (1.0 - wx) + channel[:, right] * wx
        normalized = horizontal[top] * (1.0 - wy) + horizontal[bottom] * wy
        reference = (normalized + 1.0) * 0.5 * (extent - 1)
        assert actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, reference, strict=True)


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_gain_strips_preserve_clipping_and_truncation(channels):
    rng = np.random.default_rng(19)
    image = rng.integers(0, 256, (133, 87, channels), dtype=np.uint8)
    if channels == 1:
        image = image[:, :, 0]
    gain = rng.uniform(-0.2, 2.5, (9, 11)).astype(np.float32)
    dense = cv2.resize(gain, (87, 133), interpolation=cv2.INTER_LINEAR)
    corrected = docshadow._to_bgr(image).astype(np.float32) * dense[:, :, None]
    reference = np.clip(corrected, 0.0, 255.0).astype(np.uint8)
    if channels == 1:
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    np.testing.assert_array_equal(docshadow.apply_gain_map(image, gain), reference, strict=True)


def test_character_boxes_include_boundary_sizes_and_exclude_background():
    mask = np.zeros((250, 200), dtype=np.uint8)
    assert orientation._character_boxes(mask).shape == (0, 4)
    mask[10:13, 10:12] = 255
    mask[30:40, 20:36] = 255
    mask[60:80, 40:50] = 255
    mask[100:120, 10:21] = 255  # Excess area
    mask[130:134, 20:37] = 255  # Excess width
    mask[150:171, 40:44] = 255  # Excess height
    mask[190:192, 10:20] = 255  # Too short
    boxes = orientation._character_boxes(mask)
    assert boxes.dtype == np.int32
    assert sorted(map(tuple, boxes)) == [(10, 10, 2, 3), (20, 30, 16, 10), (40, 60, 10, 20)]
