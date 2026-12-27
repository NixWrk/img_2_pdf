import json

import numpy as np
import pytest

from uniscan.core import lighting
from uniscan.core.cleanup import analyze_lighting
from uniscan.core.dewarp import DewarpModel, apply_dewarp_model, dewarp_model_backward_map
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.session.capture_session import ProcessingRecipe
from uniscan.storage.stage_cache import ProcessingStageCache


@pytest.mark.parametrize("channels", [None, 3])
@pytest.mark.parametrize("method", ["classical", "docshadow"])
def test_blend_protection_and_source_ownership(monkeypatch, channels, method):
    shape = (40, 60) if channels is None else (40, 60, channels)
    source = np.full(shape, 80, np.uint8)
    original = source.copy()

    def candidate(image):
        image[:] = 160  # Even an in-place backend must not mutate the caller.
        return image

    monkeypatch.setattr(lighting, "correct_illumination", candidate)
    monkeypatch.setattr(lighting, "_docshadow_candidate", lambda image: (candidate(image), None))
    output, diagnostics = lighting.remove_document_shadows(
        source, method=method, strength=0.5, protected_region=(0.25, 0.25, 0.75, 0.75)
    )
    expected = np.full(shape, 120, np.uint8)
    expected[10:30, 15:45] = 80
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(source, original)
    assert diagnostics.applied
    assert diagnostics.selected_method == method
    assert diagnostics.unevenness_after == round(analyze_lighting(output).unevenness, 6)
    assert diagnostics.shadow_after == round(analyze_lighting(output).shadow_fraction, 6)
    assert diagnostics.glare_after == round(analyze_lighting(output).glare_fraction, 6)


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"strength": 0}, "zero_strength"),
        ({"protected_region": (0, 0, 1, 1)}, "fully_protected"),
    ],
)
def test_noop_does_not_run_backend(monkeypatch, options, reason):
    monkeypatch.setattr(lighting, "correct_illumination", lambda _: pytest.fail("backend ran"))
    source = np.full((40, 60), 80, np.uint8)
    output, diag = lighting.remove_document_shadows(source, method="classical", **options)
    np.testing.assert_array_equal(output, source)
    assert not diag.applied
    assert diag.selected_method == "none"
    assert diag.reason == reason
    assert diag.unevenness_before == diag.unevenness_after


@pytest.mark.parametrize(
    "options",
    [
        {"strength": -0.1},
        {"strength": 1.1},
        {"strength": float("nan")},
        {"strength": float("inf")},
        {"strength": True},
        {"protected_region": (0, 0, 0, 1)},
        {"protected_region": (-1, 0, 1, 1)},
        {"protected_region": (0, 0, 1)},
        {"protected_region": (0, 0, float("nan"), 1)},
    ],
)
def test_invalid_refinement_rejected_even_when_disabled(options):
    with pytest.raises(ValueError):
        lighting.remove_document_shadows(np.zeros((10, 10), np.uint8), **options)


def test_recipe_json_roundtrip():
    request = PageProcessingRequest(
        shadow_method="classical",
        shadow_strength=0.3,
        shadow_protected_region=(0.1, 0.2, 0.8, 0.9),
    )
    payload = json.loads(json.dumps(ProcessingRecipe.from_request(request).to_payload()))
    restored = ProcessingRecipe.from_payload(payload).to_request()
    assert restored.shadow_strength == 0.3
    assert restored.shadow_protected_region == request.shadow_protected_region
    assert restored.shadow_method == "classical"


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_legacy_recipe_defaults_without_mutating_payload(version):
    payload = ProcessingRecipe.from_request(PageProcessingRequest()).to_payload()
    payload["schema_version"] = version
    for key in ("shadow_strength", "shadow_protected_region"):
        payload.pop(key)
    if version < 4:
        payload.pop("stage_order")
        payload.pop("migration_reason")
    original = json.dumps(payload, sort_keys=True)
    request = ProcessingRecipe.from_payload(payload).to_request()
    assert request.shadow_strength == 1.0
    assert request.shadow_protected_region is None
    assert json.dumps(payload, sort_keys=True) == original


def test_lighting_cache_tracks_both_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(lighting, "correct_illumination", lambda image: np.full_like(image, 160))
    cache = ProcessingStageCache(tmp_path / "cache")
    source = np.full((40, 60), 80, np.uint8)
    request = PageProcessingRequest(shadow_method="classical", stage_cache=cache)
    full = process_document_page(source, request)
    assert "lighting" in process_document_page(source, request).diagnostics.cache_hits
    request.shadow_strength = 0.5
    half = process_document_page(source, request)
    assert "lighting" not in half.diagnostics.cache_hits
    assert np.all(half.image == 120)
    request.shadow_protected_region = (0, 0, 0.5, 1)
    protected = process_document_page(source, request)
    assert "lighting" not in protected.diagnostics.cache_hits
    np.testing.assert_array_equal(protected.image[:, :30], source[:, :30])
    again = process_document_page(source, request)
    assert "lighting" in again.diagnostics.cache_hits
    np.testing.assert_array_equal(again.image, protected.image)
    assert again.diagnostics.shadow == protected.diagnostics.shadow
    assert np.all(full.image == 160)
    assert np.all(source == 80)


@pytest.mark.parametrize("lower", [-0.1, -0.2])
def test_manual_curve_fold_rejected_before_sampling(lower):
    upper_points = ((0.0, 0.1), (0.5, 0.1), (1.0, 0.1))
    lower_points = ((0.0, lower), (0.5, lower), (1.0, lower))
    model = DewarpModel(
        method="textline",
        control_points=upper_points,
        source="user",
        control_curves=((0.4, upper_points), (0.6, lower_points)),
    )
    source = np.arange(21 * 30, dtype=np.uint8).reshape(21, 30)
    original = source.copy()
    with pytest.raises(ValueError, match="fold over.*vertical map steps"):
        dewarp_model_backward_map((30, 21), model)
    with pytest.raises(ValueError, match="fold over"):
        apply_dewarp_model(source, model)
    np.testing.assert_array_equal(source, original)


def test_valid_manual_curves_have_positive_vertical_steps():
    points = ((0.0, 0.0), (0.5, 0.1), (1.0, 0.0))
    model = DewarpModel(method="textline", control_points=points, source="user")
    backward = dewarp_model_backward_map((30, 21), model)
    assert np.all(np.diff(backward.map_y, axis=0) > 0)


def test_auto_validates_candidate_but_measures_refined_output(monkeypatch):
    from uniscan.core.cleanup import LightingDiagnostics

    source = np.full((40, 60), 80, np.uint8)
    candidate = np.full_like(source, 160)
    monkeypatch.setattr(lighting, "_docshadow_candidate", lambda image: (candidate.copy(), None))
    monkeypatch.setattr(lighting, "_rejection_reason", lambda *args: None)

    def measure(image):
        mean = float(np.mean(image))
        return LightingDiagnostics(
            unevenness=1.0 - mean / 255,
            shadow_fraction=0.5,
            glare_fraction=0.0,
            clipped_pixel_fraction=0.0,
            illumination_range=0.0,
        )

    monkeypatch.setattr(lighting, "analyze_lighting", measure)
    output, diag = lighting.remove_document_shadows(
        source, method="auto", strength=0.25, protected_region=(0, 0, 0.5, 1)
    )
    assert diag.selected_method == "docshadow"
    assert diag.applied
    assert np.all(output[:, :30] == 80)
    assert np.all(output[:, 30:] == 100)
    assert diag.unevenness_after == round(measure(output).unevenness, 6)


def test_unchanged_candidate_is_truthful(monkeypatch):
    monkeypatch.setattr(lighting, "correct_illumination", lambda image: image)
    _, diag = lighting.remove_document_shadows(np.full((40, 60), 80, np.uint8), method="classical")
    assert not diag.applied
    assert diag.selected_method == "none"
    assert diag.reason == "no_pixel_change"


@pytest.mark.parametrize(
    "field,value",
    [
        ("shadow_strength", float("nan")),
        ("shadow_protected_region", [0.8, 0, 0.2, 1]),
    ],
)
def test_invalid_recipe_refinement_rejected(field, value):
    payload = ProcessingRecipe.from_request(PageProcessingRequest()).to_payload()
    payload[field] = value
    with pytest.raises(ValueError):
        ProcessingRecipe.from_payload(payload)
