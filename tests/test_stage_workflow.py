from dataclasses import asdict, dataclass, fields, replace

import numpy as np
import pytest

from uniscan.core.orientation import OrientationDiagnostics
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.session.capture_session import ProcessingRecipe
from uniscan.ui.stage_workflow import (
    STAGES,
    STAGE_ORDER,
    Stage,
    override_stage_request,
    stage_preview_requests,
    stage_status,
    summarize_stage_statuses,
)


def configured_request():
    return PageProcessingRequest(
        perspective_points=((0, 0), (99, 0), (99, 79), (0, 79)),
        orientation_method="90",
        dewarp_method="auto",
        deskew_method="manual",
        deskew_angle_degrees=2.5,
        shadow_method="classical",
        lighting_diagnostics=True,
        postprocess_name="Grayscale",
        preprocess_settings=PreprocessSettings(contrast=1.2),
        page_layout="a4",
        page_dpi=150,
        page_margin_mm=7,
        horizontal_alignment="right",
        vertical_alignment="bottom",
        source_fingerprint="committed-source",
        recipe_migration_reason="legacy",
    )


def test_stage_order_and_labels():
    assert STAGE_ORDER == (
        "boundary",
        "spread",
        "orientation",
        "dewarp",
        "deskew",
        "lighting",
        "cleanup",
        "layout",
        "result",
    )
    assert all(isinstance(stage, Stage) and stage.label for stage in STAGES)


@pytest.mark.parametrize("stage", STAGES, ids=lambda stage: stage.key)
def test_override_ignores_unrelated_draft_controls_and_preserves_runtime(stage):
    base = configured_request()
    base.stage_cache = object()
    base.geometry_source = np.zeros((3, 4, 3), np.uint8)
    base.upstream_backward_map = object()
    base.upstream_pixels_resampled = True
    base.cancel_cb = lambda: False
    proposed = PageProcessingRequest(source_fingerprint="wrong-source")
    result = override_stage_request(base, proposed, stage.key)
    assert result is not base
    for item in fields(base):
        expected = getattr(proposed if item.name in stage.request_fields else base, item.name)
        assert getattr(result, item.name) is expected or getattr(result, item.name) == expected
    assert base.orientation_method == "90"
    assert base.preprocess_settings.contrast == 1.2


def test_mapping_override_is_strict_and_does_not_alias_mutable_cleanup_settings():
    base = configured_request()
    settings = PreprocessSettings(brightness=8)
    changed = override_stage_request(base, {"preprocess_settings": settings}, "cleanup")
    changed.preprocess_settings.brightness = 20
    assert settings.brightness == 8
    assert base.preprocess_settings.brightness == 0
    with pytest.raises(ValueError, match="orientation_method"):
        override_stage_request(base, {"orientation_method": "180"}, "deskew")
    with pytest.raises(ValueError, match="Unknown workflow stage"):
        override_stage_request(base, {}, "typo")


def test_recipe_baseline_restores_committed_values_instead_of_ui_defaults():
    recipe = ProcessingRecipe.from_request(configured_request())
    changed = override_stage_request(recipe, {"deskew_angle_degrees": -3}, "deskew")
    assert changed.deskew_angle_degrees == -3
    assert changed.shadow_method == "classical"
    assert changed.page_margin_mm == 7
    before, after = stage_preview_requests(recipe, "layout")
    assert before.page_layout == "none"
    assert after.page_layout == "a4"


@pytest.mark.parametrize("selected", STAGE_ORDER)
def test_preview_cutoffs_preserve_upstream_and_disable_downstream(selected):
    base = configured_request()
    before, after = stage_preview_requests(base, selected)
    active_fields = {
        "boundary": ("perspective_points", None),
        "orientation": ("orientation_method", "none"),
        "dewarp": ("dewarp_method", "none"),
        "deskew": ("deskew_method", "none"),
        "lighting": ("shadow_method", "none"),
        "cleanup": ("postprocess_name", "None"),
        "layout": ("page_layout", "none"),
    }
    index = STAGE_ORDER.index(selected)
    for key, (field, disabled) in active_fields.items():
        position = STAGE_ORDER.index(key)
        assert getattr(before, field) == (getattr(base, field) if position < index else disabled)
        assert getattr(after, field) == (getattr(base, field) if position <= index else disabled)
    assert base.shadow_method == "classical"
    assert before.source_fingerprint == after.source_fingerprint == base.source_fingerprint
    assert after.recipe_migration_reason == "legacy"


def test_disabled_dewarp_clears_manual_and_baked_flags_and_deskew_override():
    base = replace(configured_request(), dewarp_already_applied=True, auto_dewarp_uvdoc=True)
    before, after = stage_preview_requests(base, "orientation")
    for request in (before, after):
        assert not request.dewarp_already_applied
        assert not request.auto_dewarp_uvdoc
        assert request.dewarp_model is None
        assert request.deskew_angle_degrees is None
        assert request.preprocess_settings is None


@dataclass(slots=True)
class ManualLightingRequest(PageProcessingRequest):
    shadow_strength: float = 1.0
    shadow_protected_region: tuple | None = None


def test_optional_manual_lighting_contract_is_discovered_not_required():
    base = ManualLightingRequest(shadow_strength=0.4, shadow_protected_region=(1, 2, 3, 4))
    proposed = ManualLightingRequest(shadow_method="classical", shadow_strength=0.8)
    changed = override_stage_request(base, proposed, "lighting")
    assert changed.shadow_strength == 0.8
    before, after = stage_preview_requests(changed, "lighting")
    assert before.shadow_method == "none" and before.shadow_protected_region is None
    assert after.shadow_strength == 0.8
    if "shadow_strength" not in {item.name for item in fields(PageProcessingRequest)}:
        with pytest.raises(ValueError, match="shadow_strength"):
            override_stage_request(PageProcessingRequest(), {"shadow_strength": 0.8}, "lighting")


@pytest.mark.parametrize(
    "reason,applied,expected",
    [
        ("already_upright", False, "not needed"),
        ("ambiguous_text_axis", False, "rejected"),
        (None, True, "applied"),
        ("model_unavailable", False, "error"),
        ("fallback:model_unavailable", True, "applied"),
    ],
)
def test_status_supports_dictionary_and_dataclass_evidence(reason, applied, expected):
    request = PageProcessingRequest(orientation_method="auto")
    evidence = OrientationDiagnostics("auto", applied, reason=reason)
    for diagnostics in ({"orientation": evidence}, {"orientation": asdict(evidence)}):
        summary = stage_status("orientation", request, diagnostics)
        assert summary.status == expected
        assert summary.label == "Orientation"
        assert summary.detail == (reason or "")


def test_pending_error_edits_and_missing_evidence_have_explicit_precedence():
    request = configured_request()
    assert stage_status("lighting", request).status == "pending"
    assert stage_status("lighting", request, {}).status == "pending"
    assert stage_status("lighting", request, pending=True, error="failed").status == "error"
    assert (
        stage_status(
            "orientation", request, {"orientation": {"applied": True}}, pending=True
        ).status
        == "pending"
    )
    summaries = summarize_stage_statuses(request, edited_stages=("deskew",))
    assert summaries[STAGE_ORDER.index("deskew")].status == "edited"
    assert stage_status("orientation", PageProcessingRequest()).status == "off"


def test_boundary_spread_and_result_states_do_not_invent_processing_success():
    request = PageProcessingRequest()
    assert stage_status("boundary", request, crop_state="none").status == "pending"
    assert stage_status("boundary", request, crop_state="proposed").status == "pending"
    assert stage_status("boundary", request, crop_state="applied").status == "applied"
    assert stage_status("spread", request).status == "not needed"
    assert stage_status("spread", request, {"spread": {"applied": True}}).status == "applied"
    assert stage_status("result", request).status == "pending"
    with pytest.raises(ValueError, match="crop state"):
        stage_status("boundary", request, crop_state="bad")


def test_cleanup_status_counts_contrast_even_when_despeckle_is_disabled():
    image = np.full((40, 60, 3), 150, np.uint8)
    request = PageProcessingRequest(preprocess_settings=PreprocessSettings(contrast=1.2))
    diagnostics = process_document_page(image, request).diagnostics
    assert not diagnostics.despeckle.applied
    assert stage_status("cleanup", request, diagnostics).status == "applied"
    assert stage_status("cleanup", request, asdict(diagnostics)).status == "applied"
    dormant = PageProcessingRequest(preprocess_settings=PreprocessSettings(threshold=120))
    assert stage_status("cleanup", dormant).status == "off"


def test_preview_renders_from_original_and_does_not_double_apply_geometry_or_cleanup():
    image = np.zeros((40, 60, 3), np.uint8)
    image[:, :, 0] = np.arange(60, dtype=np.uint8)
    image[:, :, 1] = 180
    request = PageProcessingRequest(orientation_method="90", postprocess_name="Grayscale")
    before, after = stage_preview_requests(request, "cleanup")
    input_result = process_document_page(image, before)
    output_result = process_document_page(image, after)
    full_result = process_document_page(image, request)
    assert input_result.image.shape == (60, 40, 3)
    assert output_result.image.shape == (60, 40)
    np.testing.assert_array_equal(output_result.image, full_result.image)
    assert stage_status("result", request, full_result.diagnostics).status == "applied"
