"""Content-preserving automatic decisions, exported pixels and durable edits."""

from dataclasses import replace
from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from uniscan.application.controller import ApplicationController
from uniscan.application.document_workspace import needs_attention
from uniscan.application.stage_workflow import stage_status
from uniscan.core import dewarp, uvdoc
from uniscan.core.boundary_review import CONTENT_OUTSIDE_BOUNDARY_REASON, crop_excludes_content
from uniscan.core.geometry import (
    compose_backward_maps,
    identity_backward_map,
    render_backward_map,
    rotation_backward_map,
    slice_backward_map,
)
from uniscan.core.page_edges import refine_clipped_page
from uniscan.core.pipeline import PipelineOptions, process_loaded_items
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.processing import PageProcessingRequest, process_document_page
from uniscan.core.scanner_adapter import ScanOutput
from uniscan.io.loaders import imread_unicode, imwrite_unicode, render_pdf_page_indices
from uniscan.tools.batch_pipeline import run_batch_pipeline


CORPUS = Path(__file__).resolve().parents[1] / "benchmarks" / "corpus_v1"
GRID = np.float32([[25, 117], [455, 117], [455, 326], [25, 326]])


def sheet():
    img = np.full((360, 480, 3), 236, np.uint8)
    for y in range(117, 327, 30):
        cv2.line(img, (25, y), (455, y), (15, 15, 15))
    for x in range(25, 456, 86):
        cv2.line(img, (x, 117), (x, 326), (15, 15, 15))
    cv2.putText(img, "TABLE 25", (24, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    return img


def finish(controller):
    deadline = time.monotonic() + 15
    while controller.busy:
        controller.poll()
        assert time.monotonic() < deadline
        time.sleep(0.005)
    assert not controller.errors


def table_detection(image, **kwargs):
    return ScanOutput(image[117:327, 25:456], GRID.copy(), "cv_hybrid", True, None)


@pytest.mark.parametrize("proposal,spread", [(True, False), (False, False), (False, True)])
def test_internal_table_does_not_replace_the_page(monkeypatch, proposal, spread):
    monkeypatch.setattr("uniscan.core.pipeline.scan_with_document_detector", table_detection)
    source = sheet()
    options = PipelineOptions(
        detect_document=True, detect_proposal_only=proposal, two_page_mode=spread
    )
    (page,) = process_loaded_items([("table", source)], options=options)
    assert page.needs_review and page.review_reasons == (CONTENT_OUTSIDE_BOUNDARY_REASON,)
    assert not page.detected and page.contour is None
    np.testing.assert_array_equal(page.current, source)
    with pytest.raises(RuntimeError, match=CONTENT_OUTSIDE_BOUNDARY_REASON):
        process_loaded_items([("table", source)], options=replace(options, strict_detect=True))


def test_repeated_line_endings_cannot_be_clipped_by_a_second_crop():
    page = np.full((510, 400, 3), 174, np.uint8)
    for y in range(45, 500, 78):
        cv2.putText(page, "X", (374, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (35, 35, 35), 2)
    frame = np.float32([[0, 0], [381, 0], [381, 509], [0, 509]])
    assert crop_excludes_content(page, frame)
    frame[1:3, 0] = 394
    assert not crop_excludes_content(page, frame)


@pytest.mark.parametrize("with_map", [False, True])
def test_automatic_page_model_preserves_heading_inside_a_bowed_edge(monkeypatch, with_map):
    page = np.full((360, 480, 3), 236, np.uint8)
    cv2.putText(page, "TABLE 25", (142, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    for row in range(100, 330, 26):
        page[row : row + 9, 40:440] = 30
    x, y = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
    # All corners are exact. Only the curved upper edge loses the title.
    y[0, 1:4] += 0.43
    monkeypatch.setattr(uvdoc, "is_available", lambda: True)
    monkeypatch.setattr(uvdoc, "predict_grid", lambda _: np.stack((x, y)).astype(np.float32))
    monkeypatch.setattr(dewarp, "_candidate_rejection_reason", lambda *a, **k: None)
    monkeypatch.setattr(
        dewarp,
        "_textline_dewarp",
        lambda source, **kw: (source, dewarp.DewarpDiagnostics("textline", False)),
    )
    run = dewarp.dewarp_document_with_map if with_map else dewarp.dewarp_document
    result, info, *_ = run(page, method="auto")
    assert not info.applied and CONTENT_OUTSIDE_BOUNDARY_REASON in info.reason
    np.testing.assert_array_equal(result, page)

    y[0, :] = -1
    result, info, *maps = run(page, method="auto")
    assert info.applied and info.selected_method == "uvdoc"
    if with_map:
        assert maps[0] is not None
        np.testing.assert_array_equal(render_backward_map(page, maps[0]), result)


def test_guard_protects_ink_on_gradient_and_a_lone_coloured_note():
    gray = cv2.cvtColor(sheet(), cv2.COLOR_BGR2GRAY)
    gradient = np.linspace(0.55, 1, gray.shape[1])
    assert crop_excludes_content((gray * gradient).astype(np.uint8), GRID)
    blank = np.full((360, 480, 3), 224, np.uint8)
    assert not crop_excludes_content(blank, GRID)
    cv2.line(blank, (28, 63), (87, 67), (200, 55, 10), 3)
    assert crop_excludes_content(blank, GRID)


@pytest.mark.parametrize("side", ["left", "right"])
def test_gutter_can_replace_a_clipped_photo_edge(side):
    page = np.full((700, 500, 3), 48, np.uint8)
    page[60:660, :480] = 170
    page[60:660, 43:48] = 65
    page[60:660, 48:480] = 231
    for y in range(95, 605, 22):
        cv2.line(page, (75, y), (446, y), (30, 30, 30), 2)
    corners = np.float32([[0, 60], [479, 60], [479, 659], [0, 659]])
    if side == "right":
        page = cv2.flip(page, 1)
        corners[:, 0] += 20
    refined = refine_clipped_page(page, corners)
    edge = refined[[0, 3], 0] if side == "left" else 499 - refined[[1, 2], 0]
    np.testing.assert_allclose(edge, [48, 48], atol=3)
    assert not crop_excludes_content(page, refined)
    np.testing.assert_array_equal(refine_clipped_page(np.full_like(page, 192), corners), corners)


@pytest.mark.parametrize(
    "name", ["document", "book", "whiteboard", "photograph", "difficult-lighting"]
)
def test_known_good_frames_are_still_applied(name):
    source = imread_unicode(CORPUS / f"{name}.png")
    (page,) = process_loaded_items([(name, source)], options=PipelineOptions(detect_document=True))
    assert page.detected and page.contour is not None
    assert CONTENT_OUTSIDE_BOUNDARY_REASON not in page.review_reasons


def test_patterned_book_cover_does_not_trigger_a_false_clipping_warning():
    pdf = CORPUS.parents[1] / "example" / "Neudachi_v_mokrokollodionnom_protsesse [OCR].pdf"
    cover = render_pdf_page_indices(pdf, [0], 300)
    (page,) = process_loaded_items(
        cover, options=PipelineOptions(detect_document=True, detect_proposal_only=True)
    )
    assert page.detected and page.contour is not None
    assert not page.needs_review


def test_rejected_crop_retains_png_and_pdf_headers(tmp_path, monkeypatch):
    monkeypatch.setattr("uniscan.core.pipeline.scan_with_document_detector", table_detection)
    source = sheet()
    path = tmp_path / "input.png"
    assert imwrite_unicode(path, source)
    pdf = tmp_path / "out.pdf"
    images = tmp_path / "pages"
    run_batch_pipeline(
        inputs=[path],
        output_pdf=pdf,
        images_dir=images,
        detect_document=True,
        lens_mode="clean-text",
    )
    (png,) = images.glob("*.png")
    actual = imread_unicode(png)
    expected = process_document_page(
        source, PageProcessingRequest(postprocess_name="Clean Text")
    ).image
    np.testing.assert_array_equal(actual, expected)
    rendered = render_pdf_page_indices(pdf, [0], 300)[0][1]
    assert abs(rendered.shape[0] - source.shape[0]) <= 1
    assert np.count_nonzero(rendered[:65, :, 0] < 100) > 200


def test_rotation_only_fills_empty_corners_and_preserves_a_real_edge():
    page = np.full((200, 310, 3), (203, 222, 231), np.uint8)
    page[:, :3] = 0
    rotation = rotation_backward_map((310, 200), 7)
    combined = compose_backward_maps(identity_backward_map((310, 200)), rotation)
    result = render_backward_map(page, combined)
    assert np.all(result[combined.padding] == (203, 222, 231))
    assert np.count_nonzero(result[:, :, 0] < 40) > 400
    part = slice_backward_map(combined, x0=0, y0=0, x1=75, y1=75)
    np.testing.assert_array_equal(part.padding, rotation.padding[:75, :75])
    gray = process_document_page(
        page[:, :, 0], PageProcessingRequest(deskew_method="manual", deskew_angle_degrees=7)
    ).image
    assert gray[0, 0] == 203 and gray[-1, -1] == 203


@pytest.fixture
def state(tmp_path_factory):
    return tmp_path_factory.mktemp("proof")


def test_full_frame_is_confirmed_only_after_publish_and_survives_restart(state):
    c = ApplicationController(state)
    try:
        (page,) = c.add_images([("source", sheet())])
        key = page.entry_id
        assert needs_attention(page)
        c.keep_full_source(key)
        assert needs_attention(page)
        assert c.undo_edit(key)
        assert not c.recipe(key).full_source_confirmed
        c.keep_full_source(key)
        c.process_pages([key])
        finish(c)
        assert not needs_attention(page)
        assert stage_status("boundary", c.recipe(key)).status == "not needed"
    finally:
        c.close()
        assert c.wait_closed(10)
    c = ApplicationController(state)
    try:
        assert not needs_attention(c.entry(key))
        assert c.recipe(key).full_source_confirmed
        c.set_stage_recipe(key, replace(c.recipe(key), perspective_points=tuple(map(tuple, GRID))))
        assert not c.recipe(key).full_source_confirmed
    finally:
        c.close()
        assert c.wait_closed(10)


def test_batch_style_keeps_individual_settings_and_allows_undo(state, monkeypatch):
    c = ApplicationController(state)
    try:
        pages = c.add_images([("first", sheet()), ("second", sheet())])
        ids = [e.entry_id for e in pages]
        for i, key in enumerate(ids):
            c.set_stage_recipe(
                key,
                PageProcessingRequest(
                    page_margin_mm=5 + i,
                    manual_rotation_degrees=i * 90,
                    shadow_strength=0.4 + i * 0.1,
                    preprocess_settings=PreprocessSettings(contrast=1.1, apply_threshold=True),
                ),
            )
        old = [c.recipe(k) for k in ids]
        persist = c._persist
        writes = []

        def counted(**kwargs):
            writes.append(1)
            return persist(**kwargs)

        monkeypatch.setattr(c, "_persist", counted)
        c.set_output_style(ids, "Clean Text")
        assert len(writes) == 1
        for key, req in zip(ids, old):
            assert c.recipe(key) == replace(
                req,
                postprocess_name="Clean Text",
                preprocess_settings=replace(req.preprocess_settings, apply_threshold=False),
            )
        assert c.undo_edit(ids[0]) and c.recipe(ids[0]) == old[0]
        assert c.recipe(ids[1]).postprocess_name == "Clean Text"
    finally:
        c.close()
        assert c.wait_closed(10)


def test_unverified_result_blocks_both_exports_even_after_discard_and_restart(state):
    source = sheet()
    request = PageProcessingRequest(
        manual_rotation_degrees=90, shadow_method="none", full_source_confirmed=True
    )
    c = ApplicationController(state)
    try:
        (page,) = c.add_images([("illustration", source)])
        identity = page.entry_id
        c.set_stage_recipe(identity, request)
        c.process_pages([identity])
        finish(c)
        expected = page.current_image
    finally:
        c.close()
        assert c.wait_closed(10)
    # A decodable but unrelated replacement must not count as a valid published page.
    assert imwrite_unicode(page.current_path, np.full_like(source, 71))
    for attempt in range(2):
        c = ApplicationController(state)
        try:
            assert c.recipe(identity) == request
            c.discard_drafts([identity])
            assert needs_attention(c.entry(identity)) and not c.can_export
            assert any(
                b.code == "unverified_result" and b.entry_id == identity
                for b in c.export_blockers()
            )
            with pytest.raises(ValueError):
                c.export_pdf(state / "unverified.pdf")
            with pytest.raises(ValueError):
                c.export_images(state / "unverified")
            if attempt:
                c.process_pages([identity], automatic=True)
                finish(c)
                assert c.can_export and not needs_attention(c.entry(identity))
                np.testing.assert_array_equal(c.entry(identity).current_image, expected)
        finally:
            c.close()
            assert c.wait_closed(10)
