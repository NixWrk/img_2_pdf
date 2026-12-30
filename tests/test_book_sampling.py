"""Fixed paper layouts and full-frame resolution normalization."""

import cv2
import numpy as np
import pytest

from uniscan.core.layout import _sample_book, layout_document_page
from uniscan.io.loaders import imwrite_unicode
from uniscan.tools.batch_pipeline import run_batch_pipeline


def _scan(height):
    width = round(height * 0.7)
    paper = np.full((height, width, 3), 255, np.uint8)
    for line in range(10, 91, 5):
        y = height * line // 100
        cv2.line(paper, (width // 8, y), (width * 7 // 8, y), (46,) * 3, 1)
    paper[1 : height // 20, 1 : width // 20] = (211, 128, 20)
    paper[-height // 20 :, -width // 20 :] = (180,) * 3
    return paper


@pytest.mark.parametrize("height, mode", [(300, "detail_upscale"), (1800, "detail_reduce")])
def test_low_and_high_resolution_on_same_sheet(height, mode):
    image = _scan(height)
    original = image.copy()
    result, info = layout_document_page(image, method="a5", dpi=120, preserve_marks=True)
    assert result.shape == (992, 699, 3)
    assert info.sampling == mode
    assert info.effective_dpi == round(120 / info.scale)
    if height < 992:
        assert info.warnings == ("low_source_resolution",)
    else:
        assert not info.warnings
        assert result.nbytes < image.nbytes
    blue_note = cv2.subtract(result[:, :, 0], result[:, :, 2])
    assert np.count_nonzero(blue_note[:240, :220] >= 180) > 400
    assert result[-155:].min() <= 180
    # Thin rules remain distinct after downsampling.
    ink = result[:, 350, 0] < 235
    assert np.count_nonzero(ink[1:] & ~ink[:-1]) == 17
    np.testing.assert_array_equal(original, image)


def test_keep_source_bypasses_enlargement_and_warnings():
    image = _scan(230)
    result, info = layout_document_page(image, method="none", preserve_marks=True)
    assert result is image and info.sampling == "source"
    assert info.effective_dpi is None and not info.warnings


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("height, expected", [(300, 600), (1800, 2480), (2480, 2480), (3200, 3200)])
def test_auto_resolution_keeps_full_frame_and_never_reduces(transpose, height, expected):
    page = _scan(height)
    if transpose:
        page = page.swapaxes(0, 1)
    original = page.copy()
    result, info = layout_document_page(page, method="auto", dpi=300)
    assert max(result.shape[:2]) == expected
    assert min(result.shape[:2]) == round(expected * 0.7)
    assert (info.target_height, info.target_width) == result.shape[:2]
    assert info.applied == (height < expected)
    assert bool(info.warnings) == (height == 300)
    assert info.content_box.width == page.shape[1] and info.content_box.height == page.shape[0]
    assert result[4, 4, 0] > result[4, 4, 2] + 100
    assert result[-1, -1].max() <= 180
    if height >= expected:
        assert result is page and info.sampling == "source"
    np.testing.assert_array_equal(page, original)


def test_auto_resolution_obeys_dpi_binary_strokes_and_pixel_budget():
    page = np.full((760, 570), 255, np.uint8)
    page[:, -1] = 0
    output, info = layout_document_page(page, method="auto", dpi=120)
    assert output.shape == (992, 744)
    assert info.sampling == "nearest" and output[:, -1].max() == 0
    assert not cv2.countNonZero(cv2.inRange(output, 1, 254))
    almost = output[:-1]
    assert layout_document_page(almost, method="auto", dpi=120)[0] is almost
    with pytest.raises(ValueError, match="safe output limit"):
        layout_document_page(page, method="auto", dpi=120, max_pixels=500_000)


def test_auto_resolution_batch_reports_actual_scale(tmp_path):
    paths = [tmp_path / f"{n}.png" for n in (300, 3000)]
    for path in paths:
        assert imwrite_unicode(path, _scan(int(path.stem)))
    result = run_batch_pipeline(
        inputs=paths,
        output_pdf=tmp_path / "output.pdf",
        page_layout="auto",
        lens_mode="none",
        detect_document=False,
        output_pdf_dpi=300,
    )
    small, large = result.pages
    assert small.sampling == "detail_upscale" and small.layout_scale == 2
    assert small.review_reasons.count("low_source_resolution") == 1
    assert large.sampling == "source" and large.layout_scale == 1


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_detail_has_no_stripes_or_light_halos(scale):
    image = np.random.default_rng(42).integers(50, 255, (1350, 300), dtype=np.uint8)
    size = (round(300 * scale), round(1350 * scale))
    result, _ = _sample_book(image, size, scale)
    raw = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    assert np.all(result <= raw)
    assert cv2.subtract(raw, result).max() <= (18 if scale < 1 else 12)
    # A shift by 10 output rows moves every internal boundary.
    pad = int(10 / scale)
    shifted, _ = _sample_book(
        np.pad(image, ((pad, 0), (0, 0)), mode="edge"), (size[0], size[1] + 10), scale
    )
    np.testing.assert_array_equal(result[3:], shifted[13:])


def test_small_source_warning_reaches_batch_review(tmp_path):
    inputs = []
    for i in range(2):
        p = tmp_path / f"{i}.png"
        assert imwrite_unicode(p, _scan(300))
        inputs.append(p)
    result = run_batch_pipeline(
        inputs=inputs, output_pdf=tmp_path / "book.pdf", lens_mode="book", output_pdf_dpi=120
    )
    assert len(result.pages) == 2
    for page in result.pages:
        assert page.sampling == "detail_upscale" and page.effective_dpi < 120
        assert page.needs_review and page.review_reasons.count("low_source_resolution") == 1
