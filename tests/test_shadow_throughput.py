import cv2
import numpy as np
import pytest

from uniscan.core import docshadow, lighting
from uniscan.core.book_layout import BookLayoutBatch, place_leaf
from uniscan.core.processing import PageProcessingRequest
from uniscan.tools import batch_pipeline


@pytest.mark.parametrize("channels", [1, 3])
def test_lossless_staging_limit_and_png_match(tmp_path, monkeypatch, channels):
    import shutil

    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=1024**3))
    pixels = np.random.default_rng(42).integers(256, size=(240, 170, channels), dtype=np.uint8)
    pixels = pixels[:, :, 0] if channels == 1 else pixels
    request = PageProcessingRequest(page_layout="a5", page_dpi=150)
    batch = BookLayoutBatch()
    monkeypatch.setattr(batch, "_RAW_LIMIT", pixels.nbytes + 256)
    a = batch.stage(tmp_path / "1.png", pixels, request)
    b = batch.stage(tmp_path / "2.png", pixels, request)
    assert a.suffix == ".npy" and b.suffix == ".png"
    np.testing.assert_array_equal(np.load(a, allow_pickle=False), pixels)
    np.testing.assert_array_equal(place_leaf(a, request, None)[0], place_leaf(b, request, None)[0])


@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("size", [(9, 13), (131, 47)])
def test_gain_strips_match_full_float_page(channels, size):
    rng = np.random.default_rng(42)
    image = rng.integers(256, size=(131, 47, channels), dtype=np.uint8)[:, ::-1]
    gain = rng.uniform(0.3, 2.0, size).astype(np.float32)
    dense = cv2.resize(gain, (47, 131))
    expected = np.clip(image[:, :, :3] * dense[:, :, None], 0, 255).astype(np.uint8)
    if channels == 1:
        image, expected = image[:, :, 0], expected[:, :, 0]
    np.testing.assert_array_equal(docshadow.apply_gain_map(image, gain), expected)


def test_histogram_preserves_fractional_percentiles():
    rng = np.random.default_rng(27)
    for length in range(1, 129):
        image = rng.integers(256, size=(1, length), dtype=np.uint8)
        ink, paper = np.percentile(image, (5, 95))
        assert lighting._ink_and_contrast(image) == (ink, paper - ink)


@pytest.mark.parametrize("strength,region", [(1.0, None), (0.5, (0, 0, 0.25, 1))])
def test_explicit_correction_measures_only_source_and_final(monkeypatch, strength, region):
    image = np.full((32, 48), 100, np.uint8)
    measured = []
    analyze = lighting.analyze_lighting

    def record(page):
        measured.append(page.copy())
        return analyze(page)

    monkeypatch.setattr(lighting, "analyze_lighting", record)
    monkeypatch.setattr(lighting, "correct_illumination", lambda page: page + 40)
    result, _ = lighting.remove_document_shadows(
        image, method="classical", strength=strength, protected_region=region
    )
    assert len(measured) == 2
    np.testing.assert_array_equal(measured[0], image)
    np.testing.assert_array_equal(measured[1], result)


def test_cancel_after_processing_skips_png_encoding(tmp_path, monkeypatch):
    source = tmp_path / "input.png"
    assert batch_pipeline.imwrite_unicode(source, np.full((32, 48, 3), 100, np.uint8))
    process = batch_pipeline.process_document_page
    cancelled = False

    def cancel_after_processing(*args, **kwargs):
        nonlocal cancelled
        result = process(*args, **kwargs)
        cancelled = True
        return result

    monkeypatch.setattr(batch_pipeline, "process_document_page", cancel_after_processing)
    monkeypatch.setattr(batch_pipeline, "imwrite_unicode", lambda *_: pytest.fail("encoded"))
    output = tmp_path / "out.pdf"
    with pytest.raises(RuntimeError, match="Cancelled"):
        batch_pipeline.run_batch_pipeline(
            inputs=[source], output_pdf=output, cancel_cb=lambda: cancelled
        )
    assert not output.exists()
