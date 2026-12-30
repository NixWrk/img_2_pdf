import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from uniscan.application.controller import ApplicationController
from uniscan.cli import main
from uniscan.core.preprocess import PreprocessSettings
from uniscan.core.dewarp import DewarpModel
from uniscan.core.processing import PageProcessingRequest
from uniscan.io.loaders import imread_unicode


def test_refined_auto_replays_after_portable_project_roundtrip(tmp_path):
    from uniscan.tools.session_replay import replay_session

    image = np.full((540, 420, 3), 255, np.uint8)
    image[100:500:25, 30:390] = 50
    image[20:40, 390:405] = (213, 230, 250)
    curve = ((0.0, 0.0), (0.5, 0.01), (1.0, 0.0))
    model = DewarpModel(
        "textline",
        curve,
        source="user",
        column_curves=((0.3, curve), (0.7, curve)),
        pin_edges=True,
    )
    request = PageProcessingRequest(
        dewarp_method="auto",
        dewarp_model=model,
        auto_dewarp_uvdoc_grid=False,
        deskew_method="manual",
        deskew_angle_degrees=0.5,
        page_layout="auto",
        page_dpi=120,
        full_source_confirmed=True,
    )
    project = tmp_path / "edited.uniscan"
    gui = ApplicationController(tmp_path / "source")
    try:
        page = gui.add_images([("book", image)])[0]
        key = page.entry_id
        gui.set_stage_recipe(key, request)
        gui.process_pages([key])
        deadline = time.monotonic() + 20
        while gui.busy:
            gui.poll()
            assert time.monotonic() < deadline
            time.sleep(0.005)
        assert page.committed_processing, gui.errors
        expected = page.current_image.copy()
        gui.add_images([("plain", image)])
        gui.save_project_as(project)
    finally:
        gui.close()
        assert gui.wait_closed(10)
    other = ApplicationController(tmp_path / "destination")
    try:
        other.open_project(project)
        assert other.recipe(key).dewarp_model == model
        assert other.recipe(key).dewarp_method == "auto"
        np.testing.assert_array_equal(other.entry(key).original_image, image)
        assert replay_session(other.autosave_path, tmp_path / "export") == 2
        np.testing.assert_array_equal(imread_unicode(tmp_path / "export/page_0002.png"), image)
        np.testing.assert_array_equal(imread_unicode(tmp_path / "export/page_0001.png"), expected)
    finally:
        other.close()
        assert other.wait_closed(10)


@pytest.fixture
def saved_gui():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        gui = ApplicationController(root / "state")
        try:
            rng = np.random.default_rng(42)
            pages = gui.add_images(
                [("same", rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)) for _ in range(2)]
            )
            gui.set_stage_recipe(
                pages[0].entry_id,
                PageProcessingRequest(
                    perspective_points=((8, 4), (150, 7), (145, 110), (6, 105)),
                    deskew_method="manual",
                    deskew_angle_degrees=-2.5,
                    preprocess_settings=PreprocessSettings(contrast=1.2),
                ),
            )
            gui.set_stage_recipe(
                pages[1].entry_id,
                PageProcessingRequest(
                    full_source_confirmed=True,
                    manual_rotation_degrees=90,
                ),
            )
            gui.process_pages([page.entry_id for page in pages])
            deadline = time.monotonic() + 10
            while gui.busy:
                gui.poll()
                assert time.monotonic() < deadline
                time.sleep(0.005)
            assert all(page.committed_processing for page in pages), gui.errors
            gui.save()
            expected = [page.current_image.copy() for page in pages]
            manifest = gui.autosave_path
        finally:
            gui.close()
            assert gui.wait_closed(10)
        yield manifest, pages, expected, root / "вывод"


def replay(manifest, output):
    return main(["replay-session", "--session", str(manifest), "--images-dir", str(output)])


def test_replay_matches_gui_without_current_files(saved_gui):
    manifest, pages, expected, output = saved_gui
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["entries"].reverse()
    manifest.write_text(json.dumps(data), encoding="utf-8")
    for page in pages:
        page.current_path.unlink()
    assert replay(manifest, output) == 0
    assert len(list(output.glob("*.png"))) == 2
    for number, pixels in enumerate(expected, 1):
        actual = imread_unicode(output / f"page_{number:04d}.png", preserve_channels=True)
        np.testing.assert_array_equal(actual, pixels)
    assert all(not page.current_path.exists() for page in pages)


@pytest.mark.parametrize("missing", [False, True])
def test_replay_rejects_unverified_page_without_partial_output(saved_gui, missing, capsys):
    manifest, _, _, output = saved_gui
    data = json.loads(manifest.read_text(encoding="utf-8"))
    page = data["entries"][1]
    if missing:
        page["committedProcessing"] = None
    else:
        page["committedProcessing"]["recipe"]["manual_rotation_degrees"] = 180
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert replay(manifest, output) == 1
    assert "Page 2" in capsys.readouterr().err
    assert not output.exists()
