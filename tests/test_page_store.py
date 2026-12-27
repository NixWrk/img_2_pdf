import errno
import os
import zlib

import cv2
import numpy as np
import pytest
from PIL import Image

from uniscan.storage import PageStore


def _img(value: int = 0) -> np.ndarray:
    out = np.zeros((40, 60, 3), dtype=np.uint8)
    out[:, :] = (value, value + 10, value + 20)
    return out


def _entry_id(seed: int) -> str:
    return f"{seed:032x}"


@pytest.mark.parametrize(
    "session_id",
    [
        "",
        ".",
        "..",
        "../outside",
        "..\\outside",
        "nested/session",
        "nested\\session",
        "/absolute",
        "C:\\absolute",
        "0" * 31,
        "A" * 32,
        "550e8400-e29b-41d4-a716-446655440000",
    ],
)
def test_page_store_rejects_invalid_session_id_before_creating_directories(
    tmp_path, session_id
) -> None:
    root = tmp_path / "cache"

    with pytest.raises(ValueError, match="session_id must be exactly 32 lowercase hexadecimal"):
        PageStore(root_dir=root, session_id=session_id)

    assert not root.exists()
    assert list(tmp_path.iterdir()) == []


def test_page_store_accepts_explicit_lowercase_hex_session_id(tmp_path) -> None:
    session_id = "a" * 32

    store = PageStore(root_dir=tmp_path, session_id=session_id)

    assert store.session_id == session_id
    assert store.session_dir == tmp_path / session_id
    assert store.pages_dir.is_dir()


def test_page_store_add_read_remove(tmp_path) -> None:
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(1)
    paths = store.add_page(entry_id, _img())

    assert paths.raw.exists()
    assert paths.original.exists()
    assert paths.current.exists()
    assert paths.preview_raw.exists()
    assert paths.preview_original.exists()
    assert paths.preview_current.exists()
    assert paths.thumb.exists()
    assert store.read_image(paths.current).shape == (40, 60, 3)
    assert store.read_image(paths.preview_original).shape == (40, 60, 3)

    store.remove_page(entry_id)
    assert not paths.original.exists()
    assert not paths.current.exists()
    assert not paths.raw.exists()


def test_page_store_cleanup_session(tmp_path) -> None:
    store = PageStore(root_dir=tmp_path)
    store.add_page(_entry_id(2), _img())
    session_dir = store.session_dir
    assert session_dir.exists()

    store.close()
    assert not session_dir.exists()


def test_page_store_writes_raw_distinct_from_warped(tmp_path) -> None:
    store = PageStore(root_dir=tmp_path)
    raw = _img(10)
    warped = _img(200)
    paths = store.add_page(_entry_id(3), raw, warped)

    raw_back = store.read_image(paths.raw)
    warped_back = store.read_image(paths.original)
    assert int(raw_back[0, 0, 0]) == 10
    assert int(warped_back[0, 0, 0]) == 200


def test_page_store_preview_resize_never_adds_letterbox_padding(tmp_path) -> None:
    store = PageStore(root_dir=tmp_path)
    source = np.full((1200, 2400, 3), 73, dtype=np.uint8)

    preview = store._resize_for_display(source, max_width=1000, max_height=1000)

    assert preview.shape == (500, 1000, 3)
    assert np.all(preview == 73)


def test_page_store_resizes_grayscale_before_expanding_channels(tmp_path, monkeypatch) -> None:
    store = PageStore(root_dir=tmp_path)
    source = np.full((1200, 2400), 73, dtype=np.uint8)
    converted_shapes: list[tuple[int, ...]] = []
    real_cvt_color = cv2.cvtColor

    def tracked_cvt_color(image, code):
        converted_shapes.append(image.shape)
        return real_cvt_color(image, code)

    monkeypatch.setattr("uniscan.storage.page_store.cv2.cvtColor", tracked_cvt_color)

    preview = store._resize_for_display(source, max_width=1000, max_height=1000)

    assert converted_shapes == [(500, 1000)]
    assert preview.shape == (500, 1000, 3)
    assert np.all(preview == 73)


def test_page_store_failed_encode_keeps_previous_complete_file(tmp_path, monkeypatch) -> None:
    store = PageStore(root_dir=tmp_path)
    paths = store.add_page(_entry_id(4), _img(10))
    previous = paths.current.read_bytes()

    def fail_after_partial_write(path, _image):
        path.write_bytes(b"partial")
        return False

    monkeypatch.setattr("uniscan.storage.page_store.imwrite_unicode", fail_after_partial_write)
    with pytest.raises(RuntimeError, match="Cannot write page image"):
        store.write_image(paths.current, _img(200))

    assert paths.current.read_bytes() == previous
    assert not list(paths.current.parent.glob(".*.stage-*"))


def test_page_store_recovers_old_generation_if_swap_stopped_before_publish(tmp_path) -> None:
    entry_id = _entry_id(5)
    store = PageStore(root_dir=tmp_path)
    paths = store.add_page(entry_id, _img(10), _img(20))
    page_dir, stage_dir, backup_dir = store._page_directories(entry_id)
    store._write_page_set(
        stage_dir,
        raw_image=_img(100),
        warped_image=_img(110),
        current_image=_img(120),
    )
    os.replace(page_dir, backup_dir)  # process dies before stage publication

    assert int(store.read_image(paths.raw)[0, 0, 0]) == 10
    assert int(store.read_image(paths.original)[0, 0, 0]) == 20
    assert int(store.read_image(paths.current)[0, 0, 0]) == 20
    assert page_dir.is_dir()
    assert not stage_dir.exists()
    assert not backup_dir.exists()


def test_page_store_recovers_new_generation_if_cleanup_was_interrupted(tmp_path) -> None:
    entry_id = _entry_id(6)
    store = PageStore(root_dir=tmp_path)
    paths = store.add_page(entry_id, _img(10), _img(20))
    page_dir, stage_dir, backup_dir = store._page_directories(entry_id)
    store._write_page_set(
        stage_dir,
        raw_image=_img(100),
        warped_image=_img(110),
        current_image=_img(120),
    )
    os.replace(page_dir, backup_dir)
    os.replace(stage_dir, page_dir)  # process dies before backup cleanup

    assert int(store.read_image(paths.raw)[0, 0, 0]) == 100
    assert int(store.read_image(paths.original)[0, 0, 0]) == 110
    assert int(store.read_image(paths.current)[0, 0, 0]) == 120
    assert page_dir.is_dir()
    assert not backup_dir.exists()


def test_page_store_propagates_bounded_decoder_failure(tmp_path, monkeypatch) -> None:
    store = PageStore(root_dir=tmp_path)
    paths = store.add_page(_entry_id(7), _img(10), _img(20))

    def reject(_path, **_kwargs):
        raise RuntimeError("safe input limit: 150,000,000 pixels")

    monkeypatch.setattr("uniscan.storage.page_store.imread_unicode", reject)
    with pytest.raises(RuntimeError, match="safe input limit"):
        store.read_image(paths.current)


def test_repair_applies_the_pixel_limit_before_decoding(tmp_path, monkeypatch) -> None:
    store = PageStore(root_dir=tmp_path)
    store.add_page(_entry_id(7), _img(10))
    monkeypatch.setattr("uniscan.storage.page_store.DEFAULT_MAX_INPUT_PIXELS", 2399)
    monkeypatch.setattr("PIL.PngImagePlugin.PngImageFile.load", pytest.fail)
    with pytest.raises(RuntimeError, match="safe input limit"):
        store.repair_page_assets(_entry_id(7))


def _record_encodes(store, monkeypatch) -> list[str]:
    writes = []
    write = store._atomic_image_write

    def record(path, image, *, kind):
        writes.append(path.name)
        write(path, image, kind=kind)

    monkeypatch.setattr(store, "_atomic_image_write", record)
    return writes


def _contents(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def test_reopen_healthy_page_does_not_resize_encode_or_swap(tmp_path, monkeypatch) -> None:
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(8)
    store.add_page(entry_id, np.full((400, 2001, 3), 10, np.uint8), _img(60))
    paths = store.replace_page_set(entry_id, current_image=np.full((1201, 327), 180, np.uint8))
    snapshot = store.snapshot_image(paths.current, tmp_path / "snapshot.png")
    reopened = PageStore.from_session_dir(store.session_dir)

    def identity():
        return {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in paths.raw.parent.iterdir()}

    before = identity()

    def unexpected(*args, **kwargs):
        pytest.fail("A healthy generation should be read-only")

    monkeypatch.setattr(reopened, "_resize_for_display", unexpected)
    monkeypatch.setattr(reopened, "_replace_page_set_locked", unexpected)
    monkeypatch.setattr("uniscan.storage.page_store.imread_unicode", unexpected)
    monkeypatch.setattr("uniscan.storage.page_store.imwrite_unicode", unexpected)
    assert reopened.repair_page_assets(entry_id) == (paths, False)
    reopened.ensure_derived_assets(paths)
    assert identity() == before
    assert paths.current.read_bytes() == snapshot.read_bytes()


@pytest.mark.parametrize(
    ("asset", "damage"),
    [
        ("preview_raw", "missing"),
        ("preview_original", "truncated"),
        ("preview_current", "unreadable"),
        ("thumb", "wrong_size"),
    ],
)
def test_repair_only_encodes_the_bad_display_file(tmp_path, monkeypatch, asset, damage) -> None:
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(9)
    store.add_page(entry_id, _img(10), _img(70))
    paths = store.replace_page_set(entry_id, current_image=np.full((360, 640), 190, np.uint8))
    expected = _contents(paths.raw.parent)
    target = getattr(paths, asset)
    if damage == "missing":
        target.unlink()
    elif damage == "truncated":
        target.write_bytes(target.read_bytes()[:-2])  # intact JPEG header
    elif damage == "wrong_size":
        target.write_bytes(paths.preview_current.read_bytes())
    else:
        target.write_bytes(b"bad jpeg")

    writes = _record_encodes(store, monkeypatch)
    assert store.repair_page_assets(entry_id) == (paths, False)
    assert _contents(paths.raw.parent) == expected
    assert store.repair_page_assets(entry_id) == (paths, False)
    assert writes == [target.name]


def test_repair_reuses_current_for_two_bad_jpegs_without_hardlinks(tmp_path, monkeypatch) -> None:
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(13)
    store.add_page(entry_id, _img(10), _img(70))
    paths = store.replace_page_set(entry_id, current_image=_img(120))
    expected = _contents(paths.raw.parent)
    paths.preview_current.unlink()
    paths.thumb.unlink()
    read = store._read_image_file
    reads = []

    def record_read(path):
        reads.append(path)
        return read(path)

    def no_links(*args):
        raise OSError("no hard links")

    monkeypatch.setattr(store, "_read_image_file", record_read)
    monkeypatch.setattr(os, "link", no_links)
    writes = _record_encodes(store, monkeypatch)
    assert store.repair_page_assets(entry_id) == (paths, False)
    assert reads == [paths.current]
    assert sorted(writes) == [paths.preview_current.name, paths.thumb.name]
    assert _contents(paths.raw.parent) == expected


@pytest.mark.parametrize("asset", ["raw", "original", "current"])
@pytest.mark.parametrize("damage", ["missing", "unreadable", "bad_crc", "bad_pixels", "truncated"])
def test_repair_only_allows_current_to_fall_back(tmp_path, monkeypatch, asset, damage) -> None:
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(10)
    paths = store.add_page(entry_id, _img(10), _img(70))
    original_set = _contents(paths.raw.parent)
    store.replace_page_set(entry_id, current_image=_img(180))
    target = getattr(paths, asset)
    if damage == "missing":
        target.unlink()
    elif damage == "unreadable":
        target.write_bytes(b"bad png")
    elif damage == "bad_crc":
        data = bytearray(target.read_bytes())
        data[-13] ^= 1  # IDAT checksum, leaving compressed pixels and IEND intact
        target.write_bytes(data)
    elif damage == "bad_pixels":
        data = bytearray(target.read_bytes())
        start = data.index(b"IDAT")
        end = start + 4 + int.from_bytes(data[start - 4 : start], "big")
        data[start + 4] = 0  # invalid zlib header, but all PNG checksums pass
        data[end : end + 4] = zlib.crc32(data[start:end]).to_bytes(4, "big")
        target.write_bytes(data)
    else:
        target.write_bytes(target.read_bytes()[:-1])
    paths.preview_raw.unlink()
    before = _contents(paths.raw.parent)
    writes = _record_encodes(store, monkeypatch)

    if asset != "current":
        with pytest.raises(RuntimeError, match=target.name):
            store.repair_page_assets(entry_id)
        assert _contents(paths.raw.parent) == before
        assert not writes
    else:
        assert store.repair_page_assets(entry_id) == (paths, True)
        assert _contents(paths.raw.parent) == original_set
        assert store.repair_page_assets(entry_id) == (paths, False)
        expected = (*paths.current_assets(), paths.preview_raw)
        assert sorted(writes) == sorted(p.name for p in expected)


@pytest.mark.parametrize("failure", ["encode", "publish"])
def test_repair_never_publishes_partial_assets(tmp_path, monkeypatch, failure) -> None:
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(11)
    paths = store.add_page(entry_id, _img(20))
    paths.preview_original.unlink()
    paths.thumb.write_bytes(b"damaged")
    page, stage, backup = store._page_directories(entry_id)
    before = _contents(page)
    replace = os.replace

    def fail(source, target):
        if failure == "encode" and target == stage / paths.thumb.name:
            raise OSError("simulated failure")
        if failure == "publish" and source == stage and target == page:
            raise OSError("simulated failure")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="simulated failure"):
        store.repair_page_assets(entry_id)
    assert _contents(page) == before
    assert not stage.exists() and not backup.exists()


@pytest.mark.parametrize("asset", ["current", "thumb"])
def test_repair_does_not_replace_a_locked_file(tmp_path, monkeypatch, asset) -> None:
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(14)
    store.add_page(entry_id, _img(10))
    paths = store.replace_page_set(entry_id, current_image=_img(70))
    before = _contents(paths.raw.parent)
    locked = getattr(paths, asset)
    open_image = Image.open

    def deny_read(source, *args, **kwargs):
        if source == locked or source.name == str(locked):
            raise PermissionError(errno.EACCES, "sharing violation")
        return open_image(source, *args, **kwargs)

    monkeypatch.setattr(Image, "open", deny_read)
    writes = _record_encodes(store, monkeypatch)
    with pytest.raises(PermissionError, match="sharing violation"):
        store.repair_page_assets(entry_id)
    assert not writes
    assert _contents(paths.raw.parent) == before


@pytest.mark.parametrize("locked", ["temporary_jpeg", "page", "persistent"])
def test_repair_handles_windows_rename_contention(tmp_path, monkeypatch, locked) -> None:
    if locked == "temporary_jpeg" and os.name != "nt":
        pytest.skip("Only Windows retries the image writer's internal rename")
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(15)
    paths = store.add_page(entry_id, _img(60))
    page, stage, backup = store._page_directories(entry_id)
    expected = _contents(page)
    paths.thumb.unlink()
    before = _contents(page)
    replace = os.replace
    attempts = 0

    def contend(source, target):
        nonlocal attempts
        if locked == "temporary_jpeg":
            affected = target.parent == stage and target.name.startswith(".")
        else:
            affected = source == stage and target == page
        if affected:
            attempts += 1
            if attempts == 1 or locked == "persistent":
                exc = PermissionError(errno.EACCES, "busy")
                exc.winerror = 5
                raise exc
        replace(source, target)

    writes = _record_encodes(store, monkeypatch)
    monkeypatch.setattr(os, "replace", contend)
    if locked == "persistent":
        with pytest.raises(PermissionError):
            store.repair_page_assets(entry_id)
        assert attempts == 3 and _contents(page) == before
    else:
        assert store.repair_page_assets(entry_id) == (paths, False)
        assert attempts == 2 and _contents(page) == expected
    assert writes == [paths.thumb.name]
    assert not stage.exists() and not backup.exists()


@pytest.mark.parametrize("linked", ["page", "stage", "raw", "current", "thumb"])
def test_repair_rejects_redirected_paths(tmp_path, linked) -> None:
    store = PageStore(root_dir=tmp_path)
    entry_id = _entry_id(12)
    paths = store.add_page(entry_id, _img(50))
    page, stage, _ = store._page_directories(entry_id)
    outside = tmp_path / "outside"
    if linked == "stage":
        link = stage
        outside.mkdir()
    else:
        link = page if linked == "page" else getattr(paths, linked)
        os.replace(link, outside)
    before = _contents(outside) if outside.is_dir() else outside.read_bytes()
    try:
        link.symlink_to(outside, target_is_directory=outside.is_dir())
    except OSError:
        pytest.skip("This host does not permit symlinks")

    with pytest.raises(ValueError, match="Unsafe page storage path"):
        store.repair_page_assets(entry_id)
    assert link.is_symlink()
    assert (_contents(outside) if outside.is_dir() else outside.read_bytes()) == before


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(
            lambda store, entry_id: store.paths_for_entry(entry_id),
            id="paths_for_entry",
        ),
        pytest.param(
            lambda store, entry_id: store.replace_page_set(entry_id, current_image=_img()),
            id="replace_page_set",
        ),
        pytest.param(
            lambda store, entry_id: store.add_page(entry_id, _img()),
            id="add_page",
        ),
        pytest.param(
            lambda store, entry_id: store.remove_page(entry_id),
            id="remove_page",
        ),
        pytest.param(
            lambda store, entry_id: store.prune_pages({entry_id}),
            id="prune_pages",
        ),
        pytest.param(
            lambda store, entry_id: store.repair_page_assets(entry_id),
            id="repair_page_assets",
        ),
    ],
)
@pytest.mark.parametrize(
    "entry_id",
    [
        "",
        ".",
        "..",
        "../outside",
        "..\\outside",
        "nested/page",
        "nested\\page",
        "/absolute",
        "C:\\absolute",
        "0" * 31,
        "A" * 32,
        "550e8400-e29b-41d4-a716-446655440000",
    ],
)
def test_page_store_rejects_invalid_entry_ids_before_page_resolution(
    tmp_path, monkeypatch, operation, entry_id
) -> None:
    store = PageStore(root_dir=tmp_path)
    monkeypatch.setattr(store, "_recover_page_locked", pytest.fail)
    monkeypatch.setattr(store, "_page_directories", pytest.fail)

    with pytest.raises(ValueError, match="32 lowercase hexadecimal"):
        operation(store, entry_id)
