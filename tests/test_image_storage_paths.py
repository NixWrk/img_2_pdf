import os

import numpy as np
import pytest

from uniscan.io import imread_unicode, imwrite_unicode
from uniscan.storage import PageStore


@pytest.mark.parametrize("writer", ["imwrite_unicode", "page_store"])
def test_atomic_image_writer_accepts_long_unicode_destination(tmp_path, writer):
    # 251 UTF-8 bytes on POSIX. On legacy Windows keep the final path within
    # MAX_PATH, including its terminating NUL, using the actual pytest temp root.
    padding = 235
    if os.name == "nt":
        path_units = len(str(tmp_path / "снимок.png").encode("utf-16-le")) // 2
        padding = max(0, min(padding, 259 - path_units))
    target = tmp_path / ("снимок" + "x" * padding + ".png")
    target.write_bytes(b"previous contents")
    pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)

    if writer == "page_store":
        PageStore(root_dir=tmp_path).write_image(target, pixels)
    else:
        assert imwrite_unicode(target, pixels)

    np.testing.assert_array_equal(imread_unicode(target), pixels)
    assert [path for path in tmp_path.iterdir() if path.is_file()] == [target]
