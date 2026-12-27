from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from uniscan.application import docshadow_worker
from uniscan.core import docshadow


def test_worker_matches_local_gain_and_reuses_the_model(monkeypatch):
    monkeypatch.delenv(docshadow.MODEL_ENV_VAR, raising=False)
    if not docshadow.is_available():
        pytest.skip("Bundled DocShadow model is unavailable in this checkout")

    y, x = np.indices((61, 93))
    page = np.stack((120 - x, 60 + y, 100 + x // 2), axis=-1).astype(np.uint8)
    expected = docshadow.gain_map(page)
    worker = docshadow_worker.DocShadowWorker()
    try:
        np.testing.assert_array_equal(worker.gain_map(page), expected)
        first_process = worker._process
        np.testing.assert_array_equal(worker.gain_map(page), expected)
        assert worker._process is first_process
    finally:
        worker.stop()
        worker.wait_closed()
    assert first_process.poll() is not None


def test_stopping_worker_interrupts_a_call_during_model_load(monkeypatch):
    launched = threading.Event()
    worker = docshadow_worker.DocShadowWorker()
    monkeypatch.setattr(
        docshadow_worker,
        "_command",
        lambda: [sys.executable, "-c", "import time; time.sleep(120)"],
    )
    connect = worker._connection

    def signal_connection():
        process = connect()
        launched.set()
        return process

    monkeypatch.setattr(worker, "_connection", signal_connection)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(worker.gain_map, np.zeros((16, 16, 3), np.uint8))
        try:
            assert launched.wait(10)
        finally:
            worker.stop()
            worker.wait_closed()
        with pytest.raises((EOFError, OSError)):
            future.result(timeout=5)

    with pytest.raises(RuntimeError, match="closed"):
        worker.gain_map(np.zeros((16, 16, 3), np.uint8))
