"""Keep DocShadow's native session initialization outside the desktop process."""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import threading
from pathlib import Path
from typing import BinaryIO

import numpy as np

from uniscan.core import docshadow

WORKER_ARG = "--internal-docshadow-worker"
_SIZE = struct.Struct("<II")
_OK = b"\x00"
_FAILED = b"\x01"
_FLOAT_SIZE = np.dtype(np.float32).itemsize


def _read(stream: BinaryIO, size: int) -> bytes:
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError("DocShadow worker stopped before sending a complete result")
    return payload


def serve() -> int:
    """Serve fixed-size float tensors over the private binary pipes."""
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    try:
        session = docshadow._load_session()
        width, height = docshadow.input_size(session)
        outgoing.write(_SIZE.pack(width, height))
        outgoing.flush()
        tensor_size = 3 * width * height * _FLOAT_SIZE
        while data := incoming.read(tensor_size):
            if len(data) != tensor_size:
                return 1
            tensor = np.frombuffer(data, dtype=np.float32).reshape(1, 3, height, width)
            try:
                gain = docshadow._infer_gain(session, tensor)
            except Exception as exc:
                print(f"DocShadow inference failed: {exc}", file=sys.stderr)
                outgoing.write(_FAILED)
            else:
                outgoing.write(_OK)
                outgoing.write(gain.tobytes())
            outgoing.flush()
    except BrokenPipeError:
        return 0
    except Exception as exc:
        print(f"DocShadow worker failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _command() -> list[str]:
    if getattr(sys, "frozen", False):
        return [sys.executable, WORKER_ARG]
    return [sys.executable, "-m", "uniscan", WORKER_ARG]


class DocShadowWorker:
    """Lazily reuse a single model process for the preview and processing jobs."""

    def __init__(self) -> None:
        self._calls = threading.Lock()
        self._state = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._input_size: tuple[int, int] | None = None
        self._model: Path | None = None
        self._closed = False

    def _dispose(self) -> None:
        # Called with the request lock so its streams cannot be used concurrently.
        with self._state:
            process, self._process = self._process, None
            self._input_size = None
        if process is not None:
            process.kill()
            process.wait()
            assert process.stdin is not None and process.stdout is not None
            process.stdin.close()
            process.stdout.close()

    def _connection(self) -> subprocess.Popen[bytes]:
        model = docshadow.model_path().resolve()
        process = self._process
        if process is not None and (process.poll() is not None or model != self._model):
            self._dispose()
        with self._state:
            if self._closed:
                raise RuntimeError("DocShadow worker is closed")
            if self._process is None:
                self._process = subprocess.Popen(
                    _command(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                self._model = model
            return self._process

    def gain_map(self, image: np.ndarray) -> np.ndarray:
        with self._calls:
            process = self._connection()
            assert process.stdin is not None and process.stdout is not None
            try:
                if self._input_size is None:
                    self._input_size = _SIZE.unpack(_read(process.stdout, _SIZE.size))
                width, height = self._input_size
                tensor = docshadow._prepare_input(image, (width, height))
                process.stdin.write(tensor.tobytes())
                process.stdin.flush()
                status = _read(process.stdout, 1)
                if status == _OK:
                    data = _read(process.stdout, width * height * _FLOAT_SIZE)
                    return np.frombuffer(data, dtype=np.float32).reshape(height, width)
                if status != _FAILED:
                    raise EOFError("Unexpected response from the DocShadow worker")
            except (OSError, EOFError):
                self._dispose()
                raise
            raise RuntimeError("DocShadow worker could not compute a gain map")

    def stop(self) -> bool:
        """Terminate any model call without waiting on the UI thread."""
        with self._state:
            self._closed = True
            if self._process is None:
                return False
            self._process.kill()
            return True

    def wait_closed(self) -> None:
        with self._calls:
            self._dispose()
