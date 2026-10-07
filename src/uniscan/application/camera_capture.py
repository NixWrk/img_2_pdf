"""Framework-neutral camera acquisition with a single lifecycle owner.

Commands never perform device I/O on the caller. One daemon executor owns all
handles (including release); CameraService owns its existing frame grabber.
Call poll() on the application's thread. Frames are raw BGR arrays, without
detection, session mutation, widgets, GUI callbacks, or display conversion.
"""

from __future__ import annotations

import math
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from uniscan.io.camera_service import (
    MAX_BURST_SHOTS,
    CameraMode,
    CameraService,
    FrameInfo,
    list_camera_device_names,
)


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    resolution: tuple[int, int] = (1920, 1080)

    def __post_init__(self) -> None:
        if not isinstance(self.index, int) or self.index < 0:
            raise ValueError("Camera index must be a non-negative integer.")
        if len(self.resolution) != 2 or any(
            not isinstance(size, int) or size <= 0 for size in self.resolution
        ):
            raise ValueError("Resolution must contain two positive integers.")


@dataclass(frozen=True)
class CameraDevice:
    index: int
    name: str


@dataclass(frozen=True)
class CameraSnapshot:
    generation: int
    state: str
    active: bool
    busy: bool
    config: CameraConfig
    effective_resolution: tuple[int, int] | None = None
    fps: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class CameraEvent:
    """kind is done, progress, error or cancelled; operation identifies the command."""

    job_id: int
    operation: str
    kind: str
    generation: int | None
    payload: Any = None
    error: str | None = None


@dataclass
class _Job:
    job_id: int
    operation: str
    generation: int | None
    args: Any = None
    cancel: threading.Event = field(default_factory=threading.Event)


class _Cancelled(Exception):
    pass


class CameraCapture:
    """Async start/stop, discovery, modes and captures, independent of GUI toolkit.

    start() supersedes older lifecycle requests. stop() immediately invalidates
    their results and cancels acquisition; physical release is executor-owned.
    shutdown() defaults to a zero-wait cancellation request, safe for GUI close.
    A positive timeout is for a non-GUI owner/test awaiting bounded shutdown.
    Native driver calls cannot be forcibly interrupted by Python cancellation.
    """

    def __init__(
        self,
        *,
        camera_factory: Callable[..., CameraService] = CameraService,
        device_names: Callable[[], list[str]] = list_camera_device_names,
        device_probe: Callable[..., list[int]] = CameraService.get_available_device_indices,
        mode_probe: Callable[..., list[CameraMode]] = CameraService.probe_modes,
    ) -> None:
        self._factory = camera_factory
        self._device_names = device_names
        self._device_probe = device_probe
        self._mode_probe = mode_probe
        self._lock = threading.RLock()
        self._commands: queue.Queue[_Job | None] = queue.Queue()
        self._results: queue.Queue[CameraEvent] = queue.Queue()
        self._jobs: dict[int, _Job] = {}
        self._next_id = 0
        self._generation = 0
        self._config = CameraConfig()
        self._active = False
        self._closed = False
        self._state = "closed"
        self._error: str | None = None
        self._capture_job: int | None = None
        self._published: CameraService | None = None
        # _owned is accessed exclusively by the executor, never by the GUI.
        self._owned: CameraService | None = None
        self._owned_config: CameraConfig | None = None
        self._thread = threading.Thread(target=self._run, name="CameraCapture", daemon=True)
        self._thread.start()

    def _enqueue(self, operation: str, generation: int | None, args=None) -> int:
        if self._closed:
            raise RuntimeError("Camera acquisition has shut down.")
        self._next_id += 1
        job = _Job(self._next_id, operation, generation, args)
        self._jobs[job.job_id] = job
        self._commands.put(job)
        return job.job_id

    def _invalidate(self) -> None:
        self._generation += 1
        for job in self._jobs.values():
            if job.generation is not None:
                job.cancel.set()
        self._published = None

    def start(self, config: CameraConfig | None = None, *, reconnect: bool = False) -> int:
        """Open/apply resolution and stream asynchronously; latest request wins."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Camera acquisition has shut down.")
            capture = self._jobs.get(self._capture_job)
            if capture is not None and not capture.cancel.is_set():
                raise RuntimeError("Camera is busy capturing. Cancel or finish the series first.")
            self._invalidate()
            if config is not None:
                self._config = config
            self._active = True
            self._state = "opening"
            self._error = None
            return self._enqueue("start", self._generation, (self._config, reconnect))

    def stop(self) -> int:
        """Cancel pending acquisition and release on the owner thread."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Camera acquisition has shut down.")
            self._invalidate()
            self._active = False
            self._state = "closing"
            return self._enqueue("stop", self._generation)

    def configure(self, config: CameraConfig) -> int:
        """Apply asynchronously when active, otherwise remember without opening."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Camera acquisition has shut down.")
            if self._capture_job is not None:
                raise RuntimeError("Camera is busy capturing.")
            if self._active:
                return self.start(config)
            self._invalidate()
            self._config = config
            self._error = None
            self._state = "closed"
            # A configuration change can supersede a queued stop. Enqueue its
            # replacement so an unpublished old stream is still released.
            return self._enqueue("stop", self._generation)

    def discover_devices(self) -> int:
        """Probe off-thread; temporarily release an open camera before discovery."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Camera acquisition has shut down.")
            if self._capture_job is not None:
                raise RuntimeError("Camera is busy capturing.")
            self._state = "probing"
            return self._enqueue("devices", None)

    def probe_modes(self) -> int:
        """Probe the selected device exclusively, then restore desired preview."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Camera acquisition has shut down.")
            if self._capture_job is not None:
                raise RuntimeError("Camera is busy capturing.")
            self._invalidate()
            self._state = "probing"
            return self._enqueue("modes", self._generation, self._config.index)

    def capture_single(self) -> int:
        return self.capture_burst(shots=1, delay_sec=0)

    def capture_burst(self, *, shots: int, delay_sec: float) -> int:
        """Acquire fresh frames on the worker and return named raw pages.

        With preview closed, use a temporary CameraService at the last selected
        configuration and release it before delivering results. Every streaming
        shot, including the first, waits for a new frame after acquisition starts.
        """
        if not isinstance(shots, int) or not 1 <= shots <= MAX_BURST_SHOTS:
            raise ValueError(f"Shots must be between 1 and {MAX_BURST_SHOTS}.")
        if not math.isfinite(delay_sec) or delay_sec < 0:
            raise ValueError("Delay must be a finite non-negative number of seconds.")
        with self._lock:
            if self._closed:
                raise RuntimeError("Camera acquisition has shut down.")
            maintenance = any(
                job.operation in {"devices", "modes"} and not job.cancel.is_set()
                for job in self._jobs.values()
            )
            if (
                self._capture_job is not None
                or maintenance
                or self._state in {"opening", "probing", "closing"}
            ):
                raise RuntimeError("Camera is busy. Wait for the current operation to finish.")
            job_id = self._enqueue("capture", self._generation, (self._config, shots, delay_sec))
            self._capture_job = job_id
            self._state = "capturing"
            return job_id

    def cancel(self, job_id: int | None = None) -> None:
        """Signal cancellation without releasing a handle on the calling thread."""
        with self._lock:
            if job_id is None:
                job_id = self._capture_job
            job = self._jobs.get(job_id)
            if job is not None:
                job.cancel.set()

    def latest_frame_info(self) -> FrameInfo | None:
        """Read the latest unmodified BGR frame; callers must copy before mutation."""
        with self._lock:
            camera = self._published
        return None if camera is None else camera.latest_frame_info()

    def snapshot(self) -> CameraSnapshot:
        with self._lock:
            camera = self._published
            error = self._error
            state = self._state
            effective = None
            fps = None
            if camera is not None:
                effective = camera.effective_resolution
                fps = camera.measured_fps
                error = camera.stream_error or error
                if error:
                    state = "error"
            if state not in {"error", "opening", "closing", "shutdown"} and any(
                job.operation in {"devices", "modes"} and not job.cancel.is_set()
                for job in self._jobs.values()
            ):
                state = "probing"
            return CameraSnapshot(
                self._generation,
                state,
                self._active,
                self._capture_job is not None,
                self._config,
                effective,
                fps,
                error,
            )

    def poll(self, *, limit: int = 32) -> list[CameraEvent]:
        """Drain results on the owner/application thread; discard superseded results."""
        events = []
        for _ in range(limit):
            try:
                event = self._results.get_nowait()
            except queue.Empty:
                break
            with self._lock:
                valid = not self._closed and (
                    event.generation is None or event.generation == self._generation
                )
            if valid:
                events.append(event)
        return events

    def shutdown(self, *, timeout: float = 0.0) -> bool:
        """Request final cancellation; return whether executor has already exited."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Shutdown timeout must be finite and non-negative.")
        with self._lock:
            if not self._closed:
                self._invalidate()
                self._closed = True
                self._active = False
                self._state = "closing"
                for job in self._jobs.values():
                    job.cancel.set()
                self._commands.put(None)
                while True:
                    try:
                        self._results.get_nowait()
                    except queue.Empty:
                        break
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    def _check(self, job: _Job) -> None:
        with self._lock:
            stale = self._closed or (
                job.generation is not None and job.generation != self._generation
            )
        if job.cancel.is_set() or stale:
            raise _Cancelled()

    def _emit(self, job: _Job, kind: str, payload=None, error=None) -> None:
        with self._lock:
            if self._closed or (job.generation is not None and job.generation != self._generation):
                return
            self._results.put(
                CameraEvent(job.job_id, job.operation, kind, job.generation, payload, error)
            )

    def _release(self) -> None:
        camera = self._owned
        self._owned = None
        self._owned_config = None
        with self._lock:
            if self._published is camera:
                self._published = None
        if camera is not None:
            camera.release()

    def _connect(self, job: _Job, config: CameraConfig, *, reconnect=False) -> None:
        self._check(job)
        if self._owned is not None and (
            reconnect or self._owned_config != config or self._owned.stream_error
        ):
            self._release()
        if self._owned is None:
            camera = self._factory(index=config.index, resolution=config.resolution)
            self._owned = camera  # owner always cleans up even if open raises
            camera.open()
            self._check(job)
            camera.start_stream()
            self._owned_config = config
        self._check(job)
        with self._lock:
            self._check(job)
            self._published = self._owned
            self._state = "streaming"
            self._error = None

    def _restore_preview(self, job: _Job) -> None:
        self._check(job)
        with self._lock:
            active, config = self._active, self._config
            generation = self._generation
        if active:
            # Independent discovery may span a device change. Restore only the
            # newest desired connection, never the device that preceded it.
            restore = _Job(job.job_id, "restore", generation, cancel=job.cancel)
            self._connect(restore, config)

    def _execute(self, job: _Job):
        self._check(job)
        if job.operation == "start":
            config, reconnect = job.args
            previous = self._owned_config
            try:
                self._connect(job, config, reconnect=reconnect)
            except _Cancelled:
                raise
            except Exception:
                self._release()
                if previous is not None:
                    # Restore the previous working configuration transactionally.
                    self._check(job)
                    with self._lock:
                        self._config = previous
                    try:
                        self._connect(job, previous)
                    except Exception:
                        self._release()
                raise
            return self.snapshot()
        if job.operation == "stop":
            self._release()
            return None
        if job.operation == "devices":
            self._release()
            try:
                try:
                    names = self._device_names()
                except Exception:
                    names = []
                self._check(job)
                indices = self._device_probe(max_indices=len(names) or 10)
                self._check(job)
                return [
                    CameraDevice(index, names[index] if index < len(names) else f"Camera {index}")
                    for index in indices
                ]
            finally:
                self._restore_preview(job)
        if job.operation == "modes":
            self._release()
            try:
                modes = self._mode_probe(
                    index=job.args,
                    cancel_cb=job.cancel.is_set,
                    on_progress=lambda done, total: self._emit(job, "progress", (done, total)),
                )
                self._check(job)
                return modes
            finally:
                self._restore_preview(job)
        if job.operation == "capture":
            config, shots, delay = job.args
            temporary = self._owned is None
            camera = self._owned
            pages: list[tuple[str, np.ndarray]] = []
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            try:
                if temporary:
                    camera = self._factory(index=config.index, resolution=config.resolution)
                    camera.open()
                self._check(job)
                first_frame = (
                    camera.next_fresh_frame(cancel_cb=job.cancel.is_set)
                    if camera.is_streaming()
                    else None
                )
                self._check(job)
                for index, frame in camera.iter_burst(
                    shots=shots,
                    delay_sec=delay,
                    first_frame=first_frame,
                    cancel_cb=job.cancel.is_set,
                    on_progress=lambda done, total: self._emit(job, "progress", (done, total)),
                ):
                    self._check(job)
                    pages.append((f"camera_{stamp}_{index:03d}.png", frame.copy()))
                self._check(job)
                return pages
            finally:
                if temporary and camera is not None:
                    camera.release()
        raise RuntimeError(f"Unknown camera operation: {job.operation}")

    def _run(self) -> None:
        try:
            while (job := self._commands.get()) is not None:
                started = False
                try:
                    self._check(job)
                    started = True
                    payload = self._execute(job)
                    self._check(job)
                    self._emit(job, "done", payload)
                except _Cancelled:
                    with self._lock:
                        superseded = self._closed or job.generation != self._generation
                    if started and (job.operation != "capture" or superseded):
                        self._release()
                    self._emit(job, "cancelled")
                except Exception as exc:
                    if job.cancel.is_set():
                        # Cancelling a burst must leave a shared preview usable.
                        if started and job.operation != "capture":
                            self._release()
                        self._emit(job, "cancelled")
                    else:
                        if started and job.operation != "capture" and self._published is None:
                            self._release()
                        with self._lock:
                            if job.generation == self._generation:
                                self._error = str(exc) if self._published is None else None
                        self._emit(job, "error", error=str(exc))
                finally:
                    with self._lock:
                        self._jobs.pop(job.job_id, None)
                        if self._capture_job == job.job_id:
                            self._capture_job = None
                        if job.generation == self._generation or (
                            job.operation == "devices" and self._state == "probing"
                        ):
                            self._state = (
                                "capturing"
                                if self._capture_job is not None
                                else "streaming"
                                if self._published
                                else "closed"
                            )
                    self._commands.task_done()
        finally:
            self._release()
            with self._lock:
                self._state = "shutdown"
