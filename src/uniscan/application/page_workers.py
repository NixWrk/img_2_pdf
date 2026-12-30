"""Bound decoded page work across concurrent controller jobs."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Condition, Event, Lock

from PIL import Image

from uniscan.core.layout import PAGE_LAYOUT_NONE


MAX_WORKERS = 2
# Estimated scratch space for colour, masks and float maps, not an RSS cap.
_BUDGET = 768 * 1024**2
_capacity = Condition()
_active = _reserved = 0


@contextmanager
def page_slot(source, request, cancelled):
    global _active, _reserved
    with Image.open(source) as header:
        pixels = header.width * header.height
    if request.page_layout != PAGE_LAYOUT_NONE:
        pixels = max(pixels, 9 * 12 * request.page_dpi**2)
    # Oversized pages can still run alone.
    cost = min(_BUDGET, pixels * 64)
    with _capacity:
        while _active >= MAX_WORKERS or _reserved + cost > _BUDGET:
            if cancelled():
                raise RuntimeError("Processing cancelled")
            _capacity.wait(0.05)
        if cancelled():
            raise RuntimeError("Processing cancelled")
        _active += 1
        _reserved += cost
    try:
        yield
    finally:
        with _capacity:
            _active -= 1
            _reserved -= cost
            _capacity.notify_all()


def run_pages(items, process, collect, cancel):
    """Keep only a window of futures. Drain writers before job cleanup."""
    stopped = Event()
    lock = Lock()
    failures = []

    def cancelled():
        return cancel.is_set() or stopped.is_set()

    def run(index):
        if cancelled():
            raise RuntimeError("Processing cancelled")
        try:
            return process(index, items[index], cancelled)
        except BaseException as exc:
            # A sibling may observe cancellation before this future is read.
            with lock:
                failures.append(exc)
                stopped.set()
            raise

    width = min(len(items), MAX_WORKERS)
    if width <= 1:
        for index in range(len(items)):
            collect(index, run(index))
        return

    pending = deque()
    with ThreadPoolExecutor(width, thread_name_prefix="UniScanPage") as pool:
        try:
            for index in range(len(items)):
                if cancelled():
                    raise RuntimeError("Processing cancelled")
                pending.append(pool.submit(run, index))
                if len(pending) == width:
                    collect(index + 1 - width, pending.popleft().result())
            for index, future in enumerate(pending, len(items) - len(pending)):
                collect(index, future.result())
        except BaseException:
            stopped.set()
            for future in pending:
                future.cancel()
            if failures:
                raise failures[0]
            raise
