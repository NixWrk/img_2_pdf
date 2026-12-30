"""Compare controller processing through poll(), each run in a fresh process."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def peak_mib():
    if sys.platform == "win32":
        import ctypes as ct

        # PROCESS_MEMORY_COUNTERS: two DWORDs followed by eight SIZE_Ts.
        class Memory(ct.Structure):
            _fields_ = [("cb", ct.c_uint32), ("faults", ct.c_uint32), ("sizes", ct.c_size_t * 8)]

        info = Memory()
        if not ct.windll.psapi.GetProcessMemoryInfo(
            ct.c_void_p(-1), ct.byref(info), ct.sizeof(info)
        ):
            raise ct.WinError()
        return info.sizes[0] / 1024**2
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def measure(count, workers, height):
    import cv2
    import numpy as np

    from uniscan.application import page_workers
    from uniscan.application.controller import ApplicationController

    page_workers.MAX_WORKERS = workers
    width = round(height * 148 / 210)
    base = np.full((height, width, 3), 245, np.uint8)
    base[40:-30:16, 20:-20] = 60
    with tempfile.TemporaryDirectory(prefix="us-b-") as root:
        controller = ApplicationController(Path(root))
        try:
            ids = []
            for start in range(0, count, 10):
                pages = [
                    (str(i), cv2.putText(base.copy(), str(i), (10, 25), 0, 0.6, (0, 0, 0)))
                    for i in range(start, min(start + 10, count))
                ]
                ids.extend(e.entry_id for e in controller.add_images(pages))
            start = time.perf_counter()
            job = controller.process_pages(ids)
            completed = None
            while controller.busy:
                for event in controller.poll():
                    if event.job_id == job and event.kind not in ("started", "progress"):
                        completed = event
                if controller.busy:
                    time.sleep(0.005)
            elapsed = time.perf_counter() - start
            if not completed or completed.kind != "completed" or completed.result != tuple(ids):
                raise RuntimeError(completed)
            print(
                f"{count},{workers},{height},{elapsed:.3f},{count / elapsed:.2f},{peak_mib():.1f}"
            )
        finally:
            controller.close()
            controller.wait_closed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", nargs="+", type=int, default=[100, 500])
    parser.add_argument("--workers", type=int, choices=[1, 2])
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if args.workers and len(args.pages) == 1:
        measure(args.pages[0], args.workers, args.height)
    else:
        print("pages,workers,height,seconds,pages_per_second,peak_MiB", flush=True)
        for n in args.pages:
            for width in [args.workers] if args.workers else [1, 2]:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--pages",
                        str(n),
                        "--workers",
                        str(width),
                        "--height",
                        str(args.height),
                    ],
                    check=True,
                )
