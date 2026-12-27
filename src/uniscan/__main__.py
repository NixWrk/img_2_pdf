"""Module entrypoint for ``python -m uniscan``."""

from __future__ import annotations

import sys


if __name__ == "__main__":
    from uniscan.application.docshadow_worker import WORKER_ARG, serve

    if sys.argv[1:] == [WORKER_ARG]:
        raise SystemExit(serve())

    from uniscan.cli import main

    raise SystemExit(main())
