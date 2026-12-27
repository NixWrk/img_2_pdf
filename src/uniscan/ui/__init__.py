"""Unified UI package."""

import sys


def run_app(frontend="qt"):
    """Load only the selected presentation framework."""
    if frontend == "qt":
        from .qt_app import run_app as launch
    elif frontend == "tk":
        try:
            from .app import run_app as launch
        except ModuleNotFoundError as exc:
            if exc.name in {"_tkinter", "tkinter"}:
                print("The legacy interface requires Python with Tcl/Tk support.", file=sys.stderr)
            elif exc.name in {"customtkinter", "tkinterdnd2"}:
                print(
                    'Install the legacy interface with pip install "uniscan[legacy-tk]". '
                    'From a source checkout, run python -m pip install -e ".[legacy-tk]".',
                    file=sys.stderr,
                )
            else:
                raise
            return 2
    else:
        raise ValueError(f"Unknown frontend: {frontend}")
    return launch()


def __getattr__(name):
    if name == "UnifiedScanApp":
        from .app import UnifiedScanApp

        return UnifiedScanApp
    raise AttributeError(name)


__all__ = ["UnifiedScanApp", "run_app"]
