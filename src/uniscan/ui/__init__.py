"""Unified UI package."""

def run_app(frontend="qt"):
    """Load only the selected presentation framework."""
    if frontend == "qt":
        from .qt_app import run_app as launch
    elif frontend == "tk":
        from .app import run_app as launch
    else:
        raise ValueError(f"Unknown frontend: {frontend}")
    return launch()


def __getattr__(name):
    if name == "UnifiedScanApp":
        from .app import UnifiedScanApp
        return UnifiedScanApp
    raise AttributeError(name)

__all__ = ["UnifiedScanApp", "run_app"]
