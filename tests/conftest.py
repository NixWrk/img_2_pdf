import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def pytest_addoption(parser):
    parser.addoption(
        "--show-tk",
        action="store_true",
        help="Show the legacy Tk windows during Windows desktop tests.",
    )


@pytest.fixture
def quiet_tk(monkeypatch, pytestconfig):
    """Keep Tk's real layout and event loop without covering the Windows desktop."""
    if sys.platform != "win32" or pytestconfig.getoption("--show-tk"):
        yield False
        return

    import gc
    import tkinter as tk

    # withdraw() would unmap the widgets and break geometry tests. Apply
    # these flags before CustomTkinter can show a root or a child dialog.
    for window_class in (tk.Tk, tk.Toplevel):

        def initialize(window, *args, _init=window_class.__init__, **kwargs):
            _init(window, *args, **kwargs)
            if isinstance(window, tk.Tk) and not window._tkloaded:
                return
            window.wm_attributes("-alpha", 0.0, "-toolwindow", True, "-disabled", True)

        monkeypatch.setattr(window_class, "__init__", initialize)

    # A monitor DPI change makes CustomTkinter restore opacity via attributes().
    def attributes(window, *args):
        if len(args) == 2 and args[0] == "-alpha":
            return window.wm_attributes("-alpha", 0.0)
        return window.wm_attributes(*args)

    monkeypatch.setattr(tk.Wm, "attributes", attributes)
    yield True
    # Release any remaining Tk variables on their owning thread before a
    # subsequent worker can trigger cyclic garbage collection.
    gc.collect()
