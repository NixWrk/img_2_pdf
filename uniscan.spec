# PyInstaller build definition for the portable Windows distribution.

import os
import subprocess
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# Native dependency discovery must use this interpreter and Windows. Inheriting a
# developer's PATH can bundle a foreign ICU or MSVC DLL that Qt cannot load.
windows = Path(os.environ["SystemRoot"])
os.environ["PATH"] = os.pathsep.join(
    str(path) for path in (Path(sys.executable).parent, Path(sys.base_prefix), windows / "System32", windows)
)

datas = collect_data_files(
    "tkinterdnd2",
    includes=[
        "tkdnd/win-x64/*.dll",
        "tkdnd/win-x64/*.tcl",
        "tkdnd/win-x64-tcl9/*.dll",
        "tkdnd/win-x64-tcl9/*.tcl",
    ],
)
# The UVDoc rectifier reads its graph and external weights from this directory
# at runtime, so both files must land beside the package in the bundle.
datas += [
    ("src/uniscan/ui/assets/check.svg", "uniscan/ui/assets"),
    ("src/uniscan/ui/assets/up_light.svg", "uniscan/ui/assets"),
    ("src/uniscan/ui/assets/down_light.svg", "uniscan/ui/assets"),
    ("src/uniscan/ui/assets/up_dark.svg", "uniscan/ui/assets"),
    ("src/uniscan/ui/assets/down_dark.svg", "uniscan/ui/assets"),
    ("src/uniscan/models/UVDoc_grid.onnx", "uniscan/models"),
    ("src/uniscan/models/UVDoc_grid.onnx.data", "uniscan/models"),
    ("src/uniscan/models/docshadow_sd7k.onnx", "uniscan/models"),
    ("src/uniscan/models/LICENSE", "uniscan/models"),
    ("src/uniscan/models/DOCSHADOW-LICENSE", "uniscan/models"),
    ("src/uniscan/models/README.md", "uniscan/models"),
    ("src/uniscan/models/manifest.json", "uniscan/models"),
]
hiddenimports = collect_submodules("tkinterdnd2")

a = Analysis(
    ["src/uniscan/__main__.py"],
    pathex=["src"],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=["scripts/pyinstaller_hooks"],
    hooksconfig={},
    runtime_hooks=[],
    # onnxruntime is required: it runs the bundled UVDoc rectifier.
    # No dependency is excluded by licence family; Analysis follows declared/imported runtime code.
    excludes=[],
    noarchive=False,
    optimize=0,
)
# Windows 10/11 provide the Universal CRT and API-set forwarders. PyInstaller
# can accidentally resolve copies from an unrelated PATH entry (for example a
# JDK) and freeze those foreign binaries. Never redistribute those copies.
a.binaries = [
    entry
    for entry in a.binaries
    if not (
        entry[0].replace("\\", "/").rsplit("/", 1)[-1].lower().startswith("api-ms-win-")
        or entry[0].replace("\\", "/").rsplit("/", 1)[-1].lower() == "ucrtbase.dll"
    )
]
pyz = PYZ(a.pure)

# Use the Qt mark in Explorer too. Render it away from the build process so
# the bundler does not retain a running Qt application or its loaded DLLs.
icon_path = Path(workpath) / "scanner.png"
subprocess.run(
    [sys.executable, "scripts/render_windows_icon.py", str(icon_path)],
    check=True,
    env={**os.environ, "PYTHONPATH": str(Path("src").resolve()), "QT_QPA_PLATFORM": "offscreen"},
)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="uniscan",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    hide_console="hide-early",
    icon=str(icon_path),
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="uniscan",
)
