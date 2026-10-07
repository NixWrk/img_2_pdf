# PyInstaller build definition for the portable Windows distribution.

from PyInstaller.utils.hooks import collect_data_files, collect_submodules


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
