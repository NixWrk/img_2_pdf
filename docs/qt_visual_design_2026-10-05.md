# Qt visual iteration — 2026-10-05

The first Qt delivery mainly migrated functionality. The user identified the missing
design work. This iteration changes the working editor's structure and visual
hierarchy while preserving processing and document commands.

Document first: graphite canvas, quiet chrome, real page thumbnails, direct horizontal
stage navigation and a focused inspector. Export is the main finishing action.
Acquisition automation belongs to the page rail, outside individual stage settings.

Implementation: `qt_app.py`, `qt_theme.py`, `qt_icons.py`, `qt_page_delegate.py` and the
authored checkbox SVG. `qt_capture.py` settles disclosure layout synchronously so
advanced controls can be scrolled into view with the new sizing. Package data and
the Windows build definition include the SVG.

The renders use five generated illustrative document pages and the actual Qt widgets.
No image-generation model or operating-system screen capture was used. Light/dark
1360×860 and light 1100×760 compositions were inspected together, corrected together,
and confirmed once. This verifies shown composition, not model quality or real-camera
usability. The render helper uses an installed font for Windows offscreen rendering.

The final combined Qt shell, camera, canvas and thumbnail run passed **78 tests**
in 19.26 seconds. Ruff and whitespace checks passed. The previous
1099-test full run belongs to the migration before this visual iteration.

[Light](images/qt_workspace_design_light_2026-10-05.png) ·
[Dark](images/qt_workspace_design_dark_2026-10-05.png)
