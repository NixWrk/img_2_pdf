# UniScan portable for Windows x64

This directory contains a self-contained UniScan build. It imports camera captures, images, and
PDF pages; corrects and cleans them locally; and exports processed images or a plain, image-based
merged PDF. It does not perform OCR, create searchable PDFs, or preserve the text and vector
objects from an imported PDF.

## Start UniScan

1. Extract the complete ZIP into a user-writable directory and keep its contents together.
2. Run `uniscan.exe doctor --gui-runtime`. Required checks must report `ok`. Optional model features
   may be reported as warnings.
3. Run `uniscan.exe` to open the Qt workspace. **File → About UniScan…** shows
   **Qt · Book edition** and the path of the running executable.
4. For headless conversion, run:

   ```powershell
   .\uniscan.exe convert --input INPUT --output OUTPUT.pdf
   ```

Use `.\uniscan.exe --help` and `.\uniscan.exe convert --help` for the complete option list. A
typical conversion with separate input and output DPI settings is:

```powershell
.\uniscan.exe convert `
  --input scans another-document.pdf `
  --output result.pdf `
  --images-dir processed-pages `
  --input-pdf-dpi 300 `
  --output-pdf-dpi 300
```

`--input-pdf-dpi` controls rasterization of imported PDF pages. `--output-pdf-dpi` controls
physical page layout and PDF export. The older `--pdf-dpi` option remains a compatibility default
for each role that does not have a specific override.

Minimal headless conversion is lossless and does not apply detection or cleanup. Add `--detect`
to propose/apply boundary correction in a headless job, `--mode document` for cleanup, or
`--pdf-jpeg-quality 1..100` for opt-in JPEG compression.

Each raster image, TIFF frame, or rendered PDF page is limited to 150,000,000 pixels by default.
Oversized input fails instead of being silently downscaled; headless runs can choose a different
positive limit with `--max-input-pixels`.

## GUI sessions and processing

Use **File → Save project as…** to make a portable `.uniscan` snapshot, and
**Open project…** to edit a separate working copy. A project may contain full
original photographs even if the exported pages are cropped. Keep it private.

For new camera imports open **Correct page** and adjust the photo correction
switches under Page waves, Deskew, Lighting and Layout. In Boundaries select
**Use full photograph** to work on the archived frame. To keep both versions,
use **File → Append original spread as a new page**.

Processing is local. Recoverable GUI sessions and the processing cache are stored under
`%LOCALAPPDATA%\UniScan`. Only one UniScan process can own the shared autosave session at a time;
a second instance exits with a clear startup error instead of writing the same state concurrently.

Add pages or use Camera, inspect the processed result, then choose Export PDF or Export images.
Use **Compare** to check the original alongside the result. Choose **Clean text** under
**Appearance** to even out the paper background. **Apply to all…** keeps the geometry and
lighting settings of each page. The equivalent command-line option is `--mode clean-text`.
When an automatic crop risks cutting off text, check the page edges or choose **Keep full
source**. If the editor cannot verify a recovered result, review it and choose **Reprocess page**.
PDF export defaults to **Lossless**. UniScan tries a second compression setting for
larger PNGs and keeps the smaller encoding without changing the finished pixels.
**For sharing** uses JPEG and can change fine strokes.

Under **Correct page → Layout → Paper**, choose **Auto · enlarge small pages**
or use `--page-layout auto` to enlarge small scans without cropping. At 300 DPI it
enlarges long edges below 1,984 px toward 2,480 px, up to 2×. Larger pages keep
their resolution. Choose a fixed paper size for uniform sheets with margins.

The editor saves completed changes automatically and pauses export while a draft needs attention.
A5, A4 and Letter pages use the DPI selected when rendering the layout.

Use **File → Add book…** (`Ctrl+Shift+B`) to split clear spreads and prepare the
new pages for A5 with 10 mm margins. Add related pages together to align their print.
Uncertain spreads stay whole for review. **File → Restore original spread…** restores a
saved frame and replaces its listed halves, including their edits. **Appearance → Book**
also works on existing pages and respects their chosen paper size.

Check seams, handwriting, stamps and page numbers in **Compare**. Use **Natural** if
cleanup affects a printed border. **F8** opens the next problem. Before PDF or PNG export,
choose **Compare and edit** for a flagged page or **Export anyway…** to accept the
warnings. Automatic checks can miss faint marks. Keep the originals and choose separate
output paths. To use the same automatic settings in the CLI, add
`--detect --two-page --orientation auto --deskew hybrid --dewarp auto --shadow auto --mode book`.

## Model backends

Headless boundary detection is disabled by default. When `--detect` is enabled,
`--backend auto` selects the built-in OpenCV hybrid policy. The portable package includes ONNX
Runtime, the pinned UVDoc whole-page rectifier, and the pinned DocShadow lighting model. Their
exact SHA-256 identities and copied licenses are recorded under `THIRD_PARTY_LICENSES`. Use
`--dewarp auto|uvdoc` for geometry and `--shadow auto|docshadow|classical` for lighting.

The Office Lens adapter is a bring-your-own-model source-installation feature for compatible
weights that the user is legally permitted to use. The required quad model and optional automatic
mode classifier are documented in the source repository's `docs/office_lens_onnx.md`; they cannot
be enabled by copying unverified model files into this portable package.

PaddleOCR UVDoc remains an optional source-installation fallback. When explicitly selected, it may
initialize or download its own model cache; those weights are not in the portable package. The
built-in text-line dewarper requires no model runtime.

## Output safety

UniScan stages output before publication so cancellation or failure preserves the previous valid
result. Image-directory export tracks only files it owns and preserves unrelated neighbours.
Concurrent UniScan processes serialize publication to the same targets. These locks do not
coordinate edits made by Explorer, an image editor, or another application.

## Package contents

- `LICENSE.txt` — UniScan's MIT license.
- `THIRD_PARTY_LICENSES\INDEX.txt` — dependency and frozen-runtime inventory with copied notices.
- `CHANGELOG.md` — version history.
- `docs\windows_release.md` — artifact and signing status.
- `docs\manual_smoke_checklist.md` — manual validation procedure.
- `docs\document_geometry.md` — processing stages, options, and geometry diagnostics.

## Remove UniScan

Close UniScan and delete the extracted directory. To remove recoverable pages, settings, and the
processing cache as well, delete `%LOCALAPPDATA%\UniScan`. UniScan installs no service, registry
autorun, scheduled task, or system-wide Python package.
