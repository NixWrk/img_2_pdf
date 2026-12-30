# UniScan command and development reference

Commands below run from the repository root. For the desktop workflow see the [quick start](../README.md).

## Inputs and outputs

### Supported input

| Input | Behavior |
|---|---|
| JPG/JPEG, PNG, WEBP, BMP | One page per file |
| TIF/TIFF | Every frame is imported as a page |
| PDF | Every page is rasterized with `pypdfium2` and streamed |
| Folder | Supported files in that folder only, in natural order (`page2` before `page10`) |
| Camera/clipboard | GUI only |

EXIF orientation is applied. Alpha is composited on white. Higher-bit-depth samples are scaled into
the 8-bit processing pipeline instead of being saturated by a naive cast.

Every raster, TIFF frame, restored page, cache image, and rendered PDF page is checked before
decoding or allocation. The default fail-closed limit is **150,000,000 pixels per page**. The CLI
can lower or raise the input limit with `--max-input-pixels`. A PDF page that is too large at the
requested input DPI fails; UniScan does not silently reduce its DPI and change its physical size.

A5/A4/Letter layout has a separate fixed **150,000,000-pixel output allocation limit**. Reduce output
DPI if a standard-page layout exceeds it.

### Produced output

- a required plain merged PDF in `convert`;
- optional processed page images: PNG, JPG/JPEG, WEBP, TIF/TIFF;
- a JSON run report for `convert`, defaulting to `<output>.report.json`.

The PDF contains raster pages. It is not searchable and does not retain text, links, forms,
bookmarks, layers, or vector objects from an input PDF. Headless `convert` uses lossless embedding
by default. Use `--pdf-jpeg-quality 1..100` to opt into JPEG compression for smaller photographic
PDFs; `--pdf-jpeg-quality 0` is the lossless default.

## Headless conversion

A minimal conversion:

```powershell
.\.venv\Scripts\python.exe -m uniscan convert `
  --input scans page-cover.png source.pdf `
  --output out\document.pdf
```

This safe default does not opt into boundary detection, cleanup, or geometric transforms. Input
PDF pages are still rasterized because UniScan's output is a raster PDF.

A more complete document job:

```powershell
.\.venv\Scripts\python.exe -m uniscan convert `
  --input scans `
  --output out\document.pdf `
  --images-dir out\pages `
  --report out\document.report.json `
  --mode document `
  --detect `
  --orientation auto `
  --deskew hybrid `
  --dewarp auto `
  --page-layout a4 `
  --page-margin-mm 10 `
  --output-pdf-dpi 300 `
  --pdf-jpeg-quality 80 `
  --lighting-diagnostics
```

Important defaults and controls:

| Area | Options and actual default |
|---|---|
| Cleanup | `--mode {none,document,clean-text,book,grayscale,whiteboard,photo,b/w}` defaults to `none` |
| Detection | disabled; `--detect` enables it, and `--backend auto` then means local OpenCV `cv_hybrid` |
| Detector choices | `auto`, `office_lens_onnx`, `cv_hybrid`, `opencv_quad`, `opencv_hough`, `opencv_minrect` |
| Detection failure | keep the unchanged page by default; `--strict-detect` fails the whole atomic job |
| Geometry | `--orientation none`, `--deskew none`, and `--dewarp none` by default |
| Book spreads | `--two-page` splits only when a confident central gutter is detected |
| Layout | `--page-layout` defaults to `a5` for Book and `none` otherwise. `auto` enlarges small pages. A5/A4/Letter default to 10 mm margins and centred placement |
| Cleanup detail | binarization and despeckle default to `none`; local window defaults to 31 |
| Images | disabled unless `--images-dir` is set; format defaults to PNG |
| PDF compression | lossless by default; `--pdf-jpeg-quality 1..100` opts into JPEG embedding |
| Stage cache | disabled unless `--stage-cache-dir` is set; enabled limit defaults to 512 MiB |

Use `--detect` to opt into boundary detection. `--no-detect` remains a compatibility alias for
the safe default. `--strict-detect` requires `--detect`.

The desktop editor and `--detect --backend auto` use the same hybrid detector. Before an
automatic crop, UniScan checks for groups of strokes, long rules and coloured marks outside
the proposed frame. A rejected frame keeps the whole image and records
`content_outside_boundary` in the review reasons. Strict detection stops the conversion
instead. This check is a heuristic. Inspect faint notes and content close to page edges.

### The two PDF DPI roles

PDF DPI is intentionally split:

- `--input-pdf-dpi` controls rasterization of input PDF pages;
- `--output-pdf-dpi` assigns physical size during page layout and PDF export;
- legacy `--pdf-dpi` supplies the default for both roles when an explicit override is absent.

All three default to an effective 300 DPI. Use the same input and output DPI to preserve the
physical scale of an unlaid-out input PDF. Changing only output DPI changes the physical page size.
For `--page-layout a5|a4|letter`, output DPI controls pixel dimensions while the requested paper
size remains fixed.

`--page-layout auto` preserves the full frame. It targets a 210 mm long edge at output
DPI and enlarges only pages below 80% of that target, up to 2×. At 300 DPI the threshold
is 1,984 pixels and the target is 2,480 pixels. Pages above the threshold retain their
dimensions. Physical sizes can differ. The report records scale, sampling, effective DPI
and a warning for very low source detail. Use `none` to skip this step entirely.

For PNG outputs of at least 128 KiB, UniScan compares the default lossless encoding
with adaptive PNG compression at level 3 and keeps the smaller file. Lossless PDF
assembly uses the same page pixels. The saving depends on the scan.

### Geometry and cleanup stages

Boundary detection/perspective and spread splitting happen first. When a forced 90/180/270
orientation is configured with `--two-page`, that known rotation is applied before the spread
decision. The desktop editor and headless converter share `process_document_page()`.
It applies orientation, page dewarping, small-angle deskew, lighting correction, cleanup
and optional auto, A5, A4 or Letter layout in that order. The editor applies an additional manual
quarter turn just before layout.

`--orientation auto` uses conservative non-OCR layout evidence. For a camera series whose physical
rotation is known, use `--orientation 90`, `180`, or `270` to force that clockwise correction and
avoid inherently ambiguous 180-degree text-direction guesses.

`--mode book` adjusts paper tone, whitens likely binding and backing strips and defaults
to A5 (148 × 210 mm). Use `--page-layout none` to skip fixed-size placement.
On fixed sheets, Book measures the printed blocks of comparable pages in the batch
before placing them at a shared scale and top position. Their layout reason is
`book_matched`. The scale is limited by the space needed for all remaining marks.
Sparse pages and unusual layouts can be placed individually. In automatic Book dewarping,
a sufficiently clear table grid can guide a bounded correction of curved rules.
The page report shows `bookSampling` and an approximate `effectiveSourceDpi` for the
input to layout at its final print size. Fixed Book sheets use cubic enlargement or
area reduction. At scales of 1.65× or above and 0.72× or below, a bounded contrast
adjustment reinforces dark detail. Above 1.8× enlargement, sources below 120 effective
DPI get a `low_source_resolution` warning. This estimates available pixels and does
not measure focus or recover lost detail. Keep source bypasses this step.
Detection, splitting, geometry and lighting are independent options. Add `--detect --two-page`
for spread photographs. Verify ambiguous seams, printed rules and notes against the originals.
For the same automatic settings as **Add book**, use
`--detect --two-page --orientation auto --deskew hybrid --dewarp auto --shadow auto --mode book`.

`--mode clean-text` estimates local paper brightness and adjusts the tone of the ink. It
can leave a clean page or photograph unchanged. Distinct coloured marks are blended back.
Use `--mode document` to preserve colour with contrast adjustment and denoising, or
`--mode grayscale` for a monochrome document.

Spread mode is conservative: the oriented source frame must itself have spread-like landscape
geometry, a wide detector crop alone is not sufficient, and an uncertain image is kept as one page
instead of being cut at its midpoint. The report records `spreadDetected`, `spreadConfidence`, and
`spreadReason` for each produced page. A small boundary crop that changes a portrait source into a
wide strip is rejected as destructive and recorded as a detection fallback; a substantial
landscape crop can still represent a real spread inside a portrait PDF canvas. When boundary
detection leaves that canvas intact, a large horizontal content region is checked separately.
After a confident split, each half receives its own perspective pass. A second-pass quadrilateral
must cover at least 60% of the half, span at least 80% of its width, reach safe top/bottom bands,
and have page-like proportions, so table columns and partial crops are rejected.

`--dewarp textline` uses the built-in text-line geometry estimator and needs no optional model
runtime. `--dewarp docscanner_l` runs the exact SHA-pinned external DocScanner-L ONNX graph when
`UNISCAN_DOCSCANNER_MODEL` points to it. `--dewarp auto` is a conservative policy when explicitly
selected. A one-sided correction needs at least six long lines distributed over the
page and a measurable drop in their median curvature. The report records the accepted
`bindingSide` as `left` or `right`. For strong bends, a second estimator follows
groups of words. A result with `dewarpReason` of `local_text_flow` records
`lineAlignmentBefore` and `lineAlignmentAfter`, the fraction of line contrast retained
when averaging across horizontal strips. Higher values indicate better alignment.
Other methods leave these scores at zero. The general text-line and UVDoc checks
apply if neither correction passes. Bundled UVDoc is enabled in auto mode by default. The separate PaddleOCR fallback requires `--auto-dewarp-uvdoc`. The balanced
real-camera gate retains bundled UVDoc as the automatic neural default; DocScanner-L remains an
explicit alternative. On the aspect-corrected full DIR300 benchmark, DvD led quality while
DocScanner-L was the strongest exact ONNX production candidate. Lighting diagnostics
measure shadows, possible glare, clipping, and unevenness without claiming to reconstruct missing
detail.

See [the geometry guide](document_geometry.md), the
[balanced real-camera benchmark](geometry_real_camera_benchmark_2026-08-17.md), and
[the stage-order audit](geometry_stage_order_audit_2026-08-15.md) for the measured limitations
of the current order and the plan that addresses them.

## JSON report

The current report uses version 6 of the JSON schema. The `schemaVersion` field identifies
this version for consumers. Each run includes the following information.

- canonical output/report/image paths and discovered inputs;
- `inputPdfDpi`, `outputPdfDpi`, legacy `pdfDpi` (the output DPI), `pdfJpegQuality`, and
  `maxInputPixels`;
- every effective detector, geometry, cleanup, layout, and cache setting;
- page count, detected/fallback count, and per-page fallback reason;
- orientation, deskew, dewarp, content-box, cleanup, and lighting evidence;
- per-page and per-stage durations;
- stage-cache hits and aggregate cache statistics.

Inspect `reviewReasons` for `ambiguous_spread` (kept whole), `possible_content_loss`
(strokes may have faded during cleanup) and `residual_binding` (a dark edge may remain).
These warnings do not stop a headless conversion. A page can have more than one warning.

Reports include local paths and may therefore contain sensitive filenames. Treat them like the
documents they describe.

## Atomic output and concurrent writers

Choose a separate output PDF ending in `.pdf`. The CLI protects inputs to the current
conversion and can replace existing output files without confirmation. The Qt editor checks
new imports against a local registry of source paths and file identities in
`imported_sources.json` in the state directory. Older sessions can lack source records.

Direct PDF/image exports are staged and atomically replaced. A batch conversion stages its PDF,
optional image directory, and report as one recoverable transaction:

- cancellation or failure preserves the previously published output set;
- a durable journal rolls back an interrupted prepared transaction on the next matching run;
- an ownership manifest replaces only image files previously written by UniScan and preserves
  unrelated neighboring files;
- direct and batch UniScan processes use the same canonical target locks;
- link-like output paths and symlink, junction, reparse-point, or multiply-linked lock files are
  rejected before mutation.

These locks coordinate **UniScan writers only**. Explorer, an editor, a sync client, or an arbitrary
script does not honor them. Do not modify the same final files concurrently from another program.

## Stage cache

The processing-stage cache is lossless, atomic, bounded, and dependency-aware. Keys include source
pixels, options, upstream stage identity, and the processing algorithm version. Corrupt or oversized
entries become misses and are deleted. Changing a late cleanup option can reuse earlier valid
geometry stages, while changing geometry invalidates downstream results.

The desktop editor stores its processing cache in the current state directory.
The CLI cache is opt-in:

```powershell
.\.venv\Scripts\python.exe -m uniscan convert `
  --input scans --output out\document.pdf `
  --stage-cache-dir out\stage-cache --stage-cache-max-mb 512
```

UVDoc- or DocScanner-backed and downstream results are not reused persistently when UniScan cannot
prove a stable model identity.

## Optional Office Lens ONNX backend

Office Lens support is bring-your-own-model (BYOM). UniScan does not distribute Microsoft Lens
weights, and installing the optional runtime does not grant rights to model files.

Install the runtime and point UniScan to a lawfully obtained model directory:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[office-lens]"
$env:UNISCAN_OFFICE_LENS_MODEL_DIR = "D:\licensed-models\office-lens"
```

The quad model `mnv2_ep42_wb_quant.ort` is required. The classifier
`triclass_doc_classifier.ort` is required only by the standalone Office Lens `--mode auto`
cleanup flow.

```text
explicit document/whiteboard/photo mode:
image -> quad model -> quad refinement -> warp -> selected cleanup

auto mode:
image -> classifier -> quad model -> quad refinement -> warp -> resolved cleanup
```

In the production converter, `--backend office_lens_onnx` uses the quad model for boundary
detection when `--detect` is enabled, while `--mode` selects UniScan cleanup independently. The
default `--backend auto` does not select Office Lens; it selects `cv_hybrid`.

`uniscan doctor` reports a missing optional model as disabled. A configured but unreadable quad
model is a blocking failure. A missing or broken classifier is non-blocking because explicit modes
remain usable.

More details and the direct one-image runner are in
[the Office Lens adapter guide](office_lens_onnx.md).

## Optional PaddleOCR UVDoc

UVDoc is a post-crop dewarp backend, not a boundary detector.

- `--dewarp paddleocr_uvdoc` explicitly selects it.
- `--dewarp auto --auto-dewarp-uvdoc` permits it only as a fallback.
- `--uvdoc-cache` selects its cache location.

A compatible PaddleOCR runtime is not installed by the standard package or portable build, and
there is currently no `uvdoc` project extra. The bundled UVDoc ONNX model works offline. PaddleOCR uses its own weights. PaddleOCR may initialize, download, or populate its model cache on first
explicit use, so do not enable UVDoc when a strictly offline first run is required.

## Diagnostics and troubleshooting

Run the core checks:

```powershell
.\.venv\Scripts\python.exe -m uniscan doctor
.\.venv\Scripts\python.exe -m uniscan doctor --gui-runtime
.\.venv\Scripts\python.exe -m uniscan doctor --camera --camera-index 0
.\.venv\Scripts\python.exe -m uniscan doctor --json
```

Common failures:

- **Another UniScan process is using the autosave session** - close the other GUI or launch with a
  different `UNISCAN_STATE_DIR`.
- **Input exceeds the safe pixel limit** - lower `--input-pdf-dpi`, crop/resample the source, or
  deliberately adjust `--max-input-pixels` if the machine can safely handle it.
- **A5/A4/Letter DPI mismatch in the GUI** - set the target PDF DPI and apply the preview again.
- **No boundary found** - inspect the unchanged fallback page, try a specific OpenCV backend or
  manual corners, or use `--strict-detect` when fallback is unacceptable.
- **Office Lens disabled** - configure the external quad model and install `onnxruntime`; add the
  classifier only for standalone auto mode.
- **Recovered cache/session warning** - UniScan rejected stale or corrupt derived data. The source
  page remains the authority.

## Development and verification

Install development and release tools:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,release,legacy-tk]"
```

Run the automated checks from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest --cov=uniscan --cov-report=term-missing --cov-fail-under=60 -q
.\.venv\Scripts\python.exe -m coverage report --omit=src/uniscan/ui/app.py --fail-under=80
```

On Windows, the compatibility tests keep the Tk workspace and its dialogs transparent
and disabled while checking the actual layout. To inspect these legacy tests visually,
run `python -m pytest --show-tk tests/test_stage_workspace.py`. The current Qt workspace
has separate tests in `tests/test_qt_app.py` and `tests/test_simple_workspace.py`.

Quality baselines

```powershell
.\.venv\Scripts\python.exe -m uniscan benchmark-quality `
  --input benchmarks\corpus_v1 `
  --output quality-report.json `
  --baseline benchmarks\corpus_v1\baseline.json

.\.venv\Scripts\python.exe -m uniscan benchmark-geometry `
  --input benchmarks\geometry_v1 `
  --output geometry-report.json `
  --baseline benchmarks\geometry_v1\baseline.json
```

Quality-first model tournament (candidate licences are recorded but never scored):

```powershell
.\.venv\Scripts\python.exe -m uniscan benchmark-models `
  --input benchmarks\geometry-real-v1 `
  --candidate uvdoc=out\uvdoc `
  --candidate docscanner-l=out\docscanner-l `
  --candidate dvd=out\dvd `
  --output out\geometry-tournament.json
```

See [the tournament manifest and candidate contract](model_tournament.md) and the
[current model shortlist](model_evaluation.md).
The tournament guide also documents the fail-closed `docunet-corrected`/`dir300` importer,
known `64_1`/`64_2` correction, versioned OCR subsets and hash-bound official LD/AAD results.

Build the Windows x64 portable ZIP, SHA-256 file, frozen-runtime smoke tests, and dependency-license
inventory:

```powershell
.\scripts\build_windows.ps1
```

Tagged CI creates a draft prerelease only. Public distribution still requires clean-machine and
real-camera smoke evidence, archive/license review, checksum verification, Authenticode signing,
and a deliberate manual publish. See the [release checklist](release_checklist.md) and
[manual smoke checklist](manual_smoke_checklist.md).

## Architecture map

| Module | Responsibility |
|---|---|
| `src/uniscan/io` | bounded raster/PDF loading and camera service |
| `src/uniscan/core/pipeline.py` | boundary detection, perspective, spread split |
| `src/uniscan/core/processing.py` | canonical post-detection stage controller |
| `src/uniscan/core` | orientation, deskew, dewarp, cleanup, content box, layout |
| `src/uniscan/session` | ordered page model, manifest schema and recovery |
| `src/uniscan/storage` | disk-backed PageStore and persistent stage cache |
| `src/uniscan/export` | atomic PDF/image publication and output locks |
| `src/uniscan/tools/batch_pipeline.py` | supported headless production pipeline and report |
| `src/uniscan/diagnostics.py` | runtime, optional-model, GUI and camera checks |
| `src/uniscan/ui` | desktop acquisition, review, Apply and export workflow |
| `src/uniscan/office_lens` | optional BYOM ONNX adapter |
