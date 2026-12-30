# Document geometry pipeline

UniScan treats four geometrically different problems as independent stages:

```text
source page → boundary detection / perspective → orientation → deskew → local dewarp → cleanup → export
```

This separation matters. A four-corner perspective transform can make the page rectangular but
cannot straighten curved text lines. Deskew rotates the whole page but also cannot remove local
paper waves.

After boundary detection, GUI preview/apply and headless conversion call the same
`PageProcessingRequest → process_document_page() → PageProcessingResult` controller. It owns stage
order, cancellation checkpoints, typed diagnostics, and per-stage latency. Acquisition and page
boundary detection remain outside it because they can produce zero, one, or two pages.

## Boundary detection

The production CLI accepts these policies through `--backend`:

- `auto`: offline OpenCV hybrid detector;
- `office_lens_onnx`: optional BYOM model mask plus OpenCV quad refinement;
- `cv_hybrid`: compares contour, Hough-line, and minimum-rectangle candidates;
- `opencv_quad`, `opencv_hough`, `opencv_minrect`: explicit classical baselines;

PaddleOCR UVDoc is deliberately absent from boundary policies: it is a holistic rectifier and
belongs to the independent dewarp stage. Keeping the classical baselines selectable makes quality
and latency comparisons reproducible.

## Orientation

Orientation correction is disabled by default (`--orientation none`). When explicitly selected,
`--orientation auto` performs conservative 0/90/270-degree correction without OCR. It compares
horizontal line-layout evidence and glyph baseline asymmetry. Sparse, graphical, or ambiguous
pages remain unchanged and the reason is recorded. EXIF orientation is still applied while loading,
and manual 90-degree rotation remains available in Page tools.

With `--two-page`, a forced `--orientation 90|180|270` is applied before spread classification so
a sideways portrait page is evaluated in its actual portrait geometry. The oriented source frame
must be landscape before a detector crop can be considered a spread. A spread is split only when
the central-gutter detector is confident; no midpoint fallback is used for uncertain frames. A
small boundary result that changes a portrait source into a landscape strip is rejected so an
internal table or diagram cannot become a destructive page crop. A large landscape crop is still
eligible for gutter detection because imported portrait PDF pages can contain photographed spreads.
If boundary detection leaves the PDF canvas intact, a horizontal content box covering at least 30%
of it is also eligible. Automatic 180-degree correction is intentionally disabled because page
direction cannot be established reliably without OCR; use explicit `--orientation 180` when known.
After splitting, each half is perspective-corrected independently. The candidate quadrilateral
must cover at least 60% of the half, span at least 80% of its width, reach safe top/bottom bands,
and have plausible page proportions; otherwise the uncut half is retained. This second pass
corrects planar camera perspective, not cylindrical paper curl.

## Deskew

`--deskew` controls small-angle page rotation:

- `hybrid`: weighted Hough estimate when enough long text/edge lines agree, otherwise the
  foreground `minAreaRect` baseline;
- `hough`: line-only estimate, useful for text-heavy pages;
- `min_area`: previous whole-foreground implementation;
- `manual`: an exact operator angle supplied by GUI or by `--deskew-angle` (bounded to +/-20°);
- `none`: no rotation.

The GUI exposes the same estimators plus a manual-angle slider. Right-angle orientation remains an
independent policy because it uses layout evidence rather than a small-angle line estimate.

## Per-page stage overrides in the GUI

Selecting exactly one page with committed processing loads its durable recipe into Processing.
Changing orientation, deskew, dewarp, lighting, cleanup or layout therefore replaces only that
choice; all other automatic/manual/off policies remain as committed. Applying a geometry editor
replays the same downstream recipe. A stage already baked into the stored source, such as a manual
90-degree rotation, is the only stage disabled during that replay.

This makes the intended recovery path for a difficult page explicit: adjust four boundary corners,
the split line, an exact deskew angle, or the three wave curves, preview, and apply while leaving
satisfactory automatic stages alone. Multi-page selection still uses the visible document controls
as one batch recipe and is labelled as mixed/default state.

## Removing page waves

Page dewarping is disabled by default in the CLI (`--dewarp none`). **Add book** runs it
automatically. In the editor, choose **Correct page → Page waves → Automatic**.
`--dewarp auto` measures curvature, blank
borders, edge ink, aspect ratio, text-line curvature, and projective convergence before and after
correction, and rejects a candidate that does not improve measurable geometry or introduces
artifacts. Automatic page-model candidates must also retain enough text-line evidence and bounded
edge content; a perspective gain cannot excuse a meaningful curvature regression, and a curvature
gain cannot excuse perspective worsening beyond `max(0.02, 15% of the source score)`.

For a single leaf up to 24 megapixels, Automatic first checks for curved printed
rules along both axes or a shared bow in two justified text margins. It records
an accepted fit as `page_axis_guides`. The two coordinate maps are composed
before sampling. The frame stays fixed and crossing guides are rejected.

Otherwise Automatic looks for a repeated bend near
one edge. At least six long lines must span the page vertically. The estimator fits
each line against the flatter side, checks its predictions on held-out rows and
models the upper and lower parts separately. Displacement decays toward the centre
and vanishes at the frame. The rendered candidate must retain at least 85% of
measurable lines and reduce their median RMS error by at least 12%. The page report
records the accepted side in `bindingSide`. This model only moves pixels vertically.
When long baselines are unavailable or the bend changes direction, Automatic
also checks local word groups. The estimator measures tilt over seven neighbouring
strips, discards isolated directions and integrates the remaining measurements
across the page. A separate, wider horizontal projection checks the rendered
preview. The map keeps every column and both end rows. It cannot unfold hidden
text, restore focus or undo horizontal compression. Sparse text may require
manual correction. See [real spread checks](real_spreads.md).

Choose **Detect editable guides** to fit the stage input again. **Rows** lets
you drag points vertically and **Columns** lets you drag them horizontally.
Alt-click adds a point. Right-click removes a point. **Reset this axis** keeps
edits on the other axis. Both sets of guides are stored in the processing recipe.
Beyond the first and last control points,
the editor holds the endpoint values. The correction tapers to zero at the top and
bottom edges. Selecting a different method in the editor clears the manual guides.

If neither correction passes, Automatic compares two candidates and prefers the page model when it measures better on
projective convergence **or** on curvature; the text-line candidate keeps the page otherwise. The
built-in text-line method models vertical displacement only, so it wins on pure page waves. The
bundled UVDoc page model (`--dewarp uvdoc`) predicts a sampling grid for the whole page, which also
removes perspective and returns the page without its photographed background, so it wins on real
photographs. A user-adjusted wave model refines whichever candidate automatic selection keeps;
it no longer suppresses page-model inference or replaces the selected backend.
`--no-auto-dewarp-page-model` keeps automatic mode on text lines alone.

Both criteria come from `measure_dewarp_quality`, which is also the evidence the text-line
candidate optimizes, so candidate and selector are not independent. See
[the stage-order audit](geometry_stage_order_audit_2026-08-15.md) for the measured consequences.

Because UVDoc reframes the page, blank-background framing checks are relaxed; either reduced
curvature or reduced line convergence must prove that geometry improved. When neither the source
nor the result exposes at least three text lines there is nothing
to verify, so the page is left unchanged: photographs, near-blank scans and sparse pages are
protected from a forced warp, while a page that is unreadable until it is flattened is accepted
once rectification reveals its lines.

The model is bundled (MIT model, Apache-2.0 ONNX export; see `src/uniscan/models/README.md`) and
runs on the CPU through ONNX Runtime in roughly 150 ms per page. `UNISCAN_UVDOC_MODEL` points at a
different UVDoc ONNX file. Explicit `--dewarp paddleocr_uvdoc`, or automatic mode with
`--auto-dewarp-uvdoc`, instead uses the optional heavyweight PaddleOCR unwarping runtime and may
let it initialize or download its own model cache; UniScan does not bundle those weights.

## Content box and page layout

The physical page boundary and visible content are separate. `--page-layout a5|a4|letter` detects the
content box after cleanup, crops unused source margins, and fits it onto a standard output page.
`--page-margin-mm`, `--align-x`, and `--align-y` provide document-wide reproducible margins and
alignment. Book defaults to A5 and keeps marginal content. It adjusts fine detail
when fitting a very small or large scan to the sheet. Use `--page-layout none` to
keep the source size and bypass this final scaling step.

## DPI roles and allocation limits

Batch conversion separates input rasterization from output geometry:

- `--input-pdf-dpi` controls how input PDF pages are rasterized and therefore their captured detail
  and memory cost;
- `--output-pdf-dpi` controls A5/A4/Letter pixel dimensions and the physical DPI written during PDF
  export;
- the legacy `--pdf-dpi` supplies either role when its role-specific option is omitted.

Both DPI values default to 300 and must be at least 72. `--max-input-pixels` defaults to
150,000,000 pixels and is enforced separately for every raster image, TIFF frame, and rendered PDF
page. PDF allocation is checked using PDFium's rounded-up render dimensions; an oversized page
fails before rendering instead of being silently downsampled. A5/A4/Letter layout also refuses an
output canvas above 150,000,000 pixels before allocating it.

The batch JSON report uses schema version 6. It records `inputPdfDpi`, `outputPdfDpi`,
`pdfJpegQuality`, and `maxInputPixels`; `pdfDpi` remains as a compatibility alias for
`outputPdfDpi`. The report also records the requested orientation policy globally and the applied
angle, confidence, and reason for each page, plus the spread decision and confidence. Schema v6
also records `processingStageOrder`, `geometryResampleCount`, and any recipe migration reason per
page.

## Document cleanup and lighting evidence

The `document` cleanup profile preserves colour. Monochrome conversion is explicit through
`--mode grayscale`, while `--mode b/w` additionally binarizes. The cleanup stage exposes global
`fixed`/`otsu` thresholding and local `sauvola`/`wolf`
binarization. Sauvola and Wolf use local mean and standard deviation, so they tolerate smooth page
shadows better than one document-wide threshold. `--despeckle` removes only tiny connected
components that have no nearby ink; punctuation-like dots close to a text body are counted as
protected and retained.

`--lighting-diagnostics` is non-destructive. It records smooth-shadow fraction, anomalous clipped
highlight fraction, all clipped pixels, illumination range/unevenness, and warning codes. A glare
warning means detail may be absent in the source; illumination correction must not claim to recover
such clipped detail.

`--shadow auto|docshadow|classical` is the one lighting-correction stage and always runs after
geometry. Automatic mode uses DocShadow only when the page measurably needs correction, validates
the result, and falls back to the classical method. The legacy `--illumination-correction` option
is an alias for `--shadow classical`; it no longer enables a second cleanup correction. Per-page
diagnostics record requested/selected methods, applied/no-op state, before/after evidence, latency,
and rejection reason.

`--dewarp textline` is the built-in offline mode: it requires no optional model weights or
third-party inference runtime. It:

1. builds a local foreground mask;
2. connects characters into candidate text lines;
3. robustly fits line baselines and removes their linear component;
4. aggregates at least three agreeing curvature estimates;
5. smooths and bounds one automatic normalized vertical-displacement curve;
6. remaps the original pixels only when curvature exceeds a safe threshold.

When the page has too few usable lines or appears already straight, the operation is a no-op and
the reason is stored in the run report. This is intentional: forcing a warp on a photograph or a
nearly blank page is worse than leaving it unchanged.

`--dewarp paddleocr_uvdoc` uses the optional PaddleOCR `TextImageUnwarping` runtime as a separate
post-crop stage. It can handle deformation beyond the three manually editable regional curves used
by the offline method, but requires the heavyweight optional runtime and a model cache that PaddleOCR may
populate on first use. The PaddleOCR package and downloaded model artifacts must be assessed under
their own applicable terms; UniScan neither distributes those weights nor records a stable model
binary identity in a processing recipe.

The GUI offers **None**, **Automatic (validated)**, **Page model (UVDoc)**,
**Page model (DocScanner-L)**, and the explicit offline text-line method. DocScanner-L uses an
external opset-17 graph whose byte length and SHA-256 must match UniScan's manifest; set
`UNISCAN_DOCSCANNER_MODEL` to its location. It is the strongest exact ONNX candidate in the full
DIR300 run. The balanced real-camera gate is complete and retains bundled UVDoc as the automatic
neural default; DocScanner-L remains an explicit choice because its small visual gain did not
offset worse OCR/gate results and materially higher CPU latency. Workspace
Processing exposes
**Page perspective** and **Edit page waves** directly. The inline perspective editor shows
draggable corner handles beside a live rectified result. Changed corners are saved when navigating
with Prev/Next or leaving with Done; Reset and Auto Detect remain explicit replacement actions.
The inline wave editor shows the source and corrected result with independent **Top**, **Middle**,
and **Bottom** curves. Each curve has its own vertical anchor and editable points, so uneven
curvature can be traced in three page regions; clicking a line or any of its points activates it
without a separate selector. The remap interpolates smoothly between regions. Along each line,
shape-preserving cubic Hermite interpolation derives local slopes from 3-4 neighboring points and
continues its edge segments cubically, bounded to the normal displacement limit.
Normalized anchors and point values are saved with the page and immediately reprocessed at full
resolution when **Apply points** is
pressed. Corner, split-line,
and wave-curve drags display a circular cursor-centered magnifier from the full-resolution
source. Perspective and wave previews are also calculated from that source, then resized only for
the screen. **Adjust split** opens the same inline layout: drag the gutter line, choose **Preview
split** to inspect two processed pages in Compare, and choose **Create 2 pages** only after the
result is correct. For automatic
settings, **Apply preview to pages** commits the
full-resolution result, and export publishes that committed generation without replaying different
global settings.

## Geometry stage order and sampling

The controller order is `orientation → dewarp → deskew → lighting → cleanup → layout`. Dewarp is
therefore selected first and the small residual angle is estimated on the rectified page. Recipe
schema v4 migrates earlier recipes to this order and records
`migrated_legacy_deskew_before_dewarp_order` in the committed diagnostics.

Four-corner perspective, the accepted dewarp grid, the three user curves and deskew rotation are
represented as output-to-source maps. When more than one is active, the maps are composed and the
authoritative source pixels are sampled once. Per-stage candidate diagnostics and cache keys keep
their prior meaning; `geometryResampleCount` in the batch report exposes the final sampling count.
PaddleOCR remains an honest chained fallback because its adapter does not expose a sampling grid.

**Apply points** now keeps the committed page backend. For example, editing a UVDoc result records
`selected_method=uvdoc` and `uvdoc_with_user_adjustment`; the editor preview and Apply use the same
processing request. Model plus curves round-trip through recipe schema v4 and autosave.

The upstream placement alternative was measured on the four difficult tracked spreads after the
map-composition change, with both branches sampling authoritative pixels once. Raw-half-first
UVDoc reduced mean sharpness from 300.0 to 197.5, boundary detection fell from 8/8 to 4/8, mean
curvature rose from 0.515 to 1.578 and OCR confidence fell from 51.62 to 39.48. It was rejected; see
[`geometry_rectify_first_spike_2026-08-20.md`](geometry_rectify_first_spike_2026-08-20.md).

The remaining operator-control limitations are lighting strength/protected regions and headless
replay of all per-page manual corrections (G6 and G7 in the stage-order audit).

## Automation and quality policy

Once dewarping is enabled, its workflow is automatic-first. A user may adjust the model's control
points when confidence or the preview is unsatisfactory, but does not need to construct the model
from scratch. A new
automatic backend is accepted only when:

- its implementation is available in a public repository;
- its exact implementation/weights and licence metadata are recorded;
- it can produce reproducible outputs locally, in an isolated model environment, or through an
  explicitly configured service;
- it can fail without damaging the page and fall back to another backend;
- it can be compared on the same paired geometry corpus and quality report.

The same fail-safe rule applies to lighting. Auto shadow correction must improve unevenness while
retaining ink/contrast, and it is rejected if it introduces a large new glare or clipped-pixel
region. Explicit model/classical modes remain available when an operator intentionally wants a
different trade-off.

[PaddleOCR UVDoc](https://github.com/PaddlePaddle/PaddleOCR) is an integrated optional model
candidate and provides document unwarping in its upstream project. This does not make it the
default. DocScanner-L now has a production ONNX adapter; DvD, DocTr++, DocGeoNet and DocRes remain
external candidates until a winning implementation has a production adapter.
Licence affects only the permitted use and delivery mechanism, never its benchmark score. See the
[quality-first candidate review](model_evaluation.md) and [tournament contract](model_tournament.md).

## Diagnostics and examples

The schema-4 JSON run report records requested and selected methods, orientation decision, deskew
angle, whether dewarp was applied, supporting text lines, maximum displacement, curvature
and perspective evidence before/after, blank-border and edge-ink ratios, aspect change, dewarp
latency, lighting correction evidence, and any no-op or rejection reason.

Synthetic regression tests cover curved and straight pages. Real examples should be added before
tuning thresholds: camera photos near a book spine, rippled loose paper, roller-scanner waves, and
pages with few or no text lines behave differently. Difficult cases use automatic backend
selection and confidence-based fallback first, with persisted control points as the correction
layer when the selected model is close but not exact.

The generated `benchmarks/geometry_v1` corpus locks the automatic behavior for four right-angle
orientations, small-angle skew, curved/straight lines, sparse graphics, a synthetic photo, and a
blank page. `uniscan benchmark-geometry` compares accuracy and p95 latency with its committed
baseline.

That synthetic regression corpus protects current behavior; it does not select the best research
model. `uniscan benchmark-models` ranks model outputs against paired flat references and records
model/output identities, categories and licence metadata without using licence in the score.

OCR is explicitly out of scope. The existing geometry-based orientation handles automatic
0/90/270-degree candidates plus explicit 180-degree rotation; a future dedicated image-classifier
backend may improve ambiguous cases,
but it must not introduce text recognition or searchable-document assembly into this pipeline.

No ScanTailor GPL source was copied. The implementation uses an independent OpenCV/NumPy design;
ScanTailor served as a feature and workflow reference.
