# UniScan implementation roadmap

This is the single source of truth for planned engineering work after version 0.1.0. Older plan
documents describe how the current baseline was reached; new work is tracked here.

## Product boundary

UniScan is a local, pre-OCR document preparation application for personal use:

```text
acquire/import -> find page -> orient -> deskew -> dewarp -> clean -> review -> PDF/images
```

Text recognition, searchable-PDF assembly, and cloud processing are not current product
requirements. Complete dependency/model licence inventory and Authenticode signing are release
gates rather than runtime features. Licence family is not a quality-selection criterion. A geometry
or orientation model may classify an image, but it must not recognize
or store text. Manual control points remain available as a correction layer over automatic
dewarping.

Every processing stage must:

- work locally and preserve the source page;
- expose a deterministic `none`/disabled path;
- fail safely by keeping the previous valid image;
- report the selected method, confidence/reason, latency, and fallback;
- produce the same full-resolution result from GUI and CLI settings;
- have synthetic regression coverage before becoming the default.

Code and model weights under any licence family may be evaluated. Their exact terms, provenance and
content identity must be recorded; the selected delivery path must then satisfy those terms. Current
ScanTailor-derived behavior remains an independent OpenCV/NumPy implementation.

## Current baseline

The repository already has camera/image/streamed-PDF input, bounded decoding, OpenCV page
detection, an optional BYOM Office Lens adapter, perspective correction, orientation, selectable
deskew, validated text-line dewarp, optional PaddleOCR UVDoc, content boxes, A4/Letter layout,
cleanup and lighting diagnostics, persisted dewarp points and applied recipes, split-page support,
single-writer session recovery, atomic cross-process PDF/image/report publication, structured CLI
reports, CI, a portable Windows build, and deterministic crop/geometry benchmarks.

## Execution status

- [x] Phase 1 — automatic geometry and its regression corpus.
- [x] Phase 2 — core content boxes, page layout, cleanup, and diagnostics.
- [x] Phase 3 — controller, cache, applied recipes and bounded page workers.
- [ ] Phase 4 — exception-focused review GUI.
- [ ] Phase 5 — streamed GUI PDF import is complete; large-job/UI virtualization work remains.
- [ ] Phase 6 — schema migration, fingerprint validation, and single-writer locking are complete;
  portable projects, page history and PDF profiles are available. Retention and naming templates remain.
- [ ] Phase 7 — real-document validation and personal release.
- [ ] Phase 8 — geometry stage order, single-resample geometry, and operator control over model
  decisions.

## Phase 1 — automatic geometry

Goal: make the geometry path automatic and measurable before adding more cleanup controls.

1. Add independent 0/90/180/270 orientation correction without OCR.
   - Start with a dependency-free layout classifier with conservative confidence and no-op.
   - Keep manual 90-degree rotation and EXIF orientation handling.
   - Leave an adapter boundary for an optional licensed image-orientation model.
2. Add `dewarp=auto`.
   - Estimate the offline text-line model first.
   - Validate the candidate against the unmodified page.
   - Initialize UVDoc only when explicitly installed/enabled; its upstream runtime may populate
     the selected model cache on first use.
   - Reject a candidate that worsens geometry or creates excessive blank/clipped borders.
3. Record geometry evidence per page:
   - orientation angle/confidence/reason;
   - skew method/angle/confidence;
   - dewarp requested/selected method and fallback reason;
   - curvature before/after, blank-border change, output-size/aspect change, and latency.
4. Add a versioned synthetic geometry corpus containing upright, sideways, upside-down, skewed,
   curved, straight, sparse, photo, and failure cases.

Exit criteria: automatic mode improves the curved/rotated corpus, leaves straight and ambiguous
pages unchanged, never depends on OCR, and produces deterministic diagnostics in GUI and CLI.

Planned commits:

1. `feat: add conservative non-OCR page orientation`
2. `feat: select and validate automatic dewarp backends`
3. `test: add geometry quality benchmark corpus`

## Phase 2 — ScanTailor-style document output

Goal: improve the document itself after geometry is correct.

1. Detect a content box independently from the physical page box.
2. Add document-wide page layout:
   - target page size or keep original;
   - consistent margins;
   - horizontal/vertical alignment;
   - optional guide values shared by selected pages.
3. Add comparable cleanup algorithms:
   - Otsu global threshold;
   - Sauvola and Wolf adaptive threshold;
   - grayscale/color preservation;
   - conservative despeckle with strength levels;
   - shadow normalization and glare-area detection as separate operations.

Implementation status: content boxes, A4/Letter layout, margins/alignment,
Otsu/Sauvola/Wolf, conservative isolated-speck removal, and non-destructive
shadow/glare/clipped-pixel diagnostics are implemented in core, batch report, CLI, and GUI.

Resolution and file size are controlled separately. The optional [Auto layout](command_reference.md#the-two-pdf-dpi-roles)
enlarges small full frames up to 2× and leaves larger images at their processed resolution.
Fixed paper sizes still fit the content to the selected sheet. For larger PNGs, the exporter
compares two lossless encodings and uses the smaller for finished pages and lossless PDFs.
JPEG is opt-in. Regression checks cover edge marks, binary lines, large unchanged frames,
the original session files and the decoded PDF pixels.

4. Add picture/fill protection masks only if real examples show that automatic cleanup damages
   photographs, stamps, diagrams, or handwriting. Do not add OCR-driven zones.
5. Extend preview comparison so each cleanup method can be evaluated at 100% scale.

Exit criteria: mixed page sizes can be exported with consistent layout; binarization and
despeckle improve the cleanup corpus without removing protected details.

Planned commits:

1. `feat: add content boxes and consistent page layout`
2. `feat: add adaptive document binarization`
3. `feat: add measured despeckle and lighting diagnostics`

## Phase 3 — one processing controller

Goal: remove processing-policy duplication and make previews trustworthy.

Implementation status: the shared request/result controller, canonical stage ordering, bounded
dependency-aware disk cache, and versioned per-page applied recipe/diagnostics are implemented for
batch CLI and GUI preview/apply. GUI export preserves the exact committed pixels and verifies their
fingerprint after session restore. The GUI controller overlaps two independent pages when
estimated scratch space allows it. Book layout waits for the full group.

1. [x] Introduce a GUI-independent page-processing request/result model.
2. [x] Route GUI preview/apply and headless conversion through the same ordered stages and diagnostics
   schema; GUI export publishes each page's immutable last-applied generation.
3. [x] Persist the applied processing recipe/evidence plus manual boundary and dewarp metadata.
4. [x] Add stage fingerprints and a bounded disk cache. Editing a late cleanup stage must not rerun
   page detection or dewarp; changing page geometry must invalidate downstream stages.
5. [x] Add bounded worker-pool processing with deterministic output order and cancellation.

Exit criteria: identical inputs/settings produce equivalent pixels in full preview, Apply, and
CLI; GUI export preserves the applied pixels across restart; repeated previews reuse valid stages;
cancellation leaves no partial published output.

Planned commits:

1. `refactor: unify page processing requests and diagnostics`
2. `feat: add dependency-aware stage cache`
3. `perf: process independent pages with bounded workers`

## Phase 4 — fast review GUI

Goal: optimize the common workflow instead of exposing the pipeline as a wall of controls.

1. Add one primary `Auto optimize` action using the automatic geometry and cleanup policy.
2. Turn thumbnails into page cards with compact issue badges: boundary fallback, uncertain
   orientation, unusual skew, dewarp rejected/low confidence, clipping, blank page, and slow page.
3. Add filters for `All`, `Needs review`, and issue type, plus apply-to-selected/document actions.
4. Keep the main workspace focused on page list, large preview, processing mode, and export.
   Move rare tuning into a page inspector without removing manual corners or dewarp points.
5. Add keyboard navigation, before/after hold-to-compare, zoom/pan preservation, undo/redo, and
   clear progress/cancellation states.
6. Add controller tests and a short Windows interaction checklist; widget smoke tests cover only
   rendering and wiring.

Exit criteria: a normal document can be imported, auto-optimized, reviewed by exception, and
exported without opening advanced controls.

Planned commits:

1. `feat: add auto optimize and page quality flags`
2. `feat: add review filters and batch page actions`
3. `refactor: simplify the document workspace inspector`

## Phase 5 — acquisition and performance

Goal: keep large jobs and cameras responsive.

1. [x] Stream GUI PDF import through the same page iterator used by CLI and stage pages on disk.
2. Add 100/500-page memory and cancellation regression tests.
3. Virtualize thumbnail decode/rendering and prefetch only nearby pages.
4. Measure stage timings and optimize only demonstrated bottlenecks.
5. Negotiate camera resolution, frame rate, focus, and exposure capabilities and surface readable
   diagnostics; keep unsupported controls hidden.

Exit criteria: memory is bounded for a 500-page job, the interface remains responsive, and camera
failures identify the unavailable capability rather than an opaque backend property.

## Phase 6 — session lifecycle and reliability

Goal: make long personal projects recoverable and predictable.

1. Add explicit New/Open/Save As/Discard recovery actions.
2. [x] Version manifest migrations, quarantine corrupt pages, validate committed-image
   fingerprints, and prevent multiple GUI writers from sharing one autosave state.
3. Add visible bounded retention for abandoned session directories and stage caches.
4. Test recovery across released manifest versions and failure during every processing stage.
5. Add output naming templates and reusable export presets.

Exit criteria: interrupted work is recoverable, storage cannot grow silently without a bound, and
old sessions either migrate or fail with an actionable message.

## Phase 7 — validation and personal release

Goal: prove the result works on the user's actual documents and Windows machine.

1. Add consented real examples for books, loose paper waves, roller waves, receipts, handwriting,
   diagrams, photographs, sparse pages, and difficult lighting. Keep them private if redistribution
   rights are unavailable; retain the synthetic corpus in CI.
2. Track per-category geometry/cleanup quality, latency, fallback, clipping, and peak memory.
3. Run the manual camera/import/review/export checklist on a clean Windows 11 machine.
4. Verify the portable ZIP, optional-model exclusion/BYOM diagnostics, session recovery, and
   uninstall/removal path.
5. Document known failure modes and which manual correction is appropriate.

Exit criteria: the portable build completes the real personal workflow and benchmark regressions
are visible before a release is accepted.

## Phase 8 — geometry stage order and operator control

Goal: stop losing more image quality to the geometry chain than the geometry models recover, and
make every automatic geometry decision correctable rather than replaceable.

Findings, measurements and per-item acceptance criteria are in
[the stage-order audit](geometry_stage_order_audit_2026-08-15.md). Summary:

1. Apply page geometry with a single interpolation of the authoritative pixels: compose the
   boundary homography, manual corner crop, deskew rotation and dewarp grid into one backward map.
2. Reorder the controller to `orientation → dewarp → deskew → lighting → cleanup → layout`, with a
   recipe schema bump and migration.
3. Make an edited wave curve refine the committed dewarp method instead of replacing it, and make
   the editor preview run the same chain as Apply.
4. Decide with measurements whether the page model belongs before the boundary crop, splitting the
   spread on the raw frame first.
5. Reject perspective regressions symmetrically with curvature regressions.
6. Add operator control to the lighting stage, including protection for the binding shadow band.
7. Let batch conversion replay per-page manual recipes.

Exit criteria: a page with crop, deskew and dewarp all active is interpolated once; a manual curve
keeps the selected page model; a GUI session with manual corrections reproduces byte-equivalent
pages through the CLI.

Planned commits:

1. `perf: apply page geometry in a single resampling pass`
2. `fix: rectify pages before removing residual skew`
3. `feat: refine model dewarp with operator curves`

## Camera validation for the 0.3.3 test build

The six changes below are in the local Windows test build. Keep the listed
cases for release testing. The checks are deliberately conservative on
sideways tables, low-resolution photographs and spreads without a safe seam.

The [additional camera cases](real_spreads.md#additional-camera-cases) produced 14 outputs.
Five ran a dewarp transform. Thirteen raised review flags. The only unflagged output was sideways.
Those are the 0.3.2 baseline decisions. Inspect the exported images as well as the counts.

1. **Stop silent rotation and unsafe crops.** Compare the source axes with the rectified
   quadrilateral before accepting a crop. Reproduce the sideways output on Holy Bible.JPG
   with boundary detection alone. Require upright columns or an intact, flagged original.
   Include EXIF 6 controls and deliberately rotated inputs. Check the first and last columns,
   page numbers, faint pencil and coloured details in the exported file.
2. **Separate page evidence from background edges.** On the library photo, reject the
   10.513° correction inferred from the scene. Require consistent text or ruling directions
   inside the paper. Keep the Brockhaus spread upright and flag the sideways thesis table
   if reading direction remains ambiguous. Avoid cutting columns across the gutter.
3. **Validate each leaf independently.** Trace the gutter with uncertainty bounds,
   estimate curvature on both sides and check held-out baselines, illustrations and marginalia.
   Apply corrections only when they improve alignment without folding, clipping or washing
   out content. Fall back to the intact spread when a safe seam is unavailable.
4. **Preserve marks.** Check weak pencil against light paper and coloured strokes
   at similar luminance. Compare automatic lighting and cleanup on registered
   pixels. Back off when strokes disappear. Keep all edges on uncertain geometry.
5. **Make warnings actionable.** Distinguish risky transformations from background clutter.
   Focus the comparison on the suspect area and offer the original, manual adjustment or
   explicit export. Track missed failures and nuisance alerts separately on held-out photos.
6. **Reduce batch costs.** Use bounded lighting buffers, exact contrast histograms
   and a size-limited temporary raw store before book layout. Compare peak memory,
   whole-job time and p95. Require image parity for caching changes and recheck all protected
   features in the original 21-page book, the first nine photos and the additional cases.

## Deferred unless the product scope changes

- OCR, searchable PDF, language packs, and text-based orientation.
- Cloud APIs and hosted processing.
- A public installer, store distribution, SBOM, vulnerability attestations, and reproducible
  release provenance. The existing dependency/model licence inventory remains mandatory for every
  portable build. Authenticode is optional for a local personal artifact, but mandatory
  before publishing a Windows executable or portable ZIP.
- ScanTailor project import/export compatibility.
- Manual mesh construction; editable automatic-model control points remain supported.

These items can be reconsidered if UniScan becomes a distributed product or another user needs
the artifacts. They must not block local personal-use processing or unsigned local builds; the
draft public-release workflow must remain unpublished until its distribution gates pass.
