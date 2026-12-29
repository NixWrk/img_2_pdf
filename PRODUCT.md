# UniScan

<!-- impeccable:product-schema 1 -->

## Platform

Cross-platform desktop (Python / Qt through PySide6), targeting Windows, Linux and macOS.
Application state and processing are independent of the UI framework. This platform is outside Impeccable's
web/iOS/Android platform vocabulary; web-only detector results do not validate this UI.

## Users

People preparing documents from photographs, existing scans, PDF files, or a camera
connected to their PC. The user explicitly requested a clear, attractive native tool
with automation and manual intervention on every page and processing stage.

## Product Purpose

Acquire pages, prepare readable document images, inspect and correct results, and export
images or raster PDF. Page selection and stage selection are independent.

## Operating Context

File, folder, clipboard and drag-and-drop import; live PC camera preview, individual
captures and timed bursts; mixed-source documents; recovered local sessions; per-page
geometry, lighting, cleanup and layout; document export.

## Capabilities and Constraints

- Existing local processing engine and durable per-page recipes must be preserved.
- Automatic processing must preserve manual corrections and never export stale drafts.
- Camera capabilities depend on the device and driver. Do not promise unsupported focus,
  exposure, tethering, quality scores or automatic capture triggers.
- OCR text, searchable PDF, real scanner-driver integration and model training are not
  delivered capabilities of this redesign.
- Recovery exists; explicit project Open/Save As remains a separate unimplemented feature.
- Qt recipe and pending split-position edits support session-only per-page Undo, including
  explicit discard. Up to 50 edits are retained. Source replacement and deletion cannot
  be undone. Saved drafts and original spread frames survive restart. Undo history is temporary.
- When a table and a spread are hard to distinguish, keep the page intact for review.
  Offer comparison and correction or explicit export with quality warnings.
  Never let that choice bypass a pending edit, recovery error or protected original.
- Failed camera publication retains captured frames in memory for retry or explicit discard.
  Clipboard import remains independent of retake. Pending frames cannot be redirected to a
  different page and closing requires an explicit discard decision; crash recovery is not provided.

## Product Principles

- The image and the user's task lead; controls explain their effect.
- Every page and every stage stays reachable during correction.
- Acquisition and correction belong to the same document.
- Pending work, errors and the scope of a change are visible.
- Never fabricate a quality score or claim that a result has been visually verified.

## Brand Commitment

The user approved Archive: warm paper-adjacent surfaces, forest primary actions,
quiet underlined stage navigation and compact native controls. Preserve system
typography and real untinted page imagery; DESIGN.md records the implemented tokens.

## Evidence on Hand

Current source and tests; docs/stage_workspace_implementation_plan.md;
docs/model_experiments_2026-10-03.md. docs/images/workspace-v1.png is historical,
not evidence of the redesigned interface. User-authorized redesign proceeds directly
to native code; demographic assumptions and a permanent workflow preference are not set.
