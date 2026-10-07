# UniScan native desktop redesign — 2026-10-05

> The Tk implementation described below is the initial iteration. Subsequent user
> steering selected a solution independent of the operating system. Qt/PySide6 is
> now the default frontend; current architecture and verification scope are in
> [the Qt migration record](qt_migration_2026-10-05.md). Pending framework-choice
> statements below are historical, not the current implementation decision.

## Status and authority

This document is the implementation and verification brief for a full redesign of
the existing Windows Python/CustomTkinter application. The user has authorized
direct implementation and preservation of the stage workflow. No further approval
interview is required. This documentation pass writes only root DESIGN.md and this
new document; it does not alter PRODUCT.md, source, tests or skill configuration.

[PRODUCT.md](../PRODUCT.md) is the product authority.
[DESIGN.md](../DESIGN.md) is the visual contract and exact token authority. This
document specifies composition, scenarios, behavior invariants and handoff. A
requirement below describes intended behavior; the source baseline and gaps
identify what has actually been observed. **Redesign runtime, regression and visual
verification are pending until the main executor reports actual results.**

The source-inspected iteration uses CustomTkinter/Tk with the existing processing
engine, page storage, recovery and recipes. Native describes its Windows desktop
interaction model; CustomTkinter is not WinUI and does not automatically provide
WinUI accessibility, materials or control behavior. This Tk iteration is not the
definitive architecture or a completed usability resolution.

### Architectural dependency limit — latest user steering

The user's latest feedback is: «лучше, но пока основная проблема в использовании
и привязке к customtkinter». Main now treats separation of UI and application logic
as critical. The next choice is pending between PySide6/Qt, first decoupling the
existing Tk application, and WinUI. This document does not select an option, guess
a Qt implementation or claim a migration has been implemented.

The new presentation modules improve organization but still call app methods and
share Tk variables. app.py combines device lifecycle, selection, worker orchestration,
recipe publication, editing and export with UI code; StageWorkspaceMixin directly
uses Tk scheduling and variables for draft/commit behavior. Moving builders into
mixins is not evidence that application logic is independent of the toolkit.

Future architectural work must preserve real page IDs, source/revision checks,
stage-scoped recipes, cancellation, publication/export guards and local recovery.
The separation boundary and executor plan depend on the pending choice and remain
unverified. Source-observed features below remain real capabilities of the current
iteration. Screen dimensions and CTk styling are provisional implementation details;
the document/stage/task contract must be reevaluated through the chosen native
framework. This two-file delivery neither starts a migration nor settles that choice.

## Evidence and skill boundary

Read for this pass:

- `src/uniscan/ui/app.py`: shell, camera acquisition, imports, previews, editor
  navigation, page actions, workers, staged publication and export guards.
- `src/uniscan/ui/stage_workspace.py`: stage controls, drafts keyed by entry ID,
  debounce/version checks, draft persistence, stage copying and split recovery.
- `src/uniscan/ui/stage_workflow.py`: canonical nine-stage order, request overrides,
  input/output cutoffs and diagnostic status rules.
- `src/uniscan/ui/design_system.py`: implemented paired color tokens, warning/error
  roles and Segoe UI font helper.
- `src/uniscan/ui/workspace_presentation.py`: integrated shell, acquisition empty
  state, Custom settings predicate and visible row/ID mapping.
- `src/uniscan/ui/capture_workspace.py`: integrated CaptureWorkspaceMixin with left
  preview, fixed 300px right host, burst controls, completion summary and disclosure.
- `src/uniscan/io/camera_service.py`: background stream, press-time first frame,
  fresh later frames, device modes, actual resolution and cancellation.
- `src/uniscan/ui/import_sources.py`, `src/uniscan/io/loaders.py`, and session
  `capture_session.py` / `autosave.py`: source adapters, raster limits, natural folder
  order, page identity, recovery warnings and single-process session ownership.
- `tests/test_stage_workspace.py`, `tests/test_stage_workflow.py`,
  `tests/test_camera_service.py`, and `tests/test_ui_app_smoke.py`: inspected test
  names/contracts, not executed results for the redesign.
- `docs/stage_workspace_implementation_plan.md`: prior delivery and actual named
  executor assignments. Its earlier test record is historical.

Applied the newly installed local Impeccable SKILL.md with `reference/operate.md`,
`reference/document.md`, `reference/craft-floor.md` and direction guidance in
`reference/new-work.md`; applied make-interfaces-feel-better SKILL.md. Main already
ran Impeccable context and created PRODUCT.md from explicit user/repository truth;
this pass does not repeat context or init.

Operate's familiarity, hierarchy, consistency and meaningful states fit the task.
The craft floor contributes readable contrast, working empty/error states and
coverage. The polish skill contributes optical alignment, stable counts, sensible
hit areas, coherent surfaces and restrained motion. Translate those principles
through CTk/Tk; do not install a second styling framework or copy CSS/React code.

The installed design-taste-frontend/Taste v2 scope explicitly excludes dashboards,
data tables and multi-step product UI. This is an excluded product surface. Its
marketing layouts, display typography, density/motion dials and web directives
are not applied. System Segoe UI, familiar controls, flat surfaces and a restrained
accent are user-pinned choices. Generic bans on system display faces, demands for
an authored entrance or colored shell, web detector findings and web viewport
recipes cannot override those choices. Stage sequence numbers are meaningful;
decorative section numbering is unnecessary.

The document reference's token-bearing canonical eight-section format is used for
DESIGN.md. The explicit two-file boundary excludes `.impeccable/design.json`,
generated comps, server payloads and other auxiliary artifacts. This is deliberate
scope handling, not a claim that a sidecar was generated or a rendered UI approved.

## Direction seed outcome

Executed once, after confirming PRODUCT.md exists, from the repository root:

```powershell
& 'C:\Users\ПАВЛУША\.codex\skills\impeccable\scripts\impeccable.cmd' concept-seed --scope direction --mode operate
```

Outcome: exit code 0; seed key `7c7d7f2e`; catalog revision/pool `c3b204a1eed6`;
assigned grounded-candidate index 5; six challengers returned. No reroll, selection
telemetry ping or decision server was run. The seed did not choose colors, fonts
or a user preference. The explicit brief already fixes the direction, so its
assignment is acknowledged as exploration metadata rather than presented as a new
decision the user must approve. No pre-ranked seven-candidate list is claimed.

Assess the challengers as translations into this product, on audience identification
and product clarity, before considering any contribution. These are design
judgments, not results of user research. No challenger images were inspected;
evaluation uses the printed system grammars only.

| Challenger | Fused product proposal | Audience identification | Product clarity | Verdict | Discipline carried into the pinned direction |
|---|---|---|---|---|---|
| Concourse split-flap board | Pages in fixed columns with changing stage states | A travel-board metaphor distracts from document correction | Cascades and time ranking compete with user page order | Declined | Stable status/count positions; no animated flips or chronological reordering |
| Centre-rail reference setting | Stage explanations keyed to page annotations | Editorial apparatus is less familiar than a native inspector | Small two-column text and a central key rail reduce image space | Declined | Keep each explanation adjacent to its setting; preserve consistent alignment |
| Yellow airport wayfinding | Emphasize the next correction decision and destination | Recognizable directional guidance, but an airport shell is unrelated | Monumental numbers and route-only navigation hide arbitrary stage access | Declined | Name the next useful action while every stage remains reachable |
| Japanese high-density site | Expose many processing modules at once | Tiny type and a web mosaic conflict with the stated quiet desktop use | Full visibility increases competition and conceals priority | Declined | Preserve advanced capability behind disclosure rather than deleting it |
| Boarding pass / gate board | Stable page entities with persistent change indicators | Travel segments and departure ranking add an unrelated reading model | Persistent identity helps distinguish changed and pending pages | Competitive on clarity only | Durable row identity and explicit pending text; no flashes, scannable texture or reranking |
| Vertical video feed | One image dominates with a right action rail | Video glyphs, feed gestures and engagement counts do not fit document work | Canvas prominence helps inspection; snap paging removes overview | Competitive on clarity only | Give the image remaining space; retain the page rail and stage bar |

The resulting direction is the clear document workspace. Its first screen has
plain acquisition actions and a useful empty state. Its signature is comparing a
stage's input/output while moving through the same document. Its cross-surface
reach covers capture, editing, export and recovery through the same tokens and
state vocabulary. Its honest risk is visual familiarity: distinction must come
from the quality of document work and reliable feedback, not theatrical aesthetics.
No direction workshop action is needed from main. Main must resolve the newly
raised architecture/framework choice and report actual verification before calling
the redesign definitive or completed. The seed does not settle that choice.

## Information architecture and composition

Implementation now exists in `design_system.py`, `workspace_presentation.py` and
`capture_workspace.py`, with app.py integrating WorkspacePresentationMixin,
CaptureWorkspaceMixin and StageWorkspaceMixin. This is source-inspected integration;
main is running isolated native tests and no outcome has yet been supplied to this
document. No detector is run for Tk.

The application has two primary views of one active document: **Camera** and
**Workspace**. Import actions remain accessible without entering a configuration
screen. Export is a document command. Settings and diagnostics are supporting
actions. Keep native title-bar resizing, file/folder dialogs and menus.

| Surface | Working area | Supporting area | Persistent context |
|---|---|---|---|
| Camera | Large left live-image canvas | Right inspector, 300 logical px | Camera state, device, granted resolution, capture action and document page count |
| Workspace | Flexible central document canvas | Left page rail, 230 logical px; right stage inspector, 270 logical px | Page selection, nine horizontal stages, preview mode, scope and save/job state |
| Inline geometry | Central editing/comparison area, allowed to occupy inspector space | Editing controls with Done/Cancel | Left page rail and upper stage bar remain available |
| Export | Focused native options dialog | Format, destination, explicit scope/count and applicable DPI | Stable document order and committed-generation guard |

These widths and the 40px control height are supplied targets, before DPI scaling.
The inspected implementation uses a 240px page rail, a 280px minimum right grid
column containing a 270px scrolling inspector, and the 300px camera host. Its
toolbar/stage buttons have 40px height, while capture utility controls are 32px,
burst is 38px and shutter is 42px. The theme/cancel/filter controls are also smaller.
Record these differences honestly; main must resolve or document any deliberate
native fit/hit-area adjustments rather than mark exact target compliance as passed.
Use the DESIGN.md spacing scale: 4/8/12/16/24 logical px. Give spare width to the
canvas. Main must verify the actual minimum window size, 1280 by 800 baseline,
larger desktop sizes, 125–200% Windows scaling and both themes. The observed
pre-redesign minimum is 1024 by 680; retain it only if navigation and actions fit.
Scroll long inspectors. If nine labels cannot fit, use accessible horizontal
overflow or raise the documented supported minimum; never silently remove stages
or reduce text below the committed readable body size.

The empty workspace offers Add files, Add folder and Open camera directly in the
working area. Secondary help explains clipboard and drag/drop. An empty filter
result offers All pages and shows the real document count. A closed or lost camera
uses a descriptive placeholder and supported reconnect/find-device actions.
Do not show simulated camera imagery or a document quality meter.

## Page identity, filtering and scope

Page selection and active stage are independent. Selecting a different page retains
the stage and loads that page's recipe; selecting a stage retains the page.
Geometry exit retains its established valid-save/Cancel semantics before navigation.
No editor or preview result may appear for a different page because a worker ended
late.

The page rail has **All pages**, **Needs review**, and **Custom settings** filters.
Filtering is a presentation operation, not document reordering or processing scope.
Each visible row maps to a stable `CaptureEntry.entry_id`. Build an explicit
visible-row-to-ID mapping and resolve session indices from IDs at action time.
Never index `session.entries` directly with a filtered Listbox row.

Apply the mapping to selection, single-page access, recipe synchronization,
preview launch, keyboard actions, context menus, deletion, rotation, move/drop
targets, replacement, retake, copying, export selection and editor navigation.
Rebuild the mapping after import, split, delete, replace, recovery and reorder;
restore selection by ID. Async work also checks page revision and draft generation.

| Filter | Evidence rule | Limit |
|---|---|---|
| All pages | Every active session entry in document order | Quarantined recovery records are not silently included as usable pages |
| Needs review | Existing review flag/reasons and crop-review predicate; include pending/error pages with a clear reason if the implementation elects to combine them | Do not call a source trustworthy because an algorithm was enabled; predicate and displayed reason must agree |
| Custom settings | Current committed recipe has perspective points, manual deskew method, a dewarp model or a protected lighting region | The predicate identifies particular explicit settings, not who made them or every possible customized parameter |

The implemented Needs review predicate combines `needs_review`, crop-review state
and stage errors; it does not independently include every pending job. The helper
`page_has_manual_edits` retains its internal name, but its docstring and visible
Custom settings label deliberately avoid an actor claim. Automatic accepted corners
can also match this filter. A merely pending custom draft without a committed recipe
does not qualify. The filter is not a review-completion or quality assessment.

Prefer a deterministic native policy: changing filters retains selections that
remain visible and drops hidden selections from action/export targets, reporting
the new selected count. If an inline edit prevents navigation, keep the existing
selection/filter until it is resolved. Ctrl+A in the rail selects visible pages.
Keep order-sensitive drag/reorder on All pages until movement relative to hidden
pages has a defined and tested meaning. Filters never silently switch scope to All.

Stage actions expose **Current page**, **Selected pages (n)** or **All pages (n)**.
Current requires one active page; Selected requires a nonempty explicit selection;
All includes the document independent of filter. The initial scope is Current.
Changing scope must not automatically perform an operation. Show the target count
and action before bulk application. This is an action affordance, not an additional
approval interview. Geometry coordinates and split positions remain page-specific;
boundary, spread and result cannot be copied as ordinary stage settings.

The current redesign says "Changes affect the current page" and has Copy to all
pages / Copy to selected pages under More options. This represents current edits
and separate copy actions rather than a complete three-way scope selector. Main owns
the integration or explicit reconciliation of the requested scope contract with
existing single-page traces and bulk actions.
Do not imply moving a slider already edits every selected page if only its current
page trace handler does so.

## Stage workflow contract

Keep the canonical order from `stage_workflow.STAGES`. Navigation is not a wizard;
users can inspect any stage at any time. Labels can be plain-language aliases while
the keys remain stable for recipes and request routing.

| Stage key / UI label | Inspect and correct | Behavior that must survive |
|---|---|---|
| `boundary` / Boundaries | Detect or refine four page corners; Keep full source | Proposed crop is distinct from applied crop; coordinates use the correct source |
| `spread` / Spread | Adjust a page-specific split line and inspect two halves | Create 2 pages is explicit; pending split follows entry ID/revision and recovery |
| `orientation` / Orientation | Conservative auto-orientation and existing rotation actions | Uncertain proposals do not earn a success state; unrelated settings survive |
| `dewarp` / Page waves | Automatic validated correction, method choice and manual curve refinement | Source/model coordinate context is retained; foldovers fail before publication |
| `deskew` / Deskew | Automatic method or manual angle in degrees | Preview uses selected-stage input; manual angle is not double-applied |
| `lighting` / Lighting | Method, strength, preset/drawn protected rectangle and analysis | Region is normalized in lighting-input coordinates; recipe/recovery support retained |
| `cleanup` / Cleanup | Output style and preset, contrast, brightness, denoise, binarization and despeckle | Mutable preprocessing is copied safely; diagnostic detail does not equal a whole-stage guarantee |
| `layout` / Layout | Source/A4/Letter, margins, DPI and horizontal/vertical placement | Physical-size/DPI contract remains consistent with export |
| `result` / Result | Complete pipeline, automation, source replacement or camera retake | Automation preserves committed manual settings; output is a committed full-resolution generation |

Every inspector shows the meaningful controls first. Advanced settings start closed
and retain backend/model diagnostics, threshold parameters, custom camera mode and
other technical options that already exist. Essential actions, scope, status,
retry/discard and opt-out of automatic new-page processing remain discoverable.

Original/Processed/Compare mean the active stage's input/output; at Result they
refer to the complete result contract. `stage_preview_requests` disables downstream
stages; callers still choose the right source for baked crop/split/dewarp pixels.
Changing a preview request cannot undo an already transformed source.
Fast preview is approximate and cannot substitute for full-resolution publication.

An override copies only the chosen stage's request fields onto each target's own
baseline. Reset stage to automatic and Turn stage off remain scoped. Reprocessing
must preserve unrelated manual corrections. A split is structural: it creates page
entries and invalidates obsolete previews/positions, rather than toggling a filter.

## Scenario map

| Scenario | Entry and user path | Visible state and outcome | Source support / boundary |
|---|---|---|---|
| Empty document | Add files, Add folder or Open camera | Explain first action; no page editing/export until pages exist | New presentation over existing acquisition actions |
| One image / multiple images | Add files, native multiselect, import options only when needed | Filename/page progress; results append to document and open Workspace | Existing image pipeline; retain JPEG/PNG/TIFF/WebP/BMP support and input limits |
| Folder | Add folder, natural filename order | Actual supported inputs and resulting page count | Existing folder loader is nonrecursive; do not imply subtree import |
| PDF / multipage TIFF | Import with explicit PDF render DPI and optional spread mode | Page-level progress and source names | PDF is rasterized; export does not preserve original PDF text/vector objects |
| Drag/drop files and folders | Drop onto the enabled native targets | Same ingestion and errors as Add files | Tk brace-aware paths and path deduplication; DnD depends on available integration |
| Clipboard image / file paths | Paste using existing import path | Confirm page count or explain unsupported clipboard content | ImageGrab/adapter behavior; no arbitrary URL/text import promise |
| Camera setup | Open Camera, choose/find device, choose/probe mode | Opening, live, no-frame, lost/reconfiguring states; actual resolution/FPS when measured | OpenCV backend fallback, device names with index fallback; no focus/exposure/tether controls promised |
| Single camera capture | Capture page / existing shortcut | Capture and processing phases, published page count; remain in Camera for next shot | First frame can be pinned at press time; detection/staging use a worker |
| Timed burst | Choose 1–20 shots and nonnegative delay, Capture burst | Shot i/n, then processing; Cancel available; prevent conflicting camera changes | First live frame is pinned; later frames are fresh; current batch publishes on success, not shot-by-shot |
| Burst cancellation / device loss | Cancel, close, unplug or lost-stream error | Explain failure/cancellation and unchanged committed page count | Existing temporary batch cleanup discards uncommitted shots; partial-shot retention is not implemented |
| Mixed-source document | Append file/PDF/folder/paste/camera pages | One ordered document with per-page recipe and independent source details | Existing shared CaptureSession; no source-specific workspace silos |
| Review automatic output | Needs review, choose page and stage, Compare | Reasons and pending/error states are explicit; no fabricated quality score | Conservative crop gate and existing diagnostics; accuracy is not improved by UI styling |
| Manual corners / waves / lighting | Open inline editor, adjust, Done or navigate; Cancel to discard | Page/stage access stays reachable; invalid geometry explains correction needed | Existing editor exit/validation and protected-region support |
| Spread correction | Preview split, refine line, Create 2 pages | Two outputs are visible before structural mutation | Split draft persists by identity/revision; no automatic duplication on navigation |
| Fast consecutive edits | Move control, change page/stage while a job runs | Draft persistence and pending processing distinguish from committed result | Debounced drafts, generations, revisions and stale-worker rejection |
| Bulk correction | Explicit Current/Selected/All scope, copy chosen stage | Stage name and target count; unrelated settings retained per page | Existing stage-scoped helper/bulk action; new scope UI requires integration |
| Page organization | Select, rotate, move, drag, delete | Maintain selection by ID and document order | Existing actions; filtered reorder must obey the policy above; no general undo history promised |
| Replace source / retake | Exactly one page, file replacement or camera retake | Keep document position/ID; explain new source and required recomputation | Existing actions; invalidate old coordinate-dependent drafts and previews |
| Export raster PDF | Export PDF/options, All or Selected, destination and DPI | Pending/error guard, true staging/writing completion, final path | Existing committed snapshot export; A4/Letter DPI mismatch blocks until corrected; no searchable PDF |
| Export images | Export options, supported format/destination and scope | Ordered committed images and actual file count | Existing exporter; retain its cancellation/output guarantees rather than inventing a new transaction model |
| Recover session | Relaunch after normal close/crash | Restored page count, warning details and resuming valid drafts | Manifest/page-store recovery and source-identity checks; malformed drafts may be skipped |
| Recovery conflict / damaged assets | Existing session lock or restore warnings | Explain another process owns the session or which pages could not be used | Do not silently treat quarantined/missing pages as successfully exported |
| Shutdown with pending work | Close after valid editor exit | Persist recoverable drafts, cancel workers/camera, bounded close feedback | Existing close path; no "all results saved" claim while processing remains unfinished |

## Save, status and recovery vocabulary

Treat these as different facts: draft persisted, job queued/running, preview ready,
full-resolution result committed, session manifest persisted and export completed.
One generic Saved badge cannot represent all six.

| State | Appropriate message | Supported action |
|---|---|---|
| No committed processing | Source ready; choose a stage or automatic processing | Inspect/process |
| Draft write succeeded; calculation queued | Draft saved; result pending | Continue safe navigation; wait or discard |
| Worker running | Recalculating full-resolution result | Cancel if supported; preserve stable prior result |
| Matching result and persistence complete | Result saved | Export if no other document draft/error blocks it |
| Validation / processing / write failed | Changes need attention, with actual cause | Retry or Discard pending changes |
| Approximate preview | Fast preview (approximate) | Wait for committed full-resolution output |
| Recovered with warnings | Restored n pages; recovery warnings available | Inspect details and affected pages |

`stage_workflow` uses not needed, applied, rejected, edited, off, pending and error.
Error takes precedence over pending; pending supersedes old diagnostics. A rejected
candidate means the safety gate did not accept it, not that the source was reviewed
and approved. Manual edit status requires edit evidence. The baseline workspace
can mark all stage badges pending/error for a page-level job; do not mislabel that
as a diagnosed failure of every individual algorithm.

The existing `_entries_for_export` blocks export if **any** stage draft or error
exists in the document, including when Selected pages is chosen. Retain and explain
this conservative guard unless main deliberately implements and verifies a narrower
policy. Do not weaken it merely to make Export look available.

Recovery is local session recovery, not an explicit project Open/Save As feature.
Recovered drafts require matching entry/source identity; split positions also
require matching revision. Invalid draft payloads are skipped in the baseline, so
the UI cannot claim every unfinished edit survived. Surface actual restore warnings
without inventing warnings the loader does not return.

## Complexity and executor map

L1 = presentation-only changes. L2 = isolated logic. L3 = cross-layer state or
migration. L4 = concurrency, transactional publication and source-coordinate
dependencies. Classify the behavior affected, not the number of lines changed.

| Redesign package | Level | Actual responsible executor | Acceptance / dependency |
|---|---|---|---|
| Paired palette, Segoe hierarchy, spacing and native control consistency | L1 | Main implementation agent | Shared tokens, both themes, no hidden actions |
| Canvas/inspector layout, empty states and advanced disclosure | L1 for styling; L2 for disclosure state | Main implementation agent | Reachable actions at supported sizes; preserved values while hidden |
| Two design documents and source/reference provenance | L1 documentation | This documentation agent | Only DESIGN.md and this document written |
| Visible row mapping and filter selection semantics | L3 | Main implementation agent | Every action resolves stable IDs; explicit hidden-selection policy |
| Three-way stage scope and per-target recipe preservation | L3 | Main implementation agent | Scoped field overrides; truthful target count; geometry exclusions |
| Async acquisition, draft/save truth and publication guards | L4 | Main implementation agent | No stale page/result overwrite; cancel/retry and export freshness preserved |
| Editor coordinates, split/replace invalidation and recovery integration | L4 | Main implementation agent | Source/revision checks; manual corrections survive valid navigation |
| Native runtime, regression and rendered visual verification | L3; L4 for race regressions | Main implementation agent | Evidence recorded only after execution; unverified states stay explicit |
| UI/application-logic separation and framework decision | L3 boundary definition; L4 where worker/publication ownership changes | Main implementation agent for decision and follow-up; implementation allocation pending choice | Current mixins are still Tk/app coupled; no migration or independent service boundary is claimed |

Existing named assignments from `docs/stage_workspace_implementation_plan.md` are
historical dependencies: Pasteur handled L2 stage-scoped request/status helpers;
Singer handled L3 lighting durability and L2 deformation safety; Harvey handled
L3 independent workspace regressions; main handled L3 navigation/editors and L4
debounced publication/export freshness. These are actual repository-recorded
assignments, not new agents dispatched by this document or a claim that they have
validated the 2026-10-05 redesign. No additional executor names are invented.

## Known gaps and behavior concerns for main

| Concern observed in source baseline | Required handling in the redesign |
|---|---|
| Presentation mixins remain coupled to app callbacks, Tk variables and Tk scheduling | Treat UI/application-logic separation as critical; resolve the pending framework choice before claiming the redesign addresses toolkit dependence |
| The previous unfiltered baseline used session indices directly; current code introduces `_visible_page_ids` and row resolution | Verify every remaining action, drag target and async callback through filtered identity, not only the selection callback |
| No universal durable manual-edit provenance field | Keep the Custom settings label and exact conservative predicate; do not imply human authorship or complete edit history |
| Scope is current-page text plus advanced checkbox/copy actions | Reconcile with the requested Current/Selected/All contract; avoid implying slider traces are bulk application and make all-page overrides explicit |
| Pending label can say "Recalculating — edits saved" before worker execution | Separate successfully persisted draft from queued/running calculation and committed result |
| Stage badge helper accepts edit/spread evidence, but the workspace does not universally supply it | Avoid presenting absent evidence as verified stage completion; connect available evidence or disclose its limit |
| Burst/import publish after complete batch staging; cancellation discards uncommitted batch | Counts must distinguish captured/staged frames from document pages; do not promise resumable partial acquisition |
| Source replacement keeps entry ID but changes source/revision | Invalidate old draft/split/preview coordinates and reject obsolete async callbacks |
| Some legacy geometry and disk publication remain synchronous | Preserve correctness and label remaining responsiveness limits; a new layout alone does not fix stalls |
| Missing/invalid recovery artifacts may be skipped or quarantined | Expose existing warnings; verify new UI does not conceal missing document pages |
| CustomTkinter accessibility and DPI behavior have not been measured here | Verify keyboard focus, text overflow and assistive technology separately from styling |
| Current page rail/control sizes differ from supplied targets | Verify 240px versus 230px rail and 32/38/42px camera controls; record intentional deviations or align them |
| Approximate preview toggle is under More options | Ensure approximate state remains visible beside the image even when the disclosure is closed |
| Current status uses muted text and stage errors use semantic colors | Verify actual error reason remains discoverable in Needs review rows and the inspector; filtering alone is not sufficient feedback |

Separate unimplemented features remain: explicit project Open/Save As, general undo
history, arbitrary two-dimensional manual meshes, scanner-driver integration, OCR
or searchable PDF, automatic quality scores/triggers, new training and model
accuracy improvements. Camera focus/exposure/tethering is device/backend dependent
and is not exposed as a delivered capability of this brief. No new model weights,
cloud upload are required by this documented visual iteration. A framework migration
is now a pending architectural choice raised by the user's latest feedback; it is
not excluded from future work and has not been implemented here.

## Verification record and acceptance

Documentation verification in this pass: PRODUCT.md and the listed source/contracts
were read; the required direction seed ran once and succeeded; the primary external
sources below were opened. This establishes traceability, not runtime correctness.

| Evidence required from main | Status as this document is authored | Record when actually available |
|---|---|---|
| Architecture/framework choice and toolkit-independent logic boundary | Pending latest user steering | Selected option, agreed scope, actual implementation boundary and evidence; passing Tk tests alone does not settle this |
| Source compiles and configured lint checks pass | Pending | Exact command, revision/working-tree scope and observed result |
| Stage-workflow, workspace, camera and GUI regression suites | Pending | Exact test command, pass/fail/skip counts and failures |
| Filtered identity across rotate/delete/retake/reorder/export and async completion | Pending | Cases exercised, selected IDs and resulting document order |
| Bulk stage preservation, stale success/failure, retry/discard and export guards | Pending | Race and transactional test results, including document-wide guard |
| Recovery of committed pages, valid drafts/splits and warning/lock paths | Pending | Isolated-session interactions/results |
| Native render: empty/populated/filter-empty, camera closed/live/lost/burst, editor and export | Pending | Screenshot paths with actual window size, theme and DPI |
| Contrast, focus, keyboard, long filename/error and supported minimum window | Pending | Measured combinations and observed navigation/overflow |
| Real camera and user scan acceptance | Pending | Device/mode measured and actual pages reviewed; label unavailable hardware |

Suggested focused regression command for main, subject to its active environment:

```powershell
python -m pytest tests/test_stage_workflow.py tests/test_stage_workspace.py tests/test_camera_service.py tests/test_ui_app_smoke.py
```

This command was not run by the documentation agent. The historical 2026-10-03
record of 810 passing tests and later 24 workspace tests does not validate this
redesign. Historical `docs/images/workspace-v1.png` is not a redesigned screenshot.
No aesthetic verdict or model-quality claim is made from source inspection.

Perform one batched native inspection across supported sizes/themes and meaningful
states, fix the material findings together, then at most one confirmation pass.
Validate that captures show the named state and current build. A web-only detector
has no verdict on native Tk code. If real-camera, screenshot or assistive-technology
evidence is unavailable, retain that precise verification gap. Main should update
only observed delivery facts after reporting them; documentation must not turn a
plan into a passed check.

## Reference provenance

The following primary pages were opened on 2026-10-05. Their applicable principles
inform this brief; the UniScan palette, dimensions, typography sizes and workflow
come from the user/repository, not from borrowed web examples.

| Reference | Source and observed contribution | Boundary of use |
|---|---|---|
| Impeccable | [Primary project site](https://impeccable.style/) and [upstream repository](https://github.com/pbakaus/impeccable), linked by that site; installed skill version 4.5.0 read locally | Task modes, PRODUCT/DESIGN separation and durable context; the upstream repository was identified, not separately audited |
| Jakub Krehel | [Author site](https://jakub.kr/) and [Details that make interfaces feel better](https://jakub.kr/writing/details-that-make-interfaces-feel-better), opened via the author's writing link | Optical alignment, stable numerals, concentric corners and subtle image boundaries; web animation/CSS examples are not copied into Tk |
| Windows Design | [Design Windows apps](https://learn.microsoft.com/en-us/windows/apps/design/) and [Typography in Windows](https://learn.microsoft.com/en-us/windows/apps/design/signature-experiences/typography) | Familiar layout, keyboard/inclusion and legible type hierarchy; Windows discusses Segoe UI Variable, while this brief explicitly uses supplied Segoe UI in CustomTkinter |
| Component Gallery | [Primary gallery](https://component.gallery/) and [Accordion/disclosure reference](https://component.gallery/components/accordion/), opened from its component index | Standard component vocabulary and progressive disclosure; no Gallery CSS, web library or design-system palette is adopted |

External pages are provenance, not proof of UniScan implementation. Claims of
visual polish, performance, source safety and recovery remain tied to native
implementation evidence and the verification record above.
