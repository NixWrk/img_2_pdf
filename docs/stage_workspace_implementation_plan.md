# Editable page-stage workspace

Requested on 2026-10-03. This delivery implements the page/stage navigation contract;
it complements, rather than replaces, the existing editable automatic pipeline draft.

## Product contract

The selected page and selected processing stage are independent. A horizontal stage bar
stays visible while editing. Pages remain accessible from the left sidebar. Every page
retains its own recipe. Changes affect only the chosen stage and recompute its downstream
result; unrelated manual settings survive. Source pixels remain recoverable. Expensive
general processing runs in a cancellable worker. Export must not silently publish an older
generation while a newer recipe is waiting or has failed.

Stages: boundaries, spread, orientation, page waves, deskew, lighting, cleanup, layout, result.
Splitting creates two pages and therefore remains an explicit action. Valid corner and wave
edits are saved on leaving the editor; Cancel discards the uncommitted editor change.

## Work packages and assigned executors

| Package | Complexity | Executor | Acceptance |
|---|---|---|---|
| Stage-scoped recipes, preview cutoffs and status calculation | L2, medium | Pasteur subagent | Pure helpers preserve other stages; stage input/output excludes downstream effects |
| Lighting strength and protected region, durable recipe migration | L3, high | Singer subagent | Defaults replay old recipes; controls survive restart; protected pixels remain unchanged |
| Manual deformation safety | L2, medium | Singer subagent | Invalid foldovers fail clearly before rendering |
| Horizontal navigation and contextual controls | L3, high | Main Codex agent | Any stage opens for any page; sidebar and stage bar stay available in editors |
| Debounced page-scoped recalculation and export freshness | L4, very high | Main Codex agent | Fast edits and page switches cannot overwrite another page or export stale pixels |
| Editor navigation, preservation and regression verification | L3, high | Main Codex agent | Valid editor changes survive navigation; cancellation keeps stable pixels; GUI smoke and core tests pass |
| Independent workspace regression coverage | L3, high | Harvey subagent | Tests exercise page identity, stale publication, recovery and editor exit paths |

L1 = presentation-only changes; L2 = isolated logic; L3 = cross-layer state and migration;
L4 = concurrent jobs, transactional publication and source-coordinate dependencies.

## Delivery boundaries

Use the existing Windows desktop application and processing engine. Keep technical backend
choices available as advanced controls. No new model weights, online training, cloud upload,
or migration to another UI framework is part of this delivery. Project-file management,
arbitrary 2-D mesh editing and new model tournaments remain separate work packages.

## Verification

Run the existing core/session and GUI suites plus stage-workflow regressions. Verify actual
Tk layout on a clean isolated session. Record implementation and remaining limits below
only after checking them; this plan alone is not evidence of completion.

## Delivery record

Implemented in the existing desktop app:

- Nine horizontal stages with contextual controls, status badges and stage input/output previews.
- Page-specific drafts, background full-resolution publication, generation checks and export guards.
- Automatic processing of new pages with an opt-out and conservative boundary review gate.
- Corner/wave save on navigation and explicit Cancel; invalid manual curve folds fail before publication.
- Lighting strength, preset or drawn protected rectangle, compatible recipe recovery and cache keys.
- Per-page spread positions survive navigation and restart; changed page revisions invalidate old positions.
- Atomic draft recovery checks page/source identity before resuming unfinished processing.

Verification on 2026-10-03: the full regression suite passed all 810 tests. After the last
refinement (ignoring failures from obsolete draft versions), the updated workspace suite
passed all 24 tests, including both obsolete success and obsolete failure paths. Ruff and
diff whitespace checks passed.

Live Tk tests verify mapped controls, editor navigation and actual rendered pixels. A separate
isolated application was launched for visual inspection, but the computer-use window inventory
did not expose its window. Screenshot-based aesthetic verification therefore remains unverified.
No claim of completed visual polish or improved model accuracy follows from these tests.

Remaining work: user acceptance on real scans and visual polish, project Open/Save As, model
evaluation on a fixed corpus, and moving the remaining synchronous legacy geometry operations
and disk publication off the Tk thread. Existing model quality limits still apply; the new
workspace makes their results inspectable and correctable.
