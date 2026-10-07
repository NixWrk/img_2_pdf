# Geometry workflow UI walkthrough — 2026-10-02

This record documents a hands-on pass over the UniScan GUI geometry workflow, performed against a
real 19-page autosaved session (`Neudachi_v_mokrokollodionnom_protsesse [OCR].pdf`). It answers the
part of [`editable_automatic_pipeline_plan.md`](editable_automatic_pipeline_plan.md) work package 2
that cannot be settled by reading code: what the operator actually sees on one screen.

## Method

The walkthrough was driven by scripted desktop automation rather than a human at the keyboard:

- the running window is located by `EnumWindows` (`TkTopLevel`, title `UniScan`);
- the screen region of that window is captured with `CopyFromScreen` and read back as an image;
- synthetic input (`SetCursorPos` + `mouse_event`, `keybd_event`) is sent only after
  `WindowFromPoint`/`GetAncestor` confirms that the widget under the cursor belongs to the UniScan
  window, otherwise the click is aborted.

Every screenshot is taken after the action, so each claim below has a picture behind it. Keyboard
input proved the more reliable channel; mouse input reached the application once the foreground and
hit-test guards were in place.

## What the operator sees

`Geometry workflow` in the right-hand `Processing` panel exposes four numbered steps:

| Step | Control | Opens |
| --- | --- | --- |
| 1 | `Correct spread perspective` | inline `Spread perspective` editor |
| 2 | `Adjust split` / `Create 2 pages` | split controls (not entered in this pass) |
| 3 | `Page perspective` | inline `Page perspective` editor |
| 4 | `Edit page waves` | inline `Page wave correction` editor |

Steps 1 and 3 both open **inside** the workspace, not as a separate dialog: the panel is replaced by

- a page banner (`4/19 … [p0003] [R]`),
- `Source and corner handles` on the left with draggable `TL`/`TR`/`BL`/`BR` markers,
- `Perspective preview` on the right,
- `Prev`, `Next`, `Auto Detect`, `Apply current`, `Reset` on the left, `Done` on the right.

Step 4 shows `Source model` with the three editable curves (top/middle/bottom anchors 0.25/0.5/0.75)
beside `Corrected preview`, with `Use automatic`, `Neutral curve`, `Add point`, `Remove point`,
`Cancel`, `Apply points`.

The editor guides the operator with an explicit instruction line that changes with mode:

- `Loaded three saved page-correction curves.`
- `Click the source curve where the new point should be placed.`
- `User-adjusted preview. Apply to save these points for the page.`
- `Removed point; N points remain.`

Placing a point updates `Corrected preview` immediately, so the effect of the edit is visible before
it is committed.

Per-page state is visibly page-scoped: page `p0003 [R]` reports `Document type: Custom` while the
document default is `Document`, confirming that the loaded recipe drives the controls.

## Status of the plan's work package 2

Present:

- one workspace with stage editors that keep page selection, navigation (`Prev`/`Next`), `Reset`,
  `Auto Detect` and before/after panes available — the plan's "input/output preview" and
  "do not replace the whole workspace with separate stage dialogs" are satisfied;
- inline curve editor as required, refining rather than replacing the automatic backend (G3);
- per-page recipe round-trip visible in the UI.

Missing against the plan:

- no `Auto`/`Off` control on any stage;
- no explicit `not needed` / `applied` / `rejected` / `edited` status on any stage — the closest
  thing is the free-text instruction line in the wave editor;
- `Apply current` / `Apply points` are still required to commit a stage, which the current draft of
  the plan explicitly removes ("navigation needs no extra Apply action"); the code and the drafted
  contract disagree and one of them has to move;
- the chain is `spread perspective → split → page perspective → page waves`; there is **no lighting
  stage** in the workflow at all, although the plan's chain is
  `source -> perspective -> page waves -> lighting -> result`;
- no indicator for "recalculating" or "in error", which the drafted contract needs for export.

Observations worth tracking separately:

- After a restart the status line replays the last saved message (`Saved 3 dewarp curves; max
  correction 131.7px.`) even when the underlying data no longer matches it, so the text is not a
  reliable readout of current state.
- The `Split: not previewed` hint under step 2 is the only place where an uncomputed stage is
  called out; it is the pattern the missing stage statuses could extend.

## Side effects and rollback

The pass edited one control point of the middle wave curve on `p0003 [R]` through the UI and
committed it with `Apply points`, which reported `max correction 131.7px` (the untouched curves are
near-flat, ~1px).

Rollback was performed by closing the application and rewriting `autosave.json` byte-for-byte with
only the four occurrences of the injected point restored to the grid node `[0.5, -0.0003178406332153827]`:

```text
entries[…p0003 [R]].dewarpControlPoints
entries[…p0003 [R]].dewarpControlCurves[1]
entries[…p0003 [R]].committedProcessing.recipe.dewarp_model.control_points
entries[…p0003 [R]].committedProcessing.recipe.dewarp_model.control_curves[1]
```

A unified diff against the pre-walkthrough copy shows exactly those four hunks and nothing else.
The session file had no automatic backup, so a copy was taken before patching; the practical lesson
is that a UI walkthrough of a real session needs either a disposable session or a snapshot of
`%LOCALAPPDATA%\UniScan\autosave.json`.

## Not covered in this pass

- step 2 (`Adjust split`) internals;
- `Detect page boundaries`, `Auto orient`, `Auto deskew`;
- `Export options…` and `Export PDF` through to the produced file;
- corner-handle dragging in steps 1 and 3 (the pointer path was verified, the drag itself was not
  completed);
- any measurement of the exported pixels.

## Reproducing

```powershell
Start-Process -FilePath ".venv\Scripts\python.exe" -ArgumentList "-m","uniscan" -WorkingDirectory (Get-Location)
# locate the TkTopLevel window, then for each action:
#   1. BringWindowToTop + SetForegroundWindow
#   2. SetCursorPos, WindowFromPoint -> GetAncestor must equal the UniScan hwnd
#   3. mouse_event LEFTDOWN/LEFTUP (or keybd_event)
#   4. capture the window rectangle and read the image
```

Clicks that fail the hit-test guard must be retried, not forced: during this pass a browser and a
git client repeatedly covered the target area, and an unguarded click would have landed on an
unrelated window.
