# Portable desktop migration — 2026-10-05

The user's requirement is an interface independent of the operating system, with
automation and manual intervention on every page and stage. Qt/PySide6 is the
default presentation; `--ui tk` keeps the previous frontend available temporarily.

## Architecture and implementation

- `application/controller.py`: document commands, durable drafts, import/process/export
  jobs, cancellation and source/version checks before publishing results.
- `application/camera_capture.py`: device lifecycle and capture outside the UI toolkit.
- `application/document_workspace.py`: stable page identities, filtering and batch targets.
- `application/stage_workflow.py`: stage semantics and input/output preview recipes.
- `ui/qt_app.py`: acquisition, page rail, horizontal stages, inspector, comparison and export.
- `ui/qt_canvas.py`: source-coordinate corners, curves and protected-area editing,
  zoom and pan, independent of viewport size.
- `ui/qt_capture.py`: live preview, device/resolution controls, single and timed capture.
- `ui/qt_theme.py`: system typography, light/dark palettes and consistent control sizing.

The Qt entry point imports no Tk widgets. Existing processing/model code is reused;
this migration does not change model quality claims or promote experimental models.
Core research and paired/blind evaluation remain separate from document sessions.

## Scope and verification limits

Files, folders, PDF, clipboard images/local paths and file drop enter the same document.
Single-page correction, batch stage copying, reordering, source replacement and recovery
use stable identities. Pending drafts block export until committed or discarded.
Legacy Tk drafts are verified and imported without overwriting the old recovery file.
Unverified records remain visible and block export until explicitly reviewed/discarded.
Split positions persist per page, with a visible seam before the transactional split.

Cross-platform APIs are selected; actual Linux/macOS runs and physical-camera behavior
still need verification on those systems/devices. An updated portable release and its
Qt native-library/license inventory are separate from running this source checkout.
The earlier Tk screenshots and design brief are historical implementation evidence.
Offscreen widget tests do not establish screen-reader support or visual approval.

## Verification observed on this checkout

- Full suite: `python -m pytest --basetemp=.tmp/final-portable-check -q`:
  **1099 passed in 121.57 seconds**.
- Ruff: all checks passed. `git diff --check`: no whitespace errors.
- `python -m uniscan doctor --gui-runtime`: OK; Qt platform plugin `windows` initialized.
- Fresh-process construction: nine stages; `tkinter` absent from loaded modules.
- Actual widget rendering was inspected with synthetic pages in the light theme.
  [Rendered workspace](images/qt_workspace_render_2026-10-05.png) is a Qt widget render,
  not an OS screenshot or a real-document quality result. The Windows offscreen
  plugin has no font database here, so the render helper loads the installed system
  font only for this artifact; production uses the native Qt platform font.
- Tests exercise canvas gestures, source-coordinate conversion, camera lifecycle
  with fakes, durable recovery, stale-result rejection, selection/filter transitions,
  transactional splits and export guards. Physical-camera output remains unverified.

PDF export asks for resolution and suggests the rendered paper-layout DPI. Layouts
with different DPIs must be aligned before a common-DPI PDF export; the controller
rejects mismatches instead of silently changing physical paper dimensions.
