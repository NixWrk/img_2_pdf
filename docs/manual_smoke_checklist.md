# Manual Windows smoke checklist

Record Windows version, artifact SHA-256, camera model, and operator in the release issue.

## Portable package

- [ ] Extract the ZIP into a new directory on a clean Windows 11 x64 machine.
- [ ] Run `uniscan.exe doctor` and confirm all non-camera checks are `ok`.
- [ ] Run `uniscan.exe doctor --camera --camera-index 0` with the target camera connected.
- [ ] Start `uniscan.exe`; verify the document workspace opens and the camera remains idle until you choose Camera.
- [ ] Check that **File → About UniScan…** shows **Qt · Book edition** and this executable's path.
      Compare with `uniscan.exe doctor --gui-runtime` from outside the source checkout.
- [ ] Confirm `--dewarp uvdoc` and `--shadow docshadow` run without downloading anything on the
      clean machine; inspect the JSON report for selected model, latency, and before/after evidence.

## Camera and recovery

- [ ] Discover/open the real camera and verify the live preview updates.
- [ ] Open Camera from the top action bar, close it, and verify Workspace remains responsive.
- [ ] Capture one page and a delayed multi-shot burst; cancel one burst midway.
- [ ] Close UniScan with pages present, reopen it, and verify order/selection/images restore.
- [ ] While UniScan is open, start a second copy against the same local session; confirm it stops
      with a clear single-writer message, leaves the first copy untouched, and starts normally
      after the first copy closes.
- [ ] Close the camera and application; confirm no camera lock remains in another app.

## Import, review, and export

- [ ] Use **File → Add book…** with single pages and spreads. Check reading order, an isolated
      note beside the spine, the printed border, the page numbers and a stamp. Check A5 and
      white margins in the lossless PDF. Verify that pre-existing pages keep their settings.

- [ ] Import a photographed spread and a scanned table with a heading above the grid.
      Verify both halves, the heading and any marks in the margins in the exported files.
- [ ] Open **Compare** after cropping a page. Check the original on the left and the
      processed page on the right. Confirm **Keep full source** survives a restart.
- [ ] Apply **Clean text** to pages with different crops and rotations. Verify that the
      settings survive. Check a seal, pale strokes and thin rules at full resolution.
- [ ] Try each **Despeckle** strength and verify that the edited document can be exported.

- [ ] Import images by picker, drag-and-drop, and clipboard.
- [ ] Import a multi-page PDF and cancel a second large import midway.
- [ ] Import a still photo, then paste its pixels from the clipboard. With automatic processing
      enabled, check that both pages get the same boundaries. Check still captures from the camera.
- [ ] Move a corner, let processing finish, rotate the page and undo the rotation. Check the
      source image and crop. Reset the boundary stage to automatic and inspect the recovered proposal.
- [ ] In Spread, move the seam and create two pages. Verify both halves and their order.
- [ ] Restart, select a half and restore the original spread. Check both edges and the seam.
      Repeat with an automatic split. Verify a wide table with a misleading gap stays whole.
- [ ] In both PDF and PNG export, open a flagged page with **Compare and edit**. Check
      **F8** at narrow window widths. Retry with **Export anyway…** and verify page order.
- [ ] Import a test PDF, restart and try exporting over the input. Verify the input hash
      is unchanged. Choose `draft.v2` and confirm that `draft.v2.pdf` leaves `draft.pdf` intact.
- [ ] Edit the top, middle and bottom page-wave curves and switch pages. Return to the first
      page, compare its input and output, then restart and inspect the saved result.
- [ ] Change a processing control and check that export pauses while the edit is pending.
      Open the issue list, resolve the page and verify that export becomes available.
- [ ] Process several large pages and cancel. Check the previous committed images and the
      outstanding edits. Retry, then compare each page to the individually processed result.
- [ ] Export page PNGs and PDFs with both compression profiles. Reopen them and compare
      page count, order, physical size, and fine text at reading zoom.
- [ ] Convert a PDF with different input-render and output PDF DPI values; verify both values in the
      report. Commit an A4/Letter page, change export DPI, confirm GUI export refuses the
      physical-size mismatch, then Apply at the new DPI and export successfully.
- [ ] Try an oversized raster/PDF page and an A4/Letter allocation over the safe pixel limit;
      confirm processing fails closed before publication and preserves existing outputs.
- [ ] Run `uniscan.exe convert --input INPUT --output OUTPUT.pdf --detect --strict-detect`.
- [ ] Force a failed conversion over an existing output and verify the old output is preserved.

## Optional Office Lens models

- [ ] With a valid quad model and no classifier file, run `doctor` and an explicit Office Lens mode;
      confirm the classifier is reported as disabled, the overall check remains successful, and
      quad detection works.
- [ ] Add a classifier file that exists but cannot be loaded; confirm `doctor` reports a
      non-blocking warning and explicit Office Lens modes still work.
- [ ] Remove the quad model; confirm `doctor` reports Office Lens as disabled and the Office Lens
      boundary backend does not start.
- [ ] Add a quad-model file that exists but cannot be loaded; confirm `doctor` reports a blocking
      failure and the Office Lens boundary backend does not start.

## Removal

- [ ] Delete the extracted `uniscan` directory.
- [ ] Optionally delete `%LOCALAPPDATA%\UniScan` to remove autosaved sessions.
- [ ] Confirm UniScan added no service, scheduled task, registry autorun, or system-wide package.
