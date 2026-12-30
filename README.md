# UniScan

[Download UniScan 0.3.0 for Windows x64](https://github.com/NixWrk/img_2_pdf/releases/download/v0.3.0/uniscan-0.3.0-windows-x64.zip) · [SHA-256](https://github.com/NixWrk/img_2_pdf/releases/download/v0.3.0/uniscan-0.3.0-windows-x64.zip.sha256) · [Release notes](https://github.com/NixWrk/img_2_pdf/releases/tag/v0.3.0)

**Unsigned prerelease for testing.** Windows SmartScreen may show a warning.
Keep the originals and review fine text and handwriting before exporting.

UniScan Book edition turns photos, scans and PDFs into a book with consistent margins.
It separates clear spreads, aligns similar pages and lightens shadows near the binding.
Processing runs locally. Compare flagged pages with their originals before exporting a PDF or PNGs.

![UniScan comparing a photographed book leaf with the finished A5 page](docs/images/book-workspace.png)

In this example, the pencil notes, red underline and library stamp remain visible after cleanup.

## Start UniScan

**Windows portable.** Extract the entire 0.3.0 ZIP into a new folder. Open
`uniscan\uniscan.exe`. Python, Qt, UVDoc and DocShadow are included.
**File → About UniScan…** shows the Qt Book edition, version and path.
If a shortcut opens an earlier interface, check which copy it targets.

For a development checkout or another platform, see [running from source](#run-book-edition-from-source).

**In development after 0.3.0.** The source build can detect a bend along either side
of a book leaf. Open **Correct page → Page waves → Automatic** to try it. Use
**Detect editable guides** to fit the stage input and adjust **Rows** and
**Columns** separately. **Reset this axis** retains edits on the other axis. UniScan
checks the top and bottom separately. For strong bends it follows short groups of
words across the page, including both sides of an unsplit book. Check the result
against the original. Sparse text may need manual guides. Fixed-size Book layouts also
adapt sharpening to the print scale and flag low-resolution pages. Enlarging a scan
cannot recover missing letters. These changes are outside the 0.3.0 download.

![Book edition start screen with Add files, Add book, Add folder and Camera](docs/images/book-start.png)

## Prepare a book

Choose **Add book** on the start screen or **File → Add book…** (`Ctrl+Shift+B`).
Choose scans or PDFs in reading order. Add the book in one batch for a consistent scale.
UniScan processes the new pages even if ordinary automatic import is off. Existing pages
keep their settings. When a table might be mistaken for a spread, UniScan keeps the image
whole and flags it for review. To split it manually, use **Correct page → Spread**.

**Book** lightens uneven paper, clears likely binding strips and straightens curved table
lines when it can reliably follow the grid. It measures the print on comparable pages,
then aligns their scale and top edge. A margin note can make the print smaller on that
page so it fits. Covers and sparse pages can keep a different scale. The default sheet is A5
with at least 10 mm on each side at 300 DPI. For pages already in the editor, choose
**Book** under **Appearance** and use **Apply to all…**. This keeps any fixed size and
custom margins. Change the paper or return to **Keep source** under **Correct page → Layout**.

After a split, **Compare** shows each leaf. Select either half and choose **File → Restore
original spread…** to bring back the full frame, even after restarting. Confirming replaces
the listed pages and discards their edits. Older splits without a saved original require
reimporting the source.

### Photographs of open books

In the source checkout, choose **File → Import book photographs…** or open the
arrow beside **Add files**. Drag the images into reading order and choose **Prepare
pages**. UniScan writes a new folder of PNGs and a proof PDF. It checks the tilt
again after correcting the curve at the binding.

Compare each suggested cut with the original. Uncertain cuts stay out of the proof PDF.
To use one in your document, check both sides, enable **Use draft cuts instead of the
full frame in the editor**, then choose **Add pages to editor**. Export from the editor
to include your selections. The original photographs and the proof PDF stay unchanged.
For a different outline or split, select **Edit this photograph from the original
in the editor** during review. A prepared PNG already contains its crop and corrections.
For finished scans, choose fixed geometry or the optional tilt check. See
[camera proof checks](docs/real_spreads.md) for limitations and command-line examples.

### Returning to a page

The development build stores a copy of the full photograph when adding prepared
pages to the editor. Choose **File → Append original spread as a new page** to
try different boundaries or a different split while keeping the finished pages.
The extra copy is part of the document. Remove unwanted versions before export.

New camera imports retain the original photograph and record which leaf each
prepared page represents. Under **Correct page**, change **Photo wave correction**,
**Photo tilt**, **Photo tone** or **Photo framing** in the corresponding stage.
UniScan rebuilds the selected leaf from the archived photograph and reapplies your
editor settings. Enabling all four again restores the imported rendering before
editor adjustments. **Use full photograph** in the boundary stage bypasses the
photo preparation so you can set new corners and a split. Reset existing corners
before switching frames. The original photograph is kept inside the project.

Standalone PNGs, previously framed scans and older projects without leaf order
cannot recover the individual camera stages. Reimport the photograph for those
controls. An uncertain cut still needs explicit selection during review.

Under **Page waves**, select **Automatic** or **UVDoc** before drawing manual
guides. The left canvas shows the base correction. Row and column edits adjust
that result independently. Resetting the last guide keeps the selected method.

**File → Save project as…** writes a portable `.uniscan` snapshot. **Open project…**
creates an independent working copy. Save a fresh snapshot to update the file.
Undo and redo retain up to 50 settings and split-position edits per page across
restarts. Save a snapshot before replacing source images or deleting pages.
In **Export PDF**, use **Save as…** beside the profile to reuse DPI and JPEG settings.

Run the following command against a saved session manifest to verify applied edits
and reproduce them in an empty, new directory. Pending edits are excluded.

```powershell
.\run_uniscan.cmd replay-session --session path\to\autosave.json --images-dir replay
```

## Check the book before export

![The export dialog lists five pages to inspect and explains the dark corner on page 19](docs/images/book-review.png)

**Review warnings…** lists suspect edges, possible lost strokes and ambiguous spreads.
**F8** jumps to the next problem. Both PDF and PNG export show the list if warnings remain.
Select a page and choose **Compare and edit** to inspect it, or **Export anyway…** to
accept the quality warnings. Pending edits and unverifiable results still require attention.

Check faint handwriting, stamps, the seam and page numbers at full size even on unflagged
pages. Automatic checks can miss fine marks. For a decorated border, try **Natural**.
Keep the original files. The editor records newly imported file paths locally and blocks
export over those originals. Imports from older versions may lack that protection.

## Make a document

1. **Add pages.** Drop photos or a PDF on the workspace, use **Add files** or **Add folder**,
   paste an image, or open **Camera** to capture a sheet. A folder is read in natural filename
   order. Each PDF page or TIFF frame becomes a separate document page. Clear **Automatically
   process new pages** before importing if you want to start with untouched images.
2. **Choose the appearance.** **Natural** keeps the colour of the processed page. **Clean text**
   evens out shaded paper and brings out print while retaining distinct colour marks.
   **Black & white** gives a binary image. Check thin strokes at full size. **Apply to all…**
   keeps each page's individual geometry, lighting and margins.
3. **Review the result.** **Compare** shows the original and the current result side by side.
   If a proposed crop could remove content, UniScan keeps the full frame. Choose **Keep full
   source** to confirm it or **Correct page** to adjust the corners and other settings.
   **Next problem** jumps to a page that needs attention.
   For a book spread, open **Spread**, position the seam and choose **Create two pages**.
4. **Export.** **Export PDF** defaults to **Lossless**. For larger PNGs UniScan tries a
   second compression setting and keeps the smaller encoding for PNG and lossless PDF output.
   The finished pixels and resolution stay identical. **For sharing** uses JPEG quality 85
   and can change fine strokes. Resolve pending edits before exporting.

### Mixed scan resolutions

Choose **Correct page → Layout → Paper → Auto · enlarge small pages** or use
`--page-layout auto`. At 300 DPI it enlarges a long edge below 1,984 px toward 2,480 px,
up to 2×, with no crop or added margins. Larger pages keep their full resolution.
Very small scans may still need a rescan. Enlargement cannot reconstruct missing ink.

**Keep source** skips resizing. Choose **A5**, **A4** or **Letter** for uniform paper
dimensions and margins. Those fixed layouts may reduce large images to fit the sheet.

The editor keeps the current session between launches. If a saved result is damaged, the
editor can replay simple edits and verify the pixels. When verification fails, inspect the
affected page and choose **Reprocess page** to create a fresh result before exporting.
**File → New document** preserves
the current work in **File → Reopen preserved document**. If pages are unavailable after
recovery, review the affected page numbers before deciding whether to export only the
available pages. On Windows the editor stores recoverable pages under `%LOCALAPPDATA%\UniScan`.
To use a different local folder, set `UNISCAN_STATE_DIR` before launching.

An exported PDF contains page images. Keep the original PDF if you need its searchable
text, links or bookmarks.

## Run Book edition from source

**Windows source checkout.** Install Python 3.11 or later, then run:

```powershell
.\run_uniscan.cmd
```

The first launch creates a virtual environment and installs the dependencies.
Subsequent launches use that environment. To check the installation, run
`.\run_uniscan.cmd doctor --gui-runtime`. The launcher loads this checkout's `src` directory.
An executable under `dist` changes only when you rebuild the portable app.

**Linux or macOS source checkout.** With Python 3.11 or later and a desktop session:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m uniscan
```

## Convert from the command line

```powershell
.\run_uniscan.cmd convert --input scans --output document.pdf
```

This writes a lossless PDF and a JSON report beside it. Use a separate output path ending in
`.pdf`. The CLI can replace previous outputs without prompting. Add `--detect` to find page edges,
`--mode clean-text` for uneven paper and printed text, or `--pdf-jpeg-quality 85` for a smaller
PDF. Use `--images-dir pages` to also save the individual images.

For a scanned book with a mixture of single pages and spreads, run

```powershell
.\run_uniscan.cmd convert --input scans --output book.pdf --detect --two-page --orientation auto --deskew hybrid --dewarp auto --shadow auto --mode book
```

This uses the automatic **Add book** settings. Check the report for pages marked
`needsReview`. Add `--page-layout none` for cleanup without a fixed sheet, or choose `a4` or `letter`.

## Reference

- [Command options, input formats and development checks](docs/command_reference.md)
- [Page geometry and processing stages](docs/document_geometry.md)
- [Model evaluation and experiments](docs/model_evaluation.md)
- [Building and verifying a portable Windows release](docs/windows_release.md)

For the earlier Tk interface, install `python -m pip install -e ".[legacy-tk]"` in the source
environment, then run `python -m uniscan --ui tk`. The Windows portable build includes this
compatibility interface.
