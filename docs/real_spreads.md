# Checking real book curvature

## Experimental camera proofs

In the current source checkout use **File → Import book photographs…**.
Choose camera photos, fixed framing, or the tilt and curvature check for framed pages.
Arrange the images, choose an output location and select **Prepare pages**.
The comparison window lets you select both draft cuts for a frame before you
append the finished pages to the editor. This choice affects the editor only.
Select **Edit this photograph from the original in the editor** to start with the
uncut photograph and adjust boundaries, split, orientation, page waves and cleanup.
This imports one source per selected photograph, even when both leaves are shown.
Prepared PNGs are flat images. Opening one allows further adjustments but cannot
recover anything outside the cut. Use **Export PDF** in the editor to publish your selection.
For the CLI, run the following
with the project environment active.

```powershell
python -m uniscan photo-book --input first.jpg second.jpg --output photo-results
```

Give the command a new output directory. It creates PNGs, a 300 dpi
`proofs.pdf` in input order and a `review.json` mapping each source to
its pages and review reason. Normal import and **Add book** are separate workflows.
The source files stay in place. Keep them for comparison.

Check the fold and outside edges at full size, especially the small type
in a narrow margin. When the report lists drafts, the main PDF
keeps the whole frame. The proposed cuts are in `drafts/` for inspection.
If the page surface cannot be traced or a mark crosses the fold, review
the whole photograph. A frame marked `support_occlusion` can have a book
weight masked out. Anything behind that object is missing from the source.
Check the adjacent lettering against the photograph. For
`check_table_direction`, verify the heading and page number.

### Local corrections and review

The camera workflow retries an uncertain outline with a separate paper mask.
On text pages, short word runs can supplement the longer baselines where
neighbouring bands support it. At a known fold, integrate local slope from
the stable text column towards the gutter. A separate check compares horizontal
projections across eight bands even if no curved baselines were found. At least
three bands must support the residual rotation. The coordinate maps are
combined before sampling the photograph.
An independent pass traces long curved rules along both axes. It checks for
paper on both sides of each stroke to avoid following exposed leaf edges.
On justified text without printed rules, both margins must support the same
bow on held-out lines. Unsupported axes keep their previous geometry.
On illustrated title pages, nearby rows of lettering can support a local
correction even when a full page of text is unavailable. Each row is held
out in turn. An isolated caption or drawing cannot trigger that correction.
At a steep fold the estimator checks a narrow strip at the binding and
tests the proposed shift using the intervening columns at a wider scale.
If a raised leaf obscures a second page the two tentative cuts can overlap.
Always compare them with the complete frame. Hidden letters and defocused
strokes cannot be reconstructed by moving pixels.
Changes in stroke contrast are blended across overlapping regions.
The map is checked for foldovers before sampling the source.

- `checked_margins` indicates that the second outline passed the side
  checks and the counts of vivid red and blue marks agreed after discounting
  dark fabric at the frame edge or a continuous cover outside the sheet. Check the
  small type by eye. Counting components cannot certify every glyph.
- `check_outline` keeps the full photo in the PDF, with the tentative
  split in `drafts/`. Inspect the fold, corners, page numbers and pencil
  marks against the original before using the drafts.
- For a blurred, occluded or tiny capture, the whole-frame result can
  improve local contrast but cannot recover unseen characters. A draft can
  follow a curved text band only if the projection improves across most
  regions in both halves of the page. A turning leaf often fails this test.
- With a weak fold and strong perspective, a draft may use the gap between
  columns and the receding outer edge of the print. The original photograph
  stays whole in the PDF. For an illustration with a small title, the sheet
  outline takes priority over rotating the entire image to a caption.

To finish existing 300 dpi page PNGs without redetecting or rescaling
them, pass the ordered list of paths explicitly.

```powershell
$pages = (Get-ChildItem -LiteralPath pages -Filter '*.png' | Sort-Object Name).FullName
python -m uniscan photo-book --placed --input $pages --output placed-results
```

This mode leaves chromatic strokes in place and preserves the canvas.
Check the pencil number and stamp on page 2, the blue entries on page 4
and the nearly blank endpaper on page 21 of the bundled example.

Add `--relevel` to `--placed` to reduce peripheral scan shadows and recheck
curvature and tilt. This preserves the canvas size. The geometry check skips
pages without sufficient white padding or with substantial colour. Any page
that moves undergoes interpolation, so compare thin strokes and notes with
the source before accepting it. For pixel-aligned colour use `--placed` alone.

Ruled pages have a separate shear check. Two distinct, agreeing dividers
and a cross rule are needed. A horizontal rule broken by intersections can
be reconstructed from collinear segments. Its correction fades with distance
from the rule to avoid tilting a heading or unrelated lines of text.

To reproduce a camera result, pass the same image to `photo-book`. For a
framed page use the same input PNG and `--placed --relevel`. File names and
selection order only affect the report, numbering and PDF sequence. Compare
the corresponding PNGs, including drafts, when checking another run.

## Test inputs

Use the original JPEG files linked below. The photographs stay outside the repository. The individual file pages list credits and terms. The final column gives the first 16 hexadecimal digits of the SHA-256 digest of the tested file.

| Photograph | Credit | Terms | File digest |
|---|---|---|---|
| [A book.jpg](https://commons.wikimedia.org/wiki/File:A_book.jpg) | Westmarch95 | CC BY-SA 4.0 | `710b10d423204273` |
| [The Holy Bible (Eyre and Spottiswoode 1873) Book of Job Chapter XLII and Psalms I III.jpg](https://commons.wikimedia.org/wiki/File:The_Holy_Bible_(Eyre_and_Spottiswoode_1873)_Book_of_Job_Chapter_XLII_and_Psalms_I_III.jpg) | Translators of the King James Bible. Eyre and Spottiswoode (publisher) | Public domain | `b8bcca9bf876d9cd` |
| [The Holy Bible (Eyre and Spottiswoode 1873) Double page The First Book of Moses.jpg](https://commons.wikimedia.org/wiki/File:The_Holy_Bible_(Eyre_and_Spottiswoode_1873)_Double_page_The_First_Book_of_Moses.jpg) | Translators of the King James Bible. Eyre and Spottiswoode (publisher) | Public domain | `009adf63866b7db9` |
| [The Holy Bible (Eyre and Spottiswoode 1873) Revelation Chapters 21 22 New Jerusalem.jpg](https://commons.wikimedia.org/wiki/File:The_Holy_Bible_(Eyre_and_Spottiswoode_1873)_Revelation_Chapters_21_22_New_Jerusalem.jpg) | Translators of the King James Bible. Eyre and Spottiswoode (publisher) | Public domain | `d024a10a5d0d78c9` |
| [Akeson psalm83 85.jpg](https://commons.wikimedia.org/wiki/File:Akeson_psalm83_85.jpg) | Ulca08 | Public domain | `e97d38a08409f404` |
| [Abramowitz&Stegun.page97.agr.jpg](https://commons.wikimedia.org/wiki/File:Abramowitz%26Stegun.page97.agr.jpg) | agr | CC BY 2.5 | `9c344326d3b1f535` |
| [Bible-KJV.JPG](https://commons.wikimedia.org/wiki/File:Bible-KJV.JPG) | Hi540 | CC BY-SA 4.0 | `14b2aa9e51348dae` |
| [Gutenberg Bible Mainz Copy.jpg](https://commons.wikimedia.org/wiki/File:Gutenberg_Bible_Mainz_Copy.jpg) | Antonio Zugaldia from Washington, D.C., United States | CC BY 2.0 | `19c63342c6324326` |
| [Third Millennium Bible without paper cover - Genesis 1.jpg](https://commons.wikimedia.org/wiki/File:Third_Millennium_Bible_without_paper_cover_-_Genesis_1.jpg) | Veverve | CC BY-SA 4.0 | `e7b8aa0fb17e1ee3` |

Run **Add book** or the following command on a folder of originals.

```powershell
uniscan convert --input photos --output check.pdf --images-dir results --report check.json --detect --two-page --orientation auto --deskew hybrid --dewarp auto --shadow auto --mode book
```

- On A book, check the angled gutter from top to bottom. A vertical split would sever words. Expect an intact spread and a review warning.
- On the 1873 Bible, compare the narrow columns near the spine above and below the centre. Check page numbers and cross references.
- On Akeson, compare the red circles across both pages. Inspect the smallest ink at full size.
- On the project PDF under example, check the dotted leaders and pencil on leaf 3 and the ends of the table headers on leaves 7, 8, 12 and 20.
- A cleanup_limited warning means automatic Book cleanup was reduced to preserve possible ink. Inspect the result before export. Explicit cleanup filters still require individual review.

The line alignment score measures visible row structure. Check text and annotation retention separately.

## Additional camera cases

For the 0.3.3 test build, also run all 23 originals in one job, starting with
the additional 14 below and ending with the original nine in table order.
The initial failure descriptions below refer to 0.3.2. Check these outcomes:

- Holy Bible.JPG retains the source axes with a boundary warning. The
  Brockhaus volume stays upright. The sideways thesis table should request
  a manual decision about the reading direction.
- The library shelves, anatomical plates and book support should not induce
  a large rotation. Check the lettering, diagrams and borders side by side.
- Check the 16 red circles on Akeson after PDF rasterization. On A book,
  compare the left and right text separately and inspect the diagonal spine.
- With the example PDF, require 21 output pages, including nine splits.
  Compare the GUI and CLI PNGs pixel by pixel and inspect the review flags.
  The page-14 backing pattern previously caused a false loss alarm.

Review locations are suggested from image content. A warning does not
locate a particular missing glyph. Keep original resets edits on the selected
page. Export anyway leaves the current result unchanged.

Use the same command above in three batches of 4, 6 and 4, in table order. Keep EXIF data.
The digest prefix identifies each unprocessed input. The final column records what to inspect.

| Batch | Original and credit | SHA-256 prefix | Check |
|---|---|---|---|
| 1 | [1887 auxanoscope adapté pour la Ligue d'Enseignement.jpg](<https://commons.wikimedia.org/wiki/File:1887_auxanoscope_adapt%C3%A9_pour_la_Ligue_d%27Enseignement.jpg>) (Kevin Desmond, CC BY-SA 4.0) | `037e2b275c7b9d1f` | Gutter shadow and engraving |
| 1 | [Obr. 2.Bible Melantrichova, 1561.jpg](<https://commons.wikimedia.org/wiki/File:Obr._2.Bible_Melantrichova,_1561.jpg>) (Muzeumzlin, CC BY 3.0) | `5ff7f03454929a7a` | Fine print beside woodcut |
| 1 | [Obr. 3.Bible kralická, 1593.jpg](<https://commons.wikimedia.org/wiki/File:Obr._3.Bible_kralick%C3%A1,_1593.jpg>) (Muzeumzlin, CC BY 3.0) | `f6302f03145e6632` | Edge columns and clasps |
| 1 | [An open book is placed in front of a library shelf.jpg](<https://commons.wikimedia.org/wiki/File:An_open_book_is_placed_in_front_of_a_library_shelf.jpg>) (Shixart1985, CC BY 2.0) | `b4a5fd07402c9878` | False deskew on shelves |
| 2 | [Bokuppico.jpg](<https://commons.wikimedia.org/wiki/File:Bokuppico.jpg>) (Dr Fredrik Haeffner (attributed), Public domain) | `7fdd58701d932765` | 200 x 150 source |
| 2 | [Logio Le epistole famig. di Cicerone.jpg](<https://commons.wikimedia.org/wiki/File:Logio_Le_epistole_famig._di_Cicerone.jpg>) (Guido Logio, CC0) | `5443a99991359abf` | Faint handwriting on the left |
| 2 | [boston_cooking_a.jpg](<https://github.com/mzucker/page_dewarp/blob/d3257d7b564bff994187a872d00537bc2fda7d3d/example_input/boston_cooking_a.jpg>) (Matt Zucker example set) | `b7e3aac880412b79` | EXIF 6 and page 248 |
| 2 | [boston_cooking_b.jpg](<https://github.com/mzucker/page_dewarp/blob/d3257d7b564bff994187a872d00537bc2fda7d3d/example_input/boston_cooking_b.jpg>) (Matt Zucker example set) | `5a518c607a701c26` | EXIF 6 and edge text |
| 2 | [linguistics_thesis_a.jpg](<https://github.com/mzucker/page_dewarp/blob/d3257d7b564bff994187a872d00537bc2fda7d3d/example_input/linguistics_thesis_a.jpg>) (Matt Zucker example set) | `ca26ff9def88a52b` | Red footer and page 28 |
| 2 | [linguistics_thesis_b.jpg](<https://github.com/mzucker/page_dewarp/blob/d3257d7b564bff994187a872d00537bc2fda7d3d/example_input/linguistics_thesis_b.jpg>) (Matt Zucker example set) | `445884e6fc277152` | Sideways table and page 62 |
| 3 | [Brockhaus Bd. 3 S. 238.jpg](<https://commons.wikimedia.org/wiki/File:Brockhaus_Bd._3_S._238.jpg>) (Mummelgrummel, CC BY-SA 3.0) | `8ef6925c17eded21` | Wrong quarter turn and faint print |
| 3 | ['De Motu Cordis', by William Harvey, Frankfurt, Germany, 162 Wellcome L0060483.jpg](<https://commons.wikimedia.org/wiki/File:%27De_Motu_Cordis%27,_by_William_Harvey,_Frankfurt,_Germany,_162_Wellcome_L0060483.jpg>) (Wellcome, CC BY 4.0) | `842223f602203a8c` | Preserve engraved arms |
| 3 | [Catechismus minor puerorum, generoso puero Ottoni Furster, dicatus ab Urbano Rhegio (1).jpg](<https://commons.wikimedia.org/wiki/File:Catechismus_minor_puerorum,_generoso_puero_Ottoni_Furster,_dicatus_ab_Urbano_Rhegio_(1).jpg>) (Ji-Elle, CC BY-SA 4.0) | `7b5400ee093ab927` | Foreground support and background edges |
| 3 | [Holy Bible.JPG](<https://commons.wikimedia.org/wiki/File:Holy_Bible.JPG>) (Edgeurged, CC BY-SA 3.0) | `17e601b19bbd1e64` | Sideways output without a warning |

To isolate the last case, run just Holy Bible.JPG with the following options. Repeat without
`--detect` and compare the direction of the text in the two output images.

```powershell
uniscan convert --input photo.jpg --output isolated.pdf --images-dir isolated --report isolated.json --detect --orientation none --deskew none --dewarp none --shadow none --mode book
```

In the Windows 0.3.2 test build, the detection-only PNG was byte-identical to the full automatic
output. The source was 1600 x 1153 and the detected content box measured 877 x 1464. The
orientation stage reported zero rotation. Disabling detection preserved the reading direction.

## Additional checks along the spine

These six separate photographs extend the camera set to 29. Use the original
file on each Wikimedia Commons page. Compare the same printed rule before
and after processing at equal output width. Record draft measurements
separately from accepted cuts.

| Source | SHA-256 prefix | Check |
|---|---|---|
| [Revelation, 1873](<https://commons.wikimedia.org/wiki/File:The_Holy_Bible_(Eyre_and_Spottiswoode_1873)_The_Book_of_Revelation.jpg>) | `73c0d4ca8f10f4c7` | Right-hand rule and small references |
| [New Testament title, 1873](<https://commons.wikimedia.org/wiki/File:The_Holy_Bible_(Eyre_and_Spottiswoode_1873)_Title_page_Transition_Old_Testament_New_Testament.jpg>) | `56bfad097a5fb27d` | Curved frame near the pencil |
| [Genesis, 1867](<https://commons.wikimedia.org/wiki/File:The_Holy_Bible_(Oxford_Press,_1867)_%E2%80%93_Genesis_Chapters_9%E2%80%9310.png>) | `2e0d7a87dc8da5b6` | Nearly straight right divider |
| [Hochstetter ledger](<https://commons.wikimedia.org/wiki/File:Hauptbuch_Hochstetter_vor_1828.jpg>) | `6aabfeebae13bcac` | Handwriting on shaded paper |
| [Alcorão](<https://commons.wikimedia.org/wiki/File:Alcor%C3%A3o.jpg>) | `329c8a3904994c46` | Retain full frame at a low angle |
| [Bullet journal](<https://commons.wikimedia.org/wiki/File:Bullet-Journal-by-Matt-Ragland.jpg>) | `b91129090ae1a311` | Faint grid and handwritten symbols |
