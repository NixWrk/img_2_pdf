---
name: UniScan Archive
description: A warm native document workspace with forest actions and faithful page imagery.
colors:
  primary: "#315E4C"
  primary_hover: "#254B3B"
  primary_text: "#FFFFFF"
  selected_text: "#FFFFFF"
  chrome: "#F5F2EB"
  surface: "#EAE5DA"
  line: "#CCCFC3"
  text: "#27352F"
  muted: "#58625B"
  accent: "#315E4C"
  selection: "#E0E9DE"
  hover: "#E8EBDD"
  disabled: "#687268"
  canvas: "#D8D5CD"
  canvas_text: "#465149"
  scroll: "#7B847B"
  geometry: "#315E4C"
  geometry_edge: "#FFFFFF"
  warning: "#805413"
  error: "#9D352D"
  dark-primary: "#315E4C"
  dark-primary_hover: "#3B705A"
  dark-primary_text: "#FFFFFF"
  dark-selected_text: "#18271F"
  dark-chrome: "#252C28"
  dark-surface: "#303933"
  dark-line: "#49564C"
  dark-text: "#EDF0E8"
  dark-muted: "#B6C2B6"
  dark-accent: "#A2CCB6"
  dark-selection: "#3B5144"
  dark-hover: "#37443B"
  dark-disabled: "#A2ACA3"
  dark-canvas: "#191D1B"
  dark-canvas_text: "#BCC7BF"
  dark-scroll: "#839587"
  dark-geometry: "#A2CCB6"
  dark-geometry_edge: "#18271F"
  dark-warning: "#E5C28A"
  dark-error: "#F2AAA0"
typography:
  brand:
    fontSize: "21px"
    fontWeight: 600
  title:
    fontSize: "20px"
    fontWeight: 600
  panel:
    fontSize: "16px"
    fontWeight: 600
  empty-heading:
    fontSize: "24px"
    fontWeight: 600
  stage-selected:
    fontWeight: 600
rounded:
  control: "4px"
  page-row: "6px"
  thumbnail: "3px"
  checkbox: "3px"
  scrollbar: "5px"
spacing:
  compact: "8px"
  toolbar-gap: "10px"
  group: "12px"
  form-row: "14px"
  panel: "16px"
  gutter: "20px"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.primary_text}"
    rounded: "{rounded.control}"
    padding: "7px 10px"
  button-primary-hover:
    backgroundColor: "{colors.primary_hover}"
  button-primary-active:
    backgroundColor: "{colors.primary_hover}"
  export-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.primary_text}"
    rounded: "{rounded.control}"
    padding: "6px 16px"
  export-primary-hover:
    backgroundColor: "{colors.primary_hover}"
  button-secondary:
    backgroundColor: "{colors.chrome}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "7px 10px"
  button-secondary-hover:
    backgroundColor: "{colors.selection}"
  button-disabled:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.disabled}"
  tool-button:
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "6px 10px"
  input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.text}"
    rounded: "{rounded.control}"
    padding: "5px 8px"
  stage-tab:
    backgroundColor: "{colors.chrome}"
    textColor: "{colors.muted}"
    padding: "14px 10px"
  stage-tab-selected:
    backgroundColor: "{colors.chrome}"
    textColor: "{colors.accent}"
    typography: "{typography.stage-selected}"
  page-row-selected:
    backgroundColor: "{colors.selection}"
    textColor: "{colors.text}"
    rounded: "{rounded.page-row}"
  checkbox:
    backgroundColor: "{colors.surface}"
    rounded: "{rounded.checkbox}"
    size: "14px"
  checkbox-checked:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.primary_text}"
---

# Design System: UniScan Archive

## Overview

**Creative North Star: "Archive"**

Archive is the user-approved visual direction for UniScan: warm, orderly and precise.
Paper-adjacent chrome, forest actions and quiet controls frame the document without
competing with its contents. The approved replacement retires the previous cobalt
identity. Real page imagery remains the visual evidence.

This is a native Qt Widgets desktop interface using PySide6 and the Fusion widget
style. PRODUCT.md owns product facts. Archive describes the implemented presentation,
not a new workflow or a promise of additional editing capabilities. Impeccable's
web/iOS/Android platform vocabulary does not cover this Qt desktop; web detectors,
CSS previews and browser checks cannot certify the application.

**Key Characteristics:**

- Warm light surfaces and deep green-charcoal dark surfaces.
- Forest primary actions shared by camera capture and PDF export.
- Compact, more square controls and quiet underlined stage navigation.
- Native system typography and real, untinted page images.
- Theme-aware icons, page states and dual-contour geometry guides.

**Evidence boundary (2026-10-05):** extracted from `archive_tokens()` in
`src/uniscan/ui/qt_tokens.py`, QPalette/QSS in `qt_theme.py`, and the current
`qt_capture.py`, `qt_page_delegate.py`, `qt_icons.py`, `qt_canvas.py` and shell
`qt_app.py`. Source review confirms these definitions, not full platform behavior.
The main worker reports calculated contrast of at least (4.5:1) for all tested text
pairs in both themes, and at least (3:1) for geometry against canvas and scroll grip
against chrome. This is bounded numerical evidence, not a claim about every state
or arbitrary document background. Archive screenshots are actual offscreen Qt
renders with synthetic documents. The final read-only review inspected seven fresh
images and returned SHIP within the four-fix visual scope, with all four fixes
resolved. Main reports actual Qt highlighted-text contrast of (8.78:1) in dark mode
and (7.40:1) in light mode. This scope does not resolve broader workflow findings.
Earlier cobalt captures and test counts do not certify Archive. No
physical-camera, screen-reader, varying-DPI or Linux/macOS execution validation is
claimed here. The [Archive implementation record](docs/qt_archive_design_2026-10-05.md)
reports (78 passed) from `tests/test_qt_app.py`, `tests/test_qt_canvas.py`,
`tests/test_qt_page_delegate.py` and `tests/test_camera_capture.py`, plus scoped Ruff
for the six interface files. This documentation pass references those results;
it does not represent another test run. The prior (46 passed) result is superseded.

Current artifact references: [light editor](docs/images/qt_archive_light_2026-10-05.png),
[dark editor](docs/images/qt_archive_dark_2026-10-05.png),
[narrow editor](docs/images/qt_archive_narrow_2026-10-05.png), and
[light streaming camera](docs/images/qt_archive_camera_2026-10-05.png),
[dark streaming camera](docs/images/qt_archive_camera_dark_2026-10-05.png),
[closed camera](docs/images/qt_archive_camera_closed_2026-10-05.png), and
[advanced camera controls](docs/images/qt_archive_camera_advanced_2026-10-05.png).
These are offscreen widgets with synthetic documents, not physical-camera validation.
For confirmation, camera service and detector fixtures were installed before window
construction, with no hardware calls. Stream labels are fixture data. The renderer
loads installed Segoe UI to populate the Windows offscreen font database; production
retains Qt's system font. Legacy cobalt images remain historical references.

The frontmatter follows the [official DESIGN.md format](https://raw.githubusercontent.com/google-labs-code/design.md/main/docs/spec.md).
It records source values: unprefixed colors are light-theme roles, and `dark-`
prefixes identify the corresponding dark-theme roles. Components describe the light
defaults; native dark rendering substitutes matching roles. The sidecar carries
native Qt metadata and state extensions, without HTML/CSS component demos or a
second primitive source.

## Colors

Warm mineral neutrals carry the workspace; a restrained forest family carries action
and selection. The frontmatter is normative for both palettes.

### Primary

- **Forest action** (`primary`, `primary_hover`, `primary_text`): filled PDF export,
  Capture Page and the existing primary empty-state import action. Dark mode keeps
  the forest base and white foreground, with its own hover shade.
- **Forest accent / pale sage accent** (`accent`, `dark-accent`): active stage text,
  underlines, field focus and secondary-button emphasis. The dark accent is lighter
  than the filled primary; these roles are intentionally distinct.
- **Selection and hover washes** (`selection`, `hover` and dark partners): restrained
  state feedback on controls and page rows.
- **Geometry and contrast edge** (`geometry`, `geometry_edge` and dark partners):
  editable document guides, with an opposing contour around the colored line.

### Neutral

- **Warm paper / green charcoal chrome** (`chrome`, `dark-chrome`): toolbar, tabs,
  page rail, inspector and empty state.
- **Recessed surface** (`surface`, `dark-surface`): fields, disabled actions and
  thumbnail placeholders; it is UI material, not a recoloring of the page.
- **Structural line** (`line`, `dark-line`): panel boundaries, splitters and controls.
- **Ink and supporting text** (`text`, `muted`, `disabled` and dark partners): primary
  copy, secondary labels and unavailable controls. `selected_text` supplies Qt's
  HighlightedText: white on the light-theme forest highlight, deep ink on the
  dark-theme pale sage highlight. It is distinct from white primary-action text.
- **Stone / deep charcoal work surface** (`canvas`, `dark-canvas`): editor and camera
  canvas backgrounds. `canvas_text` supplies canvas messages.
- **Scroll grip** (`scroll`, `dark-scroll`): narrow scrollbar handles.

### Semantic states

`warning` marks page review and `error` marks page errors, with theme-specific
partners. Status text states the meaning; no thumbnail-derived quality score exists.
The page delegate uses explicit muted, warning and error roles for metadata.
Pending-state text remains a blend of accent and text; the selected boundary is
also blended. These derived paints do not introduce fixed primitive tokens.

**The Faithful Image Rule.** Theme colors belong to UI chrome and explicit overlays; do not apply a brand tint, texture or color wash to document pixels.

## Typography

**Body and control font:** Qt's current system font. Keeping the native font is an
intentional choice for this desktop tool. There is no bundled Source Sans family
and no authored web font stack.

The theme raises a positive system default below (10.5 pt) to that base minimum,
once per application. Larger defaults remain intact. This is a base-font policy,
not a universal guarantee for every Qt label. The page delegate separately clamps
page numbers and status to at least (10.5 pt), or (14 px) for a pixel-sized row font,
after deriving its supporting font. Point sizes depend on Qt and display scaling;
no fixed CSS body size is asserted.

### Hierarchy

- **Brand:** `typography.brand`, the toolbar identity.
- **Title:** `typography.title`, stage and capture inspector headings.
- **Panel:** `typography.panel`, page-rail and camera-preview headings.
- **Empty heading:** `typography.empty-heading`, the existing import prompt.
- **Active stage:** `typography.stage-selected`, weight emphasis alongside the
  accent underline; it inherits the native control size.
- **Page name:** native row font in DemiBold; number and status are supporting lines.

QSS specifies heading pixel sizes; the application also sets native heading fonts.
Line height and tracking remain Qt/font metrics rather than fabricated tokens.

**The Native Type Rule.** Preserve the system-font base policy and native text metrics; do not replace them with an unshipped font or a web-only type scale.

## Layout

The current shell has a document toolbar, Workspace/Camera tabs, horizontal stage
navigation and a three-part splitter: page rail, image editor and scrollable stage
inspector. Page selection and stage selection remain independent. This records the
existing composition; Archive does not introduce a new grid.

The window starts at (1360 × 860) with a minimum of (1000 × 680). The rail minimum
is (240 px); the inspector spans (300–360 px); the splitter starts with requested
sizes (260 / 800 / 300). The center stretches. Stage navigation uses Qt scroll
buttons when needed, and inspector forms wrap long rows. These are source settings,
not proof that every smaller desktop or scaling configuration has been verified.

Use the extracted spacing roles for compact controls, group gaps and panel margins.
Rail margins are (16 / 20 / 12 / 12 px), inspector margins (20 / 22 / 20 / 16 px),
and preview toolbar margins (20 / 12 / 16 / 12 px), in left/top/right/bottom order.
Camera layout has (12 px) outer margins, a (16 px) column gap and a (300 px)
scrollable control column. The status bar now has a QSS minimum height of (48 px)
to accommodate its Cancel task control. No web breakpoint or mobile layout is
implemented here.

Page rows are (112 px) high. The delegate uses aspect-preserving preview boxes
(70 × 90 px), compacting to (58 × 80 px) below a row width of (260 px).
This is a local thumbnail rule, not a global responsive breakpoint.

## Elevation & Depth

Authored Archive surfaces use tonal layering and structural lines, with no authored
drop-shadow vocabulary. The document/camera canvas, recessed fields and chrome form
the depth hierarchy. Panel boundaries and page selection add definition without
raised decorative cards. Platform-managed popup or window decoration is outside
these QSS rules.

**The Flat Surface Rule.** Use the existing tonal layers and thin boundaries for hierarchy; do not introduce decorative shadows into the Archive chrome.

## Shapes

Controls are compact and more square: `rounded.control` governs buttons, tool
buttons and fields. `rounded.page-row` is the modest exception for painted page
rows; `rounded.thumbnail` frames missing previews. Checkbox indicators and scroll
grips retain their own extracted radii. Tabs are flat, with a straight underline.

Structural boundaries are (1 px). Button focus uses a (2 px) contour; primary
actions use the primary foreground for focus, other buttons use the accent.
Field focus changes the border color. Geometry handles are circles because they
indicate drag points rather than ordinary controls.

## Components

### Buttons

Quiet native actions gain a forest fill through the shared primary treatment.
`export-primary` is the toolbar's PDF export; `button-primary` is the push-button
treatment used by Capture Page and primary empty-state import. Their paddings and
states come directly from QSS. The camera action has a native minimum widget height
of (42 px); generic push buttons have a content minimum height of (26 px), tool
buttons (24 px), before their surrounding padding and border.

Hover uses the theme's primary hover shade; primary push-button press keeps that
shade. Export's ID-specific rules supply its forest default and hover background;
the general tool-button pressed rule is not a separate export color token. Disabled
primary actions use the recessed surface, disabled text and structural line.
Primary focus is white; secondary focus is accented. Transitions are immediate;
no decorative animation token is implemented.

### Inputs / Fields

Line edits, combos and spin boxes share the recessed surface, structural border,
control radius and `input` padding. Focus shifts the border to the accent. Qt owns
native interaction and text metrics. Combo drop-downs and spin-box up/down controls
reserve (24 px); theme-specific SVG arrows draw at (12 × 8 px). Spin fields reserve
(26 px) right padding. The arrow assets and check asset are declared in package
data and the PyInstaller spec; this is configuration evidence, not a packaged-build
test. There is no extracted error-field variant;
do not infer one from the page-error color.

### Navigation

Workspace/Camera tabs and stage tabs use muted text and a transparent bottom border
at rest. Selection uses accented text and a (2 px) underline. Active stages keep the
chrome background and gain semibold weight; hover adds the quiet hover wash.
Stage navigation does not use a filled primary pill. Keyboard behavior remains
Qt's tab-bar behavior; no mobile navigation is claimed.

### Page rail and thumbnails

The painted row combines a stable number, actual name, real preview and honest
status. Selection uses a wash plus a (1 px) blended accent boundary; hover uses the
theme hover color. Missing or rejected previews use a drawn folded-sheet placeholder.
Supplied previews remain aspect-preserving and untinted, with a neutral black/white
outline at (10% opacity), chosen for the theme.

The decoder accepts bounded preview files, not full source pages. Names and status
are elided within their available space. Keyboard focus is confined to the row
perimeter so its decoration does not wash over the thumbnail. These mechanics are
documented from source; final native focus appearance is part of rendered review.

### Canvas and geometry

Document and camera canvas backgrounds/messages use shared canvas roles. Image
pixels are drawn separately. Geometry guides are painted over the stage input using
the geometry color and contrasting edge: ordinary guides use (2 px) inside (4 px),
baselines use (1 px) inside (3 px). Dashed contours align their gaps. Handles have a
(6 px) drawn radius, grow while dragged and have a (14 px) logical hit radius.
These dimensions do not scale with image zoom.

The existing protected-region tool has an explicit translucent selection overlay;
that overlay is editing feedback, not a theme tint. Experimental camera live-edge
detection now supplies a separate source-coordinate quad to `LiveImageLabel`.
QPainter draws its theme-aware dual contour and circular markers over the fitted
image, clipped to the image bounds. The copied raw frame stays separate and is not
recolored or rasterized with the guide. The linked light/dark streaming-camera
renders show this fixture-backed presentation; they do not validate a real device.

### Icons and checkboxes

Authored outline icons use a (24-unit) drawing space, a (1.7-unit) rounded stroke and
theme-aware normal, active, selected and disabled colors. Primary icons use the
primary foreground. Theme application refreshes registered widget/action icons.
Checkboxes use recessed indicators and forest checked fill with the existing check
asset; preserve native toggle behavior and labels.

### Workflow components

Workflow components added on 2026-10-06 preserve this visual world. A stable preview
feedback row explains an update or failure while retaining the current image. Export
reasons appear near the inspector heading, with a native list dialog leading to the
affected page. Multiple selection hides single-page controls and exposes batch processing,
an explicit settings source and a stage-specific target summary. Camera retake uses a
persistent target label/thumbnail and an explicit cancel action; failed publication shows
retry/discard controls. These are native actions and shared theme tokens, without new
animation, palette or typography primitives.

## Do's and Don'ts

### Do:

- **Do** use the matching Archive theme roles for widgets, painted content and icons.
- **Do** share forest primary styling between camera capture and PDF export.
- **Do** keep stage selection quiet, with accented text and a straight underline.
- **Do** preserve native system typography and the base-font minimum policy.
- **Do** show real untinted previews, honest status text and contrasting geometry contours.
- **Do** distinguish offscreen fixture evidence from physical-device and platform validation.

### Don't:

- **Don't** restore cobalt as the Archive action or selection identity.
- **Don't** claim a bundled Source Sans font, universal label-size floor or web breakpoint system.
- **Don't** tint document imagery with the brand palette or infer quality from thumbnails.
- **Don't** confuse session-only recipe/split-marker Undo with source-image or structural Undo,
  and do not claim a new grid or matrix from this workflow iteration.
- **Don't** certify platform, assistive-technology or camera testing from source review or historical captures.
