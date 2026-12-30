"""Content-box detection and consistent output page layout."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

PAGE_LAYOUT_NONE = "none"
PAGE_LAYOUT_AUTO = "auto"
PAGE_LAYOUT_A4 = "a4"
PAGE_LAYOUT_A5 = "a5"
PAGE_LAYOUT_LETTER = "letter"
FIXED_LAYOUTS = (PAGE_LAYOUT_A4, PAGE_LAYOUT_A5, PAGE_LAYOUT_LETTER)
PAGE_LAYOUT_CHOICES = (PAGE_LAYOUT_NONE, PAGE_LAYOUT_AUTO, *FIXED_LAYOUTS)
HORIZONTAL_ALIGNMENTS = ("left", "center", "right")
VERTICAL_ALIGNMENTS = ("top", "center", "bottom")
DEFAULT_MAX_LAYOUT_PIXELS = 150_000_000
LOW_RESOLUTION_REASON = "low_source_resolution"

_PAGE_SIZE_MM = {
    PAGE_LAYOUT_A4: (210.0, 297.0),
    PAGE_LAYOUT_A5: (148.0, 210.0),
    PAGE_LAYOUT_LETTER: (215.9, 279.4),
}


@dataclass(slots=True, frozen=True)
class ContentBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(slots=True, frozen=True)
class PageLayoutDiagnostics:
    method: str
    applied: bool
    content_box: ContentBox
    content_confidence: float = 0.0
    scale: float = 1.0
    target_width: int = 0
    target_height: int = 0
    reason: str | None = None
    sampling: str = "source"
    effective_dpi: int | None = None

    @property
    def warnings(self) -> tuple[str, ...]:
        if self.reason == LOW_RESOLUTION_REASON:
            return (LOW_RESOLUTION_REASON,)
        if self.effective_dpi is not None and self.effective_dpi < 120 and self.scale > 1.8:
            return (LOW_RESOLUTION_REASON,)
        return ()


def _sample_book(crop: np.ndarray, size: tuple[int, int], scale: float) -> tuple[np.ndarray, str]:
    """Render once. Never infer missing strokes or recolour notes."""
    if size == (crop.shape[1], crop.shape[0]):
        return crop, "source"
    enlarging = scale > 1
    output = cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC if enlarging else cv2.INTER_AREA)
    if 0.72 < scale < 1.65 or crop.dtype != np.uint8 or (crop.ndim == 3 and crop.shape[2] != 3):
        return output, "cubic" if enlarging else "area"
    # Work in overlapping stripes to bound the extra memory at high DPI.
    # Enhance dark strokes only. Equal offsets preserve the colour of notes.
    strength = 0.36 if enlarging else 0.55
    cutoff = 12 if enlarging else 18
    height = size[1]
    previous = output[:0]
    for y in range(0, height, 384):
        end = min(y + 384, height)
        region = np.concatenate((previous, output[y : end + 2]), axis=0)
        offset = len(previous)
        previous = output[max(0, end - 2) : end].copy()
        gray = _gray(region)
        blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
        detail = cv2.subtract(blur, gray)
        # A mild boost after area reduction helps subpixel rules and pencil.
        amount = np.minimum(cv2.convertScaleAbs(detail, alpha=strength), cutoff)
        amount[detail < 4] = 0
        amount = amount[offset : offset + end - y]
        if output.ndim == 3:
            amount = cv2.cvtColor(amount, cv2.COLOR_GRAY2BGR)
        cv2.subtract(output[y:end], amount, dst=output[y:end])
    return output, "detail_upscale" if enlarging else "detail_reduce"


def _gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_content_box(image: np.ndarray) -> tuple[ContentBox, float, str | None]:
    """Find visible document content independently from the physical page boundary."""
    height, width = image.shape[:2]
    full = ContentBox(0, 0, width, height)
    if image.size == 0 or min(height, width) < 20:
        return full, 0.0, "image_too_small"

    gray = _gray(image)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    block = max(21, min(81, (min(height, width) // 16) | 1))
    mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block,
        15,
    )
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: list[tuple[int, int, int, int, int]] = []
    min_area = max(4, int(image.shape[0] * image.shape[1] * 0.000002))
    for index in range(1, count):
        x, y, box_width, box_height, area = (int(value) for value in stats[index])
        if area < min_area:
            continue
        if box_width > width * 0.94 and box_height > height * 0.94:
            continue
        boxes.append((x, y, box_width, box_height, area))
    if not boxes:
        return full, 0.0, "no_content"

    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    padding = max(2, min(height, width) // 200)
    left = max(0, left - padding)
    top = max(0, top - padding)
    right = min(width, right + padding)
    bottom = min(height, bottom + padding)
    ink_ratio = sum(box[4] for box in boxes) / max(1.0, float(width * height))
    confidence = min(1.0, len(boxes) / 20.0) * 0.5 + min(1.0, ink_ratio / 0.03) * 0.5
    return (
        ContentBox(left, top, max(1, right - left), max(1, bottom - top)),
        round(float(confidence), 3),
        None,
    )


def _aligned_offset(extra: int, alignment: str) -> int:
    if alignment in {"left", "top"}:
        return 0
    if alignment in {"right", "bottom"}:
        return extra
    return extra // 2


def _book_box(image: np.ndarray) -> ContentBox:
    """Trim only pure white, retaining even a single pale pencil stroke.

    Limit the crop on sparse pages. A folio, a stamp or a short heading on
    an otherwise empty page must not be enlarged to fill the whole sheet.
    """
    height, width = image.shape[:2]
    white = (255,) * (image.shape[2] if image.ndim == 3 else 1)
    remaining = cv2.bitwise_not(cv2.inRange(image, white, white))
    x, y, w, h = cv2.boundingRect(remaining)
    if not w or not h:
        return ContentBox(0, 0, width, height)
    left = min(x, width // 12)
    top = min(y, height // 12)
    right = max(x + w, width - width // 12)
    bottom = max(y + h, height - height // 12)
    return ContentBox(left, top, right - left, bottom - top)


def _print_center(profile: np.ndarray) -> float:
    """Estimate the centre of a substantial printed block, ignoring isolated marks."""
    size = len(profile)
    mass = np.cumsum(profile, dtype=np.float64)
    if mass[-1] == 0:
        return size / 2
    left, right = np.searchsorted(mass, mass[-1] * np.array([0.01, 0.99]))
    # A short title, a corner seal or a solitary folio belongs in its original
    # position. There is too little evidence to infer the width of the body.
    if right - left < 0.55 * size:
        return size / 2
    return float(np.clip((left + right + 1) / 2, 0.44 * size, 0.56 * size))


def _book_position(crop: np.ndarray, align_x: str, align_y: str) -> tuple[float, float]:
    gray = _gray(crop)
    height, width = gray.shape
    mask = cv2.compare(gray, 180, cv2.CMP_LT)
    if not 0.005 < cv2.countNonZero(mask) / mask.size < 0.45:
        return width / 2, height / 2

    # Cap the influence of heavy rules. Only the centre uses this estimate.
    # Every remaining pixel, including marks outside this block, is placed.
    def center(axis: int, length: int) -> float:
        counts = cv2.reduce(mask, axis, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
        return _print_center(np.minimum(counts, 255 * length * 0.05))

    return (
        center(0, height) if align_x == "center" else width / 2,
        center(1, width) if align_y == "center" else height / 2,
    )


def _is_binary_grayscale(image: np.ndarray) -> bool:
    """Recognize a two-tone uint8 image without allocating a full-size sort buffer."""
    if image.ndim != 2 or image.dtype != np.uint8:
        return False
    histogram = cv2.calcHist([image], [0], None, [256], [0, 256])
    return cv2.countNonZero(histogram) <= 2


@dataclass(frozen=True, slots=True)
class BookBody:
    """Bounds of recurring print for alignment only. Never used as a crop."""

    left: int
    top: int
    width: int
    height: int
    sheet: ContentBox


def measure_book_body(image: np.ndarray) -> BookBody | None:
    """Estimate a substantial portrait text block while ignoring isolated marks."""
    gray = _gray(image)
    h, w = gray.shape
    if not 1.05 < h / w < 2.2 or w < 96:
        return None
    ink = gray < 160
    if not 0.012 < np.mean(ink) < 0.33:
        return None
    # Rows of print must contain more than a few strokes. Ignore isolated
    # rules, gutter lines and folios when estimating the main column bounds.
    rows = ink.sum(axis=1)
    active = (rows > 0.065 * w) & (rows < 0.65 * w)
    if active.sum() < 0.08 * h:
        return None
    cols = np.count_nonzero(ink[active], axis=0)
    xs = np.flatnonzero((cols >= max(3, 0.018 * h)) & (cols < 0.8 * active.sum()))
    ys = np.flatnonzero(active)
    if not xs.size or not ys.size:
        return None
    # Large internal gaps usually mark a title, plate or a separate imprint.
    # These pages must keep their own proportions.
    if np.diff(ys).max(initial=0) > 0.19 * h:
        return None
    # Trim a small fraction of outliers from the estimate, never the pixels.
    left, right = np.percentile(xs, [1, 99]).round().astype(int)
    top, bottom = np.percentile(ys, [1, 99]).round().astype(int)
    if right - left < 0.50 * w or bottom - top < 0.40 * h:
        return None
    return BookBody(
        int(left), int(top), int(right - left + 1), int(bottom - top + 1), _book_box(image)
    )


def book_layout_profiles(
    bodies: list[BookBody | None], method: str, margin_mm: float
) -> list[tuple[float, float] | None]:
    """Share a printable width and top reference across comparable leaves."""
    profiles: list[tuple[float, float] | None] = [None] * len(bodies)
    if method not in _PAGE_SIZE_MM:
        return profiles
    w, h = _PAGE_SIZE_MM[method]
    if min(w, h) <= 2 * margin_mm:
        return profiles
    ratio = (h - 2 * margin_mm) / (w - 2 * margin_mm)
    # Full-sheet fitting sets the ceiling. A single tiny or oversized block
    # must not determine the scale for an entire volume.
    limits = {
        i: min(b.width / b.sheet.width, b.width * ratio / b.sheet.height)
        for i, b in enumerate(bodies)
        if b is not None
    }
    if len(limits) < 2:
        return profiles
    median = float(np.median(list(limits.values())))
    common = {i: limit for i, limit in limits.items() if 0.83 * median <= limit <= 1.17 * median}
    if len(common) < 2:
        return profiles
    # Leave slack for centring and notes. With just two leaves both must fit.
    target = float(np.percentile(list(common.values()), 15 if len(common) > 4 else 0))
    tops = [
        (1 - min(target, common[i]) * b.height / (b.width * ratio)) / 2
        for i, b in enumerate(bodies)
        if b is not None and i in common
    ]
    top = float(np.clip(np.median(tops), 0.0, 0.35))
    for i in common:
        profiles[i] = (target, top)
    return profiles


def auto_resolution_limits(dpi: int) -> tuple[int, int]:
    """Leave pages within 20% of target alone to avoid near-identity interpolation."""
    target = round(_PAGE_SIZE_MM[PAGE_LAYOUT_A5][1] * dpi / 25.4)
    return round(target * 0.8), target


def _auto_resolution(
    image: np.ndarray, dpi: int, max_pixels: int
) -> tuple[np.ndarray, PageLayoutDiagnostics]:
    """Keep the entire frame. Use the long edge of A5 as an enlargement target only."""
    height, width = image.shape[:2]
    long_edge = max(width, height)
    threshold, target = auto_resolution_limits(dpi)
    scale = min(2.0, target / long_edge) if long_edge < threshold else 1.0
    size = round(width * scale), round(height * scale)
    if size[0] * size[1] > max_pixels:
        raise ValueError(f"Auto layout exceeds the safe output limit of {max_pixels:,} pixels.")
    if scale == 1:
        output, sampling = image, "source"
    elif _is_binary_grayscale(image):
        output = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST_EXACT)
        sampling = "nearest"
    else:
        output, sampling = _sample_book(image, size, scale)
    # A capped 2x enlargement can still fall well short of 120 ppi on A5.
    low = scale > 1 and long_edge * 25.4 < 120 * _PAGE_SIZE_MM[PAGE_LAYOUT_A5][1]
    return output, PageLayoutDiagnostics(
        method=PAGE_LAYOUT_AUTO,
        applied=scale > 1,
        content_box=ContentBox(0, 0, width, height),
        scale=round(scale, 6),
        target_width=size[0],
        target_height=size[1],
        sampling=sampling,
        effective_dpi=round(dpi / scale),
        reason=LOW_RESOLUTION_REASON if low else "auto_resolution",
    )


def layout_document_page(
    image: np.ndarray,
    *,
    method: str = PAGE_LAYOUT_NONE,
    dpi: int = 300,
    margin_mm: float = 10.0,
    horizontal_alignment: str = "center",
    vertical_alignment: str = "center",
    max_pixels: int = DEFAULT_MAX_LAYOUT_PIXELS,
    preserve_marks: bool = False,
    book_profile: tuple[float, float] | None = None,
) -> tuple[np.ndarray, PageLayoutDiagnostics]:
    """Place detected content on a standard page with reproducible margins and alignment."""
    normalized = method.strip().lower()
    if normalized not in PAGE_LAYOUT_CHOICES:
        raise ValueError(f"Unsupported page layout: {method}")
    if horizontal_alignment not in HORIZONTAL_ALIGNMENTS:
        raise ValueError(f"Unsupported horizontal alignment: {horizontal_alignment}")
    if vertical_alignment not in VERTICAL_ALIGNMENTS:
        raise ValueError(f"Unsupported vertical alignment: {vertical_alignment}")
    dpi = int(dpi)
    if dpi < 72:
        raise ValueError("Page layout DPI must be >= 72.")
    margin_mm = float(margin_mm)
    if not 0.0 <= margin_mm <= 80.0:
        raise ValueError("Page margin must be between 0 and 80 mm.")

    if normalized == PAGE_LAYOUT_NONE:
        height, width = image.shape[:2]
        return image, PageLayoutDiagnostics(
            method=normalized,
            applied=False,
            content_box=ContentBox(0, 0, width, height),
            target_width=width,
            target_height=height,
            reason="disabled",
        )

    if normalized == PAGE_LAYOUT_AUTO:
        return _auto_resolution(image, dpi, int(max_pixels))

    page_width_mm, page_height_mm = _PAGE_SIZE_MM[normalized]
    target_width = int(round(page_width_mm * dpi / 25.4))
    target_height = int(round(page_height_mm * dpi / 25.4))
    pixel_limit = int(max_pixels)
    if pixel_limit < 1:
        raise ValueError("Maximum output layout pixel count must be positive.")
    target_pixels = target_width * target_height
    if target_pixels > pixel_limit:
        raise ValueError(
            f"{normalized.upper()} layout at {dpi} DPI is {target_width}x{target_height} "
            f"({target_pixels:,} pixels), above the safe output limit of "
            f"{pixel_limit:,} pixels. Reduce output PDF DPI."
        )
    margin_px = int(round(margin_mm * dpi / 25.4))
    available_width = target_width - 2 * margin_px
    available_height = target_height - 2 * margin_px
    if available_width < 1 or available_height < 1:
        raise ValueError("Page margin leaves no printable content area.")

    if preserve_marks:
        content_box, confidence, content_reason = _book_box(image), 1.0, "preserve_marks"
    else:
        content_box, confidence, content_reason = detect_content_box(image)
    crop = image[
        content_box.y : content_box.y + content_box.height,
        content_box.x : content_box.x + content_box.width,
    ]
    height, width = crop.shape[:2]
    cx, cy = width / 2, height / 2
    if preserve_marks:
        cx, cy = _book_position(crop, horizontal_alignment, vertical_alignment)
    # Fit the longer half on each side of the centre. This leaves real blank
    # paper opposite a wide gutter instead of cutting through a marginal note.
    scale = min(
        available_width / (2 * max(cx, width - cx)),
        available_height / (2 * max(cy, height - cy)),
    )
    body = measure_book_body(image) if preserve_marks and book_profile is not None else None
    if body is not None and book_profile is not None:
        # A note may require moving the block away from the nominal centre.
        # Fit the whole non-white sheet before clamping offsets below.
        scale = min(
            available_width * book_profile[0] / body.width,
            available_width / width,
            available_height / height,
        )
        content_reason = "book_matched"
    resized_width = max(1, int(round(crop.shape[1] * scale)))
    resized_height = max(1, int(round(crop.shape[0] * scale)))
    sampling = "source"
    if preserve_marks:
        resized, sampling = _sample_book(crop, (resized_width, resized_height), scale)
    else:
        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        if _is_binary_grayscale(crop):
            interpolation = cv2.INTER_NEAREST
        resized = cv2.resize(crop, (resized_width, resized_height), interpolation=interpolation)

    if image.ndim == 2:
        canvas = np.full((target_height, target_width), 255, dtype=image.dtype)
    else:
        canvas = np.full((target_height, target_width, image.shape[2]), 255, dtype=image.dtype)
    x = margin_px + _aligned_offset(available_width - resized_width, horizontal_alignment)
    y = margin_px + _aligned_offset(available_height - resized_height, vertical_alignment)
    if cx != width / 2:
        x = max(
            margin_px,
            min(round(target_width / 2 - cx * scale), target_width - margin_px - resized_width),
        )
    if cy != height / 2:
        y = max(
            margin_px,
            min(round(target_height / 2 - cy * scale), target_height - margin_px - resized_height),
        )
    if body is not None and book_profile is not None:
        if horizontal_alignment == "center":
            center = body.left - content_box.x + body.width / 2
            x = margin_px + int(
                np.clip(
                    round(available_width / 2 - center * scale), 0, available_width - resized_width
                )
            )
        if vertical_alignment == "center":
            top = body.top - content_box.y
            y = margin_px + int(
                np.clip(
                    round(available_height * book_profile[1] - top * scale),
                    0,
                    available_height - resized_height,
                )
            )
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas, PageLayoutDiagnostics(
        method=normalized,
        applied=True,
        content_box=content_box,
        content_confidence=confidence,
        scale=round(float(scale), 6),
        target_width=target_width,
        target_height=target_height,
        reason=content_reason,
        sampling=sampling,
        effective_dpi=max(1, round(dpi / scale)) if preserve_marks else None,
    )
