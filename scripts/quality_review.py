"""Offline audit of saved proofs. Run from the repository root with Python."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts"
OUT = BASE / "quality-review"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(path)
    return image


def lines(mask):
    """Measure departures from a fitted straight line in units of glyph height."""
    h, w = mask.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, a, b, area = stats[1:].T
    valid = (b >= max(5, h // 220)) & (b < h / 20) & (a < 3 * b) & (area >= 10)
    if valid.sum() < 12:
        return []
    size = int(np.median(b[valid]))
    valid &= (b >= size * 0.55) & (b <= size * 1.65)
    clean = np.zeros_like(mask)
    for left, top, width, height, _ in stats[1:][valid].tolist():
        mid = top + height // 2
        radius = max(1, size // 5)
        clean[mid - radius : mid + radius + 1, left : left + width] = 1
    joined = cv2.dilate(clean, np.ones((1, size * 2), np.uint8))
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(joined)
    ids = labels[(y + b // 2)[valid], x[valid]]
    cx = (x + a / 2)[valid]
    cy = (y + b / 2)[valid]
    scores = []
    for i, (left, top, width, height, _) in enumerate(boxes[1:].tolist(), 1):
        # A curved baseline can span over two glyph heights. For taller tracks
        # check the local scatter to avoid following two neighbouring lines.
        if width < 0.19 * w or height > 2.75 * size:
            continue
        take = ids == i
        if take.sum() < 12:
            continue
        bins = np.clip(((cx[take] - left) * 8 / width).astype(int), 0, 7)
        if len(set(bins)) < 8:
            continue
        if height > 2 * size:
            centers = cy[take]
            if any(np.ptp(np.percentile(centers[bins == k], [20, 80])) > size for k in range(8)):
                continue
        xy = np.array([[np.median(v[take][bins == k]) for k in range(8)] for v in (cx, cy)])
        u, v = xy
        delta = v - np.polyval(np.polyfit(u, v, 1), u)
        top = max(0, top - size // 2)
        height += size
        scores.append((round(float(np.ptp(delta) / size), 3), [left, top, width, height]))
    return sorted(scores, reverse=True)


def ruled_columns(gray):
    """Keep long near-vertical printed rules between columns out of line fits."""
    h, w = gray.shape
    segments = cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return []
    positions = sorted(
        int((x + xx) / 2)
        for x, y, xx, yy in segments.reshape(-1, 4)
        if abs(y - yy) > 0.22 * h and abs(x - xx) < 0.06 * abs(y - yy)
    )
    edges = [0]
    for pos in positions:
        if pos - edges[-1] > 0.017 * w:
            edges.append(pos)
    edges.append(w)
    columns = [(a, b) for a, b in zip(edges, edges[1:]) if b - a >= max(148, 0.10 * w)]
    return columns if len(columns) >= 2 else []


def local_slope(ink):
    """Slope in pixels per 100 px. Reject patches with no clear row direction."""
    h, w = ink.shape
    if not 0.045 <= ink.mean() <= 0.5 or h < w / 4 + 8:
        return None
    scores = []
    for shift in range(-16, 17):
        shear = np.float32([[1, 0, 0], [-shift / 100, 1, shift * w / 200]])
        projected = cv2.warpAffine(ink, shear, (w, h))
        scores.append(projected[w // 10 : -(w // 10)].mean(axis=1).std())
    if max(scores) < max(0.04, 1.09 * np.median(scores)):
        return None
    return int(np.argmax(scores)) - 16


def column_bends(ink, columns):
    """A sloping column is not curved unless the two sides disagree repeatedly."""
    regions = []
    for left, right in columns:
        width = right - left
        inset, strip = int(width * 0.08), int(width * 0.35)
        votes = []
        for band in range(4):
            y = round((0.07 + 0.215 * band) * len(ink))
            height = int(0.215 * len(ink))
            block = ink[y : y + height, left + inset : right - inset]
            weight = np.minimum(1, block.astype(np.float32) / 160)
            a, b = local_slope(weight[:, :strip]), local_slope(weight[:, -strip:])
            if a is not None and b is not None and abs(a - b) >= 10:
                votes.append([left, y, width, height])
        if len(votes) >= 2:
            regions.extend(votes)
    return regions


def text_rows(mask, columns):
    if not columns:
        return lines(mask)
    rows = []
    for left, right in columns:
        for score, (x, y, w, h) in lines(mask[:, left + 4 : right - 4]):
            if w >= 0.56 * (right - left):
                rows.append((score, [x + left + 4, y, w, h]))
    return sorted(rows, reverse=True)


def analyse(image):
    scale = min(1, 1600 / max(image.shape[:2]))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
    mask = (ink >= 24).astype(np.uint8)
    columns = ruled_columns(gray)
    bends = column_bends(ink, columns)
    rows = text_rows(mask, columns)
    faint_rows = rows
    # On dense type, ink halos join neighbouring lines. Retry with stroke cores.
    # Keep measuring faint details on the original contrast image either way.
    if len(rows) < 2:
        cores = text_rows((ink >= 110).astype(np.uint8), columns)
        if len(cores) >= 2:
            rows = cores
            faint_rows = faint_rows + cores
    wave_lines = sum(s >= 0.48 for s, _ in rows)
    faint = []
    for _, box in faint_rows:
        x, y, w, h = box
        region = ink[y : y + h, x : x + w]
        # Require several neighbouring weak strokes, not antialiasing of dark ink.
        for j, patch in enumerate(np.array_split(region, 5, axis=1)):
            values = patch[patch >= 24]
            if values.size >= 32 and np.percentile(values, 95) < 80:
                faint.append([x + j * w // 5, y, w // 5, h])
    # Thin coloured strokes against locally lighter paper. Exclude uniform tints.
    chroma = np.ptp(small, axis=2)
    color = (chroma >= 35) & (ink >= 20)
    # Separate vivid pen-like strokes from paper and ordinary colour fringes.
    vivid = color & (chroma >= 85)
    vivid &= cv2.boxFilter(vivid.astype(np.uint8), -1, (5, 5), normalize=False) >= 8
    return (
        dict(
            lines=len(rows),
            wave_lines=wave_lines,
            column_bends=bends,
            wave=True if bends else (None if len(rows) < 2 else wave_lines >= 2),
            worst=rows[:2],
            faint_regions=len(faint),
            faint_examples=faint[:3],
            color_pixels=int(color.sum()),
            vivid_pixels=int(vivid.sum()),
            color=bool(vivid.sum() >= 40),
            scale=scale,
        ),
        (ink >= 24) & (ink < 80),
        color,
    )


def missing(before, after):
    """Count unmatched pixels allowing one preview pixel of displacement."""
    nearby = cv2.dilate(after.astype(np.uint8), None)
    return int(np.count_nonzero(before & (nearby == 0)))


def inventory(root):
    result = {}
    for group, count in [("photos", 23), ("fresh", 6), ("pages", 21)]:
        items = read(root / group / "review.json")
        if len({r["input"] for r in items}) != count or len(items) != count:
            raise ValueError(group)
        for item in items:
            if not item["pages"]:
                raise ValueError(item)
            for name in item["pages"] + item["drafts"]:
                key = group + "/" + name
                if key in result:
                    raise ValueError(key)
                result[key] = (item["input"], item["review"], name in item["drafts"])
    for row in read(root / "book.json")["pages"]:
        key = f"leaves/page_{row['index']:05}.png"
        result[key] = (row["name"].rsplit(" ", 1)[-1], row["reviewReasons"], False)
    if len(result) != 107 or sum(v[2] for v in result.values()) != 26:
        raise ValueError("Incomplete proof set")
    return result


def validation():
    """Factorial controls independent of the UniScan pipeline and OpenCV test lettering."""
    from itertools import product
    from PIL import Image, ImageDraw, ImageFont

    cases = []
    for size, wave, faint, color in product(
        (18, 24, 30), (False, True), (False, True), (False, True)
    ):
        image = Image.new("RGB", (960, 660), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=size)
        for y in range(45, 600, 55):
            draw.text(
                (40, y),
                "The quick brown fox jumps over the lazy dog 12345",
                font=font,
                fill="#c6c6c6" if faint else "black",
            )
        if color:
            draw.ellipse((35, 40, 180, 85), outline="#c72032", width=4)
        pixels = np.asarray(image)
        if wave:
            y, x = np.indices(pixels.shape[:2], dtype=np.float32)
            pixels = cv2.remap(
                pixels,
                x,
                y + size * 0.55 * np.sin(x / 110),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        metrics = analyse(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))[0]
        cases.append(
            dict(
                size=size,
                expected=dict(wave=wave, faint=faint, color=color),
                actual=dict(
                    wave=metrics["wave"],
                    faint=bool(metrics["faint_regions"]) if metrics["lines"] else None,
                    color=metrics["color"],
                ),
            )
        )
    return cases


def confusion(cases, key):
    counts = dict(tp=0, tn=0, fp=0, fn=0, unknown=0)
    for case in cases:
        truth, result = case["expected"][key], case["actual"][key]
        label = (
            "unknown"
            if result is None
            else ("t" if result == truth else "f") + ("p" if result else "n")
        )
        counts[label] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=BASE / "UniScan-type")
    parser.add_argument("--after", type=Path, default=BASE / "UniScan-compact")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    roots = {"before": args.before, "after": args.after}
    inputs = {v: inventory(p) for v, p in roots.items()}
    if inputs["before"].keys() != inputs["after"].keys():
        raise ValueError("Different outputs")
    records = []
    for key, (source, _, draft) in inputs["before"].items():
        row = dict(file=key, source=source, draft=draft)
        masks = {}
        for v, root in roots.items():
            origin, review, is_draft = inputs[v][key]
            if (source, draft) != (origin, is_draft):
                raise ValueError(key)
            image = load(root / key)
            metrics, weak, color = analyse(image)
            row[v] = dict(metrics, review=review)
            masks[v] = (weak, color)
            if v == "before":
                reference = image
            elif image.shape != reference.shape:
                raise ValueError(key)
            else:
                row["max_channel_delta"] = int(cv2.absdiff(image, reference).max())
        row["weak_missing"] = missing(masks["before"][0], masks["after"][0])
        row["color_missing"] = missing(masks["before"][1], masks["after"][1])
        records.append(row)
    for version, root in roots.items():
        with pdfium.PdfDocument(root / "book.pdf") as doc:
            if len(doc) != 21:
                raise ValueError(root)
            for i in range(len(doc)):
                page = doc[i]
                (obj,) = page.get_objects(filter=[pdfium.raw.FPDF_PAGEOBJ_IMAGE])
                bitmap = obj.get_bitmap()
                pixels = bitmap.to_numpy().copy()
                if pixels.ndim == 2:
                    pixels = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
                key = f"leaves/page_{i + 1:05}.png"
                row = next(r for r in records if r["file"] == key)
                row[version]["pdf_max_delta"] = int(cv2.absdiff(load(root / key), pixels).max())
                page.close()
    controls = {
        p.stem: analyse(load(p))[0] for p in sorted((ROOT / "benchmarks/geometry_v1").glob("*.png"))
    }
    cases = validation()
    scores = {k: confusion(cases, k) for k in ("wave", "faint", "color")}
    (args.output / "results.json").write_text(
        json.dumps(
            dict(controls=controls, validation=cases, confusion=scores, outputs=records),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
