"""CLI entrypoint for the unified scanner project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from uniscan.core.lighting import SHADOW_METHOD_CHOICES
from uniscan.diagnostics import diagnostics_json, format_diagnostics, run_diagnostics
from uniscan.io import DEFAULT_MAX_INPUT_PIXELS
from uniscan.tools import (
    DESKEW_METHOD_CHOICES,
    DEWARP_METHOD_CHOICES,
    DEFAULT_QUALITY_BACKENDS,
    BINARIZATION_CHOICES,
    DESPECKLE_CHOICES,
    DETECTOR_POLICY_CHOICES,
    LENS_MODE_CHOICES,
    ORIENTATION_METHOD_CHOICES,
    PAGE_LAYOUT_CHOICES,
    run_batch_pipeline,
    run_crop_benchmark,
    run_geometry_benchmark,
    run_model_tournament,
    run_quality_benchmark,
    summarize_benchmark_results,
    summarize_geometry_report,
    summarize_model_tournament,
    summarize_quality_report,
    validate_quality_baseline,
    validate_geometry_baseline,
    parse_candidate_specs,
)


def main(argv: list[str] | None = None) -> int:
    """Run unified scanner application."""
    parser = argparse.ArgumentParser(
        prog="uniscan",
        description="Open the desktop scanner, convert pages to a PDF, or check this installation.",
    )
    parser.add_argument(
        "--ui", choices=("qt", "tk"), default="qt", help="Desktop frontend (default: portable Qt)."
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print package version and exit.",
    )
    subparsers = parser.add_subparsers(dest="command")

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Check required runtime, optional models, storage, and optionally a camera.",
    )
    doctor_parser.add_argument("--camera", action="store_true", help="Open and read camera 0.")
    doctor_parser.add_argument("--camera-index", type=int, default=0)
    doctor_parser.add_argument(
        "--gui-runtime",
        action="store_true",
        help="Verify the Qt workspace using a temporary session.",
    )
    doctor_parser.add_argument("--json", action="store_true", help="Write machine-readable JSON.")

    replay_parser = subparsers.add_parser(
        "replay-session",
        help="Reprocess committed GUI recipes and verify every page against its saved fingerprint.",
    )
    replay_parser.add_argument("--session", required=True, type=Path, help="Saved autosave.json.")
    replay_parser.add_argument(
        "--images-dir",
        "--output",
        required=True,
        type=Path,
        help="New directory for verified PNGs.",
    )

    convert_parser = subparsers.add_parser(
        "convert",
        help="Process image/PDF inputs and write one merged PDF.",
    )
    convert_parser.add_argument(
        "--input",
        required=True,
        nargs="+",
        type=Path,
        help="One or more image/PDF files or folders.",
    )
    convert_parser.add_argument("--output", required=True, type=Path, help="Output PDF path.")
    convert_parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Also write processed page images to this directory.",
    )
    convert_parser.add_argument(
        "--image-format",
        choices=("png", "jpg", "jpeg", "webp", "tif", "tiff"),
        default="png",
        help="Format used with --images-dir.",
    )
    convert_parser.add_argument(
        "--mode",
        choices=LENS_MODE_CHOICES,
        default="none",
        help="Optional cleanup. Book evens paper, removes binding edges and defaults to A5.",
    )
    convert_parser.add_argument(
        "--backend",
        choices=DETECTOR_POLICY_CHOICES,
        default="auto",
        help="Document detector policy.",
    )
    convert_parser.add_argument(
        "--strict-detect",
        action="store_true",
        help="Fail when a page boundary cannot be detected.",
    )
    convert_parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="JSON report path (default: <output>.report.json).",
    )
    convert_parser.add_argument(
        "--uvdoc-cache",
        type=Path,
        default=None,
        help="Optional cache directory for PaddleOCR UVDoc weights.",
    )
    convert_parser.add_argument(
        "--pdf-dpi",
        type=int,
        default=300,
        help="Compatibility default for both PDF DPI roles (300).",
    )
    convert_parser.add_argument(
        "--input-pdf-dpi",
        type=int,
        default=None,
        help="DPI used to rasterize input PDF pages; overrides --pdf-dpi.",
    )
    convert_parser.add_argument(
        "--output-pdf-dpi",
        type=int,
        default=None,
        help="Physical DPI used for layout and PDF export; overrides --pdf-dpi.",
    )
    convert_parser.add_argument(
        "--pdf-jpeg-quality",
        type=int,
        default=0,
        help="JPEG quality embedded in PDF (1-100; default 0 keeps lossless PNG).",
    )
    convert_parser.add_argument(
        "--max-input-pixels",
        type=int,
        default=DEFAULT_MAX_INPUT_PIXELS,
        help="Fail-closed pixel limit for every raster, TIFF, or rendered PDF page.",
    )
    detection_group = convert_parser.add_mutually_exclusive_group()
    detection_group.add_argument(
        "--detect",
        dest="detect_document",
        action="store_true",
        default=False,
        help="Detect document boundaries and apply perspective correction.",
    )
    detection_group.add_argument(
        "--no-detect",
        dest="detect_document",
        action="store_false",
        help="Compatibility alias for the safe default (detection disabled).",
    )
    convert_parser.add_argument(
        "--two-page",
        action="store_true",
        help="Split book spreads into left and right pages.",
    )
    convert_parser.add_argument(
        "--illumination-correction",
        action="store_true",
        help="Deprecated alias for --shadow classical.",
    )
    convert_parser.add_argument(
        "--orientation",
        choices=ORIENTATION_METHOD_CHOICES,
        default="none",
        help="Auto-detect or force a clockwise 90/180/270 page rotation.",
    )
    convert_parser.add_argument(
        "--deskew",
        choices=DESKEW_METHOD_CHOICES,
        default="none",
        help="Correct small page rotation after boundary detection.",
    )
    convert_parser.add_argument(
        "--deskew-angle",
        type=float,
        default=None,
        help="Exact angle in degrees for --deskew manual (within +/-20).",
    )
    convert_parser.add_argument(
        "--dewarp",
        choices=DEWARP_METHOD_CHOICES,
        default="none",
        help="Correct local page waves independently from boundary detection.",
    )
    convert_parser.add_argument(
        "--auto-dewarp-uvdoc",
        action="store_true",
        help="Allow --dewarp auto to use optional PaddleOCR unwarping (initializes its cache).",
    )
    convert_parser.add_argument(
        "--no-auto-dewarp-page-model",
        dest="auto_dewarp_uvdoc_grid",
        action="store_false",
        help="Keep --dewarp auto on text lines only, without the bundled UVDoc page model.",
    )
    convert_parser.add_argument(
        "--shadow",
        choices=SHADOW_METHOD_CHOICES,
        default="none",
        help="Even out page lighting after geometry correction.",
    )
    convert_parser.add_argument(
        "--page-layout",
        choices=PAGE_LAYOUT_CHOICES,
        default=None,
        help="Paper size (A5 for book, otherwise none). Auto enlarges small pages up to 2x "
        "toward 210 mm at output DPI and keeps larger pages intact. None keeps all dimensions.",
    )
    convert_parser.add_argument(
        "--page-margin-mm",
        type=float,
        default=10.0,
        help="Uniform margin for standard page layout.",
    )
    convert_parser.add_argument(
        "--align-x",
        choices=("left", "center", "right"),
        default="center",
        help="Horizontal content alignment on a standard page.",
    )
    convert_parser.add_argument(
        "--align-y",
        choices=("top", "center", "bottom"),
        default="center",
        help="Vertical content alignment on a standard page.",
    )
    convert_parser.add_argument(
        "--binarization",
        choices=BINARIZATION_CHOICES,
        default="none",
        help="Document binarization algorithm.",
    )
    convert_parser.add_argument(
        "--binarization-window",
        type=int,
        default=31,
        help="Local window for Sauvola/Wolf (even values are rounded up).",
    )
    convert_parser.add_argument(
        "--binarization-k",
        type=float,
        default=None,
        help="Optional Sauvola/Wolf coefficient from 0 to 1.",
    )
    convert_parser.add_argument(
        "--despeckle",
        choices=DESPECKLE_CHOICES,
        default="none",
        help="Remove only isolated specks at the selected strength.",
    )
    convert_parser.add_argument(
        "--lighting-diagnostics",
        action="store_true",
        help="Measure shadows, possible glare, and clipped pixels in the JSON report.",
    )
    convert_parser.add_argument(
        "--stage-cache-dir",
        type=Path,
        default=None,
        help="Optional persistent cache for post-detection processing stages.",
    )
    convert_parser.add_argument(
        "--stage-cache-max-mb",
        type=int,
        default=512,
        help="Maximum persistent stage-cache size in MiB.",
    )

    benchmark_parser = subparsers.add_parser(
        "benchmark-crop",
        help="Compare crop backends on one input folder and write one PDF per backend.",
    )
    benchmark_parser.add_argument("--input", required=True, type=Path, help="Input folder path.")
    benchmark_parser.add_argument("--output", required=True, type=Path, help="Output folder path.")
    benchmark_parser.add_argument(
        "--pdf-dpi",
        type=int,
        default=300,
        help="Target DPI for generated PDFs.",
    )
    benchmark_parser.add_argument(
        "--backends",
        nargs="+",
        default=None,
        help="Backend names to run. Defaults to cv_hybrid.",
    )
    benchmark_parser.add_argument(
        "--scanner-root",
        type=Path,
        default=None,
        help="Optional root directory for vendored camscan backend.",
    )
    benchmark_parser.add_argument(
        "--uvdoc-cache",
        type=Path,
        default=None,
        help="Optional cache directory for PaddleOCR UVDoc weights.",
    )

    quality_parser = subparsers.add_parser(
        "benchmark-quality",
        help="Measure crop success, corner error, latency, and fallback rate.",
    )
    quality_parser.add_argument("--input", required=True, type=Path, help="Corpus folder.")
    quality_parser.add_argument("--output", required=True, type=Path, help="JSON report path.")
    quality_parser.add_argument(
        "--backends",
        nargs="+",
        default=list(DEFAULT_QUALITY_BACKENDS),
        help="Detector backends to measure.",
    )
    quality_parser.add_argument(
        "--corner-tolerance",
        type=float,
        default=0.08,
        help="Maximum mean corner error as an image-diagonal ratio.",
    )
    quality_parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional committed threshold file; regressions return exit code 2.",
    )
    quality_parser.add_argument(
        "--scanner-root",
        type=Path,
        default=None,
        help="Optional root directory for a vendored camscan backend.",
    )
    quality_parser.add_argument(
        "--uvdoc-cache",
        type=Path,
        default=None,
        help="Optional cache directory for PaddleOCR UVDoc weights.",
    )

    geometry_parser = subparsers.add_parser(
        "benchmark-geometry",
        help="Measure orientation, deskew, dewarp quality, and latency.",
    )
    geometry_parser.add_argument("--input", required=True, type=Path, help="Corpus folder.")
    geometry_parser.add_argument("--output", required=True, type=Path, help="JSON report path.")
    geometry_parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional committed threshold file; regressions return exit code 2.",
    )

    model_parser = subparsers.add_parser(
        "benchmark-models",
        help="Rank precomputed outputs from any document model against paired references.",
    )
    model_parser.add_argument("--input", required=True, type=Path, help="Paired corpus folder.")
    model_parser.add_argument("--output", required=True, type=Path, help="JSON report path.")
    model_parser.add_argument(
        "--candidate",
        required=True,
        action="append",
        help="Candidate as NAME=OUTPUT_DIR; repeat for every model.",
    )
    model_parser.add_argument(
        "--tesseract",
        default=None,
        help="Tesseract executable; requires --ocr-subset and records the exact version.",
    )
    model_parser.add_argument(
        "--tesseract-language",
        default=None,
        help="Optional Tesseract language passed as -l (default uses the engine default).",
    )
    model_parser.add_argument(
        "--ocr-subset",
        default=None,
        help="Named OCR subset from the imported benchmark manifest.",
    )

    experiment_parser = subparsers.add_parser(
        "experiment", help="Run isolated model/approach comparisons and create blind review."
    )
    from uniscan.tools.experiment_runner import PROFILES

    experiment_parser.add_argument(
        "--input", type=Path, required=True, help="Paired corpus directory."
    )
    experiment_parser.add_argument(
        "--output", type=Path, required=True, help="New empty experiment directory."
    )
    experiment_parser.add_argument("--profile", action="append", choices=list(PROFILES), default=[])
    experiment_parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Already generated outputs from an external model.",
    )
    experiment_parser.add_argument("--review-seed", type=int, default=0)

    corpus_parser = subparsers.add_parser(
        "experiment-corpus", help="Generate paired synthetic lighting preservation controls."
    )
    corpus_parser.add_argument("--output", type=Path, required=True)
    corpus_parser.add_argument("--seed", type=int, default=20261003)
    corpus_parser.add_argument("--task", choices=["lighting", "restoration"], default="lighting")

    review_parser = subparsers.add_parser(
        "experiment-review", help="Validate exported blind human ratings."
    )
    review_parser.add_argument("--input", type=Path, required=True, help="Exported review JSON.")
    review_parser.add_argument("--key", type=Path, required=True, help="Bound answer-key JSON.")

    photos = subparsers.add_parser(
        "photo-book", help="Experimental proofs of open books photographed against a background."
    )
    photos.add_argument(
        "--input", type=Path, nargs="+", required=True, help="Camera photos in reading order."
    )
    photos.add_argument(
        "--output", type=Path, required=True, help="New folder for PNG pages, review notes and PDF."
    )
    photos.add_argument(
        "--placed",
        action="store_true",
        help="Finish already placed 300 dpi scans, preserving page geometry.",
    )
    photos.add_argument(
        "--relevel",
        action="store_true",
        help="With --placed, check tilt and curvature on both axes inside clear margins.",
    )

    args = parser.parse_args(argv)
    if args.version:
        from uniscan import __version__

        print(__version__)
        return 0
    if args.command == "replay-session":
        from uniscan.tools.session_replay import replay_session

        try:
            count = replay_session(args.session, args.images_dir)
        except (ValueError, RuntimeError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"Verified and wrote {count} pages to {args.images_dir}")
        return 0
    if args.command == "photo-book":
        from uniscan.tools.photo_proofs import photo_proofs

        try:
            count = photo_proofs(args.input, args.output, placed=args.placed, relevel=args.relevel)
        except (ValueError, RuntimeError, OSError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"Wrote {count} proof pages. Review against the original photos before use.")
        return 0
    if args.command == "doctor":
        report = run_diagnostics(
            check_camera=args.camera,
            check_gui_runtime=args.gui_runtime,
            camera_index=args.camera_index,
        )
        print(diagnostics_json(report) if args.json else format_diagnostics(report))
        return 0 if report.ok else 1
    if args.command == "convert":
        try:
            result = run_batch_pipeline(
                inputs=args.input,
                output_pdf=args.output,
                images_dir=args.images_dir,
                image_format=args.image_format,
                report_path=args.report,
                pdf_dpi=args.pdf_dpi,
                input_pdf_dpi=args.input_pdf_dpi,
                output_pdf_dpi=args.output_pdf_dpi,
                pdf_jpeg_quality=args.pdf_jpeg_quality,
                max_input_pixels=args.max_input_pixels,
                detect_document=args.detect_document,
                detector_policy=args.backend,
                strict_detect=args.strict_detect,
                two_page_mode=args.two_page,
                lens_mode=args.mode,
                illumination_correction=args.illumination_correction,
                orientation_method=args.orientation,
                deskew_method=args.deskew,
                deskew_angle_degrees=args.deskew_angle,
                dewarp_method=args.dewarp,
                auto_dewarp_uvdoc=args.auto_dewarp_uvdoc,
                auto_dewarp_uvdoc_grid=args.auto_dewarp_uvdoc_grid,
                shadow_method=args.shadow,
                page_layout=args.page_layout,
                page_margin_mm=args.page_margin_mm,
                horizontal_alignment=args.align_x,
                vertical_alignment=args.align_y,
                binarization_method=args.binarization,
                binarization_window=args.binarization_window,
                binarization_k=args.binarization_k,
                despeckle_strength=args.despeckle,
                lighting_diagnostics=args.lighting_diagnostics,
                stage_cache_dir=args.stage_cache_dir,
                stage_cache_max_mb=args.stage_cache_max_mb,
                uvdoc_cache_home=args.uvdoc_cache,
                on_progress=lambda current, total, name: print(
                    f"Processed input {current}/{total}: {name}",
                    flush=True,
                ),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"uniscan: error: {exc}", file=sys.stderr)
            return 2
        print(
            f"Wrote {result.total_pages} page(s) to {result.output_pdf} "
            f"(detected {result.detected_pages}/{result.total_pages}, "
            f"needs review {result.review_pages})."
        )
        if result.image_outputs:
            print(f"Wrote {len(result.image_outputs)} image(s) to {args.images_dir}.")
        print(f"Report: {result.report_path}")
        return 0
    if args.command == "benchmark-crop":
        results = run_crop_benchmark(
            input_dir=args.input,
            output_dir=args.output,
            backends=tuple(args.backends) if args.backends else None,
            pdf_dpi=args.pdf_dpi,
            scanner_root=args.scanner_root,
            uvdoc_cache_home=args.uvdoc_cache,
        )
        print(summarize_benchmark_results(results))
        return 0 if any(result.output_pdf is not None for result in results) else 1
    if args.command == "benchmark-quality":
        try:
            report = run_quality_benchmark(
                corpus_dir=args.input,
                output_path=args.output,
                backends=tuple(args.backends),
                corner_tolerance_ratio=args.corner_tolerance,
                scanner_root=args.scanner_root,
                uvdoc_cache_home=args.uvdoc_cache,
            )
            print(summarize_quality_report(report))
            if args.baseline is not None:
                failures = validate_quality_baseline(report, args.baseline)
                if failures:
                    print("Quality baseline regressions:", file=sys.stderr)
                    for failure in failures:
                        print(f"- {failure}", file=sys.stderr)
                    return 2
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"uniscan: error: {exc}", file=sys.stderr)
            return 2
        return 0 if any(result.error is None for result in report.backends) else 1
    if args.command == "benchmark-geometry":
        try:
            report = run_geometry_benchmark(corpus_dir=args.input, output_path=args.output)
            print(summarize_geometry_report(report))
            if args.baseline is not None:
                failures = validate_geometry_baseline(report, args.baseline)
                if failures:
                    print("Geometry baseline regressions:", file=sys.stderr)
                    for failure in failures:
                        print(f"- {failure}", file=sys.stderr)
                    return 2
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"uniscan: error: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command in {"experiment", "experiment-corpus", "experiment-review"}:
        try:
            if args.command == "experiment-corpus":
                from uniscan.tools.experiment_corpus import generate_experiment_corpus
                from uniscan.tools.restoration_corpus import generate_restoration_corpus

                generator = (
                    generate_restoration_corpus
                    if args.task == "restoration"
                    else generate_experiment_corpus
                )
                print(generator(args.output, seed=args.seed))
            elif args.command == "experiment-review":
                from uniscan.tools.experiment_review import validate_review

                review = validate_review(args.input, args.key)
                print(
                    f"Validated {len(review['votes'])} human ratings; this does not change a model default."
                )
            else:
                import json
                from uniscan.tools.experiment_runner import run_experiment

                path = run_experiment(
                    corpus_dir=args.input,
                    output_dir=args.output,
                    profiles=args.profile,
                    external_candidates=parse_candidate_specs(args.candidate)
                    if args.candidate
                    else {},
                    review_seed=args.review_seed,
                    on_progress=lambda current, total, case_id: print(
                        f"{current}/{total}: {case_id}", flush=True
                    ),
                )
                print(path)
                payload = json.loads(path.read_text(encoding="utf-8"))
                return 1 if payload["failures"] or payload["metricWinner"] is None else 0
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"uniscan: error: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "benchmark-models":
        try:
            report = run_model_tournament(
                corpus_dir=args.input,
                output_path=args.output,
                candidates=parse_candidate_specs(args.candidate),
                tesseract_executable=args.tesseract,
                tesseract_language=args.tesseract_language,
                ocr_subset=args.ocr_subset,
            )
            print(summarize_model_tournament(report))
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"uniscan: error: {exc}", file=sys.stderr)
            return 2
        return 0 if report.winner is not None else 1
    from uniscan.ui import run_app

    return run_app(frontend="tk") if args.ui == "tk" else run_app()


if __name__ == "__main__":
    raise SystemExit(main())
