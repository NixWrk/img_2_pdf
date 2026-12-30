"""Shadow and illumination correction as a validated pipeline stage.

Geometry is corrected first, then lighting, which is the order the page
processing controller runs. Like the dewarp stage, a candidate has to prove
itself against measurable evidence — here the lighting diagnostics — or the
page is left as it was.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import cv2
import numpy as np

from uniscan.core.cleanup import LightingDiagnostics, analyze_lighting
from uniscan.core.preprocess import correct_illumination

SHADOW_METHOD_NONE = "none"
SHADOW_METHOD_AUTO = "auto"
SHADOW_METHOD_CLASSICAL = "classical"
SHADOW_METHOD_DOCSHADOW = "docshadow"
SHADOW_METHOD_CHOICES = (
    SHADOW_METHOD_NONE,
    SHADOW_METHOD_AUTO,
    SHADOW_METHOD_CLASSICAL,
    SHADOW_METHOD_DOCSHADOW,
)
DocShadowGain = Callable[[np.ndarray], np.ndarray]

# Below this there is no shadow worth correcting, and running a model would
# only risk flattening a page that is already evenly lit. Measured on the
# shadow diagnostics rather than on unevenness, which stays high on a clean
# page simply because text is dark.
_MIN_SHADOW_FRACTION = 0.02
# A candidate must leave the page measurably more even than it found it.
_REQUIRED_IMPROVEMENT = 0.9
# Correction must not wash the page out: ink has to stay dark and the ink to
# paper separation has to survive. Some clipping is expected while lifting a
# page background, but a large *new* clipped or glare region is destructive.
_MIN_CONTRAST_RATIO = 0.85
_MAX_INK_RISE = 60.0
_MAX_GLARE_FRACTION = 0.08
_MAX_GLARE_RISE = 0.05
_MAX_CLIPPED_FRACTION = 0.20
_MAX_CLIPPED_RISE = 0.10


@dataclass(slots=True, frozen=True)
class ShadowDiagnostics:
    """Explain whether and how the lighting was corrected."""

    method: str
    applied: bool
    selected_method: str = SHADOW_METHOD_NONE
    unevenness_before: float = 0.0
    unevenness_after: float = 0.0
    shadow_before: float = 0.0
    shadow_after: float = 0.0
    glare_after: float = 0.0
    duration_ms: float = 0.0
    reason: str | None = None


def _ink_and_contrast(image: np.ndarray) -> tuple[float, float]:
    """Darkness of the ink and its separation from the paper."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # OpenCV's float32 bin counts are exact up to 2**24 pixels. Recover
    # NumPy's linearly interpolated ranks without partitioning a page copy.
    if gray.dtype == np.uint8 and 0 < gray.size <= 2**24:
        counts = cv2.calcHist([gray], [0], None, [256], [0, 256]).cumsum(dtype=np.int64)
        ranks = np.array([0.05, 0.95]) * (gray.size - 1)
        low = counts.searchsorted(np.floor(ranks), side="right")
        high = counts.searchsorted(np.ceil(ranks), side="right")
        weight = ranks - np.floor(ranks)
        ink, paper = map(
            float,
            np.where(weight < 0.5, low + (high - low) * weight, high - (high - low) * (1 - weight)),
        )
    else:
        ink, paper = map(float, np.percentile(gray, (5, 95)))
    return ink, paper - ink


def _rejection_reason(
    source: np.ndarray,
    candidate: np.ndarray,
    before: LightingDiagnostics,
    after: LightingDiagnostics,
) -> str | None:
    if after.unevenness > before.unevenness * _REQUIRED_IMPROVEMENT:
        return "lighting_not_improved"
    if (
        after.glare_fraction > _MAX_GLARE_FRACTION
        and after.glare_fraction > before.glare_fraction + _MAX_GLARE_RISE
    ):
        return "excessive_glare"
    if (
        after.clipped_pixel_fraction > _MAX_CLIPPED_FRACTION
        and after.clipped_pixel_fraction > before.clipped_pixel_fraction + _MAX_CLIPPED_RISE
    ):
        return "excessive_clipping"
    ink_before, contrast_before = _ink_and_contrast(source)
    ink_after, contrast_after = _ink_and_contrast(candidate)
    if contrast_after < contrast_before * _MIN_CONTRAST_RATIO:
        return "contrast_lost"
    if ink_after > ink_before + _MAX_INK_RISE:
        return "ink_washed_out"
    return None


def _docshadow_candidate(
    image: np.ndarray, *, gain_map: DocShadowGain | None = None
) -> tuple[np.ndarray | None, str | None]:
    """Run the bundled model, or report why it could not be used."""
    # Imported lazily so a missing optional runtime cannot break module import.
    from uniscan.core import docshadow

    if not docshadow.is_available():
        return None, "docshadow_model_unavailable"
    try:
        if gain_map is not None:
            return docshadow.apply_gain_map(image, gain_map(image)), None
        return docshadow.remove_shadows(image), None
    except Exception as exc:  # the stage must stay a safe no-op
        return None, f"docshadow_failed:{type(exc).__name__}"


def normalize_shadow_options(
    strength: float,
    protected_region: tuple[float, float, float, float] | None,
) -> tuple[float, tuple[float, float, float, float] | None]:
    """Validate strength and normalized (left, top, right, bottom) bounds."""
    if isinstance(strength, bool) or not isinstance(strength, (int, float)):
        raise ValueError("Shadow strength must be a finite number between 0 and 1.")
    strength = float(strength)
    if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("Shadow strength must be a finite number between 0 and 1.")
    if protected_region is None:
        return strength, None
    try:
        bounds = np.asarray(protected_region, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Shadow protected region must be normalized rectangle bounds.") from exc
    if (
        bounds.shape != (4,)
        or not np.isfinite(bounds).all()
        or np.any(bounds < 0.0)
        or np.any(bounds > 1.0)
        or bounds[0] >= bounds[2]
        or bounds[1] >= bounds[3]
    ):
        raise ValueError(
            "Shadow protected region must satisfy 0 <= left < right <= 1 "
            "and 0 <= top < bottom <= 1."
        )
    return strength, tuple(float(value) for value in bounds)


def remove_document_shadows(
    image: np.ndarray,
    *,
    method: str = SHADOW_METHOD_NONE,
    strength: float = 1.0,
    protected_region: tuple[float, float, float, float] | None = None,
    docshadow_gain: DocShadowGain | None = None,
) -> tuple[np.ndarray, ShadowDiagnostics]:
    """Blend correction by strength, preserving normalized rectangle bounds.

    The protected region uses (left, top, right, bottom) in the input page.
    Automatic acceptance validates the full candidate before manual blending.
    Diagnostics describe the actual returned pixels.
    """
    strength, protected_region = normalize_shadow_options(strength, protected_region)
    normalized = method.strip().lower()
    if normalized not in SHADOW_METHOD_CHOICES:
        raise ValueError(f"Unsupported shadow removal method: {method}")
    started = time.perf_counter()
    if normalized == SHADOW_METHOD_NONE:
        return image, ShadowDiagnostics(method=normalized, applied=False, reason="disabled")

    before = analyze_lighting(image)

    def finish(
        result: np.ndarray,
        *,
        selected: str,
        after: LightingDiagnostics | None,
        reason: str | None,
    ) -> tuple[np.ndarray, ShadowDiagnostics]:
        if selected != SHADOW_METHOD_NONE:
            if strength != 1.0:
                result = cv2.addWeighted(image, 1.0 - strength, result, strength, 0.0)
            if protected_region is not None:
                left, top, right, bottom = protected_region
                height, width = image.shape[:2]
                result = result.copy()
                x0, x1 = int(np.floor(left * width)), int(np.ceil(right * width))
                y0, y1 = int(np.floor(top * height)), int(np.ceil(bottom * height))
                result[y0:y1, x0:x1] = image[y0:y1, x0:x1]
            if np.array_equal(result, image):
                selected = SHADOW_METHOD_NONE
                reason = "no_pixel_change"
            # Auto already measured the unmodified candidate for acceptance.
            if after is None or strength != 1.0 or protected_region is not None:
                after = analyze_lighting(result)
        measured = after if after is not None else before
        return result, ShadowDiagnostics(
            method=normalized,
            applied=selected != SHADOW_METHOD_NONE,
            selected_method=selected,
            unevenness_before=round(before.unevenness, 6),
            unevenness_after=round(measured.unevenness, 6),
            shadow_before=round(before.shadow_fraction, 6),
            shadow_after=round(measured.shadow_fraction, 6),
            glare_after=round(measured.glare_fraction, 6),
            duration_ms=round((time.perf_counter() - started) * 1000.0, 3),
            reason=reason,
        )

    if strength == 0.0:
        return finish(image.copy(), selected=SHADOW_METHOD_NONE, after=None, reason="zero_strength")
    if protected_region == (0.0, 0.0, 1.0, 1.0):
        return finish(
            image.copy(), selected=SHADOW_METHOD_NONE, after=None, reason="fully_protected"
        )

    if normalized == SHADOW_METHOD_CLASSICAL:
        candidate = correct_illumination(image.copy())
        return finish(
            candidate,
            selected=SHADOW_METHOD_CLASSICAL,
            after=None,
            reason=None,
        )

    detect_shadow = (
        _docshadow_candidate
        if docshadow_gain is None
        else partial(_docshadow_candidate, gain_map=docshadow_gain)
    )
    if normalized == SHADOW_METHOD_DOCSHADOW:
        candidate, failure = detect_shadow(image.copy())
        if candidate is None:
            return finish(image.copy(), selected=SHADOW_METHOD_NONE, after=None, reason=failure)
        return finish(
            candidate,
            selected=SHADOW_METHOD_DOCSHADOW,
            after=None,
            reason=None,
        )

    # Automatic: only act on a page that measurably needs it, prefer the model,
    # and accept a candidate only when the evidence improves.
    if before.shadow_fraction < _MIN_SHADOW_FRACTION:
        return finish(
            image.copy(),
            selected=SHADOW_METHOD_NONE,
            after=None,
            reason="no_shadow_detected",
        )

    reasons: list[str] = []
    candidate, failure = detect_shadow(image.copy())
    if candidate is not None:
        after = analyze_lighting(candidate)
        rejection = _rejection_reason(image, candidate, before, after)
        if rejection is None:
            return finish(candidate, selected=SHADOW_METHOD_DOCSHADOW, after=after, reason=None)
        reasons.append(f"docshadow_rejected:{rejection}")
    elif failure:
        reasons.append(failure)

    del candidate
    fallback = correct_illumination(image.copy())
    after = analyze_lighting(fallback)
    rejection = _rejection_reason(image, fallback, before, after)
    if rejection is None:
        return finish(
            fallback,
            selected=SHADOW_METHOD_CLASSICAL,
            after=after,
            reason=";".join(reasons) or None,
        )
    reasons.append(f"classical_rejected:{rejection}")
    return finish(
        image.copy(),
        selected=SHADOW_METHOD_NONE,
        after=None,
        reason=";".join(reasons),
    )


__all__ = [
    "SHADOW_METHOD_AUTO",
    "SHADOW_METHOD_CHOICES",
    "SHADOW_METHOD_CLASSICAL",
    "SHADOW_METHOD_DOCSHADOW",
    "SHADOW_METHOD_NONE",
    "ShadowDiagnostics",
    "remove_document_shadows",
]
