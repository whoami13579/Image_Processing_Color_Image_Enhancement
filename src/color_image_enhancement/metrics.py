"""Descriptive no-reference statistics and hue-preservation checks.

There is no ground-truth image for enhancement, so none of these numbers is a quality
score: a larger contrast or entropy can come from noise amplification or false colors.
They describe what changed and are read together with the images.
"""

import math

import numpy as np

from . import enhancement as ops
from .color_space import ACHROMATIC_EPS, circular_difference, hue_from_rgb, rgb_to_hsi

# Rounding each channel by at most 0.5 level moves the chromatic vector
# (x, y) = (R - (G + B) / 2, sqrt(3)/2 (G - B)) by at most 1 level: the projected
# cube [-0.5, 0.5]^3 is a regular hexagon of circumradius 1.
QUANTIZATION_CHROMA_SHIFT = 1.0
# Pixels at least this far from the gray axis (in levels) have |dH| <= arcsin(1/10) = 5.74 deg.
STRONG_CHROMA = 10.0
# Float64 hue arithmetic is accurate to about 1e-11 degrees on these images; anything
# above this tolerance is a genuine hue change, not rounding in the arithmetic.
FLOAT_HUE_TOLERANCE_DEG = 1e-6
# Only absorbs float64 evaluation error of the bound itself (not a hue allowance).
BOUND_SLACK_DEG = 1e-9


def chroma_levels(rgb_levels) -> np.ndarray:
    """rho = |(x, y)|, the distance from the gray axis in the HSI chromatic plane."""
    rgb = np.asarray(rgb_levels, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.sqrt((r - (g + b) / 2.0) ** 2 + 0.75 * (g - b) ** 2)


def hue_degrees(rgb_levels) -> np.ndarray:
    rgb = np.asarray(rgb_levels, dtype=np.float64)
    return hue_from_rgb(rgb[..., 0], rgb[..., 1], rgb[..., 2])


def percent(mask) -> float:
    return float(100.0 * np.count_nonzero(mask) / mask.size)


def hue_report(original, output, output_float=None) -> dict:
    """Describe how the hue of an output differs from the original and test hue invariants.

    All percentages are fractions of every pixel in the image. Pixels whose hue is
    undefined (achromatic) cannot be compared and are reported, not silently counted.

    Without output_float only descriptive statistics of 8-bit output vs. 8-bit original
    are returned. With the pre-quantization float output, two independent per-pixel
    invariants are checked:

    1. Float preservation: |H(float) - H(original)| <= FLOAT_HUE_TOLERANCE_DEG wherever
       both are chromatic. A real hue change fails here regardless of quantization.
    2. Quantization: |H(8-bit) - H(float)| <= arcsin(1 / rho) wherever the float chroma
       rho > 1 level, which is exactly where the rounding bound applies. No global
       tolerance is added, so a wrong rounding step cannot hide behind the float error.
    """
    reference = np.asarray(original, dtype=np.float64)
    actual = np.asarray(output, dtype=np.float64)
    reference_rho = chroma_levels(reference)
    valid = (reference_rho > ACHROMATIC_EPS) & (chroma_levels(actual) > ACHROMATIC_EPS)
    shift = circular_difference(hue_degrees(actual), hue_degrees(reference))
    error = shift[valid]
    report = {
        "compared_pct": percent(valid),
        "mean_deg": float(error.mean()) if error.size else 0.0,
        "p99_deg": ops.percentile(error, 99) if error.size else 0.0,
        "max_deg": float(error.max()) if error.size else 0.0,
        "over_1deg_pct": float(100.0 * np.count_nonzero(error > 1.0) / max(1, error.size)),
    }
    strong = (reference_rho >= STRONG_CHROMA) & (chroma_levels(actual) >= STRONG_CHROMA)
    report["strong_pct"] = percent(strong)
    report["strong_mean_deg"] = float(shift[strong].mean()) if strong.any() else 0.0
    report["strong_max_deg"] = float(shift[strong].max()) if strong.any() else 0.0
    if output_float is None:
        return report

    levels = np.asarray(output_float, dtype=np.float64) * 255.0
    rho = chroma_levels(levels)
    float_hue = hue_degrees(levels)
    float_eligible = (reference_rho > ACHROMATIC_EPS) & (rho > ACHROMATIC_EPS)
    float_error = circular_difference(float_hue, hue_degrees(reference))[float_eligible]
    report["float_compared_pct"] = percent(float_eligible)
    report["float_max_deg"] = float(float_error.max()) if float_error.size else 0.0
    report["float_violations"] = int(np.count_nonzero(float_error > FLOAT_HUE_TOLERANCE_DEG))

    # |delta| <= 1 < rho keeps the quantized pixel chromatic, so its hue is defined.
    bounded = rho > QUANTIZATION_CHROMA_SHIFT
    rounding_error = circular_difference(hue_degrees(actual), float_hue)[bounded]
    allowed = np.degrees(np.arcsin(QUANTIZATION_CHROMA_SHIFT / rho[bounded]))
    report["quantization_compared_pct"] = percent(bounded)
    report["quantization_max_bound_ratio"] = float((rounding_error / allowed).max()) if allowed.size else 0.0
    report["quantization_violations"] = int(np.count_nonzero(rounding_error > allowed + BOUND_SLACK_DEG))
    report["hue_preserved"] = report["float_violations"] == 0 and report["quantization_violations"] == 0
    return report


def entropy(levels_hist) -> float:
    p = levels_hist[levels_hist > 0] / levels_hist.sum()
    return float(-(p * np.log2(p)).sum())


def describe(pixels) -> dict:
    """Intensity, contrast, entropy, saturation, colorfulness, gradient, and clipping."""
    rgb = np.asarray(pixels, dtype=np.float64)
    _, saturation, intensity = rgb_to_hsi(rgb / 255.0)
    levels = intensity * 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    # Hasler & Suesstrunk (2003): M = sigma_rgyb + 0.3 mu_rgyb.
    colorfulness = math.sqrt(rg.var() + yb.var()) + 0.3 * math.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    dx = np.diff(levels, axis=1)[:-1, :]
    dy = np.diff(levels, axis=0)[:, :-1]
    return {
        "mean_intensity": float(levels.mean()),
        "rms_contrast": float(levels.std()),
        "entropy_bits": entropy(ops.histogram(intensity)),
        "mean_saturation": float(saturation.mean()),
        "colorfulness": colorfulness,
        "mean_gradient": float(np.sqrt(dx ** 2 + dy ** 2).mean()),
        "shadow_clip_pct": float(100.0 * np.count_nonzero(np.any(rgb <= 0, axis=-1)) / levels.size),
        "highlight_clip_pct": float(100.0 * np.count_nonzero(np.any(rgb >= 255, axis=-1)) / levels.size),
    }
