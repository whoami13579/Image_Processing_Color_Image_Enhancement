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


def chroma_levels(rgb_levels) -> np.ndarray:
    """rho = |(x, y)|, the distance from the gray axis in the HSI chromatic plane."""
    rgb = np.asarray(rgb_levels, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.sqrt((r - (g + b) / 2.0) ** 2 + 0.75 * (g - b) ** 2)


def hue_degrees(rgb_levels) -> np.ndarray:
    rgb = np.asarray(rgb_levels, dtype=np.float64)
    return hue_from_rgb(rgb[..., 0], rgb[..., 1], rgb[..., 2])


def hue_report(original, output, output_float=None) -> dict:
    """Compare the hue of an 8-bit output with the hue of the 8-bit original.

    Pixels where either image is achromatic (hue undefined) are excluded. When the
    pre-quantization float output is supplied, each pixel is also checked against the
    rounding bound |dH| <= arcsin(1 / rho), with rho the float output chroma in levels.
    """
    reference = np.asarray(original, dtype=np.float64)
    actual = np.asarray(output, dtype=np.float64)
    valid = (chroma_levels(reference) > ACHROMATIC_EPS) & (chroma_levels(actual) > ACHROMATIC_EPS)
    error = circular_difference(hue_degrees(actual), hue_degrees(reference))[valid]
    report = {
        "compared_pct": float(100.0 * np.count_nonzero(valid) / valid.size),
        "mean_deg": float(error.mean()) if error.size else 0.0,
        "p99_deg": ops.percentile(error, 99) if error.size else 0.0,
        "max_deg": float(error.max()) if error.size else 0.0,
        "over_1deg_pct": float(100.0 * np.count_nonzero(error > 1.0) / max(1, error.size)),
    }
    strong = (chroma_levels(reference) >= STRONG_CHROMA) & (chroma_levels(actual) >= STRONG_CHROMA)
    strong_error = circular_difference(hue_degrees(actual), hue_degrees(reference))[strong]
    report["strong_pct"] = float(100.0 * np.count_nonzero(strong) / valid.size)
    report["strong_mean_deg"] = float(strong_error.mean()) if strong_error.size else 0.0
    report["strong_max_deg"] = float(strong_error.max()) if strong_error.size else 0.0
    if output_float is not None:
        levels = np.asarray(output_float, dtype=np.float64) * 255.0
        rho = chroma_levels(levels)
        chromatic = (chroma_levels(reference) > ACHROMATIC_EPS) & (rho > ACHROMATIC_EPS)
        float_error = circular_difference(hue_degrees(levels), hue_degrees(reference))[chromatic]
        report["float_max_deg"] = float(float_error.max()) if float_error.size else 0.0
        bounded = valid & (rho > QUANTIZATION_CHROMA_SHIFT)
        allowed = np.degrees(np.arcsin(QUANTIZATION_CHROMA_SHIFT / rho[bounded]))
        measured = circular_difference(hue_degrees(actual), hue_degrees(reference))[bounded]
        report["bounded_pct"] = float(100.0 * np.count_nonzero(bounded) / valid.size)
        report["bound_violations"] = int(np.count_nonzero(measured > allowed + report["float_max_deg"] + 1e-7))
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
