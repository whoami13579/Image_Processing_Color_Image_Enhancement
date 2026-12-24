"""RGB-space and hue-preserving HSI-space enhancement pipelines."""

from time import perf_counter

import numpy as np

from . import enhancement as ops
from .color_space import HUE_PRESERVING_GAMUTS, as_unit_rgb, fit_gamut, hsi_to_rgb, rgb_to_hsi, to_uint8
from .config import HSIParameters, ImageSettings, IntensityParameters, RGBParameters

METHODS = ("rgb", "hsi")
LABELS = {"original": "Original", "rgb": "RGB-enhanced", "hsi": "HSI-enhanced (H preserved)"}
EXPERIMENTAL_HSI_LABEL = "HSI + per-channel clip (EXPERIMENTAL, H NOT preserved)"


def panel_label(key: str, hsi_gamut: str | None = None) -> str:
    """Only hue-preserving gamut handling may be labeled 'H preserved'."""
    if key == "hsi" and hsi_gamut is not None and hsi_gamut not in HUE_PRESERVING_GAMUTS:
        return EXPERIMENTAL_HSI_LABEL
    return LABELS[key]


def official_hue_problems(gamut: str, hue: dict) -> list[str]:
    """Reasons an HSI result cannot count as an official, hue-preserving homework result."""
    problems = []
    if gamut not in HUE_PRESERVING_GAMUTS:
        problems.append(f"gamut mode {gamut!r} does not preserve hue (use {' or '.join(HUE_PRESERVING_GAMUTS)})")
    if hue.get("float_violations", 1):
        problems.append(f"{hue.get('float_violations', 'unknown')} pixels change hue before quantization")
    if hue.get("quantization_violations", 1):
        problems.append(f"{hue.get('quantization_violations', 'unknown')} pixels exceed the rounding bound")
    return problems


def intensity_chain(x, p: IntensityParameters, *, joint_rgb=False) -> np.ndarray:
    """Percentile stretch -> power law -> histogram equalization (global or CLAHE)."""
    if p.stretch_low > 0 or p.stretch_high < 100:
        x = ops.stretch_joint(x, p.stretch_low, p.stretch_high) if joint_rgb else \
            ops.stretch(x, p.stretch_low, p.stretch_high)
    x = ops.gamma(x, p.gamma)
    if p.equalize == "global":
        x = ops.equalize(x, p.equalize_strength)
    elif p.equalize == "clahe":
        x = (1.0 - p.equalize_strength) * x + p.equalize_strength * ops.clahe(x, p.clip_limit, p.tiles)
    return x


def enhance_rgb_float(rgb, p: RGBParameters) -> np.ndarray:
    """Every stage acts on R, G, and B; inter-channel ratios, and so hue, may change."""
    rgb = ops.white_balance(rgb, p.white_balance)
    if p.stretch_mode == "joint" and (p.stretch_low > 0 or p.stretch_high < 100):
        rgb = ops.stretch_joint(rgb, p.stretch_low, p.stretch_high)
        p = IntensityParameters(gamma=p.gamma, equalize=p.equalize, equalize_strength=p.equalize_strength,
                                clip_limit=p.clip_limit, tiles=p.tiles)
    return np.stack([intensity_chain(rgb[..., c], p) for c in range(3)], axis=-1)


def enhance_hsi_float(rgb, p: HSIParameters) -> tuple[np.ndarray, dict]:
    """Transform I and S only, rebuild RGB from the original H, and fit it into the gamut."""
    hue, saturation, intensity = rgb_to_hsi(rgb)
    new_intensity = intensity_chain(intensity, p)
    new_saturation = ops.scale_saturation(saturation, p.saturation)
    raw = hsi_to_rgb(hue, new_saturation, new_intensity)
    outside = np.any((raw > 1.0 + 1e-12) | (raw < -1e-12), axis=-1)
    fitted = fit_gamut(raw, p.gamut)
    return fitted, {"hue": hue, "saturation": saturation, "intensity": intensity,
                    "new_intensity": new_intensity, "new_saturation": new_saturation,
                    "out_of_gamut_pct": float(100.0 * np.count_nonzero(outside) / outside.size)}


def enhance(pixels, settings: ImageSettings, methods=METHODS) -> tuple[dict, dict, dict]:
    """Return 8-bit results, per-method runtimes in ms, and float diagnostics."""
    rgb = as_unit_rgb(pixels)
    results, timings, diagnostics = {}, {}, {}
    for method in methods:
        start = perf_counter()
        if method == "rgb":
            enhanced = enhance_rgb_float(rgb, settings.rgb)
        elif method == "hsi":
            enhanced, diagnostics["hsi"] = enhance_hsi_float(rgb, settings.hsi)
        else:
            raise ValueError(f"Unknown method {method!r}.")
        results[method] = to_uint8(enhanced)
        timings[method] = 1000.0 * (perf_counter() - start)
        diagnostics[f"{method}_float"] = enhanced
    return results, timings, diagnostics
