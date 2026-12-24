"""Manual RGB <-> HSI conversion (Gonzalez & Woods, Section 6.2) and hue-safe gamut mapping.

All arrays are float64 with RGB, S, and I in [0, 1] and H in degrees [0, 360).
Only elementary NumPy arithmetic and trigonometric functions are used.
"""

import numpy as np

# Below this chroma (in [0, 1] RGB units) a pixel is treated as gray and its
# hue is undefined; H is then reported as 0 by convention.
ACHROMATIC_EPS = 1e-10
GAMUT_MODES = ("desaturate", "scale", "clip")
# Only these keep H unchanged; "clip" is an experimental counterexample and is never
# accepted for official homework results.
HUE_PRESERVING_GAMUTS = ("desaturate", "scale")


def as_unit_rgb(pixels) -> np.ndarray:
    """Convert an 8-bit H x W x 3 array to float64 RGB in [0, 1]."""
    array = np.asarray(pixels)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("Expected an H x W x 3 RGB array.")
    return array.astype(np.float64) / 255.0


def to_uint8(rgb) -> np.ndarray:
    """Clip to [0, 1] and quantize with round-half-up, the inverse of as_unit_rgb."""
    scaled = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0) * 255.0
    return np.floor(scaled + 0.5).astype(np.uint8)


def hue_from_rgb(r, g, b) -> np.ndarray:
    """Return the HSI hue in degrees.

    The textbook form is theta = arccos{0.5[(R-G)+(R-B)] / sqrt[(R-G)^2 + (R-B)(G-B)]},
    with H = theta when B <= G and 360 - theta otherwise. Writing
    x = 0.5[(R-G)+(R-B)] and y = (sqrt(3)/2)(G-B) gives x^2 + y^2 = (R-G)^2 + (R-B)(G-B),
    so cos(theta) = x / sqrt(x^2 + y^2) and the B <= G test is y >= 0. The same
    angle is therefore atan2(y, x), which avoids the arccos loss of precision
    near 0 and 180 degrees and needs no explicit branch or argument clamping.
    """
    x = 0.5 * ((r - g) + (r - b))
    y = (np.sqrt(3.0) / 2.0) * (g - b)
    hue = np.degrees(np.arctan2(y, x))
    hue = np.where(hue < 0.0, hue + 360.0, hue)
    # atan2 can return exactly 360 - tiny -> 360.0 after rounding; keep [0, 360).
    hue = np.where(hue >= 360.0, hue - 360.0, hue)
    chroma = np.sqrt(x * x + y * y)
    return np.where(chroma > ACHROMATIC_EPS, hue, 0.0)


def hue_textbook(r, g, b) -> np.ndarray:
    """Literal arccos formula, kept for verification of hue_from_rgb."""
    numerator = 0.5 * ((r - g) + (r - b))
    denominator = np.sqrt((r - g) ** 2 + (r - b) * (g - b))
    safe = np.where(denominator > ACHROMATIC_EPS, denominator, 1.0)
    theta = np.degrees(np.arccos(np.clip(numerator / safe, -1.0, 1.0)))
    hue = np.where(b <= g, theta, 360.0 - theta)
    hue = np.where(hue >= 360.0, hue - 360.0, hue)
    return np.where(denominator > ACHROMATIC_EPS, hue, 0.0)


def rgb_to_hsi(rgb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """H in degrees, S and I in [0, 1].

    I = (R + G + B) / 3 and S = 1 - 3 min(R, G, B) / (R + G + B).
    Black (R + G + B = 0) has S = 0, and gray (R = G = B) has H = 0.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    total = r + g + b
    intensity = total / 3.0
    smallest = np.minimum(np.minimum(r, g), b)
    safe_total = np.where(total > 0.0, total, 1.0)
    saturation = np.where(total > 0.0, 1.0 - 3.0 * smallest / safe_total, 0.0)
    saturation = np.clip(saturation, 0.0, 1.0)  # remove -1e-17 style rounding residue
    hue = hue_from_rgb(r, g, b)
    hue = np.where(saturation > 0.0, hue, 0.0)
    return hue, saturation, intensity


def hsi_to_rgb(hue, saturation, intensity) -> np.ndarray:
    """Sector formulas; results may leave [0, 1] when S and I are not jointly in gamut.

    RG sector (0 <= H < 120):  B = I(1 - S), R = I[1 + S cos H / cos(60 - H)], G = 3I - (R + B)
    GB sector (120 <= H < 240): use H - 120 and R = I(1 - S), G = ..., B = 3I - (R + G)
    BR sector (240 <= H < 360): use H - 240 and G = I(1 - S), B = ..., R = 3I - (G + B)
    cos(60 - H') >= 0.5 within a sector, so the division is always well conditioned.
    """
    hue = np.mod(np.asarray(hue, dtype=np.float64), 360.0)
    saturation = np.asarray(saturation, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    sector = np.minimum((hue // 120.0).astype(np.int64), 2)
    local = np.radians(hue - 120.0 * sector)
    low = intensity * (1.0 - saturation)
    high = intensity * (1.0 + saturation * np.cos(local) / np.cos(np.radians(60.0) - local))
    third = 3.0 * intensity - (low + high)
    # Each sector assigns (low, high, third) to a cyclic rotation of (B, R, G).
    r = np.choose(sector, (high, low, third))
    g = np.choose(sector, (third, high, low))
    b = np.choose(sector, (low, third, high))
    return np.stack((r, g, b), axis=-1)


def fit_gamut(rgb, mode: str = "desaturate") -> np.ndarray:
    """Bring HSI->RGB output into [0, 1]^3.

    * desaturate: move each out-of-gamut pixel toward its gray (I, I, I) along the
      chroma direction. Hue and intensity are unchanged; only S decreases.
    * scale: multiply the pixel by 1 / max(R, G, B). Hue and S are unchanged; I decreases.
    * clip: clamp each channel independently. This generally changes hue and is
      provided only to demonstrate the problem.
    """
    if mode not in GAMUT_MODES:
        raise ValueError(f"Gamut mode must be one of {', '.join(GAMUT_MODES)}.")
    rgb = np.asarray(rgb, dtype=np.float64)
    if mode == "clip":
        return np.clip(rgb, 0.0, 1.0)
    if mode == "scale":
        peak = rgb.max(axis=-1, keepdims=True)
        factor = np.where(peak > 1.0, 1.0 / np.where(peak > 1.0, peak, 1.0), 1.0)
        return np.clip(rgb * factor, 0.0, 1.0)
    intensity = np.clip(rgb.mean(axis=-1, keepdims=True), 0.0, 1.0)
    chroma = rgb - rgb.mean(axis=-1, keepdims=True)
    top, bottom = chroma.max(axis=-1, keepdims=True), chroma.min(axis=-1, keepdims=True)
    # Largest t in [0, 1] with I + t * top <= 1 and I + t * bottom >= 0.
    limit_top = np.where(top > 0.0, (1.0 - intensity) / np.where(top > 0.0, top, 1.0), np.inf)
    limit_bottom = np.where(bottom < 0.0, intensity / np.where(bottom < 0.0, -bottom, 1.0), np.inf)
    t = np.clip(np.minimum(np.minimum(limit_top, limit_bottom), 1.0), 0.0, 1.0)
    return np.clip(intensity + t * chroma, 0.0, 1.0)


def circular_difference(a, b) -> np.ndarray:
    """Absolute angular difference in degrees, in [0, 180]."""
    delta = np.mod(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64), 360.0)
    return np.minimum(delta, 360.0 - delta)
