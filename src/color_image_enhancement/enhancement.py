"""Point and local intensity transformations implemented from their definitions.

Every function takes and returns float64 arrays in [0, 1]. No library routine for
histogram equalization, gamma correction, contrast stretching, or white balance is used:
histograms are integer counts, CDFs are running sums, and percentiles come from a sort.
"""

import numpy as np

LEVELS = 256


def quantize_levels(x, levels: int = LEVELS) -> np.ndarray:
    """Nearest discrete level index k = floor(x (L - 1) + 0.5) in 0 .. L - 1."""
    scaled = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0) * (levels - 1)
    return np.floor(scaled + 0.5).astype(np.int64)


def histogram(x, levels: int = LEVELS) -> np.ndarray:
    """Count n_k, the number of samples at each level k."""
    counts = np.zeros(levels, dtype=np.int64)
    np.add.at(counts, quantize_levels(x, levels).ravel(), 1)
    return counts


def equalization_curve(x, levels: int = LEVELS) -> np.ndarray:
    """T(r_k) = sum_{j <= k} n_j / n, the discrete equalization transform normalized to [0, 1]."""
    counts = histogram(x, levels)
    return np.cumsum(counts) / counts.sum()


def apply_curve(x, curve) -> np.ndarray:
    """Evaluate a level-indexed curve at continuous x by linear interpolation.

    8-bit inputs land exactly on levels, so they receive the textbook mapping. Other
    inputs (for example I = (R + G + B) / 765) are interpolated instead of being
    snapped to 256 bins, which would add posterization.
    """
    curve = np.asarray(curve, dtype=np.float64)
    position = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0) * (len(curve) - 1)
    lower = np.floor(position).astype(np.int64)
    upper = np.minimum(lower + 1, len(curve) - 1)
    fraction = position - lower
    return curve[lower] * (1.0 - fraction) + curve[upper] * fraction


def equalize(x, strength: float = 1.0, levels: int = LEVELS) -> np.ndarray:
    """Blend between identity (strength 0) and full histogram equalization (strength 1)."""
    x = np.asarray(x, dtype=np.float64)
    if strength == 0:
        return x.copy()
    mapped = apply_curve(x, equalization_curve(x, levels))
    return (1.0 - strength) * x + strength * mapped


def percentile(x, percent: float) -> float:
    """Linear-interpolated percentile from a sorted copy (the 'linear' definition)."""
    ordered = np.sort(np.asarray(x, dtype=np.float64), axis=None)
    position = percent / 100.0 * (ordered.size - 1)
    lower = int(np.floor(position))
    upper = min(lower + 1, ordered.size - 1)
    return float(ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower]))


def stretch(x, low_percent: float, high_percent: float) -> np.ndarray:
    """Linear contrast stretch s = (r - r_low) / (r_high - r_low), clipped to [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    if low_percent <= 0 and high_percent >= 100:
        low, high = float(x.min()), float(x.max())
    else:
        low, high = percentile(x, low_percent), percentile(x, high_percent)
    if high - low <= 1e-12:
        return x.copy()
    return np.clip((x - low) / (high - low), 0.0, 1.0)


def stretch_joint(rgb, low_percent: float, high_percent: float) -> np.ndarray:
    """One affine map for all three channels, bounds taken from the pooled samples.

    Because R, G, and B share the same offset and scale, every channel difference scales
    by the same positive factor and the hue is unchanged wherever no channel clips.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    if low_percent <= 0 and high_percent >= 100:
        low, high = float(rgb.min()), float(rgb.max())
    else:
        low, high = percentile(rgb, low_percent), percentile(rgb, high_percent)
    if high - low <= 1e-12:
        return rgb.copy()
    return np.clip((rgb - low) / (high - low), 0.0, 1.0)


def gamma(x, exponent: float) -> np.ndarray:
    """Power-law transformation s = c r^gamma with c = 1 on normalized intensities."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    if exponent == 1:
        return x.copy()
    return x ** exponent


def gray_world_gains(rgb, strength: float = 1.0) -> np.ndarray:
    """Per-channel gains k_c = (mean_gray / mean_c)^strength, with mean_gray the mean of the three means.

    Gray-world assumes the scene average is achromatic. strength in [0, 1] interpolates
    the gain in the log domain between no correction and full correction.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    means = rgb.reshape(-1, 3).sum(axis=0) / (rgb.size // 3)
    target = means.sum() / 3.0
    safe = np.where(means > 1e-6, means, target if target > 1e-6 else 1.0)
    return (target / safe) ** strength if target > 1e-6 else np.ones(3)


def white_balance(rgb, strength: float) -> np.ndarray:
    if strength == 0:
        return np.asarray(rgb, dtype=np.float64).copy()
    return np.clip(np.asarray(rgb, dtype=np.float64) * gray_world_gains(rgb, strength), 0.0, 1.0)


def scale_saturation(saturation, gain: float) -> np.ndarray:
    """S' = min(1, gain * S); hue is untouched because only S changes."""
    return np.clip(np.asarray(saturation, dtype=np.float64) * gain, 0.0, 1.0)


def clahe(x, clip_limit: float = 2.0, tiles: int = 8, levels: int = LEVELS) -> np.ndarray:
    """Contrast-limited adaptive histogram equalization (Zuiderveld, 1994), from scratch.

    1. Split the image into tiles x tiles contextual regions.
    2. For each region count n_k, clip counts at clip_limit times the mean bin count, and
       spread the excess uniformly over all bins (limits local contrast amplification).
    3. Map each region's clipped CDF to a transfer curve T_ij.
    4. For every pixel, bilinearly interpolate the four neighbouring regions' curves,
       using region centres as interpolation nodes, which removes block boundaries.
    """
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    height, width = x.shape
    tiles_y = max(1, min(tiles, height))
    tiles_x = max(1, min(tiles, width))
    row_edges = np.floor(np.arange(tiles_y + 1) * height / tiles_y + 0.5).astype(np.int64)
    col_edges = np.floor(np.arange(tiles_x + 1) * width / tiles_x + 0.5).astype(np.int64)
    curves = np.empty((tiles_y, tiles_x, levels))
    for i in range(tiles_y):
        for j in range(tiles_x):
            region = x[row_edges[i]:row_edges[i + 1], col_edges[j]:col_edges[j + 1]]
            counts = histogram(region, levels).astype(np.float64)
            limit = max(1.0, clip_limit * region.size / levels)
            # Redistribution may push bins above the limit again; iterate to a fixed point.
            for _ in range(16):
                excess = np.maximum(counts - limit, 0.0).sum()
                if excess <= 1e-9:
                    break
                counts = np.minimum(counts, limit) + excess / levels
            curves[i, j] = np.cumsum(counts) / counts.sum()
    centres_y = (row_edges[:-1] + row_edges[1:] - 1) / 2.0
    centres_x = (col_edges[:-1] + col_edges[1:] - 1) / 2.0

    def neighbours(coordinate, centres):
        index = np.searchsorted(centres, coordinate, side="right") - 1
        index = np.clip(index, 0, len(centres) - 1)
        upper = np.minimum(index + 1, len(centres) - 1)
        span = np.where(upper > index, centres[upper] - centres[index], 1.0)
        weight = np.clip((coordinate - centres[index]) / span, 0.0, 1.0)
        return index, upper, np.where(upper > index, weight, 0.0)

    y0, y1, wy = neighbours(np.arange(height, dtype=np.float64), centres_y)
    x0, x1, wx = neighbours(np.arange(width, dtype=np.float64), centres_x)
    position = x * (levels - 1)
    lower = np.floor(position).astype(np.int64)
    upper = np.minimum(lower + 1, levels - 1)
    fraction = position - lower

    def lookup(ty, tx):
        rows, cols = ty[:, None], tx[None, :]
        return curves[rows, cols, lower] * (1.0 - fraction) + curves[rows, cols, upper] * fraction

    top = lookup(y0, x0) * (1.0 - wx)[None, :] + lookup(y0, x1) * wx[None, :]
    bottom = lookup(y1, x0) * (1.0 - wx)[None, :] + lookup(y1, x1) * wx[None, :]
    return top * (1.0 - wy)[:, None] + bottom * wy[:, None]
