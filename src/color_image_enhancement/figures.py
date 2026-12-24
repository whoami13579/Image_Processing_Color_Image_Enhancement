"""Native-resolution comparison layouts and histogram / hue-shift analysis plots."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import enhancement as ops
from .color_space import ACHROMATIC_EPS, circular_difference, rgb_to_hsi
from .metrics import chroma_levels, hue_degrees

PANEL_COLORS = {"original": "#55636f", "rgb": "#b4532a", "hsi": "#1f6fa8"}


def comparison_grid(panels, columns: int) -> Image.Image:
    """Paste each RGB image at its exact pixel size with a readable header."""
    panels = list(panels)
    height, width = panels[0][1].shape[:2]
    label_height, gap = 36, 12
    rows = (len(panels) + columns - 1) // columns
    canvas = Image.new("RGB", (gap + columns * (width + gap),
                               gap + rows * (height + label_height + gap)), "#e8edf2")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=19)
    for index, (label, pixels) in enumerate(panels):
        row, col = divmod(index, columns)
        x = gap + col * (width + gap)
        y = gap + row * (height + label_height + gap)
        draw.rectangle((x, y, x + width - 1, y + label_height - 1), fill="#182c40")
        draw.text((x + 10, y + label_height // 2), label, fill="white", font=font, anchor="lm")
        canvas.paste(Image.fromarray(pixels), (x, y + label_height))
    return canvas


def hue_shift(original, output) -> np.ndarray:
    """Per-pixel |dH| in degrees, NaN where either pixel is achromatic."""
    reference = np.asarray(original, dtype=np.float64)
    actual = np.asarray(output, dtype=np.float64)
    valid = (chroma_levels(reference) > ACHROMATIC_EPS) & (chroma_levels(actual) > ACHROMATIC_EPS)
    shift = circular_difference(hue_degrees(actual), hue_degrees(reference))
    return np.where(valid, shift, np.nan)


def save_analysis(path: Path, name: str, images: dict) -> None:
    """Intensity and saturation histograms plus hue-shift histograms and maps."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12.4, 6.6), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(2, 4)
    intensity_ax = figure.add_subplot(grid[0, 0:2])
    saturation_ax = figure.add_subplot(grid[0, 2:4])
    shift_ax = figure.add_subplot(grid[1, 0:2])
    map_axes = [figure.add_subplot(grid[1, 2]), figure.add_subplot(grid[1, 3])]
    levels = np.arange(256)
    labels = {"original": "Original", "rgb": "RGB-enhanced", "hsi": "HSI-enhanced"}
    for key, pixels in images.items():
        _, saturation, intensity = rgb_to_hsi(np.asarray(pixels, dtype=np.float64) / 255.0)
        counts = ops.histogram(intensity)
        intensity_ax.plot(levels, 100 * counts / counts.sum(), color=PANEL_COLORS[key],
                          label=labels[key], linewidth=1.3)
        s_counts = ops.histogram(saturation, 101)
        saturation_ax.plot(np.linspace(0, 1, 101), 100 * s_counts / s_counts.sum(),
                           color=PANEL_COLORS[key], label=labels[key], linewidth=1.3)
    intensity_ax.set(title="Intensity I = (R+G+B)/3 histogram", xlabel="I (0-255)",
                     ylabel="Pixels (%)", xlim=(0, 255))
    saturation_ax.set(title="Saturation S histogram", xlabel="S", ylabel="Pixels (%)", xlim=(0, 1))
    bins = np.linspace(0, 180, 181)
    vmax = 30.0
    for ax, key in zip(map_axes, ("rgb", "hsi")):
        shift = hue_shift(images["original"], images[key])
        finite = shift[np.isfinite(shift)]
        counts = bin_counts(finite, bins)
        shift_ax.step(bins[:-1], np.maximum(100 * counts / max(1, finite.size), 1e-4), where="post",
                      color=PANEL_COLORS[key], label=f"{labels[key]} (mean {finite.mean():.2f}°)")
        shown = ax.imshow(np.nan_to_num(shift, nan=0.0), cmap="inferno", vmin=0, vmax=vmax)
        ax.set(title=f"|ΔH| map: {labels[key]}", xticks=[], yticks=[])
    figure.colorbar(shown, ax=map_axes, fraction=.046, pad=.02, label=f"|ΔH| (deg, clipped at {vmax:g})")
    shift_ax.set(title="Hue shift vs. original (chromatic pixels)", xlabel="|ΔH| (degrees)",
                 ylabel="Pixels (%) — log scale", yscale="log", xlim=(0, 180), ylim=(1e-4, 100))
    for ax in (intensity_ax, saturation_ax, shift_ax):
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    figure.suptitle(name, fontsize=13, fontweight="bold")
    figure.savefig(path, dpi=110)


def bin_counts(values, edges) -> np.ndarray:
    """Counts per [edge_k, edge_k+1) with the last bin closed, from integer bin indices."""
    width = edges[1] - edges[0]
    index = np.floor((np.asarray(values, dtype=np.float64) - edges[0]) / width).astype(np.int64)
    index = np.clip(index, 0, len(edges) - 2)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    np.add.at(counts, index, 1)
    return counts
