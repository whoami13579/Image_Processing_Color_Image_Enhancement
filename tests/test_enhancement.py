"""Enhancement operators against their definitions, plus a scan for forbidden library calls."""

from pathlib import Path
import re

import numpy as np
import pytest

from color_image_enhancement import enhancement as ops
from color_image_enhancement.color_space import circular_difference, rgb_to_hsi

ROOT = Path(__file__).resolve().parents[1]


def test_histogram_counts_and_equalization_curve():
    x = np.array([0, 0, 1, 1, 1, 3]) / 3
    assert ops.histogram(x, 4).tolist() == [2, 3, 0, 1]
    assert np.allclose(ops.equalization_curve(x, 4), [2 / 6, 5 / 6, 5 / 6, 1])
    assert np.allclose(ops.equalize(x, 1.0, levels=4), [2 / 6, 2 / 6, 5 / 6, 5 / 6, 5 / 6, 1])


def test_equalization_flattens_a_skewed_8bit_histogram():
    rng = np.random.default_rng(3)
    x = np.floor(rng.beta(2, 9, size=200_000) * 255 + 0.5) / 255
    y = ops.equalize(x)
    counts = ops.histogram(y, 16)
    assert counts.max() / counts.mean() < 1.6
    order = np.argsort(x)
    assert np.all(np.diff(y[order]) >= -1e-12)  # monotonic mapping
    assert np.array_equal(ops.equalize(x, 0.0), x)
    assert np.allclose(ops.equalize(x, .5), .5 * x + .5 * y)


def test_curve_interpolation_between_levels():
    curve = np.array([0.0, 0.5, 1.0])
    assert np.allclose(ops.apply_curve(np.array([0, .25, .5, .75, 1]), curve), [0, .25, .5, .75, 1])


@pytest.mark.parametrize("percent", [0, 0.5, 1, 37.3, 50, 99.5, 100])
def test_percentile_matches_linear_definition(percent):
    x = np.random.default_rng(4).random(1001)
    assert ops.percentile(x, percent) == pytest.approx(np.percentile(x, percent))  # numpy only as an oracle


def test_stretch_maps_percentiles_to_range():
    x = np.random.default_rng(5).uniform(.2, .6, 10_000)
    y = ops.stretch(x, 1, 99)
    assert y.min() == 0 and y.max() == 1
    assert np.allclose(ops.stretch(x, 0, 100), (x - x.min()) / (x.max() - x.min()))
    constant = np.full(10, .3)
    assert np.array_equal(ops.stretch(constant, 1, 99), constant)


def test_joint_stretch_preserves_hue_of_unclipped_pixels():
    rgb = np.random.default_rng(6).uniform(.2, .5, (64, 64, 3))
    out = ops.stretch_joint(rgb, 0, 100)
    h0, s0, _ = rgb_to_hsi(rgb)
    h1, _, _ = rgb_to_hsi(out)
    assert circular_difference(h0, h1)[s0 > 1e-6].max() < 1e-9


def test_gamma_definition():
    x = np.linspace(0, 1, 11)
    assert np.allclose(ops.gamma(x, .5), np.sqrt(x))
    assert np.array_equal(ops.gamma(x, 1), x)
    assert ops.gamma(np.array([0.0]), .3)[0] == 0


def test_gray_world_equalizes_channel_means():
    rgb = np.random.default_rng(8).random((80, 80, 3)) * np.array([.3, .6, .5])
    balanced = ops.white_balance(rgb, 1.0)
    means = balanced.reshape(-1, 3).mean(axis=0)
    assert np.allclose(means, means.mean(), rtol=1e-9)
    gains = ops.gray_world_gains(rgb, .5)
    assert np.allclose(gains, ops.gray_world_gains(rgb, 1.0) ** .5)
    assert np.array_equal(ops.white_balance(rgb, 0), rgb)
    assert np.all(np.isfinite(ops.gray_world_gains(np.zeros((4, 4, 3)))))


def test_saturation_scaling_is_clipped():
    assert np.allclose(ops.scale_saturation(np.array([0, .3, .8]), 1.5), [0, .45, 1])


def test_clahe_with_one_tile_and_no_clipping_is_global_equalization():
    x = np.floor(np.random.default_rng(9).beta(2, 5, (60, 80)) * 255 + .5) / 255
    assert np.allclose(ops.clahe(x, clip_limit=1e6, tiles=1), ops.equalize(x), atol=1e-12)


def test_clahe_limits_contrast_and_stays_finite():
    rng = np.random.default_rng(10)
    x = np.clip(.4 + .02 * rng.standard_normal((120, 160)), 0, 1)
    low, high = ops.clahe(x, 1.5, 4), ops.clahe(x, 8, 4)
    assert low.std() < high.std() < ops.equalize(x).std() + 1e-9
    for image in (low, high, ops.clahe(np.zeros((10, 10)), 2, 8), ops.clahe(np.ones((3, 50)), 2, 8)):
        assert np.all(np.isfinite(image)) and image.min() >= 0 and image.max() <= 1


def test_no_library_color_conversion_or_enhancement_calls():
    """The course deducts points for library calls that perform the algorithms directly."""
    forbidden = [r"colorsys", r"rgb_to_hsv", r"hsv_to_rgb", r"convert\(\s*[\"'](HSV|L|YCbCr|LAB)",
                 r"ImageOps", r"ImageEnhance", r"autocontrast", r"equalize_hist", r"\bcv2\b", r"skimage",
                 r"np\.histogram", r"np\.percentile", r"np\.interp", r"np\.quantile", r"scipy",
                 r"ImageCms", r"matplotlib\.colors"]
    sources = [*(ROOT / "src/color_image_enhancement").glob("*.py"), ROOT / "scripts/compare_parameters.py"]
    for path in sources:
        text = path.read_text(encoding="utf-8")
        for pattern in forbidden:
            assert not re.search(pattern, text), f"{path.name} uses {pattern}"
