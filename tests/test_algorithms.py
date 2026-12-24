"""Pipeline correctness: hue preservation, quantization bound, identity settings, dimensions."""

from dataclasses import replace

import numpy as np
import pytest

from color_image_enhancement import enhancement as ops
from color_image_enhancement.algorithms import enhance, enhance_hsi_float, enhance_rgb_float
from color_image_enhancement.color_space import as_unit_rgb, circular_difference, rgb_to_hsi
from color_image_enhancement.config import HSIParameters, ImageSettings, RGBParameters
from color_image_enhancement.metrics import describe, hue_report


def scene(shape=(90, 120), seed=11):
    """Smooth colored gradients plus noise, with gray, black, and white patches."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    rgb = np.stack((40 + 150 * x / shape[1], 30 + 120 * y / shape[0], 90 + 60 * np.sin(x / 9)), axis=-1)
    rgb = np.clip(rgb * rng.uniform(.3, 1.2) + rng.normal(0, 6, rgb.shape), 0, 255)
    rgb[:10, :10] = 128
    rgb[:10, 10:20] = 0
    rgb[:10, 20:30] = 255
    return np.floor(rgb + .5).astype(np.uint8)


HSI_CASES = [
    HSIParameters(gamma=.5, saturation=1.4),
    HSIParameters(stretch_low=1, stretch_high=99, equalize="global"),
    HSIParameters(equalize="clahe", clip_limit=3, tiles=4, saturation=2.5),
    HSIParameters(gamma=2.2, saturation=.6, gamut="scale"),
]


@pytest.mark.parametrize("parameters", HSI_CASES)
@pytest.mark.parametrize("seed", [11, 12])
def test_hsi_pipeline_preserves_hue_before_and_after_quantization(parameters, seed):
    pixels = scene(seed=seed)
    rgb = as_unit_rgb(pixels)
    enhanced, diagnostics = enhance_hsi_float(rgb, parameters)
    h0, s0, _ = rgb_to_hsi(rgb)
    h1, s1, _ = rgb_to_hsi(enhanced)
    chromatic = (s0 > 1e-9) & (s1 > 1e-9)
    assert circular_difference(h0, h1)[chromatic].max() < 1e-8
    assert enhanced.min() >= 0 and enhanced.max() <= 1
    results, _, extra = enhance(pixels, ImageSettings(RGBParameters(), parameters), ("hsi",))
    report = hue_report(pixels, results["hsi"], extra["hsi_float"])
    assert report["float_max_deg"] < 1e-8
    assert report["float_violations"] == 0 and report["quantization_violations"] == 0
    assert report["hue_preserved"]
    assert report["strong_max_deg"] <= np.degrees(np.arcsin(.1)) + 1e-9


def test_desaturate_keeps_intensity_when_saturation_pushes_out_of_gamut():
    rgb = as_unit_rgb(scene())
    # Below I = 1/3 every saturation fits in the RGB cube, so brighten as well.
    parameters = HSIParameters(gamma=.4, saturation=3.0)
    enhanced, diagnostics = enhance_hsi_float(rgb, parameters)
    assert diagnostics["out_of_gamut_pct"] > 10
    assert np.allclose(rgb_to_hsi(enhanced)[2], diagnostics["new_intensity"])


def test_clip_gamut_is_measurably_worse_for_hue():
    pixels = scene()
    settings = ImageSettings(RGBParameters(), HSIParameters(gamma=.4, saturation=1.8, gamut="clip"))
    results, _, extra = enhance(pixels, settings, ("hsi",))
    report = hue_report(pixels, results["hsi"], extra["hsi_float"])
    assert report["float_max_deg"] > 1 and report["float_violations"] > 0 and not report["hue_preserved"]


def test_neutral_settings_are_identity_in_both_spaces():
    pixels = scene()
    results, _, _ = enhance(pixels, ImageSettings(RGBParameters(), HSIParameters()))
    assert np.array_equal(results["rgb"], pixels)
    assert np.array_equal(results["hsi"], pixels)


def test_rgb_pipeline_is_channelwise_definition():
    rgb = as_unit_rgb(scene())
    p = RGBParameters(white_balance=.6, stretch_low=1, stretch_high=99, gamma=.7,
                      equalize="global", equalize_strength=.5)
    balanced = ops.white_balance(rgb, .6)
    expected = np.stack([ops.equalize(ops.gamma(ops.stretch(balanced[..., c], 1, 99), .7), .5)
                         for c in range(3)], axis=-1)
    assert np.allclose(enhance_rgb_float(rgb, p), expected)
    joint = replace(p, stretch_mode="joint", equalize="none")
    assert np.allclose(enhance_rgb_float(rgb, joint), ops.gamma(ops.stretch_joint(balanced, 1, 99), .7))


@pytest.mark.parametrize("shape", [(500, 640), (535, 357), (1, 1), (3, 7)])
def test_output_dimensions_and_type_are_preserved(shape):
    pixels = scene(shape)
    settings = ImageSettings(RGBParameters(equalize="clahe", white_balance=1),
                             HSIParameters(equalize="clahe", saturation=1.2))
    results, timings, _ = enhance(pixels, settings)
    for method in ("rgb", "hsi"):
        assert results[method].shape == pixels.shape and results[method].dtype == np.uint8
        assert timings[method] >= 0


def test_constant_and_extreme_images_are_numerically_stable():
    for value in (0, 1, 128, 254, 255):
        pixels = np.full((20, 30, 3), value, dtype=np.uint8)
        settings = ImageSettings(RGBParameters(white_balance=1, stretch_low=1, stretch_high=99, equalize="global"),
                                 HSIParameters(stretch_low=1, stretch_high=99, equalize="clahe", saturation=4))
        results, _, extra = enhance(pixels, settings)
        for method in ("rgb", "hsi"):
            assert np.all(np.isfinite(extra[f"{method}_float"]))
        assert np.all(results["hsi"][..., 0] == results["hsi"][..., 1])  # gray stays gray


def test_descriptive_statistics_on_known_images():
    gray = np.full((10, 10, 3), 100, dtype=np.uint8)
    stats = describe(gray)
    assert stats["mean_intensity"] == pytest.approx(100)
    assert stats["rms_contrast"] == 0 and stats["entropy_bits"] == 0
    assert stats["colorfulness"] == 0 and stats["mean_gradient"] == 0
    halves = np.zeros((10, 10, 3), dtype=np.uint8)
    halves[:, 5:] = 255
    stats = describe(halves)
    assert stats["entropy_bits"] == pytest.approx(1)
    assert stats["shadow_clip_pct"] == 50 and stats["highlight_clip_pct"] == 50
    red = np.zeros((4, 4, 3), dtype=np.uint8)
    red[..., 0] = 200
    # Zero variance leaves only the mean term: 0.3 * sqrt(rg^2 + yb^2) with rg = 200, yb = 100.
    assert describe(red)["colorfulness"] == pytest.approx(.3 * np.hypot(200, 100))
    assert hue_report(red, red)["max_deg"] == 0
