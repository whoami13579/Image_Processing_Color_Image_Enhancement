"""RGB <-> HSI definitions, round trips over every 8-bit color, edge cases, and gamut mapping."""

import numpy as np
import pytest

from color_image_enhancement.color_space import (as_unit_rgb, circular_difference, fit_gamut, hsi_to_rgb,
                                                 hue_from_rgb, hue_textbook, rgb_to_hsi, to_uint8)


def all_colors_with_red(red):
    g, b = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    return np.stack((np.full_like(g, red), g, b), axis=-1).astype(np.float64) / 255.0


@pytest.mark.parametrize("rgb, expected", [
    ((1, 0, 0), (0, 1, 1 / 3)), ((1, 1, 0), (60, 1, 2 / 3)), ((0, 1, 0), (120, 1, 1 / 3)),
    ((0, 1, 1), (180, 1, 2 / 3)), ((0, 0, 1), (240, 1, 1 / 3)), ((1, 0, 1), (300, 1, 2 / 3)),
    ((.5, .5, .5), (0, 0, .5)), ((0, 0, 0), (0, 0, 0)), ((1, 1, 1), (0, 0, 1)),
])
def test_known_colors(rgb, expected):
    h, s, i = rgb_to_hsi(np.array([[rgb]], dtype=np.float64))
    assert np.allclose([h[0, 0], s[0, 0], i[0, 0]], expected, atol=1e-12)


def test_every_8bit_color_round_trips_exactly():
    worst = 0.0
    for red in range(256):
        rgb = all_colors_with_red(red)
        back = hsi_to_rgb(*rgb_to_hsi(rgb))
        worst = max(worst, float(np.abs(back - rgb).max()))
        assert np.array_equal(to_uint8(back), np.round(rgb * 255).astype(np.uint8))
    assert worst < 1e-12


def test_atan2_hue_equals_textbook_arccos_formula():
    for red in range(0, 256, 5):
        rgb = all_colors_with_red(red)
        r, g, b = np.moveaxis(rgb, -1, 0)
        chromatic = ~((r == g) & (g == b))
        difference = circular_difference(hue_from_rgb(r, g, b), hue_textbook(r, g, b))
        assert difference[chromatic].max() < 1e-9


def test_hue_range_and_saturation_range():
    rgb = np.random.default_rng(1).random((300, 300, 3))
    h, s, i = rgb_to_hsi(rgb)
    assert h.min() >= 0 and h.max() < 360
    assert s.min() >= 0 and s.max() <= 1
    assert np.allclose(i, rgb.mean(axis=-1))


@pytest.mark.parametrize("value", [0.0, 1e-300, 5e-324, 1e-15, 1.0])
def test_degenerate_inputs_are_finite(value):
    rgb = np.array([[[value, value, value], [value, 0, 0], [0, value, 0], [value, value, 0]]])
    h, s, i = rgb_to_hsi(rgb)
    back = hsi_to_rgb(h, s, i)
    for array in (h, s, i, back):
        assert np.all(np.isfinite(array))
    assert h[0, 0] == 0 and s[0, 0] == 0


def test_sector_boundaries_are_continuous_and_wrap():
    s, i = np.full(7, .6), np.full(7, .4)
    eps = 1e-9
    hues = np.array([0, 360, 360 - eps, 120 - eps, 120, 240 - eps, 240])
    rgb = hsi_to_rgb(hues, s, i)
    assert np.allclose(rgb[0], rgb[1]) and np.allclose(rgb[0], rgb[2], atol=1e-8)
    assert np.allclose(rgb[3], rgb[4], atol=1e-8) and np.allclose(rgb[5], rgb[6], atol=1e-8)
    assert np.allclose(rgb.mean(axis=-1), i)


def test_unit_conversion_and_round_half_up():
    pixels = np.array([[[0, 128, 255]]], dtype=np.uint8)
    assert np.array_equal(to_uint8(as_unit_rgb(pixels)), pixels)
    assert to_uint8(np.array([[[.5 / 255, 1.5 / 255, -1]]]))[0, 0].tolist() == [1, 2, 0]
    with pytest.raises(ValueError):
        as_unit_rgb(np.zeros((4, 4)))


def out_of_gamut_sample():
    rng = np.random.default_rng(7)
    h = rng.uniform(0, 360, (100, 100))
    s = rng.uniform(.3, 1, (100, 100))
    i = rng.uniform(.4, 1, (100, 100))
    return h, s, i, hsi_to_rgb(h, s, i)


def test_desaturate_preserves_hue_and_intensity_inside_gamut():
    h, s, i, raw = out_of_gamut_sample()
    assert raw.max() > 1.2
    fitted = fit_gamut(raw, "desaturate")
    h2, s2, i2 = rgb_to_hsi(fitted)
    assert fitted.min() >= 0 and fitted.max() <= 1
    assert circular_difference(h2, h)[s2 > 1e-9].max() < 1e-9
    assert np.allclose(i2, i)
    assert np.all(s2 <= s + 1e-12)
    inside = raw.max(axis=-1) <= 1
    assert np.allclose(fitted[inside], raw[inside])


def test_scale_preserves_hue_and_saturation():
    h, s, i, raw = out_of_gamut_sample()
    fitted = fit_gamut(raw, "scale")
    h2, s2, _ = rgb_to_hsi(fitted)
    assert fitted.max() <= 1
    assert circular_difference(h2, h).max() < 1e-9
    assert np.allclose(s2, s)


def test_per_channel_clip_changes_hue():
    h, _, _, raw = out_of_gamut_sample()
    h2, s2, _ = rgb_to_hsi(fit_gamut(raw, "clip"))
    assert circular_difference(h2, h)[s2 > 1e-6].max() > 5
    with pytest.raises(ValueError):
        fit_gamut(raw, "unknown")
