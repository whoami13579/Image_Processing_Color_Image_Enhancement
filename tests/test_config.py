"""Configuration parsing, validation, and the selected homework settings."""

import json
from pathlib import Path

import pytest

from color_image_enhancement.config import HSIParameters, RGBParameters, load_config, parse_config, parse_defaults
from color_image_enhancement.pipeline import IMAGE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def encode(data) -> bytes:
    return json.dumps(data).encode()


def test_defaults_and_overrides_merge_per_space():
    content = encode({"defaults": {"rgb": {"gamma": .9}, "hsi": {"saturation": 1.2}},
                      "images": {"a.png": {"hsi": {"gamma": .5}}}})
    settings = parse_config(content, ["a.png", "b.png"])
    assert settings["a.png"].hsi == HSIParameters(saturation=1.2, gamma=.5)
    assert settings["b.png"].hsi == HSIParameters(saturation=1.2)
    assert settings["a.png"].rgb == settings["b.png"].rgb == RGBParameters(gamma=.9)
    assert parse_defaults(content).rgb.gamma == .9


@pytest.mark.parametrize("data, message", [
    ({"images": {"unknown.png": {}}}, "validated input"),
    ({"defaults": {"rgb": {"saturation": 2}}}, "Unknown"),
    ({"defaults": {"hsi": {"white_balance": 1}}}, "Unknown"),
    ({"defaults": {"lab": {}}}, "rgb and hsi"),
    ({"extra": 1}, "defaults and images"),
    ({"defaults": {"rgb": {"gamma": 0}}}, "gamma"),
    ({"defaults": {"rgb": {"gamma": float("nan")}}}, "gamma"),
    ({"defaults": {"hsi": {"stretch_low": 40, "stretch_high": 40}}}, "stretch_high"),
    ({"defaults": {"hsi": {"equalize": "local"}}}, "equalize"),
    ({"defaults": {"hsi": {"tiles": 2.5}}}, "tiles"),
    ({"defaults": {"hsi": {"gamut": "wrap"}}}, "gamut"),
    ({"defaults": {"rgb": {"stretch_mode": "mixed"}}}, "stretch_mode"),
    ({"defaults": {"rgb": {"white_balance": 1.5}}}, "white_balance"),
    ({"defaults": {"hsi": {"saturation": "2"}}}, "saturation"),
])
def test_invalid_settings_are_rejected(data, message):
    with pytest.raises((ValueError, TypeError), match=message):
        parse_config(encode(data), ["a.png"])


def test_duplicate_keys_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        parse_config(b'{"defaults": {}, "defaults": {}}', [])


def test_selected_configuration_covers_all_six_images(tmp_path):
    settings = load_config(ROOT / "configs/selected.json", IMAGE_NAMES)
    assert set(settings) == set(IMAGE_NAMES)
    assert all(item.hsi.gamut == "desaturate" for item in settings.values())
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid configuration"):
        load_config(broken, IMAGE_NAMES)
