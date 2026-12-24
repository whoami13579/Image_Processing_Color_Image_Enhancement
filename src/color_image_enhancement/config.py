"""Typed enhancement parameters and HW3-style JSON defaults with per-image overrides."""

from dataclasses import dataclass, fields, replace
import json
import math
from pathlib import Path

from .color_space import GAMUT_MODES

EQUALIZE_MODES = ("none", "global", "clahe")
STRETCH_MODES = ("per_channel", "joint")


def check_number(name, value, lower, upper):
    if type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} must be a finite number from {lower:g} to {upper:g}.")


@dataclass(frozen=True)
class IntensityParameters:
    """Shared stages: percentile stretch -> power law -> histogram equalization."""
    stretch_low: float = 0.0
    stretch_high: float = 100.0
    gamma: float = 1.0
    equalize: str = "none"
    equalize_strength: float = 1.0
    clip_limit: float = 2.0
    tiles: int = 8

    def __post_init__(self):
        check_number("stretch_low", self.stretch_low, 0, 50)
        check_number("stretch_high", self.stretch_high, 50, 100)
        if self.stretch_high <= self.stretch_low:
            raise ValueError("stretch_high must exceed stretch_low.")
        check_number("gamma", self.gamma, 0.05, 10)
        if self.equalize not in EQUALIZE_MODES:
            raise ValueError(f"equalize must be one of {', '.join(EQUALIZE_MODES)}.")
        check_number("equalize_strength", self.equalize_strength, 0, 1)
        check_number("clip_limit", self.clip_limit, 1, 100)
        if type(self.tiles) is not int or not 1 <= self.tiles <= 32:
            raise ValueError("tiles must be an integer from 1 to 32.")


@dataclass(frozen=True)
class RGBParameters(IntensityParameters):
    """Applied to R, G, and B separately after an optional gray-world white balance."""
    white_balance: float = 0.0
    stretch_mode: str = "per_channel"

    def __post_init__(self):
        super().__post_init__()
        check_number("white_balance", self.white_balance, 0, 1)
        if self.stretch_mode not in STRETCH_MODES:
            raise ValueError(f"stretch_mode must be one of {', '.join(STRETCH_MODES)}.")


@dataclass(frozen=True)
class HSIParameters(IntensityParameters):
    """Applied to I only, plus a saturation gain; H is never modified."""
    saturation: float = 1.0
    gamut: str = "desaturate"

    def __post_init__(self):
        super().__post_init__()
        check_number("saturation", self.saturation, 0, 4)
        if self.gamut not in GAMUT_MODES:
            raise ValueError(f"gamut must be one of {', '.join(GAMUT_MODES)}.")


@dataclass(frozen=True)
class ImageSettings:
    rgb: RGBParameters
    hsi: HSIParameters


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key.")
    return result


def field_names(kind) -> set[str]:
    return {item.name for item in fields(kind)}


def build_parameters(kind, base, values, where):
    if not isinstance(values, dict):
        raise ValueError(f"{where} must be a JSON object.")
    unknown = set(values) - field_names(kind)
    if unknown:
        raise ValueError(f"Unknown {where} keys: {', '.join(sorted(unknown))}.")
    return replace(base, **values) if base is not None else kind(**values)


def build_settings(entry, base: ImageSettings | None, where: str) -> ImageSettings:
    if not isinstance(entry, dict) or set(entry) - {"rgb", "hsi"}:
        raise ValueError(f"{where} may only contain rgb and hsi objects.")
    return ImageSettings(
        build_parameters(RGBParameters, base.rgb if base else None, entry.get("rgb", {}), f"{where}.rgb"),
        build_parameters(HSIParameters, base.hsi if base else None, entry.get("hsi", {}), f"{where}.hsi"),
    )


def parse_config(content: bytes, names) -> dict[str, ImageSettings]:
    config = json.loads(content.decode("utf-8-sig"), object_pairs_hook=unique_object)
    if not isinstance(config, dict) or set(config) - {"defaults", "images"}:
        raise ValueError("Use defaults and images objects.")
    defaults = build_settings(config.get("defaults", {}), None, "defaults")
    names = tuple(names)
    images = config.get("images", {})
    if not isinstance(images, dict) or set(images) - set(names):
        raise ValueError("Image overrides must use validated input filenames.")
    return {name: build_settings(images.get(name, {}), defaults, f"images.{name}") for name in names}


def parse_defaults(content: bytes) -> ImageSettings:
    config = json.loads(content.decode("utf-8-sig"), object_pairs_hook=unique_object)
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a JSON object.")
    return build_settings(config.get("defaults", {}), None, "defaults")


def load_defaults(path: Path) -> ImageSettings:
    try:
        return parse_defaults(path.read_bytes())
    except (OSError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid configuration {path}: {error}") from error


def load_config(path: Path, names) -> dict[str, ImageSettings]:
    try:
        return parse_config(path.read_bytes(), names)
    except (OSError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid configuration {path}: {error}") from error
