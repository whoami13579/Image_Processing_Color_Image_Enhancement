"""Course dataset validation, CLI modes, batch publishing, and saved-result reproducibility."""

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from color_image_enhancement.artifacts import verify_results
from color_image_enhancement.cli import main
from color_image_enhancement.config import load_config
from color_image_enhancement.pipeline import (IMAGE_NAMES, IMAGE_SIZES, OFFICIAL_HASHES, RESULTS_FILE, file_hash,
                                              process_image, read_input, run, validate_dataset, validate_inputs)

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "HW4_test_image"
SELECTED = ROOT / "configs/selected.json"
needs_dataset = pytest.mark.skipif(not OFFICIAL.exists(), reason="Local course PNGs are unavailable.")


@pytest.fixture
def synthetic(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    rng = np.random.default_rng(0)
    for name, shape in (("synthetic-a.png", (50, 64)), ("synthetic-b.png", (37, 21))):
        pixels = rng.integers(0, 120, (*shape, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(incoming / name)
    config = tmp_path / "settings.json"
    config.write_text(json.dumps({"defaults": {"rgb": {"gamma": .7}, "hsi": {"equalize": "clahe"}}}))
    return incoming, config


def test_synthetic_batch_publishes_manifest(tmp_path, synthetic):
    incoming, config = synthetic
    output = tmp_path / "review"
    assert main(["--input", str(incoming), "--output", str(output), "--config", str(config), "--synthetic",
                 "--summary", str(tmp_path / "summary.json")]) == 0
    manifest = json.loads((output / RESULTS_FILE).read_text(encoding="utf-8"))
    assert manifest["dataset"] == "synthetic" and set(manifest["images"]) == {"synthetic-a.png", "synthetic-b.png"}
    for relative, checksum in manifest["files"].items():
        assert file_hash(output / relative) == checksum
    for name in manifest["images"]:
        stem = Path(name).stem
        source = read_input(incoming / name).pixels
        for method in ("rgb", "hsi"):
            with Image.open(output / method / f"{stem}_{method}.png") as png:
                assert png.size == (source.shape[1], source.shape[0]) and png.mode == "RGB"
    assert json.loads((tmp_path / "summary.json").read_text())["image_count"] == 2
    assert main(["--input", str(incoming), "--output", str(output), "--config", str(config), "--synthetic",
                 "--summary", str(tmp_path / "summary.json")]) == 1  # refuses to overwrite a summary


def test_subset_and_unsafe_destinations_are_rejected(tmp_path, synthetic):
    incoming, config = synthetic
    assert main(["--input", str(incoming), "--config", str(config), "--synthetic"]) == 1
    with pytest.raises(ValueError, match="separate"):
        run(incoming, incoming / "nested", config, synthetic=True)
    with pytest.raises(ValueError, match="separate output"):
        run(incoming, tmp_path / "outputs", config, synthetic=True)
    output = tmp_path / "rgb-only"
    assert main(["--input", str(incoming), "--output", str(output), "--config", str(config),
                 "--synthetic", "--method", "rgb"]) == 0
    assert not (output / "hsi").exists() and not (output / "analysis").exists()


def test_single_image_mode_uses_preset_or_defaults(tmp_path, synthetic):
    incoming, config = synthetic
    target = tmp_path / "single"
    assert main(["--image", str(incoming / "synthetic-a.png"), "--output", str(target),
                 "--config", str(SELECTED), "--preset", "4-1.png"]) == 0
    assert sorted(path.name for path in target.iterdir()) == ["synthetic-a_hsi.png", "synthetic-a_rgb.png"]
    other = tmp_path / "defaults"
    assert main(["--image", str(incoming / "synthetic-b.png"), "--output", str(other), "--config", str(config)]) == 0
    assert main(["--image", str(incoming / "synthetic-b.png"), "--output", str(tmp_path / "outputs")]) == 1


def test_inputs_must_be_8bit_rgb_png(tmp_path):
    Image.new("RGBA", (4, 4)).save(tmp_path / "alpha.png")
    Image.new("L", (4, 4)).save(tmp_path / "gray.png")
    Image.new("RGB", (4, 4)).save(tmp_path / "picture.bmp")
    for name in ("alpha.png", "gray.png"):
        with pytest.raises(ValueError, match="RGB"):
            read_input(tmp_path / name)
    with pytest.raises(ValueError, match="PNG"):
        read_input(tmp_path / "picture.bmp")
    Image.new("RGB", (5, 4)).save(tmp_path / "small.png")
    with pytest.raises(ValueError, match="expected 640"):
        read_input(tmp_path / "small.png", expected_size=(640, 500))


@needs_dataset
def test_official_dataset_sizes_and_hashes():
    data = validate_dataset(OFFICIAL)
    assert list(data) == list(IMAGE_NAMES)
    for name, row in data.items():
        assert row["sha256"] == OFFICIAL_HASHES[name]
        assert (row["width"], row["height"]) == IMAGE_SIZES[name]
    assert sorted({IMAGE_SIZES[name] for name in IMAGE_NAMES}) == [(357, 535), (640, 500)]


@needs_dataset
def test_tampered_or_missing_course_images_are_rejected(tmp_path):
    for name in IMAGE_NAMES:
        shutil.copyfile(OFFICIAL / name, tmp_path / name)
    shutil.copyfile(OFFICIAL / "4-2.png", tmp_path / "4-1.png")
    with pytest.raises(ValueError):
        validate_inputs(tmp_path)
    (tmp_path / "4-1.png").unlink()
    with pytest.raises(ValueError, match="Missing: 4-1.png"):
        validate_inputs(tmp_path)


@needs_dataset
def test_selected_settings_preserve_hue_and_dimensions_on_course_images():
    settings = load_config(SELECTED, IMAGE_NAMES)
    for image in validate_inputs(OFFICIAL):
        panels, record = process_image(image, settings[image.name], official=True)
        assert all(pixels.shape == image.pixels.shape for pixels in panels.values())
        hue = record["hue"]["hsi"]
        assert hue["float_max_deg"] < 1e-8 and hue["hue_preserved"] and record["official_hsi"]
        assert hue["float_violations"] == 0 and hue["quantization_violations"] == 0
        assert 0 < hue["quantization_compared_pct"] <= hue["float_compared_pct"] <= 100
        assert hue["strong_max_deg"] < 5.74


@needs_dataset
def test_saved_results_are_reproducible():
    if not (ROOT / "outputs" / RESULTS_FILE).exists():
        pytest.skip("Generate the local homework outputs first.")
    manifest = verify_results(ROOT, OFFICIAL, ROOT / "outputs", SELECTED)
    settings = load_config(SELECTED, IMAGE_NAMES)
    image = read_input(OFFICIAL / "4-4.png")
    panels, _ = process_image(image, settings["4-4.png"])
    for method in ("rgb", "hsi"):
        with Image.open(ROOT / "outputs" / method / f"4-4_{method}.png") as png:
            assert np.array_equal(np.asarray(png), panels[method])
    assert manifest["images"]["4-4.png"]["hue"]["hsi"]["quantization_violations"] == 0
