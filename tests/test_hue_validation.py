"""Regression tests for the PR #1 review: separate hue invariants, no clip in official
results, and stale saved results rejected by the viewer."""

import json
from pathlib import Path
from time import monotonic, sleep
import shutil
import tkinter as tk

import numpy as np
from PIL import Image
import pytest

from color_image_enhancement.algorithms import EXPERIMENTAL_HSI_LABEL, LABELS, enhance, panel_label
from color_image_enhancement.artifacts import verify_results
from color_image_enhancement.color_space import as_unit_rgb, to_uint8
from color_image_enhancement.config import HSIParameters, ImageSettings, RGBParameters
from color_image_enhancement.gui import EnhancementViewer, load_manifest
from color_image_enhancement.metrics import hue_report
from color_image_enhancement.pipeline import (IMAGE_NAMES, RESULTS_FILE, InputImage, file_hash, process_image,
                                              processing_source_hash, run)

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "HW4_test_image"
OUTPUTS = ROOT / "outputs"
SELECTED = ROOT / "configs/selected.json"
needs_results = pytest.mark.skipif(not (OFFICIAL.exists() and (OUTPUTS / RESULTS_FILE).exists()),
                                   reason="Local course PNGs and homework outputs are required.")


def colorful(seed=3, shape=(60, 80)):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(20, 236, (*shape, 3)).astype(np.uint8)
    pixels[:5, :5] = 90  # achromatic block: hue undefined, must not be counted as checked
    return pixels


# ---- P1: two independent invariants -------------------------------------------------

def test_deliberate_hue_rotation_fails_float_check_without_quantization_error():
    """The old combined tolerance let a 120 degree rotation pass; it must fail now."""
    original = colorful()
    rotated_float = as_unit_rgb(original)[..., [2, 0, 1]]  # R<-B, G<-R, B<-G rotates H by 120 degrees
    rotated = to_uint8(rotated_float)
    report = hue_report(original, rotated, rotated_float)
    assert report["quantization_violations"] == 0  # rounding is exact here
    assert report["float_violations"] > 0.9 * original.shape[0] * original.shape[1]
    assert report["float_max_deg"] == pytest.approx(120, abs=1e-6)
    assert not report["hue_preserved"]


def test_wrong_quantization_fails_rounding_check_even_when_float_hue_is_exact():
    original = colorful()
    exact_float = as_unit_rgb(original)
    damaged = original.astype(np.int64)
    damaged[..., 0] = np.clip(damaged[..., 0] + 6, 0, 255)  # 6 levels is far beyond rounding error
    report = hue_report(original, damaged.astype(np.uint8), exact_float)
    assert report["float_violations"] == 0
    assert report["quantization_violations"] > 0
    assert report["quantization_max_bound_ratio"] > 1
    assert not report["hue_preserved"]


def test_correct_hsi_output_passes_both_checks_and_reports_eligibility():
    original = colorful()
    settings = ImageSettings(RGBParameters(), HSIParameters(gamma=.6, saturation=1.3))
    results, _, diagnostics = enhance(original, settings, ("hsi",))
    report = hue_report(original, results["hsi"], diagnostics["hsi_float"])
    assert report["hue_preserved"]
    total = original.shape[0] * original.shape[1]
    excluded_gray = 25 / total * 100
    assert report["float_compared_pct"] <= 100 - excluded_gray + 1e-9
    assert 0 < report["quantization_compared_pct"] <= report["float_compared_pct"]
    assert report["quantization_max_bound_ratio"] <= 1


def test_float_tolerance_is_not_borrowed_by_the_rounding_check():
    """A small genuine hue error must be reported as a float violation, not absorbed."""
    original = colorful()
    exact = as_unit_rgb(original)
    nudged = exact.copy()
    nudged[..., 1] = np.clip(nudged[..., 1] + 0.004, 0, 1)  # about one level: a real, small hue change
    report = hue_report(original, to_uint8(nudged), nudged)
    assert report["float_violations"] > 0 and not report["hue_preserved"]


# ---- P1: clip is experimental only --------------------------------------------------

def test_clip_is_labeled_experimental_and_rejected_for_official_results():
    assert panel_label("hsi", "clip") == EXPERIMENTAL_HSI_LABEL and "NOT" in EXPERIMENTAL_HSI_LABEL
    assert panel_label("hsi", "desaturate") == panel_label("hsi", "scale") == LABELS["hsi"]
    pixels = colorful()
    image = InputImage("synthetic-x.png", b"", pixels)
    clip = ImageSettings(RGBParameters(), HSIParameters(gamma=.4, saturation=1.8, gamut="clip"))
    _, record = process_image(image, clip)  # experimental preview: allowed, but flagged
    assert record["official_hsi"] is False
    with pytest.raises(ValueError, match="does not preserve hue"):
        process_image(image, clip, official=True)
    for gamut in ("desaturate", "scale"):
        _, record = process_image(image, ImageSettings(RGBParameters(), HSIParameters(gamma=.4, gamut=gamut)),
                                  official=True)
        assert record["official_hsi"] is True


@pytest.mark.skipif(not OFFICIAL.exists(), reason="Local course PNGs are unavailable.")
def test_homework_batch_refuses_clip_configuration(tmp_path):
    config = json.loads(SELECTED.read_text(encoding="utf-8"))
    config["images"]["4-3.png"]["hsi"]["gamut"] = "clip"
    path = tmp_path / "clip.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="4-3.png.*does not preserve hue"):
        run(OFFICIAL, tmp_path / "review", path)
    assert not (tmp_path / "review" / RESULTS_FILE).exists()


def copy_outputs(tmp_path) -> Path:
    target = tmp_path / "outputs"
    shutil.copytree(OUTPUTS, target, ignore=shutil.ignore_patterns("parameter_trials"))
    return target


def rewrite_manifest(folder: Path, change) -> None:
    path = folder / RESULTS_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


@needs_results
def test_verifier_rejects_reported_hue_violations(tmp_path):
    outputs = copy_outputs(tmp_path)
    verify_results(ROOT, OFFICIAL, outputs, SELECTED)  # the genuine copy passes
    rewrite_manifest(outputs, lambda m: m["images"]["4-2.png"]["hue"]["hsi"].update(float_violations=3))
    with pytest.raises(ValueError, match="4-2.png.*not an official"):
        verify_results(ROOT, OFFICIAL, outputs, SELECTED)


@needs_results
def test_verifier_recomputes_and_rejects_hue_shifted_saved_pixels(tmp_path):
    """Even with a manifest claiming success, a hue-rotated saved HSI PNG is rejected."""
    outputs = copy_outputs(tmp_path)
    path = outputs / "hsi" / "4-5_hsi.png"
    with Image.open(path) as png:
        rotated = np.asarray(png)[..., [2, 0, 1]]
    Image.fromarray(rotated).save(path)
    rewrite_manifest(outputs, lambda m: m["files"].update({"hsi/4-5_hsi.png": file_hash(path)}))
    with pytest.raises(ValueError, match="4-5.png.*differ from a fresh run"):
        verify_results(ROOT, OFFICIAL, outputs, SELECTED)


@needs_results
def test_verifier_rejects_clip_results_even_with_consistent_manifest(tmp_path):
    config = json.loads(SELECTED.read_text(encoding="utf-8"))
    config["images"]["4-1.png"]["hsi"]["gamut"] = "clip"
    clip_config = tmp_path / "clip.json"
    clip_config.write_text(json.dumps(config), encoding="utf-8")
    outputs = copy_outputs(tmp_path)

    def claim_clip(manifest):
        manifest["config_sha256"] = file_hash(clip_config)
        manifest["images"]["4-1.png"]["parameters"]["hsi"]["gamut"] = "clip"

    rewrite_manifest(outputs, claim_clip)
    with pytest.raises(ValueError, match="does not preserve hue"):
        verify_results(ROOT, OFFICIAL, outputs, clip_config)


# ---- P2: stale saved results in the viewer ------------------------------------------

def write_manifest(folder: Path, source: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RESULTS_FILE).write_text(json.dumps({
        "dataset": "homework", "config_sha256": file_hash(SELECTED), "source_sha256": source,
        "images": {}, "files": {}}), encoding="utf-8")


def test_load_manifest_requires_matching_processing_code(tmp_path):
    current = processing_source_hash(ROOT / "src/color_image_enhancement")
    write_manifest(tmp_path, current)
    assert load_manifest(tmp_path, SELECTED, current)["source_sha256"] == current
    write_manifest(tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="different processing code"):
        load_manifest(tmp_path, SELECTED, current)


def test_frozen_processing_hash_comes_from_build_manifest(tmp_path):
    """In the one-file build the .py sources are absent and the recorded hash is used."""
    package = tmp_path / "bundle" / "color_image_enhancement"
    package.mkdir(parents=True)
    (package.parent / "_build_manifest.json").write_text(json.dumps({"processing_sha256": "f" * 64}))
    assert processing_source_hash(package) == "f" * 64




def test_viewer_ignores_results_from_other_processing_code(tk_root, tmp_path):
    outputs = tmp_path / "outputs"
    write_manifest(outputs, "0" * 64)
    viewer = EnhancementViewer(tk_root, OFFICIAL, outputs, SELECTED)
    assert viewer.manifest == {} and "different processing code" in viewer.saved_error
    if OFFICIAL.exists():
        assert "different processing code" in viewer.status.get()
        assert viewer.panes["hsi"].source is None


@needs_results
def test_viewer_rejects_stale_copy_of_real_results(tk_root, tmp_path):
    outputs = copy_outputs(tmp_path)
    rewrite_manifest(outputs, lambda m: m.update(source_sha256="1" * 64))
    viewer = EnhancementViewer(tk_root, OFFICIAL, outputs, SELECTED)
    assert viewer.manifest == {}
    assert viewer.panes["rgb"].source is None and viewer.panes["hsi"].source is None
    fresh = EnhancementViewer(tk.Toplevel(tk_root), OFFICIAL, OUTPUTS, SELECTED)
    assert "Saved results" in fresh.status.get()


@needs_results
def test_viewer_labels_clip_previews_experimental(tk_root):
    viewer = EnhancementViewer(tk_root, OFFICIAL, OUTPUTS, SELECTED)
    assert viewer.tile_labels["hsi"].cget("text") == LABELS["hsi"]
    viewer.fields["hsi"]["gamut"].set("clip")
    viewer.regenerate()
    deadline = monotonic() + 30
    while viewer.poll_id is not None and monotonic() < deadline:
        tk_root.update()
        sleep(.02)
    assert viewer.tile_labels["hsi"].cget("text") == EXPERIMENTAL_HSI_LABEL
    assert viewer.details.get().splitlines()[1].startswith("EXPERIMENTAL")
    viewer.reset()
    assert viewer.tile_labels["hsi"].cget("text") == LABELS["hsi"]


def test_selected_configuration_uses_only_hue_preserving_gamuts():
    from color_image_enhancement.color_space import HUE_PRESERVING_GAMUTS
    from color_image_enhancement.config import load_config
    assert all(s.hsi.gamut in HUE_PRESERVING_GAMUTS for s in load_config(SELECTED, IMAGE_NAMES).values())
