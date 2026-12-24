"""Shared checks for the report, executable, and submission builders."""

from dataclasses import asdict
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from .algorithms import METHODS, enhance, official_hue_problems
from .config import load_config
from .metrics import hue_report
from .pipeline import (IMAGE_NAMES, IMAGE_SIZES, RESULTS_FILE, SUMMARY_FILE, artifact_paths, file_hash,
                       processing_source_hash, sha256, validate_inputs)

PDF_NAME = "Color_Image_Enhancement_Report.pdf"
EXE_NAME = "ColorEnhancement.exe"
BUNDLE_INFO = "_build_manifest.json"
TRIALS_FOLDER = "parameter_trials"


def verify_results(project: Path, inputs: Path, outputs: Path, config: Path) -> dict:
    """Require full homework results produced by the current source and configuration."""
    manifest = json.loads((outputs / RESULTS_FILE).read_text(encoding="utf-8"))
    images = validate_inputs(inputs)
    settings = load_config(config, IMAGE_NAMES)
    source = processing_source_hash(project / "src/color_image_enhancement")
    if (manifest.get("schema") != 1 or manifest.get("dataset") != "homework"
            or manifest.get("methods") != list(METHODS)
            or set(manifest.get("images", {})) != set(IMAGE_NAMES)
            or manifest.get("config_sha256") != file_hash(config)
            or manifest.get("source_sha256") != source):
        raise ValueError("Current full homework results are required. Regenerate outputs with the selected JSON.")
    expected = {SUMMARY_FILE}
    for image in images:
        record = manifest["images"][image.name]
        paths = artifact_paths(image.name)
        parameters = {method: asdict(getattr(settings[image.name], method)) for method in METHODS}
        if record["source_sha256"] != image.checksum or record["parameters"] != parameters:
            raise ValueError(f"Input or parameter mismatch in results for {image.name}.")
        expected.update(paths.values())
        if file_hash(outputs / paths["original"]) != image.checksum:
            raise ValueError(f"Saved course PNG differs for {image.name}.")
        for key in (*METHODS, "comparison", "analysis"):
            with Image.open(outputs / paths[key]) as png:
                if png.format != "PNG" or (key in METHODS and (png.size, png.mode) != (IMAGE_SIZES[image.name], "RGB")):
                    raise ValueError(f"Invalid saved image: {paths[key]}")
                png.verify()
        verify_official_hsi(image, settings[image.name], record, outputs / paths["hsi"])
    verify_hashes(outputs, manifest.get("files", {}), expected)
    return manifest


def verify_official_hsi(image, settings, record, saved_path: Path) -> None:
    """Reject HSI results that are not hue-preserving, re-deriving them instead of trusting the manifest."""
    problems = official_hue_problems(settings.hsi.gamut, record.get("hue", {}).get("hsi", {}))
    if problems or record.get("official_hsi") is not True:
        raise ValueError(f"{image.name}: saved HSI result is not an official hue-preserving result. "
                         + "; ".join(problems))
    enhanced, _, diagnostics = enhance(image.pixels, settings, ("hsi",))
    with Image.open(saved_path) as png:
        if not np.array_equal(np.asarray(png), enhanced["hsi"]):
            raise ValueError(f"{image.name}: saved HSI pixels differ from a fresh run of the current code.")
    problems = official_hue_problems(settings.hsi.gamut, hue_report(image.pixels, enhanced["hsi"],
                                                                    diagnostics["hsi_float"]))
    if problems:
        raise ValueError(f"{image.name}: recomputed HSI result fails hue checks: {'; '.join(problems)}.")


def verify_hashes(folder, hashes, expected):
    if set(hashes) != expected:
        raise ValueError("The manifest does not list the complete set of expected artifacts.")
    for relative, checksum in hashes.items():
        if file_hash(folder / relative) != checksum:
            raise ValueError(f"Saved file differs from its manifest: {relative}")


def verify_trials(project: Path, outputs: Path, results: dict) -> tuple[dict, list[str]]:
    """Require parameter trials made from the same inputs, source, and settings as the results."""
    folder = outputs / TRIALS_FOLDER
    trials = json.loads((folder / "trials.json").read_text(encoding="utf-8"))
    if (trials.get("sweep_source_sha256") != file_hash(project / "scripts/compare_parameters.py")
            or trials.get("processing_sha256") != results["source_sha256"]
            or trials.get("config_sha256") != results["config_sha256"]):
        raise ValueError("Re-run scripts/compare_parameters.py for the current source and settings.")
    verify_hashes(folder, trials["files"],
                  {"trials.csv", *(f"{Path(name).stem}_trials.png" for name in IMAGE_NAMES)})
    for name, row in results["images"].items():
        entry = trials["images"][name]
        if entry["input_sha256"] != row["source_sha256"]:
            raise ValueError(f"Parameter trials use a different input for {name}.")
        for method in METHODS:
            selected = entry[method][0]
            if (selected["label"] != "selected" or selected["parameters"] != row["parameters"][method]
                    or selected["statistics"] != row["statistics"][method]):
                raise ValueError(f"Parameter trials and saved {method} output differ for {name}.")
    return trials, ["parameter_trials/trials.json", *(f"{TRIALS_FOLDER}/{name}" for name in trials["files"])]


def file_set_hash(paths) -> str:
    return sha256(b"".join(bytes.fromhex(file_hash(path)) for path in paths))


def pdf_subject(project: Path, outputs: Path, student_file: Path) -> str:
    paths = (project / "report/report.md", project / "report/build_report.py", outputs / RESULTS_FILE,
             outputs / TRIALS_FOLDER / "trials.json", student_file)
    return "HW4 " + file_set_hash(paths)


def executable_source_hash(project: Path) -> str:
    paths = [project / name for name in ("run_homework.py", "ColorEnhancement.spec", "pyproject.toml", "uv.lock")]
    paths.extend(sorted((project / "src/color_image_enhancement").glob("*.py")))
    return file_set_hash(paths)


def read_student(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if (not isinstance(data, dict) or not isinstance(data.get("name"), str) or not data["name"].strip()
            or not isinstance(data.get("student_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", data["student_id"])
            or any(not isinstance(data.get(key, ""), str) for key in ("due_date", "submission_date"))):
        raise ValueError("Student metadata requires a name, a valid student_id, and optional date strings.")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(1, 10)),
                *(f"LPT{n}" for n in range(1, 10))}
    if data["student_id"].upper() in reserved:
        raise ValueError("Student ID cannot be a reserved Windows filename.")
    return data
