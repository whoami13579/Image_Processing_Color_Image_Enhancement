"""Validate the six course PNGs, enhance each in RGB and HSI, and publish artifacts."""

from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from .algorithms import METHODS, enhance, official_hue_problems, panel_label
from .config import load_config
from .figures import comparison_grid, save_analysis
from .metrics import describe, hue_report

IMAGE_NAMES = tuple(f"4-{number}.png" for number in range(1, 7))
# PIL reports (width, height): four landscape 640 x 500 and two portrait 357 x 535 images.
IMAGE_SIZES = {**{f"4-{n}.png": (640, 500) for n in range(1, 5)},
               **{f"4-{n}.png": (357, 535) for n in (5, 6)}}
RESULTS_FILE = "results.json"
SUMMARY_FILE = "summary.csv"

# SHA-256 digests of the six members of the downloaded HW4_test_image.zip. They allow
# validation without redistributing the course images.
OFFICIAL_HASHES = {
    "4-1.png": "201b725c0ed4b915ff74f755b9f6d26fafcb4c0d5f2bb319af44c948e7f20864",
    "4-2.png": "79ed6a6ad88d7dcc6a22fb3021da8c61557bba10337401f98c0bea0ac3dc21cc",
    "4-3.png": "d04382eebd165d45d5d390ffe5fc3bc5696d3d23c3d791abba718a996920aee7",
    "4-4.png": "db6b9bbdd40279840e1f9b98b91ed0da4d3c5ec74c9315f90cdaa9dc6ba38a0e",
    "4-5.png": "594ff02cc169aba1f509c5b2aebc467e9a8b93abfb7f56efba3ce7bd5818d965",
    "4-6.png": "2c42c41a75f7d5c1d2370a5e2dc683cd0be2aab605f42aae76a75bb105199dba",
}


@dataclass(frozen=True)
class InputImage:
    name: str
    original_bytes: bytes
    pixels: np.ndarray

    @property
    def checksum(self):
        return sha256(self.original_bytes)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_input(path: Path, *, expected_size=None) -> InputImage:
    """Decode an 8-bit-per-channel RGB PNG without any color conversion."""
    try:
        data = path.read_bytes()
        with Image.open(BytesIO(data)) as png:
            if png.format != "PNG":
                raise ValueError("expected a PNG file")
            if png.mode != "RGB":
                raise ValueError(f"expected 8-bit RGB samples, found mode {png.mode}")
            if expected_size is not None and png.size != expected_size:
                raise ValueError(f"expected {expected_size[0]} x {expected_size[1]} pixels, found "
                                 f"{png.size[0]} x {png.size[1]}")
            pixels = np.array(png)
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError(f"Invalid input {path}: {error}") from error
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"Invalid input {path}: expected H x W x 3 uint8 samples")
    return InputImage(path.name, data, pixels)


def validate_inputs(folder: Path, *, synthetic=False) -> list[InputImage]:
    if not folder.is_dir():
        raise ValueError(f"Input directory does not exist: {folder}")
    present = {path.name for path in folder.iterdir() if path.suffix.lower() == ".png"}
    if synthetic:
        names = tuple(sorted(name for name in present if name.startswith("synthetic-")))
        if not names:
            raise ValueError("No synthetic-*.png test images found.")
        return [read_input(folder / name) for name in names]
    missing = sorted(set(IMAGE_NAMES) - present)
    if missing:
        raise ValueError(f"Expected all six course PNGs. Missing: {', '.join(missing)}.")
    images = [read_input(folder / name, expected_size=IMAGE_SIZES[name]) for name in IMAGE_NAMES]
    for image in images:
        if image.checksum != OFFICIAL_HASHES[image.name]:
            raise ValueError(f"{image.name} differs from the supplied course ZIP.")
    return images


def validate_dataset(folder: Path) -> dict:
    images = validate_inputs(folder)
    return {image.name: {"sha256": image.checksum, "width": image.pixels.shape[1],
                         "height": image.pixels.shape[0], "statistics": describe(image.pixels)}
            for image in images}


def processing_source_hash(folder: Path) -> str:
    """Fingerprint processing modules, which the frozen build records separately."""
    names = ("algorithms", "color_space", "config", "enhancement", "figures", "metrics", "pipeline")
    if all((folder / f"{name}.py").is_file() for name in names):
        return sha256(b"".join(bytes.fromhex(file_hash(folder / f"{name}.py")) for name in names))
    return json.loads((folder.parent / "_build_manifest.json").read_text(encoding="utf-8"))["processing_sha256"]


@contextmanager
def output_lock(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".publish-lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Another process is publishing to {folder}.") from error
    try:
        yield
    finally:
        lock.rmdir()


def artifact_paths(name, methods=METHODS):
    stem = Path(name).stem
    paths = {"original": f"original/{name}",
             **{method: f"{method}/{stem}_{method}.png" for method in methods},
             "comparison": f"comparisons/{stem}_comparison.png"}
    if set(methods) == set(METHODS):
        paths["analysis"] = f"analysis/{stem}_analysis.png"
    return paths


def write_summary(path, records):
    fields = ("image", "version", "mean_intensity", "rms_contrast", "entropy_bits", "mean_saturation",
              "colorfulness", "mean_gradient", "shadow_clip_pct", "highlight_clip_pct",
              "hue_mean_deg", "hue_p99_deg", "runtime_ms")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, record in records.items():
            for version, stats in record["statistics"].items():
                hue = record["hue"].get(version, {})
                writer.writerow({"image": name, "version": version, **stats,
                                 "hue_mean_deg": hue.get("mean_deg", ""), "hue_p99_deg": hue.get("p99_deg", ""),
                                 "runtime_ms": record["runtime_ms"].get(version, "")})


def process_image(image: InputImage, settings, methods=METHODS, *, official=False):
    """Enhance one image and compute every statistic recorded for it.

    official=True (homework batches) raises unless the HSI result uses a hue-preserving
    gamut mode and passes both per-pixel hue invariants.
    """
    enhanced, timings, diagnostics = enhance(image.pixels, settings, methods)
    for method, pixels in enhanced.items():
        if pixels.shape != image.pixels.shape:
            raise ValueError(f"{method} changed the dimensions of {image.name}.")
    panels = {"original": image.pixels, **enhanced}
    record = {
        "source_sha256": image.checksum,
        "size": [image.pixels.shape[1], image.pixels.shape[0]],
        "parameters": {method: asdict(getattr(settings, method)) for method in methods},
        "statistics": {key: describe(pixels) for key, pixels in panels.items()},
        "hue": {method: hue_report(image.pixels, pixels, diagnostics[f"{method}_float"])
                for method, pixels in enhanced.items()},
        "runtime_ms": timings,
    }
    if "hsi" in diagnostics:
        record["out_of_gamut_pct"] = diagnostics["hsi"]["out_of_gamut_pct"]
        problems = official_hue_problems(settings.hsi.gamut, record["hue"]["hsi"])
        record["official_hsi"] = not problems
        if official and problems:
            raise ValueError(f"{image.name}: HSI result is not hue-preserving: {'; '.join(problems)}.")
    return panels, record


def run(input_dir: Path, output_dir: Path, config: Path, *, methods=METHODS, synthetic=False) -> dict:
    start = perf_counter()
    incoming, outgoing = input_dir.resolve(), output_dir.resolve()
    if incoming.is_relative_to(outgoing) or outgoing.is_relative_to(incoming):
        raise ValueError("Choose an output directory separate from the input directory.")
    images = validate_inputs(incoming, synthetic=synthetic)
    config_hash = file_hash(config)
    settings = load_config(config, [image.name for image in images])
    methods = tuple(methods)
    if outgoing.name.lower() == "outputs" and (synthetic or methods != METHODS):
        raise ValueError("Use a separate output directory for synthetic or subset processing.")
    dataset = "synthetic" if synthetic else "homework"
    if dataset == "homework" and "hsi" in methods:
        for name, chosen in settings.items():
            problems = official_hue_problems(chosen.hsi.gamut, {"float_violations": 0, "quantization_violations": 0})
            if problems:
                raise ValueError(f"{name}: {problems[0]}. The clip mode is only for experimental previews.")
    records = {}
    outgoing.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".enhancement-", dir=outgoing.parent) as temporary:
        stage = Path(temporary)
        for image in images:
            paths = {key: stage / path for key, path in artifact_paths(image.name, methods).items()}
            for path in paths.values():
                path.parent.mkdir(exist_ok=True)
            panels, record = process_image(image, settings[image.name], methods, official=dataset == "homework")
            paths["original"].write_bytes(image.original_bytes)
            for method in methods:
                Image.fromarray(panels[method]).save(paths[method])
            suffix = "" if dataset == "homework" else f" ({dataset})"
            gamut = settings[image.name].hsi.gamut
            comparison_grid([(panel_label(key, gamut) + suffix, pixels) for key, pixels in panels.items()],
                            len(panels)).save(paths["comparison"])
            if "analysis" in paths:
                save_analysis(paths["analysis"], image.name + suffix, panels)
            records[image.name] = record
        write_summary(stage / SUMMARY_FILE, records)
        checksums = {path.relative_to(stage).as_posix(): file_hash(path)
                     for path in sorted(stage.rglob("*")) if path.is_file()}
        if file_hash(config) != config_hash:
            raise ValueError(f"Configuration changed during processing: {config}")
        result = {"schema": 1, "dataset": dataset, "methods": list(methods), "images": records,
                  "config_sha256": config_hash, "files": checksums,
                  "source_sha256": processing_source_hash(Path(__file__).parent),
                  "processing_seconds": perf_counter() - start}
        (stage / RESULTS_FILE).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with output_lock(outgoing):
            for relative in (*checksums, RESULTS_FILE):
                target = outgoing / relative
                if target.resolve() != target or (target.exists() and not target.is_file()):
                    raise ValueError(f"Expected a regular output path: {target}")
                target.parent.mkdir(parents=True, exist_ok=True)
            # Publish the manifest last and remove the stale one before changing its files.
            (outgoing / RESULTS_FILE).unlink(missing_ok=True)
            for relative in (*checksums, RESULTS_FILE):
                os.replace(stage / relative, outgoing / relative)
    return result
