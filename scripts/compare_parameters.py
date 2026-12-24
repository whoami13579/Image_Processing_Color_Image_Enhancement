"""One-change-at-a-time parameter trials around the selected settings of every image.

Each trial sheet shows the selected RGB and HSI results next to variants that change a
single stage (equalization type, gamma, white balance, saturation, gamut handling), with
descriptive statistics printed under each thumbnail. Selection is visual: the statistics
explain what a change does, they do not rank the variants.
"""

import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from color_image_enhancement.algorithms import enhance  # noqa: E402
from color_image_enhancement.artifacts import TRIALS_FOLDER  # noqa: E402
from color_image_enhancement.config import ImageSettings, load_config  # noqa: E402
from color_image_enhancement.metrics import describe, hue_report  # noqa: E402
from color_image_enhancement.pipeline import (IMAGE_NAMES, file_hash, output_lock,  # noqa: E402
                                              processing_source_hash, validate_inputs)




def rgb_variants(p):
    yield "selected", p
    yield "global HE (each channel)", replace(p, equalize="global", equalize_strength=1.0)
    yield "CLAHE (each channel)", replace(p, equalize="clahe", equalize_strength=1.0)
    if p.equalize != "none":
        yield "no equalization", replace(p, equalize="none")
    yield f"gamma {p.gamma * 0.75:.3g}", replace(p, gamma=round(p.gamma * 0.75, 4))
    yield f"gamma {p.gamma * 1.33:.3g}", replace(p, gamma=round(p.gamma * 1.33, 4))
    yield ("no white balance", replace(p, white_balance=0.0)) if p.white_balance else \
        ("gray-world 1.0", replace(p, white_balance=1.0))


def hsi_variants(p):
    yield "selected", p
    yield "global HE on I", replace(p, equalize="global", equalize_strength=1.0)
    yield "CLAHE on I", replace(p, equalize="clahe", equalize_strength=1.0)
    if p.equalize != "none":
        yield "no equalization", replace(p, equalize="none")
    yield f"gamma {p.gamma * 0.75:.3g}", replace(p, gamma=round(p.gamma * 0.75, 4))
    yield f"gamma {p.gamma * 1.33:.3g}", replace(p, gamma=round(p.gamma * 1.33, 4))
    yield f"S gain {min(4.0, p.saturation * 1.3):.3g}", replace(p, saturation=round(min(4.0, p.saturation * 1.3), 4))
    # Experimental counterexample only: per-channel clipping does not preserve H.
    yield "clip gamut: H NOT kept", replace(p, gamut="clip")


def trial(image, settings: ImageSettings, method):
    pixels, _, diagnostics = enhance(image.pixels, settings, (method,))
    result = pixels[method]
    return result, {"statistics": describe(result),
                    "hue": hue_report(image.pixels, result, diagnostics[f"{method}_float"])}


def caption(stats, hue):
    return (f"I {stats['mean_intensity']:.0f}  C {stats['rms_contrast']:.0f}  E {stats['entropy_bits']:.2f}\n"
            f"M {stats['colorfulness']:.0f}  |dH| {hue['mean_deg']:.1f} deg")


def sheet(rows, scale):
    font = ImageFont.load_default(size=13)
    first = rows[0][1][0][1]
    width, height = round(first.shape[1] * scale), round(first.shape[0] * scale)
    columns = max(len(items) for _, items in rows)
    label_width, header, footer, gap = 70, 20, 34, 8
    canvas = Image.new("RGB", (label_width + columns * (width + gap),
                               gap + len(rows) * (header + height + footer + gap)), "white")
    draw = ImageDraw.Draw(canvas)
    for r, (row_label, items) in enumerate(rows):
        top = gap + r * (header + height + footer + gap)
        draw.text((8, top + header + height // 2), row_label, fill="#163b58", font=font, anchor="lm")
        for c, (label, pixels, text) in enumerate(items):
            left = label_width + c * (width + gap)
            draw.text((left, top + 3), label, fill="black" if c else "#b4532a", font=font)
            canvas.paste(Image.fromarray(pixels).resize((width, height), Image.Resampling.LANCZOS),
                         (left, top + header))
            draw.multiline_text((left, top + header + height + 2), text, fill="#50667a", font=font, spacing=2)
    return canvas


def run(inputs: Path, outputs: Path, config: Path, scale: float = 0.42) -> dict:
    images = validate_inputs(inputs)
    settings = load_config(config, IMAGE_NAMES)
    target = outputs / TRIALS_FOLDER
    records = {}
    outputs.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trials-", dir=outputs) as temp:
        stage = Path(temp)
        rows_csv = []
        for image in images:
            chosen = settings[image.name]
            original = ("original", image.pixels, caption(describe(image.pixels), {"mean_deg": 0.0}))
            rows, record = [], {"input_sha256": image.checksum}
            for method, variants in (("rgb", rgb_variants(chosen.rgb)), ("hsi", hsi_variants(chosen.hsi))):
                items, entries = [original], []
                for label, parameters in variants:
                    candidate = replace(chosen, **{method: parameters})
                    pixels, metrics = trial(image, candidate, method)
                    items.append((label, pixels, caption(metrics["statistics"], metrics["hue"])))
                    entries.append({"label": label, "parameters": asdict(parameters), **metrics})
                    rows_csv.append({"image": image.name, "method": method, "label": label,
                                     **metrics["statistics"], "hue_mean_deg": metrics["hue"]["mean_deg"]})
                rows.append((method.upper(), items))
                record[method] = entries
            sheet(rows, scale).save(stage / f"{Path(image.name).stem}_trials.png")
            records[image.name] = record
        with (stage / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows_csv[0]))
            writer.writeheader()
            writer.writerows(rows_csv)
        files = {path.name: file_hash(path) for path in sorted(stage.iterdir())}
        result = {"schema": 1, "config_sha256": file_hash(config),
                  "processing_sha256": processing_source_hash(ROOT / "src/color_image_enhancement"),
                  "sweep_source_sha256": file_hash(Path(__file__)), "images": records, "files": files}
        (stage / "trials.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with output_lock(outputs):
            target.mkdir(parents=True, exist_ok=True)
            (target / "trials.json").unlink(missing_ok=True)
            for name in (*files, "trials.json"):
                (stage / name).replace(target / name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "HW4_test_image")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/selected.json")
    args = parser.parse_args()
    try:
        run(args.input, args.outputs, args.config)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Parameter trials unavailable: {error}\n")
    print(f"Wrote {args.outputs / TRIALS_FOLDER}")


if __name__ == "__main__":
    main()
