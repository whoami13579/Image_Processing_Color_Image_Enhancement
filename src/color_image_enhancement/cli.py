"""Module CLI and launch-mode selection shared with the desktop entry point."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

from .algorithms import METHODS, enhance
from .config import load_config, load_defaults
from .pipeline import IMAGE_NAMES, read_input, run, validate_dataset
from .resources import CONFIG_FILE, FROZEN, INPUT_FOLDER, PROJECT, resource_path


def main(argv=None, *, desktop_default=False) -> int:
    parser = argparse.ArgumentParser(
        description="Enhance the six HW4 color PNGs in RGB and in HSI (hue preserved).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="open the viewer")
    mode.add_argument("--cli", action="store_true", help="process and save results")
    parser.add_argument("--input", type=Path, help=f"input directory (default: {INPUT_FOLDER})")
    parser.add_argument("--output", type=Path, help="output directory (default: outputs)")
    parser.add_argument("--method", action="append", choices=METHODS,
                        help="run one color space; repeat to select both (default: both)")
    parser.add_argument("--config", type=Path, help="JSON settings (default: configs/selected.json)")
    parser.add_argument("--validate-only", action="store_true",
                        help="verify the six course PNGs and print their statistics")
    parser.add_argument("--synthetic", action="store_true", help="process only synthetic-*.png test images")
    parser.add_argument("--image", type=Path, help="enhance one arbitrary 8-bit RGB PNG")
    parser.add_argument("--preset", choices=IMAGE_NAMES,
                        help="course image whose selected settings --image uses (default: config defaults)")
    parser.add_argument("--summary", type=Path, help="write a runtime or validation summary to a new JSON file")
    args = parser.parse_args(argv)
    arguments = sys.argv[1:] if argv is None else argv
    gui = args.gui or (desktop_default and not arguments)
    if gui and (args.method or args.synthetic or args.summary or args.validate_only or args.image):
        parser.error("The requested option applies to CLI mode.")
    if args.preset and not args.image:
        parser.error("--preset requires --image.")
    if args.validate_only and (args.image or args.synthetic):
        parser.error("--validate-only checks the official six-image dataset.")
    inputs = args.input or resource_path(INPUT_FOLDER)
    config = args.config or resource_path(CONFIG_FILE)
    if gui:
        from .gui import launch
        return launch(inputs, args.output or resource_path("outputs"), config)
    try:
        if args.summary and args.summary.exists():
            raise ValueError(f"Summary destination already exists: {args.summary}")
        output = args.output or (PROJECT / "outputs" if FROZEN else Path("outputs"))
        methods = tuple(dict.fromkeys(args.method or METHODS))
        if args.validate_only:
            summary = validate_dataset(inputs)
            print(json.dumps(summary, indent=2))
        elif args.image:
            summary = enhance_one(args.image, output, config, args.preset, methods)
        else:
            if args.output is None and (args.synthetic or args.method):
                raise ValueError("Supply a separate --output directory for subset or synthetic processing.")
            result = run(inputs, output, config, methods=methods, synthetic=args.synthetic)
            summary = {"dataset": result["dataset"], "image_count": len(result["images"]),
                       "methods": result["methods"], "processing_seconds": result["processing_seconds"],
                       "output": str(output.resolve())}
            print(f"Enhanced {summary['image_count']} {summary['dataset']} images "
                  f"in {summary['processing_seconds']:.2f} s. Results: {output}")
        if args.summary:
            with args.summary.open("x", encoding="utf-8") as stream:
                json.dump(summary, stream, indent=2)
        return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def enhance_one(path: Path, output: Path, config: Path, preset, methods):
    if output.name.lower() == "outputs":
        raise ValueError("Supply a separate --output directory for a single-image run.")
    chosen = load_config(config, IMAGE_NAMES)[preset] if preset else load_defaults(config)
    image = read_input(path)
    enhanced, timings, _ = enhance(image.pixels, chosen, methods)
    output.mkdir(parents=True, exist_ok=True)
    for method, pixels in enhanced.items():
        target = output / f"{path.stem}_{method}.png"
        with target.open("xb") as stream:
            Image.fromarray(pixels).save(stream, format="PNG")
    print(f"Enhanced {path.name}: {output}")
    return {"methods": list(enhanced), "preset": preset, "runtime_ms": timings}
