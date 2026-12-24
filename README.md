# Color Image Enhancement

Image Processing Homework #4. This Python 3.12 project enhances the six course PNGs in two ways: in RGB space, and in HSI space with the hue (H) preserved. Every result is converted back to RGB, saved at the original size, and shown next to the original. Color-space conversions and all enhancement algorithms are implemented from their definitions with elementary NumPy operations.

## Run on Windows

Install [uv](https://docs.astral.sh/uv/), then run these commands in PowerShell from the project root.

```powershell
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

The tests generate their own synthetic images and run from a public checkout. Tests that need the course images, saved outputs, or a Tk display are skipped when those are absent.

For the homework run, put the six course PNGs (`4-1.png` … `4-6.png`, from `HW4_test_image.zip`) in `HW4_test_image/`, then run the following commands.

```powershell
uv run --locked python -m color_image_enhancement --input HW4_test_image --output outputs
uv run --locked python scripts/compare_parameters.py
uv run --locked python run_homework.py
```

The CLI checks that each file is an 8-bit RGB PNG with the expected size (four are 640 × 500 and two are 357 × 535) and that its SHA-256 matches the course ZIP. `--validate-only` prints those checks and the statistics of each original.

**Six or four images?** The assignment text says both that six images are supplied and that four images are to be enhanced. This project processes all six. If only four are graded, use `4-1` to `4-4`.

The module defaults to CLI mode. With no arguments, the launcher and the executable open the GUI. Both accept `--gui`, `--cli`, `--input`, `--output`, `--config`, `--summary`, and `--help`. `--method rgb` or `--method hsi` runs a single color space and needs a separate `--output`. To enhance any other 8-bit RGB PNG with the settings of one course image, run:

```powershell
uv run --locked python -m color_image_enhancement --image photo.png --preset 4-1.png --output outputs/single
```

### Desktop viewer

The viewer shows the original, the RGB-enhanced result, and the HSI-enhanced result side by side. Switch images with the dropdown, the Previous/Next buttons, or the Left/Right keys. Two rows hold the RGB and HSI parameters. Edit them and select **Regenerate preview** to compute a preview in a background thread. **Reset to selected** returns to the saved results. Saved results are read-only and are checked against the manifest hashes. The status area lists the mean intensity, contrast, entropy, colorfulness, the hue shift relative to the original, and the share of HSI pixels outside the RGB gamut. Double-click an image to see it at native resolution.

## Methods

| Stage | Definition |
| --- | --- |
| RGB → HSI | `I = (R+G+B)/3`, `S = 1 − 3·min/(R+G+B)`. H uses the textbook arccos formula, computed as the equivalent `atan2(√3/2·(G−B), R − (G+B)/2)`. Gray pixels get H = 0, and black pixels get S = 0. |
| HSI → RGB | RG, GB, and BR sector formulas with `cos(60° − H′) ≥ 0.5`. |
| Contrast stretch | `s = (r − r_lo)/(r_hi − r_lo)`, where the percentiles come from a sorted copy. Per-channel or joint (one map for R, G, and B, which keeps the hue). |
| Gamma | `s = r^γ`. |
| Histogram equalization | `T(r_k) = Σ n_j / n` over 256 levels, linearly interpolated for non-integer I, with a blend strength. |
| CLAHE | 8 × 8 tiles, clipped and redistributed histograms, bilinear interpolation between tile curves. |
| Gray-world white balance | `k_c = (mean_gray / mean_c)^w` (RGB only). |
| Saturation | `S′ = min(1, g·S)` (HSI only). |
| Gamut fit | `desaturate` (default) moves out-of-gamut pixels toward gray and keeps H and I. `scale` keeps H and S. `clip` is included only as a counterexample. |

The RGB pipeline applies white balance, stretch, gamma, and equalization to each channel. The HSI pipeline applies stretch, gamma, and equalization to I only, scales S, rebuilds RGB with the original H, fits the gamut, and quantizes with round-half-up. `tests/test_enhancement.py` fails if a library color conversion or enhancement call (colorsys, `rgb_to_hsv`, ImageOps, cv2, skimage, `np.histogram`, `np.percentile`, `np.interp`, …) appears in the processing code.

### Hue preservation

Before quantization, the HSI result has the same hue as the original to floating-point precision. Rounding each channel by at most ½ level moves the chromatic vector by at most 1 level, so the 8-bit hue error is bounded by `arcsin(1/ρ)`, where ρ is the distance from the gray axis in levels. Every saved result is checked pixel by pixel against this bound. `results.json` records the float error, the mean, P99, and maximum 8-bit error, the maximum for pixels with ρ ≥ 10 (bound 5.74°), the bound violations (always 0), and the out-of-gamut percentage.

### Parameters and evaluation

`configs/selected.json` holds shared defaults and per-image overrides. Techniques were chosen per image (underexposure, overexposure, underwater color cast, high dynamic range, tungsten cast) by visual comparison of one-change-at-a-time trial sheets in `outputs/parameter_trials/`. There is no ground truth, so the recorded statistics (mean intensity, RMS contrast, entropy, saturation, Hasler–Süsstrunk colorfulness, mean gradient, clipping) describe the changes rather than rank the results. A higher number is not necessarily better: noise amplification raises contrast and gradient, and removing a color cast lowers colorfulness.

The batch saves the original bytes, the RGB and HSI PNGs, the comparison sheets, the histogram/hue-shift plots, `summary.csv`, and `results.json` with hashes, parameters, statistics, and timings. Output is staged in a temporary directory and published atomically, with the manifest written last.

## Build the report, executable, and ZIP

Create `report/student.json` locally with `name` and `student_id` strings. You can add `due_date` and `submission_date`; the cover shows them, as Chapter 0, p. 11 asks. Build after generating the batch and the parameter trials.

```powershell
uv run --locked python report/build_report.py
uv run --locked python -m PyInstaller --noconfirm --clean ColorEnhancement.spec
uv run --locked python scripts/build_submission.py
```

`report/Color_Image_Enhancement_Report.pdf` follows Chapter 0, p. 11: cover, technical description, experimental results, discussion, references and appendix, and an AI-use disclosure. It uses Microsoft JhengHei, with Segoe UI Symbol for math symbols that JhengHei lacks. To use other fonts, pass `--font`, `--bold-font`, or `--symbol-font`.

The one-file Windows executable is `dist/ColorEnhancement.exe`. It bundles the verified course images, the configuration, and the batch results. To test it apart from the project, copy it to a clean directory and run:

```powershell
$exe = (Resolve-Path .\ColorEnhancement.exe).Path
$p = Start-Process -FilePath $exe -ArgumentList '--cli','--summary','frozen-summary.json' -Wait -PassThru
$p.ExitCode
Get-Content -LiteralPath .\frozen-summary.json
```

Packaging checks that the PDF cover and fingerprint, the executable's embedded manifest and assets, the results, and the trials are all current. It then writes `submission/<student-id>/` and `submission/<student-id>.zip`, which contain the source, executable, report, README, course images, and outputs, and verifies the CRC and SHA-256 of the extracted archive. Use a fresh `--destination` to stage a different version next to an existing one.

The course images, generated outputs, local cover metadata, PDF, executable, and submission archives are Git-ignored. The layout, uv setup, viewer, report builder, PyInstaller spec, and ZIP verification are adapted from [HW3](https://github.com/whoami13579/Image_Processing_Image_Restoration).
