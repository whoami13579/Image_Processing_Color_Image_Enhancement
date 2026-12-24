# Agent notes

Image Processing HW4: color image enhancement in RGB and in HSI with the hue preserved. Python 3.12, uv, src layout (`src/color_image_enhancement`).

## Rules that cost points if broken

- Implement color-space conversions and every enhancement algorithm (histogram equalization, CLAHE, gamma, stretch, white balance, saturation, gamut fitting) from their definitions with elementary NumPy operations. Never call colorsys, `PIL.Image.convert` for color modes, ImageOps/ImageEnhance, ImageCms, cv2, skimage, scipy, `np.histogram`, `np.percentile`, `np.quantile`, or `np.interp` in processing code. `tests/test_enhancement.py::test_no_library_color_conversion_or_enhancement_calls` enforces this. NumPy may still serve as a test oracle.
- The HSI pipeline must never modify H. Only I and S change, and out-of-gamut pixels use `fit_gamut` (default `desaturate`). Official results may use only `desaturate` or `scale`. `clip` is an experimental counterexample for trials and GUI previews only, and the pipeline and verifier reject it.
- `hue_report` checks two independent per-pixel invariants: original vs. float hue (`float_violations`) and float vs. 8-bit hue under `arcsin(1/rho)` (`quantization_violations`). Both must be 0 for official HSI results. Never fold one tolerance into the other. Always report the eligible-pixel percentages.
- Outputs keep the input dimensions and are 8-bit RGB PNGs.

## Data and privacy

- The course images (`HW4_test_image/`), `outputs/`, `report/student.json`, the PDF, `dist/`, `build/`, and `submission/` are Git-ignored. Never commit them. The repository is public.
- `OFFICIAL_HASHES` in `pipeline.py` identifies the six course PNGs. Do not substitute other images.

## Workflow

```powershell
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
uv run --locked python -m color_image_enhancement --input HW4_test_image --output outputs
uv run --locked python scripts/compare_parameters.py
uv run --locked python report/build_report.py
uv run --locked python -m PyInstaller --noconfirm --clean ColorEnhancement.spec
uv run --locked python scripts/build_submission.py
```

The report, executable, and submission builders reject stale artifacts. After changing processing code or `configs/selected.json`, rerun the batch, the trials, the report, and the executable in that order. Report numbers come from `outputs/results.json` through `{{...}}` blocks in `report/report.md`. Keep hard-coded numbers in the prose consistent with those results.
