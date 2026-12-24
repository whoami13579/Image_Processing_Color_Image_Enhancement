"""Responsive Tkinter viewer: original, RGB-enhanced, and HSI-enhanced images side by side."""

from dataclasses import asdict, dataclass, fields
from io import BytesIO
import json
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from .algorithms import LABELS, METHODS, panel_label
from .color_space import GAMUT_MODES
from .config import EQUALIZE_MODES, STRETCH_MODES, HSIParameters, ImageSettings, RGBParameters, load_config
from .pipeline import (IMAGE_NAMES, RESULTS_FILE, artifact_paths, file_hash, process_image,
                       processing_source_hash, read_input, sha256)

PANELS = ("original", "rgb", "hsi")
CHOICES = {"equalize": EQUALIZE_MODES, "stretch_mode": STRETCH_MODES, "gamut": GAMUT_MODES}
FIELD_LABELS = {
    "white_balance": "Gray-world", "stretch_mode": "Stretch", "stretch_low": "Low %", "stretch_high": "High %",
    "gamma": "Gamma", "equalize": "Equalize", "equalize_strength": "Strength", "clip_limit": "Clip",
    "tiles": "Tiles", "saturation": "S gain", "gamut": "Gamut",
}
FIELD_ORDER = {
    "rgb": ("white_balance", "stretch_mode", "stretch_low", "stretch_high", "gamma", "equalize",
            "equalize_strength", "clip_limit", "tiles"),
    "hsi": ("stretch_low", "stretch_high", "gamma", "equalize", "equalize_strength", "clip_limit", "tiles",
            "saturation", "gamut"),
}
KINDS = {"rgb": RGBParameters, "hsi": HSIParameters}


@dataclass(frozen=True)
class ViewerResult:
    images: dict[str, Image.Image]
    parameters: dict | None = None
    record: dict | None = None


def parse_fields(kind, values: dict):
    """Convert text fields to a validated parameter dataclass."""
    types = {item.name: item.type for item in fields(kind)}
    converted = {}
    for key, text in values.items():
        text = text.strip()
        if types[key] in (str, "str"):
            converted[key] = text
        elif types[key] in (int, "int"):
            converted[key] = int(text)
        else:
            converted[key] = float(text)
    return kind(**converted)


def summary_lines(record) -> list[str]:
    lines = []
    for method, label in (("rgb", "RGB"), ("hsi", "HSI")):
        if method not in record.get("hue", {}):
            continue
        hue, stats = record["hue"][method], record["statistics"][method]
        text = (f"{label}: mean I {stats['mean_intensity']:.1f}, contrast {stats['rms_contrast']:.1f}, "
                f"entropy {stats['entropy_bits']:.2f} bits, colorfulness {stats['colorfulness']:.1f}, "
                f"|ΔH| mean {hue['mean_deg']:.2f}° (chroma ≥ 10: max {hue['strong_max_deg']:.2f}°)")
        if method == "hsi":
            text += (f", out of gamut {record.get('out_of_gamut_pct', 0):.1f}%. Hue checks: "
                     f"float {hue['float_violations']} violations over {hue['float_compared_pct']:.1f}% of pixels, "
                     f"rounding bound {hue['quantization_violations']} violations over "
                     f"{hue['quantization_compared_pct']:.1f}% of pixels")
            if not record.get("official_hsi"):
                text = "EXPERIMENTAL — H NOT preserved, not a valid homework result. " + text
        lines.append(text)
    return lines


def load_manifest(output: Path, config: Path, processing_hash: str) -> dict:
    """Return saved results only if config, dataset, and processing code all match."""
    manifest = json.loads((output / RESULTS_FILE).read_text(encoding="utf-8"))
    if manifest["dataset"] != "homework":
        raise ValueError("Saved outputs are not homework results.")
    if manifest["config_sha256"] != file_hash(config):
        raise ValueError("Saved outputs use different settings.")
    if manifest["source_sha256"] != processing_hash:
        raise ValueError("Saved outputs were produced by different processing code.")
    return manifest


class ImagePane(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, background="#101d2d", highlightthickness=0, width=1, height=1, cursor="hand2")
        self.source = None
        self.photo = None
        self.item = self.create_image(0, 0)
        self.bind("<Configure>", self.draw)

    def set_image(self, source):
        self.source = source
        self.draw()

    def draw(self, _event=None):
        width, height = self.winfo_width(), self.winfo_height()
        if self.source is None or width < 2 or height < 2:
            self.itemconfigure(self.item, image="")
            self.photo = None
            return
        preview = self.source.copy()
        preview.thumbnail((width, height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(preview, master=self)
        self.itemconfigure(self.item, image=self.photo)
        self.coords(self.item, width // 2, height // 2)


class EnhancementViewer:
    def __init__(self, root, inputs: Path, output: Path, config: Path):
        self.root, self.inputs, self.output, self.config = root, inputs, output, config
        self.index = 0
        self.preview = {}
        self.in_flight = SimpleQueue()
        self.poll_id = None
        self.processing_name = None
        try:
            self.settings = load_config(config, IMAGE_NAMES)
            self.config_error = ""
        except ValueError as error:
            self.settings, self.config_error = None, str(error)
        self.saved_error = ""
        try:
            # In the frozen build this reads the processing hash recorded at build time.
            manifest = load_manifest(output, config, processing_source_hash(Path(__file__).resolve().parent))
            self.manifest, self.saved_hashes = manifest["images"], manifest["files"]
        except FileNotFoundError:
            self.manifest, self.saved_hashes = {}, {}
            self.saved_error = "No saved results. Select Regenerate preview."
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.manifest, self.saved_hashes = {}, {}
            self.saved_error = f"{error} Ignoring them; select Regenerate preview."

        root.title("Color Image Enhancement — RGB vs. HSI")
        root.minsize(900, 560)
        width = max(900, min(1600, root.winfo_screenwidth() - 72))
        height = max(560, min(940, root.winfo_screenheight() - 95))
        root.geometry(f"{width}x{height}")
        root.configure(background="#e8edf3")
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.configure("Tile.TLabel", background="#203751", foreground="white", padding=(10, 6))
        style.configure("Toolbar.TFrame", background="#e8edf3")
        style.configure("Status.TLabel", background="#e8edf3", foreground="#243c53", padding=(2, 3))
        style.configure("Group.TLabel", background="#e8edf3", foreground="#163b58",
                        font=("TkDefaultFont", 9, "bold"), padding=(2, 3))

        body = ttk.Frame(root, style="Toolbar.TFrame", padding=(14, 12))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(3, weight=1)
        toolbar = ttk.Frame(body, style="Toolbar.TFrame")
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(toolbar, text="Image", style="Status.TLabel").pack(side="left", padx=(0, 6))
        self.selector = ttk.Combobox(toolbar, values=IMAGE_NAMES, state="readonly", width=10)
        self.selector.pack(side="left")
        self.selector.bind("<<ComboboxSelected>>", lambda _event: self.show(self.selector.current()))
        self.previous_button = ttk.Button(toolbar, text="Previous", command=lambda: self.move(-1))
        self.previous_button.pack(side="left", padx=(8, 4))
        self.next_button = ttk.Button(toolbar, text="Next", command=lambda: self.move(1))
        self.next_button.pack(side="left")
        self.regenerate_button = ttk.Button(toolbar, text="Regenerate preview", command=self.regenerate)
        self.regenerate_button.pack(side="right", padx=(6, 0))
        self.reset_button = ttk.Button(toolbar, text="Reset to selected", command=self.reset)
        self.reset_button.pack(side="right")
        root.bind("<Left>", lambda _event: self.keyboard_move(-1))
        root.bind("<Right>", lambda _event: self.keyboard_move(1))

        self.fields = {"rgb": {}, "hsi": {}}
        for row, method in enumerate(METHODS, start=1):
            frame = ttk.Frame(body, style="Toolbar.TFrame")
            frame.grid(row=row, column=0, sticky="ew", pady=(0, 4))
            ttk.Label(frame, text=f"{method.upper()} parameters", style="Group.TLabel",
                      width=15).pack(side="left")
            for key in FIELD_ORDER[method]:
                ttk.Label(frame, text=FIELD_LABELS[key], style="Status.TLabel").pack(side="left", padx=(4, 2))
                variable = tk.StringVar(root)
                if key in CHOICES:
                    field = ttk.Combobox(frame, textvariable=variable, values=CHOICES[key],
                                         state="readonly", width=max(len(v) for v in CHOICES[key]))
                else:
                    field = ttk.Entry(frame, textvariable=variable, width=6)
                field.pack(side="left", padx=(0, 4))
                self.fields[method][key] = variable

        self.image_grid = ttk.Frame(body, style="Toolbar.TFrame")
        self.image_grid.grid(row=3, column=0, sticky="nsew", pady=(6, 0))
        self.image_grid.rowconfigure(0, weight=1)
        self.panes = {}
        self.tile_labels = {}
        for col, key in enumerate(PANELS):
            self.image_grid.columnconfigure(col, weight=1, uniform="columns")
            tile = ttk.Frame(self.image_grid)
            tile.grid(row=0, column=col, sticky="nsew", padx=4, pady=4)
            self.tile_labels[key] = ttk.Label(tile, text=LABELS[key], style="Tile.TLabel")
            self.tile_labels[key].pack(fill="x")
            pane = ImagePane(tile)
            pane.pack(fill="both", expand=True)
            pane.bind("<Double-Button-1>", lambda _event, k=key: self.inspect_tile(k))
            self.panes[key] = pane

        self.details = tk.StringVar(root)
        self.status = tk.StringVar(root)
        details = ttk.Label(body, textvariable=self.details, style="Status.TLabel", justify="left")
        details.grid(row=4, column=0, sticky="ew", pady=(5, 0))
        body.bind("<Configure>", lambda event: details.configure(wraplength=max(120, event.width - 32)))
        ttk.Label(body, textvariable=self.status, style="Status.TLabel").grid(row=5, column=0, sticky="ew")
        self.show(0)

    @property
    def name(self):
        return IMAGE_NAMES[self.index]

    def keyboard_move(self, delta):
        if isinstance(self.root.focus_get(), (ttk.Entry, tk.Entry)):
            return None
        self.move(delta)
        return "break"

    def move(self, delta):
        self.show((self.index + delta) % len(IMAGE_NAMES))

    def set_fields(self, parameters: dict):
        for method, values in parameters.items():
            for key, variable in self.fields[method].items():
                variable.set(str(values[key]))

    def reset(self):
        if self.settings:
            self.preview.pop(self.name, None)
            self.show(self.index)

    def read_saved(self, relative):
        data = (self.output / relative).read_bytes()
        if sha256(data) != self.saved_hashes.get(relative):
            raise ValueError(f"Saved output differs from its manifest: {relative}")
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected PNG: {relative}")
            return image.copy()

    def load_saved(self, image):
        view = ViewerResult({"original": Image.fromarray(image.pixels)})
        record = self.manifest.get(image.name, {})
        if not self.settings:
            return view, self.config_error
        if record.get("source_sha256") != image.checksum:
            return view, self.saved_error or "No saved results for this image. Select Regenerate preview."
        paths = artifact_paths(image.name)
        try:
            images = {**view.images, **{method: self.read_saved(paths[method]) for method in METHODS}}
        except (OSError, ValueError, KeyError) as error:
            return view, f"Saved results unavailable. {error}"
        return ViewerResult(images, record["parameters"], record), "Saved results"

    def show(self, index):
        self.index = index
        self.selector.current(index)
        name = self.name
        if self.settings:
            values = (self.preview[name].parameters if name in self.preview else
                      {method: asdict(getattr(self.settings[name], method)) for method in METHODS})
            self.set_fields(values)
        enabled = self.settings is not None and self.poll_id is None
        self.regenerate_button.state(["!disabled"] if enabled else ["disabled"])
        try:
            if name in self.preview:
                view, description = self.preview[name], "In-memory preview"
            else:
                view, description = self.load_saved(read_input(self.inputs / name))
        except (OSError, ValueError, KeyError, TypeError) as error:
            view, description = ViewerResult({}), str(error)
        for key, pane in self.panes.items():
            pane.set_image(view.images.get(key))
        gamut = (view.parameters or {}).get("hsi", {}).get("gamut")
        for key, label in self.tile_labels.items():
            label.configure(text=panel_label(key, gamut))
        self.details.set("\n".join(summary_lines(view.record)) if view.record else "")
        if name == self.processing_name:
            description = "Computing preview…"
        size = ""
        if "original" in view.images:
            size = f"   ·   {view.images['original'].width} × {view.images['original'].height}"
        self.status.set(f"{index + 1} / {len(IMAGE_NAMES)}   ·   {name}{size}   ·   {description}")

    def regenerate(self):
        if self.poll_id is not None or not self.settings:
            return
        name = self.name
        try:
            chosen = ImageSettings(*(parse_fields(KINDS[method], {k: v.get() for k, v in self.fields[method].items()})
                                     for method in METHODS))
        except (ValueError, TypeError) as error:
            self.status.set(f"{name}   ·   Invalid preview settings: {error}")
            return
        self.processing_name = name
        self.regenerate_button.state(["disabled"])
        self.status.set(f"{name}   ·   Computing preview…")
        Thread(target=self.generate_worker, args=(name, chosen), daemon=True).start()
        self.poll_id = self.root.after(60, self.poll)

    def generate_worker(self, name, chosen):
        try:
            image = read_input(self.inputs / name)
            panels, record = process_image(image, chosen)
            images = {key: Image.fromarray(pixels) for key, pixels in panels.items()}
            self.in_flight.put((name, ViewerResult(images, record["parameters"], record), None))
        except Exception as error:  # surfaced in the status bar
            self.in_flight.put((name, None, str(error)))

    def poll(self):
        try:
            name, view, error = self.in_flight.get_nowait()
        except Empty:
            self.poll_id = self.root.after(60, self.poll)
            return
        self.poll_id = None
        self.processing_name = None
        self.regenerate_button.state(["!disabled"])
        if error is None:
            self.preview[name] = view
        if name == self.name:
            if error is None:
                self.show(self.index)
            else:
                self.status.set(f"{name}   ·   Preview failed: {error}")

    def inspect_tile(self, key):
        image = self.panes[key].source
        if image is not None:
            self.inspect(image, f"{self.name} · {self.tile_labels[key].cget('text')}")

    def inspect(self, image, title):
        window = tk.Toplevel(self.root)
        window.title(title)
        width = min(image.width, max(1, self.root.winfo_screenwidth() - 120))
        height = min(image.height, max(1, self.root.winfo_screenheight() - 170))
        canvas = tk.Canvas(window, width=width, height=height,
                           scrollregion=(0, 0, image.width, image.height), highlightthickness=0)
        canvas.grid(row=0, column=0, sticky="nsew")
        horizontal = ttk.Scrollbar(window, orient="horizontal", command=canvas.xview)
        vertical = ttk.Scrollbar(window, orient="vertical", command=canvas.yview)
        canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        horizontal.grid(row=1, column=0, sticky="ew")
        vertical.grid(row=0, column=1, sticky="ns")
        window.columnconfigure(0, weight=1)
        window.rowconfigure(0, weight=1)
        canvas.photo = ImageTk.PhotoImage(image, master=window)
        canvas.create_image(0, 0, image=canvas.photo, anchor="nw")

    def close(self):
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
        self.root.destroy()


def launch(inputs: Path, output: Path, config: Path) -> int:
    root = tk.Tk()
    EnhancementViewer(root, inputs, output, config)
    root.mainloop()
    return 0
