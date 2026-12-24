"""Exercise the real Tkinter viewer: side-by-side layout, navigation, and background previews."""

import json
from pathlib import Path
from time import monotonic, sleep
import tkinter as tk

import pytest

from color_image_enhancement.config import HSIParameters, RGBParameters
from color_image_enhancement.gui import EnhancementViewer, parse_fields

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        pytest.skip(f"Tkinter window unavailable: {error}")
    root.withdraw()
    yield root
    root.destroy()


def test_parse_fields_builds_validated_parameters():
    p = parse_fields(HSIParameters, {"gamma": " 0.5", "tiles": "4", "equalize": "clahe", "gamut": "scale"})
    assert p == HSIParameters(gamma=.5, tiles=4, equalize="clahe", gamut="scale")
    with pytest.raises(ValueError):
        parse_fields(RGBParameters, {"gamma": "abc"})
    with pytest.raises(ValueError):
        parse_fields(RGBParameters, {"tiles": "0"})


def test_three_panels_side_by_side_with_both_parameter_groups(tk_root, tmp_path):
    viewer = EnhancementViewer(tk_root, tmp_path / "missing", tmp_path / "output", ROOT / "configs/selected.json")
    tk_root.deiconify()
    tk_root.geometry("1300x760")
    tk_root.update()
    positions = {key: (pane.master.grid_info()["row"], pane.master.grid_info()["column"])
                 for key, pane in viewer.panes.items()}
    assert positions == {"original": (0, 0), "rgb": (0, 1), "hsi": (0, 2)}
    widths = {pane.winfo_width() for pane in viewer.panes.values()}
    assert max(widths) - min(widths) <= 1
    assert set(viewer.fields["rgb"]) >= {"white_balance", "gamma", "equalize", "stretch_mode"}
    assert set(viewer.fields["hsi"]) >= {"saturation", "gamut", "gamma", "equalize"}
    assert "4-1.png" in viewer.status.get()


def test_navigation_saved_results_and_preview(tk_root):
    saved_path = ROOT / "outputs/results.json"
    if not saved_path.exists():
        pytest.skip("Generate the local homework outputs to test loading saved results.")
    saved_bytes = saved_path.read_bytes()
    viewer = EnhancementViewer(tk_root, ROOT / "HW4_test_image", ROOT / "outputs", ROOT / "configs/selected.json")
    try:
        assert "Saved results" in viewer.status.get()
        assert all(viewer.panes[key].source.size == (640, 500) for key in ("original", "rgb", "hsi"))
        assert "|ΔH|" in viewer.details.get()
        saved_hsi = viewer.panes["hsi"].source
        viewer.fields["hsi"]["saturation"].set("2.0")
        viewer.fields["hsi"]["equalize"].set("global")
        viewer.regenerate()
        viewer.next_button.invoke()
        assert viewer.name == "4-2.png"
        deadline = monotonic() + 30
        while viewer.poll_id is not None and monotonic() < deadline:
            tk_root.update()
            sleep(.02)
        assert viewer.poll_id is None
        viewer.keyboard_move(-1)
        assert viewer.name == "4-1.png"
        assert "In-memory preview" in viewer.status.get()
        assert viewer.fields["hsi"]["saturation"].get() == "2.0"
        assert viewer.panes["hsi"].source.tobytes() != saved_hsi.tobytes()
        viewer.reset()
        assert "Saved results" in viewer.status.get()
        assert viewer.fields["hsi"]["saturation"].get() == "0.9"
        viewer.show(4)
        assert viewer.panes["original"].source.size == (357, 535)
        viewer.inspect_tile("hsi")
        tk_root.update_idletasks()
        window = next(child for child in tk_root.winfo_children() if isinstance(child, tk.Toplevel))
        canvas = next(child for child in window.winfo_children() if isinstance(child, tk.Canvas))
        assert (canvas.photo.width(), canvas.photo.height()) == (357, 535)
        viewer.fields["rgb"]["gamma"].set("-1")
        viewer.regenerate()
        assert "Invalid preview settings" in viewer.status.get()
        assert saved_path.read_bytes() == saved_bytes
        assert json.loads(saved_bytes)["images"]["4-1.png"]["parameters"]["hsi"]["saturation"] == .9
    finally:
        if viewer.poll_id is not None:
            tk_root.after_cancel(viewer.poll_id)
