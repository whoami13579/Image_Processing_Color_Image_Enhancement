"""Build the Traditional Chinese PDF from Markdown and verified local results."""

import argparse
from html import escape
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from PIL import Image as PillowImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from color_image_enhancement.artifacts import (PDF_NAME, pdf_subject, read_student,  # noqa: E402
                                               verify_results, verify_trials)

INK = colors.HexColor("#1e2e40")
NAVY = colors.HexColor("#163b58")
MUTED = colors.HexColor("#50667a")
PALE = colors.HexColor("#eef3f8")
CONTENT = A4[0] - 92
VERSIONS = {"original": "原圖", "rgb": "RGB 強化", "hsi": "HSI 強化"}
EQUALIZE = {"none": "無", "global": "全域 HE", "clahe": "CLAHE"}


# Characters the Traditional Chinese font lacks (for example the minus sign, <=, >=, and the
# element-of sign) are drawn with this font; rich() refuses characters that neither font has.
COVERED = {"TC": set(), "Sym": set()}


def register_fonts(regular: Path | None, bold: Path | None, symbol: Path | None = None):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    symbol = symbol or fonts / "seguisym.ttf"
    if not symbol.is_file():
        raise ValueError("Provide a symbol fallback font with --symbol-font (Segoe UI Symbol on Windows).")
    pdfmetrics.registerFont(TTFont("Sym", str(symbol)))
    regular = regular or fonts / "msjh.ttc"
    bold = bold or (fonts / "msjhbd.ttc" if regular == fonts / "msjh.ttc" else regular)
    for name, file in (("TC", regular), ("TC-Bold", bold)):
        if not file.is_file():
            raise ValueError("Provide a Traditional Chinese TrueType font with --font and optional --bold-font.")
        pdfmetrics.registerFont(TTFont(name, str(file), subfontIndex=0))
    pdfmetrics.registerFontFamily("TC", normal="TC", bold="TC-Bold", italic="TC", boldItalic="TC-Bold")
    for name in COVERED:
        COVERED[name] = set(pdfmetrics.getFont(name).face.charToGlyph)


def layout_styles():
    body = ParagraphStyle("Body", fontName="TC", fontSize=10.3, leading=17, wordWrap="CJK",
                          textColor=INK, spaceAfter=7)
    return {
        "body": body,
        "h2": ParagraphStyle("H2", parent=body, fontName="TC-Bold", fontSize=19, leading=26,
                             spaceAfter=13, keepWithNext=True, textColor=NAVY),
        "h3": ParagraphStyle("H3", parent=body, fontName="TC-Bold", fontSize=12, leading=18,
                             spaceBefore=8, keepWithNext=True, textColor=NAVY),
        "title": ParagraphStyle("Title", parent=body, fontName="TC-Bold", fontSize=27,
                                leading=39, spaceAfter=19, textColor=NAVY),
        "caption": ParagraphStyle("Caption", parent=body, fontSize=8.1, leading=12, textColor=MUTED),
        "cell": ParagraphStyle("Cell", parent=body, fontSize=8.1, leading=10.5, spaceAfter=0),
        "head": ParagraphStyle("Head", parent=body, fontName="TC-Bold", fontSize=8.1,
                               leading=10.5, textColor=colors.white, spaceAfter=0),
        "code": ParagraphStyle("Code", fontName="Courier", fontSize=8.3, leading=11.5,
                               textColor=NAVY, leftIndent=14, spaceAfter=9, spaceBefore=3),
    }


def with_fallback(text: str) -> str:
    """Escape text and wrap each character missing from the main font in the symbol font."""
    parts = []
    for char in text:
        code = ord(char)
        if char in "\n\t" or code in COVERED["TC"]:
            parts.append(escape(char))
        elif code in COVERED["Sym"]:
            parts.append(f'<font name="Sym">{escape(char)}</font>')
        else:
            raise ValueError(f"No installed report font can draw {char!r} (U+{code:04X}).")
    return "".join(parts)


def rich(text):
    pieces = re.split(r"`([^`]+)`", text)
    return "".join(with_fallback(piece) if index % 2 == 0 else
                   f"<font color='#163b58'>{with_fallback(piece)}</font>" for index, piece in enumerate(pieces))


def make_table(rows, styles, widths=None):
    widths = widths or [1 / len(rows[0])] * len(rows[0])
    cells = [[Paragraph(rich(str(cell)), styles["head" if i == 0 else "cell"])
              for cell in row] for i, row in enumerate(rows)]
    table = Table(cells, colWidths=[w * CONTENT for w in widths], repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LINEBELOW", (0, -1), (-1, -1), .4, PALE),
    ]))
    return table


def figure(path: Path, max_height: float):
    with PillowImage.open(path) as image:
        ratio = min(CONTENT / image.width, max_height / image.height)
        return Image(str(path), width=image.width * ratio, height=image.height * ratio)


def intensity_steps(p, stretch_label="拉伸") -> str:
    steps = []
    if p["stretch_low"] > 0 or p["stretch_high"] < 100:
        steps.append(f"{stretch_label} {p['stretch_low']:g}–{p['stretch_high']:g}%")
    if p["gamma"] != 1:
        steps.append(f"γ = {p['gamma']:g}")
    if p["equalize"] == "global":
        steps.append(f"全域 HE × {p['equalize_strength']:g}")
    elif p["equalize"] == "clahe":
        steps.append(f"CLAHE（clip {p['clip_limit']:g}，{p['tiles']}×{p['tiles']}）× {p['equalize_strength']:g}")
    return "、".join(steps)


def rgb_summary(p) -> str:
    steps = []
    if p["white_balance"] > 0:
        steps.append(f"灰色世界 × {p['white_balance']:g}")
    chain = intensity_steps(p, "三通道共同拉伸" if p["stretch_mode"] == "joint" else "逐通道拉伸")
    if chain:
        steps.append(chain)
    return "；".join(steps) or "不變"


def hsi_summary(p) -> str:
    steps = [f"I：{intensity_steps(p) or '不變'}"]
    if p["saturation"] != 1:
        steps.append(f"S × {p['saturation']:g}")
    steps.append(f"色域：{ {'desaturate': '沿色度降飽和', 'scale': '等比縮放', 'clip': '逐通道截斷'}[p['gamut']] }")
    return "；".join(steps)


def stats_rows(record):
    rows = [["版本", "平均 I", "RMS 對比", "熵 (bits)", "平均 S", "色彩度 M", "平均梯度", "暗/亮截斷 (%)", "平均 |ΔH| (°)"]]
    for key, label in VERSIONS.items():
        s = record["statistics"][key]
        hue = record["hue"].get(key, {"mean_deg": 0.0})
        rows.append([label, f"{s['mean_intensity']:.1f}", f"{s['rms_contrast']:.1f}", f"{s['entropy_bits']:.2f}",
                     f"{s['mean_saturation']:.3f}", f"{s['colorfulness']:.1f}", f"{s['mean_gradient']:.2f}",
                     f"{s['shadow_clip_pct']:.1f} / {s['highlight_clip_pct']:.1f}", f"{hue['mean_deg']:.2f}"])
    return rows


def image_story(name, outputs, record, styles):
    stem = Path(name).stem
    p = record["parameters"]
    width, height = record["size"]
    return [
        figure(outputs / "comparisons" / f"{stem}_comparison.png", 232),
        Paragraph(rich(f"圖　{name}（{width} × {height}）原圖、RGB 強化與 HSI 強化結果，均以原始解析度並排。"),
                  styles["caption"]),
        make_table(stats_rows(record), styles, [.1, .09, .1, .1, .09, .1, .1, .16, .16]),
        Paragraph(rich(f"RGB：{rgb_summary(p['rgb'])}。HSI：{hsi_summary(p['hsi'])}。"
                       f"HSI 重建時超出 RGB 色域的像素占 {record['out_of_gamut_pct']:.2f}%。"), styles["caption"]),
        figure(outputs / "analysis" / f"{stem}_analysis.png", 222),
        Paragraph("圖　上：亮度 I 與飽和度 S 直方圖；下：相對原圖的色相差 |ΔH| 分布與空間分布（無彩色像素不計）。",
                  styles["caption"]),
    ]


def dynamic_blocks(results, styles):
    records = results["images"]
    selection = [["影像", "尺寸", "RGB 空間流程", "HSI 空間流程（H 不變）"]]
    hue = [["影像", "浮點比較像素", "浮點最大 |ΔH|", "浮點違反", "量化界限適用", "量化違反",
            "8-bit 平均", "ρ≥10 最大", "超出色域"]]
    rgb_hue = []
    for name, row in records.items():
        selection.append([name, f"{row['size'][0]} × {row['size'][1]}", rgb_summary(row["parameters"]["rgb"]),
                          hsi_summary(row["parameters"]["hsi"])])
        h = row["hue"]["hsi"]
        hue.append([name, f"{h['float_compared_pct']:.1f}%", f"{h['float_max_deg']:.1e}°", str(h["float_violations"]),
                    f"{h['quantization_compared_pct']:.1f}%", str(h["quantization_violations"]),
                    f"{h['mean_deg']:.2f}°", f"{h['strong_max_deg']:.2f}°", f"{row['out_of_gamut_pct']:.1f}%"])
        rgb_hue.append(row["hue"]["rgb"]["mean_deg"])
    hsi_means = [row["hue"]["hsi"]["mean_deg"] for row in records.values()]
    strong = [row["hue"]["hsi"]["strong_max_deg"] for row in records.values()]
    hsi = [row["hue"]["hsi"] for row in records.values()]
    hue_text = (f"兩項檢驗的違反像素數皆為 0。浮點檢驗涵蓋 {min(h['float_compared_pct'] for h in hsi):.1f}% 至 "
                f"{max(h['float_compared_pct'] for h in hsi):.1f}% 的像素，最大誤差 "
                f"{max(h['float_max_deg'] for h in hsi):.1e}°，遠低於容許值 10⁻⁶°。量化檢驗涵蓋 "
                f"{min(h['quantization_compared_pct'] for h in hsi):.1f}% 至 "
                f"{max(h['quantization_compared_pct'] for h in hsi):.1f}% 的像素，最大誤差為界限的 "
                f"{max(h['quantization_max_bound_ratio'] for h in hsi):.2f} 倍。其餘像素為無彩色或浮點色度 ρ ≤ 1，"
                f"色相無定義或捨入界限不適用，因此未納入檢驗。原圖與 8-bit 結果相比，平均色相差介於 "
                f"{min(hsi_means):.2f}° 至 {max(hsi_means):.2f}°；ρ ≥ 10 灰階的像素最大差異為 {max(strong):.2f}°，"
                f"低於 arcsin(1/10) = 5.74°。作為對照，RGB 結果的平均色相改變介於 {min(rgb_hue):.2f}° 至 "
                f"{max(rgb_hue):.2f}°。")
    timing = [["影像", "RGB (ms)", "HSI (ms)"]] + [
        [name, f"{row['runtime_ms']['rgb']:.1f}", f"{row['runtime_ms']['hsi']:.1f}"] for name, row in records.items()]
    blocks = {
        "selection": [make_table(selection, styles, [.09, .11, .38, .42]), Spacer(1, 8)],
        "hue": [make_table(hue, styles, [.09, .11, .12, .09, .12, .09, .11, .13, .14]), Spacer(1, 6),
                Paragraph(rich(hue_text), styles["body"])],
        "timing": [make_table(timing, styles, [.34, .33, .33]), Spacer(1, 4),
                   Paragraph(rich(f"含檔案驗證、統計與繪圖的整批處理耗時 {results['processing_seconds']:.2f} 秒（本機量測，會隨硬體變動）。"),
                             styles["caption"])],
    }
    blocks.update({f"image:{name}": image_story(name, Path(results["_outputs"]), row, styles)
                   for name, row in records.items()})
    return blocks


def markdown_story(lines, styles, blocks):
    story = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        if line == "<!-- page -->":
            story.append(PageBreak())
        elif line == "<!-- compact -->":
            styles = {**styles, "body": ParagraphStyle("CompactBody", parent=styles["body"],
                                                      leading=16, spaceAfter=3)}
        elif line.startswith("### "):
            story.append(Paragraph(rich(line[4:]), styles["h3"]))
        elif line.startswith("## "):
            story.append(Paragraph(rich(line[3:]), styles["h2"]))
        elif re.fullmatch(r"https://\S+", line):
            url = escape(line)
            story.append(Paragraph(f'<link href="{url}" color="{NAVY.hexval()}">{url}</link>', styles["body"]))
        elif line == "```":
            code = []
            while index < len(lines) and lines[index].strip() != "```":
                code.append(lines[index])
                index += 1
            if index == len(lines):
                raise ValueError("Unclosed Markdown code block.")
            index += 1
            story.append(Preformatted("\n".join(code), styles["code"]))
        elif line.startswith("|"):
            rows = []
            while True:
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                    rows.append(cells)
                if index == len(lines) or not lines[index].strip().startswith("|"):
                    break
                line = lines[index].strip()
                index += 1
            story.append(KeepTogether([make_table(rows, styles), Spacer(1, 6)]))
        elif line.startswith("{{") and line.endswith("}}"):
            story.extend(blocks[line[2:-2]])
        else:
            story.append(Paragraph(rich(line), styles["body"]))
    return story


def footer(canvas, doc):
    if doc.page == 1:
        return
    canvas.setStrokeColor(PALE)
    canvas.line(46, 39, A4[0] - 46, 39)
    canvas.setFont("TC", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(46, 26, "影像處理作業四  /  COLOR IMAGE ENHANCEMENT")
    canvas.drawRightString(A4[0] - 46, 26, str(doc.page))


def build(project, inputs, outputs, config, student_file, target, font=None, bold_font=None, symbol_font=None):
    results = verify_results(project, inputs, outputs, config)
    verify_trials(project, outputs, results)
    results = {**results, "_outputs": str(outputs)}
    student = read_student(student_file)
    register_fonts(font, bold_font, symbol_font)
    styles = layout_styles()
    source = (project / "report/report.md").read_text(encoding="utf-8").splitlines()
    if not source or not source[0].startswith("# "):
        raise ValueError("Start report.md with a Markdown level-one title.")
    title = source[0][2:]
    cover = [Spacer(1, 120), Paragraph("IMAGE PROCESSING  /  HOMEWORK 04", styles["caption"]),
             Paragraph(rich(title), styles["title"]), Paragraph("Color Image Enhancement", styles["h2"]),
             Spacer(1, 32)]
    lines = [("姓名（學號）", f"{student['name']}（{student['student_id']}）")]
    # Chapter 0, p. 11 lists the due and hand-in dates; they appear when the local file supplies them.
    for key, label in (("due_date", "截止日期"), ("submission_date", "繳交日期")):
        if student.get(key, "").strip():
            lines.append((label, student[key].strip()))
    for label, value in lines:
        cover.append(Paragraph(rich(f"{label}　{value}"), styles["body"]))
    cover.append(PageBreak())
    story = cover + markdown_story(source[1:], styles, dynamic_blocks(results, styles))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        doc = SimpleDocTemplate(str(staged), pagesize=A4, leftMargin=46, rightMargin=46,
                                topMargin=42, bottomMargin=48, title=title, author=student["name"],
                                subject=pdf_subject(project, outputs, student_file))
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        staged.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "HW4_test_image")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/selected.json")
    parser.add_argument("--student-file", type=Path, default=ROOT / "report/student.json")
    parser.add_argument("--output", type=Path, default=ROOT / "report" / PDF_NAME)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--bold-font", type=Path)
    parser.add_argument("--symbol-font", type=Path)
    args = parser.parse_args()
    try:
        build(ROOT, args.input, args.outputs, args.config, args.student_file, args.output, args.font,
              args.bold_font, args.symbol_font)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Report unavailable: {error}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
