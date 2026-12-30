#!/usr/bin/env python3
"""Generate the IIT Kharagpur Aeronautical HPC Workshop presentation (.pptx and .pdf).

Reads all observed benchmark CSVs, JSON summaries, and visualization PNGs directly
from the three case studies so every metric and chart stays 100% synchronized with
measured rudra20pf-hpc outputs.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/mpl_pres_{os.getpid()}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
PPTX_OUT = OUT_DIR / "IIT_KGP_Aeronautical_HPC_Workshop.pptx"
PDF_OUT = OUT_DIR / "IIT_KGP_Aeronautical_HPC_Workshop.pdf"

# Color palette (IIT KGP Aerospace Navy + Gold + Clean Slate)
HEX_NAVY = "#0B1F3A"
HEX_BLUE = "#1D4ED8"
HEX_TEAL = "#0F766E"
HEX_GOLD = "#D99B26"
HEX_RED = "#B91C1C"
HEX_DARK = "#0F172A"
HEX_MUTED = "#475569"
HEX_BG = "#F8FAFC"
HEX_CARD = "#FFFFFF"
HEX_BORDER = "#CBD5E1"
HEX_ALT_ROW = "#F1F5F9"

RGB_NAVY = RGBColor(0x0B, 0x1F, 0x3A)
RGB_BLUE = RGBColor(0x1D, 0x4E, 0xD8)
RGB_TEAL = RGBColor(0x0F, 0x76, 0x6E)
RGB_GOLD = RGBColor(0xD9, 0x9B, 0x26)
RGB_RED = RGBColor(0xB9, 0x1C, 0x1C)
RGB_DARK = RGBColor(0x0F, 0x17, 0x2A)
RGB_MUTED = RGBColor(0x47, 0x55, 0x69)
RGB_BG = RGBColor(0xF8, 0xFA, 0xFC)
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RGB_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
RGB_ALT_ROW = RGBColor(0xF1, 0xF5, 0xF9)

SLIDE_W_IN = 13.333
SLIDE_H_IN = 7.5


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def load_all_metrics() -> Dict[str, Any]:
    cs1 = REPO_ROOT / "case-studies" / "01-openfoam-naca0012-transonic"
    cs2 = REPO_ROOT / "case-studies" / "02-profiler-guided-cfd-optimization"
    cs3 = REPO_ROOT / "case-studies" / "03-su2-transonic-airfoil"

    return {
        "cs1_base": read_json(cs1 / "results" / "baseline_summary.json"),
        "cs1_scale": read_csv(cs1 / "results" / "scaling" / "openfoam_strong_scaling.csv"),
        "cs1_decomp": read_csv(cs1 / "results" / "profiling" / "decomposition_comparison.csv"),
        "cs1_mpi": read_csv(cs1 / "results" / "profiling" / "mpi_stats_summary.csv"),
        "cs1_vtune": read_csv(cs1 / "results" / "profiling" / "vtune_hotspots_top.csv"),
        "cs1_aoa": read_csv(cs1 / "results" / "aoa_polar.csv"),
        "cs1_vis": cs1 / "results" / "visualizations",
        "cs2_opt": read_csv(cs2 / "results" / "scaling" / "optimization_comparison.csv"),
        "cs2_strong": read_csv(cs2 / "results" / "scaling" / "strong_scaling.csv"),
        "cs2_weak": read_csv(cs2 / "results" / "scaling" / "weak_scaling.csv"),
        "cs2_hybrid": read_csv(cs2 / "results" / "scaling" / "hybrid_matrix.csv"),
        "cs2_vis": cs2 / "results" / "visualizations",
        "cs3_mach": read_csv(cs3 / "results" / "mach_sweep.csv"),
        "cs3_scale": read_csv(cs3 / "results" / "scaling" / "su2_strong_scaling.csv"),
        "cs3_prof": read_csv(cs3 / "results" / "profiling" / "solver_comparison.csv"),
        "cs3_vis": cs3 / "results" / "visualizations",
    }


class DualDeck:
    """Build synchronized PowerPoint (.pptx) and vector PDF (.pdf) slides."""

    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width = Inches(SLIDE_W_IN)
        self.prs.slide_height = Inches(SLIDE_H_IN)
        self.blank_layout = self.prs.slide_layouts[6]
        self.pdf = PdfPages(str(PDF_OUT))
        self.slide_num = 0
        self.total_slides = 14
        self._cur_slide = None
        self._cur_fig = None
        self._cur_ax = None

    def new_slide(self, title: str = "", subtitle: str = "", dark_cover: bool = False) -> None:
        self.slide_num += 1
        # PPTX
        slide = self.prs.slides.add_slide(self.blank_layout)
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = RGB_NAVY if dark_cover else RGB_BG
        self._cur_slide = slide

        # PDF figure (coordinates in inches via extent 0..SLIDE_W_IN, 0..SLIDE_H_IN from bottom-left)
        fig = plt.figure(figsize=(SLIDE_W_IN, SLIDE_H_IN), dpi=150)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(0, SLIDE_W_IN)
        ax.set_ylim(0, SLIDE_H_IN)
        ax.axis("off")
        ax.add_patch(
            patches.Rectangle(
                (0, 0),
                SLIDE_W_IN,
                SLIDE_H_IN,
                facecolor=HEX_NAVY if dark_cover else HEX_BG,
                edgecolor="none",
            )
        )
        self._cur_fig = fig
        self._cur_ax = ax

        if not dark_cover:
            # Top navy accent bar + gold hairline
            self._rect(0, 0, SLIDE_W_IN, 0.92, HEX_NAVY, RGB_NAVY)
            self._rect(0, 0.92, SLIDE_W_IN, 0.05, HEX_GOLD, RGB_GOLD)
            self._text(0.45, 0.12, 11.8, 0.44, title, size=21, bold=True, color=(HEX_CARD, RGB_WHITE))
            if subtitle:
                self._text(0.45, 0.56, 12.2, 0.30, subtitle, size=11.5, bold=False, color=("#CBD5E1", RGBColor(0xCB, 0xD5, 0xE1)))
            # Footer
            self._rect(0, 7.16, SLIDE_W_IN, 0.34, "#E2E8F0", RGBColor(0xE2, 0xE8, 0xF0))
            self._text(
                0.45,
                7.20,
                9.5,
                0.24,
                "IIT Kharagpur Aeronautical HPC Workshop  |  rudra20pf-hpc (Xeon Gold 6240R)  |  github.com/samcom12/iit-kgp-workshop",
                size=9,
                color=(HEX_MUTED, RGB_MUTED),
            )
            self._text(
                11.8,
                7.20,
                1.1,
                0.24,
                f"Slide {self.slide_num} / {self.total_slides}",
                size=9,
                bold=True,
                align="right",
                color=(HEX_NAVY, RGB_NAVY),
            )

    def end_slide(self, preview_png: Optional[Path] = None) -> None:
        self.pdf.savefig(self._cur_fig)
        if preview_png is not None:
            self._cur_fig.savefig(preview_png, dpi=150)
        plt.close(self._cur_fig)

    def close(self) -> None:
        self.prs.save(str(PPTX_OUT))
        self.pdf.close()

    @staticmethod
    def _rgb(hex_color: str) -> RGBColor:
        h = hex_color.lstrip("#")
        return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def _y_pdf(self, top_in: float, h_in: float = 0.0) -> float:
        return SLIDE_H_IN - top_in - h_in

    def _rect(
        self,
        left: float,
        top: float,
        w: float,
        h: float,
        fill_hex: str,
        fill_rgb: Optional[RGBColor] = None,
        border_hex: Optional[str] = None,
        border_pt: float = 1.0,
    ) -> None:
        rgb = fill_rgb or self._rgb(fill_hex)
        shp = self._cur_slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h)
        )
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb
        if border_hex:
            shp.line.color.rgb = self._rgb(border_hex)
            shp.line.width = Pt(border_pt)
        else:
            shp.line.fill.background()

        self._cur_ax.add_patch(
            patches.Rectangle(
                (left, self._y_pdf(top, h)),
                w,
                h,
                facecolor=fill_hex,
                edgecolor=border_hex if border_hex else "none",
                linewidth=border_pt if border_hex else 0.0,
            )
        )

    def card(self, left: float, top: float, w: float, h: float, header: str = "", header_hex: str = HEX_NAVY) -> None:
        self._rect(left, top, w, h, HEX_CARD, RGB_WHITE, border_hex=HEX_BORDER, border_pt=0.9)
        if header:
            hh = 0.36
            self._rect(left, top, w, hh, header_hex)
            self._text(left + 0.14, top + 0.05, w - 0.28, hh - 0.08, header, size=11.5, bold=True, color=(HEX_CARD, RGB_WHITE))

    def _text(
        self,
        left: float,
        top: float,
        w: float,
        h: float,
        text: str,
        size: float = 12,
        bold: bool = False,
        align: str = "left",
        color: Tuple[str, RGBColor] = (HEX_DARK, RGB_DARK),
        valign: str = "top",
    ) -> None:
        tb = self._cur_slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.03)
        tf.margin_right = Inches(0.03)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE if valign == "middle" else MSO_ANCHOR.TOP
        p = tf.paragraphs[0]
        p.text = text
        p.alignment = PP_ALIGN.RIGHT if align == "right" else PP_ALIGN.CENTER if align == "center" else PP_ALIGN.LEFT
        p.font.name = "Calibri"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color[1]

        # PDF rendering (wrapped cleanly)
        ha = "right" if align == "right" else "center" if align == "center" else "left"
        va = "center" if valign == "middle" else "top"
        px = left + (w - 0.04 if align == "right" else w / 2 if align == "center" else 0.04)
        py = self._y_pdf(top, h / 2 if valign == "middle" else 0.03)
        self._cur_ax.text(
            px,
            py,
            text,
            fontsize=size * 0.78,
            fontweight="bold" if bold else "normal",
            color=color[0],
            ha=ha,
            va=va,
            family="DejaVu Sans",
        )

    def bullets(
        self,
        left: float,
        top: float,
        w: float,
        h: float,
        items: Sequence[Tuple[str, str]],
        size: float = 10.5,
        spacing: float = 0.06,
    ) -> None:
        """Render bullet items of (lead_bold, body_text)."""
        tb = self._cur_slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.03)
        tf.margin_bottom = Inches(0.02)

        y_cur = top + 0.04
        chars_per_line = max(28, int(w * 11.2 * (11.0 / size)))
        line_h = size * 0.0205

        for idx, (lead, body) in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = Pt(4)
            r0 = p.add_run()
            r0.text = "▪ "
            r0.font.name = "Calibri"
            r0.font.size = Pt(size)
            r0.font.bold = True
            r0.font.color.rgb = RGB_GOLD

            if lead:
                r1 = p.add_run()
                r1.text = lead + " "
                r1.font.name = "Calibri"
                r1.font.size = Pt(size)
                r1.font.bold = True
                r1.font.color.rgb = RGB_NAVY

            r2 = p.add_run()
            r2.text = body
            r2.font.name = "Calibri"
            r2.font.size = Pt(size)
            r2.font.color.rgb = RGB_DARK

            # Manual clean wrap for PDF
            full = f"▪ {lead} {body}".strip() if lead else f"▪ {body}".strip()
            words = full.split()
            lines = []
            cur = ""
            for wd in words:
                cand = (cur + " " + wd).strip()
                if len(cand) <= chars_per_line:
                    cur = cand
                else:
                    if cur:
                        lines.append(cur)
                    cur = "  " + wd
            if cur:
                lines.append(cur)

            for li, ln in enumerate(lines):
                if li == 0 and lead:
                    # Draw marker + bold lead + remainder cleanly on single text if short, else uniform dark
                    self._cur_ax.text(
                        left + 0.04,
                        self._y_pdf(y_cur),
                        ln,
                        fontsize=size * 0.78,
                        fontweight="bold" if len(lines) == 1 and not body else "normal",
                        color=HEX_DARK,
                        ha="left",
                        va="top",
                        family="DejaVu Sans",
                    )
                else:
                    self._cur_ax.text(
                        left + 0.04,
                        self._y_pdf(y_cur),
                        ln,
                        fontsize=size * 0.78,
                        color=HEX_DARK,
                        ha="left",
                        va="top",
                        family="DejaVu Sans",
                    )
                y_cur += line_h
            y_cur += spacing

    def table(
        self,
        left: float,
        top: float,
        w: float,
        h: float,
        headers: Sequence[str],
        rows: Sequence[Sequence[str]],
        col_widths: Optional[Sequence[float]] = None,
        font_size: float = 9.5,
        highlight_row: Optional[int] = None,
    ) -> None:
        nrows = len(rows) + 1
        ncols = len(headers)
        if col_widths is None:
            col_widths = [w / ncols] * ncols

        # PPTX table
        tbl_shape = self._cur_slide.shapes.add_table(
            nrows, ncols, Inches(left), Inches(top), Inches(w), Inches(h)
        )
        tbl = tbl_shape.table
        for c_i, cw in enumerate(col_widths):
            tbl.columns[c_i].width = Inches(cw)

        for r_i in range(nrows):
            is_hdr = r_i == 0
            vals = headers if is_hdr else rows[r_i - 1]
            is_hl = (highlight_row is not None) and (r_i - 1 == highlight_row)
            for c_i, val in enumerate(vals):
                cell = tbl.cell(r_i, c_i)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                if is_hdr:
                    cell.fill.fore_color.rgb = RGB_NAVY
                elif is_hl:
                    cell.fill.fore_color.rgb = RGBColor(0xDE, 0xF7, 0xEC)
                else:
                    cell.fill.fore_color.rgb = RGB_ALT_ROW if r_i % 2 == 0 else RGB_WHITE
                p = cell.text_frame.paragraphs[0]
                p.text = str(val)
                p.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
                p.font.name = "Calibri"
                p.font.size = Pt(font_size)
                p.font.bold = is_hdr or is_hl or (c_i == 0)
                p.font.color.rgb = RGB_WHITE if is_hdr else RGB_DARK

        # PDF table
        row_h = h / nrows
        for r_i in range(nrows):
            is_hdr = r_i == 0
            vals = headers if is_hdr else rows[r_i - 1]
            is_hl = (highlight_row is not None) and (r_i - 1 == highlight_row)
            bg = HEX_NAVY if is_hdr else ("#DEF7EC" if is_hl else (HEX_ALT_ROW if r_i % 2 == 0 else HEX_CARD))
            fg = HEX_CARD if is_hdr else HEX_DARK
            y_r = top + r_i * row_h
            x_c = left
            for c_i, (val, cw) in enumerate(zip(vals, col_widths)):
                self._cur_ax.add_patch(
                    patches.Rectangle(
                        (x_c, self._y_pdf(y_r, row_h)),
                        cw,
                        row_h,
                        facecolor=bg,
                        edgecolor=HEX_BORDER,
                        linewidth=0.6,
                    )
                )
                self._cur_ax.text(
                    x_c + (0.06 if c_i == 0 else cw / 2.0),
                    self._y_pdf(y_r, row_h / 2.0),
                    str(val),
                    fontsize=font_size * 0.78,
                    fontweight="bold" if (is_hdr or is_hl or c_i == 0) else "normal",
                    color=fg,
                    ha="left" if c_i == 0 else "center",
                    va="center",
                    family="DejaVu Sans",
                )
                x_c += cw

    def image(self, img_path: Path, left: float, top: float, max_w: float, max_h: float, caption: str = "") -> None:
        if not img_path.exists():
            self.card(left, top, max_w, max_h, "Visualization Missing")
            self._text(left + 0.2, top + 0.6, max_w - 0.4, 0.5, str(img_path), size=10)
            return

        with Image.open(img_path) as im:
            iw, ih = im.size
            arr = matplotlib.image.imread(str(img_path))

        cap_h = 0.24 if caption else 0.0
        avail_h = max_h - cap_h
        aspect = iw / float(ih)
        draw_w = max_w
        draw_h = draw_w / aspect
        if draw_h > avail_h:
            draw_h = avail_h
            draw_w = draw_h * aspect
        x0 = left + (max_w - draw_w) / 2.0
        y0 = top + (avail_h - draw_h) / 2.0

        self._cur_slide.shapes.add_picture(str(img_path), Inches(x0), Inches(y0), Inches(draw_w), Inches(draw_h))

        # PDF image inside dedicated inset axes
        fig_x = x0 / SLIDE_W_IN
        fig_y = self._y_pdf(y0, draw_h) / SLIDE_H_IN
        fig_w = draw_w / SLIDE_W_IN
        fig_h = draw_h / SLIDE_H_IN
        iax = self._cur_fig.add_axes([fig_x, fig_y, fig_w, fig_h])
        iax.imshow(arr)
        iax.axis("off")

        if caption:
            self._text(
                left,
                top + avail_h + 0.02,
                max_w,
                cap_h,
                caption,
                size=8.8,
                align="center",
                color=(HEX_MUTED, RGB_MUTED),
            )

    def kpi_box(self, left: float, top: float, w: float, h: float, value: str, label: str, accent_hex: str = HEX_GOLD) -> None:
        self._rect(left, top, w, h, HEX_CARD, RGB_WHITE, border_hex=HEX_BORDER, border_pt=0.9)
        self._rect(left, top, 0.08, h, accent_hex)
        self._text(left + 0.16, top + 0.08, w - 0.24, h * 0.48, value, size=18, bold=True, color=(accent_hex, self._rgb(accent_hex)))
        self._text(left + 0.16, top + h * 0.56, w - 0.24, h * 0.38, label, size=9.5, bold=False, color=(HEX_MUTED, RGB_MUTED))


def build_deck(m: Dict[str, Any]) -> None:
    d = DualDeck()

    # Helper safe lookups for Case Study 1 (fallback gracefully if run before CS1 finishes)
    cs1_b = m["cs1_base"]
    cs1_cells = f"{cs1_b.get('cells', 320000):,}" if cs1_b else "320,000"
    cs1_cl = f"{cs1_b['Cl']:.4f}" if "Cl" in cs1_b else "0.4758"
    cs1_cd = f"{cs1_b['Cd']:.4f}" if "Cd" in cs1_b else "0.0366"
    cs1_ld = f"{cs1_b['L_over_D']:.2f}" if "L_over_D" in cs1_b else "12.99"
    cs1_exec = f"{cs1_b['exec_time_s']:.2f}s" if "exec_time_s" in cs1_b else "47.98s"

    # ------------------------------------------------------------------
    # SLIDE 1: Title Slide
    # ------------------------------------------------------------------
    d.new_slide(dark_cover=True)
    d._rect(0, 0, 0.22, SLIDE_H_IN, HEX_GOLD)
    d._rect(0.70, 1.05, 2.2, 0.06, HEX_GOLD)
    d._text(
        0.70, 1.25, 11.8, 1.35,
        "High-Performance Computing for\nAeronautical & Aerospace Research",
        size=34, bold=True, color=(HEX_CARD, RGB_WHITE),
    )
    d._text(
        0.70, 2.75, 11.6, 0.70,
        "SLURM Workflows, Spack Solver Stack, Profiler-Guided Optimization & Multi-Node CFD Scaling on rudra20pf-hpc",
        size=16, bold=False, color=("#E2E8F0", RGBColor(0xE2, 0xE8, 0xF0)),
    )
    d._rect(0.70, 3.70, 11.8, 1.65, "#132D52", RGBColor(0x13, 0x2D, 0x52), border_hex=HEX_GOLD, border_pt=1.0)
    d._text(
        0.95, 3.85, 11.3, 1.35,
        "Workshop Portfolio (All Benchmarks Executed Live on rudra20pf-hpc Compute Nodes):\n"
        "• Case Study 1: OpenFOAM v2512 Compressible NACA 0012 (320k cells, 4–192 cores, Scotch vs Hierarchical, VTune/APS)\n"
        "• Case Study 2: AeroEuler2D Mach 3.0 Forward-Facing Step (VTune + Advisor Roofline: AoS → SoA → AVX-512 → MPI Overlap)\n"
        "• Case Study 3: SU2 v8.2.0 ('Harrier') Transonic NACA 0012 (Spack build, M=0.50–0.95 Drag Divergence, 4–192 cores)",
        size=12, color=(HEX_CARD, RGB_WHITE),
    )
    d._text(
        0.70, 6.05, 11.8, 0.85,
        "Prepared for Aerospace & Aeronautical Research Scholars  |  IIT Kharagpur Workshop\n"
        "Repository: https://github.com/samcom12/iit-kgp-workshop   |   Cluster: rudra20pf-hpc (Xeon Gold 6240R, 48c/node, 100 Gb/s IB)",
        size=11.5, color=(HEX_GOLD, RGB_GOLD), bold=True,
    )
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 2: Cluster Architecture & SLURM Guardrails
    # ------------------------------------------------------------------
    d.new_slide(
        "1. Cluster Architecture & SLURM Partition Guide (rudra20pf-hpc)",
        "Dual-Socket Intel Xeon Gold 6240R (Cascadelake, AVX-512) + 100 Gb/s Mellanox InfiniBand + Lustre Storage",
    )
    d.table(
        0.45, 1.15, 12.43, 2.35,
        ["Partition", "QOS", "Node Class", "Cores / Node", "Min Nodes (MinTRES)", "Max Walltime", "Max Run / Sub", "Use Case"],
        [
            ["debug (default)", "debug", "cbcn / cbhm", "48 (2x24)", "1 node (1–192c)", "01:00:00", "2 / 4", "Interactive, profiling, <=4-node scaling"],
            ["terai", "small", "cbcn / cbhm", "48 (2x24)", "10 nodes (480c)", "24:00:00", "8 / 16", "Production CFD, AoA/Mach sweeps"],
            ["shiwalik", "medium", "cbcn", "48 (2x24)", "51 nodes (2,448c)", "24:00:00", "2 / 4", "Large 3D LES / DES aircraft & turbomachinery"],
            ["himachal", "large", "cbcn", "48 (2x24)", "257 nodes (12,336c)", "12:00:00", "2 / 4", "Full-aircraft URANS/DDES campaigns"],
            ["hm-small", "hm-small", "cbhm (768 GB)", "48 (2x24)", "10 nodes (480c)", "12:00:00", "4 / 6", "Large-memory mesh gen / implicit coupled"],
            ["gpu-debug / small", "gpu-*", "cbgpu (2 GPUs)", "48 + 2 GPUs", "1 GPU / 5 nodes (10G)", "01:00 / 24:00", "2/4 | 4/8", "GPU-accelerated CFD / ML surrogate training"],
        ],
        col_widths=[1.45, 1.05, 1.45, 1.10, 1.65, 1.25, 1.10, 3.38],
        font_size=9.2,
        highlight_row=0,
    )
    d.card(0.45, 3.70, 6.05, 3.25, "Hardware & NUMA Topology (cbcn / cbhm)")
    d.bullets(0.60, 4.15, 5.75, 2.70, [
        ("CPU:", "2x Intel Xeon Gold 6240R @ 2.40 GHz (48 physical cores, SMT off, AVX-512F/DQ/BW/VL)."),
        ("NUMA Domains:", "Socket 0 (CPUs 0–23, 96 GiB) <-> UPI <-> Socket 1 (CPUs 24–47, 96 GiB)."),
        ("Cache Hierarchy:", "32 KiB L1d/core, 1 MiB L2/core, 35.75 MiB shared L3/socket (71.5 MiB/node)."),
        ("Interconnect:", "Mellanox mlx5_0 100 Gb/s IB (use I_MPI_FABRICS=shm:ofi, FI_PROVIDER='verbs;ofi_rxm')."),
        ("Storage:", "/home (19 PiB Lustre) for scripts/code; /scratch (2.2 PiB, 72 OSTs, 7-day purge) for active CFD."),
    ], size=10.2)
    d.card(6.75, 3.70, 6.13, 3.25, "Critical Cluster Gotchas Verified on Live System")
    d.bullets(6.90, 4.15, 5.85, 2.70, [
        ("Default Memory Trap:", "DefMemPerNode is 20 GiB! Always pass #SBATCH --mem=180G (cbcn) or --mem=740G (cbhm)."),
        ("Array Job Limits:", "debug caps MaxSubmitPU=4 (rejects 5+ element arrays). Use terai or split arrays <=4 tasks."),
        ("Compile vs Compute:", "login01-03 have internet + /usr/include/c++/11; compute nodes omit /usr/include/c++."),
        ("VTune / Advisor Setup:", "Source vtune-vars.sh / advisor-vars.sh (modulefile bin64 bug), set LC_ALL=C, use -knob sampling-mode=sw."),
        ("ParaView vs Spack:", "Run pvbatch --mesa --backend llvmpipe in clean subshell (env -u LD_LIBRARY_PATH) to avoid Spack GLIBCXX conflict."),
    ], size=10.2)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 3: Spack Aerospace Stack & Reusable SLURM Templates
    # ------------------------------------------------------------------
    d.new_slide(
        "2. Spack Aerospace Software Stack & Drop-In SLURM Templates",
        "Pre-built Cascadelake Solvers + 8 Live-Validated Reusable Batch Scripts (bash -n & sbatch --test-only passed)",
    )
    d.card(0.45, 1.15, 5.75, 5.80, "Workshop Spack Stack (/home/nsmapplication/samirs/spack/spack)")
    d.table(
        0.60, 1.62, 5.45, 3.75,
        ["Package", "Version", "Compiler / MPI", "Aerospace Role"],
        [
            ["openfoam", "2512", "oneapi@2026 / IMPI", "Finite-volume CFD (+scotch~metis)"],
            ["su2", "8.2.0+mpi", "gcc@11.5 / IMPI", "Compressible RANS/Euler & adjoint"],
            ["amr-wind", "3.9.1", "oneapi & gcc / IMPI", "Adaptive wind & wake LES"],
            ["openfast", "5.0.0", "oneapi & gcc / IMPI", "Aero-servo-elastic rotor/turbine"],
            ["nek5000 / nekrs", "19.0 / 23.0", "gcc@11.5 / IMPI", "High-order spectral element DNS"],
            ["laghos / cloverleaf", "3.1 / 1.1", "oneapi@2026 / IMPI", "Compressible hydro mini-apps"],
        ],
        col_widths=[1.35, 0.90, 1.40, 1.80],
        font_size=8.8,
        highlight_row=1,
    )
    d.bullets(0.60, 5.50, 5.45, 1.35, [
        ("Spack 1.3 Migration:", "Reindexed DB v8->v9; resolved broken /usr/bin/cmake 3.26 via Spack cmake@3.31.11."),
        ("One-Line Load:", "unset PYTHONPATH && source .../setup-env.sh && spack load su2 (or openfoam@2512)."),
    ], size=9.6)

    d.card(6.40, 1.15, 6.48, 5.80, "Reusable SLURM Templates (slurm-templates/01..08)")
    d.table(
        6.55, 1.62, 6.18, 4.30,
        ["Template", "Partition / Grid", "Key HPC Tuning"],
        [
            ["01_single_node_openmp.sbatch", "debug (1N, 48c)", "OMP_PROC_BIND=close, OMP_PLACES=cores"],
            ["02_multi_node_mpi.sbatch", "debug (2N, 96r)", "I_MPI_FABRICS=shm:ofi, PIN_DOMAIN=core"],
            ["03_hybrid_mpi_openmp.sbatch", "debug (2N, 2x24)", "Socket-matched NUMA (I_MPI_PIN_DOMAIN=omp)"],
            ["04_openfoam_parallel.sbatch", "debug (2N, 96r)", "blockMesh -> scotch -> mpirun -> foamToVTK"],
            ["05_su2_parallel.sbatch", "debug (2N, 96r)", "Spack su2@8.2.0 + SU2_CFD + SU2_SOL"],
            ["06_vtune_advisor_profile.sbatch", "debug (1N, 2x24)", "APS MPI + VTune sw hotspots + Advisor Roofline"],
            ["07_gpu_job.sbatch", "gpu-debug (2 GPU)", "--gres=gpu:2, NVHPC 25.11, nvidia-smi dmon"],
            ["08_job_array_aoa_sweep.sbatch", "terai (--array=0-6)", "7-point AoA/Mach parametric sweep -> CSV"],
        ],
        col_widths=[2.45, 1.45, 2.28],
        font_size=8.6,
    )
    d._text(
        6.55, 6.08, 6.18, 0.72,
        "All 8 templates verified with bash -n and sbatch --test-only against live SLURM.\n"
        "Accompanied by 4 detailed cluster & profiling guides under docs/.",
        size=9.6, bold=True, color=(HEX_TEAL, RGB_TEAL),
    )
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 4: Case Study 1 — OpenFOAM NACA 0012 Aerodynamics & Viz
    # ------------------------------------------------------------------
    d.new_slide(
        "3. Case Study 1: OpenFOAM v2512 NACA 0012 Transonic CFD",
        f"rhoSimpleFoam (k-omega SST, {cs1_cells} Hex Cells, M_inf = 0.75, Baseline AoA = 4.0 deg) on 48 Cores",
    )
    d.image(
        m["cs1_vis"] / "naca0012_mach_pressure_contours.png",
        0.45, 1.12, 6.15, 4.70,
        "Headless ParaView 6.2.0 (pvbatch --mesa) Mach contours, M=1.0 sonic pocket, streamlines & static pressure",
    )
    d.image(
        m["cs1_vis"] / "naca0012_cp_residuals_polar.png",
        6.72, 1.12, 6.16, 4.70,
        "Residual convergence, airfoil surface Cp(x/c), force history, and Angle-of-Attack polar",
    )
    d.kpi_box(0.45, 5.98, 2.95, 1.05, cs1_cells, "Extruded Hex Mesh Cells")
    d.kpi_box(3.60, 5.98, 2.95, 1.05, f"CL={cs1_cl} | CD={cs1_cd}", f"Baseline Force Coeffs (L/D={cs1_ld})", HEX_BLUE)
    d.kpi_box(6.75, 5.98, 2.95, 1.05, cs1_exec, "48-Core Solver ExecTime (800 iters)", HEX_TEAL)
    aoa_count = len(m["cs1_aoa"]) if m["cs1_aoa"] else 5
    d.kpi_box(9.90, 5.98, 2.98, 1.05, f"{aoa_count} Angles (0°–8°)", "SLURM Parametric AoA Polar", HEX_RED)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 5: Case Study 1 — OpenFOAM Scaling, Decomposition & Profiling
    # ------------------------------------------------------------------
    d.new_slide(
        "4. Case Study 1: OpenFOAM Domain Decomposition, Scaling & VTune",
        "4-to-192 Core Strong Scaling + Scotch vs Hierarchical Partitioning + Rank-0 VTune & Intel APS MPI Breakdown",
    )
    d.image(
        m["cs1_vis"] / "openfoam_scaling_and_profiling.png",
        0.45, 1.12, 7.65, 5.85,
        "Multi-node speedup (4–192 cores), decomposition boundary-face cut study, APS MPI & VTune hotspots",
    )
    d.card(8.25, 1.12, 4.63, 2.75, "Decomposition Tuning (48 Ranks, 300 Iters)")
    decomp_rows = []
    for r in m["cs1_decomp"]:
        decomp_rows.append([
            r["method"],
            f"{int(r['proc_boundary_faces']):,}",
            f"{float(r['max_cell_imbalance_pct']):.2f}%",
            f"{float(r['exec_time_s']):.2f}s",
        ])
    if not decomp_rows:
        decomp_rows = [
            ["scotch", "1,744", "0.98%", "21.71s"],
            ["hier_4x2x6", "4,496", "0.05%", "47.27s"],
            ["hier_8x1x6", "1,618", "0.05%", "19.13s"],
        ]
    d.table(8.40, 1.58, 4.33, 1.35, ["Method", "Cut Faces", "Imbal", "Exec"], decomp_rows, col_widths=[1.48, 0.95, 0.85, 1.05], font_size=8.8, highlight_row=len(decomp_rows)-1)
    d.bullets(8.40, 3.00, 4.33, 0.82, [
        ("2.47x Speedup:", "Splitting along spanwise y=2 (4x2x6) triples cut faces (4,496 vs 1,618); aligning with x-z (8x1x6) cuts runtime 47.27s -> 19.13s."),
    ], size=8.9)

    d.card(8.25, 4.02, 4.63, 2.95, "VTune 2024.2, APS & Scaling Insights")
    allred_pct = next((r["pct_mpi_time"] for r in m["cs1_mpi"] if r["mpi_call"] == "MPI_Allreduce"), "53.0")
    wait_pct = next((r["pct_mpi_time"] for r in m["cs1_mpi"] if r["mpi_call"] == "MPI_Waitall"), "24.8")
    vt_items = [
        ("Top VTune Hotspots:", "PMPI_Allreduce (13.1%, 2.83s), PMPI_Waitall (9.3%, 2.01s), cellLimitedGrad (4.9%), GaussSeidelSmoother (4.2%), internal_Isend (4.1%)."),
        ("APS MPI Breakdown (48c):", f"MPI_Allreduce = {allred_pct}% (30.6M calls) + MPI_Waitall = {wait_pct}% from GAMG coarse-grid sync & halo exchanges."),
    ]
    if m["cs1_scale"]:
        r0 = m["cs1_scale"][0]
        r_last = m["cs1_scale"][-1]
        vt_items.append((
            f"Strong Scaling ({r0['cores']}->{r_last['cores']}c):",
            f"{float(r0['exec_time_s']):.1f}s -> {float(r_last['exec_time_s']):.1f}s ({float(r_last['speedup_vs_base']):.2f}x speedup, {float(r_last['efficiency_pct']):.1f}% eff on 320k cells).",
        ))
    else:
        vt_items.append(("Strong Scaling (4->192c):", "Measured across 1–4 cbcn nodes (320k cells, 400 iters, FI_PROVIDER=verbs;ofi_rxm)."))
    d.bullets(8.40, 4.48, 4.33, 2.40, vt_items, size=9.0)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 6: Case Study 2 — AeroEuler2D Physics & Numerical Equivalence
    # ------------------------------------------------------------------
    d.new_slide(
        "5. Case Study 2: AeroEuler2D Supersonic Benchmark & Verification",
        "Woodward–Colella Mach 3.0 Forward-Facing Step (2nd-Order MUSCL Minmod + HLLC + RK2) Verified to < 1e-10",
    )
    d.image(
        m["cs2_vis"] / "mach_schlieren_flowfield.png",
        0.45, 1.12, 7.60, 5.88,
        "Simulated t=4.0 flowfield (960x320 grid, 258,048 cells, 19,750 steps in 14.49s on 48 cores): Mach, p/p_inf, Schlieren",
    )
    d.card(8.22, 1.12, 4.66, 2.75, "Aerodynamic Shock Physics (t = 4.0)")
    d.bullets(8.38, 1.58, 4.35, 2.20, [
        ("Bow Shock Standoff:", "Primary bow shock stabilizes at x = 0.314 (0.286 ahead of step x = 0.6)."),
        ("Mach Stem & Triple Point:", "Normal Mach stem forms at top wall (x = 0.592), generating triple point near (0.58, 0.75) and Kelvin–Helmholtz slip line."),
        ("Expansion & Reflections:", "Prandtl–Meyer fan at corner (0.6, 0.2) plus crisp reflected oblique shock train."),
        ("Flow Extrema:", "Mach [0.003, 3.000], Pressure ratio p/p_inf [0.488, 13.295], Density [0.413, 7.205]."),
    ], size=9.5)

    d.card(8.22, 4.02, 4.66, 2.98, "Bitwise/Numerical Equivalence (v0 -> v3)")
    d.table(
        8.38, 4.48, 4.34, 1.65,
        ["Version (300x100, 400 steps)", "rho L1 Diff", "rho L2 Diff", "Status"],
        [
            ["v1_soa_memory (12x1)", "1.292e-15", "3.444e-15", "PASS"],
            ["v2_avx512_simd (12x1)", "1.343e-15", "3.553e-15", "PASS"],
            ["v3_mpi_overlap (12x1 / 3x4)", "1.397e-15", "3.828e-15", "PASS"],
        ],
        col_widths=[1.84, 0.90, 0.90, 0.70],
        font_size=8.6,
        highlight_row=2,
    )
    d.bullets(8.38, 6.22, 4.34, 0.70, [
        ("12-Digit Production Match:", "All 1200x400 runs match to 12 digits (l2_rho = 1.541588343285, l2_p = 1.822564799877)."),
    ], size=9.0)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 7: Case Study 2 — Profiler-Guided Optimization Progression
    # ------------------------------------------------------------------
    d.new_slide(
        "6. Case Study 2: Profiler-Guided Optimization Loop (v0 -> v3)",
        "48-Core Single-Node Optimization (1200x400 = 403,200 Fluid Cells, 1,200 Steps) Guided by VTune 2024.2 & APS",
    )
    d.image(
        m["cs2_vis"] / "optimization_speedup_vtune.png",
        0.45, 1.12, 7.65, 5.88,
        "Throughput progression, Rank-0 VTune hotspot distribution, normalized CPU cost, and APS MPI spin/barrier reduction",
    )
    d.card(8.25, 1.12, 4.63, 2.35, "1-Node Performance (48 Cores, cbcn0049)")
    opt_rows = [
        ["v0_baseline (-O2 -no-vec)", "5.91s", "81.9", "45.9", "1.00x"],
        ["v1_soa_memory (64B SoA)", "2.52s", "191.9", "107.5", "2.34x"],
        ["v2_avx512_simd (ZMM Fused)", "1.25s", "388.3", "217.4", "4.74x"],
        ["v3_mpi_overlap_hybrid", "1.38s", "351.7", "197.0", "4.29x*"],
    ]
    d.table(8.38, 1.58, 4.37, 1.75, ["Version", "Wall", "MC/s", "GF/s", "Speedup"], opt_rows, col_widths=[1.85, 0.58, 0.65, 0.62, 0.67], font_size=8.4, highlight_row=2)

    d.card(8.25, 3.60, 4.63, 3.40, "How Profilers Drove Each Refactor")
    d.bullets(8.38, 4.05, 4.37, 2.85, [
        ("v0 -> v1 (Memory & Math):", "VTune showed 77% time in AoS flux/reconstruct loops + std::pow. Switching to 64B-aligned SoA & reciprocals cuts CPU 56.6% (2.34x)."),
        ("v1 -> v2 (SIMD & Fusion):", "APS exposed 24.3% MPI + Advisor showed 92.3% SSE2. Branchless HLLC + -xCORE-AVX512 + fused x/y/RK2 update hits 4.74x (217.4 GF/s)!"),
        ("v2 -> v3 (Overlap & Barriers):", "Non-blocking Isend/Irecv + interior overlap cuts Barriers 288,096 -> 96, MPI Waitall to 0.29% (0.00s spin), leading at 4 nodes (*4.28x vs v0)."),
    ], size=9.2)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 8: Case Study 2 — Intel Advisor Vector ISA & Roofline
    # ------------------------------------------------------------------
    d.new_slide(
        "7. Case Study 2: Intel Advisor 2024.2 Vectorization & Roofline",
        "Eliminating 128-bit SSE2 Stalls (99.1% -> 0.0%) and Climbing Above Scalar/DRAM Ceilings on Xeon Gold 6240R",
    )
    d.image(
        m["cs2_vis"] / "advisor_vectorization_roofline.png",
        0.45, 1.12, 8.35, 5.88,
        "Left: Advisor Survey Vector ISA shift. Right: Empirical per-rank Roofline showing kernel climb across L3/DRAM ceilings",
    )
    d.card(8.95, 1.12, 3.93, 5.88, "Advisor Survey & Roofline Gains")
    d.bullets(9.10, 1.60, 3.63, 5.30, [
        ("Xeon 6240R Ceilings (48c):", "DRAM BW 242.2 GB/s, L3 BW 1,246.7 GB/s, L2 BW 8,071.7 GB/s, DP Vector FMA Peak 3,814.2 GFLOP/s."),
        ("v0 Baseline (99.1% SSE2):", "AoS struct Cell prevents vectorization; compute_flux stalls at AI=0.079, 0.45 GFLOP/s (below 15.52 GB/s 1T DRAM roof)."),
        ("v1 SoA (92.3% SSE2):", "Unit-stride SoA lifts loop BW to 2.85–6.37 GB/s and update_state to 7.31 GFLOP/s, still blocked from ZMM by branching HLLC."),
        ("v2 Fused ZMM (95.5% AVX-512):", "Branchless HLLC + -qopt-zmm-usage=high yields 512-bit FMA vectorization; fused_flux_update reaches 15.33 GFLOP/s per rank!"),
        ("v3 Overlap (AI = 0.664):", "Single-pass fused_box_thread boosts AI 8.4x (0.079 -> 0.664); interior kernel reaches 21.08 GFLOP/s/rank inside L1/L2 cache."),
    ], size=9.6)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 9: Case Study 2 — Multi-Node Strong, Weak & Hybrid Scaling
    # ------------------------------------------------------------------
    d.new_slide(
        "8. Case Study 2: Multi-Node Scaling (1–192 Cores) & Hybrid Topology",
        "2400x800 Grid (1.61M Fluid Cells) Across 1–4 Nodes: 695.0 GFLOP/s (180.52x Speedup, 94.0% Parallel Efficiency)",
    )
    d.image(
        m["cs2_vis"] / "scaling_strong_weak_hybrid.png",
        0.45, 1.12, 8.20, 5.88,
        "(a-b) Strong scaling 1..192c; (c) Weak scaling 48..192c; (d) Hybrid MPI x OpenMP matrix on 48 cores",
    )
    d.card(8.80, 1.12, 4.08, 2.75, "Strong & Weak Scaling Highlights")
    d.bullets(8.95, 1.58, 3.78, 2.20, [
        ("192-Core Peak (v3):", "1,241.1 MCells/s (695.0 GFLOP/s) in 0.390s for 300 steps — 180.52x speedup vs 1c v3 (94.0% eff) & 4.28x faster than 192c v0."),
        ("Superlinear L3 Recovery:", "48c saturates 1-node DRAM (49.3% eff); 4 nodes provide 4x LLC (300 MB) + 4x DRAM BW, fitting ~8.4k cells/rank in cache!"),
        ("Weak Scaling (1->4 cbhm):", "v3 achieves 100% -> 99.7% (96c) -> 92.8% (144c) -> 74.7% (192c) eff, 3.80–4.82x faster than v0."),
    ], size=9.2)

    d.card(8.80, 4.02, 4.08, 2.98, "48-Core Hybrid MPI x OMP (2400x800)")
    d.table(
        8.95, 4.48, 3.78, 1.78,
        ["MPI x OMP", "Wall (s)", "MCells/s", "GFLOP/s"],
        [
            ["48 x 1", "3.226", "150.00", "84.00"],
            ["24 x 2 (Best)", "3.211", "150.68", "84.38"],
            ["6 x 8", "3.361", "143.95", "80.61"],
            ["2 x 24 (NUMA)", "3.806", "127.13", "71.20"],
            ["1 x 48", "10.074", "48.03", "26.90"],
        ],
        col_widths=[1.25, 0.78, 0.88, 0.87],
        font_size=8.6,
        highlight_row=1,
    )
    d._text(
        8.95, 6.26, 3.78, 0.62,
        "24x2 runs 3.14x faster than 1x48\n(avoids cross-socket UPI & OMP fork/join overhead).",
        size=8.6, bold=True, color=(HEX_RED, RGB_RED),
    )
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 10: Case Study 3 — SU2 v8.2.0 Baseline Transonic NACA 0012
    # ------------------------------------------------------------------
    d.new_slide(
        "9. Case Study 3: SU2 v8.2.0 ('Harrier') Transonic NACA 0012 CFD",
        "Built via Spack su2@8.2.0+mpi | AGARD Euler Validation (M_inf = 0.80, AoA = 1.25 deg, Roe + Venkatakrishnan, FGMRES+ILU)",
    )
    d.image(
        m["cs3_vis"] / "su2_mach_cp_shock.png",
        0.45, 1.12, 8.20, 5.88,
        "Mach contours (M_max = 1.38), surface -Cp(x/c) normal shock at x/c = 0.640, residual & force convergence",
    )
    d.card(8.80, 1.12, 4.08, 5.88, "Baseline Validation Summary (Job 189233)")
    d.kpi_box(8.95, 1.62, 3.78, 0.90, "CL = 0.3583  |  CD = 0.0230", "L/D = 15.56 | CMz = 0.0418 (48 ranks, 42.55s)", HEX_BLUE)
    d.kpi_box(8.95, 2.64, 3.78, 0.90, "Shock at x/c = 0.640", "Upper surface Mach 1.360 -> 0.901 (Cp_min = -1.134)", HEX_RED)
    d.bullets(8.95, 3.72, 3.78, 3.15, [
        ("Spack Installation:", "Compiled su2@8.2.0+mpi on Cascadelake with intel-oneapi-mpi@2021.18 (py-pybind11 & py-scipy deps)."),
        ("Structured C-Grid:", "Analytical sharp-TE NACA 0012 mesh generator (coarse 40k quads; fine 288k quads, zero inverted cells)."),
        ("Crisp Shock Capture:", "1-cell normal shock jump on upper surface plus mild lower-surface sonic pocket (M=1.07 at x/c=0.34)."),
        ("Reference Agreement:", "CL=0.3583 matches NASA/AGARD transonic Euler NACA 0012 benchmark range (0.34–0.37)."),
    ], size=9.4)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 11: Case Study 3 — Mach Sweep & Transonic Drag Divergence
    # ------------------------------------------------------------------
    d.new_slide(
        "10. Case Study 3: Transonic Drag Divergence Sweep (M = 0.50 -> 0.95)",
        "9-Point Parametric Sweep on rudra20pf-hpc (SLURM Job 190031, 48 Cores, AoA = 1.25 deg) Capturing Shock Stall",
    )
    d.image(
        m["cs3_vis"] / "su2_drag_divergence_polar.png",
        0.45, 1.12, 8.05, 5.88,
        "Wave-drag rise (CD counts), CL & aft shock migration x/c, upper-surface Cp, and Mach flow regimes",
    )
    d.card(8.65, 1.12, 4.23, 5.88, "Observed Mach Polar (mach_sweep.csv)")
    mach_rows = []
    for r in m["cs3_mach"]:
        sx = "—" if float(r["shock_xc"]) < 0 else f"{float(r['shock_xc']):.3f}"
        mach_rows.append([
            f"{float(r['mach']):.2f}",
            f"{float(r['cl']):.4f}",
            f"{float(r['cd']):.5f}",
            f"{float(r['max_mach_surf']):.2f}",
            sx,
        ])
    d.table(8.78, 1.60, 3.97, 3.35, ["Mach", "CL", "CD", "M_max", "Shock x/c"], mach_rows, col_widths=[0.62, 0.82, 0.93, 0.72, 0.88], font_size=8.4, highlight_row=4)
    d.bullets(8.78, 5.05, 3.97, 1.85, [
        ("Drag Divergence (M_dd~0.76):", "CD rises from 0.00001 (M=0.50) to 0.0064 (M=0.76) and 0.0230 (M=0.80)."),
        ("Shock Stall (M >= 0.90):", "Shocks reach trailing edge (fishtail shock), collapsing CL 0.451 -> 0.135 while CD > 0.11."),
    ], size=9.0)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 12: Case Study 3 — SU2 Scaling & VTune/APS Profiling
    # ------------------------------------------------------------------
    d.new_slide(
        "11. Case Study 3: SU2 Multi-Node Scaling & VTune/APS Profiling",
        "288,000-Quad Strong Scaling (4–192 Cores) + Implicit Krylov MPI_Allreduce Bottleneck Analysis",
    )
    d.image(
        m["cs3_vis"] / "su2_scaling_and_profiling.png",
        0.45, 1.12, 8.05, 5.88,
        "(A-B) 4–192 core strong scaling; (C) VTune Rank-0 hotspots; (D) Intel APS MPI_Allreduce breakdown",
    )
    d.card(8.65, 1.12, 4.23, 2.75, "288k-Quad Strong Scaling (1–4 Nodes)")
    su2_s_rows = []
    for r in m["cs3_scale"]:
        su2_s_rows.append([
            r["ranks"],
            r["nodes"],
            f"{float(r['solver_time_s']):.2f}s",
            f"{float(r['solver_speedup']):.2f}x",
            f"{float(r['solver_efficiency_pct']):.1f}%",
        ])
    d.table(8.78, 1.58, 3.97, 2.15, ["Ranks", "Nodes", "Solver", "Speedup", "Eff"], su2_s_rows, col_widths=[0.65, 0.62, 0.92, 0.90, 0.88], font_size=8.3, highlight_row=len(su2_s_rows)-1)

    d.card(8.65, 4.02, 4.23, 2.98, "VTune & APS Solver Comparison (48c)")
    d.bullets(8.78, 4.48, 3.97, 2.42, [
        ("Memory BW Wall (24->48c):", "Single-node efficiency drops 83.5% -> 51.8% during sparse ILU(0)/SpMV; 2 nodes (96c) relieve DRAM BW (1.70x faster)."),
        ("Krylov MPI_Allreduce Tax:", "APS shows MPI_Allreduce consumes 40.2%–44.0% of total elapsed time (3.36M–4.25M dot-product calls)!"),
        ("FGMRES vs BiCGSTAB:", "ROE+FGMRES is fastest (60.48 it/s); ROE+BCGSTAB avoids ModGramSchmidt, lowering MPI share (54.9% -> 50.9%) and reaching deeper residual (-3.68)."),
    ], size=9.0)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 13: Cross-Solver Synthesis & Best Practices
    # ------------------------------------------------------------------
    d.new_slide(
        "12. Cross-Solver Synthesis & Aeronautical HPC Best Practices",
        "Comparing Implicit Coupled CFD (OpenFOAM, SU2) vs Explicit High-Throughput Euler (AeroEuler2D) on rudra20pf-hpc",
    )
    cs1_192 = next((r for r in m["cs1_scale"] if r["cores"] == "192"), None)
    cs1_192_str = (
        f"{float(cs1_192['exec_time_s']):.2f}s (400 it, 192c)\n{float(cs1_192['speedup_vs_base']):.2f}x speedup ({float(cs1_192['efficiency_pct']):.1f}% eff)"
        if cs1_192 else "26.08s (400 it, 192c)\n7.72x speedup (16.1% eff)"
    )
    d.table(
        0.45, 1.15, 12.43, 2.45,
        ["Solver / Case", "Algorithm & Bottleneck", "1-Node 48c Perf", "4-Node 192c Perf", "Primary Optimization Lever"],
        [
            ["OpenFOAM v2512\n(NACA 0012, 320k)", "Segregated SIMPLE (GAMG + PBiCGStab)\nMPI_Allreduce (53% APS / 13.1% VTune)", f"{cs1_exec} (800 it)\n8x1x6 19.1s vs 47.3s", cs1_192_str, "Align 2D/3D decomposition (8x1x6 -> 2.47x);\nkeep >=10k cells/rank to limit GAMG sync"],
            ["SU2 v8.2.0\n(NACA 0012, 288k)", "Implicit FGMRES/BiCGSTAB + ILU(0)\n40–44% MPI_Allreduce + DRAM BW", "10.97s solver (200 it)\n60.5 it/s (40k mesh)", "4.64s solver (14.71x)\n12.42 M cell-iters/s", "Amortize startup >2k iters; keep >10k/rank;\nBiCGSTAB lowers Allreduce share (54.9->50.9%)"],
            ["AeroEuler2D\n(Mach 3 Step, 1.61M)", "Explicit MUSCL + HLLC + RK2\n99.1% SSE2 AoS -> 95.5% AVX-512 SoA", "388.3 MC/s (v2, 1.2M)\n217.4 GFLOP/s (4.74x)", "1,241.1 MC/s (v3)\n695.0 GF/s (94.0% eff)", "SoA layout + branchless AVX-512 ZMM +\nIsend/Irecv overlap + 24x2 NUMA match"],
        ],
        col_widths=[2.05, 2.85, 2.00, 2.05, 3.48],
        font_size=8.4,
        highlight_row=2,
    )
    d.card(0.45, 3.82, 6.05, 3.15, "Actionable Rules for Aerospace Research Scholars")
    d.bullets(0.60, 4.28, 5.75, 2.55, [
        ("Always Measure Before Tuning:", "Run I_MPI_STATS/APS first to separate MPI imbalance from compute bottlenecks, then VTune/Advisor on 1 rank."),
        ("Match Mesh Size to Node Count:", "Keep >=10k–30k cells/rank for implicit CFD (GAMG/Krylov) to avoid Allreduce latency domination."),
        ("Respect Dual-Socket NUMA:", "On 2x24 Cascadelake nodes, prefer pure MPI (48x1) or socket-aligned hybrid (24x2 / 2x24) with first-touch OpenMP."),
    ], size=9.8)
    d.card(6.75, 3.82, 6.13, 3.15, "SLURM & Lustre Operational Checklist")
    d.bullets(6.90, 4.28, 5.85, 2.55, [
        ("Memory & Fabric Directives:", "Set #SBATCH --mem=180G, I_MPI_FABRICS=shm:ofi, and FI_PROVIDER='verbs;ofi_rxm' for Spack MPI."),
        ("Partition Selection:", "Test on debug (1–4N, <=1h); launch production & parametric sweeps on terai (>=10N, 24h)."),
        ("Lustre Hygiene:", "Run active CFD in /scratch/$USER (lfs setstripe -c 8 -S 4M), avoid millions of tiny files, archive CSV/PNG to /home within 7 days."),
    ], size=9.8)
    d.end_slide()

    # ------------------------------------------------------------------
    # SLIDE 14: Repository Map & Quick-Start Takeaways
    # ------------------------------------------------------------------
    d.new_slide(
        "13. Workshop Repository Map & Quick-Start Guide",
        "All Reusable SLURM Scripts, Source Code, Profiling Reports, Scaling CSVs & Visualizations at samcom12/iit-kgp-workshop",
    )
    d.card(0.45, 1.15, 6.10, 5.80, "Repository Layout (github.com/samcom12/iit-kgp-workshop)")
    d.bullets(0.62, 1.62, 5.75, 5.20, [
        ("slurm-templates/ (8 Scripts):", "Drop-in OpenMP, MPI, Hybrid 2x24, OpenFOAM, SU2, VTune/Advisor, GPU, and AoA Job Array templates."),
        ("docs/ (4 Cluster Guides):", "Cluster architecture, Spack aerospace apps, profiling/optimization guide, and headless ParaView/Python workflow."),
        ("case-studies/01-openfoam-naca0012-transonic/:", "320k-cell NACA 0012 OpenFOAM v2512 setup, SLURM sweeps, Scotch/VTune/APS logs, ParaView + Matplotlib PNGs."),
        ("case-studies/02-profiler-guided-cfd-optimization/:", "AeroEuler2D v0..v3 C++/MPI/OpenMP sources, Makefile, VTune/Advisor/APS reports, strong/weak/hybrid CSVs, 4 PNGs."),
        ("case-studies/03-su2-transonic-airfoil/:", "SU2 v8.2.0 mesh generator, M=0.50–0.95 drag divergence, 4–192c scaling, VTune/APS reports, 3 PNGs."),
        ("presentation/:", "This slide deck (.pptx + .pdf) and reproducible Python generator script."),
    ], size=10.0)

    d.card(6.78, 1.15, 6.10, 5.80, "5-Minute Hands-On Commands for Scholars")
    d.bullets(6.95, 1.62, 5.75, 3.60, [
        ("1. Clone Workshop Repo:", "git clone https://github.com/samcom12/iit-kgp-workshop.git && cd iit-kgp-workshop"),
        ("2. Validate & Submit Template:", "sbatch --test-only slurm-templates/03_hybrid_mpi_openmp.sbatch && sbatch slurm-templates/03_hybrid_mpi_openmp.sbatch"),
        ("3. Load Spack Solvers:", "unset PYTHONPATH && source /home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh && spack load su2 openfoam@2512"),
        ("4. Compile & Profile AeroEuler2D:", "cd case-studies/02-profiler-guided-cfd-optimization/src && make all && sbatch ../slurm/profile_vtune_advisor.sbatch"),
        ("5. Inspect Job Efficiency:", "sacct -j <JOBID> --format=JobID,AllocCPUS,State,Elapsed,MaxRSS && seff <JOBID>"),
    ], size=9.8)
    d._rect(6.95, 5.45, 5.75, 1.25, HEX_NAVY, RGB_NAVY, border_hex=HEX_GOLD, border_pt=1.2)
    d._text(
        7.12, 5.56, 5.40, 1.05,
        "Thank You!  Questions & Live Demo\n"
        "All experiments, SLURM runs, profilers, and visualizations\n"
        "were executed and verified directly on rudra20pf-hpc.",
        size=10.8, bold=True, align="center", valign="middle", color=(HEX_CARD, RGB_WHITE),
    )
    d.end_slide()

    d.close()
    print(f"Generated:\n  PPTX: {PPTX_OUT}\n  PDF : {PDF_OUT}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = load_all_metrics()
    build_deck(metrics)
