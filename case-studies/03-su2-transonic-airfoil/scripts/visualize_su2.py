#!/usr/bin/env python3
"""
Publication-quality visualization suite for Case Study 3:
SU2 v8.2.0 ("Harrier") Compressible Transonic NACA 0012 CFD on rudra20pf-hpc.

Generates from ACTUAL SU2 outputs (flow.vtu, surface_flow.csv, history.csv,
mach_sweep.csv, su2_strong_scaling.csv, VTune CSVs, Intel APS MPI stats):
  1. results/visualizations/su2_mach_cp_shock.png
  2. results/visualizations/su2_drag_divergence_polar.png
  3. results/visualizations/su2_scaling_and_profiling.png

Usage:
    MPLCONFIGDIR=/tmp/mpl_$$ python3 scripts/visualize_su2.py
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import struct
import xml.etree.ElementTree as ET

# Must set headless backend & MPLCONFIGDIR before importing pyplot
os.environ.setdefault("MPLCONFIGDIR", f"/tmp/mpl_{os.getpid()}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.patches import Polygon
import numpy as np


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.framealpha": 0.92,
    "figure.facecolor": "white",
})


def naca0012_polygon() -> np.ndarray:
    """Return closed NACA 0012 polygon vertices (x, y) for plotting overlay."""
    u = np.linspace(0.0, 1.0, 200)
    x = 0.5 * (1.0 - np.cos(np.pi * u))
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4
    )
    yt[0] = 0.0
    yt[-1] = 0.0
    xs = np.concatenate([x, x[::-1]])
    ys = np.concatenate([yt, -yt[::-1]])
    return np.column_stack([xs, ys])


def parse_su2_vtu(vtu_path: str) -> dict[str, np.ndarray]:
    """Read SU2 raw-binary VTK XML (.vtu) into numpy arrays without external VTK."""
    with open(vtu_path, "rb") as f:
        data = f.read()

    app_tag = b'<AppendedData encoding="raw">'
    app_idx = data.index(app_tag) + len(app_tag)
    raw_start = data.index(b"_", app_idx) + 1
    xml_text = data[: data.index(b"<AppendedData")].decode("utf-8") + "</VTKFile>"
    root = ET.fromstring(xml_text)

    dtypes = {
        "Float32": np.float32,
        "Float64": np.float64,
        "Int32": np.int32,
        "Int64": np.int64,
        "UInt8": np.uint8,
    }
    arrays: dict[str, np.ndarray] = {}
    for da in root.findall(".//DataArray"):
        name = da.attrib.get("Name") or "Points"
        off = int(da.attrib["offset"])
        dt = dtypes[da.attrib["type"]]
        ncomp = int(da.attrib.get("NumberOfComponents", 1))
        nbytes = struct.unpack_from("<Q", data, raw_start + off)[0]
        count = nbytes // np.dtype(dt).itemsize
        arr = np.frombuffer(data, dtype=dt, count=count, offset=raw_start + off + 8)
        if ncomp > 1:
            arr = arr.reshape(-1, ncomp)
        arrays[name] = arr.copy()
    return arrays


def build_triangulation_crop(
    arrays: dict[str, np.ndarray],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> tuple[mtri.Triangulation, np.ndarray, np.ndarray]:
    """Build cropped matplotlib Triangulation from quad VTU arrays for fast, sharp rendering."""
    pts = arrays["Points"]
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    conn = arrays["connectivity"].reshape(-1, 4)

    # Keep quads with at least one vertex inside padded bounding box
    pad = 0.35
    in_box = (
        (x >= xlim[0] - pad) & (x <= xlim[1] + pad) &
        (y >= ylim[0] - pad) & (y <= ylim[1] + pad)
    )
    q_mask = np.any(in_box[conn], axis=1)
    q_sub = conn[q_mask]

    # Split each quad into two triangles
    tris = np.vstack([q_sub[:, [0, 1, 2]], q_sub[:, [0, 2, 3]]])
    triang = mtri.Triangulation(x, y, tris)
    return triang, arrays["Mach"].astype(np.float64), arrays["Pressure_Coefficient"].astype(np.float64)


def read_clean_csv(path: str) -> list[dict[str, float | str]]:
    """Read CSV stripping whitespace/quotes from headers and parsing floats when possible."""
    rows: list[dict[str, float | str]] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            cleaned: dict[str, float | str] = {}
            for k, v in raw.items():
                key = k.strip().strip('"')
                val_s = v.strip().strip('"')
                try:
                    cleaned[key] = float(val_s)
                except ValueError:
                    cleaned[key] = val_s
            rows.append(cleaned)
    return rows


def extract_surface_cp(surface_csv: str, mach_inf: float) -> dict[str, np.ndarray]:
    """Compute Cp and local Mach along upper and lower airfoil surfaces from surface_flow.csv."""
    rows = read_clean_csv(surface_csv)
    x = np.array([float(r["x"]) for r in rows])
    y = np.array([float(r["y"]) for r in rows])
    rho = np.array([float(r["Density"]) for r in rows])
    mx = np.array([float(r["Momentum_x"]) for r in rows])
    my = np.array([float(r["Momentum_y"]) for r in rows])
    energy = np.array([float(r["Energy"]) for r in rows])

    gamma = 1.4
    p = (gamma - 1.0) * (energy - 0.5 * (mx**2 + my**2) / rho)
    p_inf = 101325.0
    q_inf = 0.5 * gamma * p_inf * (mach_inf**2)
    cp = (p - p_inf) / q_inf
    mloc = np.sqrt(mx**2 + my**2) / (rho * np.sqrt(gamma * p / rho))

    upper = y >= 0.0
    lower = y <= 0.0
    iu = np.argsort(x[upper])
    il = np.argsort(x[lower])
    return {
        "xu": x[upper][iu],
        "cpu": cp[upper][iu],
        "mu": mloc[upper][iu],
        "xl": x[lower][il],
        "cpl": cp[lower][il],
        "ml": mloc[lower][il],
    }


def critical_cp(mach_inf: float, gamma: float = 1.4) -> float:
    """Isentropic critical pressure coefficient Cp* where local Mach = 1.0."""
    term = (2.0 + (gamma - 1.0) * mach_inf**2) / (gamma + 1.0)
    p_ratio = term ** (gamma / (gamma - 1.0))
    return (2.0 / (gamma * mach_inf**2)) * (p_ratio - 1.0)


def plot_mach_cp_shock(base_dir: str, out_path: str) -> bool:
    """Generate su2_mach_cp_shock.png from results/baseline/."""
    bdir = os.path.join(base_dir, "results", "baseline")
    vtu_path = os.path.join(bdir, "flow.vtu")
    surf_path = os.path.join(bdir, "surface_flow.csv")
    hist_path = os.path.join(bdir, "history.csv")

    if not (os.path.isfile(vtu_path) and os.path.isfile(surf_path) and os.path.isfile(hist_path)):
        print(f"[SKIP] Missing baseline outputs in {bdir} for su2_mach_cp_shock.png")
        return False

    arrays = parse_su2_vtu(vtu_path)
    xlim, ylim = (-0.28, 1.35), (-0.52, 0.82)
    triang, mach_field, _ = build_triangulation_crop(arrays, xlim, ylim)
    surf = extract_surface_cp(surf_path, mach_inf=0.80)
    hist = read_clean_csv(hist_path)

    iters = np.array([h["Inner_Iter"] for h in hist])
    rms_rho = np.array([h["rms[Rho]"] for h in hist])
    rms_e = np.array([h["rms[RhoE]"] for h in hist])
    lin_res = np.array([h["LinSolRes"] for h in hist])
    cl_hist = np.array([h["CL"] for h in hist])
    cd_hist = np.array([h["CD"] for h in hist])

    # Detect upper-surface shock x/c
    xu, cpu, mu = surf["xu"], surf["cpu"], surf["mu"]
    mask = (xu[:-1] > 0.10) & (xu[1:] < 0.96) & (mu[:-1] > 0.98)
    sh_idx = int(np.argmax(np.where(mask, np.diff(cpu) / np.maximum(np.diff(xu), 1e-6), -1e9)))
    shock_xc = 0.5 * (xu[sh_idx] + xu[sh_idx + 1])

    fig = plt.figure(figsize=(16.0, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.92], hspace=0.30, wspace=0.34)

    # Panel A: Mach Number Contour
    ax_m = fig.add_subplot(gs[0, 0])
    levels = np.linspace(0.0, 1.40, 57)
    cf = ax_m.tricontourf(triang, mach_field, levels=levels, cmap="turbo", extend="max")
    ax_m.tricontour(triang, mach_field, levels=[1.0], colors=["white"], linewidths=1.8, linestyles="--")
    ax_m.tricontour(triang, mach_field, levels=[1.0], colors=["black"], linewidths=0.8, linestyles=":")
    poly = Polygon(naca0012_polygon(), closed=True, facecolor="#1e293b", edgecolor="#0f172a", lw=1.2, zorder=5)
    ax_m.add_patch(poly)
    ax_m.annotate(
        f"Normal Shock\n($x/c \\approx {shock_xc:.2f}$, $M_{{\\max}}={mach_field.max():.2f}$)",
        xy=(shock_xc, 0.08),
        xytext=(shock_xc + 0.16, 0.52),
        arrowprops=dict(arrowstyle="->", color="white", lw=1.5),
        color="white",
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#0f172a", ec="white", alpha=0.84),
        zorder=6,
    )
    ax_m.text(0.32, 0.17, "Supersonic\n($M > 1$)", color="white", fontsize=8.8, fontweight="bold", ha="center", zorder=6)
    ax_m.set_xlim(xlim)
    ax_m.set_ylim(ylim)
    ax_m.set_aspect("equal")
    ax_m.set_xlabel("$x/c$")
    ax_m.set_ylabel("$y/c$")
    ax_m.set_title("A. Mach Number Field ($M_\\infty = 0.80$, $\\alpha = 1.25^\\circ$, Roe + Venkatakrishnan)")
    cbar = fig.colorbar(cf, ax=ax_m, fraction=0.042, pad=0.03, ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    cbar.set_label("Local Mach Number $M$")

    # Panel B: Surface -Cp Distribution
    ax_cp = fig.add_subplot(gs[0, 1])
    cp_star = critical_cp(0.80)
    ax_cp.plot(xu, -cpu, color="#dc2626", lw=2.2, label="Upper Surface ($y \\geq 0$)")
    ax_cp.plot(surf["xl"], -surf["cpl"], color="#2563eb", lw=2.0, ls="-.", label="Lower Surface ($y \\leq 0$)")
    ax_cp.axhline(-cp_star, color="#475569", lw=1.3, ls="--", label=f"Sonic $C_p^* = {cp_star:.3f}$ ($M=1.0$)")
    ax_cp.fill_between(xu, -cpu, -cp_star, where=(-cpu > -cp_star), color="#fca5a5", alpha=0.30, label="Supersonic Pocket")
    ax_cp.axvline(shock_xc, color="#991b1b", lw=1.3, ls=":")
    ax_cp.annotate(
        f"Shock Jump\n$x/c = {shock_xc:.3f}$",
        xy=(shock_xc, -0.5 * (cpu[sh_idx] + cpu[sh_idx + 1])),
        xytext=(shock_xc + 0.09, 0.48),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.4),
        fontsize=9.0,
        fontweight="bold",
        color="#7f1d1d",
    )
    info_txt = (
        f"$C_L = {cl_hist[-1]:.4f}$\n"
        f"$C_D = {cd_hist[-1]:.4f}$\n"
        f"$C_{{Mz}} = {hist[-1]['CMz']:.4f}$\n"
        f"$L/D = {cl_hist[-1]/cd_hist[-1]:.1f}$"
    )
    ax_cp.text(
        0.04, 0.08, info_txt, transform=ax_cp.transAxes,
        fontsize=9.2, bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#94a3b8"),
    )
    ax_cp.set_xlim(-0.02, 1.02)
    ax_cp.set_ylim(-1.25, 1.35)
    ax_cp.set_xlabel("Chordwise Position $x/c$")
    ax_cp.set_ylabel("Pressure Coefficient $-C_p$")
    ax_cp.set_title("B. Airfoil Surface $-C_p(x/c)$ & Normal Shock Capture")
    ax_cp.legend(loc="upper right", fontsize=8.8)

    # Panel C: Residual History
    ax_r = fig.add_subplot(gs[1, 0])
    ax_r.plot(iters, rms_rho, color="#0f766e", lw=1.9, label="$\\log_{10}(\\mathrm{RMS}[\\rho])$")
    ax_r.plot(iters, rms_e - (rms_e[0] - rms_rho[0]), color="#64748b", lw=1.4, ls="--", alpha=0.85,
              label="$\\log_{10}(\\mathrm{RMS}[\\rho E])$ (shifted)")
    ax_r.plot(iters, lin_res, color="#d97706", lw=1.2, alpha=0.75, label="FGMRES+ILU Linear Residual")
    ax_r.set_xlabel("Nonlinear Solver Iteration")
    ax_r.set_ylabel("$\\log_{10}$ Residual Norm")
    ax_r.set_title("C. Solver Convergence History (40,000 Quads, 48 MPI Ranks)")
    ax_r.legend(loc="upper right", fontsize=8.8)

    # Panel D: Force Convergence
    ax_f = fig.add_subplot(gs[1, 1])
    l1, = ax_f.plot(iters, cl_hist, color="#2563eb", lw=2.0, label="$C_L$ (Lift)")
    ax_f.set_xlabel("Nonlinear Solver Iteration")
    ax_f.set_ylabel("Lift Coefficient $C_L$", color="#2563eb")
    ax_f.tick_params(axis="y", labelcolor="#2563eb")
    ax_f2 = ax_f.twinx()
    ax_f2.grid(False)
    l2, = ax_f2.plot(iters, cd_hist, color="#dc2626", lw=1.8, ls="--", label="$C_D$ (Wave Drag)")
    ax_f2.set_ylabel("Drag Coefficient $C_D$", color="#dc2626")
    ax_f2.tick_params(axis="y", labelcolor="#dc2626")
    ax_f2.set_ylim(0.0, max(0.06, float(np.percentile(cd_hist, 96)) * 1.4))
    ax_f.set_title("D. Integrated Aerodynamic Force Stabilization")
    ax_f.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="center right", fontsize=9.0)

    fig.suptitle(
        "SU2 v8.2.0 Transonic NACA 0012 Benchmark ($M_\\infty = 0.80$, $\\alpha = 1.25^\\circ$) — rudra20pf-hpc",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return True


def plot_drag_divergence_polar(base_dir: str, out_path: str) -> bool:
    """Generate su2_drag_divergence_polar.png from results/mach_sweep.csv & mach_sweep_cases/."""
    sweep_csv = os.path.join(base_dir, "results", "mach_sweep.csv")
    cases_dir = os.path.join(base_dir, "results", "mach_sweep_cases")
    if not os.path.isfile(sweep_csv):
        print(f"[SKIP] Missing {sweep_csv} for su2_drag_divergence_polar.png")
        return False

    rows = read_clean_csv(sweep_csv)
    machs = np.array([float(r["mach"]) for r in rows])
    cls = np.array([float(r["cl"]) for r in rows])
    cds = np.array([float(r["cd"]) for r in rows])
    l_d = np.array([float(r["cl_cd"]) for r in rows])
    shocks = np.array([float(r["shock_xc"]) for r in rows])

    fig = plt.figure(figsize=(17.2, 9.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.42)

    # Top-Left: Drag Divergence Curve
    ax_cd = fig.add_subplot(gs[0, 0])
    ax_cd.plot(machs, cds * 1e4, "o-", color="#dc2626", lw=2.3, ms=6.5, label="Euler Wave Drag ($C_D$)")
    ax_cd.axvspan(0.75, 0.83, color="#fef08a", alpha=0.38, label="Drag-Divergence Knee ($M_{dd}$)")
    for m_val, cd_val in zip(machs, cds):
        if m_val in (0.50, 0.72, 0.80, 0.85, 0.95):
            ax_cd.annotate(f"{cd_val:.4f}", (m_val, cd_val * 1e4), textcoords="offset points",
                           xytext=(-8, 8), fontsize=8.0, color="#7f1d1d")
    ax_cd.set_xlabel("Freestream Mach Number $M_\\infty$")
    ax_cd.set_ylabel("Drag Coefficient $C_D$ (counts, $\\times 10^{-4}$)")
    ax_cd.set_title("A. Transonic Drag Divergence ($\\alpha = 1.25^\\circ$)")
    ax_cd.legend(loc="upper left", fontsize=8.5)

    # Top-Middle: Lift & L/D Polar vs Mach
    ax_cl = fig.add_subplot(gs[0, 1])
    l1, = ax_cl.plot(machs, cls, "s-", color="#2563eb", lw=2.2, ms=6, label="$C_L$ (Lift Coefficient)")
    ax_cl.set_xlabel("Freestream Mach Number $M_\\infty$")
    ax_cl.set_ylabel("Lift Coefficient $C_L$", color="#2563eb")
    ax_cl.tick_params(axis="y", labelcolor="#2563eb")
    ax_cl2 = ax_cl.twinx()
    ax_cl2.grid(False)
    valid_sh = shocks > 0
    l2, = ax_cl2.plot(machs[valid_sh], shocks[valid_sh], "^--", color="#059669", lw=1.9, ms=6,
                      label="Upper Shock $x/c$")
    ax_cl2.set_ylabel("Upper Shock Position $x_{\\mathrm{shock}}/c$", color="#059669")
    ax_cl2.tick_params(axis="y", labelcolor="#059669")
    ax_cl2.set_ylim(0.2, 1.05)
    ax_cl.set_title("B. Compressible Lift & Aft Shock Migration")
    ax_cl.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper left", fontsize=8.5)

    # Top-Right: Upper-surface -Cp across Mach numbers
    ax_cp = fig.add_subplot(gs[0, 2])
    palette = {
        "0.50": ("#3b82f6", "--", "M = 0.50 (Subsonic)"),
        "0.72": ("#06b6d4", "-.", "M = 0.72 (Critical)"),
        "0.80": ("#ef4444", "-",  "M = 0.80 (Transonic Shock)"),
        "0.85": ("#b91c1c", "-",  "M = 0.85 (Strong Shock)"),
        "0.95": ("#6b21a8", ":",  "M = 0.95 (Aft TE Shock)"),
    }
    for m_str, (col, ls, lbl) in palette.items():
        m_tag = "M" + m_str.replace(".", "")
        scsv = os.path.join(cases_dir, m_tag, "surface_flow.csv")
        if os.path.isfile(scsv):
            s = extract_surface_cp(scsv, mach_inf=float(m_str))
            ax_cp.plot(s["xu"], -s["cpu"], color=col, ls=ls, lw=1.9, label=lbl)
    ax_cp.set_xlim(-0.02, 1.02)
    ax_cp.set_xlabel("Chordwise Position $x/c$")
    ax_cp.set_ylabel("Upper-Surface $-C_p$")
    ax_cp.set_title("C. Upper-Surface $-C_p(x/c)$ Across Mach Regimes")
    ax_cp.legend(loc="upper right", fontsize=8.0)

    # Bottom Row: Mach contours at M=0.50, M=0.80, M=0.95
    contour_specs = [
        ("M050", 0.50, "D. Subsonic ($M_\\infty = 0.50$, Shock-Free)"),
        ("M080", 0.80, "E. Transonic ($M_\\infty = 0.80$, Shock $x/c \\approx 0.64$)"),
        ("M095", 0.95, "F. Near-Sonic ($M_\\infty = 0.95$, TE Fishtail Shock)"),
    ]
    xlim, ylim = (-0.25, 1.35), (-0.50, 0.65)
    levels = np.linspace(0.0, 1.50, 61)
    cf_last = None
    axes_bot = []

    for col_idx, (m_tag, m_val, title) in enumerate(contour_specs):
        ax_b = fig.add_subplot(gs[1, col_idx])
        axes_bot.append(ax_b)
        vtu_p = os.path.join(cases_dir, m_tag, "flow.vtu")
        if os.path.isfile(vtu_p):
            arr = parse_su2_vtu(vtu_p)
            tri, mfield, _ = build_triangulation_crop(arr, xlim, ylim)
            cf_last = ax_b.tricontourf(tri, mfield, levels=levels, cmap="turbo", extend="max")
            if mfield.max() >= 1.0:
                ax_b.tricontour(tri, mfield, levels=[1.0], colors=["white"], linewidths=1.5, linestyles="--")
            ax_b.text(0.04, 0.88, f"$M_{{\\max}} = {mfield.max():.2f}$", transform=ax_b.transAxes,
                      color="white", fontsize=8.8, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", alpha=0.75))
        else:
            ax_b.text(0.5, 0.5, f"VTU not found\n({m_tag})", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.add_patch(Polygon(naca0012_polygon(), closed=True, facecolor="#1e293b", edgecolor="#0f172a", lw=1.0, zorder=5))
        ax_b.set_xlim(xlim)
        ax_b.set_ylim(ylim)
        ax_b.set_aspect("equal")
        ax_b.set_xlabel("$x/c$")
        if col_idx == 0:
            ax_b.set_ylabel("$y/c$")
        ax_b.set_title(title, fontsize=10.5)

    if cf_last is not None:
        cbar_ax = fig.add_axes([0.92, 0.11, 0.014, 0.36])
        cb = fig.colorbar(cf_last, cax=cbar_ax, ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
        cb.set_label("Local Mach Number $M$ (dashed white: $M=1.0$)")

    fig.suptitle(
        "SU2 v8.2.0 Compressible Mach Sweep & Transonic Drag Divergence — NACA 0012 ($\\alpha = 1.25^\\circ$)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return True


def parse_aps_breakdown(stats_path: str) -> dict[str, float]:
    """Extract Compute %, MPI_Allreduce %, MPI_P2P %, and MPI_Init/Other % from aps-report txt."""
    out = {"mpi_pct": 0.0, "allreduce_pct": 0.0, "p2p_pct": 0.0, "init_other_pct": 0.0}
    if not os.path.isfile(stats_path):
        return out
    with open(stats_path, encoding="utf-8", errors="ignore") as f:
        txt = f.read()

    m = re.search(r"MPI\s+Time\s*:\s*[\d.]+\s*s\s+([\d.]+)%", txt, re.I)
    if not m:
        m = re.search(r"MPI\s+Time\s*:\s*[\d.]+\s*s\s+\(\s*([\d.]+)%", txt, re.I)
    if m:
        out["mpi_pct"] = float(m.group(1))

    # Parse 'Function summary for all Ranks' table where Time(%) is % of total MPI time
    func_pcts: dict[str, float] = {}
    in_table = False
    for line in txt.splitlines():
        if "Function summary for all Ranks" in line:
            in_table = True
            continue
        if in_table:
            if line.strip().startswith("| TOTAL"):
                break
            m_fn = re.match(r"^\s*(MPI_\w+)\s+([\d.]+)\s+([\d.]+)\s+", line)
            if m_fn:
                func_pcts[m_fn.group(1)] = float(m_fn.group(3))

    mpi_t = out["mpi_pct"]
    allred_frac = (func_pcts.get("MPI_Allreduce", 0.0) + func_pcts.get("MPI_Reduce", 0.0)) / 100.0
    p2p_frac = sum(
        func_pcts.get(k, 0.0) for k in ("MPI_Waitany", "MPI_Waitall", "MPI_Wait", "MPI_Isend", "MPI_Irecv")
    ) / 100.0
    out["allreduce_pct"] = mpi_t * allred_frac
    out["p2p_pct"] = mpi_t * p2p_frac
    out["init_other_pct"] = max(0.0, mpi_t - out["allreduce_pct"] - out["p2p_pct"])
    return out


def group_vtune_hotspots(csv_path: str) -> dict[str, float]:
    """Group VTune hotspot CPU times into meaningful SU2 CFD & MPI categories."""
    cats = {
        "ILU Preconditioner": 0.0,
        "SpMV (MatVec)": 0.0,
        "Krylov (FGMRES/BiCG)": 0.0,
        "SIMD Flux (Roe/JST)": 0.0,
        "MPI (Collectives/P2P)": 0.0,
        "CFD Misc / Gradients": 0.0,
    }
    if not os.path.isfile(csv_path):
        return cats
    rows = read_clean_csv(csv_path)
    for r in rows:
        fn = str(r.get("Function", ""))
        mod = str(r.get("Module", ""))
        t = float(r.get("CPU Time", 0.0))
        # Skip OS dynamic loader / startup open/dlopen noise from compute breakdown
        if fn in ("open", "dlopen", "write", "__memset_evex_unaligned_erms", "__memcmp_evex_movbe"):
            continue
        if "ILUPreconditioner" in fn or "MatrixInverse" in fn:
            cats["ILU Preconditioner"] += t
        elif "MatrixVectorProduct" in fn:
            cats["SpMV (MatVec)"] += t
        elif "ModGramSchmidt" in fn or "FGMRES" in fn or "BCGSTAB" in fn:
            cats["Krylov (FGMRES/BiCG)"] += t
        elif "ComputeFlux" in fn:
            cats["SIMD Flux (Roe/JST)"] += t
        elif "libmpi" in mod or "PMPI_" in fn or "internal_I" in fn or "SysMatrixComms" in fn:
            cats["MPI (Collectives/P2P)"] += t
        elif "SU2_CFD" in mod:
            cats["CFD Misc / Gradients"] += t
    return cats


def plot_scaling_and_profiling(base_dir: str, out_path: str) -> bool:
    """Generate su2_scaling_and_profiling.png from scaling CSV + VTune/APS profiling."""
    scale_csv = os.path.join(base_dir, "results", "scaling", "su2_strong_scaling.csv")
    prof_dir = os.path.join(base_dir, "results", "profiling")
    comp_csv = os.path.join(prof_dir, "solver_comparison.csv")

    srows = read_clean_csv(scale_csv) if os.path.isfile(scale_csv) else []
    crows = read_clean_csv(comp_csv) if os.path.isfile(comp_csv) else []
    has_scale = len(srows) > 0
    has_prof = len(crows) > 0
    if not (has_scale or has_prof):
        print(f"[SKIP] Missing scaling and profiling data for {out_path}")
        return False

    fig = plt.figure(figsize=(15.8, 10.4))
    gs = fig.add_gridspec(2, 2, hspace=0.33, wspace=0.25)

    # Panel A & B: Strong Scaling
    if has_scale:
        ranks = np.array([int(r["ranks"]) for r in srows])
        wall_sp = np.array([float(r["speedup_vs_base"]) for r in srows])
        wall_eff = np.array([float(r["efficiency_pct"]) for r in srows])
        solv_sp = np.array([float(r.get("solver_speedup", r["speedup_vs_base"])) for r in srows])
        cips = np.array([float(r["cells_iter_per_sec"]) / 1e6 for r in srows])
        ideal_sp = ranks / float(ranks[0])

        ax_sp = fig.add_subplot(gs[0, 0])
        ax_sp.plot(ranks, ideal_sp, "k--", lw=1.6, label=f"Ideal Linear (vs {ranks[0]} cores)")
        ax_sp.plot(ranks, solv_sp, "o-", color="#2563eb", lw=2.3, ms=6.5, label="Solver Compute Speedup")
        ax_sp.plot(ranks, wall_sp, "s-.", color="#0d9488", lw=2.0, ms=5.5, label="End-to-End Walltime Speedup")
        ax_sp.set_xscale("log", base=2)
        ax_sp.set_yscale("log", base=2)
        ax_sp.axvline(48, color="#64748b", ls=":", lw=1.3)
        ax_sp.text(54, 1.45, "100G IB\nMulti-Node\n($96$–$192$ ranks)", fontsize=8.5, color="#334155")
        ax_sp.text(17, 1.30, "Intra-Node SHM\n($4$–$48$ ranks)", fontsize=8.5, color="#334155")
        for r_v, sp_v in zip(ranks, solv_sp):
            ax_sp.annotate(f"{sp_v:.1f}x", (r_v, sp_v), textcoords="offset points", xytext=(0, 8),
                           ha="center", fontsize=8.2, color="#1e3a8a", fontweight="bold")
        ax_sp.set_xticks(ranks)
        ax_sp.set_xticklabels([str(r) for r in ranks])
        ax_sp.set_yticks([1, 2, 4, 8, 16, 32, 48])
        ax_sp.set_yticklabels(["1x", "2x", "4x", "8x", "16x", "32x", "48x"])
        ax_sp.set_ylim(0.8, 60)
        ax_sp.set_xlabel("MPI Ranks (48 cores/node on cbcn Cascadelake)")
        ax_sp.set_ylabel(f"Speedup (relative to {ranks[0]} ranks, log scale)")
        ax_sp.set_title("A. Multi-Node Strong Scaling Speedup (288,000 Quads)")
        ax_sp.legend(loc="upper left", fontsize=8.5)

        ax_eff = fig.add_subplot(gs[0, 1])
        solv_eff = np.array([float(r.get("solver_efficiency_pct", r["efficiency_pct"])) for r in srows])
        b1 = ax_eff.bar(np.arange(len(ranks)) - 0.18, solv_eff, width=0.36, color="#3b82f6", alpha=0.9,
                        label="Solver Parallel Efficiency (%)")
        b2 = ax_eff.bar(np.arange(len(ranks)) + 0.18, wall_eff, width=0.36, color="#14b8a6", alpha=0.85,
                        label="End-to-End Efficiency (%)")
        ax_eff.axhline(100.0, color="k", ls="--", lw=1.1, alpha=0.6)
        ax_eff.set_xticks(np.arange(len(ranks)))
        ax_eff.set_xticklabels([str(r) for r in ranks])
        ax_eff.set_xlabel("MPI Ranks")
        ax_eff.set_ylabel("Parallel Efficiency (%)")
        ax_eff.set_ylim(0, 142.0)

        ax_tp = ax_eff.twinx()
        ax_tp.grid(False)
        l_tp, = ax_tp.plot(np.arange(len(ranks)), cips, "D-", color="#dc2626", lw=2.0, ms=5.5,
                           label="Throughput (M cell-iters/s)")
        ax_tp.set_ylabel("Throughput (M cell-iters/s)", color="#dc2626")
        ax_tp.tick_params(axis="y", labelcolor="#dc2626")
        ax_tp.set_ylim(0, float(cips.max()) * 1.32)
        ax_eff.set_title("B. Parallel Efficiency & Solver Throughput (1–4 Nodes)")
        h1, lab1 = ax_eff.get_legend_handles_labels()
        ax_eff.legend(h1 + [l_tp], lab1 + [l_tp.get_label()], loc="upper left", fontsize=8.0, ncol=1)
    else:
        fig.add_subplot(gs[0, 0]).text(0.5, 0.5, "Pending strong scaling CSV", ha="center", va="center")
        fig.add_subplot(gs[0, 1]).text(0.5, 0.5, "Pending strong scaling CSV", ha="center", va="center")

    # Panel C & D: VTune Hotspots & APS MPI Breakdown
    if has_prof:
        cases = [str(r["case"]) for r in crows]
        pretty = {
            "jst_fgmres": "JST + FGMRES/ILU",
            "roe_fgmres": "Roe + FGMRES/ILU",
            "roe_bcgstab": "Roe + BiCGSTAB/ILU",
        }
        labels = [pretty.get(c, c) for c in cases]

        # Panel C: VTune Hotspots
        ax_vt = fig.add_subplot(gs[1, 0])
        cat_names = [
            "ILU Preconditioner",
            "SpMV (MatVec)",
            "Krylov (FGMRES/BiCG)",
            "SIMD Flux (Roe/JST)",
            "MPI (Collectives/P2P)",
            "CFD Misc / Gradients",
        ]
        cat_colors = ["#1d4ed8", "#0284c7", "#7c3aed", "#059669", "#dc2626", "#f59e0b"]
        x_pos = np.arange(len(cases))
        bottom = np.zeros(len(cases))
        parsed_cats = [group_vtune_hotspots(os.path.join(prof_dir, f"vtune_{c}_hotspots.csv")) for c in cases]

        for cname, col in zip(cat_names, cat_colors):
            vals = np.array([pc[cname] for pc in parsed_cats])
            ax_vt.bar(x_pos, vals, bottom=bottom, width=0.52, color=col, label=cname, alpha=0.92)
            bottom += vals

        ax_vt.set_xticks(x_pos)
        ax_vt.set_xticklabels(labels, fontsize=9.2)
        ax_vt.set_ylabel("VTune Rank-0 Sampled CPU Time (s)")
        ax_vt.set_title("C. Intel VTune 2024.2 Kernel Hotspots (sampling-mode=sw, 48 Ranks)")
        ax_vt.legend(loc="upper left", fontsize=8.0, ncol=2)
        ax_vt.set_ylim(0, max(3.5, float(bottom.max()) * 1.28))

        # Panel D: Intel APS MPI Breakdown + Iter/s Throughput
        ax_mpi = fig.add_subplot(gs[1, 1])
        aps_stats = [parse_aps_breakdown(os.path.join(prof_dir, f"impi_stats_{c}.txt")) for c in cases]
        comp_pct = np.array([max(0.0, 100.0 - a["mpi_pct"]) for a in aps_stats])
        allred_pct = np.array([a["allreduce_pct"] for a in aps_stats])
        p2p_pct = np.array([a["p2p_pct"] for a in aps_stats])
        other_pct = np.array([a["init_other_pct"] for a in aps_stats])
        ips_vals = np.array([float(r["iter_per_sec"]) for r in crows])

        ax_mpi.bar(x_pos, comp_pct, width=0.48, color="#10b981", label="Compute / Solver (%)")
        ax_mpi.bar(x_pos, allred_pct, bottom=comp_pct, width=0.48, color="#ef4444", label="MPI_Allreduce (%)")
        ax_mpi.bar(x_pos, p2p_pct, bottom=comp_pct + allred_pct, width=0.48, color="#f97316", label="MPI P2P (Isend/Waitany)")
        ax_mpi.bar(x_pos, other_pct, bottom=comp_pct + allred_pct + p2p_pct, width=0.48, color="#64748b",
                   label="MPI_Init / Finalize / Other")
        ax_mpi.set_xticks(x_pos)
        ax_mpi.set_xticklabels(labels, fontsize=9.2)
        ax_mpi.set_ylabel("Elapsed Time Breakdown (%)")
        ax_mpi.set_ylim(0, 138)

        for xi, ips, mpct in zip(x_pos, ips_vals, [a["mpi_pct"] for a in aps_stats]):
            ax_mpi.text(xi, 102.5, f"{ips:.1f} it/s\n({mpct:.1f}% MPI)", ha="center", va="bottom",
                        fontsize=8.3, fontweight="bold", color="#0f172a")

        ax_mpi.set_title("D. Intel APS MPI Communication Breakdown (40k Mesh, 48 Ranks)")
        ax_mpi.legend(loc="upper center", fontsize=8.0, ncol=2)

    fig.suptitle(
        "SU2 v8.2.0 Multi-Node MPI Strong Scaling (4–192 Cores) & VTune/APS Profiling — rudra20pf-hpc",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize SU2 NACA 0012 CFD, drag divergence, and HPC scaling/profiling")
    parser.add_argument(
        "--base-dir",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Case study root directory",
    )
    args = parser.parse_args()

    vis_dir = os.path.join(args.base_dir, "results", "visualizations")
    os.makedirs(vis_dir, exist_ok=True)

    plot_mach_cp_shock(args.base_dir, os.path.join(vis_dir, "su2_mach_cp_shock.png"))
    plot_drag_divergence_polar(args.base_dir, os.path.join(vis_dir, "su2_drag_divergence_polar.png"))
    plot_scaling_and_profiling(args.base_dir, os.path.join(vis_dir, "su2_scaling_and_profiling.png"))


if __name__ == "__main__":
    main()
