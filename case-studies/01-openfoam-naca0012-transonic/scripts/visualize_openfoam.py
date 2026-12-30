#!/usr/bin/env -S /usr/bin/python3
"""Generate publication-quality Matplotlib figures from actual OpenFOAM v2512 outputs.

Produces:
  1. results/visualizations/naca0012_cp_residuals_polar.png
  2. results/visualizations/openfoam_scaling_and_profiling.png
  3. results/visualizations/naca0012_mach_pressure_contours_mpl.png (fallback/companion)
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/mpl_{os.getpid()}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE = Path("/home/nsmapplication/samirs/IIT_KGP/case-studies/01-openfoam-naca0012-transonic")


def read_csv_dicts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def plot_aerodynamics_figure(results_dir: Path, vis_dir: Path) -> None:
    res_rows = read_csv_dicts(results_dir / "residuals.csv")
    fc_rows = read_csv_dicts(results_dir / "force_history.csv")
    cp_rows = read_csv_dicts(results_dir / "surface_cp.csv")
    polar_rows = read_csv_dicts(results_dir / "aoa_polar.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Residual convergence history
    ax = axes[0, 0]
    if res_rows:
        iters = np.array([int(r["iter"]) for r in res_rows])
        for col, label, color in [
            ("Ux_init", "Ux", "#1f77b4"),
            ("Uz_init", "Uz", "#2ca02c"),
            ("p_init", "p (GAMG)", "#d62728"),
            ("e_init", "e (energy)", "#9467bd"),
            ("k_init", "k", "#ff7f0e"),
            ("omega_init", "omega", "#8c564b"),
        ]:
            vals = np.array([float(r[col]) if r[col] else np.nan for r in res_rows])
            mask = np.isfinite(vals) & (vals > 0)
            if mask.any():
                ax.semilogy(iters[mask], vals[mask], label=label, lw=1.6, color=color)
    ax.set_title("A. Steady-State Solver Residual Convergence", fontsize=12, fontweight="bold")
    ax.set_xlabel("SIMPLE Iteration")
    ax.set_ylabel("Initial Residual (log scale)")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=9, frameon=True)

    # Panel B: Surface Pressure Coefficient Cp(x/c)
    ax = axes[0, 1]
    if cp_rows:
        up = [(float(r["x"]), float(r["cp"])) for r in cp_rows if r["surface"] == "upper"]
        lo = [(float(r["x"]), float(r["cp"])) for r in cp_rows if r["surface"] == "lower"]
        up.sort(key=lambda t: t[0])
        lo.sort(key=lambda t: t[0])
        if up:
            ux, ucp = zip(*up)
            ax.plot(ux, ucp, "-o", ms=2.2, lw=1.8, color="#d62728", label="Upper surface (suction)")
        if lo:
            lx, lcp = zip(*lo)
            ax.plot(lx, lcp, "-s", ms=2.2, lw=1.8, color="#1f77b4", label="Lower surface (pressure)")
        # Critical Cp* for M_inf = 0.75, gamma = 1.401
        cp_crit = -0.594
        ax.axhline(cp_crit, color="#555555", ls="--", lw=1.2, label=f"Sonic Cp* (M=1.0, {cp_crit:.3f})")
    ax.invert_yaxis()
    ax.set_title("B. Surface Pressure Distribution Cp(x/c) at Baseline AoA", fontsize=12, fontweight="bold")
    ax.set_xlabel("Normalized Chord x/c")
    ax.set_ylabel("Pressure Coefficient Cp (inverted)")
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(fontsize=9, frameon=True)

    # Panel C: Force coefficient convergence history
    ax = axes[1, 0]
    if fc_rows:
        t = np.array([int(float(r["Time"])) for r in fc_rows])
        cl = np.array([float(r["Cl"]) for r in fc_rows])
        cd = np.array([float(r["Cd"]) for r in fc_rows])
        ax.plot(t, cl, lw=1.8, color="#1f77b4", label=f"Cl (final={cl[-1]:.4f})")
        ax2 = ax.twinx()
        ax2.plot(t, cd, lw=1.8, ls="--", color="#d62728", label=f"Cd (final={cd[-1]:.4f})")
        ax2.set_ylabel("Drag Coefficient Cd", color="#d62728")
        ax2.tick_params(axis="y", labelcolor="#d62728")
        # Robust y-limits clipping extreme iter 1-20 transients
        if len(cl) > 50:
            cl_tail = cl[len(cl) // 4 :]
            cd_tail = cd[len(cd) // 4 :]
            pad_l = max(0.05, 0.25 * (cl_tail.max() - cl_tail.min()))
            pad_d = max(0.005, 0.25 * (cd_tail.max() - cd_tail.min()))
            ax.set_ylim(cl_tail.min() - pad_l, cl_tail.max() + pad_l)
            ax2.set_ylim(max(0.0, cd_tail.min() - pad_d), cd_tail.max() + pad_d)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=9, frameon=True)
    ax.set_title("C. Force Coefficient Convergence History", fontsize=12, fontweight="bold")
    ax.set_xlabel("SIMPLE Iteration")
    ax.set_ylabel("Lift Coefficient Cl", color="#1f77b4")
    ax.tick_params(axis="y", labelcolor="#1f77b4")
    ax.grid(True, ls="--", alpha=0.35)

    # Panel D: AoA Polar (CL, CD, L/D)
    ax = axes[1, 1]
    if polar_rows:
        aoa = np.array([float(r["aoa_deg"]) for r in polar_rows])
        cl_p = np.array([float(r["Cl"]) for r in polar_rows])
        cd_p = np.array([float(r["Cd"]) for r in polar_rows])
        ld_p = np.array([float(r["L_over_D"]) for r in polar_rows])
        l1 = ax.plot(aoa, cl_p, "-o", lw=2.0, ms=6, color="#1f77b4", label="Cl")
        l2 = ax.plot(aoa, cd_p * 10.0, "-^", lw=1.8, ms=6, color="#d62728", label="10 x Cd")
        ax2 = ax.twinx()
        l3 = ax2.plot(aoa, ld_p, "s--", lw=1.8, ms=5, color="#2ca02c", label="L / D")
        ax2.set_ylabel("Lift-to-Drag Ratio (L/D)", color="#2ca02c")
        ax2.tick_params(axis="y", labelcolor="#2ca02c")
        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=9, frameon=True)
    ax.set_title("D. Angle-of-Attack Aerodynamic Polar (M_inf = 0.75)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Angle of Attack alpha (deg)")
    ax.set_ylabel("Cl and 10 x Cd")
    ax.grid(True, ls="--", alpha=0.35)

    fig.suptitle(
        "OpenFOAM v2512 (rhoSimpleFoam) — NACA 0012 High-Resolution Transonic Aerodynamics",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = vis_dir / "naca0012_cp_residuals_polar.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_scaling_and_profiling(results_dir: Path, vis_dir: Path) -> None:
    scale_rows = read_csv_dicts(results_dir / "scaling" / "openfoam_strong_scaling.csv")
    decomp_rows = read_csv_dicts(results_dir / "profiling" / "decomposition_comparison.csv")
    mpi_rows = read_csv_dicts(results_dir / "profiling" / "mpi_stats_summary.csv")
    vtune_rows = read_csv_dicts(results_dir / "profiling" / "vtune_hotspots_top.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Strong Scaling Speedup & Parallel Efficiency
    ax = axes[0, 0]
    if scale_rows:
        cores = np.array([int(r["cores"]) for r in scale_rows])
        speedup = np.array([float(r["speedup_vs_base"]) for r in scale_rows])
        eff = np.array([float(r["efficiency_pct"]) for r in scale_rows])
        ideal = cores / cores[0]
        l1 = ax.plot(cores, ideal, "--", color="#666666", lw=1.4, label=f"Ideal Linear (vs {cores[0]}c)")
        l2 = ax.plot(cores, speedup, "-o", color="#1f77b4", lw=2.2, ms=6.5, label="Measured Speedup")
        for idx_c, (c, s) in enumerate(zip(cores, speedup)):
            if idx_c == len(cores) - 1:
                ax.annotate(f"{s:.1f}x", (c, s), textcoords="offset points", xytext=(0, 8), ha="center", va="bottom", fontsize=8.5, color="#0B4F8A")
            else:
                ax.annotate(f"{s:.1f}x", (c, s), textcoords="offset points", xytext=(0, -10), ha="center", va="top", fontsize=8.5, color="#0B4F8A")
        ax.set_ylim(-3.5, max(ideal) * 1.06)
        ax2 = ax.twinx()
        l3 = ax2.plot(cores, eff, "-s", color="#ff7f0e", lw=1.8, ms=5.5, label="Efficiency (%)")
        ax2.set_ylabel("Parallel Efficiency (%)", color="#ff7f0e")
        ax2.tick_params(axis="y", labelcolor="#ff7f0e")
        ax2.set_ylim(0, 140)
        ax.set_xscale("log", base=2)
        ax.set_xticks(cores)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.6, frameon=True, ncol=1)
    ax.set_title("A. Multi-Node Strong Scaling (1 to 4 Cascadelake Nodes)", fontsize=12, fontweight="bold")
    ax.set_xlabel("MPI Ranks (Total Cores)")
    ax.set_ylabel(f"Speedup (T_base / T_N)")
    ax.grid(True, which="both", ls="--", alpha=0.35)

    # Panel B: Decomposition Method Comparison (scotch vs hierarchical) + Throughput
    ax = axes[0, 1]
    if decomp_rows:
        methods = [r["method"] for r in decomp_rows]
        exec_t = [float(r["exec_time_s"]) for r in decomp_rows]
        clock_t = [float(r["clock_time_s"]) for r in decomp_rows]
        cut_faces = [int(r["proc_boundary_faces"]) for r in decomp_rows]
        x = np.arange(len(methods))
        w = 0.34
        b1 = ax.bar(x - w / 2, exec_t, w, color="#1f77b4", label="Solver ExecutionTime (s)")
        b2 = ax.bar(x + w / 2, clock_t, w, color="#aec7e8", label="Wall ClockTime (s)")
        for bar, val in zip(b1, exec_t):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}s", ha="center", va="bottom", fontsize=9)
        for bar, val in zip(b2, clock_t):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.1f}s", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m}\n({cf:,} cut faces)" for m, cf in zip(methods, cut_faces)], fontsize=9.5)
        ax.legend(loc="upper right", fontsize=9, frameon=True)
    ax.set_title("B. Domain Decomposition: Scotch vs Hierarchical (48 Cores)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Time (s)")
    ax.grid(True, axis="y", ls="--", alpha=0.35)

    # Panel C: Intel MPI I_MPI_STATS Communication Breakdown
    ax = axes[1, 0]
    if mpi_rows:
        # Take top 7 MPI collectives/point-to-point routines by time_%
        top_mpi = mpi_rows[:7]
        names = [r["mpi_call"] for r in top_mpi][::-1]
        pcts = [float(r["pct_mpi_time"]) for r in top_mpi][::-1]
        times = [float(r["time_sec"]) for r in top_mpi][::-1]
        colors = ["#d62728" if "Allreduce" in n else "#2ca02c" if "Wait" in n or "Recv" in n or "Send" in n else "#1f77b4" for n in names]
        bars = ax.barh(names, pcts, color=colors)
        for bar, p, t in zip(bars, pcts, times):
            ax.text(p + 0.8, bar.get_y() + bar.get_height() / 2, f"{p:.1f}% ({t:.2f}s)", va="center", fontsize=8.8)
        ax.set_xlim(0, max(pcts) * 1.28 if pcts else 100)
    ax.set_title("C. Intel APS MPI Profile (48 Ranks, 300 Iters)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Share of Total MPI Time (%) — Rank-Summed Time (s)")
    ax.grid(True, axis="x", ls="--", alpha=0.35)

    # Panel D: Intel VTune 2024.2 Hotspots
    ax = axes[1, 1]
    if vtune_rows:
        top_vt = vtune_rows[:8]
        funcs = [r["short_name"] for r in top_vt][::-1]
        pcts = [float(r["cpu_pct"]) for r in top_vt][::-1]
        bars = ax.barh(funcs, pcts, color="#9467bd")
        for bar, p in zip(bars, pcts):
            ax.text(p + 0.4, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", fontsize=8.8)
        ax.set_xlim(0, max(pcts) * 1.25 if pcts else 100)
    ax.set_title("D. Intel VTune 2024.2 CPU Hotspots (rhoSimpleFoam)", fontsize=12, fontweight="bold")
    ax.set_xlabel("CPU Time Share (%)")
    ax.grid(True, axis="x", ls="--", alpha=0.35)

    fig.suptitle(
        "OpenFOAM v2512 HPC Performance, Scaling & Profiler Analysis (Intel Xeon Gold 6240R Cascadelake)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out = vis_dir / "openfoam_scaling_and_profiling.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "results"
    vis_dir = results_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    plot_aerodynamics_figure(results_dir, vis_dir)
    plot_scaling_and_profiling(results_dir, vis_dir)


if __name__ == "__main__":
    main()
