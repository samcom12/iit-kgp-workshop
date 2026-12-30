#!/usr/bin/env python3
"""
Generate publication-grade profiling and scaling visualizations for AeroEuler2D
from actual observed SLURM scaling CSVs and Intel VTune / Advisor / APS reports.
"""
import csv
import os
import re
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/mpl_{os.getpid()}")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCALING_DIR = os.path.join(ROOT, "results", "scaling")
PROF_DIR = os.path.join(ROOT, "results", "profiling")
VIZ_DIR = os.path.join(ROOT, "results", "visualizations")

VERSIONS = [
    "v0_baseline",
    "v1_soa_memory",
    "v2_avx512_simd",
    "v3_mpi_overlap_hybrid",
]
VER_LABELS = {
    "v0_baseline": "v0\nBaseline\n(AoS, Scalar)",
    "v1_soa_memory": "v1\nSoA Memory\n(No pow)",
    "v2_avx512_simd": "v2\nAVX-512\n(Fused SIMD)",
    "v3_mpi_overlap_hybrid": "v3\nNon-blocking\nHybrid",
}
VER_SHORT = {
    "v0_baseline": "v0 (AoS, Scalar)",
    "v1_soa_memory": "v1 (SoA, SSE2)",
    "v2_avx512_simd": "v2 (Fused AVX-512)",
    "v3_mpi_overlap_hybrid": "v3 (Overlap+OMP)",
}
VER_COLORS = {
    "v0_baseline": "#6c757d",
    "v1_soa_memory": "#2b7bba",
    "v2_avx512_simd": "#1b9e77",
    "v3_mpi_overlap_hybrid": "#d95f02",
}

PROF_SURVEY_STEPS = {
    "v0_baseline": 1400,
    "v1_soa_memory": 3200,
    "v2_avx512_simd": 6000,
    "v3_mpi_overlap_hybrid": 5500,
}
PROF_FLOP_STEPS = 300


def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def parse_vtune_hotspots(ver):
    path = os.path.join(PROF_DIR, f"vtune_{ver}_hotspots.csv")
    with open(path, "r", errors="replace") as f:
        text = f.read().replace("\r", "\n")
    raw_lines = text.splitlines()
    hdr_idx = next(i for i, l in enumerate(raw_lines) if "Function,CPU Time" in l)
    clean_lines = [raw_lines[hdr_idx][raw_lines[hdr_idx].index("Function,CPU Time"):]]
    for l in raw_lines[hdr_idx + 1:]:
        s = l.strip()
        if s and not s.startswith("vtune:"):
            clean_lines.append(s)

    def categorize(fn):
        if any(k in fn for k in ["hllc", "compute_flux", "fused_flux", "fused_box",
                                 "compute_yflux", "interior_overlap", "boundary_ring"]):
            return "Flux & Fused Kernel"
        if any(k in fn for k in ["reconstruct", "minmod"]):
            return "MUSCL Reconstruct"
        if "update_state" in fn:
            return "RK2 State Update"
        if any(k in fn for k in ["compute_primitives", "compute_dt"]):
            return "Primitives & CFL dt"
        if any(k in fn for k in ["PMPI_", "internal_I", "halo"]):
            return "MPI Comm & Halo"
        return "Runtime / Other"

    cats = {
        "Flux & Fused Kernel": 0.0,
        "MUSCL Reconstruct": 0.0,
        "RK2 State Update": 0.0,
        "Primitives & CFL dt": 0.0,
        "MPI Comm & Halo": 0.0,
        "Runtime / Other": 0.0,
    }
    spin_s = 0.0
    for r in csv.DictReader(clean_lines):
        t = float(r["CPU Time"])
        spin_s += float(r["CPU Time:Spin Time"])
        cats[categorize(r["Function"])] += t
    return cats, spin_s


def parse_aps_mpi(ver):
    path = os.path.join(PROF_DIR, f"mpi_ipm_{ver}.txt")
    txt = open(path, "r", errors="replace").read()
    m_elap = re.search(r"Elapsed Time:\s+([\d.]+)\s+s", txt)
    m_mpi = re.search(r"MPI Time:\s+([\d.]+)\s+s\s+([\d.]+)%", txt)
    m_imb = re.search(r"MPI Imbalance:\s+([\d.]+)\s+s\s+([\d.]+)%", txt)
    m_init = re.search(r"MPI_Init(?:_thread)?:\s+([\d.]+)\s+s\s+([\d.]+)%", txt)
    m_bar = re.search(r"MPI_Barrier\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+(\d+)", txt)
    return {
        "elapsed_s": float(m_elap.group(1)),
        "mpi_s": float(m_mpi.group(1)),
        "mpi_pct": float(m_mpi.group(2)),
        "imb_s": float(m_imb.group(1)),
        "imb_pct": float(m_imb.group(2)),
        "init_pct": float(m_init.group(2)) if m_init else 0.0,
        "barrier_calls": int(m_bar.group(1)) if m_bar else 0,
    }


def parse_advisor_survey(ver):
    path = os.path.join(PROF_DIR, f"advisor_{ver}_survey.csv")
    with open(path, "r", errors="replace") as f:
        lines = [l for l in f if l.startswith('"ID"') or (l.startswith('"') and l.split(",")[0].strip('"').isdigit())]
    rows = list(csv.DictReader(lines))

    isa_time = {"AVX-512 (512-bit)": 0.0, "AVX (256-bit memcpy)": 0.0,
                "SSE2 (128-bit)": 0.0, "Scalar / Other": 0.0}
    loops = []
    survey_steps = PROF_SURVEY_STEPS[ver]

    for r in rows:
        name = r["Function Call Sites and Loops"]
        if "[child]-" in name:
            continue
        st_str = r["Self Time"].rstrip("s").strip()
        st = float(st_str) if st_str else 0.0
        if st <= 0.0:
            continue

        isa = r["Vector ISA"]
        iset = r["Instruction Sets"]
        if "AVX512" in isa or "AVX512" in iset:
            isa_time["AVX-512 (512-bit)"] += st
        elif "AVX" in isa or "AVX" in iset:
            isa_time["AVX (256-bit memcpy)"] += st
        elif "SSE" in isa or "SSE" in iset:
            isa_time["SSE2 (128-bit)"] += st
        else:
            isa_time["Scalar / Other"] += st

        ai_str = r["Self AI"].strip()
        gf_str = r["Self GFLOP"].lstrip("< ").strip()
        if ai_str and gf_str:
            ai = float(ai_str)
            gflop = float(gf_str)
            if ai > 0.01 and gflop >= 0.003 and "main at" not in name and "halo" not in name:
                gflops_norm = (gflop * (survey_steps / float(PROF_FLOP_STEPS))) / st
                # Short readable label
                short = name.replace("[loop in (anonymous namespace)::", "").split(" at ")[0].rstrip("]")
                loops.append({
                    "label": short,
                    "self_time": st,
                    "ai": ai,
                    "gflops": gflops_norm,
                    "isa": isa or "Scalar",
                    "vlen": r["Vector Length"],
                    "src": r["Source Location"],
                })
    return isa_time, loops


def parse_advisor_roofs(ver):
    path = os.path.join(PROF_DIR, f"advisor_{ver}_roofs.csv")
    with open(path, "r", errors="replace") as f:
        lines = [l for l in f if l.startswith("Name,") or ("," in l and not l.startswith('"') and not l.startswith("sep="))]
    hdr_idx = next(i for i, l in enumerate(lines) if l.startswith("Name,"))
    roofs = {}
    for r in csv.DictReader(lines[hdr_idx:]):
        roofs[r["Name"]] = float(r["Bandwidth"]) / 1e9  # GB/s or GFLOP/s
    return roofs


def setup_style():
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


def plot_optimization_and_vtune():
    opt_rows = read_csv_rows(os.path.join(SCALING_DIR, "optimization_comparison.csv"))
    # Select pure-MPI 48x1 row for each v0..v3
    by_ver = {}
    for r in opt_rows:
        if int(r["mpi_ranks"]) == 48 and int(r["omp_threads"]) == 1:
            by_ver[r["version"]] = r

    vtune_cats = {}
    vtune_spins = {}
    aps_stats = {}
    for v in VERSIONS:
        vtune_cats[v], vtune_spins[v] = parse_vtune_hotspots(v)
        aps_stats[v] = parse_aps_mpi(v)

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5), constrained_layout=True)

    # (a) Progressive Speedup & Throughput Waterfall (1200x400, 48 cores)
    ax = axes[0, 0]
    x = np.arange(len(VERSIONS))
    mcells = [float(by_ver[v]["mcells_per_s"]) for v in VERSIONS]
    gflops = [float(by_ver[v]["algo_gflops"]) for v in VERSIONS]
    walls = [float(by_ver[v]["walltime_s"]) for v in VERSIONS]
    speedups = [walls[0] / w for w in walls]
    colors = [VER_COLORS[v] for v in VERSIONS]

    bars = ax.bar(x, mcells, width=0.56, color=colors, edgecolor="#222222", lw=0.9, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([VER_LABELS[v] for v in VERSIONS])
    ax.set_ylabel("Throughput (MCells/s)")
    ax.set_ylim(0, max(mcells) * 1.32)
    ax.set_title("(a) Optimization Progression: 1200×400 Grid on 48 Cores (cbcn0049)")

    for i, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8,
                f"{mcells[i]:.1f} MC/s\n({speedups[i]:.2f}× | {gflops[i]:.1f} GF/s)\n[{walls[i]:.2f}s]",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#111111")

    ax.text(0.03, 0.95,
            "Note: On 1 node, v2 peaks (388.3 MC/s).\nAcross 4 nodes (192c, 2400×800),\nv3 leads at 1241.1 MC/s (4.28× vs v0).",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=8.1, bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e6", ec="#c28f00", lw=0.8)
    )

    # (b) VTune Hotspot Composition (% Rank-0 CPU Time)
    ax = axes[0, 1]
    cat_order = [
        ("Flux & Fused Kernel", "#c0392b"),
        ("MUSCL Reconstruct", "#e67e22"),
        ("RK2 State Update", "#f1c40f"),
        ("Primitives & CFL dt", "#3498db"),
        ("MPI Comm & Halo", "#8e44ad"),
        ("Runtime / Other", "#95a5a6"),
    ]
    bottom = np.zeros(len(VERSIONS))
    for cname, ccol in cat_order:
        vals_pct = []
        for v in VERSIONS:
            tot = sum(vtune_cats[v].values())
            vals_pct.append(100.0 * vtune_cats[v][cname] / tot)
        vals_pct = np.array(vals_pct)
        bars_s = ax.bar(x, vals_pct, bottom=bottom, width=0.56, label=cname, color=ccol, edgecolor="#ffffff", lw=0.6, zorder=3)
        for i, val in enumerate(vals_pct):
            if val >= 5.5:
                ax.text(x[i], bottom[i] + val / 2.0, f"{val:.1f}%",
                        ha="center", va="center", fontsize=8.1, fontweight="bold",
                        color="white" if cname not in ("RK2 State Update",) else "#111111")
        bottom += vals_pct

    ax.set_xticks(x)
    ax.set_xticklabels([VER_LABELS[v] for v in VERSIONS])
    ax.set_ylabel("Share of Rank-0 VTune CPU Time (%)")
    ax.set_ylim(0, 118)
    ax.set_title("(b) Intel VTune 2024.2 Hotspot Share (Rank 0 inside 48-Rank Run)")
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.9)

    # (c) Step-Normalized VTune CPU Time per 1,200 Steps
    ax = axes[1, 0]
    bottom = np.zeros(len(VERSIONS))
    for cname, ccol in cat_order:
        vals_norm = np.array([
            vtune_cats[v][cname] * (1200.0 / PROF_SURVEY_STEPS[v]) for v in VERSIONS
        ])
        ax.bar(x, vals_norm, bottom=bottom, width=0.56, label=cname, color=ccol, edgecolor="#ffffff", lw=0.6, zorder=3)
        bottom += vals_norm

    for i, v in enumerate(VERSIONS):
        ax.text(x[i], bottom[i] + 0.12, f"{bottom[i]:.2f}s",
                ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([VER_LABELS[v] for v in VERSIONS])
    ax.set_ylabel("Normalized Rank-0 CPU Time / 1,200 Steps (s)")
    ax.set_ylim(0, bottom[0] * 1.18)
    ax.set_title("(c) Absolute VTune CPU Cost per 1,200 Steps (Profiler-Scaled)")
    ax.annotate(
        "SoA + no std::pow:\n-56.6% total CPU/step",
        xy=(1, bottom[1]), xytext=(0.7, bottom[0] * 0.72),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.1),
        fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", fc="#eef6ff", ec="#2b7bba", lw=0.8)
    )
    ax.annotate(
        "Fused ZMM AVX-512:\n-78.2% vs v0 (1.27s)",
        xy=(2, bottom[2]), xytext=(2.02, bottom[0] * 0.56),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.1),
        fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#1b9e77", lw=0.8)
    )

    # (d) APS/IPM MPI Time, Imbalance, and VTune Spin Time
    ax = axes[1, 1]
    w = 0.25
    mpi_pct = [aps_stats[v]["mpi_pct"] for v in VERSIONS]
    steady_pct = [max(0.0, aps_stats[v]["mpi_pct"] - aps_stats[v]["init_pct"]) for v in VERSIONS]
    imb_pct = [aps_stats[v]["imb_pct"] for v in VERSIONS]
    barriers = [aps_stats[v]["barrier_calls"] for v in VERSIONS]
    spins_norm = [vtune_spins[v] * (1200.0 / PROF_SURVEY_STEPS[v]) for v in VERSIONS]

    b1 = ax.bar(x - w, mpi_pct, width=w, label="Total MPI Time % (incl. MPI_Init)", color="#7b3294", edgecolor="#222222", lw=0.7, zorder=3)
    b2 = ax.bar(x, steady_pct, width=w, label="Steady-State MPI % (excl. MPI_Init)", color="#2c7bb6", edgecolor="#222222", lw=0.7, zorder=3)
    b3 = ax.bar(x + w, imb_pct, width=w, label="MPI Imbalance % (APS)", color="#e66101", edgecolor="#222222", lw=0.7, zorder=3)

    for i in range(len(VERSIONS)):
        ax.text(x[i] - w, mpi_pct[i] + 0.5, f"{mpi_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.text(x[i], steady_pct[i] + 0.5, f"{steady_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.text(x[i] + w, imb_pct[i] + 0.5, f"{imb_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.text(x[i], -3.6, f"Barriers: {barriers[i]:,}\nSpin: {vtune_spins[VERSIONS[i]]:.2f}s",
                ha="center", va="top", fontsize=7.6, color="#333333")

    ax.set_xticks(x)
    ax.set_xticklabels([VER_SHORT[v] for v in VERSIONS], fontsize=8.4)
    ax.set_ylabel("% of Application Elapsed Time (APS MPI)")
    ax.set_ylim(0, max(mpi_pct) * 1.28)
    ax.set_title("(d) APS MPI Bottleneck, Load Imbalance & Barrier Elimination")
    ax.legend(loc="upper right", frameon=True, fontsize=8.1)

    fig.suptitle(
        "AeroEuler2D (Mach 3.0 Forward-Facing Step): Profiler-Guided Optimization & VTune/APS Analysis",
        fontsize=13.5, fontweight="bold"
    )
    out = os.path.join(VIZ_DIR, "optimization_speedup_vtune.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_advisor_and_roofline():
    isa_by_ver = {}
    loops_by_ver = {}
    for v in VERSIONS:
        isa_by_ver[v], loops_by_ver[v] = parse_advisor_survey(v)
    roofs = parse_advisor_roofs("v2_avx512_simd")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), constrained_layout=True)

    # (a) Advisor Vector ISA Share (% of Survey Self Time)
    ax = axes[0]
    x = np.arange(len(VERSIONS))
    isa_cats = [
        ("AVX-512 (512-bit)", "#1b9e77"),
        ("AVX (256-bit memcpy)", "#386cb0"),
        ("SSE2 (128-bit)", "#e6ab02"),
        ("Scalar / Other", "#d95f02"),
    ]
    bottom = np.zeros(len(VERSIONS))
    for icat, icol in isa_cats:
        pcts = []
        for v in VERSIONS:
            tot = sum(isa_by_ver[v].values())
            pcts.append(100.0 * isa_by_ver[v][icat] / tot if tot > 0 else 0.0)
        pcts = np.array(pcts)
        ax.bar(x, pcts, bottom=bottom, width=0.55, label=icat, color=icol, edgecolor="#ffffff", lw=0.7, zorder=3)
        for i, p in enumerate(pcts):
            if p >= 4.5:
                ax.text(x[i], bottom[i] + p / 2.0, f"{p:.1f}%",
                        ha="center", va="center", fontsize=8.8, fontweight="bold",
                        color="white" if icat != "SSE2 (128-bit)" else "#111111")
        bottom += pcts

    ax.set_xticks(x)
    ax.set_xticklabels([VER_LABELS[v] for v in VERSIONS])
    ax.set_ylabel("Share of Intel Advisor Loop Self Time (%)")
    ax.set_ylim(0, 116)
    ax.set_title("(a) Vector ISA Shift Verified by Intel Advisor 2024.2 Survey")
    ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.3)

    ax.annotate(
        "Branchless HLLC + -xCORE-AVX512\n+ -qopt-zmm-usage=high:\nSSE2 drops 92.3% → 0.0%\nAVX-512 jumps 0% → 95.5%",
        xy=(2, 50), xytext=(1.02, 58),
        arrowprops=dict(arrowstyle="->", color="#111111", lw=1.2),
        fontsize=8.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eefaf4", ec="#1b9e77", lw=0.9)
    )

    # (b) Empirical Per-Rank Roofline (Single-Threaded Hardware Ceilings from advisor_*_roofs.csv)
    ax = axes[1]
    ai_grid = np.logspace(-1.8, 1.35, 400)
    dram_1t = roofs["DRAM Bandwidth (single-threaded)"]
    l3_1t = roofs["L3 Bandwidth (single-threaded)"]
    l2_1t = roofs["L2 Bandwidth (single-threaded)"]
    l1_1t = roofs["L1 Bandwidth (single-threaded)"]
    scalar_add_1t = roofs["Scalar Add Peak (single-threaded)"]
    dp_add_1t = roofs["DP Vector Add Peak (single-threaded)"]
    dp_fma_1t = roofs["DP Vector FMA Peak (single-threaded)"]

    ax.loglog(ai_grid, np.minimum(dp_fma_1t, l1_1t * ai_grid), lw=1.4, ls="--", color="#555555",
              label=f"L1 BW (1T): {l1_1t:.1f} GB/s")
    ax.loglog(ai_grid, np.minimum(dp_fma_1t, l2_1t * ai_grid), lw=1.6, ls="-.", color="#2b7bba",
              label=f"L2 BW (1T): {l2_1t:.1f} GB/s")
    ax.loglog(ai_grid, np.minimum(dp_fma_1t, l3_1t * ai_grid), lw=1.6, ls=":", color="#8e44ad",
              label=f"L3 BW (1T): {l3_1t:.1f} GB/s")
    ax.loglog(ai_grid, np.minimum(dp_fma_1t, dram_1t * ai_grid), lw=2.3, ls="-", color="#c0392b",
              label=f"DRAM BW (1T): {dram_1t:.2f} GB/s")

    ax.axhline(dp_fma_1t, lw=2.3, color="#111111", label=f"DP Vector FMA Peak (1T): {dp_fma_1t:.1f} GF/s")
    ax.axhline(dp_add_1t, lw=1.4, ls="--", color="#444444", label=f"DP Vector Add Peak (1T): {dp_add_1t:.1f} GF/s")
    ax.axhline(scalar_add_1t, lw=1.5, ls=":", color="#d95f02", label=f"Scalar Add Peak (1T): {scalar_add_1t:.2f} GF/s")

    markers = {"v0_baseline": "o", "v1_soa_memory": "s", "v2_avx512_simd": "^", "v3_mpi_overlap_hybrid": "D"}
    plotted_by_ver = {}
    for v in VERSIONS:
        # Plot top 5 by self_time plus highest-GFLOP/s compute loop so every annotated point is plotted
        by_t = sorted(loops_by_ver[v], key=lambda d: -d["self_time"])[:5]
        peak_gf_loop = max(loops_by_ver[v], key=lambda d: d["gflops"])
        sel = by_t + ([] if peak_gf_loop in by_t else [peak_gf_loop])
        plotted_by_ver[v] = sel
        ais = [d["ai"] for d in sel]
        gfs = [d["gflops"] for d in sel]
        sizes = [max(55.0, min(260.0, d["self_time"] * 180.0)) for d in sel]
        ax.scatter(ais, gfs, s=sizes, marker=markers[v], color=VER_COLORS[v], edgecolor="#111111",
                   lw=0.9, alpha=0.92, zorder=5, label=VER_SHORT[v])

    v0_flux = max(plotted_by_ver["v0_baseline"], key=lambda d: d["self_time"])
    v1_top = max(plotted_by_ver["v1_soa_memory"], key=lambda d: d["gflops"])
    v2_peak = max(plotted_by_ver["v2_avx512_simd"], key=lambda d: d["gflops"])
    v3_main = max(plotted_by_ver["v3_mpi_overlap_hybrid"], key=lambda d: d["self_time"])
    v3_peak = max(plotted_by_ver["v3_mpi_overlap_hybrid"], key=lambda d: d["gflops"])

    ax.annotate(f"v0 {v0_flux['label']}\n(AI={v0_flux['ai']:.2f}, {v0_flux['gflops']:.2f} GF/s)",
                xy=(v0_flux["ai"], v0_flux["gflops"]), xytext=(0.020, 0.21),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
                fontsize=7.7, bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9fa", ec="#6c757d", lw=0.7))

    ax.annotate(f"v1 {v1_top['label']}\n({v1_top['gflops']:.1f} GF/s)",
                xy=(v1_top["ai"], v1_top["gflops"]), xytext=(0.24, 3.8),
                arrowprops=dict(arrowstyle="->", color="#2b7bba", lw=1.0),
                fontsize=7.7, bbox=dict(boxstyle="round,pad=0.2", fc="#eef6ff", ec="#2b7bba", lw=0.7))

    ax.annotate(f"v2 fused update\n(AVX-512, {v2_peak['gflops']:.1f} GF/s)",
                xy=(v2_peak["ai"], v2_peak["gflops"]), xytext=(0.25, 19.0),
                arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.0),
                fontsize=7.7, bbox=dict(boxstyle="round,pad=0.2", fc="#eafaf1", ec="#1b9e77", lw=0.7))

    ax.annotate(f"v3 {v3_main['label']}\n(AI={v3_main['ai']:.2f}, {v3_main['gflops']:.1f} GF/s)",
                xy=(v3_main["ai"], v3_main["gflops"]), xytext=(1.05, 6.2),
                arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.0),
                fontsize=7.7, bbox=dict(boxstyle="round,pad=0.2", fc="#fff3e8", ec="#d95f02", lw=0.7))

    ax.annotate(f"v3 interior loop\n(AI={v3_peak['ai']:.2f}, {v3_peak['gflops']:.1f} GF/s)",
                xy=(v3_peak["ai"], v3_peak["gflops"]), xytext=(0.019, 25.0),
                arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.0),
                fontsize=7.7, bbox=dict(boxstyle="round,pad=0.2", fc="#fff3e8", ec="#d95f02", lw=0.7))

    dram_node = roofs["DRAM Bandwidth"]
    fma_node = roofs["DP Vector FMA Peak"]
    ax.text(0.03, 0.96,
            f"Node (48c) Ceilings: DRAM={dram_node:.1f} GB/s | DP FMA={fma_node/1000:.2f} TF/s\n"
            f"Loop GFLOP/s step-normalized from Advisor tripcounts (300 steps)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="#ffffffdd", ec="#bbbbbb", lw=0.7))

    ax.set_xlim(0.016, 4.5)
    ax.set_ylim(0.14, 150)
    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte)")
    ax.set_ylabel("Per-Rank Performance (GFLOP/s)")
    ax.set_title("(b) Empirical Per-Rank Roofline (Intel Advisor 2024.2 on Xeon Gold 6240R)")
    ax.legend(loc="lower right", ncol=2, frameon=True, fontsize=7.2)

    fig.suptitle(
        "AeroEuler2D Vectorization & Roofline Progression (Intel Advisor Survey + Tripcounts/FLOP)",
        fontsize=13.5, fontweight="bold"
    )
    out = os.path.join(VIZ_DIR, "advisor_vectorization_roofline.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_scaling_multi_panel():
    strong_rows = read_csv_rows(os.path.join(SCALING_DIR, "strong_scaling.csv"))
    weak_rows = read_csv_rows(os.path.join(SCALING_DIR, "weak_scaling.csv"))
    hyb_rows = read_csv_rows(os.path.join(SCALING_DIR, "hybrid_matrix.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.5), constrained_layout=True)

    # Extract Strong Scaling
    s_v0 = sorted([r for r in strong_rows if r["version"] == "v0_baseline"], key=lambda r: int(r["total_cores"]))
    s_v3 = sorted([r for r in strong_rows if r["version"] == "v3_mpi_overlap_hybrid"], key=lambda r: int(r["total_cores"]))

    cores = np.array([int(r["total_cores"]) for r in s_v3])
    mc_v0 = np.array([float(r["mcells_per_s"]) for r in s_v0])
    mc_v3 = np.array([float(r["mcells_per_s"]) for r in s_v3])
    w_v0 = np.array([float(r["walltime_s"]) for r in s_v0])
    w_v3 = np.array([float(r["walltime_s"]) for r in s_v3])

    sp_v0_self = mc_v0 / mc_v0[0]
    sp_v3_self = mc_v3 / mc_v3[0]
    eff_v0 = 100.0 * sp_v0_self / cores
    eff_v3 = 100.0 * sp_v3_self / cores

    # (a) Strong Scaling Throughput (MCells/s) vs Ideal
    ax = axes[0, 0]
    ax.loglog(cores, mc_v3[0] * cores, ls="--", lw=1.6, color="#333333", label="Ideal v3 Linear Scaling")
    ax.loglog(cores, mc_v3, marker="o", ms=7, lw=2.4, color=VER_COLORS["v3_mpi_overlap_hybrid"],
              label="v3 Non-blocking AVX-512 (300 steps)")
    ax.loglog(cores, mc_v0, marker="s", ms=6.5, lw=2.2, color=VER_COLORS["v0_baseline"],
              label="v0 Baseline AoS Scalar (60 steps)")

    for nd, lbl in [(48, "1 Node\n(48c)"), (96, "2 Nodes\n(96c)"), (192, "4 Nodes\n(192c)")]:
        ax.axvline(nd, color="#888888", ls=":", lw=1.0)
        ax.text(nd * 0.96, 1.35, lbl, ha="right", va="bottom", fontsize=7.8, color="#555555")

    ax.annotate(f"v3 @ 192c: {mc_v3[-1]:.1f} MC/s\n({sp_v3_self[-1]:.1f}× vs 1c v3 | {mc_v3[-1]/mc_v0[-1]:.2f}× vs 192c v0)",
                xy=(192, mc_v3[-1]), xytext=(16, 480),
                arrowprops=dict(arrowstyle="->", color=VER_COLORS["v3_mpi_overlap_hybrid"], lw=1.3),
                fontsize=8.3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff3e8", ec=VER_COLORS["v3_mpi_overlap_hybrid"], lw=0.8))

    ax.annotate(f"1 Node DRAM Saturation:\nv3={mc_v3[6]:.1f}, v0={mc_v0[6]:.1f} MC/s",
                xy=(48, mc_v3[6]), xytext=(6.5, 195),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
                fontsize=7.9, bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9fa", ec="#aaaaaa", lw=0.7))

    ax.set_xticks(cores)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Total CPU Cores (MPI Ranks)")
    ax.set_ylabel("Solver Throughput (MCells/s)")
    ax.set_ylim(0.9, 2500)
    ax.set_title("(a) Strong Scaling Throughput (2400×800 Grid, 1.61M Fluid Cells, 1–4 Nodes)")
    ax.legend(loc="upper left", frameon=True)

    # (b) Strong Scaling Parallel Efficiency (%)
    ax = axes[0, 1]
    x_idx = np.arange(len(cores))
    w_bar = 0.36
    ax.axhline(100.0, ls="--", lw=1.3, color="#222222", label="Ideal 100% Efficiency")
    b_v3 = ax.bar(x_idx - w_bar / 2, eff_v3, width=w_bar, color=VER_COLORS["v3_mpi_overlap_hybrid"],
                  edgecolor="#222222", lw=0.7, label="v3 Parallel Efficiency (%)")
    b_v0 = ax.bar(x_idx + w_bar / 2, eff_v0, width=w_bar, color=VER_COLORS["v0_baseline"],
                  edgecolor="#222222", lw=0.7, label="v0 Parallel Efficiency (%)")

    for i in range(len(cores)):
        ax.text(x_idx[i] - w_bar / 2 - 0.02, eff_v3[i] + 1.8, f"{eff_v3[i]:.0f}%",
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9c3f00")
        ax.text(x_idx[i] + w_bar / 2 + 0.02, eff_v0[i] + 1.8, f"{eff_v0[i]:.0f}%",
                ha="center", va="bottom", fontsize=7.2, color="#444444")

    ax.annotate("4 nodes: 4× L3 cache (300 MB)\n+ 4× DRAM BW fits ~8.4k cells/core\n→ 94.0% efficiency at 192 cores!",
                xy=(8 - w_bar / 2, eff_v3[8]), xytext=(2.8, 114),
                arrowprops=dict(arrowstyle="->", color=VER_COLORS["v3_mpi_overlap_hybrid"], lw=1.2),
                fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff3e8", ec=VER_COLORS["v3_mpi_overlap_hybrid"], lw=0.8))

    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(c) for c in cores])
    ax.set_xlabel("Total CPU Cores (MPI Ranks)")
    ax.set_ylabel("Parallel Efficiency vs 1-Core Baseline (%)")
    ax.set_ylim(0, 136)
    ax.set_title("(b) Strong Scaling Parallel Efficiency: Cache & DRAM Bandwidth Effects")
    ax.legend(loc="lower left", frameon=True)

    # (c) Weak Scaling (~8,400 Fluid Cells/Core, 48..192 Cores, 400 steps)
    ax = axes[1, 0]
    w_v0_r = sorted([r for r in weak_rows if r["version"] == "v0_baseline"], key=lambda r: int(r["total_cores"]))
    w_v3_r = sorted([r for r in weak_rows if r["version"] == "v3_mpi_overlap_hybrid"], key=lambda r: int(r["total_cores"]))
    wc = np.array([int(r["total_cores"]) for r in w_v3_r])
    wmc_v0 = np.array([float(r["mcells_per_s"]) for r in w_v0_r])
    wmc_v3 = np.array([float(r["mcells_per_s"]) for r in w_v3_r])
    wt_v0 = np.array([float(r["walltime_s"]) for r in w_v0_r])
    wt_v3 = np.array([float(r["walltime_s"]) for r in w_v3_r])
    weff_v0 = 100.0 * wt_v0[0] / wt_v0
    weff_v3 = 100.0 * wt_v3[0] / wt_v3

    wx = np.arange(len(wc))
    ax.bar(wx - w_bar / 2, wmc_v3, width=w_bar, color=VER_COLORS["v3_mpi_overlap_hybrid"],
           edgecolor="#222222", lw=0.7, label="v3 Throughput (MCells/s)")
    ax.bar(wx + w_bar / 2, wmc_v0, width=w_bar, color=VER_COLORS["v0_baseline"],
           edgecolor="#222222", lw=0.7, label="v0 Throughput (MCells/s)")

    for i in range(len(wc)):
        if i == 2:
            ax.text(wx[i] - w_bar / 2, wmc_v3[i] - 32,
                    f"{wmc_v3[i]:.0f}\n({wt_v3[i]:.2f}s)", ha="center", va="top",
                    fontsize=7.9, fontweight="bold", color="white")
        else:
            ax.text(wx[i] - w_bar / 2, wmc_v3[i] + 18,
                    f"{wmc_v3[i]:.0f}\n({wt_v3[i]:.2f}s)", ha="center", va="bottom",
                    fontsize=7.9, fontweight="bold", color="#111111")
        ax.text(wx[i] + w_bar / 2, wmc_v0[i] + 18,
                f"{wmc_v0[i]:.0f}\n({wt_v0[i]:.2f}s)", ha="center", va="bottom", fontsize=7.6)

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(wx, weff_v3, marker="o", lw=2.2, color="#b00020", label="v3 Weak Eff. (%)")
    ax2.plot(wx, weff_v0, marker="^", ls="--", lw=1.8, color="#2b7bba", label="v0 Weak Eff. (%)")
    for i in range(len(wc)):
        if i == 3:
            ax2.text(wx[i] - 0.16, weff_v3[i] - 5.5, f"{weff_v3[i]:.1f}%",
                     ha="center", va="top", fontsize=7.9, fontweight="bold", color="#b00020",
                     bbox=dict(boxstyle="round,pad=0.15", fc="#ffffffdd", ec="#b00020", lw=0.6))
        else:
            ax2.text(wx[i], weff_v3[i] + 3.2, f"{weff_v3[i]:.1f}%",
                     ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#b00020")
    ax2.set_ylabel("Weak Scaling Efficiency  $T(48)/T(P)$  (%)", color="#222222")
    ax2.set_ylim(0, 128)

    wlabels = [f"{int(r['total_cores'])}c ({int(r['total_cores'])//48}N)\n{r['nx']}×{r['ny']}" for r in w_v3_r]
    ax.set_xticks(wx)
    ax.set_xticklabels(wlabels, fontsize=8.4)
    ax.set_ylabel("Aggregate Throughput (MCells/s)")
    ax.set_ylim(0, max(wmc_v3) * 1.48)
    ax.set_title("(c) Weak Scaling (~8,400 Cells/Core, 400 Steps, 1–4 cbhm Nodes)")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.01, 0.72), frameon=True, fontsize=7.7)

    # (d) Hybrid MPI x OpenMP Matrix on 48 Cores (1 Node, 2400x800, 300 Steps)
    ax = axes[1, 1]
    hx = np.arange(len(hyb_rows))
    h_mc = np.array([float(r["mcells_per_s"]) for r in hyb_rows])
    h_wt = np.array([float(r["walltime_s"]) for r in hyb_rows])
    h_labels = [f"{r['mpi_ranks']}×{r['omp_threads']}" for r in hyb_rows]
    best_idx = int(np.argmax(h_mc))

    bar_cols = ["#1b9e77" if i == best_idx else ("#d95f02" if h_mc[i] >= 120 else "#8c2d04")
                for i in range(len(hyb_rows))]
    hbars = ax.bar(hx, h_mc, width=0.60, color=bar_cols, edgecolor="#222222", lw=0.8, zorder=3)
    for i, b in enumerate(hbars):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5,
                f"{h_mc[i]:.1f}\n({h_wt[i]:.2f}s)", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold" if i == best_idx else "normal")

    ax.annotate(f"Optimal: 24 MPI × 2 OMP\n{h_mc[best_idx]:.2f} MC/s ({h_wt[best_idx]:.2f}s)\n3.14× faster than 1×48",
                xy=(best_idx, h_mc[best_idx] + 16), xytext=(2.8, h_mc[best_idx] * 1.13),
                arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.2),
                fontsize=8.1, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#1b9e77", lw=0.8))

    ax.annotate("Cross-socket NUMA +\nOMP fork/join penalty",
                xy=(len(hx) - 1, h_mc[-1] + 14), xytext=(4.5, 92),
                arrowprops=dict(arrowstyle="->", color="#8c2d04", lw=1.2),
                fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff0eb", ec="#8c2d04", lw=0.8))

    ax.set_xticks(hx)
    ax.set_xticklabels(h_labels)
    ax.set_xlabel("Hybrid Configuration (MPI Ranks × OpenMP Threads = 48 Cores)")
    ax.set_ylabel("Throughput (MCells/s)")
    ax.set_ylim(0, max(h_mc) * 1.32)
    ax.set_title("(d) Hybrid MPI × OpenMP Sensitivity on 48 Cores (1 cbhm Node, 2400×800)")

    fig.suptitle(
        "AeroEuler2D Scaling Study: Multi-Node Strong/Weak Scaling (1–192 Cores) & Hybrid MPI×OpenMP",
        fontsize=13.5, fontweight="bold"
    )
    out = os.path.join(VIZ_DIR, "scaling_strong_weak_hybrid.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    os.makedirs(VIZ_DIR, exist_ok=True)
    setup_style()
    plot_optimization_and_vtune()
    plot_advisor_and_roofline()
    plot_scaling_multi_panel()


if __name__ == "__main__":
    main()
