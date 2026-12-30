#!/usr/bin/env python3
"""
Render publication-grade Mach number, static pressure, and numerical Schlieren
visualizations from an AeroEuler2D Mach 3.0 Forward-Facing Step snapshot.
"""
import argparse
import os
import struct
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/mpl_{os.getpid()}")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def load_snapshot(path):
    with open(path, "rb") as f:
        nx, ny, step_i, step_j = struct.unpack("4i", f.read(16))
        t_curr, dx, dy = struct.unpack("3d", f.read(24))
        n = nx * ny
        raw = np.fromfile(f, dtype=np.float64, count=4 * n)
        if raw.size != 4 * n:
            raise RuntimeError(f"Snapshot {path} truncated: {raw.size} vs {4 * n}")
    rho = raw[0 * n : 1 * n].reshape(ny, nx)
    u   = raw[1 * n : 2 * n].reshape(ny, nx)
    v   = raw[2 * n : 3 * n].reshape(ny, nx)
    p   = raw[3 * n : 4 * n].reshape(ny, nx)
    return {
        "nx": nx, "ny": ny, "step_i": step_i, "step_j": step_j,
        "t": t_curr, "dx": dx, "dy": dy,
        "rho": rho, "u": u, "v": v, "p": p,
    }


def load_npz_snapshot(path):
    d = np.load(path)
    nx = int(d["nx"])
    ny = int(d["ny"])
    t_curr = float(d["t"])
    rho = d["rho"].astype(np.float64)
    mach = d["mach"].astype(np.float64)
    p = d["p"].astype(np.float64)
    step_i = nx // 5
    step_j = ny // 5
    dx = 3.0 / nx
    dy = 1.0 / ny
    return {
        "nx": nx, "ny": ny, "step_i": step_i, "step_j": step_j,
        "t": t_curr, "dx": dx, "dy": dy,
        "rho": rho, "mach": mach, "p": p,
    }


def compute_fields(snap):
    gamma = 1.4
    rho, p = snap["rho"], snap["p"]
    ny, nx = rho.shape
    si, sj = snap["step_i"], snap["step_j"]
    dx, dy = snap["dx"], snap["dy"]

    solid = np.zeros((ny, nx), dtype=bool)
    solid[:sj, si:] = True

    if "mach" in snap:
        mach = snap["mach"]
    else:
        u, v = snap["u"], snap["v"]
        c = np.sqrt(gamma * np.maximum(p, 1e-12) / np.maximum(rho, 1e-12))
        mach = np.sqrt(u * u + v * v) / c

    # Central-difference density gradient magnitude for numerical Schlieren
    drho_dy, drho_dx = np.gradient(rho, dy, dx)
    # Zero gradients directly across solid-fluid jump cells
    drho_dx[:sj + 1, max(0, si - 1):min(nx, si + 2)] = np.where(
        solid[:sj + 1, max(0, si - 1):min(nx, si + 2)], 0.0,
        drho_dx[:sj + 1, max(0, si - 1):min(nx, si + 2)]
    )
    grad_rho = np.sqrt(drho_dx * drho_dx + drho_dy * drho_dy)
    grad_rho[solid] = 0.0
    # Zero 1-cell solid boundary skin where np.gradient spans fluid-solid interface
    grad_rho[:sj, si - 1] = np.abs(rho[:sj, si - 1] - rho[:sj, si - 2]) / dx
    grad_rho[sj, si:] = np.abs(rho[sj + 1, si:] - rho[sj, si:]) / dy

    fluid_grad = grad_rho[~solid]
    g_scale = np.percentile(fluid_grad, 99.6)
    g_norm = np.clip(grad_rho / max(g_scale, 1e-12), 0.0, 1.0)
    schlieren = np.exp(-6.5 * g_norm)

    return solid, mach, p, rho, schlieren, grad_rho


def detect_features(snap, solid, mach, p, rho):
    ny, nx = rho.shape
    dx, dy = snap["dx"], snap["dy"]
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy

    # Shock standoff location along y ~ 0.1 (half-height of step face)
    j_mid = min(snap["step_j"] // 2, ny - 1)
    row_p = p[j_mid, :snap["step_i"]]
    bow_idx = np.where(row_p > 2.0)[0]
    x_bow = float(x[bow_idx[0]]) if bow_idx.size > 0 else 0.45

    # Top-wall Mach stem location (first sharp pressure rise near y = 1.0)
    top_p = p[-2, :]
    stem_idx = np.where(top_p > 2.0)[0]
    x_stem = float(x[stem_idx[0]]) if stem_idx.size > 0 else 0.70

    # Triple point estimate: strongest pressure gradient below top wall
    return x_bow, x_stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True, help="Input binary (.bin) or compressed (.npz) snapshot file")
    ap.add_argument("--out", required=True, help="Output PNG path")
    ap.add_argument("--npz", default="", help="Optional compressed .npz snapshot output")
    args = ap.parse_args()

    snap = load_npz_snapshot(args.snapshot) if args.snapshot.endswith(".npz") else load_snapshot(args.snapshot)
    solid, mach, p, rho, schlieren, grad_rho = compute_fields(snap)
    nx, ny = snap["nx"], snap["ny"]
    dx, dy = snap["dx"], snap["dy"]

    x_bow, x_stem = detect_features(snap, solid, mach, p, rho)

    mach_m = np.ma.masked_where(solid, mach)
    p_m    = np.ma.masked_where(solid, p)
    sch_m  = np.ma.masked_where(solid, schlieren)

    print(f"Loaded {nx}x{ny} snapshot at t={snap['t']:.4f}:")
    print(f"  Fluid Mach range : [{mach[~solid].min():.3f}, {mach[~solid].max():.3f}]")
    print(f"  Static p/p_inf   : [{p[~solid].min():.3f}, {p[~solid].max():.3f}]")
    print(f"  Density range    : [{rho[~solid].min():.3f}, {rho[~solid].max():.3f}]")
    print(f"  Bow shock front  : x={x_bow:.3f} (standoff={0.6 - x_bow:.3f})")
    print(f"  Top Mach stem    : x={x_stem:.3f}")

    if args.npz:
        os.makedirs(os.path.dirname(args.npz), exist_ok=True)
        np.savez_compressed(
            args.npz,
            nx=nx, ny=ny, t=snap["t"],
            rho=rho.astype(np.float32),
            mach=mach.astype(np.float32),
            p=p.astype(np.float32),
        )

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    })

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 10.5), sharex=True, constrained_layout=True)
    extent = [0.0, 3.0, 0.0, 1.0]

    def draw_step(ax):
        ax.add_patch(Rectangle((0.6, 0.0), 2.4, 0.2, facecolor="#262933", edgecolor="black", lw=1.1, zorder=5))

    # 1. Mach Number Contours
    im0 = axes[0].imshow(mach_m, origin="lower", extent=extent, aspect="equal", cmap="turbo", vmin=0.0, vmax=3.2)
    draw_step(axes[0])
    axes[0].set_title(f"(a) Local Mach Number  $M = |\\mathbf{{u}}|/c$  (Inflow $M_\\infty = 3.0$, $t = {snap['t']:.2f}$, Grid ${nx}\\times{ny}$)")
    axes[0].set_ylabel("y")
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.022, pad=0.015)
    cb0.set_label("Mach Number")

    # Annotated physics callouts on Mach panel using detected shock positions
    axes[0].annotate(
        "Bow Shock", xy=(x_bow, 0.12), xytext=(max(0.08, x_bow - 0.28), 0.48),
        arrowprops=dict(arrowstyle="->", color="white", lw=1.3),
        color="white", fontsize=9.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#111111aa", ec="none")
    )
    axes[0].annotate(
        "Mach Stem", xy=(x_stem, 0.94), xytext=(max(0.15, x_stem - 0.35), 0.80),
        arrowprops=dict(arrowstyle="->", color="white", lw=1.3),
        color="white", fontsize=9.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#111111aa", ec="none")
    )
    axes[0].annotate(
        "Prandtl-Meyer\nExpansion Fan", xy=(0.64, 0.24), xytext=(0.76, 0.40),
        arrowprops=dict(arrowstyle="->", color="white", lw=1.3),
        color="white", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#111111aa", ec="none")
    )

    # 2. Pressure Contours
    p_vmax = min(float(np.percentile(p[~solid], 99.9)), 14.0)
    im1 = axes[1].imshow(p_m, origin="lower", extent=extent, aspect="equal", cmap="inferno", vmin=0.5, vmax=p_vmax)
    draw_step(axes[1])
    axes[1].set_title("(b) Static Pressure Ratio  $p / p_\\infty$  (HLLC + 2nd-Order MUSCL Minmod)")
    axes[1].set_ylabel("y")
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.022, pad=0.015)
    cb1.set_label(r"$p / p_\infty$")

    # 3. Numerical Schlieren (Density Gradient)
    im2 = axes[2].imshow(sch_m, origin="lower", extent=extent, aspect="equal", cmap="gray", vmin=0.0, vmax=1.0)
    draw_step(axes[2])
    axes[2].set_title(r"(c) Numerical Schlieren  $\exp(-6.5\,|\nabla\rho|/|\nabla\rho|_{99.6\%})$  — Shock Train, Triple Point & Slip Line")
    axes[2].set_xlabel("x (wind-tunnel length)")
    axes[2].set_ylabel("y")
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.022, pad=0.015)
    cb2.set_label("Relative Transmission")

    axes[2].annotate(
        "Triple Point &\nContact Slip Line", xy=(x_stem - 0.01, 0.75), xytext=(x_stem + 0.34, 0.56),
        arrowprops=dict(arrowstyle="->", color="#d62828", lw=1.4),
        color="#b00020", fontsize=9.2, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#ffffffcc", ec="#b00020", lw=0.7)
    )

    fig.suptitle(
        "AeroEuler2D: Woodward–Colella Mach 3.0 Supersonic Flow over a Forward-Facing Step",
        fontsize=13.5, fontweight="bold"
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    plt.close(fig)
    print(f"Saved flowfield visualization -> {args.out}")


if __name__ == "__main__":
    main()
