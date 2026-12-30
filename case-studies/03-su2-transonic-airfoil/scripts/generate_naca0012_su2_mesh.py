#!/usr/bin/env python3
"""
Generate a structured C-grid ASCII .su2 mesh around a sharp-trailing-edge
NACA 0012 airfoil for compressible transonic/supersonic Euler CFD in SU2.

Geometry:
    NACA 0012 analytical thickness distribution (closed trailing edge at x/c = 1):
        y_t(x) = +/- 5 * 0.12 * (0.2969*sqrt(x) - 0.1260*x - 0.3516*x^2
                                 + 0.2843*x^3 - 0.1036*x^4)

Topology:
    - Single seamless C-grid block converted to counter-clockwise QUAD (type 9)
      elements with stitched wake centerline nodes (y = 0, x in [1, x_out]).
    - Farfield boundary (MARKER_TAG= farfield) combines the upstream semicircle
      centered at (1, 0) of radius R_far, the top/bottom horizontal lines y = +/-R_far,
      and the vertical outflow boundary at x = x_out.
    - Airfoil surface (MARKER_TAG= airfoil) wraps continuously around the profile.
    - Hermite normal blending ensures near-wall orthogonality and zero inverted cells.

Usage:
    python3 generate_naca0012_su2_mesh.py --mesh-level coarse --output meshes/naca0012_coarse.su2
    python3 generate_naca0012_su2_mesh.py --mesh-level fine   --output meshes/naca0012_fine.su2
"""

from __future__ import annotations

import argparse
import math
import os
import time
import numpy as np


MESH_PRESETS = {
    "coarse": {
        "n_surf": 120,      # per side (upper/lower) -> 240 airfoil faces
        "n_wake": 80,       # wake streamwise cells -> 400 total C-loop cells
        "n_normal": 100,    # wall-to-farfield layers -> 40,000 quad cells
        "r_far": 40.0,
        "x_out": 40.0,
        "dy_wall": 1.2e-3,
        "cosine_blend": 0.85,
    },
    "medium": {
        "n_surf": 200,      # 400 airfoil faces
        "n_wake": 110,      # 620 C-loop cells
        "n_normal": 180,    # 111,600 quad cells
        "r_far": 40.0,
        "x_out": 40.0,
        "dy_wall": 7.0e-4,
        "cosine_blend": 0.85,
    },
    "fine": {
        "n_surf": 320,      # 640 airfoil faces
        "n_wake": 160,      # 960 C-loop cells
        "n_normal": 300,    # 288,000 quad cells
        "r_far": 40.0,
        "x_out": 40.0,
        "dy_wall": 4.0e-4,
        "cosine_blend": 0.85,
    },
}


def naca0012_y(x: np.ndarray) -> np.ndarray:
    """Exact sharp-TE NACA 0012 half-thickness distribution on x in [0, 1]."""
    xc = np.clip(x, 0.0, 1.0)
    yt = 5.0 * 0.12 * (
        0.2969 * np.sqrt(xc)
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )
    yt = np.where(xc <= 0.0, 0.0, yt)
    yt = np.where(xc >= 1.0, 0.0, yt)
    return yt


def solve_geometric_ratio(length: float, dx0: float, n_cells: int) -> float:
    """Solve dx0 * (r^n - 1) / (r - 1) = length for geometric growth ratio r > 1."""
    if n_cells * dx0 >= length:
        return 1.0
    lo, hi = 1.0 + 1e-9, 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        total = dx0 * (mid**n_cells - 1.0) / (mid - 1.0)
        if total < length:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def geometric_progression(length: float, dx0: float, n_cells: int) -> np.ndarray:
    """Return 1D array of length (n_cells + 1) spanning [0, length] with first step dx0."""
    r = solve_geometric_ratio(length, dx0, n_cells)
    if abs(r - 1.0) < 1e-8:
        return np.linspace(0.0, length, n_cells + 1)
    steps = dx0 * (r ** np.arange(n_cells))
    coords = np.zeros(n_cells + 1, dtype=np.float64)
    coords[1:] = np.cumsum(steps)
    coords *= length / coords[-1]
    return coords


def build_c_grid(
    n_surf: int,
    n_wake: int,
    n_normal: int,
    r_far: float,
    x_out: float,
    dy_wall: float,
    cosine_blend: float,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """
    Build structured C-grid arrays X, Y of shape (Ni + 1, Nj + 1).
    Returns (X, Y, i_te1, i_le, i_te2).
    """
    # Airfoil surface parameterization u in [0, 1] from LE (0) to TE (1)
    u = np.linspace(0.0, 1.0, n_surf + 1)
    x_surf = cosine_blend * 0.5 * (1.0 - np.cos(math.pi * u)) + (1.0 - cosine_blend) * u
    x_surf[0] = 0.0
    x_surf[-1] = 1.0
    y_surf = naca0012_y(x_surf)

    dx_te = x_surf[-1] - x_surf[-2]
    x_wake = 1.0 + geometric_progression(x_out - 1.0, dx_te, n_wake)

    # C-loop indices:
    #   [0 .. i_te1]        : wake lower (x_out -> 1.0, y = 0)
    #   [i_te1 .. i_le]     : airfoil lower (1.0 -> 0.0, y <= 0)
    #   [i_le .. i_te2]     : airfoil upper (0.0 -> 1.0, y >= 0)
    #   [i_te2 .. Ni]       : wake upper (1.0 -> x_out, y = 0)
    i_te1 = n_wake
    i_le = n_wake + n_surf
    i_te2 = n_wake + 2 * n_surf
    ni = 2 * n_wake + 2 * n_surf
    nj = n_normal

    x0 = np.zeros(ni + 1, dtype=np.float64)
    y0 = np.zeros(ni + 1, dtype=np.float64)
    x1 = np.zeros(ni + 1, dtype=np.float64)
    y1 = np.zeros(ni + 1, dtype=np.float64)

    # 1. Wake lower: x_out -> 1.0
    x0[: i_te1 + 1] = x_wake[::-1]
    y0[: i_te1 + 1] = 0.0
    x1[: i_te1 + 1] = x_wake[::-1]
    y1[: i_te1 + 1] = -r_far

    # 2. Airfoil lower: TE -> LE (excluding duplicate endpoints handled cleanly)
    x0[i_te1 : i_le + 1] = x_surf[::-1]
    y0[i_te1 : i_le + 1] = -y_surf[::-1]

    # 3. Airfoil upper: LE -> TE
    x0[i_le : i_te2 + 1] = x_surf
    y0[i_le : i_te2 + 1] = y_surf

    # 4. Wake upper: 1.0 -> x_out
    x0[i_te2:] = x_wake
    y0[i_te2:] = 0.0
    x1[i_te2:] = x_wake
    y1[i_te2:] = r_far

    # Outer semicircle for airfoil section [i_te1 .. i_te2], centered at (1, 0) with radius r_far
    # Match arclength parameterization smoothly from inner airfoil points so lines don't bunch at LE/TE
    ds_inner = np.hypot(np.diff(x0[i_te1 : i_te2 + 1]), np.diff(y0[i_te1 : i_te2 + 1]))
    s_inner = np.zeros(i_te2 - i_te1 + 1, dtype=np.float64)
    s_inner[1:] = np.cumsum(ds_inner)
    s_inner /= s_inner[-1]

    # Smooth blend between pure arclength and angular distribution around semicircle
    # Angle phi from -pi/2 (bottom TE: (1, -r_far)) through -pi (LE: (1-r_far, 0)) to -3pi/2 (top TE: (1, +r_far))
    # Easier: theta_arc in [-pi/2, +pi/2] via x_far = 1 - r_far*cos(theta), y_far = r_far*sin(theta)
    # Wait: theta = -pi/2 -> (1, -r_far), theta = 0 -> (1-r_far, 0), theta = +pi/2 -> (1, +r_far)
    theta_arc = -0.5 * math.pi + math.pi * s_inner
    x1[i_te1 : i_te2 + 1] = 1.0 - r_far * np.cos(theta_arc)
    y1[i_te1 : i_te2 + 1] = r_far * np.sin(theta_arc)

    # Compute outward surface normal on airfoil section for Hermite orthogonality
    nx = np.zeros(ni + 1, dtype=np.float64)
    ny = np.zeros(ni + 1, dtype=np.float64)

    # Wake normals are purely vertical
    nx[:i_te1] = 0.0
    ny[:i_te1] = -1.0
    nx[i_te2 + 1 :] = 0.0
    ny[i_te2 + 1 :] = 1.0

    # Airfoil surface tangents -> outward normal (remember i runs clockwise: (tx, ty) -> (-ty, tx))
    for i in range(i_te1 + 1, i_te2):
        tx = x0[i + 1] - x0[i - 1]
        ty = y0[i + 1] - y0[i - 1]
        mag = math.hypot(tx, ty)
        nx[i] = -ty / mag
        ny[i] = tx / mag

    # Blend normals smoothly near TE (x >= 0.85) so transverse TE line stays vertical (0, +/-1)
    # Physical chord-based blend ensures grid-independent non-crossing at any resolution
    nx[i_te1] = 0.0
    ny[i_te1] = -1.0
    nx[i_te2] = 0.0
    ny[i_te2] = 1.0
    x_blend_start = 0.82
    for i in range(i_te1 + 1, i_te2):
        if x0[i] > x_blend_start:
            s_b = (1.0 - x0[i]) / (1.0 - x_blend_start)  # 0 at TE, 1 at x_blend_start
            w = 0.5 * (1.0 - math.cos(math.pi * s_b))
            ny_ref = -1.0 if i < i_le else 1.0
            vx = w * nx[i]
            vy = (1.0 - w) * ny_ref + w * ny[i]
            vm = math.hypot(vx, vy)
            nx[i], ny[i] = vx / vm, vy / vm

    # Radial stretching parameter g in [0, 1]
    s_rad = geometric_progression(r_far, dy_wall, nj)  # shape (nj + 1,) in [0, r_far]
    g = (s_rad / r_far)[None, :]  # (1, nj + 1)

    # Straight chord vector from inner to outer
    dx = x1 - x0
    dy = y1 - y0
    dist = np.hypot(dx, dy)
    ux = dx / dist
    uy = dy / dist

    # Exponentially-decaying wall-normal blend: orthogonal at j=0, smoothly transitions to radial farfield
    blend_scale = 0.28
    phi = s_rad[None, :] * ((1.0 - g) ** 2) * np.exp(-s_rad[None, :] / blend_scale)

    X = x0[:, None] + dx[:, None] * g + (nx - ux)[:, None] * phi
    Y = y0[:, None] + dy[:, None] * g + (ny - uy)[:, None] * phi

    # Enforce exact wake line symmetry and exact outer/inner boundaries
    X[: i_te1 + 1, :] = x0[: i_te1 + 1, None]
    Y[: i_te1 + 1, :] = -r_far * g
    X[i_te2:, :] = x0[i_te2:, None]
    Y[i_te2:, :] = r_far * g

    return X, Y, i_te1, i_le, i_te2


def check_mesh_quality(
    points: np.ndarray, quads: np.ndarray
) -> tuple[float, float, float, int]:
    """
    Verify counter-clockwise orientation, positive quad area, and minimum interior angle.
    Returns (min_area, min_angle_deg, max_angle_deg, num_inverted).
    """
    p0 = points[quads[:, 0]]
    p1 = points[quads[:, 1]]
    p2 = points[quads[:, 2]]
    p3 = points[quads[:, 3]]

    # Triangle areas of split (p0,p1,p2) and (p0,p2,p3)
    a1 = 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    a2 = 0.5 * ((p2[:, 0] - p0[:, 0]) * (p3[:, 1] - p0[:, 1]) - (p2[:, 1] - p0[:, 1]) * (p3[:, 0] - p0[:, 0]))
    areas = a1 + a2
    n_inv = int(np.sum((a1 <= 0.0) | (a2 <= 0.0) | (areas <= 0.0)))

    # Edge vectors around quad
    e0 = p1 - p0
    e1 = p2 - p1
    e2 = p3 - p2
    e3 = p0 - p3
    edges = [e0, e1, e2, e3]

    min_ang = 180.0
    max_ang = 0.0
    for k in range(4):
        va = -edges[(k - 1) % 4]
        vb = edges[k]
        dot = np.sum(va * vb, axis=1)
        mag = np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1)
        cos_t = np.clip(dot / np.maximum(mag, 1e-30), -1.0, 1.0)
        ang = np.degrees(np.arccos(cos_t))
        min_ang = min(min_ang, float(np.min(ang)))
        max_ang = max(max_ang, float(np.max(ang)))

    return float(np.min(areas)), min_ang, max_ang, n_inv


def assemble_and_write_su2(
    X: np.ndarray,
    Y: np.ndarray,
    i_te1: int,
    i_te2: int,
    out_path: str,
) -> dict[str, float | int]:
    """Stitch wake cut, build QUAD & boundary marker arrays, verify quality, and write .su2."""
    ni = X.shape[0] - 1
    nj = X.shape[1] - 1
    n_wake = i_te1

    # Assign unique global point IDs, stitching wake bottom [0..i_te1, 0] with wake top [ni..i_te2, 0]
    node_ids = np.full((ni + 1, nj + 1), -1, dtype=np.int64)
    pts_x = []
    pts_y = []
    next_id = 0

    for i in range(ni + 1):
        for j in range(nj + 1):
            if j == 0 and i >= i_te2:
                # Map top wake node (including TE at i == i_te2) to corresponding bottom wake node
                mirror_i = ni - i  # i == i_te2 -> ni - i_te2 == i_te1
                node_ids[i, j] = node_ids[mirror_i, 0]
            else:
                node_ids[i, j] = next_id
                pts_x.append(X[i, j])
                pts_y.append(Y[i, j])
                next_id += 1

    points = np.column_stack([pts_x, pts_y])
    npoin = points.shape[0]

    # Build counter-clockwise quads: (node(i,j), node(i+1,j), node(i+1,j+1), node(i,j+1))
    n0 = node_ids[:-1, :-1].ravel()
    n1 = node_ids[1:, :-1].ravel()
    n2 = node_ids[1:, 1:].ravel()
    n3 = node_ids[:-1, 1:].ravel()
    quads = np.column_stack([n0, n1, n2, n3])
    nelem = quads.shape[0]

    min_area, min_ang, max_ang, n_inv = check_mesh_quality(points, quads)
    if n_inv > 0:
        raise RuntimeError(f"Mesh validation failed: {n_inv} inverted/degenerate quads found!")

    # Boundary markers
    # 1) airfoil: j=0, i = i_te1 .. i_te2 - 1
    airfoil_edges = np.column_stack([
        node_ids[i_te1:i_te2, 0],
        node_ids[i_te1 + 1 : i_te2 + 1, 0],
    ])

    # 2) farfield: closed outer loop around C-grid + outflow vertical lines
    #    - outflow bottom: i=0, j=0..nj-1
    #    - outer C/top/bottom: j=nj, i=0..ni-1
    #    - outflow top: i=ni, j=nj..1 -> (node(ni, j), node(ni, j-1))
    ff_bot = np.column_stack([node_ids[0, :-1], node_ids[0, 1:]])
    ff_outer = np.column_stack([node_ids[:-1, nj], node_ids[1:, nj]])
    ff_top = np.column_stack([node_ids[ni, 1:][::-1], node_ids[ni, :-1][::-1]])
    farfield_edges = np.vstack([ff_bot, ff_outer, ff_top])

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    elem_data = np.column_stack([
        np.full(nelem, 9, dtype=np.int64),
        quads,
        np.arange(nelem, dtype=np.int64),
    ])
    pt_data = np.rec.fromarrays(
        [points[:, 0], points[:, 1], np.arange(npoin, dtype=np.int64)],
        names="x,y,idx",
    )
    af_data = np.column_stack([np.full(len(airfoil_edges), 3, dtype=np.int64), airfoil_edges])
    ff_data = np.column_stack([np.full(len(farfield_edges), 3, dtype=np.int64), farfield_edges])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("NDIME= 2\n")
        f.write(f"NELEM= {nelem}\n")
        np.savetxt(f, elem_data, fmt="%d\t%d\t%d\t%d\t%d\t%d")

        f.write(f"NPOIN= {npoin}\n")
        np.savetxt(f, pt_data, fmt=["%.15e", "%.15e", "%d"], delimiter="\t")

        f.write("NMARK= 2\n")
        f.write("MARKER_TAG= airfoil\n")
        f.write(f"MARKER_ELEMS= {len(airfoil_edges)}\n")
        np.savetxt(f, af_data, fmt="%d\t%d\t%d")

        f.write("MARKER_TAG= farfield\n")
        f.write(f"MARKER_ELEMS= {len(farfield_edges)}\n")
        np.savetxt(f, ff_data, fmt="%d\t%d\t%d")

    return {
        "nelem": nelem,
        "npoin": npoin,
        "n_airfoil_edges": len(airfoil_edges),
        "n_farfield_edges": len(farfield_edges),
        "min_area": min_area,
        "min_angle_deg": min_ang,
        "max_angle_deg": max_ang,
        "n_inverted": n_inv,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate structured NACA 0012 C-grid .su2 mesh")
    parser.add_argument(
        "--mesh-level",
        choices=sorted(MESH_PRESETS.keys()),
        default="coarse",
        help="Preset mesh density: coarse (~40k), medium (~111k), fine (~288k)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .su2 mesh path (default: meshes/naca0012_<level>.su2)",
    )
    parser.add_argument("--n-surf", type=int, default=None, help="Override panels per airfoil surface")
    parser.add_argument("--n-wake", type=int, default=None, help="Override wake streamwise cells")
    parser.add_argument("--n-normal", type=int, default=None, help="Override wall-normal layers")
    parser.add_argument("--r-far", type=float, default=None, help="Override farfield radius (chords)")
    args = parser.parse_args()

    cfg = dict(MESH_PRESETS[args.mesh_level])
    if args.n_surf is not None:
        cfg["n_surf"] = args.n_surf
    if args.n_wake is not None:
        cfg["n_wake"] = args.n_wake
    if args.n_normal is not None:
        cfg["n_normal"] = args.n_normal
    if args.r_far is not None:
        cfg["r_far"] = args.r_far
        cfg["x_out"] = args.r_far

    out_path = args.output or f"meshes/naca0012_{args.mesh_level}.su2"

    t0 = time.perf_counter()
    X, Y, i_te1, i_le, i_te2 = build_c_grid(**cfg)
    stats = assemble_and_write_su2(X, Y, i_te1, i_te2, out_path)
    elapsed = time.perf_counter() - t0

    size_mb = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(f"Generated NACA 0012 C-grid ({args.mesh_level}) -> {out_path}")
    print(f"  NELEM          : {stats['nelem']:,} quads (0 inverted)")
    print(f"  NPOIN          : {stats['npoin']:,} nodes")
    print(f"  Airfoil faces  : {stats['n_airfoil_edges']:,} | Farfield faces: {stats['n_farfield_edges']:,}")
    print(f"  Min cell area  : {stats['min_area']:.3e}")
    print(f"  Interior angles: [{stats['min_angle_deg']:.2f}, {stats['max_angle_deg']:.2f}] deg")
    print(f"  File size      : {size_mb:.2f} MiB | Generation time: {elapsed:.2f} s")


if __name__ == "__main__":
    main()
