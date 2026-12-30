#!/usr/bin/env python3
"""
Verify numerical equivalence across AeroEuler2D optimization versions (v0..v3).
Reads binary snapshots generated with --snapshot and computes cell-by-cell
L1, L2, and L_inf differences across all fluid cells for (rho, u, v, p).
"""
import argparse
import struct
import sys
import numpy as np


def load_snapshot(path):
    with open(path, "rb") as f:
        nx, ny, step_i, step_j = struct.unpack("4i", f.read(16))
        t_curr, dx, dy = struct.unpack("3d", f.read(24))
        n = nx * ny
        data = np.fromfile(f, dtype=np.float64, count=4 * n)
        if data.size != 4 * n:
            raise RuntimeError(f"Truncated snapshot {path}: got {data.size}, expected {4*n}")
    rho = data[0 * n : 1 * n].reshape(ny, nx)
    u   = data[1 * n : 2 * n].reshape(ny, nx)
    v   = data[2 * n : 3 * n].reshape(ny, nx)
    p   = data[3 * n : 4 * n].reshape(ny, nx)
    fluid = np.ones((ny, nx), dtype=bool)
    fluid[:step_j, step_i:] = False
    return {
        "nx": nx, "ny": ny, "step_i": step_i, "step_j": step_j,
        "t": t_curr, "dx": dx, "dy": dy,
        "rho": rho, "u": u, "v": v, "p": p, "fluid": fluid,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="Reference snapshot (v0_baseline)")
    ap.add_argument("--test", nargs="+", required=True, help="Test snapshots (v1, v2, v3)")
    ap.add_argument("--tol", type=float, default=1e-10, help="Max allowed L1/L2 error")
    args = ap.parse_args()

    ref = load_snapshot(args.ref)
    mask = ref["fluid"]
    n_fluid = int(np.sum(mask))

    print(f"Reference: {args.ref} ({ref['nx']}x{ref['ny']}, {n_fluid} fluid cells, t={ref['t']:.8f})")
    all_ok = True

    for path in args.test:
        tst = load_snapshot(path)
        assert tst["nx"] == ref["nx"] and tst["ny"] == ref["ny"], "Grid mismatch"
        dt = abs(tst["t"] - ref["t"])
        print(f"\nComparing {path} (dt={dt:.3e}):")
        for var in ("rho", "u", "v", "p"):
            diff = np.abs(tst[var][mask] - ref[var][mask])
            l1 = float(np.mean(diff))
            l2 = float(np.sqrt(np.mean(diff * diff)))
            linf = float(np.max(diff))
            status = "PASS" if (l1 < args.tol and l2 < args.tol) else "FAIL"
            if status != "PASS":
                all_ok = False
            print(f"  {var:4s}: L1={l1:.3e}  L2={l2:.3e}  Linf={linf:.3e}  [{status}]")

    if not all_ok:
        print("\nERROR: Numerical equivalence check FAILED!")
        sys.exit(1)
    print(f"\nALL VERSIONS EQUIVALENT within tol={args.tol:.1e}!")


if __name__ == "__main__":
    main()
