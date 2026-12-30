#!/bin/bash
#SBATCH --job-name=naca0012_base
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --mem=180G
#SBATCH --exclude=cbhm[0001-0320]
#SBATCH --time=00:15:00
#SBATCH --output=results/baseline_%j.out

set -euo pipefail

if [ -z "${BASE_DIR:-}" ]; then
    if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/case_setup" ]; then
        BASE_DIR="$SLURM_SUBMIT_DIR"
    elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/../case_setup" ]; then
        BASE_DIR="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
    else
        BASE_DIR="/home/nsmapplication/samirs/IIT_KGP/case-studies/01-openfoam-naca0012-transonic"
    fi
fi

mkdir -p "$BASE_DIR/results/visualizations"

set +u
unset PYTHONPATH
. /home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh
spack load openfoam
. /home/apps/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
set -u

export LC_ALL=C LANG=C
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID:-$$}"
export FI_PROVIDER="verbs;ofi_rxm"
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm

NP="${SLURM_NTASKS:-48}"
WORKDIR="$BASE_DIR/.work_baseline_${SLURM_JOB_ID:-$$}"
PVBATCH="/home/apps/ParaView-6.2.0-RC2-MPI-Linux-Python3.12-x86_64/bin/pvbatch"
PYTHON_BIN="/usr/bin/python3"

cleanup() {
    rm -rf "$WORKDIR" "$MPLCONFIGDIR"
}
trap cleanup EXIT

rm -rf "$WORKDIR"
cp -r "$BASE_DIR/case_setup" "$WORKDIR"
cd "$WORKDIR"
cp -r 0.orig 0

echo "=== Building 320k extruded hexahedral mesh on $(hostname) ==="
blockMesh > log.blockMesh 2>&1
transformPoints -scale '(1 0 1)' > log.transformPoints 2>&1
extrudeMesh > log.extrudeMesh 2>&1
sed -i 's/type            empty;/type            symmetryPlane;/g' constant/polyMesh/boundary
sed -i 's/inGroups        1(empty);/inGroups        1(symmetryPlane);/g' constant/polyMesh/boundary
checkMesh > log.checkMesh 2>&1
grep -E "cells:|Mesh OK|Max aspect ratio|Max skewness|non-orthogonality" log.checkMesh

echo "=== Decomposing mesh across $NP MPI ranks (scotch) ==="
foamDictionary system/decomposeParDict -entry numberOfSubdomains -set "$NP"
foamDictionary system/decomposeParDict -entry method -set scotch
decomposePar -force > log.decomposePar 2>&1

echo "=== Running rhoSimpleFoam -parallel ($NP ranks, M_inf=0.75, AoA=4.0 deg) ==="
T_START=$($PYTHON_BIN -c "import time; print(time.time())")
mpirun -np "$NP" rhoSimpleFoam -parallel > log.rhoSimpleFoam 2>&1
T_END=$($PYTHON_BIN -c "import time; print(time.time())")
WALL_SEC=$($PYTHON_BIN -c "print(f'{($T_END) - ($T_START):.3f}')")
echo "Solver wall elapsed: ${WALL_SEC} s"

echo "=== Reconstructing latest time step and extracting CSV metrics ==="
reconstructPar -latestTime > log.reconstructPar 2>&1
touch case.foam

cp log.checkMesh "$BASE_DIR/results/baseline_checkMesh.log"
cp log.decomposePar "$BASE_DIR/results/baseline_decomposePar.log"
cp log.rhoSimpleFoam "$BASE_DIR/results/baseline_rhoSimpleFoam.log"

$PYTHON_BIN - "$WORKDIR" "$BASE_DIR" "$WALL_SEC" << 'PYEOF'
import csv
import json
import re
import sys
from pathlib import Path

workdir = Path(sys.argv[1])
base_dir = Path(sys.argv[2])
wall_sec = float(sys.argv[3])
sys.path.insert(0, str(base_dir / "scripts"))

from parse_openfoam_logs import (
    parse_force_coeffs,
    parse_raw_surface_cp,
    parse_solver_log,
    write_residuals_csv,
)

solver_info = parse_solver_log(workdir / "log.rhoSimpleFoam")
write_residuals_csv(solver_info["history"], base_dir / "results" / "residuals.csv")

# Parse forceCoeffs
fc_files = sorted((workdir / "postProcessing" / "forceCoeffs").glob("*/coefficient.dat"))
if not fc_files:
    raise FileNotFoundError("Missing postProcessing/forceCoeffs/*/coefficient.dat")
fc_rows = parse_force_coeffs(fc_files[-1])
fc_out = base_dir / "results" / "force_history.csv"
fc_keys = list(fc_rows[0].keys())
with fc_out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fc_keys)
    w.writeheader()
    w.writerows(fc_rows)

# Parse surface pressure Cp(x/c)
raw_files = sorted((workdir / "postProcessing" / "aerofoilSurface").glob("*/p_aerofoilWall.raw"))
if not raw_files:
    raise FileNotFoundError("Missing postProcessing/aerofoilSurface/*/p_aerofoilWall.raw")
upper, lower = parse_raw_surface_cp(raw_files[-1])
cp_out = base_dir / "results" / "surface_cp.csv"
with cp_out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["surface", "x", "z", "cp"])
    for x, z, cp in upper:
        w.writerow(["upper", f"{x:.8f}", f"{z:.8f}", f"{cp:.8f}"])
    for x, z, cp in lower:
        w.writerow(["lower", f"{x:.8f}", f"{z:.8f}", f"{cp:.8f}"])

# Parse Ma and p extrema from reconstructed log or latest time directory
log_text = (workdir / "log.rhoSimpleFoam").read_text(errors="ignore")
ma_matches = re.findall(r"Ma\s*:\s*min\s*=\s*([-+0-9.eE]+)\s*,\s*max\s*=\s*([-+0-9.eE]+)", log_text)
p_matches = re.findall(r"bounding\s+p|p\s*:\s*min\s*=\s*([-+0-9.eE]+),\s*max\s*=\s*([-+0-9.eE]+)", log_text)
# Fallback directly from solverInfo or field file if regex misses
latest_dirs = [d for d in workdir.iterdir() if d.is_dir() and d.name.isdigit() and int(d.name) > 0]
latest_dir = max(latest_dirs, key=lambda d: int(d.name))

def read_internal_scalar_range(fpath: Path):
    if not fpath.exists():
        return None, None
    txt = fpath.read_text(errors="ignore")
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\n(\d+)\s*\(\s*(.*?)\s*\)\s*;", txt, re.S)
    if not m:
        return None, None
    vals = [float(v) for v in m.group(2).split()]
    return min(vals), max(vals)

ma_min, ma_max = read_internal_scalar_range(latest_dir / "Ma")
p_min, p_max = read_internal_scalar_range(latest_dir / "p")
t_min, t_max = read_internal_scalar_range(latest_dir / "T")

last_fc = fc_rows[-1]
last_res = solver_info["history"][-1]
cd = last_fc["Cd"]
cl = last_fc["Cl"]
summary = {
    "cells": solver_info["n_cells"],
    "iters": solver_info["n_iters"],
    "latest_time_dir": latest_dir.name,
    "exec_time_s": solver_info["exec_time_s"],
    "clock_time_s": solver_info["clock_time_s"],
    "wall_time_s": wall_sec,
    "Cd": cd,
    "Cl": cl,
    "L_over_D": cl / cd if abs(cd) > 1e-12 else 0.0,
    "CmPitch": last_fc["CmPitch"],
    "Ma_min": ma_min,
    "Ma_max": ma_max,
    "p_min_Pa": p_min,
    "p_max_Pa": p_max,
    "T_min_K": t_min,
    "T_max_K": t_max,
    "yplus": solver_info["yplus"],
    "final_residuals": {k: last_res.get(k) for k in ["Ux_init", "Uz_init", "e_init", "p_init", "k_init", "omega_init"]},
}
(base_dir / "results" / "baseline_summary.json").write_text(json.dumps(summary, indent=2))
print("Baseline summary:", json.dumps(summary, indent=2))
PYEOF

echo "=== Rendering ParaView 2D Mach & Pressure Contour Visualization ==="
env -u LD_LIBRARY_PATH -u PYTHONPATH "$PVBATCH" --mesa --backend llvmpipe --force-offscreen-rendering --disable-xdisplay-test \
    "$BASE_DIR/scripts/pv_render_naca0012.py" \
    "$WORKDIR" \
    "$BASE_DIR/results/visualizations/naca0012_mach_pressure_contours.png" \
    4.0 0.75

echo "=== Baseline workflow completed successfully ==="
