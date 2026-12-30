#!/bin/bash
#SBATCH --job-name=naca0012_aoa
#SBATCH --partition=debug
#SBATCH --array=0-4%2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --mem=180G
#SBATCH --exclude=cbhm[0001-0320]
#SBATCH --time=00:12:00
#SBATCH --output=results/aoa/%x_%A_%a.out

# Note: On clusters with debug QOS MaxSubmitPU=4, submit as:
#   sbatch --array=0-3%2 slurm/aoa_sweep_array.sbatch
#   sbatch --array=4     slurm/aoa_sweep_array.sbatch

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

mkdir -p "$BASE_DIR/results/aoa"

set +u
unset PYTHONPATH
. /home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh
spack load openfoam
. /home/apps/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
set -u

export LC_ALL=C LANG=C
export OMP_NUM_THREADS=1
export FI_PROVIDER="verbs;ofi_rxm"
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm

AOAS=(0 2 4 6 8)
IDX="${SLURM_ARRAY_TASK_ID:-0}"
AOA="${AOAS[$IDX]}"
NP="${SLURM_NTASKS:-48}"
WORKDIR="$BASE_DIR/.work_aoa_${AOA}_${SLURM_JOB_ID:-$$}"
PYTHON_BIN="/usr/bin/python3"
AOA_ITERS=600

cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

read -r UX UZ LX LZ DX DZ < <($PYTHON_BIN - "$AOA" << 'PYEOF'
import math, sys
a = math.radians(float(sys.argv[1]))
ux = 260.0 * math.cos(a)
uz = 260.0 * math.sin(a)
lx = -math.sin(a)
lz = math.cos(a)
dx = math.cos(a)
dz = math.sin(a)
print(f"{ux:.6f} {uz:.6f} {lx:.6f} {lz:.6f} {dx:.6f} {dz:.6f}")
PYEOF
)

rm -rf "$WORKDIR"
cp -r "$BASE_DIR/case_setup" "$WORKDIR"
cd "$WORKDIR"
cp -r 0.orig 0

foamDictionary 0/U -entry Uinlet -set "( $UX 0 $UZ )"
foamDictionary 0/U -entry internalField -set "uniform ( $UX 0 $UZ )"
foamDictionary 0/U -entry boundaryField/freestream/freestreamValue -set "uniform ( $UX 0 $UZ )"
foamDictionary 0/U -entry boundaryField/freestream/value -set "uniform ( $UX 0 $UZ )"
foamDictionary system/controlDict -entry endTime -set "$AOA_ITERS"
foamDictionary system/controlDict -entry writeInterval -set "$AOA_ITERS"
foamDictionary system/controlDict -entry functions/forceCoeffs/writeInterval -set 1
foamDictionary system/controlDict -entry functions/forceCoeffs/liftDir -set "( $LX 0 $LZ )"
foamDictionary system/controlDict -entry functions/forceCoeffs/dragDir -set "( $DX 0 $DZ )"
foamDictionary system/decomposeParDict -entry numberOfSubdomains -set "$NP"
foamDictionary system/decomposeParDict -entry method -set scotch

echo "=== Running AoA = ${AOA} deg | U = ($UX, 0, $UZ) ==="
blockMesh > log.blockMesh 2>&1
transformPoints -scale '(1 0 1)' > log.transformPoints 2>&1
extrudeMesh > log.extrudeMesh 2>&1
sed -i 's/type            empty;/type            symmetryPlane;/g' constant/polyMesh/boundary
sed -i 's/inGroups        1(empty);/inGroups        1(symmetryPlane);/g' constant/polyMesh/boundary

decomposePar -force > log.decomposePar 2>&1
mpirun -np "$NP" rhoSimpleFoam -parallel > log.rhoSimpleFoam 2>&1
reconstructPar -latestTime > log.reconstructPar 2>&1

cp log.rhoSimpleFoam "$BASE_DIR/results/aoa/log_aoa_${AOA}.txt"

SINGLE_CSV="$BASE_DIR/results/aoa/polar_aoa_${AOA}.csv"
$PYTHON_BIN - "$WORKDIR" "$AOA" "$SINGLE_CSV" "$BASE_DIR/scripts" << 'PYEOF'
import csv
import re
import sys
from pathlib import Path

workdir = Path(sys.argv[1])
aoa = float(sys.argv[2])
out_csv = Path(sys.argv[3])
sys.path.insert(0, sys.argv[4])

from parse_openfoam_logs import parse_force_coeffs, parse_solver_log

info = parse_solver_log(workdir / "log.rhoSimpleFoam")
fc_files = sorted((workdir / "postProcessing" / "forceCoeffs").glob("*/coefficient.dat"))
last_fc = parse_force_coeffs(fc_files[-1])[-1]

latest_dirs = [d for d in workdir.iterdir() if d.is_dir() and d.name.isdigit() and int(d.name) > 0]
latest_dir = max(latest_dirs, key=lambda d: int(d.name))
ma_txt = (latest_dir / "Ma").read_text(errors="ignore")
m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\n(\d+)\s*\(\s*(.*?)\s*\)\s*;", ma_txt, re.S)
ma_max = max(float(v) for v in m.group(2).split()) if m else 0.0

cl = last_fc["Cl"]
cd = last_fc["Cd"]
row = {
    "aoa_deg": f"{aoa:.1f}",
    "Cl": f"{cl:.6f}",
    "Cd": f"{cd:.6f}",
    "L_over_D": f"{(cl / cd if abs(cd) > 1e-12 else 0.0):.4f}",
    "CmPitch": f"{last_fc['CmPitch']:.6f}",
    "Ma_max": f"{ma_max:.4f}",
    "yplus_avg": f"{info['yplus'].get('avg', 0.0):.2f}",
    "iters": info["n_iters"],
    "exec_time_s": f"{info['exec_time_s']:.3f}",
}

with out_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row.keys()))
    w.writeheader()
    w.writerow(row)
print("AoA result:", row)
PYEOF

# Merge all available per-angle CSVs safely into results/aoa_polar.csv
(
    flock -x 200
    $PYTHON_BIN - "$BASE_DIR/results/aoa" "$BASE_DIR/results/aoa_polar.csv" << 'PYEOF'
import csv
import sys
from pathlib import Path

aoa_dir = Path(sys.argv[1])
merged_out = Path(sys.argv[2])
rows = []
fields = None
for p in sorted(aoa_dir.glob("polar_aoa_*.csv")):
    with p.open() as f:
        r = csv.DictReader(f)
        if fields is None:
            fields = r.fieldnames
        rows.extend(list(r))
rows.sort(key=lambda x: float(x["aoa_deg"]))
if fields and rows:
    with merged_out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
PYEOF
) 200>"$BASE_DIR/results/aoa/.merge.lock"

echo "=== AoA = ${AOA} deg completed ==="
