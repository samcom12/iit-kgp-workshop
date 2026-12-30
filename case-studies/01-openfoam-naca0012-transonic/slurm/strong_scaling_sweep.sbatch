#!/bin/bash
#SBATCH --job-name=naca0012_scale
#SBATCH --partition=debug
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=48
#SBATCH --mem=180G
#SBATCH --exclude=cbhm[0001-0320]
#SBATCH --time=00:25:00
#SBATCH --output=results/scaling/%x_%j.out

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

mkdir -p "$BASE_DIR/results/scaling"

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

WORKDIR="$BASE_DIR/.work_scaling_${SLURM_JOB_ID:-$$}"
PYTHON_BIN="/usr/bin/python3"
OUT_CSV="$BASE_DIR/results/scaling/openfoam_strong_scaling.csv"
BENCH_ITERS=400

cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

mapfile -t NODELIST < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
echo "Allocated nodes (${#NODELIST[@]}): ${NODELIST[*]}"

rm -rf "$WORKDIR"
cp -r "$BASE_DIR/case_setup" "$WORKDIR"
cd "$WORKDIR"
cp -r 0.orig 0

# Disable mid-run disk writes so scaling measures pure solver computation + MPI communication
foamDictionary system/controlDict -entry endTime -set "$BENCH_ITERS"
foamDictionary system/controlDict -entry writeInterval -set 1000
foamDictionary system/controlDict -entry functions/forceCoeffs/writeInterval -set "$BENCH_ITERS"
foamDictionary system/decomposeParDict -entry method -set scotch

echo "=== Building 320k mesh once ==="
blockMesh > log.blockMesh 2>&1
transformPoints -scale '(1 0 1)' > log.transformPoints 2>&1
extrudeMesh > log.extrudeMesh 2>&1
sed -i 's/type            empty;/type            symmetryPlane;/g' constant/polyMesh/boundary
sed -i 's/inGroups        1(empty);/inGroups        1(symmetryPlane);/g' constant/polyMesh/boundary
checkMesh > log.checkMesh 2>&1
grep -E "cells:|Mesh OK" log.checkMesh

CORE_LIST=(4 8 16 24 48 96 192)
RAW_TMP="$WORKDIR/scaling_raw.csv"
echo "cores,nodes,cells,iters,exec_time_s,clock_time_s,wall_time_s" > "$RAW_TMP"

for NP in "${CORE_LIST[@]}"; do
    if [ "$NP" -le 48 ]; then
        NN=1
        PPN="$NP"
        HOSTS="${NODELIST[0]}"
    elif [ "$NP" -eq 96 ]; then
        NN=2
        PPN=48
        HOSTS="${NODELIST[0]},${NODELIST[1]}"
    else
        NN=$(( (NP + 47) / 48 ))
        PPN=48
        HOSTS="$(IFS=,; echo "${NODELIST[*]:0:$NN}")"
    fi

    if [ "$NN" -gt "${#NODELIST[@]}" ]; then
        echo "Skipping NP=$NP (requires $NN nodes, allocated ${#NODELIST[@]})"
        continue
    fi

    echo "=== Strong scaling run: NP=$NP on $NN node(s) ($HOSTS, ppn=$PPN) ==="
    rm -rf processor*
    foamDictionary system/decomposeParDict -entry numberOfSubdomains -set "$NP" > /dev/null
    decomposePar -force > "log.decompose_np${NP}" 2>&1

    LOG_FILE="$BASE_DIR/results/scaling/log_np${NP}.txt"
    T0=$($PYTHON_BIN -c "import time; print(time.time())")
    mpirun -hosts "$HOSTS" -np "$NP" -ppn "$PPN" rhoSimpleFoam -parallel > "$LOG_FILE" 2>&1
    T1=$($PYTHON_BIN -c "import time; print(time.time())")
    WALL_S=$($PYTHON_BIN -c "print(f'{($T1) - ($T0):.4f}')")

    $PYTHON_BIN - "$LOG_FILE" "$NP" "$NN" "$WALL_S" "$BASE_DIR/scripts" >> "$RAW_TMP" << 'PYEOF'
import sys
from pathlib import Path

log_file = Path(sys.argv[1])
np_val = int(sys.argv[2])
nn_val = int(sys.argv[3])
wall_s = float(sys.argv[4])
sys.path.insert(0, sys.argv[5])

from parse_openfoam_logs import parse_solver_log

info = parse_solver_log(log_file)
print(f"{np_val},{nn_val},{info['n_cells']},{info['n_iters']},{info['exec_time_s']:.3f},{info['clock_time_s']:.1f},{wall_s:.4f}")
PYEOF
    rm -rf processor*
done

$PYTHON_BIN - "$RAW_TMP" "$OUT_CSV" << 'PYEOF'
import csv
import sys
from pathlib import Path

rows = list(csv.DictReader(Path(sys.argv[1]).open()))
if not rows:
    raise RuntimeError("No scaling rows collected")

base_cores = int(rows[0]["cores"])
base_exec = float(rows[0]["exec_time_s"])

fields = [
    "cores", "nodes", "cells", "iters", "exec_time_s", "clock_time_s",
    "wall_time_s", "cells_per_rank", "cells_per_sec", "speedup_vs_base", "efficiency_pct"
]
with Path(sys.argv[2]).open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for r in rows:
        c = int(r["cores"])
        cells = int(r["cells"])
        iters = int(r["iters"])
        ex = float(r["exec_time_s"])
        sp = base_exec / ex if ex > 0 else 0.0
        eff = 100.0 * sp / (c / base_cores) if c > 0 else 0.0
        cps = (cells * iters) / ex if ex > 0 else 0.0
        w.writerow({
            "cores": c,
            "nodes": r["nodes"],
            "cells": cells,
            "iters": iters,
            "exec_time_s": f"{ex:.3f}",
            "clock_time_s": r["clock_time_s"],
            "wall_time_s": r["wall_time_s"],
            "cells_per_rank": f"{cells / c:.1f}",
            "cells_per_sec": f"{cps:.1f}",
            "speedup_vs_base": f"{sp:.3f}",
            "efficiency_pct": f"{eff:.2f}",
        })

print(Path(sys.argv[2]).read_text())
PYEOF

echo "=== Strong scaling sweep saved to $OUT_CSV ==="
