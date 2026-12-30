#!/bin/bash
#===============================================================================
# strong_scaling_su2.sbatch
# Multi-node MPI strong scaling benchmark for SU2 v8.2.0 ("Harrier") on rudra20pf-hpc
#
# Benchmarks 4, 8, 16, 24, 48, 96, 192 MPI ranks across 1..4 cbcn nodes
# on the fine NACA 0012 mesh (~288k quad cells, ~289k nodes).
#
# Usage:
#   sbatch slurm/strong_scaling_su2.sbatch
#   sbatch --export=ALL,BENCH_ITERS=300 slurm/strong_scaling_su2.sbatch
#===============================================================================

#SBATCH --job-name=su2_scaling
#SBATCH --partition=debug
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --exclude=cbhm[0001-0320]
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

#-------------------------------------------------------------------------------
# Configuration
#-------------------------------------------------------------------------------
BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
MESH_LEVEL="${MESH_LEVEL:-fine}"
BENCH_ITERS="${BENCH_ITERS:-200}"
RANKS_LIST="${RANKS_LIST:-4 8 16 24 48 96 192}"
SU2_CFG="${SU2_CFG:-${BASE_DIR}/configs/naca0012_transonic_euler.cfg}"
OUT_CSV="${OUT_CSV:-${BASE_DIR}/results/scaling/su2_strong_scaling.csv}"
SPACK_SETUP="${SPACK_SETUP:-/home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh}"
SU2_SPEC="${SU2_SPEC:-su2@8.2.0}"

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/meshes" "$(dirname "${OUT_CSV}")"
SCRATCH_RUN="${BASE_DIR}/results/scaling/_tmp_scaling_${SLURM_JOB_ID:-local}"
mkdir -p "${SCRATCH_RUN}"
trap 'rm -rf "${SCRATCH_RUN}"' EXIT

cd "${BASE_DIR}"

#-------------------------------------------------------------------------------
# Load Spack & SU2 v8.2.0
#-------------------------------------------------------------------------------
set +u
source "${SPACK_SETUP}"
if ! spack load "${SU2_SPEC}" 2>/dev/null; then
    spack load su2
fi
set -u

export OMP_NUM_THREADS=1
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm
export I_MPI_EXTRA_FILESYSTEM=on
export I_MPI_EXTRA_FILESYSTEM_FORCE=lustre

#-------------------------------------------------------------------------------
# Ensure Fine Mesh Exists
#-------------------------------------------------------------------------------
MESH_FILE="${BASE_DIR}/meshes/naca0012_${MESH_LEVEL}.su2"
if [ ! -f "${MESH_FILE}" ]; then
    echo "Generating ${MESH_LEVEL} mesh: ${MESH_FILE}..."
    python3 "${BASE_DIR}/scripts/generate_naca0012_su2_mesh.py" \
        --mesh-level "${MESH_LEVEL}" --output "${MESH_FILE}"
fi

MESH_CELLS=$(awk '/^NELEM=/{print $2; exit}' "${MESH_FILE}")
MESH_NODES=$(awk '/^NPOIN=/{print $2; exit}' "${MESH_FILE}")

echo "============================================================"
echo "SU2 Strong Scaling Benchmark"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Allocated Nodes: ${SLURM_JOB_NODELIST:-localhost} (${SLURM_JOB_NUM_NODES:-4} nodes)"
echo "Mesh           : ${MESH_FILE} (${MESH_CELLS} cells, ${MESH_NODES} nodes)"
echo "Fixed Iters    : ${BENCH_ITERS}"
echo "Rank Sweep     : ${RANKS_LIST}"
echo "Output CSV     : ${OUT_CSV}"
echo "Start Time     : $(date)"
echo "============================================================"

echo "ranks,nodes,ppn,mesh_cells,mesh_nodes,iterations,wall_time_s,solver_time_s,iter_per_sec,cells_iter_per_sec,speedup_vs_base,efficiency_pct,solver_speedup,solver_efficiency_pct,final_rms_rho,cl,cd" > "${OUT_CSV}"

BASE_WALL=""
BASE_SOLVER=""
BASE_RANKS=""

for RANKS in ${RANKS_LIST}; do
    if [ "${RANKS}" -le 48 ]; then
        NNODES=1
        PPN="${RANKS}"
    else
        PPN=48
        NNODES=$(( (RANKS + PPN - 1) / PPN ))
    fi

    if [ "${NNODES}" -gt "${SLURM_JOB_NUM_NODES:-4}" ]; then
        echo "WARNING: Skipping RANKS=${RANKS} (requires ${NNODES} nodes > allocated ${SLURM_JOB_NUM_NODES})"
        continue
    fi

    RDIR="${SCRATCH_RUN}/np_${RANKS}"
    mkdir -p "${RDIR}"
    CFG_RUN="${RDIR}/scaling.cfg"
    cp "${SU2_CFG}" "${CFG_RUN}"

    sed -i "s|^MESH_FILENAME=.*|MESH_FILENAME= ${MESH_FILE}|" "${CFG_RUN}"
    sed -i "s|^ITER=.*|ITER= ${BENCH_ITERS}|" "${CFG_RUN}"
    sed -i "s|^CONV_RESIDUAL_MINVAL=.*|CONV_RESIDUAL_MINVAL= -30|" "${CFG_RUN}"
    sed -i "s|^CONV_CAUCHY_EPS=.*|CONV_CAUCHY_EPS= 1E-15|" "${CFG_RUN}"
    sed -i "s|^OUTPUT_FILES=.*|OUTPUT_FILES= ( SURFACE_CSV )|" "${CFG_RUN}"
    sed -i "s|^OUTPUT_WRT_FREQ=.*|OUTPUT_WRT_FREQ= 10000|" "${CFG_RUN}"
    sed -i "s|^HISTORY_OUTPUT=.*|HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF, LINSOL )|" "${CFG_RUN}"
    if ! grep -q "^WRT_PERFORMANCE=" "${CFG_RUN}"; then
        echo "WRT_PERFORMANCE= YES" >> "${CFG_RUN}"
    fi

    cd "${RDIR}"
    ACTUAL_NODES=$(mpirun -np "${RANKS}" -ppn "${PPN}" hostname | sort -u | wc -l)

    echo "[Scaling] Running np=${RANKS} (nodes=${ACTUAL_NODES}, ppn=${PPN})..."
    T0=$(date +%s.%N)
    mpirun -np "${RANKS}" -ppn "${PPN}" SU2_CFD "${CFG_RUN}" > "${RDIR}/su2.log" 2>&1
    T1=$(date +%s.%N)

    WALL_S=$(python3 -c "print(f'{${T1} - ${T0}:.4f}')")

    METRICS=$(python3 -c "
import csv, re
wall = float('${WALL_S}')
ranks = int('${RANKS}')
cells = int('${MESH_CELLS}')
iters = int('${BENCH_ITERS}')
with open('history.csv') as f:
    rows = list(csv.DictReader(f))
last = {k.strip().strip('\"'): float(v) for k, v in rows[-1].items()}
solver_t = wall
with open('su2.log') as lf:
    ltxt = lf.read()
m = re.search(r'Compute Time \(s\):\s*([\d.eE+-]+)', ltxt)
if m:
    solver_t = float(m.group(1))
ips = iters / solver_t
cips = (cells * iters) / solver_t
print(f'{solver_t:.4f},{ips:.4f},{cips:.1f},{last[\"rms[Rho]\"]:.4f},{last[\"CL\"]:.6f},{last[\"CD\"]:.6f}')
")
    SOLVER_S=$(echo "${METRICS}" | cut -d, -f1)
    IPS=$(echo "${METRICS}" | cut -d, -f2)
    CIPS=$(echo "${METRICS}" | cut -d, -f3)
    RMS_RHO=$(echo "${METRICS}" | cut -d, -f4)
    CL=$(echo "${METRICS}" | cut -d, -f5)
    CD=$(echo "${METRICS}" | cut -d, -f6)

    if [ -z "${BASE_WALL}" ]; then
        BASE_WALL="${WALL_S}"
        BASE_SOLVER="${SOLVER_S}"
        BASE_RANKS="${RANKS}"
    fi

    SPEEDUP=$(python3 -c "print(f'{float(${BASE_WALL}) / float(${WALL_S}):.4f}')")
    EFF=$(python3 -c "
sp = float('${SPEEDUP}')
ideal = float('${RANKS}') / float('${BASE_RANKS}')
print(f'{100.0 * sp / ideal:.2f}')
")
    SOLVER_SPEEDUP=$(python3 -c "print(f'{float(${BASE_SOLVER}) / float(${SOLVER_S}):.4f}')")
    SOLVER_EFF=$(python3 -c "
sp = float('${SOLVER_SPEEDUP}')
ideal = float('${RANKS}') / float('${BASE_RANKS}')
print(f'{100.0 * sp / ideal:.2f}')
")

    echo "  -> np=${RANKS}: wall=${WALL_S}s | solver=${SOLVER_S}s | iter/s=${IPS} | wall_speedup=${SPEEDUP}x (${EFF}%) | solver_speedup=${SOLVER_SPEEDUP}x (${SOLVER_EFF}%) | CL=${CL}"
    echo "${RANKS},${ACTUAL_NODES},${PPN},${MESH_CELLS},${MESH_NODES},${BENCH_ITERS},${WALL_S},${SOLVER_S},${IPS},${CIPS},${SPEEDUP},${EFF},${SOLVER_SPEEDUP},${SOLVER_EFF},${RMS_RHO},${CL},${CD}" >> "${OUT_CSV}"

    cd "${BASE_DIR}"
done

echo "============================================================"
echo "Strong Scaling Completed at $(date)"
cat "${OUT_CSV}"
echo "============================================================"
