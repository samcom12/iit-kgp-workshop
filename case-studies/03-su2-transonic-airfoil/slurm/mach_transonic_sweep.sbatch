#!/bin/bash
#===============================================================================
# mach_transonic_sweep.sbatch
# Freestream Mach sweep across subsonic -> transonic shock -> near-sonic regime
# M_inf in {0.50, 0.65, 0.72, 0.76, 0.80, 0.82, 0.85, 0.90, 0.95} at AoA=1.25 deg
#
# Captures the transonic drag-divergence rise (wave drag) and shock migration
# on NACA 0012 using SU2 v8.2.0 ("Harrier") on 1 cbcn node (48 MPI ranks).
#
# Usage:
#   sbatch slurm/mach_transonic_sweep.sbatch
#===============================================================================

#SBATCH --job-name=su2_mach_sweep
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --exclude=cbhm[0001-0320]
#SBATCH --time=00:35:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

#-------------------------------------------------------------------------------
# Configuration
#-------------------------------------------------------------------------------
BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
MESH_LEVEL="${MESH_LEVEL:-coarse}"
AOA_DEG="${AOA_DEG:-1.25}"
MACH_LIST="${MACH_LIST:-0.50 0.65 0.72 0.76 0.80 0.82 0.85 0.90 0.95}"
MAX_ITERS="${MAX_ITERS:-2500}"
SU2_CFG="${SU2_CFG:-${BASE_DIR}/configs/naca0012_transonic_euler.cfg}"
OUT_CSV="${OUT_CSV:-${BASE_DIR}/results/mach_sweep.csv}"
FIELDS_DIR="${FIELDS_DIR:-${BASE_DIR}/results/mach_sweep_cases}"
SPACK_SETUP="${SPACK_SETUP:-/home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh}"
SU2_SPEC="${SU2_SPEC:-su2@8.2.0}"

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/meshes" "$(dirname "${OUT_CSV}")" "${FIELDS_DIR}"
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

MESH_FILE="${BASE_DIR}/meshes/naca0012_${MESH_LEVEL}.su2"
if [ ! -f "${MESH_FILE}" ]; then
    python3 "${BASE_DIR}/scripts/generate_naca0012_su2_mesh.py" \
        --mesh-level "${MESH_LEVEL}" --output "${MESH_FILE}"
fi

echo "============================================================"
echo "SU2 Mach Transonic Drag-Divergence Sweep"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Node           : $(hostname)"
echo "Ranks          : ${SLURM_NTASKS:-48}"
echo "Mesh           : ${MESH_FILE} (${MESH_LEVEL})"
echo "AoA            : ${AOA_DEG} deg"
echo "Mach Values    : ${MACH_LIST}"
echo "Output CSV     : ${OUT_CSV}"
echo "Start Time     : $(date)"
echo "============================================================"

echo "mach,aoa_deg,iterations,converged,wall_time_s,final_rms_rho,cl,cd,cmz,cl_cd,cp_min,max_mach_surf,shock_xc" > "${OUT_CSV}"

for MACH in ${MACH_LIST}; do
    M_TAG="M$(echo "${MACH}" | tr -d '.')"
    CDIR="${FIELDS_DIR}/${M_TAG}"
    mkdir -p "${CDIR}"
    CFG_RUN="${CDIR}/case.cfg"
    cp "${SU2_CFG}" "${CFG_RUN}"

    sed -i "s|^MESH_FILENAME=.*|MESH_FILENAME= ${MESH_FILE}|" "${CFG_RUN}"
    sed -i "s|^MACH_NUMBER=.*|MACH_NUMBER= ${MACH}|" "${CFG_RUN}"
    sed -i "s|^AOA=.*|AOA= ${AOA_DEG}|" "${CFG_RUN}"
    sed -i "s|^ITER=.*|ITER= ${MAX_ITERS}|" "${CFG_RUN}"
    # Write PARAVIEW VTU for key regimes (0.50, 0.80, 0.95) for visualization; CSV everywhere
    if [ "${MACH}" = "0.50" ] || [ "${MACH}" = "0.80" ] || [ "${MACH}" = "0.95" ]; then
        sed -i "s|^OUTPUT_FILES=.*|OUTPUT_FILES= ( PARAVIEW, SURFACE_CSV )|" "${CFG_RUN}"
    else
        sed -i "s|^OUTPUT_FILES=.*|OUTPUT_FILES= ( SURFACE_CSV )|" "${CFG_RUN}"
    fi
    sed -i "s|^OUTPUT_WRT_FREQ=.*|OUTPUT_WRT_FREQ= ${MAX_ITERS}|" "${CFG_RUN}"

    cd "${CDIR}"
    echo "[Mach Sweep] Running M_inf = ${MACH} (AoA = ${AOA_DEG} deg)..."
    T0=$(date +%s.%N)
    mpirun -np "${SLURM_NTASKS:-48}" SU2_CFD "${CFG_RUN}" > "${CDIR}/su2.log" 2>&1
    T1=$(date +%s.%N)
    WALL_S=$(python3 -c "print(f'{${T1} - ${T0}:.4f}')")

    ROW=$(python3 -c "
import csv, numpy as np
mach = float('${MACH}')
aoa  = float('${AOA_DEG}')
wall = float('${WALL_S}')
with open('history.csv') as f:
    hrows = list(csv.DictReader(f))
last = {k.strip().strip('\"'): float(v) for k, v in hrows[-1].items()}
iters = int(last.get('Inner_Iter', len(hrows)-1)) + 1
rms = last['rms[Rho]']
cl = last['CL']
cd = last['CD']
cmz = last['CMz']
cl_cd = cl / cd if abs(cd) > 1e-12 else 0.0
conv = 'Yes' if rms <= -9.5 else 'Cauchy'
with open('su2.log') as lf:
    ltxt = lf.read()
if 'All convergence criteria satisfied' in ltxt:
    conv = 'Yes'

with open('surface_flow.csv') as sf:
    srows = [{k.strip().strip('\"'): float(v) for k, v in r.items()} for r in csv.DictReader(sf)]
x = np.array([r['x'] for r in srows])
y = np.array([r['y'] for r in srows])
rho = np.array([r['Density'] for r in srows])
mx = np.array([r['Momentum_x'] for r in srows])
my = np.array([r['Momentum_y'] for r in srows])
E = np.array([r['Energy'] for r in srows])
gamma = 1.4
p = (gamma - 1.0) * (E - 0.5 * (mx**2 + my**2) / rho)
p_inf = 101325.0
q_inf = 0.5 * gamma * p_inf * (mach**2)
cp = (p - p_inf) / q_inf
mloc = np.sqrt(mx**2 + my**2) / (rho * np.sqrt(gamma * p / rho))

upper = y >= 0
iu = np.argsort(x[upper])
xu, cpu, mu = x[upper][iu], cp[upper][iu], mloc[upper][iu]
cp_min = float(np.min(cp))
max_m = float(np.max(mloc))
# Shock location: steepest positive Cp jump where local Mach crosses 1.0
shock_xc = -1.0
if np.max(mu) > 1.02:
    dcp = np.diff(cpu)
    dx = np.maximum(np.diff(xu), 1e-6)
    # restrict beyond nose stagnation (x > 0.15) where flow decelerates through M=1
    mask = (xu[:-1] > 0.15) & (mu[:-1] > 1.00)
    if np.any(mask):
        idx = np.argmax(np.where(mask, dcp / dx, -1e9))
        shock_xc = float(0.5 * (xu[idx] + xu[idx+1]))

print(f'{mach:.2f},{aoa:.2f},{iters},{conv},{wall:.4f},{rms:.4f},{cl:.6f},{cd:.6f},{cmz:.6f},{cl_cd:.4f},{cp_min:.4f},{max_m:.4f},{shock_xc:.4f}')
")
    echo "${ROW}" >> "${OUT_CSV}"
    echo "  -> ${ROW}"
    cd "${BASE_DIR}"
done

echo "============================================================"
echo "Mach Sweep Completed at $(date)"
cat "${OUT_CSV}"
echo "============================================================"
