#!/bin/bash
#===============================================================================
# run_su2_naca0012.sbatch
# Run SU2 v8.2.0 ("Harrier") Compressible Euler NACA 0012 CFD on rudra20pf-hpc
#
# Usage:
#   sbatch slurm/run_su2_naca0012.sbatch
#   sbatch --export=ALL,MESH_LEVEL=fine,NODES=2 slurm/run_su2_naca0012.sbatch
#===============================================================================

#SBATCH --job-name=su2_naca0012
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

#-------------------------------------------------------------------------------
# Configuration
#-------------------------------------------------------------------------------
BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
MESH_LEVEL="${MESH_LEVEL:-coarse}"
SU2_CFG="${SU2_CFG:-${BASE_DIR}/configs/naca0012_transonic_euler.cfg}"
RUN_DIR="${RUN_DIR:-${BASE_DIR}/results/baseline}"
SPACK_SETUP="${SPACK_SETUP:-/home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh}"
SU2_SPEC="${SU2_SPEC:-su2@8.2.0}"

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/meshes" "${RUN_DIR}"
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

#-------------------------------------------------------------------------------
# Generate Mesh if Missing
#-------------------------------------------------------------------------------
MESH_FILE="${BASE_DIR}/meshes/naca0012_${MESH_LEVEL}.su2"
if [ ! -f "${MESH_FILE}" ]; then
    echo "Mesh '${MESH_FILE}' missing — generating (${MESH_LEVEL})..."
    python3 "${BASE_DIR}/scripts/generate_naca0012_su2_mesh.py" \
        --mesh-level "${MESH_LEVEL}" --output "${MESH_FILE}"
fi

#-------------------------------------------------------------------------------
# Stage Config into RUN_DIR with Absolute Mesh Path
#-------------------------------------------------------------------------------
STAGE_CFG="${RUN_DIR}/naca0012_run.cfg"
cp "${SU2_CFG}" "${STAGE_CFG}"
sed -i "s|^MESH_FILENAME=.*|MESH_FILENAME= ${MESH_FILE}|" "${STAGE_CFG}"

cd "${RUN_DIR}"

echo "============================================================"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Nodes          : ${SLURM_JOB_NUM_NODES:-1} (${SLURM_JOB_NODELIST:-localhost})"
echo "MPI Ranks      : ${SLURM_NTASKS:-48}"
echo "SU2_CFD        : $(command -v SU2_CFD)"
echo "Mesh           : ${MESH_FILE} (${MESH_LEVEL})"
echo "Run Dir        : ${RUN_DIR}"
echo "Start Time     : $(date)"
echo "============================================================"

T_START=$(date +%s.%N)
mpirun -np "${SLURM_NTASKS:-48}" SU2_CFD "${STAGE_CFG}" \
    2>&1 | tee "${RUN_DIR}/su2_cfd.log"
T_END=$(date +%s.%N)

ELAPSED=$(python3 -c "print(f'{${T_END} - ${T_START}:.3f}')")
echo "============================================================"
echo "Completed in   : ${ELAPSED} s"
echo "Outputs in     : ${RUN_DIR}"
ls -lh "${RUN_DIR}"
echo "============================================================"
