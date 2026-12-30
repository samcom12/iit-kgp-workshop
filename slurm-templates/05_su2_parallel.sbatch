#!/bin/bash
#===============================================================================
# 05_su2_parallel.sbatch
# Parallel SU2_CFD batch script for rudra20pf-hpc via Spack + Intel MPI
#
# Production switch:
#   - terai    : --partition=terai    --nodes=10 --time=24:00:00 (Min 480 cores)
#   - shiwalik : --partition=shiwalik --nodes=51 --time=24:00:00 (Min 2448 cores)
#   - hm-small : --partition=hm-small --nodes=10 --mem=740G --time=12:00:00
#
# Usage:
#   cd /scratch/$USER/su2_naca0012
#   sbatch --export=ALL,SU2_CFG=turb_NACA0012.cfg /path/to/05_su2_parallel.sbatch
#===============================================================================

#SBATCH --job-name=su2_cfd
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G                   # Request full cbcn RAM (DefMemPerNode=20G)
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# #SBATCH -A <your_account>          # Uncomment/set if required (check: sacctmgr show assoc user=$USER)

set -euo pipefail

#-------------------------------------------------------------------------------
# User Configuration
#-------------------------------------------------------------------------------
CASE_DIR="${CASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
SU2_CFG="${SU2_CFG:-config.cfg}"
SU2_SPEC="${SU2_SPEC:-su2@8.2.0}"
SPACK_SETUP="${SPACK_SETUP:-/home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh}"
SU2_OMP_THREADS="${SU2_OMP_THREADS:-1}"      # Keep 1 for pure-MPI builds; adjust if +openmp is enabled
RUN_SU2_SOL="${RUN_SU2_SOL:-0}"              # 1 = run SU2_SOL afterward if separate volume export is desired

mkdir -p "${CASE_DIR}/logs"
cd "${CASE_DIR}"

#-------------------------------------------------------------------------------
# Load Spack & SU2
#-------------------------------------------------------------------------------
if [ ! -f "${SPACK_SETUP}" ]; then
    echo "ERROR: Spack setup script not found at '${SPACK_SETUP}'." >&2
    exit 1
fi

set +u
unset PYTHONPATH
source "${SPACK_SETUP}"
if ! spack load "${SU2_SPEC}" 2>/dev/null; then
    spack load su2 2>/dev/null || true
fi
set -u

if ! command -v SU2_CFD >/dev/null 2>&1; then
    echo "ERROR: SU2_CFD not found after 'spack load ${SU2_SPEC}'." >&2
    echo "Verify installation with: source ${SPACK_SETUP} && spack find su2" >&2
    echo "If su2@8.2.0 build is not yet complete, run: spack install su2@8.2.0+mpi target=cascadelake" >&2
    exit 1
fi

if [ ! -f "${SU2_CFG}" ]; then
    echo "ERROR: SU2 configuration file '${CASE_DIR}/${SU2_CFG}' not found." >&2
    echo "Pass SU2_CFG=<filename.cfg> via --export or edit SU2_CFG in this script." >&2
    exit 1
fi

#-------------------------------------------------------------------------------
# Intel MPI Configuration
#-------------------------------------------------------------------------------
export OMP_NUM_THREADS="${SU2_OMP_THREADS}"
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm

echo "============================================================"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Case Dir       : ${CASE_DIR}"
echo "SU2 Config     : ${SU2_CFG}"
echo "SU2_CFD        : $(command -v SU2_CFD)"
echo "SU2_RUN        : ${SU2_RUN:-unset}"
echo "MPI Ranks      : ${SLURM_NTASKS:-1} on ${SLURM_JOB_NUM_NODES:-1} nodes"
echo "Start Time     : $(date)"
echo "============================================================"

#-------------------------------------------------------------------------------
# Run SU2_CFD in Parallel
#-------------------------------------------------------------------------------
mpirun -np "${SLURM_NTASKS}" SU2_CFD "${SU2_CFG}" \
    2>&1 | tee "logs/log.SU2_CFD.${SLURM_JOB_ID:-local}"

if [ "${RUN_SU2_SOL}" -eq 1 ] && command -v SU2_SOL >/dev/null 2>&1; then
    echo "Running SU2_SOL solution post-processor..."
    mpirun -np "${SLURM_NTASKS}" SU2_SOL "${SU2_CFG}" \
        2>&1 | tee "logs/log.SU2_SOL.${SLURM_JOB_ID:-local}"
fi

echo "End Time       : $(date)"
