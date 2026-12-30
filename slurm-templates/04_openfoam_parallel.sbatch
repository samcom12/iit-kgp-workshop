#!/bin/bash
#===============================================================================
# 04_openfoam_parallel.sbatch
# Parallel OpenFOAM v2512 workflow on rudra20pf-hpc via Spack + Intel MPI
#
# Pipeline executed:
#   1. Load Spack OpenFOAM v2512 (compiled with Intel oneAPI + Intel MPI + Scotch)
#   2. blockMesh (if system/blockMeshDict exists and RUN_BLOCKMESH=1)
#   3. decomposePar -force (validates/sets numberOfSubdomains; method must be scotch/ptscotch)
#   4. mpirun <solver> -parallel
#   5. reconstructPar (optionally -latestTime)
#   6. foamToVTK (optionally -latestTime) + touch case.foam for ParaView
#
# Production switch:
#   - terai    : --partition=terai    --nodes=10 --time=24:00:00 (Min 480 cores)
#   - shiwalik : --partition=shiwalik --nodes=51 --time=24:00:00 (Min 2448 cores)
#   - hm-small : --partition=hm-small --nodes=10 --mem=740G --time=12:00:00
#
# Usage:
#   cd /scratch/$USER/my_openfoam_case
#   sbatch /path/to/04_openfoam_parallel.sbatch
#   sbatch --export=ALL,CASE_DIR=/scratch/$USER/naca0012,FOAM_SOLVER=rhoCentralFoam 04_openfoam_parallel.sbatch
#===============================================================================

#SBATCH --job-name=openfoam_cfd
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
FOAM_SOLVER="${FOAM_SOLVER:-simpleFoam}"     # e.g., simpleFoam, pimpleFoam, rhoCentralFoam, sonicFoam
SPACK_SETUP="${SPACK_SETUP:-/home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh}"

RUN_BLOCKMESH="${RUN_BLOCKMESH:-1}"          # 1 = run blockMesh if system/blockMeshDict exists
RUN_DECOMPOSE="${RUN_DECOMPOSE:-1}"          # 1 = run decomposePar -force
AUTO_SET_SUBDOMAINS="${AUTO_SET_SUBDOMAINS:-1}"  # 1 = sync numberOfSubdomains to SLURM_NTASKS
RUN_RECONSTRUCT="${RUN_RECONSTRUCT:-1}"      # 1 = run reconstructPar after solver
RUN_FOAMTOVTK="${RUN_FOAMTOVTK:-1}"          # 1 = run foamToVTK after reconstructPar
LATEST_TIME_ONLY="${LATEST_TIME_ONLY:-1}"    # 1 = pass -latestTime to reconstructPar & foamToVTK

mkdir -p "${CASE_DIR}/logs"
cd "${CASE_DIR}"

#-------------------------------------------------------------------------------
# Validate Case Layout Before Loading Heavy Environments
#-------------------------------------------------------------------------------
if [ ! -f "system/controlDict" ]; then
    echo "ERROR: '${CASE_DIR}/system/controlDict' not found." >&2
    echo "Set CASE_DIR to a valid OpenFOAM case directory (recommended on /scratch/\$USER/)." >&2
    exit 1
fi

#-------------------------------------------------------------------------------
# Load Spack & OpenFOAM v2512
#-------------------------------------------------------------------------------
if [ ! -f "${SPACK_SETUP}" ]; then
    echo "ERROR: Spack setup script not found at '${SPACK_SETUP}'." >&2
    exit 1
fi

# Temporarily relax -u around third-party setup scripts if needed
set +u
unset PYTHONPATH
source "${SPACK_SETUP}"
spack load openfoam@2512
if [ -f /home/apps/oneapi/2026.1/oneapi-vars.sh ]; then
    source /home/apps/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
fi
set -u

if [ -z "${WM_PROJECT_DIR:-}" ]; then
    echo "ERROR: Failed to initialize OpenFOAM v2512 environment (WM_PROJECT_DIR unset)." >&2
    exit 1
fi

for cmd in blockMesh decomposePar "${FOAM_SOLVER}" reconstructPar foamToVTK; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
        echo "ERROR: Required OpenFOAM executable '${cmd}' not found in PATH." >&2
        exit 1
    fi
done

#-------------------------------------------------------------------------------
# Intel MPI Configuration
#-------------------------------------------------------------------------------
export OMP_NUM_THREADS=1
export FI_PROVIDER="verbs;ofi_rxm"
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm

echo "============================================================"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Case Dir       : ${CASE_DIR}"
echo "OpenFOAM       : ${WM_PROJECT_VERSION:-v2512} (${WM_PROJECT_DIR})"
echo "Solver         : ${FOAM_SOLVER}"
echo "MPI Ranks      : ${SLURM_NTASKS:-1} on ${SLURM_JOB_NUM_NODES:-1} nodes"
echo "Start Time     : $(date)"
echo "============================================================"

#-------------------------------------------------------------------------------
# Step 1: Mesh Generation (blockMesh)
#-------------------------------------------------------------------------------
if [ "${RUN_BLOCKMESH}" -eq 1 ] && [ -f "system/blockMeshDict" ]; then
    echo "[1/5] Running blockMesh..."
    blockMesh > "logs/log.blockMesh.${SLURM_JOB_ID:-local}" 2>&1
else
    echo "[1/5] Skipping blockMesh (RUN_BLOCKMESH=${RUN_BLOCKMESH}, blockMeshDict check)."
fi

#-------------------------------------------------------------------------------
# Step 2: Domain Decomposition (decomposePar)
# Note: OpenFOAM v2512 on rudra20pf-hpc is built with +scotch ~metis.
#       Ensure system/decomposeParDict uses 'method scotch;' or 'method ptscotch;'.
#-------------------------------------------------------------------------------
if [ "${RUN_DECOMPOSE}" -eq 1 ]; then
    if [ ! -f "system/decomposeParDict" ]; then
        echo "ERROR: 'system/decomposeParDict' is required for parallel decomposition." >&2
        exit 1
    fi
    if [ "${AUTO_SET_SUBDOMAINS}" -eq 1 ] && command -v foamDictionary >/dev/null 2>&1; then
        echo "[2/5] Setting numberOfSubdomains=${SLURM_NTASKS} in system/decomposeParDict..."
        foamDictionary -entry numberOfSubdomains -set "${SLURM_NTASKS}" system/decomposeParDict >/dev/null
    fi
    if grep -Eq '^\s*method\s+metis\s*;' system/decomposeParDict; then
        echo "WARNING: decomposeParDict uses 'method metis;', which is not built in Spack openfoam@2512." >&2
        echo "         Switching automatically to 'scotch' in system/decomposeParDict." >&2
        foamDictionary -entry method -set scotch system/decomposeParDict >/dev/null
    fi
    echo "[2/5] Running decomposePar -force..."
    decomposePar -force > "logs/log.decomposePar.${SLURM_JOB_ID:-local}" 2>&1
else
    echo "[2/5] Skipping decomposePar (RUN_DECOMPOSE=${RUN_DECOMPOSE})."
fi

#-------------------------------------------------------------------------------
# Step 3: Parallel Solver Execution
#-------------------------------------------------------------------------------
echo "[3/5] Launching mpirun -np ${SLURM_NTASKS} ${FOAM_SOLVER} -parallel..."
mpirun -np "${SLURM_NTASKS}" "${FOAM_SOLVER}" -parallel \
    > "logs/log.${FOAM_SOLVER}.${SLURM_JOB_ID:-local}" 2>&1

#-------------------------------------------------------------------------------
# Step 4: Field Reconstruction (reconstructPar)
#-------------------------------------------------------------------------------
RECON_FLAGS=()
VTK_FLAGS=()
if [ "${LATEST_TIME_ONLY}" -eq 1 ]; then
    RECON_FLAGS+=("-latestTime")
    VTK_FLAGS+=("-latestTime")
fi

if [ "${RUN_RECONSTRUCT}" -eq 1 ]; then
    echo "[4/5] Running reconstructPar ${RECON_FLAGS[*]:-}..."
    reconstructPar "${RECON_FLAGS[@]}" > "logs/log.reconstructPar.${SLURM_JOB_ID:-local}" 2>&1
else
    echo "[4/5] Skipping reconstructPar (RUN_RECONSTRUCT=${RUN_RECONSTRUCT})."
fi

#-------------------------------------------------------------------------------
# Step 5: VTK Export & ParaView Marker
#-------------------------------------------------------------------------------
if [ "${RUN_FOAMTOVTK}" -eq 1 ]; then
    echo "[5/5] Running foamToVTK ${VTK_FLAGS[*]:-}..."
    foamToVTK "${VTK_FLAGS[@]}" > "logs/log.foamToVTK.${SLURM_JOB_ID:-local}" 2>&1
else
    echo "[5/5] Skipping foamToVTK (RUN_FOAMTOVTK=${RUN_FOAMTOVTK})."
fi

touch "${CASE_DIR}/case.foam"
echo "Finished       : $(date)"
