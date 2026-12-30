#!/bin/bash
#===============================================================================
# 08_job_array_aoa_sweep.sbatch
# SLURM Job Array (--array=0-6) Angle-of-Attack / Mach parametric sweep template
#
# IMPORTANT CLUSTER QOS NOTE:
#   - The 'debug' QOS enforces MaxSubmitPU=4 (and MaxJobsPU=2), so submitting
#     --array=0-6 (7 tasks) to 'debug' will fail with QOSMaxSubmitJobPerUserLimit.
#   - Therefore this 7-point sweep targets 'terai' (QOS small: MaxSubmitPU=16,
#     MaxJobsPU=8, MinTRES cpu=480 / node=10, MaxWall 24:00:00).
#   - To test a smaller subset in 'debug', submit:
#     sbatch --partition=debug --nodes=1 --time=00:30:00 --array=0-3 08_job_array_aoa_sweep.sbatch
#
# Usage:
#   sbatch 08_job_array_aoa_sweep.sbatch
#   sbatch --export=ALL,SWEEP_MODE=su2,BASE_CASE=/scratch/$USER/su2_rae2822 08_job_array_aoa_sweep.sbatch
#   sbatch --export=ALL,SWEEP_MODE=openfoam,BASE_CASE=/scratch/$USER/of_airfoil 08_job_array_aoa_sweep.sbatch
#===============================================================================

#SBATCH --job-name=aoa_sweep
#SBATCH --partition=terai
#SBATCH --nodes=10                   # terai MinTRES requires >= 10 nodes (480 cores) per task
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G                   # Full cbcn RAM per node (DefMemPerNode=20G)
#SBATCH --time=02:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# #SBATCH -A <your_account>          # Uncomment/set if required (check: sacctmgr show assoc user=$USER)

set -euo pipefail

#-------------------------------------------------------------------------------
# Sweep Matrix Configuration (7 operating points indexed 0..6)
#-------------------------------------------------------------------------------
AOA_LIST=(-2.0 0.0 2.0 4.0 6.0 8.0 10.0)
MACH_LIST=(0.75 0.75 0.75 0.75 0.75 0.75 0.75)
U_INF="${U_INF:-255.0}"              # Freestream speed [m/s] used when SWEEP_MODE=openfoam

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
AOA="${AOA_LIST[${TASK_ID}]}"
MACH="${MACH_LIST[${TASK_ID}]}"

# Mode: "demo" (parameter-check dry run), "su2", or "openfoam"
SWEEP_MODE="${SWEEP_MODE:-demo}"
BASE_CASE="${BASE_CASE:-${SLURM_SUBMIT_DIR:-$PWD}}"
RUN_ROOT="${RUN_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}/sweep_runs_${SLURM_ARRAY_JOB_ID:-local}}"
CASE_TAG="aoa_${AOA}_M${MACH}"
TASK_DIR="${RUN_ROOT}/${CASE_TAG}"

SPACK_SETUP="${SPACK_SETUP:-/home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh}"
SU2_CFG="${SU2_CFG:-config.cfg}"
FOAM_SOLVER="${FOAM_SOLVER:-rhoCentralFoam}"

mkdir -p "${SLURM_SUBMIT_DIR:-$PWD}/logs" "${TASK_DIR}"

# Compute freestream velocity components (Ux, Uy) from AoA [deg]
read -r UX UY < <(awk -v u="${U_INF}" -v a="${AOA}" 'BEGIN {
    pi = atan2(0, -1);
    rad = a * pi / 180.0;
    printf "%.6f %.6f\n", u * cos(rad), u * sin(rad);
}')

echo "============================================================"
echo "Array Job ID   : ${SLURM_ARRAY_JOB_ID:-local} | Task Index: ${TASK_ID}"
echo "Operating Point: AoA=${AOA} deg, Mach=${MACH}, U=(${UX}, ${UY}, 0) m/s"
echo "Sweep Mode     : ${SWEEP_MODE}"
echo "Task Work Dir  : ${TASK_DIR}"
echo "MPI Ranks      : ${SLURM_NTASKS:-1} across ${SLURM_JOB_NUM_NODES:-1} nodes"
echo "Start Time     : $(date)"
echo "============================================================"

export OMP_NUM_THREADS=1
export FI_PROVIDER="verbs;ofi_rxm"
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_HYDRA_BOOTSTRAP=slurm

#-------------------------------------------------------------------------------
# Dispatch Selected Solver Backend in Isolated Task Directory
#-------------------------------------------------------------------------------
case "${SWEEP_MODE}" in
    su2)
        if [ ! -f "${BASE_CASE}/${SU2_CFG}" ]; then
            echo "ERROR: Base SU2 config '${BASE_CASE}/${SU2_CFG}' not found." >&2
            exit 1
        fi
        cp -a "${BASE_CASE}/." "${TASK_DIR}/"
        cd "${TASK_DIR}"

        # Patch AoA and Mach number in SU2 config for this array task
        sed -i -E "s/^([[:space:]]*AOA[[:space:]]*=).*/\1 ${AOA}/" "${SU2_CFG}"
        sed -i -E "s/^([[:space:]]*MACH_NUMBER[[:space:]]*=).*/\1 ${MACH}/" "${SU2_CFG}"

        set +u
        unset PYTHONPATH
        source "${SPACK_SETUP}"
        spack load su2@8.2.0 2>/dev/null || spack load su2
        if [ -f /home/apps/oneapi/2026.1/oneapi-vars.sh ]; then
            source /home/apps/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
        fi
        set -u

        mpirun -np "${SLURM_NTASKS}" SU2_CFD "${SU2_CFG}" > "su2_${CASE_TAG}.log" 2>&1
        ;;

    openfoam)
        if [ ! -f "${BASE_CASE}/system/controlDict" ]; then
            echo "ERROR: Base OpenFOAM case '${BASE_CASE}' lacks system/controlDict." >&2
            exit 1
        fi
        cp -a "${BASE_CASE}/." "${TASK_DIR}/"
        cd "${TASK_DIR}"

        set +u
        unset PYTHONPATH
        source "${SPACK_SETUP}"
        spack load openfoam@2512
        if [ -f /home/apps/oneapi/2026.1/oneapi-vars.sh ]; then
            source /home/apps/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
        fi
        set -u

        # Update freestream U vector and forceCoeffs lift/drag axes if present
        if [ -f "0/U" ]; then
            foamDictionary -entry internalField -set "uniform (${UX} ${UY} 0)" 0/U >/dev/null || true
        fi
        foamDictionary -entry numberOfSubdomains -set "${SLURM_NTASKS}" system/decomposeParDict >/dev/null
        decomposePar -force > "decompose_${CASE_TAG}.log" 2>&1
        mpirun -np "${SLURM_NTASKS}" "${FOAM_SOLVER}" -parallel > "solver_${CASE_TAG}.log" 2>&1
        reconstructPar -latestTime > "reconstruct_${CASE_TAG}.log" 2>&1
        ;;

    demo)
        cd "${TASK_DIR}"
        # Write per-task summary row to a separate file (avoids Lustre append race across array tasks)
        printf "task_id=%s,aoa_deg=%s,mach=%s,ux=%.6f,uy=%.6f,nodes=%s,ranks=%s\n" \
            "${TASK_ID}" "${AOA}" "${MACH}" "${UX}" "${UY}" \
            "${SLURM_JOB_NUM_NODES:-1}" "${SLURM_NTASKS:-1}" | tee "polar_point_${TASK_ID}.csv"
        echo "Demo sweep point generated. Set SWEEP_MODE=su2 or SWEEP_MODE=openfoam with BASE_CASE=<path>."
        ;;

    *)
        echo "ERROR: Unsupported SWEEP_MODE='${SWEEP_MODE}' (choose: demo, su2, openfoam)." >&2
        exit 1
        ;;
esac

echo "Task ${TASK_ID} (${CASE_TAG}) finished at $(date)"
