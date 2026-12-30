#!/bin/bash
#SBATCH --job-name=aero_profile
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --time=00:25:00
#SBATCH --output=results/profiling/slurm_profile_%j.log

set -euo pipefail

if [ -d "${SLURM_SUBMIT_DIR:-}/bin" ]; then
    ROOT_DIR="$SLURM_SUBMIT_DIR"
else
    ROOT_DIR="$(cd "${SLURM_SUBMIT_DIR:-.}/.." && pwd)"
fi
cd "$ROOT_DIR"

export LC_ALL=C LANG=C
set +euo pipefail
source /home/apps/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
source /home/apps/intel/2024/vtune/2024.2/vtune-vars.sh >/dev/null 2>&1 || true
source /home/apps/intel/2024/advisor/2024.2/advisor-vars.sh >/dev/null 2>&1 || true
set -euo pipefail

VTUNE=/home/apps/intel/2024/vtune/2024.2/bin64/vtune
ADVISOR=/home/apps/intel/2024/advisor/2024.2/bin64/advisor
APS=/home/apps/intel/2024/vtune/2024.2/bin64/aps
APS_REPORT=/home/apps/intel/2024/vtune/2024.2/bin64/aps-report

mkdir -p results/profiling

NX=1200
NY=400

unset I_MPI_PIN_DOMAIN || true
export OMP_NUM_THREADS=1

# Step counts tuned so each version runs ~6-8s for rich VTune SW sampling & Advisor survey,
# while Advisor tripcounts-flop uses 300 steps due to ~30x binary instrumentation overhead.
CASES=(
  "v0_baseline 1400 300"
  "v1_soa_memory 3200 300"
  "v2_avx512_simd 6000 300"
  "v3_mpi_overlap_hybrid 5500 300"
)

for entry in "${CASES[@]}"; do
    read -r ver steps flop_steps <<< "$entry"
    echo "================================================================"
    echo "Profiling $ver (grid=${NX}x${NY}, steps=$steps, flop_steps=$flop_steps, 48 MPI ranks)"
    echo "================================================================"

    VT_DIR="/tmp/vt_${ver}_${SLURM_JOB_ID}"
    ADV_DIR="/tmp/adv_${ver}_${SLURM_JOB_ID}"
    IPM_DIR="/tmp/ipm_${ver}_${SLURM_JOB_ID}"
    rm -rf "${VT_DIR}"* "$ADV_DIR" "$IPM_DIR"
    mkdir -p "$IPM_DIR"

    # 1. Intel VTune 2024.2 Software Hotspots on Rank 0 inside full 48-rank MPI run (-gtool avoids Hydra spawn conflict)
    timeout 180 mpirun -bootstrap fork -np 48 -gtool "$VTUNE -collect hotspots -knob sampling-mode=sw -r ${VT_DIR}:0" \
        "./bin/${ver}" --nx $NX --ny $NY --steps "$steps" --quiet || true
    VT_ACTUAL="$(ls -d "${VT_DIR}"* 2>/dev/null | head -n 1 || true)"
    if [ -n "$VT_ACTUAL" ] && [ -d "$VT_ACTUAL" ]; then
        $VTUNE -report summary -r "$VT_ACTUAL" > "results/profiling/vtune_${ver}_summary.txt" 2>&1 || true
        $VTUNE -report hotspots -group-by=function -format=csv -csv-delimiter=comma -r "$VT_ACTUAL" \
            > "results/profiling/vtune_${ver}_hotspots.csv" 2>&1 || true
    fi
    rm -rf "${VT_DIR}"*

    # 2. Intel Advisor 2024.2 Survey + Tripcounts/FLOP on Rank 0 inside full 48-rank MPI run
    timeout 180 mpirun -bootstrap fork -np 48 -gtool "$ADVISOR -collect survey --project-dir=${ADV_DIR}:0" \
        "./bin/${ver}" --nx $NX --ny $NY --steps "$steps" --quiet || true
    timeout 300 mpirun -bootstrap fork -np 48 -gtool "$ADVISOR -collect tripcounts -flop --ignore-app-mismatch --project-dir=${ADV_DIR}:0" \
        "./bin/${ver}" --nx $NX --ny $NY --steps "$flop_steps" --quiet || true
    if [ -d "$ADV_DIR" ]; then
        $ADVISOR --report=summary --project-dir="$ADV_DIR" --format=text \
            > "results/profiling/advisor_${ver}_summary.txt" 2>&1 || true
        $ADVISOR --report=survey --project-dir="$ADV_DIR" --show-all-columns --format=csv --csv-delimiter=comma \
            > "results/profiling/advisor_${ver}_survey.csv" 2>&1 || true
        $ADVISOR --report=roofs --project-dir="$ADV_DIR" --format=csv --csv-delimiter=comma \
            > "results/profiling/advisor_${ver}_roofs.csv" 2>&1 || true
    fi
    rm -rf "$ADV_DIR"

    # 3. Intel MPI Statistics (APS MPI profiler with APS_STAT_LEVEL=2 & I_MPI_STATS=ipm fallback check)
    (
        cd "$IPM_DIR"
        export APS_STAT_LEVEL=2
        timeout 180 mpirun -bootstrap fork -np 48 $APS -c mpi -r "${IPM_DIR}/aps_mpi" \
            "${ROOT_DIR}/bin/${ver}" --nx $NX --ny $NY --steps "$steps" --quiet || true
    )
    APS_RES="$(find "$IPM_DIR" -maxdepth 1 -type d -name 'aps_mpi*' | head -n 1 || true)"
    if [ -n "$APS_RES" ]; then
        $APS_REPORT -s -f -m -H "${IPM_DIR}/aps_discard.html" "$APS_RES" \
            > "results/profiling/mpi_ipm_${ver}.txt" 2>&1 || true
    fi
    rm -rf "$IPM_DIR"
done

echo "All profiling reports saved in results/profiling/:"
ls -lh results/profiling/
