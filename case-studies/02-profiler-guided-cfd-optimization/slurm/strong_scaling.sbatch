#!/bin/bash
#SBATCH --job-name=aero_strong
#SBATCH --partition=debug
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --time=00:25:00
#SBATCH --output=results/scaling/slurm_strong_%j.log

set -euo pipefail

if [ -d "${SLURM_SUBMIT_DIR:-}/bin" ]; then
    ROOT_DIR="$SLURM_SUBMIT_DIR"
else
    ROOT_DIR="$(cd "${SLURM_SUBMIT_DIR:-.}/.." && pwd)"
fi
cd "$ROOT_DIR"

set +euo pipefail
source /home/apps/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
set -euo pipefail

mkdir -p results/scaling
OUT_CSV="results/scaling/strong_scaling.csv"
echo "version,nx,ny,fluid_cells,mpi_ranks,omp_threads,total_cores,steps,sim_time,walltime_s,mcells_per_s,algo_gflops,recon_s,flux_s,update_s,halo_s,allreduce_s,l2_rho,l2_u,l2_v,l2_p" > "$OUT_CSV"

NX=2400
NY=800
CORES_LIST=(1 2 4 8 16 24 48 96 192)

unset I_MPI_PIN_DOMAIN || true
export OMP_NUM_THREADS=1

run_point() {
    local bin="$1"
    local np="$2"
    local ppn="$3"
    local steps="$4"
    echo ">>> $bin | np=$np (ppn=$ppn) | ${NX}x${NY} | steps=$steps"
    local tmp_out
    tmp_out="$(mktemp)"
    mpirun -np "$np" -ppn "$ppn" "$bin" --nx $NX --ny $NY --steps "$steps" --quiet | tee "$tmp_out"
    grep "^CSV_SUMMARY," "$tmp_out" | sed 's/^CSV_SUMMARY,//' >> "$OUT_CSV"
    rm -f "$tmp_out"
}

for c in "${CORES_LIST[@]}"; do
    ppn=$(( c <= 48 ? c : 48 ))
    run_point "./bin/v0_baseline" "$c" "$ppn" 60
done

for c in "${CORES_LIST[@]}"; do
    ppn=$(( c <= 48 ? c : 48 ))
    run_point "./bin/v3_mpi_overlap_hybrid" "$c" "$ppn" 300
done

echo "Saved strong scaling CSV -> $OUT_CSV"
cat "$OUT_CSV"
