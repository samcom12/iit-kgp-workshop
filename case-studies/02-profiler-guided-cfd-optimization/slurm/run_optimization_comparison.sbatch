#!/bin/bash
#SBATCH --job-name=aero_opt_cmp
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --time=00:15:00
#SBATCH --output=results/scaling/slurm_opt_cmp_%j.log

set -euo pipefail

# Resolve case-study root whether submitted from repo root or slurm/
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
OUT_CSV="results/scaling/optimization_comparison.csv"
echo "version,nx,ny,fluid_cells,mpi_ranks,omp_threads,total_cores,steps,sim_time,walltime_s,mcells_per_s,algo_gflops,recon_s,flux_s,update_s,halo_s,allreduce_s,l2_rho,l2_u,l2_v,l2_p" > "$OUT_CSV"

NX=1200
NY=400
STEPS=1200

run_and_record() {
    local label="$1"
    shift
    echo ">>> Running: $label"
    local tmp_out
    tmp_out="$(mktemp)"
    "$@" | tee "$tmp_out"
    grep "^CSV_SUMMARY," "$tmp_out" | sed 's/^CSV_SUMMARY,//' >> "$OUT_CSV"
    rm -f "$tmp_out"
}

unset I_MPI_PIN_DOMAIN || true
export OMP_NUM_THREADS=1

run_and_record "v0_baseline (48x1)"         mpirun -np 48 ./bin/v0_baseline --nx $NX --ny $NY --steps $STEPS
run_and_record "v1_soa_memory (48x1)"       mpirun -np 48 ./bin/v1_soa_memory --nx $NX --ny $NY --steps $STEPS
run_and_record "v2_avx512_simd (48x1)"      mpirun -np 48 ./bin/v2_avx512_simd --nx $NX --ny $NY --steps $STEPS
run_and_record "v3_mpi_overlap_hybrid (48x1)" mpirun -np 48 ./bin/v3_mpi_overlap_hybrid --nx $NX --ny $NY --steps $STEPS

export I_MPI_PIN_DOMAIN=omp OMP_PROC_BIND=close OMP_PLACES=cores
export OMP_NUM_THREADS=2
run_and_record "v3_mpi_overlap_hybrid (24x2)" mpirun -np 24 ./bin/v3_mpi_overlap_hybrid --nx $NX --ny $NY --steps $STEPS
export OMP_NUM_THREADS=4
run_and_record "v3_mpi_overlap_hybrid (12x4)" mpirun -np 12 ./bin/v3_mpi_overlap_hybrid --nx $NX --ny $NY --steps $STEPS

echo "Saved optimization comparison CSV -> $OUT_CSV"
cat "$OUT_CSV"
