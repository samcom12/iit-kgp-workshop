#!/bin/bash
#SBATCH --job-name=aero_weak_hyb
#SBATCH --partition=debug
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --time=00:20:00
#SBATCH --output=results/scaling/slurm_weak_hyb_%j.log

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
WEAK_CSV="results/scaling/weak_scaling.csv"
HYB_CSV="results/scaling/hybrid_matrix.csv"
HEADER="version,nx,ny,fluid_cells,mpi_ranks,omp_threads,total_cores,steps,sim_time,walltime_s,mcells_per_s,algo_gflops,recon_s,flux_s,update_s,halo_s,allreduce_s,l2_rho,l2_u,l2_v,l2_p"
echo "$HEADER" > "$WEAK_CSV"
echo "$HEADER" > "$HYB_CSV"

# Part A: Weak Scaling (1 to 4 nodes, ~9,600 fluid cells/core, step-aligned Nx,Ny % 5 == 0)
WEAK_CASES=(
  "48 48 1200 400"
  "96 48 1695 565"
  "144 48 2080 690"
  "192 48 2400 800"
)

unset I_MPI_PIN_DOMAIN || true
export OMP_NUM_THREADS=1

for entry in "${WEAK_CASES[@]}"; do
    read -r np ppn nx ny <<< "$entry"
    for bin in ./bin/v0_baseline ./bin/v3_mpi_overlap_hybrid; do
        echo ">>> Weak: $bin | np=$np | ${nx}x${ny}"
        tmp_out="$(mktemp)"
        mpirun -np "$np" -ppn "$ppn" "$bin" --nx "$nx" --ny "$ny" --steps 400 --quiet | tee "$tmp_out"
        grep "^CSV_SUMMARY," "$tmp_out" | sed 's/^CSV_SUMMARY,//' >> "$WEAK_CSV"
        rm -f "$tmp_out"
    done
done

# Part B: Hybrid MPI x OpenMP Matrix on 1 node (48 cores, 2400x800 grid)
HYB_CONFIGS=(
  "48 1"
  "24 2"
  "12 4"
  "8 6"
  "6 8"
  "4 12"
  "2 24"
  "1 48"
)

# Pin all hybrid runs onto the first allocated node cleanly
FIRST_NODE="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export I_MPI_PIN_DOMAIN=omp
export OMP_PROC_BIND=close
export OMP_PLACES=cores

for cfg in "${HYB_CONFIGS[@]}"; do
    read -r np omp <<< "$cfg"
    export OMP_NUM_THREADS="$omp"
    echo ">>> Hybrid 48-core on $FIRST_NODE: ${np} MPI x ${omp} OMP (2400x800, 300 steps)"
    tmp_out="$(mktemp)"
    mpirun -hosts "$FIRST_NODE" -np "$np" ./bin/v3_mpi_overlap_hybrid --nx 2400 --ny 800 --steps 300 --quiet | tee "$tmp_out"
    grep "^CSV_SUMMARY," "$tmp_out" | sed 's/^CSV_SUMMARY,//' >> "$HYB_CSV"
    rm -f "$tmp_out"
done

echo "Saved weak scaling CSV -> $WEAK_CSV"
cat "$WEAK_CSV"
echo "Saved hybrid matrix CSV -> $HYB_CSV"
cat "$HYB_CSV"
