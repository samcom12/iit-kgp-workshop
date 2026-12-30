#!/bin/bash
#===============================================================================
# 02_multi_node_mpi.sbatch
# Reusable multi-node pure MPI batch script for rudra20pf-hpc
#
# Target hardware : Dual-socket Xeon Gold 6240R (48 cores/node, 100 Gb/s IB)
# Default queue   : debug (2 nodes x 48 ranks = 96 ranks, max 1 hr)
#
# Production partition switches (edit #SBATCH directives below):
#   - terai    : --partition=terai    --nodes=10  --time=24:00:00  (Min: 10 nodes / 480 cores)
#   - shiwalik : --partition=shiwalik --nodes=51  --time=24:00:00  (Min: 51 nodes / 2448 cores)
#   - himachal : --partition=himachal --nodes=257 --time=12:00:00  (Min: 257 nodes / 12336 cores)
#   - hm-small : --partition=hm-small --nodes=10  --mem=740G --time=12:00:00 (768 GB RAM/node)
#
# Usage:
#   sbatch 02_multi_node_mpi.sbatch
#   sbatch --export=ALL,APP_EXEC=./bin/my_mpi_solver,APP_ARGS="-i input.cfg" 02_multi_node_mpi.sbatch
#===============================================================================

#SBATCH --job-name=mpi_aero
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G                   # Request full cbcn RAM (DefMemPerNode=20G)
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# #SBATCH -A <your_account>          # Uncomment/set if required (check: sacctmgr show assoc user=$USER)

set -euo pipefail

#-------------------------------------------------------------------------------
# User Configuration
#-------------------------------------------------------------------------------
WORK_DIR="${WORK_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
APP_EXEC="${APP_EXEC:-}"             # Path to your MPI binary; empty runs built-in MPI InfiniBand test
APP_ARGS="${APP_ARGS:-}"

mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

#-------------------------------------------------------------------------------
# Environment & Modules
#-------------------------------------------------------------------------------
if ! command -v module >/dev/null 2>&1; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
fi
module purge
module load intel_oneapi/2026.1

#-------------------------------------------------------------------------------
# Intel MPI Configuration for InfiniBand (mlx5_0) + 48-core Cascadelake Nodes
#-------------------------------------------------------------------------------
export OMP_NUM_THREADS=1
export I_MPI_FABRICS=shm:ofi         # Shared memory intra-node, OFI/RDMA inter-node
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm
# Optional diagnostics: uncomment to print fabric and rank pinning at startup
# export I_MPI_DEBUG=4

echo "============================================================"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Nodes          : ${SLURM_JOB_NUM_NODES:-1} (${SLURM_JOB_NODELIST:-localhost})"
echo "Total MPI Ranks: ${SLURM_NTASKS:-1} (${SLURM_NTASKS_PER_NODE:-1}/node)"
echo "Partition      : ${SLURM_JOB_PARTITION:-N/A}"
echo "MPI Launcher   : $(command -v mpirun)"
echo "Start Time     : $(date)"
echo "============================================================"

#-------------------------------------------------------------------------------
# Execution (user MPI binary or built-in shared-Lustre MPI smoke test)
#-------------------------------------------------------------------------------
if [ -n "${APP_EXEC}" ]; then
    if [ ! -x "${APP_EXEC}" ]; then
        echo "ERROR: APP_EXEC='${APP_EXEC}' does not exist or is not executable." >&2
        exit 1
    fi
    # shellcheck disable=SC2086
    mpirun -np "${SLURM_NTASKS}" "${APP_EXEC}" ${APP_ARGS}
else
    echo "INFO: APP_EXEC not set — compiling and running built-in multi-node MPI smoke test."
    # Keep binary in WORK_DIR (Lustre) so all allocated compute nodes can access it
    DEMO_DIR="${WORK_DIR}/.mpi_smoke_${SLURM_JOB_ID:-$$}"
    mkdir -p "${DEMO_DIR}"
    trap 'rm -rf "${DEMO_DIR}"' EXIT

    cat << 'EOF' > "${DEMO_DIR}/mpi_smoke.c"
#include <mpi.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char host[256];
    gethostname(host, sizeof(host));

    double local_val = (double)(rank + 1);
    double global_sum = 0.0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    for (int i = 0; i < 1000; ++i) {
        MPI_Allreduce(&local_val, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    double dt = MPI_Wtime() - t0;

    if (rank == 0 || rank == size - 1) {
        printf("Rank %d/%d on host %s | 1000x Allreduce time=%.4f s | sum=%.1f\n",
               rank, size, host, dt, global_sum);
    }
    MPI_Finalize();
    return 0;
}
EOF

    mpiicx -O3 -xCORE-AVX512 "${DEMO_DIR}/mpi_smoke.c" -o "${DEMO_DIR}/mpi_smoke"
    mpirun -np "${SLURM_NTASKS}" "${DEMO_DIR}/mpi_smoke"
fi

echo "End Time       : $(date)"
