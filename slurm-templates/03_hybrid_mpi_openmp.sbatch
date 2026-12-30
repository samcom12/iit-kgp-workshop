#!/bin/bash
#===============================================================================
# 03_hybrid_mpi_openmp.sbatch
# Hybrid MPI + OpenMP template tuned for 2x24 Cascadelake NUMA sockets
#
# Architecture match (Intel Xeon Gold 6240R):
#   - Socket 0 (NUMA node 0): cores  0-23 (24 cores, 96 GB local DRAM on cbcn)
#   - Socket 1 (NUMA node 1): cores 24-47 (24 cores, 96 GB local DRAM on cbcn)
#   - Mapping: 2 MPI ranks/node x 24 OpenMP threads/rank -> zero cross-NUMA thrashing
#
# Alternative granularity (if memory bandwidth or MPI halo latency favors more ranks):
#   --ntasks-per-node=4 --cpus-per-task=12   (2 ranks per socket, 12 threads/rank)
#   --ntasks-per-node=8 --cpus-per-task=6    (4 ranks per socket, 6 threads/rank)
#
# Production switch (edit #SBATCH lines below):
#   - terai    : --partition=terai    --nodes=10 --time=24:00:00 (Min 480 cores / 10 nodes)
#   - shiwalik : --partition=shiwalik --nodes=51 --time=24:00:00 (Min 2448 cores / 51 nodes)
#
# Usage:
#   sbatch 03_hybrid_mpi_openmp.sbatch
#   sbatch --export=ALL,APP_EXEC=./bin/my_hybrid_solver,APP_ARGS="mesh.cgns" 03_hybrid_mpi_openmp.sbatch
#===============================================================================

#SBATCH --job-name=hybrid_aero
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2          # 1 MPI rank per Cascadelake socket
#SBATCH --cpus-per-task=24           # 24 physical cores per socket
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
APP_EXEC="${APP_EXEC:-}"             # Path to your hybrid MPI+OpenMP binary; empty runs NUMA verification demo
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
# Hybrid Socket/NUMA Pinning
#-------------------------------------------------------------------------------
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-24}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_STACKSIZE="${OMP_STACKSIZE:-64M}"
export KMP_AFFINITY="granularity=fine,compact,1,0"

export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=omp          # Bind each MPI rank to an isolated OMP_NUM_THREADS core domain (1 socket)
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm

echo "============================================================"
echo "Job ID            : ${SLURM_JOB_ID:-local}"
echo "Nodes             : ${SLURM_JOB_NUM_NODES:-1} (${SLURM_JOB_NODELIST:-localhost})"
echo "MPI Ranks         : ${SLURM_NTASKS:-2} (${SLURM_NTASKS_PER_NODE:-2}/node)"
echo "OMP_NUM_THREADS   : ${OMP_NUM_THREADS} (cores/rank)"
echo "I_MPI_PIN_DOMAIN  : ${I_MPI_PIN_DOMAIN}"
echo "Start Time        : $(date)"
echo "============================================================"

#-------------------------------------------------------------------------------
# Execution
#-------------------------------------------------------------------------------
if [ -n "${APP_EXEC}" ]; then
    if [ ! -x "${APP_EXEC}" ]; then
        echo "ERROR: APP_EXEC='${APP_EXEC}' does not exist or is not executable." >&2
        exit 1
    fi
    # shellcheck disable=SC2086
    mpirun -np "${SLURM_NTASKS}" "${APP_EXEC}" ${APP_ARGS}
else
    echo "INFO: APP_EXEC not set — compiling and running NUMA/socket affinity verification test."
    DEMO_DIR="${WORK_DIR}/.hybrid_smoke_${SLURM_JOB_ID:-$$}"
    mkdir -p "${DEMO_DIR}"
    trap 'rm -rf "${DEMO_DIR}"' EXIT

    cat << 'EOF' > "${DEMO_DIR}/hybrid_smoke.c"
#define _GNU_SOURCE
#include <mpi.h>
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <unistd.h>

int main(int argc, char **argv) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char host[256];
    gethostname(host, sizeof(host));

    int min_cpu = 9999, max_cpu = -1, nthreads = 0;
    #pragma omp parallel reduction(min:min_cpu) reduction(max:max_cpu)
    {
        int tid = omp_get_thread_num();
        int cpu = sched_getcpu();
        if (cpu < min_cpu) min_cpu = cpu;
        if (cpu > max_cpu) max_cpu = cpu;
        #pragma omp single
        nthreads = omp_get_num_threads();
        (void)tid;
    }

    printf("MPI rank %d/%d on %s | threads=%d | pinned CPUs=%d..%d\n",
           rank, size, host, nthreads, min_cpu, max_cpu);

    MPI_Finalize();
    return 0;
}
EOF

    mpiicx -O3 -xCORE-AVX512 -qopenmp "${DEMO_DIR}/hybrid_smoke.c" -o "${DEMO_DIR}/hybrid_smoke"
    mpirun -np "${SLURM_NTASKS}" "${DEMO_DIR}/hybrid_smoke"
fi

echo "End Time          : $(date)"
