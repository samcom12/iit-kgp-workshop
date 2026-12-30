#!/bin/bash
#===============================================================================
# 01_single_node_openmp.sbatch
# Reusable single-node pure OpenMP batch script for rudra20pf-hpc
#
# Target hardware : Dual-socket Intel Xeon Gold 6240R (Cascadelake)
#                   2 sockets x 24 cores = 48 physical cores, 192 GB RAM (cbcn)
# Default queue   : debug (1 node, 48 threads, max 1 hr) -> ready to run as-is
#
# Production switch (edit #SBATCH lines below before running >1 hr or >192 GB):
#   - High-memory 768 GB node (single node cannot use terai; use hm-small >=10 nodes
#     if scaling out, or debug for <=1 hr single-node testing on cbcn/cbhm):
#     Note: On rudra20pf-hpc, terai/hm-small enforce MinTRES node=10 (480 cores).
#     Use debug (MaxWall 01:00:00) for 1-node OpenMP runs up to 192 GB RAM.
#
# Usage:
#   sbatch 01_single_node_openmp.sbatch
#   sbatch --export=ALL,APP_EXEC=./bin/my_omp_solver,APP_ARGS="case.inp" 01_single_node_openmp.sbatch
#===============================================================================

#SBATCH --job-name=omp_aero
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=180G                   # Cluster DefMemPerNode is 20G; request full node RAM (Max 180G on cbcn)
#SBATCH --time=00:30:00              # debug MaxWall = 01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# #SBATCH -A <your_account>          # Uncomment/set if you have multiple SLURM accounts (check: sacctmgr show assoc user=$USER)

set -euo pipefail

#-------------------------------------------------------------------------------
# User Configuration (override via environment or edit defaults here)
#-------------------------------------------------------------------------------
WORK_DIR="${WORK_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
APP_EXEC="${APP_EXEC:-}"             # Path to your OpenMP executable; empty runs built-in AVX-512 smoke test
APP_ARGS="${APP_ARGS:-}"
OMP_THREADS="${OMP_THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
OMP_STACK="${OMP_STACK:-64M}"        # Increase if large Fortran/C automatic arrays overflow thread stacks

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
# OpenMP & Dual-Socket Cascadelake NUMA Affinity
#-------------------------------------------------------------------------------
export OMP_NUM_THREADS="${OMP_THREADS}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export OMP_STACKSIZE="${OMP_STACK}"
export KMP_AFFINITY="granularity=fine,compact,1,0"
# Tip: For memory-bound codes without parallel first-touch initialization, try:
#   numactl --interleave=all "${APP_EXEC}" ${APP_ARGS}

echo "============================================================"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Node           : $(hostname)"
echo "Partition      : ${SLURM_JOB_PARTITION:-N/A}"
echo "Work Dir       : ${WORK_DIR}"
echo "OMP_NUM_THREADS: ${OMP_NUM_THREADS}"
echo "OMP_PROC_BIND  : ${OMP_PROC_BIND} (OMP_PLACES=${OMP_PLACES})"
echo "Compiler       : $(command -v icx)"
echo "Start Time     : $(date)"
echo "============================================================"

#-------------------------------------------------------------------------------
# Execution (user solver or built-in OpenMP AVX-512 sanity check)
#-------------------------------------------------------------------------------
if [ -n "${APP_EXEC}" ]; then
    if [ ! -x "${APP_EXEC}" ]; then
        echo "ERROR: APP_EXEC='${APP_EXEC}' does not exist or is not executable." >&2
        exit 1
    fi
    # shellcheck disable=SC2086
    "${APP_EXEC}" ${APP_ARGS}
else
    echo "INFO: APP_EXEC not set — compiling and running built-in OpenMP AVX-512 smoke test."
    DEMO_DIR="${WORK_DIR}/.omp_smoke_${SLURM_JOB_ID:-$$}"
    mkdir -p "${DEMO_DIR}"
    trap 'rm -rf "${DEMO_DIR}"' EXIT

    cat << 'EOF' > "${DEMO_DIR}/omp_smoke.c"
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>

int main(void) {
    const size_t n = 64ULL * 1000000ULL;
    const int niter = 20;
    double *a = (double *)aligned_alloc(64, n * sizeof(double));
    double *b = (double *)aligned_alloc(64, n * sizeof(double));
    double *c = (double *)aligned_alloc(64, n * sizeof(double));
    if (!a || !b || !c) return 1;

    /* Parallel first-touch initialization distributes pages across both NUMA sockets */
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        a[i] = 1.0;
        b[i] = 2.0;
        c[i] = 0.0;
    }

    double t0 = omp_get_wtime();
    for (int it = 0; it < niter; ++it) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            c[i] = a[i] + 1.001 * b[i];
        }
    }
    double elapsed = omp_get_wtime() - t0;
    double gb_moved = (3.0 * (double)n * sizeof(double) * niter) / 1.0e9;

    printf("Threads=%d | Time=%.4f s | Effective STREAM Triad BW=%.2f GB/s | c[0]=%.4f\n",
           omp_get_max_threads(), elapsed, gb_moved / elapsed, c[0]);

    free(a); free(b); free(c);
    return 0;
}
EOF

    icx -O3 -xCORE-AVX512 -qopenmp "${DEMO_DIR}/omp_smoke.c" -o "${DEMO_DIR}/omp_smoke"
    "${DEMO_DIR}/omp_smoke"
fi

echo "End Time       : $(date)"
