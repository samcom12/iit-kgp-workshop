#!/bin/bash
#===============================================================================
# 06_vtune_advisor_profile.sbatch
# Intel VTune 2024.2 + Intel Advisor 2024.2 + Intel MPI I_MPI_STATS profiling
#
# Cluster-verified settings for rudra20pf-hpc:
#   - VTune 2024.2 hotspots MUST use '-knob sampling-mode=sw' (compute nodes set
#     kernel.perf_event_paranoid=2, blocking unprivileged HW/SEP PMU sampling).
#   - Always export LC_ALL=C and LANG=C to prevent Intel 2024 CLI locale crashes.
#   - Modulefiles /home/apps/modulefiles/{vtune,advisor}/2024.2 resolve symlinks
#     with an extra '/etc/modulefiles' path component; this script automatically
#     sources vtune-vars.sh and advisor-vars.sh if 'vtune'/'advisor' is not on PATH.
#
# Usage:
#   sbatch 06_vtune_advisor_profile.sbatch
#   sbatch --export=ALL,APP_EXEC=./bin/my_cfd_app,APP_ARGS="case.inp" 06_vtune_advisor_profile.sbatch
#===============================================================================

#SBATCH --job-name=profile_cfd
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G                   # Request full cbcn RAM (DefMemPerNode=20G)
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# #SBATCH -A <your_account>          # Uncomment/set if required (check: sacctmgr show assoc user=$USER)

set -euo pipefail

#-------------------------------------------------------------------------------
# User Configuration
#-------------------------------------------------------------------------------
WORK_DIR="${WORK_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
APP_EXEC="${APP_EXEC:-}"             # Path to executable compiled with -g -O3; empty builds demo kernel
APP_ARGS="${APP_ARGS:-}"

RUN_IMPI_STATS="${RUN_IMPI_STATS:-1}"
RUN_VTUNE="${RUN_VTUNE:-1}"
RUN_ADVISOR="${RUN_ADVISOR:-1}"

ADV_RANKS="${ADV_RANKS:-1}"          # Keep Advisor to 1-2 ranks to limit instrumentation overhead
PROF_OUT="${PROF_OUT:-${WORK_DIR}/profiling_results_${SLURM_JOB_ID:-local}}"

mkdir -p "${WORK_DIR}/logs" "${PROF_OUT}"
cd "${WORK_DIR}"

#-------------------------------------------------------------------------------
# Environment, Locale, and Module/Vars Initialization
#-------------------------------------------------------------------------------
if ! command -v module >/dev/null 2>&1; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
fi
module purge
module load intel_oneapi/2026.1
module load vtune/2024.2
module load advisor/2024.2

# Work around symlink-depth bug in /home/apps/modulefiles/{vtune,advisor}/2024.2
set +u
if ! command -v vtune >/dev/null 2>&1; then
    [ -f /home/apps/intel/2024/vtune/2024.2/vtune-vars.sh ] && source /home/apps/intel/2024/vtune/2024.2/vtune-vars.sh
fi
if ! command -v advisor >/dev/null 2>&1; then
    [ -f /home/apps/intel/2024/advisor/2024.2/advisor-vars.sh ] && source /home/apps/intel/2024/advisor/2024.2/advisor-vars.sh
fi
set -u

export LC_ALL=C
export LANG=C

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-24}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=omp
export I_MPI_HYDRA_BOOTSTRAP=slurm

for tool in vtune advisor mpirun; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "ERROR: Required profiling tool '${tool}' not found in PATH." >&2
        exit 1
    fi
done

#-------------------------------------------------------------------------------
# Prepare Target Binary (user binary or inline AVX-512 CFD flux demo)
#-------------------------------------------------------------------------------
CLEANUP_DEMO=0
if [ -n "${APP_EXEC}" ]; then
    if [ ! -x "${APP_EXEC}" ]; then
        echo "ERROR: APP_EXEC='${APP_EXEC}' does not exist or is not executable." >&2
        exit 1
    fi
    TARGET_BIN="${APP_EXEC}"
else
    echo "INFO: APP_EXEC not set — compiling inline CFD flux-kernel demo with debug symbols (-g -O3)."
    DEMO_DIR="${WORK_DIR}/.prof_demo_${SLURM_JOB_ID:-$$}"
    mkdir -p "${DEMO_DIR}"
    CLEANUP_DEMO=1
    trap '[ "${CLEANUP_DEMO}" -eq 1 ] && rm -rf "${DEMO_DIR}"' EXIT

    cat << 'EOF' > "${DEMO_DIR}/cfd_flux_demo.c"
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static void compute_roe_flux_kernel(size_t ncells, const double *restrict rho,
                                    const double *restrict u, const double *restrict p,
                                    double *restrict res) {
    const double gamma = 1.4;
    #pragma omp parallel for schedule(static)
    for (size_t i = 1; i < ncells - 1; ++i) {
        double cL = sqrt(gamma * p[i - 1] / rho[i - 1]);
        double cR = sqrt(gamma * p[i + 1] / rho[i + 1]);
        double smax = fmax(fabs(u[i - 1]) + cL, fabs(u[i + 1]) + cR);
        double fL = rho[i - 1] * u[i - 1] * u[i - 1] + p[i - 1];
        double fR = rho[i + 1] * u[i + 1] * u[i + 1] + p[i + 1];
        double dU = rho[i + 1] * u[i + 1] - rho[i - 1] * u[i - 1];
        res[i] = -0.5 * ((fR - fL) - smax * dU);
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const size_t ncells = 4000000ULL;
    const int nsteps = 40;
    double *rho = (double *)aligned_alloc(64, ncells * sizeof(double));
    double *u   = (double *)aligned_alloc(64, ncells * sizeof(double));
    double *p   = (double *)aligned_alloc(64, ncells * sizeof(double));
    double *res = (double *)aligned_alloc(64, ncells * sizeof(double));

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < ncells; ++i) {
        rho[i] = 1.225;
        u[i]   = 250.0 + 0.001 * (double)(i % 100);
        p[i]   = 101325.0;
        res[i] = 0.0;
    }

    double t0 = MPI_Wtime();
    for (int s = 0; s < nsteps; ++s) {
        compute_roe_flux_kernel(ncells, rho, u, p, res);
        double local_norm = res[ncells / 2];
        double global_norm = 0.0;
        MPI_Allreduce(&local_norm, &global_norm, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        u[ncells / 2] += 1.0e-12 * global_norm;
    }
    double dt = MPI_Wtime() - t0;
    if (rank == 0) {
        printf("CFD Flux Demo: ranks=%d, threads=%d, steps=%d, elapsed=%.3f s\n",
               size, omp_get_max_threads(), nsteps, dt);
    }

    free(rho); free(u); free(p); free(res);
    MPI_Finalize();
    return 0;
}
EOF

    mpiicx -g -O3 -xCORE-AVX512 -qopenmp -fno-omit-frame-pointer \
        "${DEMO_DIR}/cfd_flux_demo.c" -o "${DEMO_DIR}/cfd_flux_demo" -lm
    TARGET_BIN="${DEMO_DIR}/cfd_flux_demo"
fi

echo "============================================================"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Node           : $(hostname)"
echo "VTune          : $(vtune --version | head -n 1)"
echo "Advisor        : $(advisor --version | head -n 1)"
echo "Target Binary  : ${TARGET_BIN}"
echo "Results Dir    : ${PROF_OUT}"
echo "Start Time     : $(date)"
echo "============================================================"

#-------------------------------------------------------------------------------
# Phase 1: Intel MPI Statistics (I_MPI_STATS=ipm)
#-------------------------------------------------------------------------------
if [ "${RUN_IMPI_STATS}" -eq 1 ]; then
    echo "[Phase 1] Running Intel MPI communication profiling (I_MPI_STATS=ipm)..."
    export I_MPI_STATS=ipm
    export I_MPI_STATS_SCOPE="coll,p2p"
    export I_MPI_STATS_FILE="${PROF_OUT}/impi_stats.txt"
    # shellcheck disable=SC2086
    mpirun -np "${SLURM_NTASKS}" "${TARGET_BIN}" ${APP_ARGS}
    unset I_MPI_STATS I_MPI_STATS_SCOPE I_MPI_STATS_FILE
    echo "MPI stats written to: ${PROF_OUT}/impi_stats.txt"
fi

#-------------------------------------------------------------------------------
# Phase 2: Intel VTune 2024.2 Software Hotspots (-knob sampling-mode=sw)
#-------------------------------------------------------------------------------
if [ "${RUN_VTUNE}" -eq 1 ]; then
    echo "[Phase 2] Collecting VTune 2024.2 Hotspots (sampling-mode=sw)..."
    VTUNE_RES="${PROF_OUT}/vtune_hotspots"
    # Per-rank VTune collection across MPI ranks (-trace-mpi links MPI rank metadata)
    # shellcheck disable=SC2086
    mpirun -np "${SLURM_NTASKS}" \
        vtune -collect hotspots -knob sampling-mode=sw -trace-mpi \
              -result-dir "${VTUNE_RES}" -- "${TARGET_BIN}" ${APP_ARGS}

    # Export text & CSV summaries for offline/terminal inspection (no GUI needed)
    for rdir in "${VTUNE_RES}"*; do
        [ -d "${rdir}" ] || continue
        rbase="$(basename "${rdir}")"
        vtune -report summary -result-dir "${rdir}" \
              -report-output "${PROF_OUT}/${rbase}_summary.txt" || true
        vtune -report hotspots -result-dir "${rdir}" -format=csv -csv-delimiter=comma \
              -report-output "${PROF_OUT}/${rbase}_hotspots.csv" || true
    done
fi

#-------------------------------------------------------------------------------
# Phase 3: Intel Advisor 2024.2 Survey + FLOP Tripcounts (Roofline)
#-------------------------------------------------------------------------------
if [ "${RUN_ADVISOR}" -eq 1 ]; then
    echo "[Phase 3] Collecting Intel Advisor Survey & Roofline (ranks=${ADV_RANKS})..."
    ADV_DIR="${PROF_OUT}/advisor_roofline"
    # Use fewer threads/ranks for Advisor instrumentation speed if desired; here we use 1 rank
    # shellcheck disable=SC2086
    mpirun -np "${ADV_RANKS}" \
        advisor --collect=survey --project-dir="${ADV_DIR}" -- "${TARGET_BIN}" ${APP_ARGS}
    # shellcheck disable=SC2086
    mpirun -np "${ADV_RANKS}" \
        advisor --collect=tripcounts --flop --project-dir="${ADV_DIR}" -- "${TARGET_BIN}" ${APP_ARGS}

    advisor --report=survey --project-dir="${ADV_DIR}" \
            --report-output="${PROF_OUT}/advisor_survey.txt" || true
    advisor --report=roofline --project-dir="${ADV_DIR}" \
            --report-output="${PROF_OUT}/advisor_roofline.html" || true
fi

echo "============================================================"
echo "Profiling completed at $(date)"
echo "Inspect reports under: ${PROF_OUT}"
echo "============================================================"
