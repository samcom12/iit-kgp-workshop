#!/bin/bash
#===============================================================================
# 07_gpu_job.sbatch
# GPU compute batch template for rudra20pf-hpc (cbgpu nodes: 48 CPUs + 2 GPUs)
#
# Partition selection:
#   - gpu-debug   : 1-4 GPUs,   MaxWall 01:00:00 (default here; ready to submit as-is)
#   - gpu-small   : 10-50 GPUs, MaxWall 24:00:00 -> --nodes=5  --gres=gpu:2
#   - gpu-large   : 52-200 GPUs,MaxWall 12:00:00 -> --nodes=26 --gres=gpu:2
#   - gpu-massive : 202-400 GPUs,MaxWall 06:00:00 -> --nodes=101 --gres=gpu:2
#
# Usage:
#   sbatch 07_gpu_job.sbatch
#   sbatch --export=ALL,APP_EXEC=./bin/my_cuda_solver,APP_ARGS="case.inp" 07_gpu_job.sbatch
#===============================================================================

#SBATCH --job-name=gpu_aero
#SBATCH --partition=gpu-debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2          # 1 MPI rank / launcher task per GPU
#SBATCH --cpus-per-task=8            # Cluster DefCpuPerGPU=5; 8 CPUs/GPU leaves headroom
#SBATCH --gres=gpu:2                 # Request both GPUs on cbgpu node
#SBATCH --mem=180G                   # Request full node RAM (DefMemPerNode=20G)
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# #SBATCH -A <your_account>          # Uncomment/set if required (check: sacctmgr show assoc user=$USER)

set -euo pipefail

#-------------------------------------------------------------------------------
# User Configuration
#-------------------------------------------------------------------------------
WORK_DIR="${WORK_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
APP_EXEC="${APP_EXEC:-}"             # Path to CUDA/OpenACC/GPU-MPI executable; empty runs CUDA/NVHPC check
APP_ARGS="${APP_ARGS:-}"
NVHPC_MODULE="${NVHPC_MODULE:-nvhpc/25.11}"  # Or nvhpc-hpcx-cuda13/25.11 for CUDA-aware HPC-X MPI
GPU_MONITOR_INTERVAL="${GPU_MONITOR_INTERVAL:-2}"

mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

#-------------------------------------------------------------------------------
# Load NVIDIA HPC SDK / CUDA Toolchain
#-------------------------------------------------------------------------------
if ! command -v module >/dev/null 2>&1; then
    [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh
fi
module purge
module load "${NVHPC_MODULE}"

echo "============================================================"
echo "Job ID              : ${SLURM_JOB_ID:-local}"
echo "Node                : $(hostname)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "NVHPC_ROOT          : ${NVHPC_ROOT:-unset}"
echo "Compiler / NVCC     : $(command -v nvcc || true)"
echo "Start Time          : $(date)"
echo "============================================================"

# Log GPU model, memory, driver, and NVLink/PCIe topology
nvidia-smi -L
nvidia-smi topo -m || true

#-------------------------------------------------------------------------------
# Background GPU Telemetry Monitor (cleaned up automatically on exit)
#-------------------------------------------------------------------------------
DMON_LOG="${WORK_DIR}/logs/gpu_dmon_${SLURM_JOB_ID:-local}.log"
DMON_PID=""
cleanup() {
    if [ -n "${DMON_PID}" ] && kill -0 "${DMON_PID}" 2>/dev/null; then
        kill "${DMON_PID}" 2>/dev/null || true
        wait "${DMON_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

nvidia-smi dmon -s pucvmet -d "${GPU_MONITOR_INTERVAL}" -o TD > "${DMON_LOG}" 2>&1 &
DMON_PID=$!

#-------------------------------------------------------------------------------
# Execution (user GPU binary or built-in CUDA device/SAXPY smoke test)
#-------------------------------------------------------------------------------
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

if [ -n "${APP_EXEC}" ]; then
    if [ ! -x "${APP_EXEC}" ]; then
        echo "ERROR: APP_EXEC='${APP_EXEC}' does not exist or is not executable." >&2
        exit 1
    fi
    # For single-node multi-GPU OpenMP/CUDA binaries, launch directly; for GPU-MPI, use mpirun
    if [ "${SLURM_JOB_NUM_NODES:-1}" -gt 1 ] || [ "${USE_MPIRUN:-0}" -eq 1 ]; then
        # shellcheck disable=SC2086
        mpirun -np "${SLURM_NTASKS}" "${APP_EXEC}" ${APP_ARGS}
    else
        # shellcheck disable=SC2086
        "${APP_EXEC}" ${APP_ARGS}
    fi
else
    echo "INFO: APP_EXEC not set — compiling and running CUDA multi-GPU smoke test."
    DEMO_DIR="${WORK_DIR}/.gpu_smoke_${SLURM_JOB_ID:-$$}"
    mkdir -p "${DEMO_DIR}"

    cat << 'EOF' > "${DEMO_DIR}/gpu_smoke.cu"
#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>

__global__ void saxpy_kernel(size_t n, double a, const double *x, double *y) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) y[idx] = a * x[idx] + y[idx];
}

int main(void) {
    int ndev = 0;
    cudaError_t err = cudaGetDeviceCount(&ndev);
    if (err != cudaSuccess || ndev == 0) {
        fprintf(stderr, "No CUDA devices visible: %s\n", cudaGetErrorString(err));
        return 1;
    }
    const size_t n = 32ULL * 1024ULL * 1024ULL;
    for (int d = 0; d < ndev; ++d) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, d);
        cudaSetDevice(d);
        double *d_x = nullptr, *d_y = nullptr;
        cudaMalloc(&d_x, n * sizeof(double));
        cudaMalloc(&d_y, n * sizeof(double));
        cudaMemset(d_x, 0, n * sizeof(double));
        cudaMemset(d_y, 0, n * sizeof(double));

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        saxpy_kernel<<<(n + 255) / 256, 256>>>(n, 2.5, d_x, d_y);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        double bw_gbs = (3.0 * n * sizeof(double)) / (ms * 1.0e6);
        printf("GPU %d: %s (SM %d.%d, %.1f GB VRAM) | FP64 Triad BW=%.1f GB/s\n",
               d, prop.name, prop.major, prop.minor,
               prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), bw_gbs);

        cudaEventDestroy(start); cudaEventDestroy(stop);
        cudaFree(d_x); cudaFree(d_y);
    }
    return 0;
}
EOF

    SM_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '.')"
    nvcc -O3 -arch="sm_${SM_CAP:-80}" "${DEMO_DIR}/gpu_smoke.cu" -o "${DEMO_DIR}/gpu_smoke"
    "${DEMO_DIR}/gpu_smoke"
    rm -rf "${DEMO_DIR}"
fi

echo "GPU Telemetry Log: ${DMON_LOG}"
echo "End Time         : $(date)"
