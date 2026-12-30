# Reusable SLURM Templates (`rudra20pf-hpc`)

Drop-in, parameterized SLURM batch scripts tuned for **IIT Kharagpur Aerospace Engineering** workloads on **`rudra20pf-hpc`** (Rocky Linux 9.6, dual-socket Intel Xeon Gold 6240R 48-core Cascadelake nodes, 100 Gb/s InfiniBand, Lustre `/home` and `/scratch`).

Every script uses safe Bash defaults (`set -euo pipefail`), requests full-node memory explicitly (overriding the cluster `DefMemPerNode=20G` default), initializes Lmod when needed, and can be submitted **as-is** (`sbatch <script>`) or parameterized via `--export`.

---

## Script Catalog

| Template | Default Partition | Default Resources | Walltime | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| [01_single_node_openmp.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/01_single_node_openmp.sbatch) | `debug` | 1 node, 1 task, 48 CPUs | 00:30:00 | Single-node pure OpenMP with NUMA/core pinning (`OMP_PROC_BIND=close`) and built-in AVX-512 triad smoke test |
| [02_multi_node_mpi.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/02_multi_node_mpi.sbatch) | `debug` | 2 nodes, 96 ranks (48/node) | 00:30:00 | Multi-node pure Intel MPI (`I_MPI_FABRICS=shm:ofi`) over InfiniBand with built-in MPI `Allreduce` smoke test |
| [03_hybrid_mpi_openmp.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/03_hybrid_mpi_openmp.sbatch) | `debug` | 2 nodes, 2 tasks/node, 24 CPUs/task | 00:30:00 | Hybrid MPI+OpenMP matched to 2x24 Cascadelake NUMA sockets (`I_MPI_PIN_DOMAIN=omp`) |
| [04_openfoam_parallel.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/04_openfoam_parallel.sbatch) | `debug` | 2 nodes, 96 ranks (48/node) | 00:45:00 | Spack OpenFOAM v2512 end-to-end: `blockMesh` -> `decomposePar` (`scotch`) -> `mpirun <solver> -parallel` -> `reconstructPar` -> `foamToVTK` |
| [05_su2_parallel.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/05_su2_parallel.sbatch) | `debug` | 2 nodes, 96 ranks (48/node) | 00:45:00 | Spack SU2 v8.2.0 (`+mpi`) parallel CFD (`mpirun SU2_CFD <config.cfg>`) with optional `SU2_SOL` export |
| [06_vtune_advisor_profile.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/06_vtune_advisor_profile.sbatch) | `debug` | 1 node, 2 ranks x 24 threads | 00:45:00 | Intel MPI `I_MPI_STATS=ipm`, VTune 2024.2 (`sampling-mode=sw`, `LC_ALL=C`), and Advisor 2024.2 Survey/Roofline |
| [07_gpu_job.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/07_gpu_job.sbatch) | `gpu-debug` | 1 node, 2 GPUs, 16 CPUs | 00:30:00 | Dual-GPU `cbgpu` job (`--gres=gpu:2`) with NVHPC 25.11, `nvidia-smi dmon` logging, and CUDA triad check |
| [08_job_array_aoa_sweep.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/08_job_array_aoa_sweep.sbatch) | `terai` | `--array=0-6`, 10 nodes/task | 02:00:00 | 7-point Angle-of-Attack / Mach parametric sweep (SU2, OpenFOAM, or `demo` dry-run) |

---

## Quick Start & Customization

### 1. Submit as-is (Smoke Tests & Validation)
Templates `01`, `02`, `03`, `06`, `07`, and `08` (in `SWEEP_MODE=demo`) compile/run a lightweight validation kernel if no user solver is supplied:
```bash
mkdir -p logs
sbatch 01_single_node_openmp.sbatch
sbatch 02_multi_node_mpi.sbatch
sbatch 03_hybrid_mpi_openmp.sbatch
```

### 2. Override Solver or Case Parameters via `--export`
```bash
# Run your OpenMP binary
sbatch --export=ALL,APP_EXEC=./bin/euler_omp,APP_ARGS="wing.inp" 01_single_node_openmp.sbatch

# Run OpenFOAM v2512 rhoCentralFoam from a /scratch case directory
cd /scratch/$USER/naca0012_transonic
sbatch --export=ALL,CASE_DIR=$PWD,FOAM_SOLVER=rhoCentralFoam \
  /home/nsmapplication/samirs/IIT_KGP/slurm-templates/04_openfoam_parallel.sbatch

# Run SU2 in parallel
cd /scratch/$USER/su2_rae2822
sbatch --export=ALL,CASE_DIR=$PWD,SU2_CFG=turb_SA_RAE2822.cfg \
  /home/nsmapplication/samirs/IIT_KGP/slurm-templates/05_su2_parallel.sbatch

# Run only VTune + MPI stats (skip Advisor)
sbatch --export=ALL,APP_EXEC=./bin/solver_dbg,RUN_ADVISOR=0 06_vtune_advisor_profile.sbatch
```

### 3. Switching from Debug to Production Partitions
`rudra20pf-hpc` enforces strict QOS minimum node/CPU counts (`MinTRES`) and submit limits (`MaxSubmitPU`):

| Workload Scale | Partition | Min Nodes (Cores/GPUs) | Max Walltime | Max Jobs Running / Submitted |
| :--- | :--- | :--- | :--- | :--- |
| Quick test (CPU) | `debug` | 1 node (1–192 cores) | `01:00:00` | 2 / 4 |
| Production small (CPU) | `terai` | **10 nodes (480 cores)** | `24:00:00` | 8 / 16 |
| Production medium (CPU) | `shiwalik` | **51 nodes (2,448 cores)** | `24:00:00` | 2 / 4 |
| Production large (CPU) | `himachal` | **257 nodes (12,336 cores)** | `12:00:00` | 2 / 4 |
| High-memory 768 GB/node | `hm-small` | **10 nodes (480 cores)** | `12:00:00` | 4 / 6 |
| Quick test (GPU) | `gpu-debug` | 1 GPU (1–4 GPUs) | `01:00:00` | 2 / 4 |
| Production GPU | `gpu-small` | **5 nodes (10 GPUs, 240 CPUs)** | `24:00:00` | 4 / 8 |

> [!IMPORTANT]
> **Memory Default Trap (`DefMemPerNode=20480` MB):** All partitions default to **20 GiB/node** if `--mem` is omitted. Every template here explicitly sets `#SBATCH --mem=180G` (`cbcn`/`cbgpu` max) — change to `#SBATCH --mem=740G` when submitting to `hm-small` or `hm-large`.

> [!NOTE]
> **Why `08_job_array_aoa_sweep.sbatch` defaults to `terai`:** The `debug` QOS caps total submitted jobs at `MaxSubmitPU=4`, so submitting `--array=0-6` (7 tasks) to `debug` fails immediately with `QOSMaxSubmitJobPerUserLimit`. To test on `debug`, override at submission time with a 4-point subset:
> `sbatch --partition=debug --nodes=1 --time=00:30:00 --array=0-3 08_job_array_aoa_sweep.sbatch`

---

## Essential SLURM Commands

```bash
# Check partition availability and idle nodes
sinfo -s

# Check your queued/running jobs and pending reasons (e.g., QOSMinCpuNotSatisfied)
squeue -u $USER -o "%.10i %.12P %.16j %.8T %.10M %.5D %R"

# Validate job directives without actually submitting (dry-run)
sbatch --test-only 04_openfoam_parallel.sbatch

# Inspect full job parameters & allocated nodes
scontrol show job <JOBID>

# Cancel one job or a specific array task
scancel <JOBID>
scancel <JOBID>_3

# Check completed job accounting (walltime, max resident memory, CPU efficiency)
sacct -j <JOBID> --format=JobID,JobName%18,Partition,AllocCPUS,State,Elapsed,MaxRSS,TotalCPU

# Single-command CPU & memory efficiency summary after completion
seff <JOBID>
```

> [!WARNING]
> **Do not run solvers on login nodes.** Submit all compilation-heavy builds or simulations via `sbatch`/`salloc`. Keep active CFD meshes and transient outputs on `/scratch/$USER/` (and archive final results back to `/home` within **7 days**, as unaccessed files in `/scratch` are purged after 7 days).
