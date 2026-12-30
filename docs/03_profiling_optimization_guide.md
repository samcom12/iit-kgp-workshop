# Profiling & Optimization Guide for Aerospace CFD on `rudra20pf-hpc`

This guide covers end-to-end performance profiling using **Intel VTune Profiler 2024.2**, **Intel Advisor 2024.2**, and **Intel MPI Statistics (`I_MPI_STATS`)**, followed by practical CFD optimization patterns for dual-socket Xeon Gold 6240R (Cascadelake) nodes.

---

## 1. Cluster Setup & Verified Profiling Quirks

On `rudra20pf-hpc`, always initialize profiling jobs with these three cluster-specific rules:

1. **Fix the `vtune/2024.2` and `advisor/2024.2` Modulefile `bin64` Bug:**
   `/home/apps/modulefiles/vtune/2024.2` and `/home/apps/modulefiles/advisor/2024.2` resolve symlinks inside `etc/modulefiles/` using two `dirname` calls, adding `.../etc/modulefiles/bin64` (non-existent) to `PATH`. Always source the `vars.sh` scripts afterward if `vtune`/`advisor` are not found:
   ```bash
   module load intel_oneapi/2026.1 vtune/2024.2 advisor/2024.2
   command -v vtune   >/dev/null 2>&1 || source /home/apps/intel/2024/vtune/2024.2/vtune-vars.sh
   command -v advisor >/dev/null 2>&1 || source /home/apps/intel/2024/advisor/2024.2/advisor-vars.sh
   ```
2. **Force POSIX Locale (`LC_ALL=C LANG=C`):** Prevents locale-parsing errors in Intel 2024 CLI collection and report generation:
   ```bash
   export LC_ALL=C
   export LANG=C
   ```
3. **Compile with Optimization + Debug Symbols:** Keep full `-O3` vectorization while preserving function/line mappings:
   ```bash
   mpiicx -O3 -g -xCORE-AVX512 -qopenmp -fno-omit-frame-pointer solver.c -o solver_prof
   # Fortran:
   mpiifx -O3 -g -xCORE-AVX512 -qopenmp solver.f90 -o solver_prof
   ```

---

## 2. Step-by-Step Profiling Workflow

Use [06_vtune_advisor_profile.sbatch](file:///home/nsmapplication/samirs/IIT_KGP/slurm-templates/06_vtune_advisor_profile.sbatch) to run all three stages automatically on a `debug` compute node (`kernel.perf_event_paranoid = 2`).

### Step A: Intel MPI Communication Profiling (`I_MPI_STATS=ipm`)
Before attaching heavy binary profilers, measure MPI vs compute time ratio with minimal overhead:
```bash
export I_MPI_STATS=ipm
export I_MPI_STATS_SCOPE="coll,p2p"
export I_MPI_STATS_FILE="impi_stats_${SLURM_JOB_ID}.txt"

mpirun -np 96 ./solver_prof case.inp
```
**What to look for in `impi_stats_*.txt`:**
- High `MPI_Allreduce` or `MPI_Barrier` percentage (>20% of walltime): indicates load imbalance across mesh partitions or overly frequent global residual/CFL reductions.
- High `MPI_Waitall` / `MPI_Wait` percentage: indicates blocking halo communication or unequal boundary face counts per rank (`Scotch` weights).

### Step B: Intel VTune 2024.2 Hotspots (`sampling-mode=sw`)
Compute nodes set `kernel.perf_event_paranoid = 2` without unprivileged SEP hardware PMU drivers, so **user-mode software sampling (`-knob sampling-mode=sw`) is mandatory**:
```bash
# Single-node OpenMP or single-rank hotspot collection
vtune -collect hotspots -knob sampling-mode=sw \
      -result-dir vtune_hotspots -- ./solver_prof case.inp

# Multi-rank MPI hotspot collection (with MPI rank tagging)
mpirun -np 4 vtune -collect hotspots -knob sampling-mode=sw -trace-mpi \
      -result-dir vtune_mpi -- ./solver_prof case.inp

# Export terminal & CSV summaries (viewable without X11 GUI)
vtune -report summary  -result-dir vtune_hotspots -report-output vtune_summary.txt
vtune -report hotspots -result-dir vtune_hotspots -format=csv -csv-delimiter=comma \
      -report-output vtune_hotspots.csv
```

### Step C: Intel Advisor 2024.2 Survey & Roofline
Run Advisor on **1–2 MPI ranks** (instrumentation slows runtime 5–20x, so keep test iterations short, e.g., 10–20 solver timesteps):
```bash
# 1. Vectorization & loop survey
mpirun -np 1 advisor --collect=survey --project-dir=adv_proj -- ./solver_prof case.inp

# 2. FLOP & DRAM/Cache byte tripcounts
mpirun -np 1 advisor --collect=tripcounts --flop --project-dir=adv_proj -- ./solver_prof case.inp

# 3. Export self-contained interactive HTML Roofline + text survey
advisor --report=survey   --project-dir=adv_proj --report-output=advisor_survey.txt
advisor --report=roofline --project-dir=adv_proj --report-output=advisor_roofline.html
```
Download `advisor_roofline.html` via `scp` and open it locally in a browser:
- **Left of the DRAM/L3 ridge point (Arithmetic Intensity < ~6–10 FLOP/byte):** Memory-bandwidth bound (typical for sparse SpMV/GMRES, unstructured gradient reconstruction, and AoS layouts).
- **Below the Scalar Peak line at high AI:** Vectorization-inhibited (missing SIMD due to pointer aliasing, indirect indexing, or branching).

---

## 3. Common Aerospace CFD Bottlenecks & Fixes on Cascadelake

### 1. AoS vs SoA Memory Layout
Unstructured/structured solvers storing cell states as **Array of Structures (AoS)** (`struct Cell { double rho, rhou, rhov, rhow, E; } cells[N];`) force gather/scatter instructions and waste cache lines when a kernel only reads pressure or velocity.
- **Fix:** Convert hot field arrays to **Structure of Arrays (SoA)** (`double rho[N], rhou[N], ...;`) or AoSoA blocked by 8 doubles (matching a 512-bit AVX-512 ZMM register) and annotate non-overlapping pointers with `restrict` (C) or `-fno-alias` / `CONTIGUOUS` (Fortran).

### 2. AVX-512 Vectorization & Frequency Scaling
- Compile with `-O3 -xCORE-AVX512` and inspect compiler vectorization diagnostics with `-qopt-report=3 -qopt-report-phase=vec`.
- Resolve assumed dependencies using `#pragma omp simd` or `#pragma ivdep` on face-to-cell loops only after eliminating race conditions (e.g., coloring or face-grouped gather/scatter passes).
- **AVX-512 Turbo Trade-off:** On Xeon Gold 6240R, heavy 512-bit ZMM FMA execution lowers all-core turbo clocks compared to AVX2. Benchmark `-qopt-zmm-usage=high` vs `-qopt-zmm-usage=low` (default on some compilers) on your actual solver: memory-bound RANS solvers often run faster with `-qopt-zmm-usage=low` due to higher clock frequency, while compute-dense WENO/DG/spectral-element kernels win with `high`.

### 3. Dual-Socket NUMA Pinning & First-Touch
Each `cbcn` node has two 24-core NUMA sockets (`0–23` and `24–47`). Remote memory fetches across the UPI link cut bandwidth and add latency.
- **Hybrid MPI+OpenMP (`03_hybrid_mpi_openmp.sbatch`):** Run **2 MPI ranks/node x 24 threads/rank** with `I_MPI_PIN_DOMAIN=omp`, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`.
- **First-Touch Allocation:** Linux assigns physical DRAM pages to whichever socket first writes to them. Always initialize large arrays in a `#pragma omp parallel for schedule(static)` loop matching the compute schedule — never initialize on thread 0 serially before entering the parallel solver!

### 4. Non-Blocking Halo Exchange & Collective Reductions
- Replace synchronous `MPI_Sendrecv` halo exchanges with non-blocking `MPI_Irecv` -> `MPI_Isend` -> **interior cell flux computation** -> `MPI_Waitall` -> **boundary cell flux update**.
- In explicit Runge-Kutta or dual-time-stepping unsteady CFD, avoid calling `MPI_Allreduce` (for residual norms or min-$\Delta t$) every sub-iteration if it only needs to run every $k$ iterations.
