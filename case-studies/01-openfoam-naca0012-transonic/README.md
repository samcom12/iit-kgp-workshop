# Case Study 1: OpenFOAM v2512 Compressible Transonic Aerodynamics (NACA 0012)

This case study demonstrates a complete, production-style OpenFOAM v2512 aerodynamic HPC workflow on **rudra20pf-hpc** (`cbcn` dual-socket Intel Xeon Gold 6240R nodes, 48 cores/node, 100 Gb/s InfiniBand):

1. **High-resolution compressible CFD** (`rhoSimpleFoam`, steady-state RANS, `320,000` extruded hexahedral cells, $M_\infty = 0.75$, $\alpha = 4.0^\circ$ baseline).
2. **Parametric Angle-of-Attack sweep** ($\alpha = 0^\circ, 2^\circ, 4^\circ, 6^\circ, 8^\circ$) using reusable SLURM automation.
3. **Multi-node strong scaling study** across **4 to 192 MPI ranks (1 to 4 Cascadelake nodes)**.
4. **Profiler-assisted optimization**: Scotch vs. Hierarchical domain decomposition tuning, **Intel APS** MPI profiling across 48 ranks, and **Intel VTune 2024.2** CPU hotspots on Rank 0.
5. **Headless HPC visualization** via ParaView 6.2.0 (`pvbatch --mesa --backend llvmpipe`) and Matplotlib post-processing.

---

## Directory Layout

```
01-openfoam-naca0012-transonic/
├── case_setup/                  # OpenFOAM v2512 case dictionaries (blockMesh, extrudeMesh, fvSchemes, fvSolution, 0.orig/)
├── slurm/
│   ├── run_naca0012_parallel.sbatch     # 48-core baseline solver + reconstructPar + ParaView contour render
│   ├── strong_scaling_sweep.sbatch      # 4..192 core multi-node strong scaling sweep (4 nodes)
│   ├── profile_decompose_and_mpi.sbatch # Scotch vs hierarchical study + Intel APS MPI + VTune Rank-0 hotspots
│   └── aoa_sweep_array.sbatch           # Parametric AoA sweep (--array) producing results/aoa_polar.csv
├── scripts/
│   ├── parse_openfoam_logs.py           # Extracts residuals, forces, surface Cp, and execution metrics
│   ├── pv_render_naca0012.py            # Headless ParaView 6.2.0 Mach/sonic-line/streamlines + pressure render
│   └── visualize_openfoam.py            # Generates publication-grade aerodynamic & HPC scaling/profiling plots
└── results/
    ├── baseline_summary.json            # Baseline 48-core aerodynamic & solver telemetry (Job 190430)
    ├── aoa_polar.csv                    # Angle-of-Attack polar for 0..8 deg (Job 190506)
    ├── scaling/openfoam_strong_scaling.csv
    ├── profiling/                       # decomposition_comparison.csv, mpi_stats_summary.csv, vtune_hotspots_top.csv
    └── visualizations/                  # ParaView & Matplotlib figures shown below
```

---

## 1. Baseline Flow Physics & Headless ParaView Visualization (`M_inf = 0.75, AoA = 4.0°`)

Executed via `slurm/run_naca0012_parallel.sbatch` (Job `190430` on `cbcn0155`, 48 MPI ranks, Scotch decomposition, 800 SIMPLE iterations):

| Metric | Value | Notes |
|---|---:|---|
| Mesh cells | **320,000** | Extruded hex O-grid (`Max aspect ratio = 107.76`, `Max non-ortho = 36.51°`, `Max skewness = 0.417`) |
| Lift coefficient ($C_L$) | **0.472842** | Baseline transonic lifting condition |
| Drag coefficient ($C_D$) | **0.035842** | Includes wave drag from upper-surface supersonic pocket |
| Lift-to-drag ($L/D$) | **13.1925** | Pitching moment $C_m = 0.008151$ |
| Peak Mach ($Ma_{\max}$) | **3.8589** | (`p_max = 146,280.4 Pa`, `T_max = 383.35 K`) |
| Wall $y^+$ (min / avg / max) | `11.57 / 326.28 / 1873.92` | Coarse near-wall $y^+$ consistent with standard wall-function RANS |
| Solver ExecutionTime / WallTime | **50.41 s / 70.78 s** | `ClockTime = 66.0 s` across 48 ranks (800 iterations) |

![ParaView Mach & Pressure Contours](results/visualizations/naca0012_mach_pressure_contours.png)

![OpenFOAM Residuals, Cp, Force History & AoA Polar](results/visualizations/naca0012_cp_residuals_polar.png)

---

## 2. Parametric Angle-of-Attack Sweep (`0°` to `8°`)

Run via `slurm/aoa_sweep_array.sbatch` (Job `190506` on `cbcn0244`, 48 MPI ranks, 600 iterations per operating point):

| $\alpha$ (deg) | $C_L$ | $C_D$ | $L/D$ | $C_m$ | $Ma_{\max}$ | Wall $y^+_{\text{avg}}$ | Solver ExecTime (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.0** | 0.003435 | 0.007719 | 0.4451 | -0.001446 | 1.0823 | 106.33 | 40.800 |
| **2.0** | 0.218749 | 0.012754 | **17.1511** | 0.006204 | 1.2463 | 129.32 | 41.160 |
| **4.0** | 0.452122 | 0.029664 | 15.2413 | 0.010122 | 1.5575 | 177.96 | 35.990 |
| **6.0** | 0.622388 | 0.063126 | 9.8595 | 0.013397 | 3.9191 | 332.28 | 37.100 |
| **8.0** | 0.805143 | 0.116928 | 6.8858 | 0.011248 | 4.1384 | 310.32 | 36.010 |

- Symmetric NACA 0012 at $\alpha = 0^\circ$ recovers near-zero lift ($C_L = 0.0034$) and low baseline drag ($C_D = 0.0077$).
- Peak aerodynamic efficiency occurs at **$\alpha = 2^\circ$ ($L/D = 17.15$)** before shock-induced wave drag accelerates rapidly for $\alpha \ge 4^\circ$.

---

## 3. Multi-Node Strong Scaling & Profiler Analysis (`4` to `192` Cores)

### 3.1 Strong Scaling Sweep (`results/scaling/openfoam_strong_scaling.csv`)

Measured via `slurm/strong_scaling_sweep.sbatch` (Job `190431` across `cbcn[1957-1960]`, 320,000 cells, 400 iterations, disk writes disabled, Scotch):

| MPI Ranks | Nodes | Cells / Rank | ExecTime (s) | WallTime (s) | Throughput (cells·iter/s) | Speedup (vs 4c) | Parallel Eff. (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **4** | 1 | 80,000.0 | 201.410 | 205.65 | 635,519.6 | 1.000x | **100.00%** |
| **8** | 1 | 40,000.0 | 101.240 | 103.35 | 1,264,322.4 | 1.989x | **99.47%** |
| **16** | 1 | 20,000.0 | 53.340 | 55.43 | 2,399,700.0 | 3.776x | **94.40%** |
| **24** | 1 | 13,333.3 | 39.210 | 41.25 | 3,264,473.3 | 5.137x | **85.61%** |
| **48** | 1 | 6,666.7 | 28.420 | 38.75 | 4,503,870.5 | 7.087x | **59.06%** |
| **96** | 2 | 3,333.3 | 26.550 | 55.68 | 4,821,092.3 | 7.586x | 31.61% |
| **192** | 4 | 1,666.7 | **26.080** | 55.14 | **4,907,975.5** | **7.723x** | 16.09% |

### 3.2 Domain Decomposition Tuning (48 Cores, 300 Iters)

| Method | Processor Cut Faces | Min / Max Cells | Cell Imbalance (%) | Solver ExecTime (s) | WallTime (s) |
|---|---:|---|---:|---:|---:|
| `scotch` | 1,744 | 6,600 / 6,732 | 0.98% | 21.710 | 33.22 |
| `hierarchical_4x2x6` | **4,496** | 6,666 / 6,670 | 0.05% | **47.270** | 54.74 |
| **`hierarchical_8x1x6`** | **1,618** | 6,666 / 6,670 | **0.05%** | **19.130** | **26.46** |

> **Key Takeaway:** Splitting along the single-cell spanwise (`y`) direction in `hierarchical (4 2 6)` creates **4,496 cut faces** and slows the solver to `47.27 s`. Keeping `ny = 1` (`hierarchical (8 1 6)`) drops cut faces to **1,618** and speeds up execution to **19.13 s (2.47x faster than `4x2x6`, and 13% faster than `scotch`)**.

### 3.3 Intel APS MPI & VTune 2024.2 Profiling (48 Ranks, 300 Iters)

- **Intel APS MPI Profile (`aps --collection-mode=mpi`, Job `190439`):** Total rank-summed MPI time = **676.57 s** (`325,176,419` calls, `47.02%` imbalance):
  - `MPI_Allreduce`: **53.01%** (`358.62 s`, `30.64M` calls, `32.89%` imbalance) — driven by GAMG coarse-grid pressure projections and global convergence checks.
  - `MPI_Waitall`: **24.76%** (`167.52 s`, `18.85M` calls, `10.78%` imbalance) — halo synchronization stalls across processor faces.
  - `MPI_Init_thread`: `10.21%` (`69.07 s`), `MPI_Isend`: `6.89%` (`46.64 s`, `91.90M` calls), `MPI_Bcast`: `3.34%` (`22.60 s`).
- **Intel VTune 2024.2 (`-knob sampling-mode=sw`, Rank 0 of 48, Job `190078`):**
  - Top hotspots: `PMPI_Allreduce` (**13.11%**, `2.83 s`), `PMPI_Waitall` (**9.32%**, `2.01 s`), `fv::cellLimitedGrad::calcGrad` (**4.87%**), `GaussSeidelSmoother::smooth` (**4.21%**), `internal_Isend` (**4.12%**), `DICSmoother::smooth` (**4.11%**), `lduMatrix::Amul` (**3.71%**).
- **Scaling Diagnosis:** Once mesh partitioning drops below **~10,000 cells/rank** (`>= 48` ranks on a 320k mesh), `MPI_Allreduce` latency in GAMG dominates over local SpMV/smoother compute, capping speedup at `7.72x` on 192 cores. Larger production meshes (>= 2–5M cells) are required to saturate 4–10+ nodes.

![OpenFOAM Scaling, Decomposition & Profiling](results/visualizations/openfoam_scaling_and_profiling.png)

---

## 4. Cluster Lessons & Reproducibility Notes (`rudra20pf-hpc`)

1. **Spack + Intel MPI Fabric Selection:** Spack's `openfoam@2512` loads `libfabric@2.5.1` ahead of Intel MPI's internal `libfabric`, whose `mlx`/`psm3` provider probes segfault (`Signal 11`) on `cbcn` nodes during `MPI_Init`. Source `/home/apps/oneapi/2026.1/oneapi-vars.sh --force` after `spack load openfoam` and set `export FI_PROVIDER="verbs;ofi_rxm"` alongside `export I_MPI_FABRICS=shm:ofi`.
2. **SLURM Environment Hygiene:** Run `unset PYTHONPATH` before sourcing Spack (`setup-env.sh`) so login-node Python paths do not shadow Spack's internal Python modules on compute nodes.
3. **ParaView 6.2.0 Headless Rendering:** Run `pvbatch --mesa --backend llvmpipe` under `env -u LD_LIBRARY_PATH -u PYTHONPATH` to avoid `GLIBCXX_3.4.30` ABI clashes with Spack's `adios2`/`xrootd` libraries.
4. **OpenFOAM `foamDictionary` Macro Trap:** Modifying macro `Uinlet` alone expands the *previous* `$Uinlet` value inside `internalField` and `boundaryField`. Always update `Uinlet`, `internalField`, `boundaryField/freestream/freestreamValue`, and `boundaryField/freestream/value` explicitly in AoA sweeps (already implemented in `slurm/aoa_sweep_array.sbatch`).

---

## How to Reproduce

```bash
cd case-studies/01-openfoam-naca0012-transonic

# 1. Baseline 48-core run + ParaView contour render (~3 min)
sbatch slurm/run_naca0012_parallel.sbatch

# 2. Multi-node strong scaling across 4..192 cores (~11 min)
sbatch slurm/strong_scaling_sweep.sbatch

# 3. Domain decomposition tuning + Intel APS MPI + VTune profiling (~8 min)
sbatch slurm/profile_decompose_and_mpi.sbatch

# 4. Parametric Angle-of-Attack polar (use <=4 elements on debug, or terai in production)
sbatch --array=0-3%2 slurm/aoa_sweep_array.sbatch
sbatch --array=4     slurm/aoa_sweep_array.sbatch

# 5. Regenerate Matplotlib charts locally
MPLCONFIGDIR=/tmp/mpl_$USER /usr/bin/python3 scripts/visualize_openfoam.py
```
