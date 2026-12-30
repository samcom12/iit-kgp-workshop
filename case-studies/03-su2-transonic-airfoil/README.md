# Case Study 3: SU2 v8.2.0 ("Harrier") Compressible Transonic NACA 0012 CFD

End-to-end aerospace CFD benchmark, multi-node MPI strong scaling, Intel VTune 2024.2 / Intel APS MPI profiling, transonic drag-divergence polar, and automated visualization on **`rudra20pf-hpc`** (dual-socket Intel Xeon Gold 6240R, 48 Cascadelake cores/node, 192 GB RAM, 100 Gb/s InfiniBand `mlx5_0`, Lustre `/home`).

---

## 1. Environment & Solver Build

- **CFD Solver:** SU2 v8.2.0 ("Harrier", `+mpi`, Spack `cascadelake` target), loaded via:
  ```bash
  . /home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh
  spack load su2
  ```
- **MPI Runtime:** Intel oneAPI MPI 2021.18 (`I_MPI_FABRICS=shm:ofi`, `I_MPI_PIN=1`, `I_MPI_PIN_DOMAIN=core`, `I_MPI_PIN_ORDER=bunch`, `I_MPI_HYDRA_BOOTSTRAP=slurm`).
- **Profilers:** Intel VTune Profiler 2024.2 (`-collect hotspots -knob sampling-mode=sw`, `LC_ALL=C LANG=C`) and Intel Application Performance Snapshot (`aps --collection-mode=mpi` / `aps-report`).
- **SLURM Guardrails on `rudra20pf-hpc`:**
  - `debug` partition nodes default to `DefMemPerNode=20480` MB — every `.sbatch` script explicitly specifies `#SBATCH --mem=180G`.
  - Scaling jobs exclude high-memory `cbhm` nodes (`#SBATCH --exclude=cbhm[0001-0320]`) so all 4 nodes (`192` cores) run on homogeneous `cbcn` Cascadelake nodes.

---

## 2. Directory Structure

| Path | Purpose |
| :--- | :--- |
| [scripts/generate_naca0012_su2_mesh.py](scripts/generate_naca0012_su2_mesh.py) | Analytical sharp-TE NACA 0012 structured C-grid `.su2` mesh generator (`coarse` 40k, `medium` 111.6k, `fine` 288k quads) with Jacobian & angle checks |
| [configs/naca0012_transonic_euler.cfg](configs/naca0012_transonic_euler.cfg) | Baseline AGARD/NASA transonic Euler case ($M_\infty = 0.80$, $\alpha = 1.25^\circ$, Roe + MUSCL + Venkatakrishnan, FGMRES + ILU(0)) |
| [slurm/run_su2_naca0012.sbatch](slurm/run_su2_naca0012.sbatch) | Single/multi-node SU2 solver execution with auto mesh generation |
| [slurm/strong_scaling_su2.sbatch](slurm/strong_scaling_su2.sbatch) | 4-node strong scaling sweep across `4, 8, 16, 24, 48, 96, 192` MPI ranks on the `288,000`-cell fine mesh |
| [slurm/profile_su2_vtune_mpi.sbatch](slurm/profile_su2_vtune_mpi.sbatch) | Intel APS MPI + VTune 2024.2 `sampling-mode=sw` profiling across `JST+FGMRES`, `ROE+FGMRES`, and `ROE+BCGSTAB` |
| [slurm/mach_transonic_sweep.sbatch](slurm/mach_transonic_sweep.sbatch) | Freestream Mach sweep ($M_\infty \in [0.50, 0.95]$) capturing critical Mach, drag divergence, and aft shock migration |
| [scripts/visualize_su2.py](scripts/visualize_su2.py) | Pure-Python binary VTK/CSV visualization generator producing all 300-DPI figures |
| [results/baseline/](results/baseline/) | Baseline $M_\infty = 0.80$ `history.csv` and `surface_flow.csv` |
| [results/mach_sweep.csv](results/mach_sweep.csv) | Complete 9-point Mach sweep aerodynamic summary (`CL`, `CD`, `CMz`, `L/D`, `Cp_min`, `M_max`, `shock_xc`) |
| [results/scaling/su2_strong_scaling.csv](results/scaling/su2_strong_scaling.csv) | Observed multi-node strong scaling benchmark (`4..192` cores) |
| [results/profiling/](results/profiling/) | Solver comparison CSV, Intel VTune hotspot CSVs/summaries, and Intel APS MPI reports |
| [results/visualizations/](results/visualizations/) | Publication-grade PNG visualizations (`su2_mach_cp_shock.png`, `su2_drag_divergence_polar.png`, `su2_scaling_and_profiling.png`) |

> **Storage Hygiene:** Large transient `.su2` meshes (`~27 MiB`), `.vtu` volume dumps, `restart_flow.dat`, and raw VTune databases are cleaned after visualization; regenerate any mesh in `< 2.5 s` via `scripts/generate_naca0012_su2_mesh.py`.

---

## 3. NACA 0012 C-Grid Mesh Generation

The mesh generator constructs a single seamless C-grid using the exact analytical sharp-trailing-edge NACA 0012 profile ($y_t(1) = 0$) with farfield radius $R_{\infty} = 40c$ and exponentially-decayed Hermite normal blending (`0.28c` decay scale) for near-wall orthogonality and zero inverted cells:

| Preset | Quads (`NELEM`) | Nodes (`NPOIN`) | Airfoil Faces | Farfield Faces | Min Area | Interior Angles (deg) | Gen Time |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `coarse` | 40,000 | 40,420 | 240 | 600 | $1.675 \times 10^{-6}$ | `[30.62, 149.99]` | 0.32 s |
| `fine` | 288,000 | 289,100 | 640 | 1,560 | $1.957 \times 10^{-7}$ | `[30.88, 149.35]` | 2.23 s |

---

## 4. Transonic Validation ($M_\infty = 0.80$, $\alpha = 1.25^\circ$)

Executed via `slurm/run_su2_naca0012.sbatch` (SLURM Job `189233`, 1 `cbcn` node / 48 MPI ranks, `42.554 s` total walltime for 2,500 iterations on the 40,000-quad mesh):

- **Lift Coefficient ($C_L$):** `0.358298` (matches AGARD/NASA transonic NACA 0012 Euler reference range $0.34$–$0.37$)
- **Wave Drag Coefficient ($C_D$):** `0.023029` (`230.3` drag counts; $L/D = 15.56$)
- **Quarter-Chord Pitching Moment ($C_{Mz}$):** `0.041752`
- **Upper-Surface Normal Shock:** Sharp 1-cell jump at **$x/c = 0.640$** ($0.634 \to 0.646$), decelerating from local peak $M = 1.360$ ($C_{p,\min} = -1.1344$) to subsonic $M = 0.901$ ($C_p = -0.442$). Peak volume Mach $M_{\max} = 1.3785$.
- **Lower-Surface Sonic Pocket:** Mild supersonic bubble peaking at $M = 1.070$ ($C_p = -0.616$) near $x/c \approx 0.34$.

![Transonic NACA 0012 Mach Field, Surface Cp, and Convergence](results/visualizations/su2_mach_cp_shock.png)

---

## 5. Transonic Drag Divergence Sweep ($M_\infty \in [0.50, 0.95]$)

Executed via `slurm/mach_transonic_sweep.sbatch` (SLURM Job `190031`, 1 `cbcn` node / 48 MPI ranks, 2,500 iterations per Mach number on the 40,000-quad mesh; data in [results/mach_sweep.csv](results/mach_sweep.csv)):

| $M_\infty$ | Walltime (s) | $\log_{10}(\mathrm{RMS}[\rho])$ | $C_L$ | $C_D$ | $C_{Mz}$ | $L/D$ | $C_{p,\min}$ | Max Surf $M$ | Upper Shock $x/c$ |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **0.50** | 38.34 | -5.4859 | 0.175384 | 0.000008 | 0.002142 | 23,195.6 | -0.7124 | 0.6294 | — (subsonic) |
| **0.65** | 38.60 | -4.7648 | 0.210175 | 0.000067 | 0.001848 | 3,116.6 | -0.8539 | 0.9007 | — (subsonic) |
| **0.72** | 37.65 | -4.8609 | 0.248044 | 0.000555 | -0.000068 | 447.2 | -1.0826 | 1.1289 | 0.2790 |
| **0.76** | 40.24 | -4.6269 | 0.285614 | 0.006403 | 0.003428 | 44.6 | -1.1527 | 1.2640 | 0.4567 |
| **0.80** | 36.59 | -4.0338 | 0.358298 | 0.023029 | 0.041752 | 15.6 | -1.1344 | 1.3599 | 0.6404 |
| **0.82** | 38.39 | -3.7752 | 0.418844 | 0.037534 | 0.087731 | 11.2 | -1.1118 | 1.3981 | 0.7536 |
| **0.85** | 36.26 | -2.6412 | 0.451370 | 0.064672 | 0.154752 | 7.0 | -1.0646 | 1.4413 | 0.8849 |
| **0.90** | 36.43 | -3.6207 | 0.134512 | 0.116957 | 0.029039 | 1.15 | -0.9525 | 1.4845 | 0.9978 (TE) |
| **0.95** | 38.19 | -2.9429 | 0.117931 | 0.112254 | 0.024998 | 1.05 | -0.8245 | 1.4947 | 0.9978 (TE) |

**Physical Highlights:**
1. **Subsonic d'Alembert Limit ($M_\infty \le 0.65$):** Shock-free potential-like Euler flow exhibits essentially zero wave drag ($C_D = 8 \times 10^{-6}$ at $M=0.50$) and Prandtl-Glauert lift amplification ($0.175 \to 0.210$).
2. **Critical Mach & Drag Divergence ($M_{\text{crit}} \approx 0.70$, $M_{dd} \approx 0.76$):** The supersonic pocket forms by $M=0.72$ ($M_{\max} = 1.13$, $x_{\text{shock}}/c = 0.279$) and drives an exponential wave-drag surge from `5.6` counts ($M=0.72$) to `64.0` counts ($M=0.76$), `230.3` counts ($M=0.80$), and `646.7` counts ($M=0.85$).
3. **Shock Migration & Transonic Shock Stall ($M_\infty \ge 0.90$):** As $M_\infty$ rises from $0.72$ to $0.85$, the upper shock sweeps aft ($0.279 \to 0.885$), pushing $C_L$ up to `0.4514`. At $M=0.90$–$0.95$, both upper and lower shocks reach the trailing edge ($x/c \approx 1.0$) forming an oblique fishtail shock structure, collapsing $C_L$ to `0.1345` (`0.1179` at $M=0.95$) while $C_D$ exceeds `0.11`.

![SU2 Transonic Drag Divergence Polar and Mach Comparison](results/visualizations/su2_drag_divergence_polar.png)

---

## 6. Multi-Node MPI Strong Scaling (`4..192` Cores) & VTune / APS Profiling

### 6.1 Strong Scaling on 288,000-Quad Fine Mesh (`1..4` `cbcn` Nodes)

Executed via `slurm/strong_scaling_su2.sbatch` (SLURM Job `190019` on `cbcn[0703,0705,0709,0721]`, 200 fixed solver iterations, `OUTPUT_FILES=(SURFACE_CSV)` to isolate solver compute + MPI scaling; data in [results/scaling/su2_strong_scaling.csv](results/scaling/su2_strong_scaling.csv)):

| MPI Ranks | Nodes | PPN | Cells / Rank | End-to-End Wall (s) | Solver Compute (s) | Iter/s | M Cell-Iters/s | Wall Speedup | Solver Speedup | Solver Eff (%) |
| :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4** | 1 | 4 | 72,000 | 70.2861 | 68.2300 | 2.93 | 0.844 | 1.00x | 1.00x | 100.00% |
| **8** | 1 | 8 | 36,000 | 37.0725 | 35.4970 | 5.63 | 1.623 | 1.90x | 1.92x | 96.10% |
| **16** | 1 | 16 | 18,000 | 20.7427 | 19.3227 | 10.35 | 2.981 | 3.39x | 3.53x | 88.28% |
| **24** | 1 | 24 | 12,000 | 15.1017 | 13.6224 | 14.68 | 4.228 | 4.65x | 5.01x | 83.48% |
| **48** | 1 | 48 | 6,000 | 12.8804 | 10.9678 | 18.24 | 5.252 | 5.46x | 6.22x | 51.84% |
| **96** | 2 | 48 | 3,000 | 9.3989 | 6.4533 | 30.99 | 8.926 | 7.48x | 10.57x | 44.05% |
| **192** | 4 | 48 | 1,500 | 9.4834 | 4.6375 | 43.13 | 12.421 | 7.41x | **14.71x** | 30.65% |

**Scaling Analysis:**
- **Socket-Level Memory Saturation (`24 -> 48` cores):** Up to 24 ranks (single socket / half-populated channels), solver parallel efficiency stays high (**83.5%**). Populating all 48 cores on one node saturates DDR4 memory bandwidth during sparse `ILU(0)` and `MatrixVectorProduct` passes (`51.8%` efficiency).
- **Multi-Node InfiniBand Bandwidth Relief (`48 -> 96` ranks):** Scaling to 2 `cbcn` nodes doubles aggregate DRAM channels across 4 NUMA sockets, boosting solver throughput **1.70x** (`10.97 s -> 6.45 s`) over 100 Gb/s InfiniBand `shm:ofi`.
- **Amdahl Startup Ceiling at 192 Cores:** At 192 ranks (`1,500` cells/rank), solver compute time drops to **4.64 s** (`14.71x` speedup, `12.42 M cell-iters/s`), leaving `~4.85 s` of fixed ASCII mesh read + `ParMETIS` graph partitioning + `MPI_Init` dominating short 200-iteration walltime (`9.48 s`). Production runs of `2,500+` iterations amortize this startup cleanly.

### 6.2 Solver Comparison: Intel VTune 2024.2 & Intel APS MPI Profiling (`48` Ranks)

Executed via `slurm/profile_su2_vtune_mpi.sbatch` (SLURM Job `190005` on `cbcn0012`, 40,000-quad mesh, 600 iterations, 48 MPI ranks; data in [results/profiling/solver_comparison.csv](results/profiling/solver_comparison.csv)):

| Case | Flux | Krylov + Prec | Clean Wall (s) | Iter/s | Final $\log_{10}(\mathrm{RMS}[\rho])$ | $C_L$ | $C_D$ | APS MPI Time (%) | `MPI_Allreduce` (%) | MPI Imbalance (%) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jst_fgmres` | JST | FGMRES + ILU(0) | 10.0158 | 59.91 | -2.9743 | 0.343809 | 0.021474 | 55.65% | 42.70% | 40.86% |
| `roe_fgmres` | Roe | FGMRES + ILU(0) | 9.9202 | **60.48** | -3.2639 | 0.351842 | 0.023416 | 54.89% | 44.00% | 42.30% |
| `roe_bcgstab` | Roe | BiCGSTAB + ILU(0) | 10.6406 | 56.39 | **-3.6760** | 0.359007 | 0.023512 | **50.90%** | **40.19%** | **39.05%** |

**Profiler Findings (VTune `sampling-mode=sw` + APS):**
1. **Top Compute Kernels:** VTune rank-0 sampling identifies `CSysMatrix::ComputeILUPreconditioner` (`0.43`–`0.90 s`), `CSysMatrix::MatrixVectorProduct` (`0.24`–`0.67 s`), `CSysMatrix::BuildILUPreconditioner` (`0.20`–`0.35 s`), and SU2's SIMD-vectorized (`simd::Array<..., 8>`) `CRoeBase::ComputeFlux` / `CCenteredBase<CJSTScheme>::ComputeFlux` (`0.23`–`0.28 s`) as the dominant solver hotspots.
2. **`MPI_Allreduce` Krylov Bottleneck:** At `~833` cells/rank (`40k / 48`), Intel APS reveals `MPI_Allreduce` accounts for **76.73%–80.15% of all MPI time** (`40.19%–44.00%` of total elapsed time; `3,361,392`–`4,245,552` calls driven by Krylov dot-products and `ModGramSchmidt` orthogonalization in FGMRES).
3. **`FGMRES` vs `BiCGSTAB` Trade-off:** Switching to `BiCGSTAB` eliminates `ModGramSchmidt`, reducing `MPI_Allreduce` overhead (`44.0% -> 40.2%`) and reaching deeper 600-iteration convergence (`-3.68` vs `-3.26`), at the cost of extra ILU/SpMV sweeps per linear iteration (`56.4` vs `60.5 iter/s`).

![SU2 Multi-Node Strong Scaling and VTune/APS Profiling](results/visualizations/su2_scaling_and_profiling.png)

---

## 7. Quick-Start Reproduction

```bash
cd /home/nsmapplication/samirs/IIT_KGP/case-studies/03-su2-transonic-airfoil

# 1. Regenerate meshes manually (optional; .sbatch scripts auto-generate if absent)
python3 scripts/generate_naca0012_su2_mesh.py --mesh-level coarse --output meshes/naca0012_coarse.su2
python3 scripts/generate_naca0012_su2_mesh.py --mesh-level fine   --output meshes/naca0012_fine.su2

# 2. Submit baseline transonic case (M=0.80, AoA=1.25 deg)
sbatch slurm/run_su2_naca0012.sbatch

# 3. Submit 4-node strong scaling sweep (4..192 cores)
sbatch slurm/strong_scaling_su2.sbatch

# 4. Submit VTune + Intel APS profiling comparison
sbatch slurm/profile_su2_vtune_mpi.sbatch

# 5. Submit Mach transonic drag-divergence sweep (0.50..0.95)
sbatch slurm/mach_transonic_sweep.sbatch

# 6. Regenerate visualizations from CSV/VTU outputs
MPLCONFIGDIR=/tmp/mpl_$$ python3 scripts/visualize_su2.py
```
