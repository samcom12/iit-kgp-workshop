# Aeronautical & Aerospace HPC Workshop — `rudra20pf-hpc` (IIT Kharagpur)

A complete, live-verified repository of **reusable SLURM templates**, **Spack-installed aerospace CFD solvers**, **profiler-assisted optimization workflows** (Intel VTune 2024.2, Intel Advisor 2024.2 Roofline, Intel APS), **multi-node scaling benchmarks** (up to 192 cores across 4 Cascadelake nodes), **ParaView / Matplotlib visualizations**, and a **workshop presentation deck** (`.pptx` + `.pdf`) built for aeronautical and aerospace research scholars.

All benchmarks, profiler reports, scaling sweeps, flow visualizations, and Spack installations in this repository were executed and verified directly on **`rudra20pf-hpc`** (`cbcn` dual-socket Intel Xeon Gold 6240R nodes, 48 cores/node, 192 GB RAM, 100 Gb/s Mellanox InfiniBand, Lustre storage).

---

## Repository Structure

| Directory | Contents | Highlights |
|---|---|---|
| [`slurm-templates/`](slurm-templates/README.md) | 8 drop-in reusable `.sbatch` scripts | OpenMP, multi-node MPI, Hybrid `2x24`, OpenFOAM v2512, SU2 v8.2.0, VTune/Advisor/APS, GPU, AoA/Mach Job Array (`bash -n` & `sbatch --test-only` validated) |
| [`docs/`](docs/01_cluster_architecture.md) | 4 cluster & tooling guides | Architecture/QOS guardrails, Spack `cascadelake` stack (`su2@8.2.0+mpi` installed), profiling playbook, headless `pvbatch --mesa` visualization |
| [`case-studies/01-openfoam-naca0012-transonic/`](case-studies/01-openfoam-naca0012-transonic/README.md) | **OpenFOAM v2512** NACA 0012 Transonic CFD | 320k extruded hex mesh ($M=0.75$, $\alpha=0^\circ\text{--}8^\circ$), 4–192 core strong scaling, Scotch vs Hierarchical `8x1x6` (`2.47x` speedup vs `4x2x6`), APS MPI & VTune profiling, ParaView contours |
| [`case-studies/02-profiler-guided-cfd-optimization/`](case-studies/02-profiler-guided-cfd-optimization/README.md) | **AeroEuler2D** Mach 3.0 Forward-Facing Step | 4-stage C++/MPI+OpenMP optimization (`v0 -> v3`): **4.74x** 1-node speedup (`388.3 MC/s`), `95.5%` AVX-512, **1,241.1 MC/s / 695.0 GFLOP/s** (`94.0%` parallel eff. on 192 cores) |
| [`case-studies/03-su2-transonic-airfoil/`](case-studies/03-su2-transonic-airfoil/README.md) | **SU2 v8.2.0 ("Harrier")** NACA 0012 Euler | Spack `su2@8.2.0+mpi` build, $M=0.80, \alpha=1.25^\circ$ shock ($C_L=0.3583$, $x_s/c=0.640$), 9-point $M=0.50\text{--}0.95$ drag divergence sweep, 4–192c scaling (`14.71x`) |
| [`presentation/`](presentation/generate_presentation.py) | 14-slide Workshop Presentation | Synchronized [`IIT_KGP_Aeronautical_HPC_Workshop.pptx`](presentation/IIT_KGP_Aeronautical_HPC_Workshop.pptx) and [`.pdf`](presentation/IIT_KGP_Aeronautical_HPC_Workshop.pdf) built programmatically from live CSV/JSON outputs |

---

## Live Benchmark Summary Across All Three Case Studies

| Case Study | Solver & Physics | Mesh / Scale | 1-Node (48c) Measured | 4-Node (192c) Measured | Profiler Insight & Key Optimization |
|---|---|---|---|---|---|
| **Case Study 1** | **OpenFOAM v2512** `rhoSimpleFoam` (NACA 0012, $M=0.75$) | 320,000 hex cells | `50.41 s` (800 iters, $\alpha=4^\circ$: $C_L=0.4728, C_D=0.0358, L/D=13.19$); AoA polar peak $L/D=17.15$ at $2^\circ$ | `26.08 s` (400 iters, `7.723x` vs 4c, `16.09%` eff., 4.91M cell-it/s) | `hierarchical (8 1 6)` cuts proc faces `4,496 -> 1,618` (`2.47x` faster than `4x2x6`); APS shows `MPI_Allreduce = 53.01%` |
| **Case Study 2** | **AeroEuler2D** C++/MPI+OMP (Mach 3.0 Step, MUSCL+HLLC+RK2) | 403k (1N) & 1.61M cells (1–4N) | `v0` `5.906 s` $\to$ `v2` `1.246 s` (**4.74x** speedup, `388.29 MC/s`, `217.44 GF/s`); Hybrid `24x2` `3.14x` vs `1x48` | **`v3` `1,241.10 MC/s` (`695.01 GF/s`)**, `180.52x` vs 1c `v3` (**94.0% eff.**), `4.28x` vs 192c `v0` | VTune + Advisor drove AoS $\to$ 64B SoA (`2.34x`) $\to$ branchless AVX-512 (`99.1% SSE2 -> 95.5% ZMM`) $\to$ `Isend/Irecv` overlap |
| **Case Study 3** | **SU2 v8.2.0** Euler (`ROE` + Venkatakrishnan, `FGMRES+ILU`) | 40k & 288k C-grid quads | `42.55 s` (40k, $C_L=0.3583, C_D=0.0230$, shock $x/c=0.640$); $M=0.50\text{--}0.95$ drag-divergence sweep | `4.64 s` solver (200 iters, 288k, **`14.71x`** vs 4c, `12.42M cell-it/s`, `30.6%` eff.) | APS shows Krylov `MPI_Allreduce` consumes `40.2%–44.0%` of elapsed time; `ROE+BCGSTAB` cuts MPI share `54.9% -> 50.9%` |

---

## Documentation Guides (`docs/`)

1. [`docs/01_cluster_architecture.md`](docs/01_cluster_architecture.md) — Hardware (`cbcn`, `cbhm`, `cbgpu`), NUMA, partitions & QOS `MinTRES`/`MaxSubmitPU` limits, `DefMemPerNode=20G` memory rule, and Lustre striping.
2. [`docs/02_spack_aerospace_apps.md`](docs/02_spack_aerospace_apps.md) — Workshop Spack packages (`openfoam@2512`, installed `su2@8.2.0+mpi` `/hiqo7or`, `amr-wind`, `openfast`, `nek5000`, `nekrs`), `cascadelake` builds, and OpenFOAM + OFI `FI_PROVIDER="verbs;ofi_rxm"` setup.
3. [`docs/03_profiling_optimization_guide.md`](docs/03_profiling_optimization_guide.md) — Step-by-step recipe for `I_MPI_STATS`, Intel APS (`aps --collection-mode=mpi`), VTune 2024.2 (`-knob sampling-mode=sw`), and Intel Advisor Roofline (`vtune-vars.sh` / `advisor-vars.sh` workaround).
4. [`docs/04_visualization_workflow.md`](docs/04_visualization_workflow.md) — Headless ParaView 6.2.0 (`pvbatch --mesa --backend llvmpipe` in `env -u LD_LIBRARY_PATH -u PYTHONPATH`), SSH tunneling, and Matplotlib post-processing.

---

## 5-Minute Quick Start on `rudra20pf-hpc`

```bash
# 1. Clone workshop repository
git clone https://github.com/samcom12/iit-kgp-workshop.git
cd iit-kgp-workshop

# 2. Dry-run & submit a drop-in hybrid MPI+OpenMP template (2 nodes x 2 sockets x 24 cores)
sbatch --test-only slurm-templates/03_hybrid_mpi_openmp.sbatch
sbatch slurm-templates/03_hybrid_mpi_openmp.sbatch

# 3. Load Spack-installed aerospace CFD solvers cleanly on compute nodes
unset PYTHONPATH
source /home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh
spack load su2@8.2.0          # or: spack load openfoam@2512
# For OpenFOAM multi-node runs: source /home/apps/oneapi/2026.1/oneapi-vars.sh --force && export FI_PROVIDER="verbs;ofi_rxm"

# 4. Reproduce Case Study 2 (AeroEuler2D compile + 4-stage profiler comparison)
cd case-studies/02-profiler-guided-cfd-optimization/src && make all
sbatch ../slurm/run_optimization_comparison.sbatch

# 5. Monitor jobs and inspect SLURM resource efficiency
squeue -u $USER
sacct -j <JOBID> --format=JobID,JobName,AllocCPUS,State,Elapsed,MaxRSS
```
