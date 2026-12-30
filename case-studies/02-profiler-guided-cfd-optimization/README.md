# Case Study 2: Profiler-Assisted Optimization of `AeroEuler2D` (Mach 3.0 Compressible Aerodynamics CFD Solver)

`AeroEuler2D` is a 2D compressible Euler finite-volume aerodynamics solver simulating the classic **Woodward–Colella Mach 3.0 Forward-Facing Step** supersonic wind-tunnel benchmark (`Lx = 3.0`, `Ly = 1.0`, solid step at `x ≥ 0.6, y ≤ 0.2`) using:

- **Numerical Scheme**: 2nd-order **MUSCL reconstruction** with **minmod slope limiter**, **HLLC approximate Riemann flux** solver, and **2-stage TVD Runge–Kutta (RK2)** time integration (CFL = `0.45`, ideal gas $\gamma = 1.4$).
- **Boundary Conditions**: Supersonic inflow ($\rho_\infty = 1.4, u_\infty = 3.0, v_\infty = 0.0, p_\infty = 1.0, M_\infty = 3.0$), supersonic outflow, and inviscid reflecting slip walls along the tunnel floor, ceiling, vertical step face (`x = 0.6`), and horizontal step top (`y = 0.2`).
- **Parallel Architecture**: 2D perimeter-minimizing Cartesian MPI domain decomposition (`MPI_Cart_create`) + AVX-512 SIMD vectorization + OpenMP thread parallelism.

---

## 1. Simulated Supersonic Flowfield Verification (`t = 4.0000`)

Before and after every optimization stage, the physical shock structure was simulated to $t = 4.0$ on a $960 \times 320$ grid (`258,048` active fluid cells, `19,750` RK2 steps on 48 cores in `14.49s` walltime using `v3_mpi_overlap_hybrid`, yielding **`351.754 MCells/s`**).

Observed aerodynamic diagnostics saved in [flowfield_960x320_t4.npz](results/visualizations/flowfield_960x320_t4.npz):
- **Fluid Mach number range**: `[0.003, 3.000]`
- **Static pressure ratio $p/p_\infty$**: `[0.488, 13.295]`
- **Density range $\rho$**: `[0.413, 7.205]`
- **Detected primary bow shock front**: `x = 0.314` (standoff distance `0.286` ahead of `x = 0.6`)
- **Top-wall Mach stem**: `x = 0.592`, producing a crisp triple point near `(0.58, 0.75)` with an unstable Kelvin–Helmholtz contact slip line, Prandtl–Meyer expansion fan around the `(0.6, 0.2)` corner, and two crisp oblique shock reflections along the tunnel.

![Mach 3.0 Forward-Facing Step Flowfield](results/visualizations/mach_schlieren_flowfield.png)

---

## 2. Numerical Equivalence Verification Across `v0`–`v3`

All four optimization levels preserve the physics and time history identically:
- **Subdomain & Direct Field Equivalence (`scripts/verify_equivalence.py`, `300x100`, 400 steps, $t = 0.25800810$, tolerance `< 1e-10`)**:
  - `v1_soa_memory` (`12x1` vs `v0`): $\rho$ $L_1 = 1.292 \times 10^{-15}$, $L_2 = 3.444 \times 10^{-15}$ — **PASS**
  - `v2_avx512_simd` (`12x1` vs `v0`): $\rho$ $L_1 = 1.343 \times 10^{-15}$, $L_2 = 3.553 \times 10^{-15}$ — **PASS**
  - `v3_mpi_overlap_hybrid` (`12x1`, `1x1`, and `3x4` hybrid vs `v0`): $\rho$ $L_1 = 1.397 \times 10^{-15}$, $L_2 = 3.828 \times 10^{-15}$, $L_\infty = 1.252 \times 10^{-13}$ (`u L1 = 7.475e-16`, `v L1 = 4.576e-16`, `p L1 = 1.238e-15`) — **PASS**
- **Production Benchmark Invariants (`1200x400`, 1,200 steps in `optimization_comparison.csv`)**: All runs (`v0`, `v1`, `v2`, `v3 48x1`, `v3 24x2`, `v3 12x4`) produce identical 12-decimal conserved/primitive $L_2$ norms at `SimTime = 0.185014`:
  - `l2_rho = 1.541588343285`, `l2_u = 2.975429980371`, `l2_v = 1.417073575119e-01`, `l2_p = 1.822564799877`.

---

## 3. Target Cluster & Code Layout

- **Cluster**: Dual-socket Intel Xeon Gold 6240R (Cascadelake, **2 × 24 = 48 cores/node**, AVX-512, 37.5 MB LLC/socket, 192 GB RAM; `cbcn*` and `cbhm*` compute nodes on SLURM `debug` partition).
- **Build Environment**: Login node (`login03`) carries `/usr/include/c++/11` required by `icpx`/`mpiicpx`, whereas compute nodes omit `/usr/include/c++`. Always compile on the login node and execute via `srun`/`sbatch`.

```
case-studies/02-profiler-guided-cfd-optimization/
├── src/
│   ├── Makefile                    # Progressive flags for v0..v3 + opt-report target
│   ├── common/aero_common.hpp      # Grid/Cartesian MPI decomposition, 64B AlignedBuffer, BCs, I/O
│   ├── v0_baseline.cpp             # AoS struct Cell, std::pow, branching HLLC, blocking Sendrecv+Barrier
│   ├── v1_soa_memory.cpp           # 64-byte aligned SoA, no std::pow, unit-stride loops
│   ├── v2_avx512_simd.cpp          # -xCORE-AVX512 ZMM, #pragma omp simd, branchless HLLC, fused flux-update
│   └── v3_mpi_overlap_hybrid.cpp   # Non-blocking Isend/Irecv overlap, 0 loop barriers, NUMA first-touch OpenMP
├── bin/                            # Compiled binaries (gitignored except .gitkeep)
├── slurm/
│   ├── run_optimization_comparison.sbatch   # v0..v3 comparison on 1 node (48 cores, 1200x400)
│   ├── profile_vtune_advisor.sbatch         # VTune 2024.2 + Advisor 2024.2 + APS MPI stats across v0..v3
│   ├── strong_scaling.sbatch                # 2400x800 grid across 1..192 cores (1..4 cbcn nodes)
│   └── weak_scaling_and_hybrid.sbatch       # Weak scaling (48..192c) + 48-core hybrid MPI x OpenMP matrix
├── scripts/
│   ├── verify_equivalence.py       # Numerical equivalence checker across v0..v3
│   ├── visualize_flow.py           # Mach, static pressure & Schlieren renderer (.bin / .npz)
│   └── plot_results.py             # Generates profiling & scaling figures from observed CSV/TXT data
└── results/
    ├── profiling/                  # VTune CSV/TXT, Advisor survey/roofs CSV/TXT, APS MPI reports
    ├── scaling/                    # optimization_comparison.csv, strong_scaling.csv, weak_scaling.csv, hybrid_matrix.csv
    └── visualizations/             # Generated PNG plots + compressed t=4.0 flowfield (.npz)
```

---

## 4. Profiler-Guided Optimization Methodology (`v0` → `v1` → `v2` → `v3`)

### Summary on 1 Node (48 Cores, `1200×400` = `403,200` Fluid Cells, 1,200 Steps, `cbcn0049`)

Data from [optimization_comparison.csv](results/scaling/optimization_comparison.csv):

| Version | Configuration | Compiler Flags (`src/Makefile`) | Walltime (s) | Throughput (MCells/s) | Algo GFLOP/s | Speedup vs `v0` | `halo_s` | `allreduce_s` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `v0_baseline` | 48 MPI × 1 OMP | `-O2 -no-vec` | `5.906` | `81.919` | `45.875` | `1.00×` | `1.305` | `1.697` |
| `v1_soa_memory` | 48 MPI × 1 OMP | `-O2` | `2.521` | `191.948` | `107.491` | `2.34×` | `0.780` | `0.813` |
| `v2_avx512_simd` | 48 MPI × 1 OMP | `-O3 -xCORE-AVX512 -qopt-zmm-usage=high -fp-model fast=1 -qopenmp-simd` | **`1.246`** | **`388.288`** | **`217.441`** | **`4.74×`** | `0.078` | `0.090` |
| `v3_mpi_overlap_hybrid` | 48 MPI × 1 OMP | `-O3 -xCORE-AVX512 -qopt-zmm-usage=high -fp-model fast=1 -qopenmp` | `1.376` | `351.712` | `196.959` | `4.29×` | **`0.057`** | `0.116` |
| `v3_mpi_overlap_hybrid` | 24 MPI × 2 OMP | Hybrid (`I_MPI_PIN_DOMAIN=omp`) | `1.626` | `297.506` | `166.603` | `3.63×` | `0.081` | `0.115` |
| `v3_mpi_overlap_hybrid` | 12 MPI × 4 OMP | Hybrid (`I_MPI_PIN_DOMAIN=omp`) | `1.718` | `281.592` | `157.692` | `3.44×` | `0.104` | `0.211` |

### Iterative Diagnosis & Refactor Loop (VTune 2024.2 + Advisor 2024.2 + APS)

Profiling (`cbcn0123`, 48 MPI ranks, `-gtool` targeting Rank 0 inside the live 48-rank run, with APS collecting full 48-rank MPI statistics):

1. **`v0_baseline` Diagnosis (`1400` steps)**:
   - **VTune Hotspots**: `hllc_flux_branch` (`2.250s`, `33.1%`), `compute_flux` (`1.960s`, `28.8%`), `reconstruct_muscl` (`1.050s`, `15.4%`), `update_state` (`0.470s`, `6.9%`), `compute_primitives` (`0.410s`, `6.0%`). Total Rank-0 CPU time normalized to 1,200 steps is **`5.83s`**.
   - **Advisor Survey & Roofline**: `99.1%` of loop self-time executes in `128-bit SSE2` (`0.0% AVX-512`), because AoS `struct Cell` interleaves variables in cache lines and `compute_flux` calls non-inlined, branched `hllc_flux_branch`. Top `compute_flux` loops stall below the 1-thread DRAM roof (`15.52 GB/s`) at `0.45–0.72 GFLOP/s` (`Self AI = 0.079–0.115`) and `1.23–1.33 GB/s`.
   - **APS MPI**: `MPI Time = 1.44s (20.15%)`, `MPI Imbalance = 0.78s (10.85%)`, `67,296` `MPI_Barrier` calls (`0.32s`).

2. **Refactor 1 (`v0 → v1_soa_memory`): 64-Byte Aligned SoA & Eliminating `std::pow`**:
   - **Change**: Replaced AoS `struct Cell` with 64-byte aligned Structure-of-Arrays (`AlignedBuffer<double>`), replaced `std::pow`/divisions with multiplications/reciprocals, and reordered inner loops for unit-stride `i` access.
   - **Measured Result**: Walltime drops `5.906s → 2.521s` (**2.34×**). Normalized VTune Rank-0 CPU time drops **56.6%** (`5.83s → 2.53s`), Advisor loop bandwidth increases to `2.85–6.37 GB/s`, and `update_state` climbs to `7.31 GFLOP/s` (`v1` still runs `92.3% SSE2` with `0% AVX-512`).
   - **Next Bottleneck Revealed**: By Amdahl's Law, faster compute exposes MPI! APS MPI fraction grows to **`24.33%`** (`12.75%` imbalance across `153,696` `MPI_Barrier` calls), while VTune shows `hllc_flux_no_pow` remains un-inlined at `48.9%` (`3.300s`) and MPI busy-wait spin increases to `0.230s`.

3. **Refactor 2 (`v1 → v2_avx512_simd`): Branchless AVX-512 ZMM Vectorization & Fused Pass**:
   - **Change**: Compiled with `-O3 -xCORE-AVX512 -qopt-zmm-usage=high -fp-model fast=1 -qopenmp-simd`; rewrote HLLC flux using branchless mask/select arithmetic (`minmod_branchless`, `hllc_flux_branchless`), and fused x-flux + y-flux + RK2 conservative update into a single L1/L2 cache-hot loop nest (`fused_flux_update`).
   - **Measured Result**: Walltime halves again to **`1.246s`** (**4.74× vs `v0`**, **`388.3 MCells/s`**, **`217.4 GFLOP/s`**). Intel Advisor confirms **AVX-512 (512-bit, Vector Length 8 + FMA)** jumps from **`0.0% → 95.5%`** of loop self-time (`SSE2` drops to `0.0%`), lifting fused kernel loops up to **`15.33 GFLOP/s`** per rank (`AI = 0.138`)—above the single-thread Scalar Add ceiling (`6.37 GFLOP/s`) and DRAM BW line. Branchless uniform execution also slashes APS MPI imbalance from `12.75% → 1.29%`.

4. **Refactor 3 (`v2 → v3_mpi_overlap_hybrid`): Non-Blocking Halo Overlap & Hybrid OpenMP**:
   - **Change**: Replaced blocking `MPI_Sendrecv` + per-step `MPI_Barrier` with `MPI_Isend`/`MPI_Irecv` overlapped behind `compute_interior_overlap`, plus boundary ring completion, NUMA first-touch allocation, and OpenMP thread tiling (`fused_box_thread`).
   - **Measured Result**: VTune MPI busy-wait spin drops **`0.220s → 0.000s`**, APS `MPI_Barrier` calls drop **`288,096 → 96`** (zero in the time loop), `MPI_Waitall` takes only **`0.02s (0.29%)`**, steady-state MPI (excluding `MPI_Init_thread`) drops to **`5.24%`**, and `fused_box_thread` achieves **`0.664`** Arithmetic Intensity (`7.87 GFLOP/s`, while `compute_interior_overlap` reaches `21.08 GFLOP/s` inside L1/L2).
   - **Single-Node vs Multi-Node Trade-off**: On 1 node (`1200×400`), intra-node shared-memory halo transfer in `v2` is already tiny (`0.078s`), so `v3`'s boundary-strip seam split costs slightly more than `v2` (`1.376s` vs `1.246s`). Across **4 nodes (`192` cores)**, hiding inter-node communication and cutting `allreduce_s` (`0.192s → 0.074s`) makes `v3` **`4.28×`** faster than `v0` (`1,241.1` vs `290.3 MCells/s`).

![Optimization Speedup and VTune Breakdown](results/visualizations/optimization_speedup_vtune.png)

### Intel Advisor ISA & Empirical Roofline (`Xeon Gold 6240R`)

Measured Advisor hardware ceilings on `cbcn0123`:
- **Single-threaded (per-rank)**: `DRAM BW = 15.52 GB/s`, `L3 BW = 25.97 GB/s`, `L2 BW = 168.16 GB/s`, `L1 BW = 400.93 GB/s`, `Scalar Add Peak = 6.37 GFLOP/s`, `DP Vector Add Peak = 39.77 GFLOP/s`, `DP Vector FMA Peak = 79.56 GFLOP/s`.
- **Full node (48 cores)**: `DRAM BW = 242.24 GB/s`, `L3 BW = 1,246.65 GB/s`, `L2 BW = 8,071.74 GB/s`, `L1 BW = 19,244.66 GB/s`, `DP Vector FMA Peak = 3,814.21 GFLOP/s`.

![Intel Advisor Vectorization and Roofline](results/visualizations/advisor_vectorization_roofline.png)

---

## 5. Multi-Node Scaling (`1`–`192` Cores) & Hybrid MPI × OpenMP Matrix

### Strong Scaling (`2400×800` = `1,612,800` Fluid Cells, 1–4 `cbcn` Nodes: `cbcn[1363-1364,1867-1868]`)

Data from [strong_scaling.csv](results/scaling/strong_scaling.csv) (`v0` runs 60 steps; `v3` runs 300 steps):

| Total Cores | `v0` Wall (s) | `v0` MCells/s | `v0` Eff (%) | `v3` Wall (s) | `v3` MCells/s | `v3` GFLOP/s | `v3` Speedup vs 1c `v3` | `v3` Eff (%) | `v3` vs `v0` at Same Cores |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `71.365` | `1.356` | `100.0%` | `70.376` | `6.875` | `3.850` | `1.00×` | `100.0%` | `5.07×` |
| 2 | `41.112` | `2.354` | `86.8%` | `34.165` | `14.162` | `7.931` | `2.06×` | `103.0%` | `6.02×` |
| 4 | `21.898` | `4.419` | `81.5%` | `17.909` | `27.017` | `15.129` | `3.93×` | `98.2%` | `6.11×` |
| 8 | `11.314` | `8.553` | `78.8%` | `9.282` | `52.125` | `29.190` | `7.58×` | `94.8%` | `6.09×` |
| 16 | `5.542` | `17.461` | `80.5%` | `5.119` | `94.510` | `52.925` | `13.75×` | `85.9%` | `5.41×` |
| 24 | `3.872` | `24.990` | `76.8%` | `3.832` | `126.264` | `70.708` | `18.37×` | `76.5%` | `5.05×` |
| 48 (1N) | `3.210` | `30.148` | `46.3%` | `2.973` | `162.770` | `91.151` | `23.68×` | `49.3%` | `5.40×` |
| 96 (2N) | `1.189` | `81.363` | `62.5%` | `1.091` | `443.535` | `248.380` | `64.51×` | `67.2%` | `5.45×` |
| 192 (4N) | `0.333` | `290.294` | `111.5%` | **`0.390`** | **`1,241.095`** | **`695.013`** | **`180.52×`** | **`94.0%`** | **`4.28×`** |

- **Cache & Bandwidth Physics Explained**: At `2400×800`, the working set exceeds single-node LLC capacity (`75 MB`), causing intra-node DRAM bandwidth saturation at 48 cores (`49.3%` efficiency for `v3`). Scaling out to 2 and 4 nodes multiplies aggregate LLC (`150 MB → 300 MB`) and aggregate DRAM bandwidth (`4×`) while shrinking each rank's subdomain to `~8,400` cells—fitting cleanly into per-core L2/L3 cache and restoring **`94.0%` parallel efficiency at 192 cores** (`915.3×` throughput speedup vs 1-core `v0`). Meanwhile at 192 cores, `v0` spends `75.5%` of walltime in MPI (`allreduce_s=0.192s`, `halo_s=0.060s` of `0.333s`), whereas `v3` spends only `29.5%` (`0.074s + 0.041s` of `0.390s` across 5× as many steps).

### Weak Scaling (`~8,400` Fluid Cells/Core, 400 Steps, 1–4 `cbhm` Nodes: `cbhm[0099-0102]`)

Data from [weak_scaling.csv](results/scaling/weak_scaling.csv):

| Cores (Nodes) | Grid | Fluid Cells | `v0` Wall (s) | `v0` MC/s | `v0` Weak Eff | `v3` Wall (s) | `v3` MC/s | `v3` GF/s | `v3` Weak Eff | `v3` vs `v0` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 (1N) | `1200×400` | `403,200` | `2.150` | `75.006` | `100.0%` | `0.468` | `344.694` | `193.029` | `100.0%` | `4.60×` |
| 96 (2N) | `1695×565` | `804,447` | `2.261` | `142.303` | `95.1%` | `0.469` | `685.584` | `383.927` | **`99.7%`** | `4.82×` |
| 144 (3N) | `2080×690` | `1,205,568` | `2.321` | `207.775` | `92.6%` | `0.504` | `956.759` | `535.785` | **`92.8%`** | `4.60×` |
| 192 (4N) | `2400×800` | `1,612,800` | `2.382` | `270.815` | `90.3%` | `0.627` | `1,029.697` | `576.630` | `74.7%` | `3.80×` |

### Hybrid MPI × OpenMP Matrix (48 Cores on 1 Node `cbhm0099`, `2400×800`, 300 Steps)

Data from [hybrid_matrix.csv](results/scaling/hybrid_matrix.csv):

| MPI Ranks × OMP Threads | Walltime (s) | Throughput (MCells/s) | Algo GFLOP/s | `flux_s` | `halo_s` | `allreduce_s` |
|---:|---:|---:|---:|---:|---:|---:|
| `48 × 1` | `3.226` | `150.003` | `84.002` | `2.870` | `0.092` | `0.218` |
| **`24 × 2`** | **`3.211`** | **`150.681`** | **`84.382`** | **`2.838`** | `0.116` | `0.419` |
| `12 × 4` | `3.513` | `137.736` | `77.132` | `2.977` | `0.187` | `0.755` |
| `8 × 6` | `3.455` | `140.038` | `78.421` | `3.015` | `0.187` | `0.777` |
| `6 × 8` | `3.361` | `143.950` | `80.612` | `2.898` | `0.214` | `0.526` |
| `4 × 12` | `3.487` | `138.757` | `77.704` | `2.986` | `0.239` | `0.465` |
| `2 × 24` | `3.806` | `127.134` | `71.195` | `3.408` | `0.168` | `0.121` |
| `1 × 48` | `10.074` | `48.030` | `26.897` | `9.611` | `0.103` | `0.001` |

`24 MPI × 2 OMP` peaks at **`150.681 MCells/s` (`3.211s`)**, outperforming `1 MPI × 48 OMP` (`48.030 MCells/s`) by **3.14×** due to cross-socket NUMA memory traffic and single-rank OpenMP synchronization across serial halo/boundary sections.

![Strong, Weak, and Hybrid Scaling](results/visualizations/scaling_strong_weak_hybrid.png)

---

## 6. How to Reproduce

1. **Compile on Login Node**:
   ```bash
   source /home/apps/oneapi/2026.1/oneapi-vars.sh --force
   cd src && make clean && make all
   ```
2. **Submit Reusable SLURM Jobs on Compute Nodes**:
   ```bash
   sbatch slurm/run_optimization_comparison.sbatch
   sbatch slurm/profile_vtune_advisor.sbatch
   sbatch slurm/strong_scaling.sbatch
   sbatch slurm/weak_scaling_and_hybrid.sbatch
   ```
3. **Regenerate All Visualizations**:
   ```bash
   MPLCONFIGDIR=/tmp/mpl_$$ python3 scripts/visualize_flow.py \
       --snapshot results/visualizations/flowfield_960x320_t4.npz \
       --out results/visualizations/mach_schlieren_flowfield.png
   MPLCONFIGDIR=/tmp/mpl_$$ python3 scripts/plot_results.py
   ```
