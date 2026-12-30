# `rudra20pf-hpc` Cluster Architecture & SLURM Guide

This reference summarizes the verified hardware topology, Lustre storage layout, and SLURM partition/QOS rules on **`rudra20pf-hpc`** (PARAM Rudra) for IIT Kharagpur Aerospace Engineering researchers.

---

## 1. Compute Node Hardware

`rudra20pf-hpc` runs **Rocky Linux 9.6 (Blue Onyx)** (`Linux 5.14.0-570.17.1.el9_6.x86_64`) managed by **SLURM 25.11.6** across **2,906 compute nodes** (plus 4 visualization nodes):

| Node Class | Node Range (Count) | CPU Configuration | Physical Cores / Node | RAM / Node (SLURM Max Allocatable) | Accelerators |
| :--- | :--- | :--- | :---: | :--- | :--- |
| Standard Compute (`cbcn`) | `cbcn[0001-2266]` (2,266) | 2x Intel Xeon Gold 6240R | 48 (2 x 24, SMT off) | 192,000 MB (`184320` MB / ~180 GiB) | None |
| High-Memory (`cbhm`) | `cbhm[0001-0320]` (320) | 2x Intel Xeon Gold 6240R | 48 (2 x 24, SMT off) | 768,000 MB (`757760` MB / ~740 GiB) | None |
| GPU Compute (`cbgpu`) | `cbgpu[0001-0320]` (320) | 2x Intel Xeon Gold 6240R | 48 (2 x 24, SMT off) | 192 GB (280 nodes) / 768 GB (40 nodes); `MaxMemPerNode=184320` MB on GPU partitions | `2` GPUs/node (`Gres=gpu:2`) |
| Visualization (`vz`) | `vz[01-04]` (4, hidden `vz` partition) | 2x Intel Xeon Gold 6240R | 48 (2 x 24) | 191,000 MB | `1` GPU/node (`Gres=gpu:1`) |

### Intel Xeon Gold 6240R (Cascade Lake) Topology
Understanding the dual-socket NUMA and cache layout is critical for CFD memory bandwidth and MPI/OpenMP scaling:

- **Clock Speeds:** 2.40 GHz base frequency, up to 4.00 GHz max turbo (subject to AVX-512 all-core frequency scaling).
- **NUMA Domains (`lscpu`):**
  - **NUMA Node 0 (Socket 0):** CPUs `0–23` (96 GiB local DRAM on `cbcn`, 384 GiB on `cbhm`).
  - **NUMA Node 1 (Socket 1):** CPUs `24–47` (96 GiB local DRAM on `cbcn`, 384 GiB on `cbhm`).
  - **SMT / Hyper-Threading:** Disabled (`ThreadsPerCore=1`), so always pin to physical cores (`48` threads/node max).
- **Cache Hierarchy (sum across 48 cores):**
  - **L1d / L1i:** 1.5 MiB / 1.5 MiB (32 KiB per core)
  - **L2:** 48 MiB (1 MiB private per core)
  - **L3 (LLC):** 71.5 MiB (35.75 MiB shared per 24-core socket)
- **SIMD Vector Extensions:** `avx2`, `fma`, `avx512f`, `avx512dq`, `avx512cd`, `avx512bw`, `avx512vl`, `avx512_vnni`.
- **Interconnect (`ibstat`):** Mellanox `mlx5_0` (MT4123), **100 Gb/s InfiniBand** (`o2ib` RDMA fabric).

```text
+-------------------------------------------------------------------+
|                     cbcn / cbhm Compute Node                      |
|  +-----------------------------+   +---------------------------+  |
|  |  Socket 0 (NUMA 0)          |   |  Socket 1 (NUMA 1)        |  |
|  |  Cores 0..23 | 35.75 MiB L3 |<=>|  Cores 24..47 | 35.75 MiB |  |
|  |  96 GiB RAM (384 GiB cbhm)  |UPI|  96 GiB RAM (384 GiB cbhm)|  |
|  +--------------+--------------+   +-------------+-------------+  |
|                 |                                |                |
|                 +---------------+----------------+                |
|                                 |                                 |
|                    mlx5_0 InfiniBand (100 Gb/s)                   |
+-------------------------------------------------------------------+
```

---

## 2. Storage Hierarchy: `/home` vs `/scratch` vs `/tmp`

| Mount Point | Filesystem Type | Capacity (Verified) | Intended Usage | Retention / Policy |
| :--- | :--- | :--- | :--- | :--- |
| `/home` | Lustre (`o2ib`, 4 MDTs) | 19 PiB | Source code, SLURM scripts, compiled binaries, Spack installs, small post-processed CSV/PNG plots | Persistent; back up critical data regularly |
| `/scratch` | Lustre (`o2ib`, **72 OSTs**) | 2.1–2.2 PiB | Active CFD meshes, OpenFOAM `processor*` directories, SU2 restarts, transient fields, VTK exports | **Auto-purged if unaccessed for 7 days** (per cluster MOTD) |
| `/tmp` | Local XFS | 100 GiB / node | Node-local temporary files, per-node compiler scratch (`$TMPDIR`) | Ephemeral; local to single compute node |

### Lustre I/O Tips for Aerospace CFD
1. **Never run heavy multi-node OpenFOAM or transient DNS/LES I/O in `/home`** — run in `/scratch/$USER/<case>` and copy final `postProcessing/`, polars, and restart snapshots back to `/home` when the job finishes.
2. **Stripe large single-file outputs (HDF5, CGNS, Nek5000 field dumps, large restarts)** across multiple OSTs on `/scratch` before creating the files:
   ```bash
   mkdir -p /scratch/$USER/dns_wing_run
   lfs setstripe -c 8 -S 4M /scratch/$USER/dns_wing_run
   ```
3. **Avoid creating millions of tiny files** (e.g., thousands of OpenFOAM time directories x hundreds of `processor*` folders). Use `purgeWrite` in `controlDict`, `foamToVTK -latestTime`, or `collated` fileHandler in OpenFOAM for large core counts.

---

## 3. SLURM Partitions & QOS Selection Table

Verified directly from `/etc/slurm/slurm.conf`, `sacctmgr show qos`, and `/etc/motd`:

| Partition | QOS | Priority | Max Walltime | Min TRES (`sacctmgr`) | Max Cores/GPUs (MOTD) | Max Running / Submitted | Node Types |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| `debug` *(default)* | `debug` | 4800 | `01:00:00` | `cpu=1` | 192 cores (4 nodes) | 2 / 4 | `cbcn`, `cbhm` |
| `terai` | `small` | 3400 | `1-00:00:00` | `cpu=480,node=10` | 2,400 cores (50 nodes) | 8 / 16 | `cbcn`, `cbhm` |
| `shiwalik` | `medium` | 3700 | `1-00:00:00` | `cpu=2448,node=51` | 12,288 cores (256 nodes) | 2 / 4 | `cbcn` |
| `himachal` | `large` | 4000 | `12:00:00` | `cpu=12336,node=257` | 24,576 cores (512 nodes) | 2 / 4 | `cbcn` |
| `himadri` | `massive-parallel` | 6000 | `06:00:00` | `cpu=24624,node=513` | 72,000 cores (1500 nodes) | 1 / 2 | `cbcn` |
| `hm-small` | `hm-small` | 3700 | `12:00:00` | `cpu=480,node=10` | 2,400 cores (50 nodes) | 4 / 6 | `cbhm` |
| `hm-large` | `hm-large` | 4000 | `1-00:00:00` | `cpu=2448,node=51` | 4,800 cores (100 nodes) | 2 / 4 | `cbhm` |
| `gpu-debug` | `gpu-debug` | 4800 | `01:00:00` | `cpu=1,gres/gpu=1` | 4 GPUs (2 nodes) | 2 / 4 | `cbgpu` |
| `gpu-small` | `gpu-small` | 3400 | `1-00:00:00` | `cpu=240,gres/gpu=10,node=5` | 50 GPUs (25 nodes) | 4 / 8 | `cbgpu` |
| `gpu-large` | `gpu-large` | 4000 | `12:00:00` | `cpu=1248,gres/gpu=52,node=26` | 200 GPUs (100 nodes) | 2 / 4 | `cbgpu` |
| `gpu-massive` | `gpu-massive` | 5000 | `06:00:00` | `cpu=4848,gres/gpu=202,node=101` | 400 GPUs (200 nodes) | 2 / 2 | `cbgpu` |

### Critical Scheduling Rules & Gotchas
1. **Default Memory Is Only 20 GiB/Node (`DefMemPerNode=20480` MB):** Always pass `#SBATCH --mem=180G` on `cbcn`/`cbgpu` (or `#SBATCH --mem=740G` on `cbhm` via `hm-small`/`hm-large`) to avoid unexpected OOM kills on large meshes.
2. **Minimum Node Thresholds (`MinTRES`):** Production partitions reject jobs smaller than their minimum node count (e.g., `terai` requires `--nodes=10` and `480` cores; `gpu-small` requires `--nodes=5` and `10` GPUs).
3. **Debug Array Submission Cap:** `debug` allows only `MaxSubmitPU=4` total submitted jobs/array elements. Parametric sweeps of 5+ cases must use `terai` (`MaxSubmitPU=16`) or chunk into <=4 tasks on `debug`.
4. **Login Node Policy (from `/etc/motd`):**
   - Never run solvers on login nodes.
   - Internet access (e.g., `git clone`, `spack install` tarballs) is available only on `login01`, `login02`, and `login03`.
   - Interactive `srun` is enabled on `login06`, `login07`, and `login08`.
   - Check your SLURM account association with `sacctmgr show assoc user=$USER`.
