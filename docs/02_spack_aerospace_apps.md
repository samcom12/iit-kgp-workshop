# Spack & Aerospace Engineering Software on `rudra20pf-hpc`

This guide explains how to load pre-built CFD/FSI solvers and install custom packages targeting the **Intel Xeon Gold 6240R (`target=cascadelake`)** architecture on `rudra20pf-hpc`.

---

## 1. Two Spack Instances on the Cluster

| Spack Instance | Setup Command | Role |
| :--- | :--- | :--- |
| **Workshop / Aerospace Spack** | `source /home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh` | Spack `1.3.0.dev0` containing pre-compiled aerospace CFD/turbomachinery/spectral-element solvers (`openfoam`, `amr-wind`, `openfast`, `nek5000`, `nekrs`, `laghos`, `cloverleaf`, Python dependencies `py-pybind11@3.0.2` / `py-scipy@1.18.0`, and `su2@8.2.0+mpi`) built for `linux-rocky9-cascadelake` with `oneapi@2026.0.0` / `gcc@11.5.0` and `intel-oneapi-mpi@2021.18.0`. |
| **System Spack (upstream)** | `module load spack/1.2.0 && source $SPACK_ROOT/share/spack/setup-env.sh` | Cluster-wide Spack at `/home/apps/spack` configured with `upstreams: parent-spack` (`$SPACK_ROOT/opt/spack`) and user install tree `$HOME/spack`. Provides system libraries (`petsc`, `slepc`, `trilinos`, `gmsh`, `openmpi`, `mpich`, `ucx`, `nvhpc`, `papi`). |

> [!TIP]
> Avoid mixing both Spack environments in the same shell session. Inside SLURM scripts, source only the Spack instance whose packages you are loading.

---

## 2. Pre-Installed Aerospace Packages (Workshop Spack)

Initialize the workshop Spack environment:
```bash
source /home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh
spack find -lv openfoam amr-wind openfast nek5000 nekrs laghos cloverleaf su2
```

### Verified Package Matrix

| Package | Version & Hash | Compiler / MPI | Key Variants & Binaries |
| :--- | :--- | :--- | :--- |
| **OpenFOAM** | `openfoam@2512` (`/baameul`) | `oneapi@2026.0.0` / `intel-oneapi-mpi@2021.18.0` | `+scotch~metis~paraview~vtk precision=dp` (`WM_COMPILER=Icx`, `WM_MPLIB=USERMPI`). Tools: `blockMesh`, `decomposePar`, `simpleFoam`, `pimpleFoam`, `rhoCentralFoam`, `sonicFoam`, `reconstructPar`, `foamToVTK`. |
| **AMR-Wind** | `amr-wind@3.9.1` (`/nrkibme` & `/3moilfe`) | `oneapi@2026.0.0` and `gcc@11.5.0` / `intel-oneapi-mpi@2021.18.0` | `+mpi+netcdf~openmp~cuda`. Tools: `amr_wind`, `amr_wind_coarsen_chkpt`, `PlotfileToCSV`, `CheckpointToCSV`. |
| **OpenFAST** | `openfast@5.0.0` (`/ws6fnpy` & `/uye5c67`) | `oneapi@2026.0.0` and `gcc@11.5.0` / `intel-oneapi-mpi@2021.18.0` | `+cxx+double-precision+netcdf+shared`. Tools: `openfast`, `turbsim`, `aerodyn_driver`, `beamdyn_driver`, `inflowwind_driver`. |
| **Nek5000** | `nek5000@19.0` (`/mwnjgdv`) | `gcc@11.5.0` / `intel-oneapi-mpi@2021.18.0` | `+mpi+profiling~visit`. Tools: `makenek`, `nekmpi`, `nekbmpi`, `visnek`. |
| **NekRS** | `nekrs@23.0` (`/hazb6en`) | `gcc@11.5.0` / `intel-oneapi-mpi@2021.18.0` | `~cuda~rocm`. Tools: `nekrs`, `nrsmpi`, `occa`, `nekrs-bench-axhelm`. |
| **Laghos** | `laghos@3.1` (`/3sdqdgq`) | `oneapi@2026.0.0` / `intel-oneapi-mpi@2021.18.0` | `+metis` (linked against `mfem@4.9.0`, `hypre@3.1.0`, `intel-oneapi-mkl@2026.0.0`). Binary: `laghos`. |
| **CloverLeaf** | `cloverleaf@1.1` (`/mwgc7pm`) | `oneapi@2026.0.0` / `intel-oneapi-mpi@2021.18.0` | Reference compressible hydrodynamics mini-app. Binary: `clover_leaf`. |
| **SU2** | `su2@8.2.0+mpi` (`/hiqo7or`) | `intel-oneapi-mpi` (`-Dcustom-mpi=true -Dextra-deps=impi`) | Meson build with `py-pybind11@3.0.2` and `py-scipy@1.18.0` dependencies installed; provides `SU2_CFD`, `SU2_SOL`, `SU2_DEF`, setting `SU2_RUN` and `SU2_HOME`. |

### Loading Examples

```bash
# OpenFOAM v2512
spack load openfoam@2512
# Note: spack load sets WM_PROJECT_DIR, FOAM_APPBIN, PATH, and LD_LIBRARY_PATH directly.
# Ensure system/decomposeParDict uses 'method scotch;' (or 'ptscotch;').

# Disambiguating packages installed under both oneapi and gcc
spack load amr-wind@3.9.1%oneapi
spack load openfast@5.0.0%oneapi

# Single-spec packages
spack load nek5000@19.0
spack load nekrs@23.0
spack load laghos@3.1
spack load cloverleaf@1.1
spack load su2@8.2.0

# Inspect loaded packages or clean your environment between workflows
spack find --loaded
spack unload --all
```

> [!IMPORTANT]
> **OpenFOAM Decomposition & Multi-Node MPI Fabric (`rudra20pf-hpc`):**
> - `openfoam@2512` here is compiled with `+scotch ~metis` (`libscotchDecomp.so` and `libptscotchDecomp.so`). Always set `method scotch;` (or `ptscotch;`) in `system/decomposeParDict`.
> - Inside SLURM jobs, run `unset PYTHONPATH` before sourcing Spack `setup-env.sh`. After `spack load openfoam`, source `/home/apps/oneapi/2026.1/oneapi-vars.sh --force` and export `FI_PROVIDER="verbs;ofi_rxm"` alongside `I_MPI_FABRICS=shm:ofi` to bypass Spack `libfabric@2.5.1` `mlx`/`psm3` probe crashes (`Signal 11`) on `cbcn` nodes.

---

## 3. Installing Custom Solvers Targeting `cascadelake`

When installing a solver not already in Spack (or adding custom variants like `su2@8.2.0+mpi+mkl` or `cgns+fortran`), follow these cluster rules:

1. **Run Spack fetch/install on `login01`, `login02`, or `login03`** (per `/etc/motd`, only `login01–03` have internet access to download source tarballs/Git submodules). For very heavy builds, download sources with `spack stage` on `login01–03` and compile inside an interactive `salloc` job on `debug`.
2. **Always target `cascadelake`** so compilers emit AVX-512 instructions for Xeon Gold 6240R:
   ```bash
   # Using system Spack (writes to $HOME/spack while reusing /home/apps/spack upstream)
   module load spack/1.2.0
   source $SPACK_ROOT/share/spack/setup-env.sh

   # Inspect the concrete DAG before building
   spack spec -I su2@8.2.0+mpi target=cascadelake

   # Install using parallel jobs
   spack install -j 16 su2@8.2.0+mpi target=cascadelake
   ```
3. **Avoid the broken OS `/usr/bin/cmake` (3.26.5):** As documented in `~/.spack/packages.yaml`, the system RPM `cmake-data` is incomplete on the host image. Keep `cmake: buildable: true` in your `packages.yaml` so Spack uses its own CMake (`3.31.11` is already installed in workshop Spack).
4. **Use Spack Environments for Reproducible Research Projects:**
   ```bash
   spack env create aero-fsi
   spack env activate aero-fsi
   spack add openfast@5.0.0%oneapi target=cascadelake
   spack add amr-wind@3.9.1%oneapi target=cascadelake
   spack concretize
   spack install -j 16
   ```
   Commit the resulting `spack.yaml` and `spack.lock` inside your project repository (not the compiled binaries) so labmates can reproduce the exact solver stack.
