#!/bin/bash
#===============================================================================
# profile_su2_vtune_mpi.sbatch
# Intel APS/MPI communication profiling + Intel VTune 2024.2 (sampling-mode=sw)
# hotspots profiling of SU2 v8.2.0 ("Harrier") on 1 cbcn node (48 MPI ranks)
#
# Compares three numerical solver configurations on NACA 0012 transonic Euler:
#   1) jst_fgmres   : JST centered + artificial dissipation, FGMRES + ILU(0)
#   2) roe_fgmres   : Roe upwind + Venkatakrishnan limiter, FGMRES + ILU(0)
#   3) roe_bcgstab  : Roe upwind + Venkatakrishnan limiter, BCGSTAB + ILU(0)
#
# Usage:
#   sbatch slurm/profile_su2_vtune_mpi.sbatch
#===============================================================================

#SBATCH --job-name=su2_profile
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=180G
#SBATCH --exclude=cbhm[0001-0320]
#SBATCH --time=00:35:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

#-------------------------------------------------------------------------------
# Configuration
#-------------------------------------------------------------------------------
BASE_DIR="${BASE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
MESH_LEVEL="${MESH_LEVEL:-coarse}"
PROF_ITERS="${PROF_ITERS:-600}"
SU2_CFG="${SU2_CFG:-${BASE_DIR}/configs/naca0012_transonic_euler.cfg}"
PROF_DIR="${PROF_DIR:-${BASE_DIR}/results/profiling}"
SPACK_SETUP="${SPACK_SETUP:-/home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh}"
VTUNE_VARS="${VTUNE_VARS:-/home/apps/intel/2024/vtune/2024.2/vtune-vars.sh}"
SU2_SPEC="${SU2_SPEC:-su2@8.2.0}"

mkdir -p "${BASE_DIR}/logs" "${BASE_DIR}/meshes" "${PROF_DIR}"
TMP_PROF="${PROF_DIR}/_tmp_vtune_${SLURM_JOB_ID:-local}"
mkdir -p "${TMP_PROF}"
trap 'rm -rf "${TMP_PROF}"' EXIT

cd "${BASE_DIR}"

#-------------------------------------------------------------------------------
# Load Spack SU2 & VTune 2024.2 / APS (with LC_ALL=C locale fix)
#-------------------------------------------------------------------------------
set +u
source "${SPACK_SETUP}"
if ! spack load "${SU2_SPEC}" 2>/dev/null; then
    spack load su2
fi
if [ -f "${VTUNE_VARS}" ]; then
    source "${VTUNE_VARS}"
fi
set -u

export LC_ALL=C
export LANG=C

export OMP_NUM_THREADS=1
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm
export I_MPI_EXTRA_FILESYSTEM=on
export I_MPI_EXTRA_FILESYSTEM_FORCE=lustre

for tool in vtune aps aps-report; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "ERROR: '${tool}' not found after sourcing ${VTUNE_VARS}" >&2
        exit 1
    fi
done

MESH_FILE="${BASE_DIR}/meshes/naca0012_${MESH_LEVEL}.su2"
if [ ! -f "${MESH_FILE}" ]; then
    python3 "${BASE_DIR}/scripts/generate_naca0012_su2_mesh.py" \
        --mesh-level "${MESH_LEVEL}" --output "${MESH_FILE}"
fi

echo "============================================================"
echo "SU2 Profiling (APS MPI + VTune 2024.2 sw hotspots)"
echo "Job ID         : ${SLURM_JOB_ID:-local}"
echo "Node           : $(hostname)"
echo "Ranks          : ${SLURM_NTASKS:-48}"
echo "SU2_CFD        : $(command -v SU2_CFD)"
echo "VTune          : $(vtune --version | head -n 1)"
echo "Mesh           : ${MESH_FILE} (${MESH_LEVEL}), iters=${PROF_ITERS}"
echo "Output Dir     : ${PROF_DIR}"
echo "Start Time     : $(date)"
echo "============================================================"

COMP_CSV="${PROF_DIR}/solver_comparison.csv"
echo "case,conv_method,linear_solver,precond,iterations,wall_time_s,iter_per_sec,final_rms_rho,cl,cd,mpi_pct" > "${COMP_CSV}"

run_profile_case() {
    local CASE_NAME="$1"
    local CONV_METHOD="$2"
    local LIN_SOLVER="$3"
    local PREC="$4"

    local RDIR="${TMP_PROF}/${CASE_NAME}"
    mkdir -p "${RDIR}"
    local CFG_FILE="${RDIR}/${CASE_NAME}.cfg"
    cp "${SU2_CFG}" "${CFG_FILE}"

    sed -i "s|^MESH_FILENAME=.*|MESH_FILENAME= ${MESH_FILE}|" "${CFG_FILE}"
    sed -i "s|^CONV_NUM_METHOD_FLOW=.*|CONV_NUM_METHOD_FLOW= ${CONV_METHOD}|" "${CFG_FILE}"
    sed -i "s|^LINEAR_SOLVER=.*|LINEAR_SOLVER= ${LIN_SOLVER}|" "${CFG_FILE}"
    sed -i "s|^LINEAR_SOLVER_PREC=.*|LINEAR_SOLVER_PREC= ${PREC}|" "${CFG_FILE}"
    sed -i "s|^ITER=.*|ITER= ${PROF_ITERS}|" "${CFG_FILE}"
    sed -i "s|^CONV_RESIDUAL_MINVAL=.*|CONV_RESIDUAL_MINVAL= -30|" "${CFG_FILE}"
    sed -i "s|^CONV_CAUCHY_EPS=.*|CONV_CAUCHY_EPS= 1E-15|" "${CFG_FILE}"
    sed -i "s|^OUTPUT_FILES=.*|OUTPUT_FILES= ( SURFACE_CSV )|" "${CFG_FILE}"
    sed -i "s|^OUTPUT_WRT_FREQ=.*|OUTPUT_WRT_FREQ= 10000|" "${CFG_FILE}"
    if [ "${CONV_METHOD}" = "JST" ]; then
        sed -i "s|^MUSCL_FLOW=.*|MUSCL_FLOW= NO|" "${CFG_FILE}"
        sed -i "s|^SLOPE_LIMITER_FLOW=.*|SLOPE_LIMITER_FLOW= NONE|" "${CFG_FILE}"
        if ! grep -q "^JST_SENSOR_COEFF=" "${CFG_FILE}"; then
            sed -i "/^CONV_NUM_METHOD_FLOW=/a JST_SENSOR_COEFF= ( 0.5, 0.02 )" "${CFG_FILE}"
        fi
    fi

    cd "${RDIR}"

    # ------------------------------------------------------------------
    # Phase A: MPI Communication Profiling via Intel APS (MPI mode)
    # ------------------------------------------------------------------
    echo "[${CASE_NAME}] Phase A: Intel APS MPI profiling (${CONV_METHOD} + ${LIN_SOLVER}/${PREC})..."
    local APS_DIR="${RDIR}/aps_mpi"
    rm -rf "${APS_DIR}"

    local T0=$(date +%s.%N)
    mpirun -np "${SLURM_NTASKS:-48}" \
        aps --collection-mode=mpi --stat-level=3 --mpi-imbalance=2 --result-dir="${APS_DIR}" \
        SU2_CFD "${CFG_FILE}" > "${RDIR}/su2_mpi.log" 2>&1
    local T1=$(date +%s.%N)

    local WALL_S
    WALL_S=$(python3 -c "print(f'{${T1} - ${T0}:.4f}')")

    # Export clean text MPI report (summary + MPI functions + imbalance + message sizes)
    if [ -d "${APS_DIR}" ]; then
        aps-report -s -f -m -T 0 -V 0 "${APS_DIR}" > "${PROF_DIR}/impi_stats_${CASE_NAME}.txt" 2>&1 || true
    fi

    # Also capture a clean uninstrumented baseline timing run for accurate iter/s
    local T2=$(date +%s.%N)
    mpirun -np "${SLURM_NTASKS:-48}" SU2_CFD "${CFG_FILE}" > "${RDIR}/su2_clean.log" 2>&1
    local T3=$(date +%s.%N)
    local CLEAN_WALL_S
    CLEAN_WALL_S=$(python3 -c "print(f'{${T3} - ${T2}:.4f}')")

    # Parse SU2 convergence & MPI % from aps-report output
    local PARSED
    PARSED=$(python3 -c "
import csv, os, re
wall = float('${CLEAN_WALL_S}')
iters = int('${PROF_ITERS}')
with open('history.csv') as f:
    rows = list(csv.DictReader(f))
last = {k.strip().strip('\"'): float(v) for k, v in rows[-1].items()}
ips = iters / wall

mpi_pct = 0.0
stats_path = '${PROF_DIR}/impi_stats_${CASE_NAME}.txt'
if os.path.isfile(stats_path):
    with open(stats_path) as f:
        txt = f.read()
    # aps-report Summary: 'MPI Time:  X.XX sec  (XX.XX% of Elapsed Time)' or '| MPI Time ... | XX.XX%'
    for pat in [
        r'MPI\s+Time\s*:\s*[\d.]+\s*s(?:ec)?\s+([\d.]+)\s*%',
        r'MPI\s+Time\s*:.*?\(\s*([\d.]+)\s*%',
        r'MPI\s+Time\s*\|?\s*[\d.]+\s*s?\s*\(?\s*([\d.]+)\s*%',
        r'Total\s+MPI.*?([\d.]+)\s*%',
    ]:
        m = re.search(pat, txt, re.I)
        if m:
            mpi_pct = float(m.group(1))
            break
print(f'{ips:.4f},{last[\"rms[Rho]\"]:.4f},{last[\"CL\"]:.6f},{last[\"CD\"]:.6f},{mpi_pct:.2f}')
")
    local IPS RMS_RHO CL CD MPI_PCT
    IPS=$(echo "${PARSED}" | cut -d, -f1)
    RMS_RHO=$(echo "${PARSED}" | cut -d, -f2)
    CL=$(echo "${PARSED}" | cut -d, -f3)
    CD=$(echo "${PARSED}" | cut -d, -f4)
    MPI_PCT=$(echo "${PARSED}" | cut -d, -f5)

    echo "${CASE_NAME},${CONV_METHOD},${LIN_SOLVER},${PREC},${PROF_ITERS},${CLEAN_WALL_S},${IPS},${RMS_RHO},${CL},${CD},${MPI_PCT}" >> "${COMP_CSV}"
    echo "  -> clean_wall=${CLEAN_WALL_S}s | iter/s=${IPS} | rms[Rho]=${RMS_RHO} | CL=${CL} | CD=${CD} | MPI%=${MPI_PCT}"

    # ------------------------------------------------------------------
    # Phase B: VTune 2024.2 Software Hotspots (-knob sampling-mode=sw)
    # Attach VTune directly to rank 0 SU2_CFD inside the 48-rank MPI job
    # so all 48 ranks execute real MPI halo/collective traffic while VTune
    # captures SU2_CFD C++ hotspots without 48-way SQLite lock contention.
    # ------------------------------------------------------------------
    echo "[${CASE_NAME}] Phase B: VTune hotspots (sampling-mode=sw, rank 0 of ${SLURM_NTASKS:-48})..."
    local VDIR="${RDIR}/vtune_${CASE_NAME}"
    rm -rf "${VDIR}"
    mpirun -np "${SLURM_NTASKS:-48}" bash -c "
        RANK=\${PMI_RANK:-\${SLURM_PROCID:-0}}
        if [ \"\${RANK}\" -eq 0 ]; then
            exec vtune -collect hotspots -knob sampling-mode=sw -result-dir \"${VDIR}\" -- SU2_CFD \"${CFG_FILE}\"
        else
            exec SU2_CFD \"${CFG_FILE}\"
        fi
    " > "${RDIR}/su2_vtune.log" 2>&1

    for rdir in "${VDIR}"*; do
        [ -d "${rdir}" ] || continue
        vtune -report summary -report-knob show-issues=false -result-dir "${rdir}" \
              -report-output "${PROF_DIR}/vtune_${CASE_NAME}_summary.txt" || true
        vtune -report hotspots -result-dir "${rdir}" -format=csv -csv-delimiter=comma \
              -report-output "${PROF_DIR}/vtune_${CASE_NAME}_hotspots.csv" || true
        break
    done

    cd "${BASE_DIR}"
}

run_profile_case "jst_fgmres"  "JST" "FGMRES"  "ILU"
run_profile_case "roe_fgmres"  "ROE" "FGMRES"  "ILU"
run_profile_case "roe_bcgstab" "ROE" "BCGSTAB" "ILU"

echo "============================================================"
echo "Profiling Completed at $(date)"
cat "${COMP_CSV}"
ls -lh "${PROF_DIR}"
echo "============================================================"
