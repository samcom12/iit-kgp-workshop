#!/bin/bash
#SBATCH --job-name=naca0012_prof
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=48
#SBATCH --mem=180G
#SBATCH --exclude=cbhm[0001-0320]
#SBATCH --time=00:25:00
#SBATCH --output=results/profiling/%x_%j.out

set -euo pipefail

if [ -z "${BASE_DIR:-}" ]; then
    if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/case_setup" ]; then
        BASE_DIR="$SLURM_SUBMIT_DIR"
    elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -d "$SLURM_SUBMIT_DIR/../case_setup" ]; then
        BASE_DIR="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
    else
        BASE_DIR="/home/nsmapplication/samirs/IIT_KGP/case-studies/01-openfoam-naca0012-transonic"
    fi
fi

mkdir -p "$BASE_DIR/results/profiling"

set +u
unset PYTHONPATH
. /home/nsmapplication/samirs/spack/spack/share/spack/setup-env.sh
spack load openfoam
. /home/apps/oneapi/2026.1/oneapi-vars.sh --force >/dev/null 2>&1
. /home/apps/intel/2024/vtune/2024.2/vtune-vars.sh
set -u

export LC_ALL=C LANG=C
export OMP_NUM_THREADS=1
export FI_PROVIDER="verbs;ofi_rxm"
export I_MPI_FABRICS=shm:ofi
export I_MPI_PIN=1
export I_MPI_PIN_DOMAIN=core
export I_MPI_PIN_ORDER=bunch
export I_MPI_HYDRA_BOOTSTRAP=slurm

NP="${SLURM_NTASKS:-48}"
WORKDIR="$BASE_DIR/.work_prof_${SLURM_JOB_ID:-$$}"
PYTHON_BIN="/usr/bin/python3"
PROF_ITERS=300

cleanup() {
    rm -rf "$WORKDIR"
}
trap cleanup EXIT

rm -rf "$WORKDIR"
cp -r "$BASE_DIR/case_setup" "$WORKDIR"
cd "$WORKDIR"
cp -r 0.orig 0

foamDictionary system/controlDict -entry endTime -set "$PROF_ITERS"
foamDictionary system/controlDict -entry writeInterval -set 1000
foamDictionary system/controlDict -entry functions/forceCoeffs/writeInterval -set "$PROF_ITERS"
foamDictionary system/decomposeParDict -entry numberOfSubdomains -set "$NP"

echo "=== Building 320k mesh once ==="
blockMesh > log.blockMesh 2>&1
transformPoints -scale '(1 0 1)' > log.transformPoints 2>&1
extrudeMesh > log.extrudeMesh 2>&1
sed -i 's/type            empty;/type            symmetryPlane;/g' constant/polyMesh/boundary
sed -i 's/inGroups        1(empty);/inGroups        1(symmetryPlane);/g' constant/polyMesh/boundary

# ------------------------------------------------------------------
# Part 1: Decomposition method tuning comparison (48 ranks)
# ------------------------------------------------------------------
DECOMP_CSV="$BASE_DIR/results/profiling/decomposition_comparison.csv"
echo "method,proc_boundary_faces,min_cells,max_cells,max_cell_imbalance_pct,exec_time_s,clock_time_s,wall_time_s" > "$DECOMP_CSV"

run_decomp_case() {
    local LABEL="$1"
    local METHOD="$2"
    local NXYZ="$3"

    rm -rf processor*
    cat > system/decomposeParDict << EOF
FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }
numberOfSubdomains $NP;
method $METHOD;
EOF
    if [ -n "$NXYZ" ]; then
        cat >> system/decomposeParDict << EOF
hierarchicalCoeffs
{
    n           $NXYZ;
    delta       0.001;
    order       xyz;
}
EOF
    fi

    decomposePar -force > "log.decompose_${LABEL}" 2>&1
    cp "log.decompose_${LABEL}" "$BASE_DIR/results/profiling/log_decompose_${LABEL}.txt"

    local T0 T1 WALL_S
    T0=$($PYTHON_BIN -c "import time; print(time.time())")
    mpirun -np "$NP" rhoSimpleFoam -parallel > "log.solver_${LABEL}" 2>&1
    T1=$($PYTHON_BIN -c "import time; print(time.time())")
    WALL_S=$($PYTHON_BIN -c "print(f'{($T1) - ($T0):.4f}')")
    cp "log.solver_${LABEL}" "$BASE_DIR/results/profiling/log_solver_${LABEL}.txt"

    $PYTHON_BIN - "$LABEL" "log.decompose_${LABEL}" "log.solver_${LABEL}" "$WALL_S" "$BASE_DIR/scripts" >> "$DECOMP_CSV" << 'PYEOF'
import re
import sys
from pathlib import Path

label, dlog_p, slog_p, wall_s, sdir = sys.argv[1:6]
sys.path.insert(0, sdir)
from parse_openfoam_logs import parse_solver_log

dtxt = Path(dlog_p).read_text(errors="ignore")
# Sum processor boundary faces across all ranks
faces_matches = re.findall(r"Processor\s+\d+\s*\n(?:.*\n)*?\s*Number of faces shared with other processors\s*:\s*(\d+)", dtxt)
if not faces_matches:
    faces_matches = re.findall(r"shared with other processors\s*:\s*(\d+)", dtxt)
if not faces_matches:
    # Fallback sum of "Number of processor faces = ..."
    m_tot = re.search(r"Number of processor faces\s*=\s*(\d+)", dtxt)
    total_cut_faces = int(m_tot.group(1)) * 2 if m_tot else 0
else:
    total_cut_faces = sum(int(x) for x in faces_matches)

cell_counts = [int(x) for x in re.findall(r"Number of cells\s*=\s*(\d+)", dtxt)]
min_c = min(cell_counts) if cell_counts else 0
max_c = max(cell_counts) if cell_counts else 0
avg_c = sum(cell_counts) / len(cell_counts) if cell_counts else 1.0
imbal = 100.0 * (max_c - avg_c) / avg_c if cell_counts else 0.0

info = parse_solver_log(Path(slog_p))
print(f"{label},{total_cut_faces},{min_c},{max_c},{imbal:.2f},{info['exec_time_s']:.3f},{info['clock_time_s']:.1f},{float(wall_s):.4f}")
PYEOF
}

echo "=== Part 1: Decomposition Study ==="
run_decomp_case "scotch" "scotch" ""
run_decomp_case "hierarchical_4x2x6" "hierarchical" "(4 2 6)"
run_decomp_case "hierarchical_8x1x6" "hierarchical" "(8 1 6)"

# Restore optimal scotch decomposition for MPI + VTune profiling
rm -rf processor*
foamDictionary system/decomposeParDict -entry method -set scotch
decomposePar -force > log.decompose_prof 2>&1

# ------------------------------------------------------------------
# Part 2: Intel APS MPI Communication Profiling (48 ranks)
# ------------------------------------------------------------------
echo "=== Part 2: Intel APS MPI Profiling (48 ranks, $PROF_ITERS iters) ==="
APS_TXT="$BASE_DIR/results/profiling/aps_mpi_summary_48c.txt"
rm -rf aps_mpi_res "$APS_TXT"
mpirun -np "$NP" aps --collection-mode=mpi -r aps_mpi_res \
    rhoSimpleFoam -parallel > log.solver_mpi_stats 2>&1
aps-report -f aps_mpi_res > "$APS_TXT" 2>&1 || aps-report -s aps_mpi_res > "$APS_TXT" 2>&1 || true

$PYTHON_BIN - "$APS_TXT" "$BASE_DIR/results/profiling/mpi_stats_summary.csv" << 'PYEOF'
import csv
import re
import sys
from pathlib import Path

stats_path = Path(sys.argv[1])
out_csv = Path(sys.argv[2])
text = stats_path.read_text(errors="ignore") if stats_path.exists() else ""

# Parse Intel APS MPI function summary table (aps-report -f) or colon format
rows = []
elapsed_s = 0.0
mpi_total_s = 0.0
for line in text.splitlines():
    m_el = re.search(r"Elapsed Time:\s*([\d.]+)\s*s", line)
    if m_el:
        elapsed_s = float(m_el.group(1))
    m_mp = re.search(r"MPI Time:\s*([\d.]+)\s*s\s+([\d.]+)%", line)
    if m_mp:
        mpi_total_s = float(m_mp.group(1))
    m_tbl = re.match(
        r"^\s*(MPI_\w+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\S+\s+\S+\s+(\d+)\s*$",
        line,
    )
    if m_tbl:
        t_sec = float(m_tbl.group(2))
        pct_mpi = float(m_tbl.group(3))
        calls = int(m_tbl.group(6))
        pct_wall = (100.0 * t_sec / (48.0 * elapsed_s)) if elapsed_s > 0 else pct_mpi
        rows.append({
            "mpi_call": m_tbl.group(1),
            "time_sec": f"{t_sec:.4f}",
            "calls": calls,
            "pct_mpi_time": f"{pct_mpi:.2f}",
            "pct_wall_time": f"{pct_wall:.2f}",
        })
        continue
    m = re.search(r"(MPI_\w+)\s*:\s*([\d.]+)\s*s\s+([\d.]+)\s*%", line)
    if m:
        t_sec = float(m.group(2))
        pct_wall = float(m.group(3))
        pct_mpi = (100.0 * t_sec / mpi_total_s) if mpi_total_s > 0 else pct_wall
        rows.append({
            "mpi_call": m.group(1),
            "time_sec": f"{t_sec:.4f}",
            "calls": 0,
            "pct_mpi_time": f"{pct_mpi:.2f}",
            "pct_wall_time": f"{pct_wall:.2f}",
        })

by_call = {}
for r in rows:
    name = r["mpi_call"]
    if name not in by_call or float(r["time_sec"]) > float(by_call[name]["time_sec"]):
        by_call[name] = r

sorted_rows = sorted(by_call.values(), key=lambda x: float(x["pct_mpi_time"]), reverse=True)
fields = ["mpi_call", "time_sec", "calls", "pct_mpi_time", "pct_wall_time"]
with out_csv.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(sorted_rows)
print(f"Parsed {len(sorted_rows)} MPI routines to {out_csv}")
PYEOF

# ------------------------------------------------------------------
# Part 3: Intel VTune 2024.2 Hotspots on Rank 0 of 48-rank run
# ------------------------------------------------------------------
echo "=== Part 3: Intel VTune 2024.2 Hotspots (-knob sampling-mode=sw, rank 0 of 48) ==="
rm -rf vtune_rank0*
mpirun -np "$NP" -gtool "vtune -collect hotspots -knob sampling-mode=sw -r vtune_rank0:0" \
    rhoSimpleFoam -parallel > "$BASE_DIR/results/profiling/log_solver_vtune.txt" 2>&1

VTUNE_DIR=$(ls -d vtune_rank0* | head -n 1)
vtune -report summary -r "$VTUNE_DIR" -report-output "$BASE_DIR/results/profiling/vtune_summary.txt"
vtune -report hotspots -r "$VTUNE_DIR" -format=csv -csv-delimiter=comma -report-output "$BASE_DIR/results/profiling/vtune_hotspots_raw.csv"

$PYTHON_BIN - "$BASE_DIR/results/profiling/vtune_hotspots_raw.csv" "$BASE_DIR/results/profiling/vtune_hotspots_top.csv" << 'PYEOF'
import csv
import io
import re
import sys
from pathlib import Path

raw_p = Path(sys.argv[1])
out_p = Path(sys.argv[2])

raw_txt = raw_p.read_text(errors="ignore").replace("\r", "\n")
lines = raw_txt.splitlines()
hdr_idx = next((i for i, l in enumerate(lines) if "Function," in l), 0)
hdr_line = lines[hdr_idx]
lines[hdr_idx] = hdr_line[hdr_line.find("Function,"):]
rows = list(csv.DictReader(io.StringIO("\n".join(lines[hdr_idx:]))))
if not rows:
    raise RuntimeError(f"Empty VTune CSV: {raw_p}")

cols = list(rows[0].keys())
func_col = next((c for c in cols if "Function" in c), cols[0])
mod_col = next((c for c in cols if "Module" in c), None)
time_col = next((c for c in cols if "CPU Time" in c and "%" not in c), None)
if time_col is None:
    time_col = next((c for c in cols if "Time" in c), cols[1])

parsed = []
total_time = 0.0
for r in rows:
    try:
        t = float(str(r[time_col]).replace(",", ""))
    except Exception:
        continue
    if t <= 0:
        continue
    total_time += t
    fn = str(r[func_col]).strip()
    mod = str(r[mod_col]).strip() if mod_col else ""
    parsed.append((fn, mod, t))

def shorten_cpp(fn: str, mod: str) -> str:
    # Strip template args cleanly while keeping informative class::method
    s = re.sub(r"<[^<>]*>", "", fn)
    s = re.sub(r"<[^<>]*>", "", s)
    s = re.sub(r"\([^)]*\)", "", s).strip()
    s = s.replace("Foam::", "")
    # Condense long signatures
    if len(s) > 42:
        parts = s.split("::")
        if len(parts) >= 2:
            s = "::".join(parts[-2:])
    if len(s) > 42:
        s = s[:39] + "..."
    if mod and ("mpi" in mod.lower() or "psm" in mod.lower() or "ofi" in mod.lower()):
        tag = "[MPI]"
    else:
        tag = ""
    return f"{s} {tag}".strip()

fields = ["short_name", "function_full", "module", "cpu_time_s", "cpu_pct"]
with out_p.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for fn, mod, t in parsed[:20]:
        pct = 100.0 * t / total_time if total_time > 0 else 0.0
        w.writerow({
            "short_name": shorten_cpp(fn, mod),
            "function_full": fn,
            "module": mod,
            "cpu_time_s": f"{t:.4f}",
            "cpu_pct": f"{pct:.2f}",
        })

print(f"VTune total sampled CPU time: {total_time:.3f}s; wrote top {min(20, len(parsed))} hotspots.")
PYEOF

rm -rf vtune_rank0* processor*
echo "=== Profiling study completed successfully ==="
