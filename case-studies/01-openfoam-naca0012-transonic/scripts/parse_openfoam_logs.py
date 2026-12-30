#!/usr/bin/env python3
"""Parse OpenFOAM v2512 rhoSimpleFoam logs, solverInfo, forceCoeffs, and surface raw files."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


RESIDUAL_RE = re.compile(
    r"Solving for (?P<field>\w+),\s+Initial residual = (?P<init>[^,]+),\s+"
    r"Final residual = (?P<final>[^,]+),\s+No Iterations (?P<iters>\d+)"
)
TIME_RE = re.compile(r"^Time = (\d+)\s*$")
EXEC_RE = re.compile(r"ExecutionTime = ([\d.eE+-]+) s\s+ClockTime = ([\d.eE+-]+) s")
CELLS_RE = re.compile(r"selected (\d+) cell\(s\)")
YPLUS_RE = re.compile(r"patch aerofoil y\+ : min = ([\d.eE+-]+), max = ([\d.eE+-]+), average = ([\d.eE+-]+)")


def parse_solver_log(log_path: Path) -> Dict:
    """Extract per-iteration residuals, timing, cell count, and yPlus from rhoSimpleFoam log."""
    text = log_path.read_text(errors="ignore")
    n_cells = None
    m_cells = CELLS_RE.search(text)
    if m_cells:
        n_cells = int(m_cells.group(1))

    yplus = None
    m_yp = YPLUS_RE.search(text)
    if m_yp:
        yplus = {
            "min": float(m_yp.group(1)),
            "max": float(m_yp.group(2)),
            "avg": float(m_yp.group(3)),
        }

    records: List[Dict] = []
    cur: Optional[Dict] = None
    for line in text.splitlines():
        mt = TIME_RE.match(line.strip())
        if mt:
            if cur is not None:
                records.append(cur)
            cur = {"iter": int(mt.group(1))}
            continue
        if cur is None:
            continue
        mr = RESIDUAL_RE.search(line)
        if mr:
            fld = mr.group("field")
            cur[f"{fld}_init"] = float(mr.group("init"))
            cur[f"{fld}_final"] = float(mr.group("final"))
            cur[f"{fld}_iters"] = int(mr.group("iters"))
            continue
        me = EXEC_RE.search(line)
        if me:
            cur["exec_time_s"] = float(me.group(1))
            cur["clock_time_s"] = float(me.group(2))
    if cur is not None:
        records.append(cur)

    final_exec = records[-1].get("exec_time_s") if records else None
    final_clock = records[-1].get("clock_time_s") if records else None
    return {
        "n_cells": n_cells,
        "n_iters": len(records),
        "exec_time_s": final_exec,
        "clock_time_s": final_clock,
        "yplus": yplus,
        "history": records,
    }


def parse_force_coeffs(dat_path: Path) -> List[Dict]:
    """Read OpenFOAM postProcessing/forceCoeffs/0/coefficient.dat."""
    rows: List[Dict] = []
    if not dat_path.exists():
        return rows
    headers: List[str] = []
    for line in dat_path.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            if "Time" in s and "Cd" in s and "Cl" in s:
                headers = s.lstrip("#").split()
            continue
        vals = s.split()
        if headers and len(vals) == len(headers):
            row = {h: float(v) if h != "Time" else int(float(v)) for h, v in zip(headers, vals)}
        else:
            row = {
                "Time": int(float(vals[0])),
                "Cd": float(vals[1]),
                "Cl": float(vals[4]),
                "CmPitch": float(vals[7]) if len(vals) > 7 else 0.0,
            }
        rows.append(row)
    return rows


def parse_raw_surface_cp(
    raw_path: Path, p_inf: float = 100000.0, rho_inf: float = 1.166402, u_inf: float = 260.0
) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """Parse raw aerofoil surface pressure into (upper, lower) sorted by x/c.

    For spanwise-extruded meshes (nLayers > 1), averages pressure across
    identical (x, z) stations along y so each chordwise station is single-valued.
    """
    q_inf = 0.5 * rho_inf * u_inf * u_inf
    stations: Dict[Tuple[float, float], List[float]] = {}
    for line in raw_path.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        x, _y, z, p = map(float, s.split()[:4])
        key = (round(x, 7), round(z, 7))
        stations.setdefault(key, []).append((p - p_inf) / q_inf)

    upper: List[Tuple[float, float, float]] = []
    lower: List[Tuple[float, float, float]] = []
    for (x, z), cps in stations.items():
        cp_avg = sum(cps) / len(cps)
        if z >= 0.0:
            upper.append((x, z, cp_avg))
        else:
            lower.append((x, z, cp_avg))
    upper.sort(key=lambda t: t[0])
    lower.sort(key=lambda t: t[0])
    return upper, lower


def write_residuals_csv(history: List[Dict], out_csv: Path) -> None:
    fields = ["iter", "Ux_init", "Uz_init", "e_init", "p_init", "k_init", "omega_init", "exec_time_s", "clock_time_s"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in history:
            w.writerow({k: row.get(k, "") for k in fields})
