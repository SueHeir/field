#!/usr/bin/env python3
"""Validation gate for `field_incomp` (`examples/bench_incomp_ns`).

Runs the three validation benchmarks:
  1. 2-D Ghia et al. (1982) lid-driven cavity at Re = 100 (64x64) and Re = 1000 (128x128)
  2. 3-D Re = 100 stationary isothermal sphere drag & Nusselt (Pr = 0.71, zero
     empirical closures, < 1e-13 discrete thermal conservation)
  3. 3-D Re_tau = 180 turbulent channel flow with WALE LES vs Moser, Kim & Mansour (1999)

Stdlib only (no numpy/matplotlib). Regenerates committed SVGs in `plots/`.
"""

from __future__ import annotations

import csv
import math
import os
import platform
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))

from sweeplib import (  # noqa: E402
    AMBER,
    BLUE,
    GREEN,
    GRID,
    INK,
    MUTED,
    PURPLE,
    RED,
    build_release,
    document,
    footer,
    kv,
    panel,
    panel_box,
    polyline_points,
    sx,
    sy,
    txt,
    write_svg,
)

OUT_DIR = os.path.join(SCRIPT_DIR, "out")
PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")


def run_case(exe: str, case: str, extra: list[str] | None = None) -> dict[str, str]:
    cmd = [exe, "--case", case, "--out-dir", OUT_DIR]
    if extra:
        cmd.extend(extra)
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return kv(line)
    raise RuntimeError(f"No RESULT line emitted by case={case}")


def read_csv(path: str) -> list[dict[str, float]]:
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def draw_cavity_svg(res100: dict[str, str], res1000: dict[str, str], failed: bool, host: str) -> None:
    c100 = read_csv(os.path.join(OUT_DIR, "cavity_re100.csv"))
    c1000 = read_csv(os.path.join(OUT_DIR, "cavity_re1000.csv"))

    W, H = 900, 620
    parts = document(
        W,
        H,
        "field_incomp — 2-D Ghia Lid-Driven Cavity (Re = 100, 1000)",
        (
            f"Re=100 (64x64): u_rmse={float(res100['u_rmse']):.4f}, v_rmse={float(res100['v_rmse']):.4f} | "
            f"Re=1000 (128x128): u_rmse={float(res1000['u_rmse']):.4f}, v_rmse={float(res1000['v_rmse']):.4f}"
        ),
        failed,
    )

    # Panel 1: u(0.5, y) vs y
    x0, y0, x1, y1 = panel_box(W, 95, 315)
    pw, ph = x1 - x0, y1 - y0
    parts += panel(x0, y0, x1, y1, "Vertical centerline u(0.5, y) vs Ghia, Ghia & Shin (1982) Table I")

    # Grid lines
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = sx(yv, 0.0, 1.0, x0, pw)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{GRID}"/>')
        parts.append(txt(px, y1 + 14, f"{yv:.2f}", size=10, color=MUTED, anchor="middle"))
    for uv in (-0.5, 0.0, 0.5, 1.0):
        py = sy(uv, -0.5, 1.05, y0, ph)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, py + 4, f"{uv:.1f}", size=10, color=MUTED, anchor="end"))

    # Curves + Ghia markers
    pts100 = sorted(((r["y"], r["u_num"]) for r in c100), key=lambda p: p[0])
    pts1000 = sorted(((r["y"], r["u_num"]) for r in c1000), key=lambda p: p[0])
    parts.append(
        f'<polyline fill="none" stroke="{BLUE}" stroke-width="2" '
        f'points="{polyline_points(pts100, 0.0, 1.0, -0.5, 1.05, x0, y0, pw, ph)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="{RED}" stroke-width="2" '
        f'points="{polyline_points(pts1000, 0.0, 1.0, -0.5, 1.05, x0, y0, pw, ph)}"/>'
    )
    for r in c100:
        cx = sx(r["y"], 0.0, 1.0, x0, pw)
        cy = sy(r["u_ghia"], -0.5, 1.05, y0, ph)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="none" stroke="{BLUE}" stroke-width="1.5"/>')
    for r in c1000:
        cx = sx(r["y"], 0.0, 1.0, x0, pw)
        cy = sy(r["u_ghia"], -0.5, 1.05, y0, ph)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="none" stroke="{RED}" stroke-width="1.5"/>')

    lx = x1 + 18
    parts.append(txt(lx, y0 + 20, "Legend (u vs y)", size=11, weight="bold"))
    parts.append(txt(lx, y0 + 40, "— Re=100 field_incomp", size=10, color=BLUE))
    parts.append(txt(lx, y0 + 56, "o  Re=100 Ghia (1982)", size=10, color=BLUE))
    parts.append(txt(lx, y0 + 76, "— Re=1000 field_incomp", size=10, color=RED))
    parts.append(txt(lx, y0 + 92, "o  Re=1000 Ghia (1982)", size=10, color=RED))
    parts.append(txt(lx, y0 + 120, f"max|div|100: {res100['max_div']}", size=9, color=MUTED))
    parts.append(txt(lx, y0 + 135, f"max|div|1000: {res1000['max_div']}", size=9, color=MUTED))

    # Panel 2: v(x, 0.5) vs x
    x0, y0, x1, y1 = panel_box(W, 365, 580)
    pw, ph = x1 - x0, y1 - y0
    parts += panel(x0, y0, x1, y1, "Horizontal centerline v(x, 0.5) vs Ghia, Ghia & Shin (1982) Table II")

    for xv in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = sx(xv, 0.0, 1.0, x0, pw)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{GRID}"/>')
        parts.append(txt(px, y1 + 14, f"{xv:.2f}", size=10, color=MUTED, anchor="middle"))
    for vv in (-0.6, -0.3, 0.0, 0.3, 0.45):
        py = sy(vv, -0.6, 0.45, y0, ph)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, py + 4, f"{vv:.1f}", size=10, color=MUTED, anchor="end"))

    vpts100 = sorted(((r["x"], r["v_num"]) for r in c100), key=lambda p: p[0])
    vpts1000 = sorted(((r["x"], r["v_num"]) for r in c1000), key=lambda p: p[0])
    parts.append(
        f'<polyline fill="none" stroke="{BLUE}" stroke-width="2" '
        f'points="{polyline_points(vpts100, 0.0, 1.0, -0.6, 0.45, x0, y0, pw, ph)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="{RED}" stroke-width="2" '
        f'points="{polyline_points(vpts1000, 0.0, 1.0, -0.6, 0.45, x0, y0, pw, ph)}"/>'
    )
    for r in c100:
        cx = sx(r["x"], 0.0, 1.0, x0, pw)
        cy = sy(r["v_ghia"], -0.6, 0.45, y0, ph)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="none" stroke="{BLUE}" stroke-width="1.5"/>')
    for r in c1000:
        cx = sx(r["x"], 0.0, 1.0, x0, pw)
        cy = sy(r["v_ghia"], -0.6, 0.45, y0, ph)
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="none" stroke="{RED}" stroke-width="1.5"/>')

    parts.append(txt(lx, y0 + 20, "Mean PCG iters / step", size=11, weight="bold"))
    parts.append(txt(lx, y0 + 40, f"Re=100:  {res100['mean_pcg_iters']} (3-lvl GMG)", size=10, color=INK))
    parts.append(txt(lx, y0 + 58, f"Re=1000: {res1000['mean_pcg_iters']} (3-lvl GMG)", size=10, color=INK))
    parts.append(footer(H, f"Generated by examples/bench_incomp_ns/sweep.py on {host}"))

    write_svg(os.path.join(PLOTS_DIR, "cavity_ghia.svg"), parts, cwd=REPO_ROOT)


def draw_sphere_svg(res: dict[str, str], failed: bool, host: str) -> None:
    hist = read_csv(os.path.join(OUT_DIR, "sphere_history.csv"))
    tmax = max(r["time"] for r in hist)

    W, H = 900, 620
    parts = document(
        W,
        H,
        "field_incomp — 3-D Re = 100 Stationary Isothermal Sphere (Direct-Forcing IBM)",
        (
            f"Grid {res['nx']}x{res['ny']}x{res['nz']} (D/dx={res['d_over_dx']}), Pr={res['pr']} | "
            f"Cd={float(res['cd']):.3f}, Nu={float(res['nusselt']):.3f}, "
            f"max thermal cons err={res['max_thermal_cons_err']}"
        ),
        failed,
    )

    # Panel 1: Cd(t)
    x0, y0, x1, y1 = panel_box(W, 95, 315)
    pw, ph = x1 - x0, y1 - y0
    parts += panel(x0, y0, x1, y1, "Drag coefficient Cd(t) vs Johnson & Patel (1999) / Clift et al. (1978)")

    ymin, ymax = 0.6, 2.0
    for tv in (0.0, 0.25 * tmax, 0.5 * tmax, 0.75 * tmax, tmax):
        px = sx(tv, 0.0, tmax, x0, pw)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{GRID}"/>')
        parts.append(txt(px, y1 + 14, f"{tv:.1f}", size=10, color=MUTED, anchor="middle"))
    for cv in (0.8, 1.0, 1.2, 1.4, 1.8):
        py = sy(cv, ymin, ymax, y0, ph)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, py + 4, f"{cv:.1f}", size=10, color=MUTED, anchor="end"))

    # Reference line Cd = 1.09
    py_ref = sy(1.09, ymin, ymax, y0, ph)
    parts.append(
        f'<line x1="{x0}" y1="{py_ref:.1f}" x2="{x1}" y2="{py_ref:.1f}" '
        f'stroke="{GREEN}" stroke-dasharray="6,4" stroke-width="1.5"/>'
    )
    cd_pts = [(r["time"], min(max(r["cd"], ymin), ymax)) for r in hist]
    parts.append(
        f'<polyline fill="none" stroke="{BLUE}" stroke-width="2" '
        f'points="{polyline_points(cd_pts, 0.0, tmax, ymin, ymax, x0, y0, pw, ph)}"/>'
    )

    lx = x1 + 18
    parts.append(txt(lx, y0 + 20, "Drag (zero closures)", size=11, weight="bold"))
    parts.append(txt(lx, y0 + 40, f"— IBM Cd = {float(res['cd']):.4f}", size=10, color=BLUE))
    parts.append(txt(lx, y0 + 58, "-- Ref Cd = 1.09", size=10, color=GREEN))
    parts.append(txt(lx, y0 + 82, "Coarse-MG parallel:", size=10, weight="bold"))
    parts.append(txt(lx, y0 + 98, f"lvl0={res['lvl0_par']} lvl1={res['lvl1_par']} lvl2={res['lvl2_par']}", size=9, color=MUTED))

    # Panel 2: Nu(t)
    x0, y0, x1, y1 = panel_box(W, 365, 580)
    pw, ph = x1 - x0, y1 - y0
    parts += panel(x0, y0, x1, y1, "Nusselt number Nu(t) vs Feng & Michaelides (2000) / Ranz-Marshall")

    ymin, ymax = 4.0, 11.0
    for tv in (0.0, 0.25 * tmax, 0.5 * tmax, 0.75 * tmax, tmax):
        px = sx(tv, 0.0, tmax, x0, pw)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{GRID}"/>')
        parts.append(txt(px, y1 + 14, f"{tv:.1f}", size=10, color=MUTED, anchor="middle"))
    for nv in (5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
        py = sy(nv, ymin, ymax, y0, ph)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, py + 4, f"{nv:.0f}", size=10, color=MUTED, anchor="end"))

    py_nu = sy(7.35, ymin, ymax, y0, ph)
    parts.append(
        f'<line x1="{x0}" y1="{py_nu:.1f}" x2="{x1}" y2="{py_nu:.1f}" '
        f'stroke="{GREEN}" stroke-dasharray="6,4" stroke-width="1.5"/>'
    )
    nu_pts = [(r["time"], min(max(r["nusselt"], ymin), ymax)) for r in hist]
    parts.append(
        f'<polyline fill="none" stroke="{AMBER}" stroke-width="2" '
        f'points="{polyline_points(nu_pts, 0.0, tmax, ymin, ymax, x0, y0, pw, ph)}"/>'
    )

    parts.append(txt(lx, y0 + 20, "Thermal IBM", size=11, weight="bold"))
    parts.append(txt(lx, y0 + 40, f"— IBM Nu = {float(res['nusselt']):.4f}", size=10, color=AMBER))
    parts.append(txt(lx, y0 + 58, "-- Ref Nu ~ 7.35", size=10, color=GREEN))
    parts.append(txt(lx, y0 + 82, "Thermal conservation:", size=10, weight="bold"))
    parts.append(txt(lx, y0 + 98, f"max err = {res['max_thermal_cons_err']}", size=9, color=INK))
    parts.append(txt(lx, y0 + 114, "gate: < 1.0e-13", size=9, color=MUTED))
    parts.append(footer(H, f"Generated by examples/bench_incomp_ns/sweep.py on {host}"))

    write_svg(os.path.join(PLOTS_DIR, "sphere_drag_nu.svg"), parts, cwd=REPO_ROOT)


def draw_channel_svg(res: dict[str, str], failed: bool, host: str) -> None:
    prof = read_csv(os.path.join(OUT_DIR, f"channel_{res['les']}.csv"))

    W, H = 900, 620
    parts = document(
        W,
        H,
        f"field_incomp — 3-D Turbulent Channel Flow (Re_tau = 180, {res['les'].upper()} LES)",
        (
            f"Grid {res['nx']}x{res['ny']}x{res['nz']} | Ub+={float(res['u_bulk']):.2f} (DNS 15.63), "
            f"Uc+={float(res['u_center']):.2f} (DNS 18.20), Re_tau_meas={float(res['re_tau_meas']):.1f}"
        ),
        failed,
    )

    # Panel 1: U+(y+) vs log10(y+)
    x0, y0, x1, y1 = panel_box(W, 95, 315)
    pw, ph = x1 - x0, y1 - y0
    parts += panel(x0, y0, x1, y1, "Mean velocity U+(y+) vs viscous sublayer and log-law (Moser et al. 1999)")

    lmin, lmax = math.log10(2.0), math.log10(200.0)
    umin, umax = 0.0, 22.0
    for yp in (3, 10, 30, 100, 180):
        px = sx(math.log10(yp), lmin, lmax, x0, pw)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{GRID}"/>')
        parts.append(txt(px, y1 + 14, f"{yp}", size=10, color=MUTED, anchor="middle"))
    for uv in (0, 5, 10, 15, 20):
        py = sy(uv, umin, umax, y0, ph)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, py + 4, f"{uv}", size=10, color=MUTED, anchor="end"))

    # Law of the wall reference lines
    sub_pts = [(math.log10(y), y) for y in (2.0, 4.0, 6.0, 8.0, 11.0)]
    log_pts = [(math.log10(y), (1.0 / 0.41) * math.log(y) + 5.2) for y in (15.0, 30.0, 60.0, 120.0, 180.0)]
    parts.append(
        f'<polyline fill="none" stroke="{MUTED}" stroke-dasharray="4,3" stroke-width="1.5" '
        f'points="{polyline_points(sub_pts, lmin, lmax, umin, umax, x0, y0, pw, ph)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="{GREEN}" stroke-dasharray="6,4" stroke-width="1.5" '
        f'points="{polyline_points(log_pts, lmin, lmax, umin, umax, x0, y0, pw, ph)}"/>'
    )
    u_pts = [(math.log10(max(r["y_plus"], 2.0)), min(r["u_plus"], umax)) for r in prof]
    parts.append(
        f'<polyline fill="none" stroke="{BLUE}" stroke-width="2" '
        f'points="{polyline_points(u_pts, lmin, lmax, umin, umax, x0, y0, pw, ph)}"/>'
    )

    lx = x1 + 18
    parts.append(txt(lx, y0 + 20, "Mean profile", size=11, weight="bold"))
    parts.append(txt(lx, y0 + 40, f"— {res['les'].upper()} LES", size=10, color=BLUE))
    parts.append(txt(lx, y0 + 56, "-- U+ = (1/0.41)ln(y+)+5.2", size=9, color=GREEN))
    parts.append(txt(lx, y0 + 72, "-- U+ = y+", size=9, color=MUTED))
    parts.append(txt(lx, y0 + 96, f"Ub+ = {float(res['u_bulk']):.2f} (laminar: 60)", size=9, color=INK))
    parts.append(txt(lx, y0 + 112, f"Uc+ = {float(res['u_center']):.2f} (laminar: 90)", size=9, color=INK))

    # Panel 2: Reynolds stresses & WALE eddy viscosity
    x0, y0, x1, y1 = panel_box(W, 365, 580)
    pw, ph = x1 - x0, y1 - y0
    parts += panel(x0, y0, x1, y1, "Turbulence intensities (u'_rms+, -<u'v'>+) and WALE eddy viscosity (nu_t/nu)")

    smin, smax = 0.0, 3.5
    for yp in (0, 45, 90, 135, 180):
        px = sx(yp, 0.0, 180.0, x0, pw)
        parts.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y1}" stroke="{GRID}"/>')
        parts.append(txt(px, y1 + 14, f"{yp}", size=10, color=MUTED, anchor="middle"))
    for sv in (0.0, 1.0, 2.0, 3.0):
        py = sy(sv, smin, smax, y0, ph)
        parts.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x1}" y2="{py:.1f}" stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, py + 4, f"{sv:.1f}", size=10, color=MUTED, anchor="end"))

    urms_pts = [(r["y_plus"], min(r["u_rms"], smax)) for r in prof]
    uv_pts = [(r["y_plus"], max(min(r["neg_uv"], smax), 0.0)) for r in prof]
    nut_pts = [(r["y_plus"], min(r["nut_over_nu"], smax)) for r in prof]
    parts.append(
        f'<polyline fill="none" stroke="{RED}" stroke-width="2" '
        f'points="{polyline_points(urms_pts, 0.0, 180.0, smin, smax, x0, y0, pw, ph)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="{BLUE}" stroke-width="2" '
        f'points="{polyline_points(uv_pts, 0.0, 180.0, smin, smax, x0, y0, pw, ph)}"/>'
    )
    parts.append(
        f'<polyline fill="none" stroke="{PURPLE}" stroke-width="2" '
        f'points="{polyline_points(nut_pts, 0.0, 180.0, smin, smax, x0, y0, pw, ph)}"/>'
    )

    parts.append(txt(lx, y0 + 20, "Second-order stats", size=11, weight="bold"))
    parts.append(txt(lx, y0 + 40, f"— u'_rms+ (max {float(res['max_urms']):.2f})", size=10, color=RED))
    parts.append(txt(lx, y0 + 58, f"— -<u'v'>+ (max {float(res['max_neg_uv']):.2f})", size=10, color=BLUE))
    parts.append(txt(lx, y0 + 76, f"— nu_t/nu (max {float(res['max_nut_ratio']):.2f})", size=10, color=PURPLE))
    parts.append(txt(lx, y0 + 96, f"wall nu_t/nu = {float(res['wall_nut_ratio']):.4f}", size=9, color=MUTED))
    parts.append(footer(H, f"Generated by examples/bench_incomp_ns/sweep.py on {host}"))

    write_svg(os.path.join(PLOTS_DIR, "channel_les.svg"), parts, cwd=REPO_ROOT)


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    host = f"{os.environ.get('MAC_RUN_HOST', platform.node())} ({platform.machine()})"

    exe = build_release("bench_incomp_ns")

    res100 = run_case(exe, "cavity100")
    res1000 = run_case(exe, "cavity1000")
    res_sphere = run_case(exe, "sphere")
    res_chan = run_case(exe, "channel")

    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Ghia cavity Re=100
    check(float(res100["time"]) >= 15.0 - 1e-6, f"cavity100 incomplete time={res100['time']} < 15.0")
    check(float(res100["u_rmse"]) <= 0.015, f"cavity100 u_rmse={res100['u_rmse']} > 0.015")
    check(float(res100["v_rmse"]) <= 0.015, f"cavity100 v_rmse={res100['v_rmse']} > 0.015")
    check(float(res100["max_div"]) <= 1e-8, f"cavity100 max_div={res100['max_div']} > 1e-8")
    check(int(res100["mg_levels"]) == 3, f"cavity100 mg_levels={res100['mg_levels']} != 3")

    # 2. Ghia cavity Re=1000
    check(float(res1000["time"]) >= 45.0 - 1e-6, f"cavity1000 incomplete time={res1000['time']} < 45.0")
    check(float(res1000["u_rmse"]) <= 0.025, f"cavity1000 u_rmse={res1000['u_rmse']} > 0.025")
    check(float(res1000["v_rmse"]) <= 0.025, f"cavity1000 v_rmse={res1000['v_rmse']} > 0.025")
    check(float(res1000["max_div"]) <= 1e-8, f"cavity1000 max_div={res1000['max_div']} > 1e-8")
    check(int(res1000["mg_levels"]) == 3, f"cavity1000 mg_levels={res1000['mg_levels']} != 3")

    # 3. 3-D Re=100 sphere drag & Nusselt + <1e-13 thermal conservation + coarse-MG rayon avoidance
    cd = float(res_sphere["cd"])
    nu_s = float(res_sphere["nusselt"])
    t_err = float(res_sphere["max_thermal_cons_err"])
    check(float(res_sphere["time"]) >= 12.0 - 1e-6, f"sphere incomplete time={res_sphere['time']} < 12.0")
    check(0.95 <= cd <= 1.35, f"sphere cd={cd:.4f} outside [0.95, 1.35]")
    check(5.5 <= nu_s <= 9.0, f"sphere nusselt={nu_s:.4f} outside [5.5, 9.0]")
    check(t_err < 1e-13, f"sphere max_thermal_cons_err={t_err:.3e} >= 1e-13")
    check(res_sphere["lvl0_par"] == "true", f"sphere lvl0_par={res_sphere['lvl0_par']} != true")
    check(res_sphere["lvl1_par"] == "false", f"sphere lvl1_par={res_sphere['lvl1_par']} != false")
    check(res_sphere["lvl2_par"] == "false", f"sphere lvl2_par={res_sphere['lvl2_par']} != false")

    # 4. 3-D Re_tau=180 turbulent channel flow (WALE LES)
    ub = float(res_chan["u_bulk"])
    uc = float(res_chan["u_center"])
    rt = float(res_chan["re_tau_meas"])
    uv = float(res_chan["max_neg_uv"])
    urms = float(res_chan["max_urms"])
    wnut = float(res_chan["wall_nut_ratio"])
    mnut = float(res_chan["max_nut_ratio"])
    check(float(res_chan["time"]) >= 4.0 - 1e-6, f"channel incomplete time={res_chan['time']} < 4.0")
    check(int(res_chan["samples"]) > 0, f"channel samples={res_chan['samples']} <= 0")
    check(12.5 <= ub <= 19.0, f"channel u_bulk={ub:.3f} outside [12.5, 19.0]")
    check(15.0 <= uc <= 22.0, f"channel u_center={uc:.3f} outside [15.0, 22.0]")
    check(150.0 <= rt <= 210.0, f"channel re_tau_meas={rt:.2f} outside [150, 210]")
    check(uv >= 0.35, f"channel max_neg_uv={uv:.3f} < 0.35")
    check(urms >= 1.5, f"channel max_urms={urms:.3f} < 1.5")
    check(wnut < mnut, f"channel WALE wall nu_t/nu ({wnut:.4f}) not less than core ({mnut:.4f})")

    cav_fail = any(f.startswith("cavity") for f in failures)
    sph_fail = any(f.startswith("sphere") for f in failures)
    chn_fail = any(f.startswith("channel") for f in failures)

    draw_cavity_svg(res100, res1000, cav_fail, host)
    draw_sphere_svg(res_sphere, sph_fail, host)
    draw_channel_svg(res_chan, chn_fail, host)

    if failures:
        print("\nCHECKS FAILED:")
        for msg in failures:
            print("  -", msg)
        return 1

    print("\nALL CHECKS PASSED (cavity100, cavity1000, sphere, channel)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
