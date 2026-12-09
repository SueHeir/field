#!/usr/bin/env python3
"""
bench_gmg_poisson -- verification gate for crates/field_gmg, driven the way a
non-CFD consumer (steady heat conduction, Darcy pore pressure) drives it.

    python3 examples/bench_gmg_poisson/sweep.py            # build + run + gate + plot

The binary prints one `RESULT key=value ...` line per measurement. This script
runs each case as its own process, parses those lines, gates them against the
bands below, writes results/<host-arch>.json and regenerates plots/.

Bands (all fixed from the method, before any run; none is fitted to the data):

  MMS ladders (3-D: dirichlet, mixed, neumann, periodic, n = 8..128;
               2-D: mixed, n = 16..512)
    * every successive observed L2 order p = log2(e_h / e_{h/2}) in [1.9, 2.1]
      -- the cell-centred two-point stencil with ghost-cell Dirichlet/Neumann
      closure is second order (design order 2.0);
    * every solve converged=true with relative residual <= 1e-12 (the rtol asked).
  linear     a linear field is reproduced exactly by the stencil and both lifts:
             relative max error <= 1e-10 (solver rtol 1e-14 times a conditioning
             allowance of 1e4 ~ (n_max)^2 for n_max = 64 cells per axis).
  darcy      reconstructed face flux q = -K grad p: per-cell mass imbalance
             max|div q - s| / max|s| <= 1e-9, global in = out balance <= 1e-10.
  symmetry   <x, M^-1 y> = <y, M^-1 x> and <x, L y> = <y, L x> to <= 1e-12 relative,
             <x, M^-1 x> > 0 (PCG needs an SPD preconditioner).
  falsify    the Dirichlet ladder with a wrong lift weight (1/h^2) must FAIL the
             order band above; the gate passes only if it does.
  threshold  a level runs on Rayon iff cells >= PARALLEL_CELL_THRESHOLD and nz > 1.

Variable-coefficient operator sigma phi - div(beta grad phi) = f
(GmgPcgSolver::with_coefficients; the operator a material-response conduction
or Darcy solver with k(x), K(x) and an implicit capacity term actually needs):

  varmms     smooth k(x) (contrast ~7) at face centres, n = 8..128: mixed D/N
             data with sigma = 0, and all-Neumann with sigma > 0 (which the
             solver must report as non-singular). Same order band [1.9, 2.1]
             and the same converged / rel_res <= 1e-12 requirement as above.
  layered    three-layer series conduction, k = 0.05 / 50 / 0.5 W/m/K (contrast
             1e3), layers normal to x and to z, harmonic face mean: the two-point
             harmonic stencil is exact for the piecewise-linear solution, so
             max |T - T_exact| / (T_hot - T_cold) <= 1e-10 (rtol 1e-14 times a
             conditioning allowance 1e4) and every interior face flux equals the
             series-resistance flux q = dT / sum(L_i/k_i) to <= 1e-9 relative
             (one more decade: a flux is a difference of two temperatures over
             h, scaled by k).
  layered_falsify  the same problem with an arithmetic face mean must FAIL the
             layered temperature band; the gate passes only if it does.
  varsym     log-uniform random face beta in [1e-3, 1e3] (white noise, contrast
             1e6) +/- random sigma, six grids: symmetry <= 1e-12 as above,
             M^-1 positive, and the PCG solve converges (iteration count
             reported, not gated).

PCG iteration counts are reported and plotted, not gated: the hierarchy is a fixed
3 levels, so the coarsest problem grows with n and the count is not expected to be
mesh-independent (see README, "Where this check is weak").

Exit code 0 and "ALL CHECKS PASSED" on success; non-zero and "CHECKS FAILED"
otherwise.
"""

import json
import math
import os
import platform
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))
from sweeplib import (  # noqa: E402
    BLUE, GREEN, AMBER, RED, PURPLE, MUTED, INK, GRID,
    build_release, kv, document, panel, footer, write_svg, txt,
)

CASES = ["symmetry", "linear", "darcy", "falsify", "mms2d", "mms", "varsym", "layered", "varmms"]
ORDER_LO, ORDER_HI = 1.9, 2.1
REL_RES_MAX = 1e-12
LINEAR_MAX = 1e-10
DARCY_CELL_MAX = 1e-9
DARCY_GLOBAL_MAX = 1e-10
SYM_MAX = 1e-12
LAYER_T_MAX = 1e-10
LAYER_Q_MAX = 1e-9
THRESHOLD = 65536
CASE_TIMEOUT_S = 600

failures = []


def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def run_case(exe, case):
    print(f"+ {exe} {case}", flush=True)
    p = subprocess.run([exe, case], capture_output=True, text=True,
                       timeout=CASE_TIMEOUT_S)
    sys.stdout.write(p.stdout)
    if p.returncode != 0 or f"DONE {case}" not in p.stdout:
        sys.stderr.write(p.stderr)
        check(False, f"case {case} exited {p.returncode} without DONE")
        return []
    return [kv(l) for l in p.stdout.splitlines() if l.startswith("RESULT ")]


def orders(errs):
    return [math.log2(a / b) for a, b in zip(errs, errs[1:])]


def gate(rows):
    by = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r)

    print("\n== symmetry / Rayon threshold ==")
    for r in by.get("symmetry", []):
        ps, os_ = float(r["prec_sym_rel"]), float(r["op_sym_rel"])
        check(ps <= SYM_MAX and os_ <= SYM_MAX and r["prec_positive"] == "true",
              f"symmetry {r['grid']}: prec {ps:.2e}, op {os_:.2e}, positive={r['prec_positive']}")

    print("\n== linear field, non-homogeneous lifts ==")
    for r in by.get("linear", []):
        e = float(r["rel_linf"])
        check(r["converged"] == "true" and e <= LINEAR_MAX,
              f"linear {r['n']}: rel max err {e:.2e} <= {LINEAR_MAX:.0e}")

    print("\n== Darcy face-flux mass balance ==")
    for r in by.get("darcy", []):
        c, g = float(r["cell_imbalance_rel"]), float(r["global_balance_rel"])
        check(r["converged"] == "true" and c <= DARCY_CELL_MAX,
              f"darcy per-cell imbalance {c:.2e} <= {DARCY_CELL_MAX:.0e}")
        check(g <= DARCY_GLOBAL_MAX, f"darcy global balance {g:.2e} <= {DARCY_GLOBAL_MAX:.0e}")

    print("\n== falsification: a wrong Dirichlet lift must fail the order gate ==")
    fal = sorted(by.get("falsify", []), key=lambda r: int(r["n"]))
    fords = orders([float(r["l2"]) for r in fal])
    would_pass = len(fords) >= 3 and all(ORDER_LO <= p <= ORDER_HI for p in fords)
    check(len(fords) >= 3 and not would_pass,
          f"wrong lift (1/h^2): orders {', '.join(f'{p:.3f}' for p in fords)} rejected by the [{ORDER_LO}, {ORDER_HI}] band")

    print("\n== MMS order of accuracy ==")
    ladders = {}
    for r in by.get("mms", []) + by.get("mms2d", []):
        ladders.setdefault(r["bc"], []).append(r)
        rr = float(r["rel_res"])
        check(r["converged"] == "true" and rr <= REL_RES_MAX,
              f"{r['bc']} n={r['n']}: converged, rel_res {rr:.2e}, {r['iters']} iters")
    for bc, lad in ladders.items():
        lad.sort(key=lambda r: int(r["n"]))
        ords = orders([float(r["l2"]) for r in lad])
        check(len(ords) >= 3 and all(ORDER_LO <= p <= ORDER_HI for p in ords),
              f"{bc}: L2 orders {', '.join(f'{p:.3f}' for p in ords)} in [{ORDER_LO}, {ORDER_HI}]")

    print("\n== variable coefficient: symmetry and convergence on rough beta ==")
    for r in by.get("varsym", []):
        ps, os_ = float(r["prec_sym_rel"]), float(r["op_sym_rel"])
        check(ps <= SYM_MAX and os_ <= SYM_MAX and r["prec_positive"] == "true"
              and r["converged"] == "true",
              f"varsym {r['grid']}: prec {ps:.2e}, op {os_:.2e}, positive={r['prec_positive']}, "
              f"converged in {r['iters']} iters")

    print("\n== variable coefficient: layered series conduction (exact) ==")
    for r in by.get("layered", []):
        te, qe = float(r["rel_temp_err"]), float(r["rel_flux_err"])
        check(r["converged"] == "true" and te <= LAYER_T_MAX and qe <= LAYER_Q_MAX,
              f"layered axis={r['axis']} {r['n']} contrast {r['contrast']}: T err {te:.2e} <= {LAYER_T_MAX:.0e}, "
              f"flux err {qe:.2e} <= {LAYER_Q_MAX:.0e} ({r['iters']} iters)")
    lf = by.get("layered_falsify", [])
    check(len(lf) == 1 and float(lf[0]["rel_temp_err"]) > LAYER_T_MAX,
          "arithmetic face mean rejected by the layered band: T err "
          + (f"{float(lf[0]['rel_temp_err']):.2e}" if lf else "missing"))

    print("\n== variable coefficient: MMS order ==")
    vl = {}
    for r in by.get("varmms", []):
        vl.setdefault(r["bc"], []).append(r)
        rr = float(r["rel_res"])
        check(r["converged"] == "true" and rr <= REL_RES_MAX,
              f"varmms {r['bc']} n={r['n']}: converged, rel_res {rr:.2e}, {r['iters']} iters")
        if r["bc"] == "neumann_sigma":
            check(r["singular"] == "false", f"varmms neumann_sigma n={r['n']}: sigma > 0 detected as non-singular")
    for bc, lad in vl.items():
        lad.sort(key=lambda r: int(r["n"]))
        ords = orders([float(r["l2"]) for r in lad])
        check(len(ords) >= 3 and all(ORDER_LO <= p <= ORDER_HI for p in ords),
              f"varmms {bc}: L2 orders {', '.join(f'{p:.3f}' for p in ords)} in [{ORDER_LO}, {ORDER_HI}]")
    check(set(vl) == {"mixed_k", "neumann_sigma"}, f"varmms ladders present: {sorted(vl)}")
    ladders.update({"var:" + k: v for k, v in vl.items()})

    print("\n== coarse-level Rayon avoidance ==")
    for r in rows:
        if "lvl_parallel" not in r:
            continue
        cells = int(r["cells"])
        flags = r["lvl_parallel"]
        is3d = r.get("bc") != "mixed2d" and r.get("grid") != "neumann2d"
        # level l has cells / 8^l cells in 3-D when every axis coarsens (all ladders here do)
        want = "".join(
            "1" if is3d and cells // (8 ** l) >= THRESHOLD else "0"
            for l in range(len(flags)))
        check(flags == want, f"{r['case']} {r.get('bc', r.get('grid', ''))} "
              f"cells={cells}: parallel flags {flags} (expected {want})")
    return ladders


def plot(ladders, failed, host):
    W, H = 900, 760
    parts = document(W, H, "bench_gmg_poisson -- field_gmg as a conduction / Darcy solver",
                     f"cell-centred -lap(phi)=f, GMG-PCG rtol 1e-12; host {host}", failed)
    colors = {"dirichlet": BLUE, "mixed": GREEN, "neumann": AMBER,
              "periodic": PURPLE, "mixed2d": RED,
              "var:mixed_k": INK, "var:neumann_sigma": MUTED}

    def panel_loglog(y0, y1, key, title, ylog=True):
        x0, x1 = 80, W - 220
        parts.extend(panel(x0, y0, x1, y1, title))
        pts_all = [(int(r["n"]), float(r[key])) for lad in ladders.values() for r in lad]
        nx = [math.log2(n) for n, _ in pts_all]
        vy = [math.log10(v) if ylog else v for _, v in pts_all]
        xmin, xmax = min(nx) - 0.2, max(nx) + 0.2
        ymin, ymax = min(vy), max(vy)
        pad = 0.08 * (ymax - ymin or 1)
        ymin, ymax = ymin - pad, ymax + pad

        def X(n):
            return x0 + (math.log2(n) - xmin) / (xmax - xmin) * (x1 - x0)

        def Y(v):
            vv = math.log10(v) if ylog else v
            return y1 - (vv - ymin) / (ymax - ymin) * (y1 - y0)

        for e in range(int(math.floor(ymin)), int(math.ceil(ymax)) + 1) if ylog else []:
            if ymin <= e <= ymax:
                y = y1 - (e - ymin) / (ymax - ymin) * (y1 - y0)
                parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}"/>')
                parts.append(txt(x0 - 6, y + 4, f"1e{e}", size=9, color=MUTED, anchor="end"))
        if not ylog:
            for v in range(int(ymin) // 10 * 10, int(ymax) + 10, 10):
                if ymin <= v <= ymax:
                    y = Y(v)
                    parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}"/>')
                    parts.append(txt(x0 - 6, y + 4, str(v), size=9, color=MUTED, anchor="end"))
        for n in sorted({n for n, _ in pts_all}):
            parts.append(txt(X(n), y1 + 14, str(n), size=9, color=MUTED, anchor="middle"))
        parts.append(txt((x0 + x1) / 2, y1 + 28, "cells per axis n", size=10, anchor="middle"))
        if ylog:
            lad = ladders["dirichlet"]
            n0, e0 = int(lad[0]["n"]), float(lad[0][key]) * 1.6
            ref = [(n0, e0), (int(lad[-1]["n"]), e0 * (n0 / int(lad[-1]["n"])) ** 2)]
            parts.append(f'<polyline fill="none" stroke="{INK}" stroke-dasharray="5,4" '
                         f'points="{" ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in ref)}"/>')
        ly = y0 + 16
        for bc, lad in ladders.items():
            c = colors.get(bc, INK)
            pts = " ".join(f"{X(int(r['n'])):.1f},{Y(float(r[key])):.1f}" for r in lad)
            parts.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{pts}"/>')
            for r in lad:
                parts.append(f'<circle cx="{X(int(r["n"])):.1f}" cy="{Y(float(r[key])):.1f}" r="3" fill="{c}"/>')
            label = bc
            if ylog:
                ords = orders([float(r[key]) for r in lad])
                label += f"  p = {min(ords):.2f}..{max(ords):.2f}"
            parts.append(txt(x1 + 12, ly, label, size=10, color=c))
            ly += 16
        if ylog:
            parts.append(txt(x1 + 12, ly, "- - slope 2 (h^2)", size=10, color=INK))

    panel_loglog(90, 380, "l2", "MMS L2 error vs n (band: every successive order in [1.9, 2.1]); var: = variable k(x)")
    panel_loglog(440, 700, "iters", "PCG iterations to rtol 1e-12 (reported, not gated)", ylog=False)
    parts.append(footer(H, "3-D ladders n = 8..128 (2.1M cells); 2-D mixed ladder n = 16..512. "
                           "Regenerate: python3 examples/bench_gmg_poisson/sweep.py"))
    write_svg(os.path.join(SCRIPT_DIR, "plots", "gmg_poisson.svg"), parts)


def main():
    exe = build_release("bench_gmg_poisson")
    rows = []
    for c in CASES:
        rows += run_case(exe, c)
    ladders = gate(rows)
    host = f"{platform.node().split('.')[0]}-{platform.machine()}"
    os.makedirs(os.path.join(SCRIPT_DIR, "results"), exist_ok=True)
    out = os.path.join(SCRIPT_DIR, "results", f"{platform.machine()}.json")
    with open(out, "w") as fh:
        json.dump({"host": host, "rows": rows, "failures": failures}, fh, indent=1)
    print(f"wrote {os.path.relpath(out, REPO_ROOT)}")
    if all(k in ladders for k in ("dirichlet", "mixed", "neumann", "periodic", "mixed2d")):
        plot(ladders, bool(failures), host)
    else:
        check(False, "missing MMS ladders; plot not written")
    if failures:
        print(f"\nCHECKS FAILED ({len(failures)})")
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
