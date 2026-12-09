#!/usr/bin/env python3
"""Verification gate for bench_coupling_mpi.

Builds `bench_coupling_mpi` in release, runs it under `mpirun` at 1, 2, 3 and
4 ranks, applies the pass bands to every `RESULT` line, and writes
`plots/coupling_mpi.svg`. Stdlib only.

Bands (all relative to max |x_exact| over the interface and time windows):

  parity_rel             <= 1e-12   distributed vs in-process serial iterate
  parity_rel             == 0       at 1 rank (a one-rank all-reduce is exact)
  exact_rel              <= 1e-8    converged iterate vs closed form
  iters                  == serial  per time window, every rank
  qr_ranks_match         true       IQN-ILS QR filter decisions, every iteration
  omega_dev              <= 1e-12   Aitken omega vs serial, relative, at the first
                                    secant update of each window (O(1) residuals);
                                    omega_dev_all (whole history, ill-conditioned
                                    near convergence) is reported, not gated
  spread                 == 0       every rank holds the same reduced verdict
  unreduced (control)    on >1 rank: parity_rel > 1e-9 or iteration counts
                         differ -- the pre-hook accelerator must be caught
"""

from __future__ import annotations

import math
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))

import sweeplib  # noqa: E402
from sweeplib import BLUE, GREEN, INK, RED, AMBER, txt  # noqa: E402

RANKS = [1, 2, 3, 4]
N = 4096
PLOT_PATH = os.path.join(SCRIPT_DIR, "plots", "coupling_mpi.svg")


def run_all(exe):
    rows, failures = [], []
    for nranks in RANKS:
        proc = sweeplib.mpirun(nranks, [exe, "--n", N])
        got = []
        for line in proc.stdout.splitlines():
            if line.startswith("RESULT "):
                got.append(sweeplib.kv(line[len("RESULT "):]))
        if proc.returncode != 0:
            failures.append(f"{nranks} rank(s): exit code {proc.returncode} (binary's own gate)")
        if len(got) != 2:
            failures.append(f"{nranks} rank(s): expected 2 RESULT lines, got {len(got)}")
        rows.extend(got)
    return rows, failures


def check(rows):
    failures = []
    for r in rows:
        tag = f"{r['accel']} at {r['ranks']} rank(s)"
        nr = int(r["ranks"])
        par = float(r["parity_rel"])
        if not par <= 1e-12:
            failures.append(f"{tag}: parity_rel {par:.3e} > 1e-12")
        if nr == 1 and par != 0.0:
            failures.append(f"{tag}: parity_rel {par:.3e} != 0 at one rank")
        ex = float(r["exact_rel"])
        if not ex <= 1e-8:
            failures.append(f"{tag}: exact_rel {ex:.3e} > 1e-8")
        if r["iters"] != r["serial_iters"]:
            failures.append(f"{tag}: iters {r['iters']} != serial {r['serial_iters']}")
        if r["qr_ranks_match"] != "true":
            failures.append(f"{tag}: IQN-ILS QR rank history differs from serial")
        if not float(r["omega_dev"]) <= 1e-12:
            failures.append(f"{tag}: Aitken first-secant omega deviates {r['omega_dev']} (rel)")
        if float(r["spread"]) != 0.0:
            failures.append(f"{tag}: ranks disagree on the reduced verdict (spread {r['spread']})")
        if nr > 1:
            ur = float(r["unreduced_parity_rel"])
            if not (ur > 1e-9 or r["unreduced_iters_differ"] == "true"):
                failures.append(
                    f"{tag}: negative control not caught (unreduced parity {ur:.3e}, same iters)"
                )
        if r["ok"] != "true":
            failures.append(f"{tag}: binary reported ok=false")
    return failures


def log_y(val, lo, hi, top, height):
    val = max(val, 10.0 ** lo)
    return top + height * (hi - math.log10(val)) / (hi - lo)


def write_plot(rows, passed):
    W, H = 920, 470
    parts = sweeplib.document(
        W,
        H,
        "Partitioned coupling accelerators under MPI: rank-count parity",
        f"field_transfer accelerate_reduced (CommReduction) vs serial, N={N}, 3 time windows",
        failed=not passed,
    )
    # One panel: log10 relative difference vs ranks, per accelerator, reduced
    # (filled) and unreduced control (hollow).
    x0, y0, pw, ph = 90, 90, 520, 300
    lo, hi = -17.0, 0.0
    parts.extend(sweeplib.panel(x0, y0, x0 + pw, y0 + ph, "max |x_p - x_serial| / max |x|"))
    for e in range(int(lo), int(hi) + 1, 2):
        yy = log_y(10.0 ** e, lo, hi, y0, ph)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        parts.append(txt(x0 - 6, yy + 4, f"1e{e}", size=10, anchor="end"))
    for band, label in [(1e-12, "parity band 1e-12"), (1e-9, "control threshold 1e-9")]:
        yy = log_y(band, lo, hi, y0, ph)
        parts.append(
            f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="{AMBER}" stroke-dasharray="5,4"/>'
        )
        parts.append(txt(x0 + pw - 4, yy - 4, label, size=10, anchor="end", color=AMBER))
    xs = {nr: x0 + 60 + i * (pw - 120) / (len(RANKS) - 1) for i, nr in enumerate(RANKS)}
    for nr, xx in xs.items():
        parts.append(txt(xx, y0 + ph + 16, f"{nr} rank{'s' if nr > 1 else ''}", size=11, anchor="middle"))
    colors = {"aitken": BLUE, "iqn_ils": GREEN}
    off = {"aitken": -8, "iqn_ils": 8}
    for r in rows:
        nr, acc = int(r["ranks"]), r["accel"]
        xx = xs[nr] + off[acc]
        par = float(r["parity_rel"])
        yy = log_y(par, lo, hi, y0, ph)
        parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="5" fill="{colors[acc]}"/>')
        if nr > 1:
            ur = float(r["unreduced_parity_rel"])
            yu = log_y(ur, lo, hi, y0, ph)
            parts.append(
                f'<circle cx="{xx:.1f}" cy="{yu:.1f}" r="5" fill="none" stroke="{colors[acc]}" stroke-width="2"/>'
            )
    parts.append(txt(x0 + 6, y0 + ph - 8, "0 is drawn at 1e-17", size=9, color=INK))

    # Legend + table
    lx, ly = 640, 100
    items = [
        (BLUE, True, "Aitken, reduced (this PR)"),
        (BLUE, False, "Aitken, unreduced (pre-hook)"),
        (GREEN, True, "IQN-ILS, reduced (this PR)"),
        (GREEN, False, "IQN-ILS, unreduced (pre-hook)"),
    ]
    for k, (c, filled, label) in enumerate(items):
        yy = ly + 18 * k
        fill = c if filled else "none"
        parts.append(f'<circle cx="{lx + 6}" cy="{yy}" r="5" fill="{fill}" stroke="{c}" stroke-width="2"/>')
        parts.append(txt(lx + 18, yy + 4, label, size=11))
    ty = ly + 100
    parts.append(txt(lx, ty, "ranks  accel     iters    exact_rel", size=10, weight="bold"))
    for k, r in enumerate(rows):
        parts.append(
            txt(
                lx,
                ty + 15 * (k + 1),
                f"{r['ranks']:>3}   {r['accel']:<8} {r['iters']:<9} {float(r['exact_rel']):.1e}",
                size=10,
                color=GREEN if r["ok"] == "true" else RED,
            )
        )
    parts.append(sweeplib.footer(H, "Generated by examples/bench_coupling_mpi/sweep.py (stdlib SVG)"))
    sweeplib.write_svg(PLOT_PATH, parts)


def main():
    exe = sweeplib.build_release("bench_coupling_mpi")
    rows, failures = run_all(exe)
    failures += check(rows)
    passed = not failures
    if rows:
        write_plot(rows, passed)
    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    if not passed:
        print("CHECKS FAILED")
        sys.exit(1)
    print(f"PASS: bench_coupling_mpi, {len(rows)} rows over ranks {RANKS}")


if __name__ == "__main__":
    main()
