#!/usr/bin/env python3
"""Verification gate for bench_precice_coupling.

Builds and runs `bench_precice_coupling`, checks all FSI added-mass stability
and CHT conservation pass bands, and writes `plots/precice_coupling.svg`.
Stdlib only.
"""

from __future__ import annotations

import math
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))

import sweeplib
from sweeplib import GREEN, RED, txt


def run_binary():
    binary = sweeplib.build_release("bench_precice_coupling")
    proc = sweeplib.sh([binary], capture_output=True, text=True)
    print(proc.stdout, end="")
    fsi_rows = []
    cht_rows = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("RESULT "):
            continue
        fields = sweeplib.kv(line[len("RESULT ") :])
        if fields.get("case") == "fsi_1dof":
            fsi_rows.append(
                {
                    "ratio": float(fields["ratio"]),
                    "explicit_mag": float(fields["explicit_mag"]),
                    "aitken_ok": fields["aitken_ok"] == "true",
                    "aitken_err": float(fields["aitken_err"]),
                    "aitken_avg_iters": float(fields["aitken_avg_iters"]),
                    "iqn_ok": fields["iqn_ok"] == "true",
                    "iqn_err": float(fields["iqn_err"]),
                    "iqn_avg_iters": float(fields["iqn_avg_iters"]),
                }
            )
        elif fields.get("case") == "cht":
            cht_rows.append(
                {
                    "mapper": fields["mapper"],
                    "converged": fields["converged"] == "true",
                    "iters": int(fields["iters"]),
                    "iface_cons_err": float(fields["iface_cons_err"]),
                    "global_bal_err": float(fields["global_bal_err"]),
                    "q_exact_err": float(fields["q_exact_err"]),
                }
            )
    return fsi_rows, cht_rows


def check_bands(fsi_rows, cht_rows):
    failures = []

    if len(fsi_rows) != 4:
        failures.append(f"expected 4 fsi_1dof rows, got {len(fsi_rows)}")
    for r in fsi_rows:
        ratio = r["ratio"]
        if ratio >= 10.0 and not (math.isnan(r["explicit_mag"]) or r["explicit_mag"] > 1e4):
            failures.append(
                f"fsi ratio={ratio}: explicit should diverge (>1e4), got {r['explicit_mag']:.3e}"
            )
        if not r["aitken_ok"] or r["aitken_err"] > 1e-10:
            failures.append(
                f"fsi ratio={ratio}: aitken failed ok={r['aitken_ok']} err={r['aitken_err']:.3e}"
            )
        if not r["iqn_ok"] or r["iqn_err"] > 1e-10:
            failures.append(
                f"fsi ratio={ratio}: iqn_ils failed ok={r['iqn_ok']} err={r['iqn_err']:.3e}"
            )
        if r["iqn_avg_iters"] > 4.0:
            failures.append(
                f"fsi ratio={ratio}: iqn_avg_iters={r['iqn_avg_iters']:.2f} > 4.0"
            )

    if len(cht_rows) != 3:
        failures.append(f"expected 3 cht rows, got {len(cht_rows)}")
    for r in cht_rows:
        m = r["mapper"]
        if not r["converged"]:
            failures.append(f"cht {m}: did not converge")
        if r["iface_cons_err"] > 1e-12:
            failures.append(
                f"cht {m}: iface_cons_err={r['iface_cons_err']:.3e} > 1e-12"
            )
        if r["global_bal_err"] > 1e-11:
            failures.append(
                f"cht {m}: global_bal_err={r['global_bal_err']:.3e} > 1e-11"
            )
        if r["q_exact_err"] > 1e-2:
            failures.append(
                f"cht {m}: q_exact_err={r['q_exact_err']:.3e} > 1e-2"
            )

    return failures


def write_plot(fsi_rows, cht_rows, passed):
    out_path = os.path.join(SCRIPT_DIR, "plots", "precice_coupling.svg")
    w, h = 920, 480

    parts = sweeplib.document(
        w,
        h,
        "preCICE-Parity Coupling & Mismatched-Grid Mapping Verification",
        "field_transfer: IQN-ILS, Aitken, conservative RBF (TPS / Wendland C2) & Nearest-Projection",
        failed=not passed,
    )

    # Panel 1: FSI average coupling iterations vs added-mass ratio
    px0, py0, pw, ph = 60, 90, 380, 310
    parts.append(txt(px0, py0 - 12, "Stiff Added-Mass FSI Oscillator (m_a / m_s)", size=13, weight="bold"))
    parts.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    max_iters = max([r["aitken_avg_iters"] for r in fsi_rows] + [r["iqn_avg_iters"] for r in fsi_rows] + [5.0])
    y_max = math.ceil(max_iters + 1.0)

    n = len(fsi_rows)
    bar_group_w = pw / max(n, 1)
    for idx, r in enumerate(fsi_rows):
        gx = px0 + idx * bar_group_w + 18
        bw = (bar_group_w - 44) / 2.0
        for b_idx, (val, color) in enumerate(
            [(r["aitken_avg_iters"], "#2563eb"), (r["iqn_avg_iters"], "#059669")]
        ):
            bh = (val / y_max) * (ph - 70)
            bx = gx + b_idx * (bw + 6)
            by = py0 + ph - 24 - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            parts.append(txt(bx + bw / 2.0, by - 4, f"{val:.1f}", size=10, anchor="middle", color="#1e293b"))
        parts.append(txt(gx + bw + 3, py0 + ph - 8, f"m_a/m_s={r['ratio']:.0f}", size=10, anchor="middle", color="#334155"))

    # Legend for panel 1
    parts.append(f'<rect x="{px0 + 14}" y="{py0 + 10}" width="10" height="10" fill="#2563eb"/>')
    parts.append(txt(px0 + 30, py0 + 19, "Aitken avg iters/step (err < 1e-10)", size=10, color="#1e293b"))
    parts.append(f'<rect x="{px0 + 14}" y="{py0 + 26}" width="10" height="10" fill="#059669"/>')
    parts.append(txt(px0 + 30, py0 + 35, "IQN-ILS avg iters/step (err < 1e-10)", size=10, color="#1e293b"))
    parts.append(txt(px0 + 14, py0 + 52, "Explicit (omega=1): diverges > 1e4 for m_a/m_s >= 10", size=10, color=RED))

    # Panel 2: Two-domain CHT conservation errors
    qx0, qy0, qw, qh = 490, 90, 390, 310
    parts.append(txt(qx0, qy0 - 12, "Two-Domain CHT Conservation (13 vs 19, k1/k2=10)", size=13, weight="bold"))
    parts.append(f'<rect x="{qx0}" y="{qy0}" width="{qw}" height="{qh}" fill="#f8fafc" stroke="#cbd5e1"/>')

    row_h = 84
    for idx, r in enumerate(cht_rows):
        ry = qy0 + 38 + idx * row_h
        parts.append(txt(qx0 + 16, ry, r["mapper"], size=12, weight="bold", color="#0f172a"))
        parts.append(
            txt(
                qx0 + 16,
                ry + 18,
                f"iters={r['iters']}   iface_cons={r['iface_cons_err']:.2e}   global_bal={r['global_bal_err']:.2e}",
                size=10,
                color="#334155",
            )
        )
        parts.append(
            txt(
                qx0 + 16,
                ry + 34,
                f"mean-Q vs exact 1D CHT: {r['q_exact_err']:.2e}   (pass band: iface < 1e-12)",
                size=10,
                color=GREEN if r["iface_cons_err"] <= 1e-12 else RED,
            )
        )

    parts.append(sweeplib.footer(h, "Generated by examples/bench_precice_coupling/sweep.py (stdlib SVG)"))
    sweeplib.write_svg(out_path, parts)


def main():
    fsi_rows, cht_rows = run_binary()
    failures = check_bands(fsi_rows, cht_rows)
    passed = len(failures) == 0
    write_plot(fsi_rows, cht_rows, passed)
    if not passed:
        for msg in failures:
            print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print("PASS: all preCICE coupling & mismatched-grid mapping gates passed")


if __name__ == "__main__":
    main()
