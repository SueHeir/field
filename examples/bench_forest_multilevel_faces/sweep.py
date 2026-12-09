#!/usr/bin/env python3
"""Gate for `bench_forest_multilevel_faces`.

Builds the benchmark, runs it, parses its own `RESULT case=... k=v` lines, gates
every key against the bands pre-registered in README.md, regenerates
`plots/forest_multilevel_faces.svg`, writes the raw transcript to
`results/serial.txt`, and exits non-zero on any red row.

The bands below were fixed before the first run of this bench and are the three
constants `examples/bench_mesh_identities` already uses, plus the per-case
structural expectations that follow from each mesh's *specification* (how many
levels it has, and what jump ratio it was built to carry). Nothing here is
fitted to output. Widening one of these is not a way to make the gate green.
"""

from __future__ import annotations

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))

import sweeplib  # noqa: E402  (REPO_ROOT/.github/scripts must be on sys.path first)
from sweeplib import GREEN, MUTED, RED, txt  # noqa: E402

PKG = "bench_forest_multilevel_faces"

# ───────────────────────── the bands, pre-registered ─────────────────────────

EXACT = 0.0        # a count, or a residual that must vanish bit for bit
ROUNDOFF = 1e-14   # ~45 ulp at f64: a short, well-conditioned cancellation
DEFECT = 1e-9      # a residual normalised by the CELL scale; a real metric
                   # defect is O(1) here (the ones this mesh has had were 0.25)

# Keys that must be exactly zero.
ZERO_KEYS = [
    "cells_oracle_delta",
    "leaf_level_bad",
    "leaf_ghost_bad",
    "emit_mismatch",
    "faces_closed_form_delta",
    "faces_boundary_closed_form_delta",
    "pair_reversed",
    "nonlocal_owners",
    "orientation_bad",
    "i3_missing_sides",
    "cf_ratio_bad",
    "cf_antisym",
    "pair_antisym",
    "cf_reflux_missing",
    "cf_reflux_extra",
    "cf_reflux_level_bad",
    "want_ratio_missing",
    "want_levels_bad",
    "offaxis",
]

# Residuals normalised by the quantity whose cancellation produces the identity,
# or by the domain scale: the floating-point noise floor.
ROUNDOFF_KEYS = [
    "leaf_vol",
    "leaf_size",
    "leaf_cent",
    "face_area",
    "face_cent",
    "i1_closure",
    "i2_cond",
    "i3_side_area",
    "area_balance",
    "area_balance_oracle",
    "volume_tiling",
    "cf_telescope",
    "cf_antisym_oracle",
    "transfer_rp",
]

# Residuals normalised by the CELL scale: what a flux actually feels.
DEFECT_KEYS = [
    "i2_rel",
    "i3_side_cent_flat",
    "i3_side_cent_jump",
]

# Keys that must be strictly positive, or the case is vacuous.
POSITIVE_KEYS = ["faces", "cells_owned", "cf_jump_faces", "cf_jump_sides", "i3_jump_sides"]

# Per-case structural expectations, from each mesh's specification alone.
#   levels        distinct refinement levels present
#   level_max     deepest level
#   cf_ratio_max  largest coarse:fine size ratio across a jump
#   subfaces      sub-faces per jump side = ratio^2 (min and max both)
#   pair_mult_max exactly 1 everywhere: one record per ordered cell pair
CASES = {
    "two_level":   dict(levels=2, level_max=1, cf_ratio_max=2, subfaces=4),
    "three_level": dict(levels=3, level_max=2, cf_ratio_max=2, subfaces=4),
    "four_level":  dict(levels=4, level_max=3, cf_ratio_max=2, subfaces=4),
    "jump41":      dict(levels=2, level_max=2, cf_ratio_max=4, subfaces=16),
    "jump41_pair": dict(levels=2, level_max=2, cf_ratio_max=4, subfaces=16),
    "jump81":      dict(levels=2, level_max=3, cf_ratio_max=8, subfaces=64),
}

# ───────────────────────────── run and gate ─────────────────────────────────


def gate(case, row):
    """Return a list of `(key, value, band_text, ok)` for one case."""
    want = CASES[case]
    checks = []

    def num(k):
        return float(row[k])

    for k in ZERO_KEYS:
        checks.append((k, num(k), "= 0", num(k) == EXACT))
    for k in ROUNDOFF_KEYS:
        checks.append((k, num(k), f"< {ROUNDOFF:g}", num(k) < ROUNDOFF))
    for k in DEFECT_KEYS:
        checks.append((k, num(k), f"< {DEFECT:g}", num(k) < DEFECT))
    for k in POSITIVE_KEYS:
        checks.append((k, num(k), "> 0", num(k) > 0))
    checks.append(("pair_mult_max", num("pair_mult_max"), "= 1", num("pair_mult_max") == 1))
    checks.append(("levels", num("levels"), f"= {want['levels']}", num("levels") == want["levels"]))
    checks.append(
        ("level_max", num("level_max"), f"= {want['level_max']}",
         num("level_max") == want["level_max"])
    )
    checks.append(
        ("cf_ratio_max", num("cf_ratio_max"), f"= {want['cf_ratio_max']}",
         num("cf_ratio_max") == want["cf_ratio_max"])
    )
    checks.append(
        ("cf_subfaces_min", num("cf_subfaces_min"), f"= {want['subfaces']}",
         num("cf_subfaces_min") == want["subfaces"])
    )
    checks.append(
        ("cf_subfaces_max", num("cf_subfaces_max"), f"= {want['subfaces']}",
         num("cf_subfaces_max") == want["subfaces"])
    )
    # The oracle's own counts must agree with the mesh's, which is the emit-once
    # statement stated as two integers rather than as a multiset difference.
    checks.append(
        ("faces_vs_oracle", num("faces") - num("faces_oracle"), "= 0",
         num("faces") == num("faces_oracle"))
    )
    checks.append(
        ("faces_boundary_vs_oracle",
         num("faces_boundary") - num("faces_boundary_oracle"), "= 0",
         num("faces_boundary") == num("faces_boundary_oracle"))
    )
    return checks


def main():
    binary = sweeplib.build_release(PKG)
    out = sweeplib.sh([binary], capture_output=True, text=True).stdout
    print(out, end="")

    os.makedirs(os.path.join(SCRIPT_DIR, "results"), exist_ok=True)
    with open(os.path.join(SCRIPT_DIR, "results", "serial.txt"), "w") as fh:
        fh.write(out)

    rows = {}
    for line in out.splitlines():
        if line.startswith("RESULT "):
            d = sweeplib.kv(line)
            rows[d["case"]] = d
    if "DONE" not in out:
        print("FAIL: benchmark did not reach DONE")
        return 2

    missing = sorted(set(CASES) - set(rows))
    if missing:
        print(f"FAIL: no RESULT line for {missing}")
        return 2
    extra = sorted(set(rows) - set(CASES))
    if extra:
        print(f"FAIL: unregistered case(s) in output: {extra}")
        return 2

    all_checks = {}
    failed = False
    print()
    for case in CASES:
        checks = gate(case, rows[case])
        all_checks[case] = checks
        bad = [c for c in checks if not c[3]]
        if bad:
            failed = True
        print(f"{case}: {len(checks) - len(bad)}/{len(checks)} rows green")
        for k, v, band, ok in checks:
            if not ok:
                print(f"    RED  {k} = {v:.6e}  band {band}")

    render(rows, all_checks, failed)

    print()
    if failed:
        print("FAIL: bench_forest_multilevel_faces")
        return 1
    n = sum(len(c) for c in all_checks.values())
    print(f"PASS: bench_forest_multilevel_faces -- {n} gated rows green across "
          f"{len(CASES)} meshes")
    return 0


# ───────────────────────────── the figure ───────────────────────────────────


def render(rows, all_checks, failed):
    """Two panels: the residual ladder per case, and the structural counts."""
    W, H = 1180, 760
    parts = sweeplib.document(
        W, H,
        "field_amr::ForestMesh -- multi-level face list vs a geometric oracle",
        "emit-once, closed-cell closure, divergence-theorem volume, coarse/fine "
        "antisymmetry; bands pre-registered (EXACT 0, ROUNDOFF 1e-14, DEFECT 1e-9)",
        failed,
    )

    cases = list(CASES)
    # ── panel 1: residuals, log scale ──
    y0, y1 = 110, 400
    x0, _, x1, _ = sweeplib.panel_box(W, y0, y1)
    parts += sweeplib.panel(x0, y0, x1, y1, "Residuals (log10), one column per mesh")
    lo, hi = -18.0, -6.0
    for e in range(-18, -5, 2):
        yy = y1 - (e - lo) / (hi - lo) * (y1 - y0)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                     f'stroke="{sweeplib.GRID}"/>')
        parts.append(txt(x0 - 8, yy + 4, f"1e{e}", size=9, color=MUTED, anchor="end"))
    for band, color, label in ((-14.0, sweeplib.BLUE, "ROUNDOFF 1e-14"),
                               (-9.0, sweeplib.AMBER, "DEFECT 1e-9")):
        yy = y1 - (band - lo) / (hi - lo) * (y1 - y0)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                     f'stroke="{color}" stroke-dasharray="5 3"/>')
        parts.append(txt(x1 + 10, yy + 4, label, size=10, color=color))
    series = [
        ("i1_closure", sweeplib.BLUE),
        ("i2_rel", sweeplib.AMBER),
        ("i3_side_area", sweeplib.GREEN),
        ("i3_side_cent_jump", sweeplib.PURPLE),
        ("cf_telescope", RED),
        ("cf_antisym_oracle", sweeplib.INK),
        ("area_balance", MUTED),
    ]
    import math
    step = (x1 - x0) / len(cases)
    for ci, case in enumerate(cases):
        cx = x0 + (ci + 0.5) * step
        parts.append(txt(cx, y1 + 18, case, size=10, anchor="middle"))
        for si, (key, color) in enumerate(series):
            v = float(rows[case][key])
            e = max(lo, math.log10(v) if v > 0 else lo)
            yy = y1 - (e - lo) / (hi - lo) * (y1 - y0)
            px = cx + (si - (len(series) - 1) / 2) * (step / (len(series) + 1))
            parts.append(f'<circle cx="{px:.1f}" cy="{yy:.1f}" r="4" fill="{color}"/>')
    for si, (key, color) in enumerate(series):
        parts.append(f'<circle cx="{x1 + 22}" cy="{y0 + 20 + si * 18}" r="4" fill="{color}"/>')
        parts.append(txt(x1 + 34, y0 + 24 + si * 18, key, size=10, color=color))
    parts.append(txt(x0 + 6, y0 + 16,
                     "a value at the floor is plotted at 1e-18", size=9, color=MUTED))

    # ── panel 2: structural counts ──
    y0b, y1b = 470, 700
    x0b, _, x1b, _ = sweeplib.panel_box(W, y0b, y1b)
    parts += sweeplib.panel(x0b, y0b, x1b, y1b,
                            "Structure: emitted faces vs the oracle, and the jump ladder")
    cols = ["levels", "faces", "faces_oracle", "emit_mismatch", "pair_mult_max",
            "cf_jump_sides", "cf_ratio_max", "cf_subfaces_max"]
    colw = (x1b - x0b) / (len(cols) + 1)
    parts.append(txt(x0b + 8, y0b + 20, "mesh", size=10, weight="bold"))
    for k, name in enumerate(cols):
        parts.append(txt(x0b + (k + 1.5) * colw, y0b + 20, name, size=9,
                         anchor="middle", weight="bold"))
    for ci, case in enumerate(cases):
        yy = y0b + 44 + ci * 26
        bad = any(not ok for _, _, _, ok in all_checks[case])
        parts.append(txt(x0b + 8, yy, case, size=10, color=RED if bad else sweeplib.INK))
        for k, name in enumerate(cols):
            parts.append(txt(x0b + (k + 1.5) * colw, yy,
                             f"{float(rows[case][name]):.0f}", size=10, anchor="middle"))
        parts.append(txt(x1b + 14, yy, "FAIL" if bad else "PASS", size=10,
                         color=RED if bad else GREEN, weight="bold"))

    parts.append(sweeplib.footer(
        H,
        "Oracle: leaf boxes re-derived from the ForestSpec, face list re-derived "
        "from those boxes by an O(N^2) geometric-adjacency pass; jump41 also "
        "against a closed-form hand count (342 records, 54 on the boundary). "
        "Regenerate with examples/bench_forest_multilevel_faces/sweep.py."))

    sweeplib.write_svg(
        os.path.join(SCRIPT_DIR, "plots", "forest_multilevel_faces.svg"), parts)


if __name__ == "__main__":
    sys.exit(main())
