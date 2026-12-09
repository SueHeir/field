#!/usr/bin/env python3
"""Gate `field_core::MeshHierarchy`'s restriction/prolongation pair on a
four-level stretched ladder, and regenerate the committed figure.

Nine gates, and the bands they use are fixed constants below -- stated before
the first run of this script, not fitted to its output. See README.md for the
derivation of each; in short:

  ROUNDOFF = 1e-13   what "exact in real arithmetic" costs in f64 here. The
                     largest sum in the benchmark is over 8192 cells; naive
                     summation of N terms carries at worst ~N*eps (7e-12 for
                     N = 2^15) and in practice ~sqrt(N)*eps (~2e-14), so 1e-13
                     is about 450 eps -- loose enough that a reordering or an
                     FMA difference between x86_64 and aarch64 cannot trip it,
                     and nine orders of magnitude below the defect it has to
                     separate from.

  DEFECT   = 1e-5    the floor the *unweighted* operator must exceed on every
                     stretched rung. Without it a green run could mean "both
                     operators are fine here", i.e. that the benchmark is
                     measuring nothing. This is a control, not a result.

  SPREAD   = 1.05    the worst max/min child-volume ratio a stretched rung must
                     reach. Same purpose: with equal children the two operators
                     are the same operator.

The gates:

  g_cons       weighted: relative cell-integral loss < ROUNDOFF, every case,
               level and field.
  g_adj        weighted: relative adjointness error < ROUNDOFF, likewise.
  g_analytic   weighted: restricting the exact fine cell averages of a
               multilinear field reproduces the exact coarse cell averages
               (pointwise, from the coarse mesh's own centroids) < ROUNDOFF.
               This is the independent reference -- a closed-form answer, not
               a self-consistency identity.
  g_rpx        weighted: R(P x) = x to < ROUNDOFF (the identity an unweighted
               mean also satisfies; it must not be lost).
  g_geom       every level's Sum(v_c * f_c) matches the closed-form domain
               integral to < ROUNDOFF. Pins the edge arrays and coarsen_config's
               decimation of them, independently of any transfer.
  g_control    on the *uniform* case the unweighted operator must also be at
               round-off: volume weighting must not move an answer that was
               already right.
  g_defect     on every stretched case the unweighted operator must exceed
               DEFECT on both identities.
  g_unequal    child-volume spread > SPREAD on every stretched rung, and
               exactly 1.0 on the uniform one.
  g_ladder     the ladder is the four levels this benchmark claims, with three
               transfers and the expected 2:1 dims.

No third-party Python (no numpy, no matplotlib): the figure is hand-built SVG
so it regenerates byte-identically. The scaffolding -- the release build, the
`k=v` parser, and the SVG page/panel primitives -- is shared with the other
sweeps in `.github/scripts/sweeplib.py`.
"""

import math
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))

from sweeplib import (  # noqa: E402  (REPO_ROOT must be on sys.path first)
    AMBER,
    BLUE,
    GREEN,
    GRID,
    INK,
    MUTED,
    RED,
    build_release,
    document,
    footer,
    kv,
    panel,
    panel_box,
    txt,
    write_svg,
)

PLOT_PATH = os.path.join(SCRIPT_DIR, "plots", "hierarchy_restrict.svg")

# ───────────────────────── the bands ─────────────────────────
# Fixed before the first run. Nothing below is derived from the output.

ROUNDOFF = 1e-13
DEFECT = 1e-5
SPREAD = 1.05

# What the ladder must be, asserted rather than read off the output.
EXPECT_LEVELS = 4
EXPECT_DIMS = [(32, 32, 8), (16, 16, 4), (8, 8, 2), (4, 4, 1)]

# The case this benchmark leads with: four levels, *both* stretchable axes
# graded at once, which is the hardest rung and the one quoted in README.md.
HEADLINE = "yz1.12"

# Floor for the log axis: an identity that comes out bitwise 0.0 still has to
# be drawable. 1e-17 is below f64 eps, so it reads as "exact" on the figure.
LOG_FLOOR = 1e-17


def run(exe):
    """Run the benchmark, echo it, return its stdout. A non-zero exit is a
    setup failure, not a failed gate, and exits 2 like a missing binary."""
    print("+", exe, flush=True)
    p = subprocess.run([exe], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    sys.stdout.write(p.stdout)
    if p.stderr:
        sys.stderr.write(p.stderr)
    if p.returncode != 0:
        print(f"CHECKS FAILED: {os.path.basename(exe)} exited {p.returncode}")
        sys.exit(2)
    return p.stdout


def parse(out):
    """Split the output into its four record kinds, each a list of dicts."""
    recs = {"LADDER": [], "LEVEL": [], "SPREAD": [], "XFER": []}
    done = False
    for line in out.splitlines():
        if line.strip() == "DONE":
            done = True
            continue
        head, _, rest = line.partition(" ")
        if head in recs:
            recs[head].append(kv(rest))
    if not done:
        print("CHECKS FAILED: benchmark did not print DONE (truncated output)")
        sys.exit(2)
    return recs


def f(rec, key):
    """A float field. `nan` stays nan; the caller decides whether it applies."""
    return float(rec[key])


def cases_in_order(recs):
    """Case labels in the order the binary emitted them."""
    seen = []
    for r in recs["XFER"]:
        if r["case"] not in seen:
            seen.append(r["case"])
    return seen


# ───────────────────────── the gates ─────────────────────────


def gate_weighted(recs, key, band, label):
    """Every weighted record's `key` must be below `band`. Records whose value
    is nan are skipped *as not applicable* (the analytic check does not apply
    to the transcendental field) -- and `nan < band` is False in Python, so an
    accidental nan cannot pass silently either way; it is counted."""
    worst, worst_at, n, skipped = 0.0, "", 0, 0
    for r in recs["XFER"]:
        if r["op"] != "weighted":
            continue
        v = f(r, key)
        if math.isnan(v):
            skipped += 1
            continue
        n += 1
        if v > worst:
            worst, worst_at = v, f"{r['case']} L{r['level']} {r['field']}"
    ok = n > 0 and worst < band
    print(
        f"  {label:<28} worst {worst:.3e} at {worst_at or '-'}  "
        f"(band < {band:.0e}, {n} records, {skipped} n/a)  "
        f"{'PASS' if ok else 'FAIL'}"
    )
    return ok, worst, worst_at


def gate_geometry(recs):
    worst, worst_at, n = 0.0, "", 0
    for r in recs["LEVEL"]:
        v = f(r, "domain_rel")
        n += 1
        if v > worst:
            worst, worst_at = v, f"{r['case']} L{r['level']}"
    ok = n > 0 and worst < ROUNDOFF
    print(
        f"  {'g_geom domain integral':<28} worst {worst:.3e} at {worst_at or '-'}  "
        f"(band < {ROUNDOFF:.0e}, {n} levels)  {'PASS' if ok else 'FAIL'}"
    )
    return ok, worst


def gate_control(recs):
    """On the uniform case the unweighted operator must also be at round-off."""
    worst, worst_at, n = 0.0, "", 0
    for r in recs["XFER"]:
        if r["op"] != "unweighted" or r["stretched"] != "false":
            continue
        n += 1
        for key in ("integral_rel", "adjoint_rel", "analytic_max_rel", "rpx_max_rel"):
            v = f(r, key)
            if math.isnan(v):
                continue
            if v > worst:
                worst, worst_at = v, f"{r['case']} L{r['level']} {r['field']} {key}"
    ok = n > 0 and worst < ROUNDOFF
    print(
        f"  {'g_control uniform unweighted':<28} worst {worst:.3e} at {worst_at or '-'}  "
        f"(band < {ROUNDOFF:.0e}, {n} records)  {'PASS' if ok else 'FAIL'}"
    )
    return ok, worst


def gate_defect(recs):
    """Every stretched rung must make the unweighted operator visibly wrong on
    *both* identities, or this benchmark is not measuring anything."""
    smallest, smallest_at, n = float("inf"), "", 0
    for r in recs["XFER"]:
        if r["op"] != "unweighted" or r["stretched"] != "true":
            continue
        n += 1
        for key in ("integral_rel", "adjoint_rel"):
            v = f(r, key)
            if v < smallest:
                smallest, smallest_at = v, f"{r['case']} L{r['level']} {r['field']} {key}"
    ok = n > 0 and smallest > DEFECT
    print(
        f"  {'g_defect unweighted visible':<28} smallest {smallest:.3e} at "
        f"{smallest_at or '-'}  (floor > {DEFECT:.0e}, {n} records)  "
        f"{'PASS' if ok else 'FAIL'}"
    )
    return ok, smallest


def gate_unequal(recs):
    """Stretched rungs must have genuinely unequal children; the uniform rung
    must have exactly equal ones (so its control status is real)."""
    stretched = {r["case"]: [] for r in recs["XFER"] if r["stretched"] == "true"}
    smallest, smallest_at = float("inf"), ""
    uniform_worst = 0.0
    for r in recs["SPREAD"]:
        v = f(r, "child_vol_spread")
        if r["case"] in stretched:
            if v < smallest:
                smallest, smallest_at = v, f"{r['case']} L{r['level']}"
        else:
            uniform_worst = max(uniform_worst, abs(v - 1.0))
    ok = smallest > SPREAD and uniform_worst == 0.0
    print(
        f"  {'g_unequal child volumes':<28} smallest stretched spread {smallest:.4f} "
        f"at {smallest_at or '-'}, uniform |spread-1| = {uniform_worst:.1e}  "
        f"(floor > {SPREAD}, uniform == 1.0 exactly)  {'PASS' if ok else 'FAIL'}"
    )
    return ok, smallest


def gate_ladder(recs):
    """The ladder is the one this benchmark claims to test."""
    problems = []
    if not recs["LADDER"]:
        problems.append("no LADDER line")
    else:
        got = int(recs["LADDER"][0]["levels"])
        if got != EXPECT_LEVELS:
            problems.append(f"levels={got}, expected {EXPECT_LEVELS}")
    for case in cases_in_order(recs):
        dims = [
            (int(r["nx"]), int(r["ny"]), int(r["nz"]))
            for r in recs["LEVEL"]
            if r["case"] == case
        ]
        if dims != EXPECT_DIMS:
            problems.append(f"{case} dims {dims} != {EXPECT_DIMS}")
        n_xfer = len({r["level"] for r in recs["SPREAD"] if r["case"] == case})
        if n_xfer != EXPECT_LEVELS - 1:
            problems.append(f"{case} has {n_xfer} transfers, expected {EXPECT_LEVELS - 1}")
    ok = not problems
    print(
        f"  {'g_ladder shape':<28} {EXPECT_LEVELS} levels, "
        f"{EXPECT_LEVELS - 1} transfers x {len(cases_in_order(recs))} cases  "
        f"{'PASS' if ok else 'FAIL: ' + '; '.join(problems)}"
    )
    return ok


# ───────────────────────── the figure ─────────────────────────

W, H = 1100, 980
P1 = (110, 330)
P2 = (410, 630)
P3 = (710, 900)

SERIES = [
    ("unweighted, cell integral", "unweighted", "integral_rel", RED, "circle"),
    ("unweighted, adjointness", "unweighted", "adjoint_rel", AMBER, "square"),
    ("weighted, cell integral", "weighted", "integral_rel", BLUE, "circle"),
    ("weighted, adjointness", "weighted", "adjoint_rel", GREEN, "square"),
]

YLO, YHI = -17.5, -0.5  # log10 of the plotted error range


def ly(v, y0, y1):
    """log10(error) -> pixel y, with a floor so an exact 0.0 is drawable."""
    lv = math.log10(max(v, LOG_FLOOR))
    lv = min(max(lv, YLO), YHI)
    return y1 - (lv - YLO) / (YHI - YLO) * (y1 - y0)


def marker(x, y, color, shape):
    if shape == "square":
        return (
            f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" '
            f'fill="{color}" fill-opacity="0.85"/>'
        )
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" fill-opacity="0.85"/>'


def decades(x0, y0, x1, y1):
    """Horizontal log gridlines, one per two decades, labelled on the left."""
    out = []
    d = int(math.ceil(YLO))
    while d <= YHI:
        if d % 2 == 0:
            y = ly(10.0 ** d, y0, y1)
            out.append(
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                f'stroke="{GRID}" stroke-width="1"/>'
            )
            out.append(txt(x0 - 8, y + 4, f"1e{d}", size=9, color=MUTED, anchor="end"))
        d += 1
    return out


def band_line(x0, y0, x1, y1, value, label, color):
    y = ly(value, y0, y1)
    return [
        f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{color}" '
        f'stroke-width="1.6" stroke-dasharray="6 4"/>',
        txt(x1 + 8, y + 4, label, size=9, color=color),
    ]


def legend(x, y, entries):
    out = []
    for i, (label, color, shape) in enumerate(entries):
        yy = y + i * 18
        out.append(marker(x + 6, yy - 4, color, shape))
        out.append(txt(x + 18, yy, label, size=10))
    return out


def figure(recs, failed, summary):
    cases = cases_in_order(recs)
    parts = document(
        W,
        H,
        "FIELD MeshHierarchy restriction: conservation, adjointness, analytic exactness",
        f"four-level stretched ladder 32x32x8 -> 4x4x1 on [1.3, 0.75, 0.45]; "
        f"volume-weighted vs the unweighted mean it replaced; band < {ROUNDOFF:.0e}",
        failed,
    )

    # Panel 1: worst-over-levels error per case, both identities, both operators.
    x0, y0, x1, y1 = panel_box(W, *P1)
    parts += panel(x0, y0, x1, y1, "1. Worst over all three transfers and both fields, per stretching case")
    parts += decades(x0, y0, x1, y1)
    parts += band_line(x0, y0, x1, y1, ROUNDOFF, f"round-off band {ROUNDOFF:.0e}", BLUE)
    parts += band_line(x0, y0, x1, y1, DEFECT, f"defect floor {DEFECT:.0e}", RED)
    step = (x1 - x0) / (len(cases) + 1)
    for ci, case in enumerate(cases):
        cx = x0 + step * (ci + 1)
        parts.append(txt(cx, y1 + 16, case, size=10, anchor="middle"))
        for si, (_, op, key, color, shape) in enumerate(SERIES):
            vals = [
                f(r, key)
                for r in recs["XFER"]
                if r["case"] == case and r["op"] == op and not math.isnan(f(r, key))
            ]
            if not vals:
                continue
            parts.append(
                marker(cx + (si - 1.5) * 9, ly(max(vals), y0, y1), color, shape)
            )
    parts.append(txt(x0, y1 + 34, "stretching case (geometric common ratio on y, and on z for yz1.12)", size=9, color=MUTED))
    parts += legend(x1 + 10, y0 + 110, [(lbl, c, s) for lbl, _, _, c, s in SERIES])

    # Panel 2: error vs level for the headline case.
    x0, y0, x1, y1 = panel_box(W, *P2)
    parts += panel(
        x0, y0, x1, y1,
        f"2. Error vs coarsening depth -- case {HEADLINE}, multilinear field: the "
        f"unweighted mean grows with the child-volume spread, the weighted one does not",
    )
    parts += decades(x0, y0, x1, y1)
    parts += band_line(x0, y0, x1, y1, ROUNDOFF, f"round-off band {ROUNDOFF:.0e}", BLUE)
    levels = sorted({int(r["level"]) for r in recs["XFER"] if r["case"] == HEADLINE})
    lstep = (x1 - x0) / (len(levels) + 1)
    for li, lv in enumerate(levels):
        lx = x0 + lstep * (li + 1)
        spread = [
            f(r, "child_vol_spread")
            for r in recs["SPREAD"]
            if r["case"] == HEADLINE and int(r["level"]) == lv
        ]
        parts.append(txt(lx, y1 + 16, f"L{lv}->L{lv + 1}", size=10, anchor="middle"))
        if spread:
            parts.append(
                txt(lx, y1 + 30, f"spread {spread[0]:.2f}x", size=9, color=MUTED, anchor="middle")
            )
    for _, op, key, color, shape in SERIES:
        pts = []
        for li, lv in enumerate(levels):
            vals = [
                f(r, key)
                for r in recs["XFER"]
                if r["case"] == HEADLINE
                and r["op"] == op
                and int(r["level"]) == lv
                and r["field"] == "multilinear"
            ]
            if not vals:
                continue
            lx = x0 + lstep * (li + 1)
            pts.append((lx, ly(vals[0], y0, y1)))
        if len(pts) > 1:
            pstr = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            parts.append(
                f'<polyline points="{pstr}" fill="none" stroke="{color}" stroke-width="1.8"/>'
            )
        for px, py in pts:
            parts.append(marker(px, py, color, shape))
    parts.append(txt(x0, y1 + 44, "child-volume spread is max/min child volume within a coarse cell; coarsening a geometrically graded axis squares it, so the deepest transfer is the worst one", size=9, color=MUTED))
    parts += legend(x1 + 10, y0 + 110, [(lbl, c, s) for lbl, _, _, c, s in SERIES])

    # Panel 3: the independent reference.
    x0, y0, x1, y1 = panel_box(W, *P3)
    parts += panel(
        x0, y0, x1, y1,
        "3. Independent reference: restricted field vs the closed-form coarse cell average of a multilinear f",
    )
    parts += decades(x0, y0, x1, y1)
    parts += band_line(x0, y0, x1, y1, ROUNDOFF, f"round-off band {ROUNDOFF:.0e}", BLUE)
    for ci, case in enumerate(cases):
        cx = x0 + step * (ci + 1)
        parts.append(txt(cx, y1 + 16, case, size=10, anchor="middle"))
        for si, (op, color, shape) in enumerate(
            [("unweighted", RED, "circle"), ("weighted", GREEN, "square")]
        ):
            vals = [
                f(r, "analytic_max_rel")
                for r in recs["XFER"]
                if r["case"] == case
                and r["op"] == op
                and not math.isnan(f(r, "analytic_max_rel"))
            ]
            if vals:
                parts.append(marker(cx + (si - 0.5) * 11, ly(max(vals), y0, y1), color, shape))
    parts.append(txt(x0, y1 + 32, "max over coarse cells of |(R f)_C - f(centroid of C)| / max|f|; exact in real arithmetic because f is multilinear", size=9, color=MUTED))
    parts += legend(
        x1 + 10, y0 + 90,
        [("unweighted mean", RED, "circle"), ("volume-weighted (field_core)", GREEN, "square")],
    )

    parts.append(footer(H, summary))
    write_svg(PLOT_PATH, parts)


# ───────────────────────── main ─────────────────────────


def main():
    exe = build_release("bench_hierarchy_restrict")
    out = run(exe)
    recs = parse(out)

    print()
    print("GATES (bands fixed in sweep.py before the first run; see README.md)")
    ok_cons, w_cons, at_cons = gate_weighted(recs, "integral_rel", ROUNDOFF, "g_cons cell integral")
    ok_adj, w_adj, at_adj = gate_weighted(recs, "adjoint_rel", ROUNDOFF, "g_adj adjointness")
    ok_an, w_an, _ = gate_weighted(recs, "analytic_max_rel", ROUNDOFF, "g_analytic vs closed form")
    ok_rpx, w_rpx, _ = gate_weighted(recs, "rpx_max_rel", ROUNDOFF, "g_rpx R(P x) = x")
    ok_geom, w_geom = gate_geometry(recs)
    ok_ctl, w_ctl = gate_control(recs)
    ok_def, s_def = gate_defect(recs)
    ok_uneq, s_uneq = gate_unequal(recs)
    ok_ladder = gate_ladder(recs)

    # The headline before/after, on the hardest rung.
    def pick(op, key, field="multilinear"):
        vals = [
            f(r, key)
            for r in recs["XFER"]
            if r["case"] == HEADLINE and r["op"] == op and r["field"] == field
        ]
        return max(vals) if vals else float("nan")

    print()
    print(f"BEFORE/AFTER on case {HEADLINE} (worst over its three transfers, multilinear field)")
    print(
        f"  cell integral   unweighted {pick('unweighted', 'integral_rel'):.3e}"
        f"   ->  weighted {pick('weighted', 'integral_rel'):.3e}"
    )
    print(
        f"  adjointness     unweighted {pick('unweighted', 'adjoint_rel'):.3e}"
        f"   ->  weighted {pick('weighted', 'adjoint_rel'):.3e}"
    )
    print(
        f"  vs closed form  unweighted {pick('unweighted', 'analytic_max_rel'):.3e}"
        f"   ->  weighted {pick('weighted', 'analytic_max_rel'):.3e}"
    )

    gates = [
        ok_cons, ok_adj, ok_an, ok_rpx, ok_geom, ok_ctl, ok_def, ok_uneq, ok_ladder,
    ]
    failed = not all(gates)
    summary = (
        f"weighted: cell integral <= {w_cons:.2e}, adjointness <= {w_adj:.2e}, "
        f"closed form <= {w_an:.2e}, R(Px)=x <= {w_rpx:.2e}, geometry <= {w_geom:.2e}; "
        f"unweighted on stretched rungs >= {s_def:.2e}; uniform control <= {w_ctl:.2e}; "
        f"smallest child-volume spread {s_uneq:.3f}x"
    )
    figure(recs, failed, summary)

    print()
    print(summary)
    if failed:
        print("CHECKS FAILED")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
