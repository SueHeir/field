#!/usr/bin/env python3
"""Run FIELD's x-axis-grading ladder and regenerate the committed plot.

Four gates, each with the pass band stated in README.md **before** it was run.
Nothing here is fitted to the output.

  closure   on an x-graded mesh, every interior cell's `FvMesh::cell_volume` is
            bitwise the product of its three edge-array widths, the assembled
            discrete divergence of F = (a x, b y, c z) over each cell's six
            faces is (a + b + c) to round-off, each boundary patch's summed
            area is the corresponding face of the bounding box, and Sigma V is
            the box volume. Plus the falsification: the same assembly with one
            x width for every cell (the scalar `dx` the mesh used to carry)
            must be wrong by O(1), not by round-off.

  spacing   `StructuredMesh::spacing(0, i)` and the x cell centroid against the
            closed-form geometric grading law, at ratios clustering towards the
            wall, away from it, and not at all.

  halo      every received ghost bitwise equal to the value its owner computed;
            the ghost band's own geometry bitwise equal to the global oracle;
            the interior spacing bitwise equal to the global spacing on all
            three axes; nothing written outside the plan; and the gathered
            interior scalar and cell-volume fields reduced to 64-bit digests
            that equal the single-rank digests exactly. Run at 1 / 2 / 4 ranks
            including the decompositions that split the graded axis.

  ladder    restrict/prolong on an x-graded multi-level ladder: cell-integral
            conservation both ways, R(P(x)) = x, adjointness under the
            volume-weighted inner product, and the coarse x faces a bitwise
            subset of the fine ones. `child_volume_spread` is reported to show
            the volume weighting is load-bearing (it is 0 on a uniform grid).

No third-party Python is used (no numpy, no matplotlib): the plot is written as
hand-built SVG so it regenerates byte-identically. The release build, the
`mpirun` over-subscribe retry ladder, the `k=v` parser and the SVG primitives
are shared with the other sweeps in `.github/scripts/sweeplib.py`.
"""

import os
import re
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
    PURPLE,
    RED,
    build_release,
    document,
    footer,
    kv,
    mpirun,
    panel,
    panel_box,
    sx,
    sy,
    txt,
    write_svg,
)

PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")
PLOT_PATH = os.path.join(PLOTS_DIR, "graded_x_axis.svg")
RESULTS_PATH = os.path.join(SCRIPT_DIR, "results", "graded_x_axis.txt")

CLOSURE_RE = re.compile(r"^CLOSURE (.*)$", re.M)
LEGACY_RE = re.compile(r"^LEGACY (.*)$", re.M)
SPACING_RE = re.compile(r"^SPACING (.*)$", re.M)
HALO_RE = re.compile(r"^HALO (.*)$", re.M)
LADDER_RE = re.compile(r"^LADDER (.*)$", re.M)

# ───────────────────────── the bands ─────────────────────────
#
# EXACT means bitwise. The round-off bands are fixed allowances on relative
# floating-point identities over a 48-cell geometric axis of ratio 1.12, chosen
# before the first run and not adjusted after it.
EXACT = 0.0
ROUNDOFF = 1.0e-13            # cell-integral / area / divergence identities
DIV_BAND = 1.0e-12            # the per-cell Gauss closure (6 face fluxes / V)
RPX_BAND = 1.0e-15            # R(P(x)) - x: one division, so ~1 ulp, not 0
WIDTH_REL_BAND = 5.0e-12      # spacing vs the closed form, relative to the cell
WIDTH_ABS_BAND = 1.0e-14      # ... and relative to the domain length
CENTRE_BAND = 1.0e-14         # x centroid vs the closed form, / L

# The falsifications. These are lower bounds the *wrong* computation must
# exceed; if either drops to round-off the corresponding gate has stopped
# measuring anything and the sweep fails rather than going quietly green.
ONE_WIDTH_MIN = 1.0           # O(1) relative error with a single x width
LEGACY_GHOST_MIN = 1.0e-5     # the old extrapolated ghost band, in metres

# (ranks, forced decomposition or None, label). 1 is the serial baseline every
# digest is compared against. [2,1,1] and [4,1,1] split the *graded* axis, which
# is the only thing that exercises a graded-x ghost band; [2,2,1] splits x and y
# together; [1,4,1] splits only y, so the graded axis is whole on every rank and
# the digest must still match.
LADDER_RANKS = [
    (1, None, "1 serial"),
    (2, None, "2 auto"),
    (2, (2, 1, 1), "2 x-split"),
    (4, None, "4 auto"),
    (4, (4, 1, 1), "4 x-pencil"),
    (4, (2, 2, 1), "4 xy"),
    (4, (1, 4, 1), "4 y-pencil"),
]


def build():
    return build_release("bench_graded_x_axis")


def run_serial(exe, mode):
    proc = subprocess.run(
        [exe, mode], cwd=REPO_ROOT, check=False, capture_output=True, text=True
    )
    print(proc.stdout, end="")
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print(f"CHECKS FAILED: {mode} mode exited {proc.returncode}")
        sys.exit(1)
    return proc.stdout


def f(row, key):
    return float(row[key])


def main():
    exe = build()
    failures = []
    transcript = []

    # ── gate 1: per-cell volume and face closure ──
    out = run_serial(exe, "closure")
    transcript.append(out)
    closure = [kv(m) for m in CLOSURE_RE.findall(out)]
    legacy = [kv(m) for m in LEGACY_RE.findall(out)]
    if len(closure) != 2 or len(legacy) != 1:
        failures.append("closure: expected 2 CLOSURE rows and 1 LEGACY row")
    for r in closure:
        tag = r["case"]
        if f(r, "volume_max_rel") != EXACT:
            failures.append(
                f"closure {tag}: cell_volume is not bitwise the edge-width "
                f"product ({r['volume_max_rel']})"
            )
        if f(r, "div_max_rel") > DIV_BAND:
            failures.append(f"closure {tag}: Gauss closure {r['div_max_rel']} > {DIV_BAND:e}")
        if f(r, "patch_area_max_rel") > ROUNDOFF:
            failures.append(
                f"closure {tag}: patch area {r['patch_area_max_rel']} > {ROUNDOFF:e}"
            )
        if f(r, "sum_volume_rel") > ROUNDOFF:
            failures.append(f"closure {tag}: Sigma V {r['sum_volume_rel']} > {ROUNDOFF:e}")
        # The falsification, per case.
        if f(r, "div_max_rel_one_x_width") < ONE_WIDTH_MIN:
            failures.append(
                f"closure {tag}: the one-x-width falsification only reached "
                f"{r['div_max_rel_one_x_width']}, so the Gauss closure is not "
                f"measuring the per-cell x geometry"
            )
    if legacy and f(legacy[0], "legacy_ghost_x_dev") < LEGACY_GHOST_MIN:
        failures.append(
            "closure: the legacy extrapolated ghost band only deviates by "
            f"{legacy[0]['legacy_ghost_x_dev']}, so ghost_geom_max_dev == 0 is "
            "not measuring the global-edge slice"
        )

    # ── gate 2: the grading law ──
    out = run_serial(exe, "spacing")
    transcript.append(out)
    spacing = [kv(m) for m in SPACING_RE.findall(out)]
    if len(spacing) != 5:
        failures.append(f"spacing: expected 5 SPACING rows, got {len(spacing)}")
    for r in spacing:
        tag = f"r={r['ratio']}"
        if f(r, "width_max_rel") > WIDTH_REL_BAND:
            failures.append(f"spacing {tag}: width {r['width_max_rel']} > {WIDTH_REL_BAND:e}")
        if f(r, "width_max_abs_over_l") > WIDTH_ABS_BAND:
            failures.append(
                f"spacing {tag}: width/L {r['width_max_abs_over_l']} > {WIDTH_ABS_BAND:e}"
            )
        if f(r, "centre_max_rel") > CENTRE_BAND:
            failures.append(f"spacing {tag}: centre {r['centre_max_rel']} > {CENTRE_BAND:e}")
        if f(r, "extent_rel") > ROUNDOFF:
            failures.append(f"spacing {tag}: Sigma w {r['extent_rel']} > {ROUNDOFF:e}")

    # ── gate 3: ghost exactness and partition invariance ──
    halo = []
    baseline = None
    for nranks, decomp, label in LADDER_RANKS:
        argv = [exe, "halo"]
        if decomp:
            argv += ["--decomp", ",".join(str(d) for d in decomp)]
        proc = mpirun(nranks, argv, echo_stdout=False)
        rows = [kv(m) for m in HALO_RE.findall(proc.stdout)]
        transcript.append(proc.stdout)
        if proc.returncode != 0 or not rows:
            failures.append(f"halo {label}: exit {proc.returncode} or no HALO line")
            continue
        r = rows[0]
        r["label"] = label
        r["nranks"] = nranks
        print("HALO " + " ".join(f"{k}={v}" for k, v in r.items() if k != "label"), f"# {label}")
        halo.append(r)
        if nranks == 1:
            baseline = r
        ghosts = int(r["face_ghosts"])
        if nranks > 1 and ghosts == 0:
            failures.append(f"halo {label}: no face ghosts, so the gate is vacuous")
        if int(r["face_exact"]) != ghosts:
            failures.append(
                f"halo {label}: {ghosts - int(r['face_exact'])} of {ghosts} face "
                "ghosts are not bitwise the owner's value"
            )
        if int(r["face_unfilled"]) != 0:
            failures.append(f"halo {label}: {r['face_unfilled']} face ghosts never written")
        if int(r["outside_writes"]) != 0:
            failures.append(f"halo {label}: {r['outside_writes']} writes outside the plan")
        if f(r, "forward_max_err") != EXACT:
            failures.append(f"halo {label}: forward_max_err {r['forward_max_err']} != 0")
        if f(r, "ghost_geom_max_dev") != EXACT:
            failures.append(
                f"halo {label}: ghost geometry deviates from the global oracle by "
                f"{r['ghost_geom_max_dev']}, so the x ghost band is not a slice "
                "of the global x edge array"
            )
        if f(r, "spacing_max_dev") != EXACT:
            failures.append(f"halo {label}: interior spacing_max_dev {r['spacing_max_dev']} != 0")
        if baseline is not None and nranks > 1:
            for key in ("digest_u", "digest_v"):
                if r[key] != baseline[key]:
                    failures.append(
                        f"halo {label}: {key} {r[key]} != serial {baseline[key]}"
                    )
    if baseline is None:
        failures.append("halo: the 1-rank baseline did not run, so no digest can be compared")

    # ── gate 4: the transfer pair on an x-graded ladder ──
    out = run_serial(exe, "ladder")
    transcript.append(out)
    rungs = [kv(m) for m in LADDER_RE.findall(out)]
    if not rungs:
        failures.append("ladder: no LADDER rows")
    for r in rungs:
        tag = f"level {r['level']}"
        if f(r, "restrict_integral_rel") > ROUNDOFF:
            failures.append(f"ladder {tag}: restriction loses {r['restrict_integral_rel']}")
        if f(r, "prolong_integral_rel") > ROUNDOFF:
            failures.append(f"ladder {tag}: prolongation loses {r['prolong_integral_rel']}")
        if f(r, "rpx_max_abs") > RPX_BAND:
            failures.append(f"ladder {tag}: R(P(x)) - x = {r['rpx_max_abs']} > {RPX_BAND:e}")
        if f(r, "adjoint_rel") > ROUNDOFF:
            failures.append(f"ladder {tag}: adjointness {r['adjoint_rel']} > {ROUNDOFF:e}")
        if f(r, "face_subset_max_rel") != EXACT:
            failures.append(
                f"ladder {tag}: coarse x faces are not a bitwise subset of the "
                f"fine ones ({r['face_subset_max_rel']})"
            )
        # Non-vacuity: on a uniform axis the two children of a coarse cell have
        # equal volume and the unweighted mean would pass. Require the spread to
        # be the grading ratio's, not zero.
        if f(r, "child_volume_spread") < 0.05:
            failures.append(
                f"ladder {tag}: child volume spread {r['child_volume_spread']} is "
                "too small for the volume weighting to be load-bearing"
            )

    plot(closure, legacy, spacing, halo, rungs, bool(failures))
    record(transcript)

    if failures:
        print(f"\nCHECKS FAILED ({len(failures)}):")
        for x in failures:
            print(f"  - {x}")
        sys.exit(1)
    print("\nCHECKS PASSED: x grading closes, obeys the grading law, is "
          "partition-invariant bitwise at 1/2/4 ranks, and the restrict/prolong "
          "pair is conservative and adjoint on an x-graded ladder.")


def record(transcript):
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as fh:
        fh.write(
            "# bench_graded_x_axis raw output. Regenerate with sweep.py.\n"
            "# Host and arch are recorded in README.md next to the table; this\n"
            "# file is the untouched stdout of the four modes.\n\n"
        )
        for block in transcript:
            fh.write(block)
            if not block.endswith("\n"):
                fh.write("\n")
    print(f"wrote {os.path.relpath(RESULTS_PATH, REPO_ROOT)}")


# ────────────────────────── the figure ──────────────────────────

W, H = 1180, 1000


def log_floor(v, floor=-18.0):
    """log10 of a non-negative residual, with exact zero pinned to `floor`."""
    import math

    if v <= 0.0:
        return floor
    return max(floor, math.log10(v))


def plot(closure, legacy, spacing, halo, rungs, failed):
    parts = document(
        W,
        H,
        "FIELD x-axis mesh grading",
        "closure / grading law / ghost exactness at 1-2-4 ranks / x-graded "
        "restrict-prolong. Dots on the floor line are exactly zero (bitwise).",
        failed,
    )

    # ── panel 1: the residual ladder, log10 ──
    x0, y0, x1, y1 = panel_box(W, 90, 330)
    parts += panel(x0, y0, x1, y1, "1. every residual on one log10 axis")
    lo, hi = -18.5, 3.0
    for t in range(-18, 4, 3):
        yy = sy(t, lo, hi, y0, y1 - y0)
        parts.append(f'<line x1="{x0}" y1="{yy}" x2="{x1}" y2="{yy}" stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, yy + 4, f"1e{t}", size=9, color=MUTED, anchor="end"))
    series = []
    if closure:
        series.append(("cell_volume vs edge product", BLUE,
                       [f(r, "volume_max_rel") for r in closure]))
        series.append(("Gauss closure, per cell", GREEN,
                       [f(r, "div_max_rel") for r in closure]))
        series.append(("boundary patch area", PURPLE,
                       [f(r, "patch_area_max_rel") for r in closure]))
    if spacing:
        series.append(("spacing vs grading law (/L)", AMBER,
                       [f(r, "width_max_abs_over_l") for r in spacing]))
    if halo:
        series.append(("ghost value vs global oracle", INK,
                       [f(r, "forward_max_err") for r in halo]))
        series.append(("ghost geometry vs oracle", "#0891b2",
                       [f(r, "ghost_geom_max_dev") for r in halo]))
    if rungs:
        series.append(("restrict integral loss", "#be185d",
                       [f(r, "restrict_integral_rel") for r in rungs]))
        series.append(("adjointness", "#65a30d",
                       [f(r, "adjoint_rel") for r in rungs]))
    if closure:
        series.append(("FALSIFIED: one x width", RED,
                       [f(r, "div_max_rel_one_x_width") for r in closure]))
    if legacy:
        series.append(("FALSIFIED: legacy ghost band", RED,
                       [f(legacy[0], "legacy_ghost_x_dev")]))
    n = max(1, len(series))
    for si, (label, colour, vals) in enumerate(series):
        cx = sx(si + 0.5, 0, n, x0, x1 - x0)
        for v in vals:
            yy = sy(log_floor(v), lo, hi, y0, y1 - y0)
            parts.append(
                f'<circle cx="{cx}" cy="{yy}" r="4" fill="{colour}" '
                f'fill-opacity="0.75"/>'
            )
        parts.append(txt(x1 + 12, y0 + 16 + 17 * si, label, size=10, color=colour))
    parts.append(txt(x0, y1 + 16, "each column is one quantity; one dot per case/rung",
                     size=9, color=MUTED))

    # ── panel 2: the grading law ──
    x0, y0, x1, y1 = panel_box(W, 400, 600)
    parts += panel(x0, y0, x1, y1, "2. cell width along x, by grading ratio")
    # Rebuild the closed-form widths for the plotted ratios (the mesh agrees with
    # them to the band gated above, so one curve per ratio is enough).
    nx = int(spacing[0]["nx"]) if spacing else 48
    ratios = [float(r["ratio"]) for r in spacing]
    colours = [MUTED, BLUE, GREEN, PURPLE, AMBER]
    wmin, wmax = -5.5, -2.0
    for t in range(-5, -1):
        yy = sy(t, wmin, wmax, y0, y1 - y0)
        parts.append(f'<line x1="{x0}" y1="{yy}" x2="{x1}" y2="{yy}" stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, yy + 4, f"1e{t}", size=9, color=MUTED, anchor="end"))
    for si, r in enumerate(ratios):
        pts = []
        for i in range(nx):
            if r == 1.0:
                w = 0.05 / nx
            else:
                w = 0.05 * (r - 1.0) * r**i / (r**nx - 1.0)
            pts.append(
                f"{sx(i, 0, nx - 1, x0, x1 - x0)},{sy(log_floor(w), wmin, wmax, y0, y1 - y0)}"
            )
        c = colours[si % len(colours)]
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{c}" stroke-width="1.8"/>'
        )
        parts.append(txt(x1 + 12, y0 + 16 + 17 * si, f"ratio {r}", size=10, color=c))
    parts.append(txt(x0, y1 + 16, "x cell index (0 = the impingement wall)  -  width in m, log10",
                     size=9, color=MUTED))

    # ── panel 3: the rank ladder, as a table ──
    x0, y0, x1, y1 = panel_box(W, 670, 900)
    parts += panel(x0, y0, x1, y1, "3. ghost exactness and digest invariance")
    cols = [
        ("case", 10), ("decomp", 110), ("face ghosts", 200), ("exact", 300),
        ("unfilled", 370), ("outside", 450), ("ghost geom dev", 530),
        ("digest(u)", 660), ("digest(V)", 790),
    ]
    for name, dx in cols:
        parts.append(txt(x0 + 12 + dx, y0 + 20, name, size=10, weight="bold"))
    base = halo[0] if halo else None
    for ri, r in enumerate(halo):
        yy = y0 + 42 + 24 * ri
        ok = (
            int(r["face_exact"]) == int(r["face_ghosts"])
            and int(r["face_unfilled"]) == 0
            and int(r["outside_writes"]) == 0
            and float(r["ghost_geom_max_dev"]) == 0.0
            and (base is None or r["digest_u"] == base["digest_u"])
        )
        colour = GREEN if ok else RED
        vals = [
            r["label"], r["decomp"], r["face_ghosts"], r["face_exact"],
            r["face_unfilled"], r["outside_writes"], r["ghost_geom_max_dev"],
            r["digest_u"][:10], r["digest_v"][:10],
        ]
        for (name, dx), v in zip(cols, vals):
            parts.append(txt(x0 + 12 + dx, yy, str(v), size=10, color=colour))
    parts.append(txt(x0, y1 + 16,
                     "every digest must equal the 1-rank one exactly; green = all of "
                     "that row's gates met",
                     size=9, color=MUTED))

    parts.append(footer(
        H,
        "bench_graded_x_axis - 48x12x8 over [0,0.05]x[0,0.4]x[0,0.3], x on "
        "geometric edges of ratio 1.12 clustering at the wall. Bands and host in "
        "examples/bench_graded_x_axis/README.md.",
    ))
    write_svg(PLOT_PATH, parts)


if __name__ == "__main__":
    main()
