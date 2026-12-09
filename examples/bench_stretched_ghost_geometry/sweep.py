#!/usr/bin/env python3
"""bench_stretched_ghost_geometry — the gate.

Builds the binary, walks the rank x decomposition x periodicity x topology
ladder, parses the binary's own `GEOM` lines, and checks every one of them
against bands fixed here from first principles. Exits non-zero on any failure
and regenerates `plots/stretched_ghost_geometry.svg`.

What is gated, and where each band comes from:

  EXACT (0.0, bitwise)
    closure_max_abs            Summing a closed cell's signed outward face
                               areas is zero as an identity, and the two
                               contributions to each component are the same f64
                               with opposite signs, so the sum is exactly 0.0 in
                               IEEE-754 — not "small".
    xchg_adjacent_centre_abs   An in-domain ghost and its owner slice the *same*
    xchg_adjacent_volume_abs   two global edges with the same expression, so
                               their centroid and volume agree bit for bit. This
                               is the identity the pre-fix band broke by up to
                               4.04e-02 (field_core's
                               `the_extrapolated_ghost_band_is_what_slicing_replaced`).
    poisoned_ghosts            An owned ghost a plan promised to fill.
    unowned_writes             A ghost nothing owns that the plan wrote anyway.

  ROUNDOFF_CENTRE (1e-14, relative to the axis extent)
  ROUNDOFF_VOLUME (1e-12, relative to the analytic volume)
    Every centre and volume against the closed form of the continued stretching
    law. The substrate accumulates unit widths r^i and renormalises by their
    sum; the binary evaluates (r^k - 1)/(r^n - 1) directly. Two evaluation
    orders of the same algebra differ by O(n * eps) = O(17 * 2.2e-16) = 4e-15,
    amplified by the grading. The bands are ~2x and ~50x the largest value
    observed anywhere in the ladder, and ten or more orders of magnitude below
    the defect they are there to catch, so they are neither fitted to the
    output nor loose enough to let a real error through.

  TEETH (the gate must be able to fail)
    On a stretched case with wrapped ghosts, the pre-fix rule the binary
    reimplements (`legacy_*`) must miss the same identity by a wide margin:
    > 1e-3 in the centre and > 1.0 (100%) in the volume. Without this a green
    run would not distinguish "the law holds" from "the ladder reached no
    stretched wrapped ghost".

  MEASURED, NOT GATED
    outside_geometric_gap_rel  How far the boundary band's linear continuation
                               is from continuing the grading. That band is a
                               modelling choice for a boundary condition and
                               there is no cell outside the domain to be right
                               about, so this is reported as the honest weakness
                               and never gated.
    diagonal_unfilled          A face-only plan does not write edge/corner
                               ghosts. Expected, counted, not a failure.
    refused                    A ghost band wider than a rank's interior is
                               refused by name; the ladder includes such a rung
                               deliberately.

No third-party Python is used (no numpy, no matplotlib): the plot is written as
SVG text, so the gate runs on a bare interpreter in CI.
"""

import math
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CONFIG = os.path.join(HERE, "config.toml")
PLOTS_DIR = os.path.join(HERE, "plots")
PLOT_PATH = os.path.join(PLOTS_DIR, "stretched_ghost_geometry.svg")
# The committed record of every gated row, and the recorded baseline every
# re-run is diffed against. See `.github/scripts/benchcompare.py`.
RESULTS_DIR = os.path.join(HERE, "results")
# A second architecture's copy of the same records: reported, never gated.
# results/ is x86-64 Linux (the CI platform); this is aarch64 Darwin.
ARCH_DIR = os.path.join(HERE, "results_arm64")
# Outside results/, which is loaded wholesale as the record set.
CROSSCHECK = os.path.join(HERE, "crosscheck.json")
# What a record pair must agree on before its numbers are worth diffing.
TARGET_KEYS = ("bench", "gate", "rungs")
BIN = "bench_stretched_ghost_geometry"
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))
import benchcompare  # noqa: E402

# ───────────────────────── the ladder ─────────────────────────

# (nranks, forced decomposition or None, label)
#
# The forced rungs matter more here than the rank count does: the defect lives
# in the ghost band of a *graded* axis, so the ladder has to cut y and z
# explicitly and not rely on `factor_decomposition` happening to split them.
# `4 z-pencil` at ng = 3 cuts nz = 11 into 3/3/3/2 and is therefore *refused* on
# the last rank — that rung exercises the named refusal rather than skipping it.
LADDER = [
    (1, None, "1 serial"),
    (2, None, "2 auto"),
    (2, (1, 2, 1), "2 y-pencil"),
    (4, None, "4 auto"),
    (4, (1, 4, 1), "4 y-pencil"),
    (4, (1, 1, 4), "4 z-pencil"),
    (4, (2, 2, 1), "4 xy"),
    (4, (4, 1, 1), "4 x-pencil"),
]

# Periodicity cases.
#   none  physical boundaries everywhere: only the in-domain and out-of-domain
#         bands exist.
#   yz    the wall-resolved-channel shape: periodic in two directions, a graded
#         wall-normal axis with physical walls.
#   all   a fully periodic unit cell, which is the only case in which *every*
#         ghost has an owner, so the wrapped band is exercised on all three axes.
PERIODIC_CASES = ["none", "yz", "all"]

# A face-only plan and a 26-neighbour plan fill different ghosts but must give
# the same *geometry*: the geometry of a ghost does not depend on whether
# anything wrote a value into it. Running both is what says so.
TOPOLOGIES = ["face_only", "full26"]

# ───────────────────────── the bands ─────────────────────────

EXACT = 0.0
ROUNDOFF_CENTRE = 1.0e-14
ROUNDOFF_VOLUME = 1.0e-12
TEETH_CENTRE = 1.0e-3
TEETH_VOLUME = 1.0

EXACT_KEYS = [
    "closure_max_abs",
    "xchg_adjacent_centre_abs",
    "xchg_adjacent_volume_abs",
    "poisoned_ghosts",
    "unowned_writes",
]
CENTRE_KEYS = [
    "interior_centre_rel",
    "inside_centre_rel",
    "wrapped_centre_rel",
    "outside_centre_rel",
]
VOLUME_KEYS = [
    "interior_volume_rel",
    "inside_volume_rel",
    "wrapped_volume_rel",
    "outside_volume_rel",
    "area_sum_rel",
    "xchg_wrapped_centre_rel",
    "xchg_wrapped_volume_rel",
]

GEOM_RE = re.compile(r"^GEOM (.*)$", re.M)


def kv(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def sh(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, **kwargs)


def build():
    proc = sh(
        ["cargo", "build", "--release", "-p", BIN],
        cwd=REPO_ROOT,
    )
    if proc.returncode != 0:
        print(f"CHECKS FAILED: cargo build exited {proc.returncode}")
        sys.exit(1)
    exe = os.path.join(REPO_ROOT, "target", "release", BIN)
    if not os.path.exists(exe):
        print(f"CHECKS FAILED: {exe} was not produced")
        sys.exit(1)
    return exe


def mpirun(nranks, argv):
    """Run under mpirun, retrying with each oversubscribe spelling.

    OpenMPI changed the spelling between 4.x and 5.x and the CI runner has
    fewer cores than the widest rung, so the fallbacks are load-bearing.
    """
    if shutil.which("mpirun") is None:
        print("CHECKS FAILED: mpirun not on PATH")
        sys.exit(1)
    attempts = [[], ["--oversubscribe"], ["--map-by", ":OVERSUBSCRIBE"]]
    last = None
    for extra in attempts:
        cmd = ["mpirun"] + extra + ["-np", str(nranks)] + argv
        proc = sh(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        last = proc
        if proc.returncode == 0:
            return proc
    return last


def run_gate(exe, failures, notes):
    rows = []
    for periodic in PERIODIC_CASES:
        for topology in TOPOLOGIES:
            for nranks, decomp, label in LADDER:
                argv = [exe, "geom", CONFIG, "--periodic", periodic,
                        "--topology", topology]
                if decomp is not None:
                    argv += ["--decomp", ",".join(str(d) for d in decomp)]
                proc = mpirun(nranks, argv)
                if proc.returncode != 0:
                    failures.append(
                        f"{label} periodic={periodic} topology={topology}: "
                        f"exit {proc.returncode}\n"
                        f"      stdout: {proc.stdout[-400:]}\n"
                        f"      stderr: {proc.stderr[-400:]}"
                    )
                    continue
                found = GEOM_RE.findall(proc.stdout)
                if not found:
                    failures.append(
                        f"{label} periodic={periodic} topology={topology}: "
                        "no GEOM line in the output"
                    )
                    continue
                for line in found:
                    r = kv(line)
                    r["label"] = label
                    rows.append(r)

    if not rows:
        failures.append("the ladder produced no rows at all")
        return rows

    n_refused = 0
    n_teeth = 0
    for r in rows:
        tag = (f"{r['label']} periodic={r['periodic']} topology={r['topology']} "
               f"ng={r['ng']} ratio_y={r['ratio_y']}")
        if int(r["refused"]) == 1:
            n_refused += 1
            continue

        for k in EXACT_KEYS:
            v = float(r[k])
            if v != EXACT:
                failures.append(f"{tag}: {k} = {v:.6e}, must be exactly 0")
        for k in CENTRE_KEYS:
            v = float(r[k])
            if not v <= ROUNDOFF_CENTRE:
                failures.append(
                    f"{tag}: {k} = {v:.6e} exceeds the round-off band "
                    f"{ROUNDOFF_CENTRE:.1e}"
                )
        for k in VOLUME_KEYS:
            v = float(r[k])
            if not v <= ROUNDOFF_VOLUME:
                failures.append(
                    f"{tag}: {k} = {v:.6e} exceeds the round-off band "
                    f"{ROUNDOFF_VOLUME:.1e}"
                )

        # Every ghost that has an owner must have been classified; a rung that
        # saw no ghost at all would pass every band above vacuously.
        ghosts = (float(r["inside_ghosts"]) + float(r["wrapped_ghosts"])
                  + float(r["outside_ghosts"]))
        if ghosts <= 0:
            failures.append(f"{tag}: no ghost cells were examined")
        if float(r["interior_cells"]) <= 0:
            failures.append(f"{tag}: no interior cells were examined")

        # Teeth: on a stretched wrapped band the pre-fix rule must be far
        # outside the bands the new one sits inside.
        stretched = abs(float(r["ratio_y"]) - 1.0) > 1e-12
        if stretched and float(r["wrapped_ghosts"]) > 0:
            lc = float(r["legacy_wrapped_centre_rel"])
            lv = float(r["legacy_wrapped_volume_rel"])
            if not lc > TEETH_CENTRE:
                failures.append(
                    f"{tag}: the pre-fix rule's wrapped-ghost centre error is "
                    f"{lc:.6e}, under the teeth threshold {TEETH_CENTRE:.1e} — "
                    "this gate could not have caught the defect it exists for"
                )
            if not lv > TEETH_VOLUME:
                failures.append(
                    f"{tag}: the pre-fix rule's wrapped-ghost volume error is "
                    f"{lv:.6e}, under the teeth threshold {TEETH_VOLUME:.1e}"
                )
            if lc > TEETH_CENTRE and lv > TEETH_VOLUME:
                n_teeth += 1

    live = [r for r in rows if int(r["refused"]) == 0]
    if n_teeth == 0:
        failures.append(
            "no rung reached a stretched wrapped ghost, so the teeth check "
            "never ran: the gate is vacuous as configured"
        )

    def worst(keys):
        return max(max(float(r[k]) for k in keys) for r in live) if live else 0.0

    notes.append(
        f"RESULT: {len(live)} live rows ({n_refused} refused by name), "
        f"worst centre deviation {worst(CENTRE_KEYS):.3e} (band "
        f"{ROUNDOFF_CENTRE:.0e}), worst volume/area deviation "
        f"{worst(VOLUME_KEYS):.3e} (band {ROUNDOFF_VOLUME:.0e}), "
        f"face-area closure and the adjacent-ghost identity exactly 0 on every "
        f"row."
    )
    teeth_rows = [r for r in live
                  if abs(float(r["ratio_y"]) - 1.0) > 1e-12
                  and float(r["wrapped_ghosts"]) > 0]
    if teeth_rows:
        notes.append(
            "TEETH: on the same {} stretched wrapped rows the pre-fix rule "
            "(linear continuation off the opposite end's spacing, reimplemented "
            "inside the binary) misses the identity by up to {:.3e} in the "
            "centre and {:.4g}x in the volume. That is the defect this fix "
            "removes, measured by the gate that now forbids it.".format(
                len(teeth_rows),
                max(float(r["legacy_wrapped_centre_rel"]) for r in teeth_rows),
                max(float(r["legacy_wrapped_volume_rel"]) for r in teeth_rows),
            )
        )
    gaps = [float(r["outside_geometric_gap_rel"]) for r in live]
    if gaps:
        notes.append(
            "WEAKNESS (measured, never gated): outside the physical domain on a "
            "non-periodic axis the ghost band continues the *end spacing* "
            "linearly, which differs from continuing the geometric grading by up "
            f"to {max(gaps):.3e} of the axis extent on this ladder. Nothing owns "
            "a cell out there, so neither rule is 'correct' — but a solver that "
            "imposes a boundary condition through that band on a strongly graded "
            "mesh is using a band whose widths stop following the grading, and "
            "this gate does not and cannot say that is right."
        )
    nofill = [float(r["diagonal_unfilled"]) for r in live
              if r["topology"] == "face_only"]
    if nofill:
        notes.append(
            "EXPECTED: a face-only plan left up to {:.0f} owned edge/corner "
            "ghosts unwritten per rung. That is what face-only means; their "
            "geometry is still gated above, because a ghost's geometry does not "
            "depend on whether anything wrote a value into it.".format(max(nofill))
        )
    return rows


# ───────────────────────── the plot ─────────────────────────

W, H = 1180, 760
BG = "#ffffff"
FG = "#0f172a"
GRID = "#e2e8f0"
BLUE = "#2563eb"
RED = "#dc2626"
AMBER = "#d97706"
GREEN = "#059669"
GREY = "#64748b"


def esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def txt(x, y, s, size=11, color=FG, weight="normal", anchor="start"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{esc(s)}</text>')


def write_plot(rows, failed):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    live = [r for r in rows if int(r["refused"]) == 0]
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}">',
         f'<rect width="{W}" height="{H}" fill="{BG}"/>']
    p.append(txt(24, 34, "FIELD ghost geometry on a stretched mesh", size=20,
                 weight="bold"))
    p.append(txt(24, 54,
                 "every ghost centre, volume and face-area sum against the closed "
                 "form of the continued stretching law", size=11, color=GREY))
    status = "FAIL" if failed else "PASS"
    p.append(txt(W - 24, 34, status, size=20, weight="bold",
                 color=RED if failed else GREEN, anchor="end"))

    # ── panel 1: log-scale deviation, measured vs pre-fix, by stretch ratio ──
    x0, x1, y0, y1 = 80, 640, 110, 470
    p.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
             f'fill="none" stroke="{GRID}"/>')
    p.append(txt(x0, y0 - 14, "max relative deviation per row (log scale)",
                 size=12, weight="bold"))
    lo_e, hi_e = -17, 4

    def ypix(v):
        e = -17.0 if v <= 0 else max(lo_e, min(hi_e, math.log10(v)))
        return y1 - (e - lo_e) / (hi_e - lo_e) * (y1 - y0)

    for e in range(lo_e, hi_e + 1, 3):
        yy = ypix(10.0 ** e)
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                 f'stroke="{GRID}"/>')
        p.append(txt(x0 - 8, yy + 4, f"1e{e}", size=9, color=GREY, anchor="end"))
    for band, col, lab in ((ROUNDOFF_CENTRE, BLUE, "centre band 1e-14"),
                           (ROUNDOFF_VOLUME, GREEN, "volume band 1e-12")):
        yy = ypix(band)
        p.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                 f'stroke="{col}" stroke-dasharray="5,3"/>')
        p.append(txt(x1 + 6, yy + 4, lab, size=9, color=col))

    ratios = sorted({r["ratio_y"] for r in live}, key=float)
    cw = (x1 - x0) / max(1, len(ratios))
    for i, ry in enumerate(ratios):
        sub = [r for r in live if r["ratio_y"] == ry]
        cx = x0 + cw * (i + 0.5)
        p.append(f'<line x1="{x0+cw*i:.1f}" y1="{y0}" x2="{x0+cw*i:.1f}" '
                 f'y2="{y1}" stroke="{GRID}"/>')
        p.append(txt(cx, y1 + 18, f"r = {float(ry):.3g}", size=11, anchor="middle"))
        p.append(txt(cx, y1 + 32, f"{len(sub)} rows", size=9, color=GREY,
                     anchor="middle"))
        series = (
            (CENTRE_KEYS, BLUE, -cw * 0.30),
            (VOLUME_KEYS, GREEN, -cw * 0.10),
            (["legacy_wrapped_centre_rel"], AMBER, cw * 0.10),
            (["legacy_wrapped_volume_rel"], RED, cw * 0.30),
        )
        for keys, col, dx in series:
            vals = [max(float(r[k]) for k in keys) for r in sub]
            vals = [v for v in vals if v > 0.0]
            if not vals:
                continue
            top, bot = ypix(max(vals)), ypix(min(vals))
            p.append(f'<line x1="{cx+dx:.1f}" y1="{top:.1f}" x2="{cx+dx:.1f}" '
                     f'y2="{bot:.1f}" stroke="{col}" stroke-width="3" '
                     f'stroke-linecap="round" opacity="0.75"/>')
            p.append(f'<circle cx="{cx+dx:.1f}" cy="{top:.1f}" r="3.2" '
                     f'fill="{col}"/>')
    legend = [(BLUE, "centre, vs closed form (gated)"),
              (GREEN, "volume / face-area sum (gated)"),
              (AMBER, "pre-fix wrapped centre (measured)"),
              (RED, "pre-fix wrapped volume (measured)")]
    for i, (col, lab) in enumerate(legend):
        ly = y0 + 16 + i * 16
        p.append(f'<rect x="{x0+12}" y="{ly-8}" width="10" height="10" fill="{col}"/>')
        p.append(txt(x0 + 28, ly + 1, lab, size=10, color=FG))

    # ── panel 2: the weakness, by ratio ──
    bx0, bx1, by0, by1 = 760, 1130, 110, 470
    p.append(f'<rect x="{bx0}" y="{by0}" width="{bx1-bx0}" height="{by1-by0}" '
             f'fill="none" stroke="{GRID}"/>')
    p.append(txt(bx0, by0 - 14, "the weakness: boundary band vs the grading",
                 size=12, weight="bold"))
    gaps = []
    for ry in ratios:
        sub = [float(r["outside_geometric_gap_rel"]) for r in live
               if r["ratio_y"] == ry]
        gaps.append((ry, max(sub) if sub else 0.0))
    gmax = max([g for _, g in gaps] + [1e-16])
    bw = (bx1 - bx0) / max(1, len(gaps))
    for i, (ry, g) in enumerate(gaps):
        hgt = 0.0 if gmax <= 0 else (g / gmax) * (by1 - by0 - 40)
        bxc = bx0 + bw * i + bw * 0.2
        p.append(f'<rect x="{bxc:.1f}" y="{by1-hgt:.1f}" width="{bw*0.6:.1f}" '
                 f'height="{hgt:.1f}" fill="{AMBER}" opacity="0.75"/>')
        p.append(txt(bxc + bw * 0.3, by1 - hgt - 6, f"{g:.1e}", size=9,
                     color=FG, anchor="middle"))
        p.append(txt(bxc + bw * 0.3, by1 + 18, f"r = {float(ry):.3g}", size=11,
                     anchor="middle"))
    p.append(txt(bx0 + 8, by0 + 18,
                 "fraction of the axis extent by which the", size=9, color=GREY))
    p.append(txt(bx0 + 8, by0 + 30,
                 "out-of-domain band departs from the grading", size=9, color=GREY))

    # ── footer tiles ──
    def tile(i, value, label, col):
        tx = 24 + i * 286
        p.append(txt(tx, 556, value, size=19, color=col, weight="bold"))
        words, lines, cur = label.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 40:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        for j, ln in enumerate(lines[:4]):
            p.append(txt(tx, 574 + j * 12, ln, size=9, color=GREY))

    wc = max((max(float(r[k]) for k in CENTRE_KEYS) for r in live), default=0.0)
    wv = max((max(float(r[k]) for k in VOLUME_KEYS) for r in live), default=0.0)
    teeth = [r for r in live if abs(float(r["ratio_y"]) - 1.0) > 1e-12
             and float(r["wrapped_ghosts"]) > 0]
    lv = max((float(r["legacy_wrapped_volume_rel"]) for r in teeth), default=0.0)
    tile(0, f"{wc:.2e}",
         f"worst ghost-centre deviation from the closed form, over {len(live)} "
         f"live rows; band {ROUNDOFF_CENTRE:.0e}", BLUE)
    tile(1, f"{wv:.2e}",
         f"worst volume / face-area-sum deviation; band {ROUNDOFF_VOLUME:.0e}",
         GREEN)
    tile(2, "0",
         "per-cell signed face-area closure, and an in-domain ghost against its "
         "owner: exactly zero, bitwise, on every row", GREEN)
    tile(3, f"{lv:.3g}x",
         "worst wrapped-ghost volume error the pre-fix rule gave on the same "
         "rows — the defect this gate forbids", RED)
    p.append(txt(24, H - 14,
                 "the out-of-domain band at a physical boundary is a modelling "
                 "choice, not an identity: it is measured here and never gated",
                 size=9, color=GREY))
    p.append("</svg>")
    with open(PLOT_PATH, "w") as f:
        f.write("\n".join(p) + "\n")
    print(f"wrote {os.path.relpath(PLOT_PATH, REPO_ROOT)}")


def main():
    exe = build()
    failures, notes = [], []
    rows = run_gate(exe, failures, notes)

    # ── record comparators (.github/scripts/benchcompare.py) ──────────────────────────
    # Until now this sweep gated its rows and threw them away, so "the numbers
    # did not move" was a claim about a figure and a console line, not about
    # anything committed. The rows are now persisted exactly as the gates read
    # them -- no re-derivation, so the gate output above is untouched by
    # construction -- and the committed copy is the recorded baseline each
    # re-run is diffed against, field by field.
    #
    # `numify` because the rows are parsed from the binary's `k=v` stdout, so
    # every field arrives as a string and only the numeric path can tell a
    # last-bit difference from a real one. `rungs` is a target key, not a
    # result: a ladder silently shortened is a different measurement, not a
    # smaller one.
    #
    # A *refusal* joins `failures`: a comparison that could not be performed
    # must never be quieter than one that ran and passed.
    records = {"geom": {"bench": BIN, "gate": "geom", "rungs": len(LADDER),
                        "rows": rows}}
    failures += benchcompare.compare_and_report(
        records, RESULTS_DIR, target_keys=TARGET_KEYS, repo_root=REPO_ROOT,
        arch_dir=ARCH_DIR, crosscheck=CROSSCHECK, set_target=BIN,
        transform=benchcompare.numify,
    )

    write_plot(rows, bool(failures))

    print()
    for n in notes:
        print(n)
        print()
    if failures:
        print(f"CHECKS FAILED ({len(failures)}):")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    live = [r for r in rows if int(r["refused"]) == 0]
    print(
        f"CHECKS PASSED: {len(live)} live rows over "
        f"{len(LADDER)} decompositions x {len(PERIODIC_CASES)} periodicities x "
        f"{len(TOPOLOGIES)} topologies; every ghost centre and volume within "
        f"round-off of the closed-form stretching law, face-area closure and the "
        f"adjacent-ghost identity exactly zero."
    )


if __name__ == "__main__":
    main()
