#!/usr/bin/env python3
"""Run FIELD's periodic rank-wrap halo ladder and regenerate the committed plot.

Three gates, each with its own pass band (see README.md):

  halo     every ghost the periodic wrap gives an owner is *bitwise* equal to
           the value its owner computed, nothing with no owner anywhere is
           written, reverse exchange accumulates exactly across the wrap, and a
           fully periodic box emits no physical-boundary face. Run at 1, 2, 3, 4,
           6 and 8 ranks, at forced pencil and cube decompositions, at both halo
           topologies, at the ng ladder plus the widest band each decomposition
           can carry, and with the stretched y axis on and off.

  invar    the gathered interior field after N steps of a deterministic fully
           periodic 27-point relaxation is bitwise identical to the single-rank
           run at every rank count and decomposition in the ladder. The stencil
           reads all 26 neighbours, so this also gates that the wrap delivers
           edge and corner periodic ghosts.

  control  the same relaxation with the wrap OFF must differ from the periodic
           result, and the wrap must own a non-zero number of ghosts on every
           rung. Without these the two gates above could be green for a run in
           which periodicity made no difference, or which exchanged nothing.

Nothing here is a recorded-but-ungated outcome: every number this script prints
is either gated or explicitly labelled a measurement of something that *should*
be non-zero (a periodic ghost's centroid is one period from its owner's — that
is what a periodic ghost is).

No third-party Python is used (no numpy, no matplotlib): the plot is written as
hand-built SVG so it regenerates byte-identically.

The scaffolding -- the release build, the `mpirun` over-subscribe retry
ladder, the `k=v` parser, and the SVG page/panel primitives -- is shared with
the other sweeps in `.github/scripts/sweeplib.py`. Only the gates and the figure's
content are local to this file.
"""

import os
import re
import struct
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
    PURPLE,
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
import sweeplib  # noqa: E402
import benchcompare  # noqa: E402

BENCH = "bench_periodic_halo"
PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")
PLOT_PATH = os.path.join(PLOTS_DIR, "periodic_halo.svg")
CONFIG = os.path.join(SCRIPT_DIR, "config.toml")
OUT_DIR = os.path.join(SCRIPT_DIR, "out")
# The committed record of every gated row, and the recorded baseline every
# re-run is diffed against. See `.github/scripts/benchcompare.py`.
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
# A second architecture's copy of the same records: reported, never gated.
# results/ is x86-64 Linux (the CI platform); this is aarch64 Darwin.
ARCH_DIR = os.path.join(SCRIPT_DIR, "results_arm64")
# Outside results/, which is loaded wholesale as the record set.
CROSSCHECK = os.path.join(SCRIPT_DIR, "crosscheck.json")
# What a record pair must agree on before its numbers are worth diffing.
TARGET_KEYS = ("bench", "gate", "rungs")

# (ranks, forced decomposition or None, label)
#
# 1 is not a control here but a first-class rung: with every axis periodic a
# single-rank plan has no links at all and every wrap is a local copy, which is
# the configuration a serial periodic run lives on and the one the serial comm
# backend could not service as a message.
#
# 2 and 4 matter for a reason specific to the wrap: `decomp[axis] == 2` makes a
# rank's low and high neighbours on that axis the SAME rank, so the plan holds
# two links to one peer and the two ends must agree which is which. `4 xy` and
# `8 cube` push that to two and three axes at once. The pencils put one rank on
# two axes, so those wraps land on the rank itself.
LADDER = [
    (1, None, "1 auto"),
    (2, None, "2 auto"),
    (3, None, "3 auto"),
    (4, None, "4 auto"),
    (6, None, "6 auto"),
    (8, None, "8 auto"),
    (2, (1, 2, 1), "2 y-pencil"),
    (4, (2, 2, 1), "4 xy"),
    (4, (1, 4, 1), "4 y-pencil"),
    (4, (1, 1, 4), "4 z-pencil"),
    (6, (1, 3, 2), "6 yz"),
    (8, (2, 2, 2), "8 cube"),
    (8, (8, 1, 1), "8 x-pencil"),
]

# Periodicity cases. `all` is the fully periodic box (a unit cell); `xz` is the
# wall-resolved channel — periodic in the two homogeneous directions, physical
# walls on the stretched one, which is the shape dev_field_lbm and dev_field_fem
# actually need.
PERIODIC_CASES = [("all", True), ("all", False), ("xz", True)]

PERIODIC_RE = re.compile(r"^PERIODIC (.*)$", re.M)
RELAX_RE = re.compile(r"^RELAX (.*)$", re.M)

# Bands. Nothing here is fitted to the output: 0.0 is exact bitwise equality.
EXACT = 0.0


def build():
    """This example's release binary. `sweeplib.build_release` echoes the cargo
    line and refuses to continue if the binary is not there afterwards."""
    return build_release(BENCH)


def mpirun(nranks, argv):
    """The shared over-subscribe retry ladder, with this sweep's own stderr
    policy: OpenMPI's TCP-interface chatter on this box is noise, but it is
    passed through verbatim here rather than filtered, so nothing the launcher
    says about a 6- or 8-rank run on a 4-core box can go missing."""
    return sweeplib.mpirun(nranks, argv, stderr="all")


def read_f64(path):
    with open(path, "rb") as f:
        raw = f.read()
    n = len(raw) // 8
    return list(struct.unpack(f"<{n}d", raw[: n * 8]))


# ───────────────────────── gates ─────────────────────────


def run_halo_gate(exe, failures, notes):
    rows = []
    for periodic, stretch in PERIODIC_CASES:
        for topology in ("face_only", "full26"):
            for nranks, decomp, label in LADDER:
                argv = [exe, "halo", CONFIG, "--periodic", periodic,
                        "--topology", topology]
                if stretch:
                    argv.append("--stretch-y")
                if decomp:
                    argv += ["--decomp", ",".join(str(d) for d in decomp)]
                proc = mpirun(nranks, argv)
                found = PERIODIC_RE.findall(proc.stdout)
                if proc.returncode != 0 or not found:
                    failures.append(
                        f"halo {label} periodic={periodic} topology={topology} "
                        f"stretch_y={stretch}: exit {proc.returncode}, "
                        f"{len(found)} rows"
                    )
                    continue
                for m in found:
                    r = kv(m)
                    r["label"] = label
                    rows.append(r)

    for r in rows:
        tag = (f"{r['label']} decomp={r['decomp']} ng={r['ng']} "
               f"topology={r['topology']} periodic={r['periodic']} "
               f"stretch_y={r['stretch_y']}")
        if int(r["refused"]) or int(r["refusal_expected"]):
            # The refusal path itself is gated by bench_halo_partition and by a
            # unit test; here it only has to be self-consistent.
            if int(r["refused"]) != int(r["refusal_expected"]):
                failures.append(
                    f"halo {tag}: {r['refused']} ranks refused but "
                    f"{r['refusal_expected']} should have"
                )
            continue
        if r["status"] != "PASS":
            failures.append(f"halo {tag}: the binary reported FAIL")
        # Gate 1: the wrap's own ghosts, bitwise. On a face-only plan only the
        # face class is claimed, so the unclaimed diagonal wrap ghosts must come
        # back UNFILLED rather than exact — the same branch the whole-plan
        # face/edge/corner totals take.
        wrap = int(r["wrap_ghosts"])
        wrap_exact = int(r["wrap_exact"])
        wrap_unfilled = int(r["wrap_unfilled"])
        if wrap == 0:
            failures.append(
                f"halo {tag}: the wrap owned no ghost at all, so this row's "
                "exactness gate is vacuous"
            )
        if r["topology"] == "full26":
            if wrap_exact != wrap or wrap_unfilled != 0:
                failures.append(
                    f"halo {tag}: {wrap_exact} of {wrap} wrap-owned ghosts bitwise "
                    f"exact, {wrap_unfilled} never written"
                )
        elif wrap_exact + wrap_unfilled != wrap:
            failures.append(
                f"halo {tag}: {wrap_exact} exact + {wrap_unfilled} unfilled != "
                f"{wrap} wrap-owned ghosts"
            )
        # Gate 2: the whole plan, as GhostTally::passes reads it.
        if int(r["face_exact"]) != int(r["face_ghosts"]) or int(r["face_unfilled"]):
            failures.append(
                f"halo {tag}: {r['face_exact']} of {r['face_ghosts']} face ghosts "
                f"exact, {r['face_unfilled']} unfilled"
            )
        if r["topology"] == "full26":
            if int(r["edge_exact"]) != int(r["edge_ghosts"]) or int(
                r["corner_exact"]
            ) != int(r["corner_ghosts"]):
                failures.append(
                    f"halo {tag}: diagonal ghosts not all exact "
                    f"({r['edge_exact']}/{r['edge_ghosts']} edge, "
                    f"{r['corner_exact']}/{r['corner_ghosts']} corner)"
                )
        elif int(r["edge_filled"]) or int(r["corner_filled"]):
            failures.append(
                f"halo {tag}: a face-only plan filled "
                f"{r['edge_filled']} edge and {r['corner_filled']} corner ghosts"
            )
        if float(r["forward_max_err"]) != EXACT:
            failures.append(
                f"halo {tag}: forward_max_err = {r['forward_max_err']} != 0"
            )
        # Gate 3: the negative control and the reverse path.
        if int(r["outside_writes"]):
            failures.append(
                f"halo {tag}: {r['outside_writes']} cells with no owner anywhere "
                "were written"
            )
        if int(r["reverse_mismatch"]):
            failures.append(
                f"halo {tag}: {r['reverse_mismatch']} interior cells wrong after "
                "reverse exchange"
            )
        # Gate 4: a periodic axis is not a physical boundary.
        if r["periodic"] == "all" and int(r["boundary_faces"]) != 0:
            failures.append(
                f"halo {tag}: a fully periodic box emitted "
                f"{r['boundary_faces']} physical-boundary faces; a BC applied "
                "there would overwrite the owner's value"
            )
        if r["periodic"] == "xz" and int(r["boundary_faces"]) == 0:
            failures.append(
                f"halo {tag}: periodic in x and z only, but no y wall face was "
                "emitted; the wrap has removed a boundary it should not have"
            )
        # Gate 5: no link to self, and the unsplit periodic axes produced local
        # copies rather than messages.
        onerank = r["label"] == "1 auto"
        if onerank and int(r["links"]) != 0:
            failures.append(
                f"halo {tag}: a single-rank periodic plan must have no link "
                f"(got {r['links']}); a self-send would hit the serial backend's "
                "unreachable! point-to-point methods"
            )
        if onerank and int(r["local_copies"]) == 0:
            failures.append(
                f"halo {tag}: a single-rank periodic plan must carry local copies"
            )

    # A measurement, labelled as one and expected non-zero: a periodic ghost's
    # own centroid is its *image's* coordinate, one period from its owner's.
    geoms = [float(r["ghost_geom_max_dev"]) for r in rows if not int(r["refused"])]
    if geoms:
        notes.append(
            "MEASUREMENT (expected non-zero, not a defect): a periodic ghost's own "
            f"FvMesh::cell_centroid differs from its owner's by up to "
            f"{max(geoms):.3e}, which is the domain period on the longest wrapped "
            "axis. That is what a periodic ghost must be — the cell one layer past "
            "the high end of a periodic axis is the image of the cell at the low "
            "end, one period away, not a second copy at the owner's coordinate. "
            "Only the exchanged VALUES are the owner's, and those are bitwise. A "
            "solver that derives a quantity from a periodic ghost's centroid is "
            "reading the image position, which is almost always what it wants and "
            "is never the owner's position."
        )
    return rows


def run_invariance_gate(exe, failures, notes):
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for periodic, stretch in PERIODIC_CASES:
        ref_digest = None
        ref_path = None
        for nranks, decomp, label in LADDER:
            tag = f"{periodic}_{'s' if stretch else 'u'}_{label}".replace(" ", "_")
            out = os.path.join(OUT_DIR, "relax_" + tag + ".f64")
            argv = [exe, "relax", CONFIG, "--periodic", periodic, "--out", out]
            if stretch:
                argv.append("--stretch-y")
            if decomp:
                argv += ["--decomp", ",".join(str(d) for d in decomp)]
            proc = mpirun(nranks, argv)
            found = RELAX_RE.findall(proc.stdout)
            if proc.returncode != 0 or not found:
                failures.append(
                    f"relax {label} periodic={periodic} stretch_y={stretch}: "
                    f"exit {proc.returncode}, {len(found)} rows"
                )
                continue
            r = kv(found[0])
            r["label"] = label
            r["case"] = f"periodic={periodic} stretch_y={stretch}"
            if ref_digest is None:
                ref_digest, ref_path = r["digest"], out
                r["bitwise_identical"] = True
            else:
                same = r["digest"] == ref_digest
                r["bitwise_identical"] = same
                if not same:
                    va, vb = read_f64(ref_path), read_f64(out)
                    ndiff = sum(1 for x, y in zip(va, vb) if x != y)
                    maxd = max((abs(x - y) for x, y in zip(va, vb)), default=0.0)
                    r["ndiff"] = ndiff
                    failures.append(
                        f"relax {label} {r['case']}: digest {r['digest']} != "
                        f"serial {ref_digest}; {ndiff} of {len(va)} cells differ, "
                        f"max |delta| = {maxd:.3e}. The periodic halo is not "
                        "partition-invariant on this decomposition."
                    )
            rows.append(r)
    return rows


def run_control_gate(exe, rows, failures, notes):
    """The wrap must change the answer, and the relaxation must change the field."""
    periodic_rows = [r for r in rows if r["periodic"] == "all" and r["stretch_y"] == "true"]
    if not periodic_rows:
        failures.append("control: the fully periodic stretched case did not run")
        return {}
    ref = periodic_rows[0]["digest"]

    proc = mpirun(1, [exe, "relax", CONFIG, "--periodic", "none", "--stretch-y"])
    nowrap = kv(RELAX_RE.findall(proc.stdout)[0]) if RELAX_RE.findall(proc.stdout) else None
    if proc.returncode != 0 or not nowrap:
        failures.append("control: the no-wrap run failed")
        return {}
    if nowrap["digest"] == ref:
        failures.append(
            "control: switching the periodic wrap OFF reproduced the periodic "
            "result exactly. Either the wrap is not what fills those ghosts, or "
            "the stencil never reads them — either way the invariance gate above "
            "is vacuous."
        )
    proc0 = mpirun(1, [exe, "relax", CONFIG, "--periodic", "all", "--stretch-y",
                       "--steps", "0"])
    zero = kv(RELAX_RE.findall(proc0.stdout)[0]) if RELAX_RE.findall(proc0.stdout) else None
    if not zero or zero["digest"] == ref:
        failures.append(
            "control: the relaxation changed nothing in the configured number of "
            "steps, so the invariance gate is comparing initial conditions"
        )
    notes.append(
        "NEGATIVE CONTROL: with the wrap OFF the same 40-step fully periodic "
        f"relaxation gives digest {nowrap['digest']} against {ref} with the wrap "
        f"on (sum {float(nowrap['sum']):.6e} vs {float(periodic_rows[0]['sum']):.6e}). "
        "Without the wrap the cells at the domain edge relax against never-written "
        "ghosts instead of against their periodic images — the silent wrong answer "
        "a periodic run on an unwrapped halo gives, measured."
    )
    return {"nowrap_digest": nowrap["digest"], "periodic_digest": ref,
            "nowrap_sum": float(nowrap["sum"]),
            "periodic_sum": float(periodic_rows[0]["sum"])}


# ───────────────────────── plotting (hand-built SVG) ─────────────────────────

# The palette, `esc`/`txt`, the page scaffold (`document`), the panel frames
# (`panel_box`/`panel`), the footnote and the writer all come from
# `.github/scripts/sweeplib.py`. What is drawn inside each panel is this benchmark's
# claim, so it stays here.


def write_plot(halo_rows, relax_rows, control, failed):
    W, H = 1200, 760
    p = document(
        W, H,
        "FIELD bench_periodic_halo — the periodic rank-wrap halo",
        "26x15x9 grid, geometric y grading 1.12; every band is exact bitwise "
        "equality, not a fitted tolerance",
        failed,
    )

    # ── panel 1: partition invariance across the ladder ──
    x0, y0, x1, y1 = panel_box(W, 100, 300)
    p += panel(x0, y0, x1, y1,
               "1 — partition invariance of a fully periodic 27-point "
               "relaxation: gathered field vs the single-rank run")
    n = max(len(relax_rows), 1)
    step = (x1 - x0) / n
    groups = []
    for i, r in enumerate(relax_rows):
        cx = x0 + step * (i + 0.5)
        ok = r.get("bitwise_identical", False)
        col = GREEN if ok else RED
        # Exact identity has no magnitude to plot, so the marker is categorical.
        h = (y1 - y0 - 46) if ok else 12
        p.append(f'<rect x="{cx-step*0.34:.1f}" y="{y1-h:.1f}" '
                 f'width="{max(step*0.68,1.0):.1f}" height="{h:.1f}" '
                 f'fill="{col}" fill-opacity="0.85"/>')
        p.append(txt(cx, y1 + 13, r["label"], size=7, anchor="middle"))
        p.append(txt(cx, y1 + 23, r["decomp"], size=6, color="#64748b",
                     anchor="middle"))
        if not ok:
            p.append(txt(cx, y1 - h - 6, f"{r.get('ndiff','?')}", size=8,
                         color=RED, anchor="middle"))
        key = r["case"]
        if not groups or groups[-1][0] != key:
            groups.append([key, cx, cx])
        else:
            groups[-1][2] = cx
    for name, gx0, gx1 in groups:
        p.append(f'<line x1="{gx0-step*0.4:.1f}" y1="{y0+6}" x2="{gx1+step*0.4:.1f}" '
                 f'y2="{y0+6}" stroke="{INK}" stroke-width="1"/>')
        p.append(txt((gx0 + gx1) / 2, y0 + 20, name, size=9, anchor="middle",
                     weight="bold"))
    agree = sum(1 for r in relax_rows if r.get("bitwise_identical"))
    p.append(txt(x1 - 2, y0 - 6, "full bar = bit-for-bit identical to 1 rank",
                 size=10, color=GREEN, anchor="end"))
    p.append(txt(x1 + 12, y0 + 16, "compared as a digest of", size=10, color="#64748b"))
    p.append(txt(x1 + 12, y0 + 30, "the raw IEEE-754 bytes", size=10, color="#64748b"))
    p.append(txt(x1 + 12, y0 + 56, f"{agree} / {len(relax_rows)}", size=16,
                 color=INK, weight="bold"))
    p.append(txt(x1 + 12, y0 + 72, "runs agree with 1 rank", size=10, color="#64748b"))
    if relax_rows:
        p.append(txt(x1 + 12, y0 + 92, f"steps = {relax_rows[0]['steps']}", size=10,
                     color="#64748b"))
    p.append(txt(x1 + 12, y0 + 118, "the stencil reads all", size=10, color=PURPLE))
    p.append(txt(x1 + 12, y0 + 132, "26 neighbours, so this", size=10, color=PURPLE))
    p.append(txt(x1 + 12, y0 + 146, "gates edge and corner", size=10, color=PURPLE))
    p.append(txt(x1 + 12, y0 + 160, "periodic ghosts too", size=10, color=PURPLE))
    # The digest value itself is machine-specific (libm and FMA differ between
    # x86-64 and aarch64), so it is deliberately NOT drawn: the figure has to
    # regenerate byte-identically on either host.

    # ── panel 2: wrap-owned ghosts, by rank count ──
    x0, y0, x1, y1 = panel_box(W, 382, 556)
    p += panel(x0, y0, x1, y1,
               "2 — ghosts only the periodic wrap can own, and how many came "
               "back bitwise exact (full26 rows)")
    f26 = [r for r in halo_rows
           if r["topology"] == "full26" and not int(r["refused"])
           and r["periodic"] == "all" and r["stretch_y"] == "true"]
    # One bar per (rank count, ng), in ladder order.
    bars = [(f"{r['ranks']}r ng{r['ng']}", int(r["wrap_ghosts"]), int(r["wrap_exact"]))
            for r in f26]
    top = max([b[1] for b in bars] + [1])
    gw = (x1 - x0) / max(len(bars), 1)
    for i, (name, total, got) in enumerate(bars):
        cx = x0 + gw * (i + 0.5)
        ht = (y1 - y0 - 44) * total / top
        hg = (y1 - y0 - 44) * got / top
        p.append(f'<rect x="{cx-gw*0.36:.1f}" y="{y1-ht:.1f}" '
                 f'width="{max(gw*0.34,1.0):.1f}" height="{ht:.1f}" '
                 f'fill="{BLUE}" fill-opacity="0.35"/>')
        col = GREEN if got == total else RED
        p.append(f'<rect x="{cx+gw*0.02:.1f}" y="{y1-hg:.1f}" '
                 f'width="{max(gw*0.34,1.0):.1f}" height="{max(hg,1.5):.1f}" '
                 f'fill="{col}" fill-opacity="0.9"/>')
        p.append(txt(cx, y1 + 13, name, size=6, anchor="middle"))
    p.append(txt(x1 + 12, y0 + 16, "pale = owned by the wrap", size=10, color=BLUE))
    p.append(txt(x1 + 12, y0 + 30, "solid = bitwise exact", size=10, color=GREEN))
    tot_wrap = sum(b[1] for b in bars)
    tot_exact = sum(b[2] for b in bars)
    p.append(txt(x1 + 12, y0 + 56, f"{tot_exact}", size=18, color=GREEN,
                 weight="bold"))
    p.append(txt(x1 + 12, y0 + 72, f"of {tot_wrap} wrap-owned", size=9,
                 color="#64748b"))
    p.append(txt(x1 + 12, y0 + 84, "ghosts bitwise exact", size=9, color="#64748b"))
    p.append(txt(x1 + 12, y0 + 106, "(fully periodic, stretched", size=9,
                 color="#64748b"))
    p.append(txt(x1 + 12, y0 + 118, "y, 26-neighbour rows)", size=9, color="#64748b"))
    maxerr = max([float(r["forward_max_err"]) for r in halo_rows] or [0.0])
    p.append(txt(x1 + 12, y0 + 140, f"forward_max_err = {maxerr:.1e}", size=9,
                 color="#64748b"))

    # ── panel 3: the four things the wrap changes, as tiles ──
    x0, y0, x1, y1 = panel_box(W, 626, 712)
    p += panel(x0, y0, x1, y1,
               "3 — what the wrap changes, and the controls that make the gates "
               "above non-vacuous")
    onerank = [r for r in halo_rows if r["label"] == "1 auto"
               and r["topology"] == "full26" and r["periodic"] == "all"]
    copies = max([int(r["local_copies"]) for r in onerank] or [0])
    bf_all = max([int(r["boundary_faces"]) for r in halo_rows
                  if r["periodic"] == "all" and not int(r["refused"])] or [0])
    bf_xz = min([int(r["boundary_faces"]) for r in halo_rows
                 if r["periodic"] == "xz" and not int(r["refused"])] or [0])
    revbad = sum(int(r["reverse_mismatch"]) for r in halo_rows)
    outside = sum(int(r["outside_writes"]) for r in halo_rows)
    tiles = [
        (f"{tot_wrap}", "ghosts given an owner by the wrap that had none before, "
                        "all bitwise exact", GREEN),
        (f"{copies}", "of a 1-rank fully periodic plan's 26 blocks are local "
                      "copies, not messages", BLUE),
        (f"{bf_all} / {bf_xz}", "physical-boundary faces: fully periodic / "
                                "periodic in x,z with y walls", AMBER),
        (f"{revbad + outside}", "reverse-exchange mismatches plus writes to "
                                "unowned cells, over every row", GREEN if
         revbad + outside == 0 else RED),
    ]
    tw = (x1 - x0) / len(tiles)
    for i, (value, label, col) in enumerate(tiles):
        cx = x0 + tw * i + 14
        p.append(txt(cx, y0 + 32, value, size=20, color=col, weight="bold"))
        words, lines, cur = label.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 34:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        for j, ln in enumerate(lines[:3]):
            p.append(txt(cx, y0 + 50 + j * 11, ln, size=8, color="#64748b"))
        if i:
            p.append(f'<line x1="{x0+tw*i:.1f}" y1="{y0+8}" x2="{x0+tw*i:.1f}" '
                     f'y2="{y1-8}" stroke="{GRID}"/>')
    p.append(txt(x1 + 12, y0 + 20, f"halo rows: {len(halo_rows)}", size=10,
                 color="#64748b"))
    p.append(txt(x1 + 12, y0 + 36, f"relax rows: {len(relax_rows)}", size=10,
                 color="#64748b"))
    if control:
        p.append(txt(x1 + 12, y0 + 52, "wrap off => different answer", size=9,
                     color=AMBER))
    p.append(footer(H,
                    "a periodic ghost's own centroid is its image's position, "
                    "one period from its owner's — that is reported as a "
                    "measurement, not gated to zero"))
    write_svg(PLOT_PATH, p)


def main():
    exe = build()
    failures, notes = [], []
    halo_rows = run_halo_gate(exe, failures, notes)
    relax_rows = run_invariance_gate(exe, failures, notes)
    control = run_control_gate(exe, relax_rows, failures, notes)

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
    records = {
        "halo": {"bench": BENCH, "gate": "halo", "rungs": len(LADDER),
                 "rows": halo_rows},
        "relax": {"bench": BENCH, "gate": "relax", "rungs": len(LADDER),
                  "rows": relax_rows},
        "control": {"bench": BENCH, "gate": "control", "rungs": len(LADDER),
                    "rows": [control] if control else []},
    }
    failures += benchcompare.compare_and_report(
        records, RESULTS_DIR, target_keys=TARGET_KEYS, repo_root=REPO_ROOT,
        arch_dir=ARCH_DIR, crosscheck=CROSSCHECK, set_target=BENCH,
        transform=benchcompare.numify,
    )

    write_plot(halo_rows, relax_rows, control, bool(failures))

    print()
    for n in notes:
        print(n)
        print()
    if failures:
        print(f"CHECKS FAILED ({len(failures)}):")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print(
        f"CHECKS PASSED: {len(halo_rows)} halo rows bitwise exact, "
        f"{len(relax_rows)} relaxation runs partition-invariant, controls hold."
    )


if __name__ == "__main__":
    main()
