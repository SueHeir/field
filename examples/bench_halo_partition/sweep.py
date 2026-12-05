#!/usr/bin/env python3
"""Run FIELD's MPI-correctness ladder and regenerate the committed plot.

Three gates, each with its own pass band (see README.md):

  halo    every face ghost that has an owner is *bitwise* equal to the owner's
          value, nothing outside the halo plan is written, reverse exchange
          accumulates exactly, and a single-rank run has an empty plan.
  advect  the gathered interior field after N advection steps is bitwise
          identical to the single-rank run at every rank count and every
          decomposition in the ladder.
  amr     prolongation/restriction conserve the cell integral and are adjoint to
          round-off across a real refinement jump.

Two outcomes are *recorded, not gated*: `UniformMesh`'s halo fills no
edge/corner (diagonal) ghost, and `MeshHierarchy::restrict` is not conservative
on a stretched grid. Both are printed loudly, and the script says so if either
ever changes — it does not fail on an improvement.

No third-party Python is used (no numpy, no matplotlib): the plot is written as
hand-built SVG so it regenerates byte-identically.
"""

import math
import os
import re
import shutil
import struct
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")
PLOT_PATH = os.path.join(PLOTS_DIR, "halo_partition.svg")
CONFIG = os.path.join(SCRIPT_DIR, "config.toml")
OUT_DIR = os.path.join(SCRIPT_DIR, "out")

# (ranks, forced decomposition or None, label)
#
# 1 is the serial negative control. 3 and 6 give odd process grids ([3,1,1] and
# [3,2,1]); 2, 4, 8 the powers of two. The forced entries reach decompositions
# `factor_decomposition` never picks on this 26x15x9 grid: the y and z pencils,
# the all-three-axes-split [2,2,2] (the only shape that creates corner ghosts),
# and [8,1,1], whose thinnest rank owns exactly 3 cells so ng=3 is the widest
# ghost band a UniformMesh plan can carry there.
LADDER = [
    (1, None, "1 auto"),
    (2, None, "2 auto"),
    (3, None, "3 auto"),
    (4, None, "4 auto"),
    (6, None, "6 auto"),
    (8, None, "8 auto"),
    (4, (1, 4, 1), "4 y-pencil"),
    (4, (1, 1, 4), "4 z-pencil"),
    (6, (1, 3, 2), "6 yz"),
    (8, (2, 2, 2), "8 cube"),
    (8, (8, 1, 1), "8 x-pencil"),
]

HALO_RE = re.compile(r"^HALO (.*)$", re.M)
ADVECT_RE = re.compile(r"^ADVECT (.*)$", re.M)
AMR_RE = re.compile(r"^AMR (.*)$", re.M)
PARITY_RE = re.compile(r"^PARITY (.*)$", re.M)

# Bands. Nothing here is fitted to the output: 0.0 is exact bitwise equality and
# 1e-13 is a fixed round-off allowance on a relative floating-point identity.
EXACT = 0.0
ROUNDOFF = 1.0e-13


def kv(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def sh(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO_ROOT, check=True, **kwargs)


def build():
    sh(["cargo", "build", "--release", "-q", "-p", "bench_halo_partition"])
    exe = os.path.join(REPO_ROOT, "target", "release", "bench_halo_partition")
    if not os.path.exists(exe):
        print(f"CHECKS FAILED: binary not found at {exe}")
        sys.exit(2)
    return exe


def mpirun(nranks, argv):
    """Run under mpirun, retrying with the oversubscribe spelling each OpenMPI
    generation wants if the launcher complains about slots."""
    if shutil.which("mpirun") is None:
        print("CHECKS FAILED: mpirun not on PATH")
        sys.exit(2)
    attempts = [[], ["--oversubscribe"], ["--map-by", ":OVERSUBSCRIBE"]]
    last = None
    for extra in attempts:
        cmd = ["mpirun"] + extra + ["-np", str(nranks)] + argv
        print("+", " ".join(cmd), flush=True)
        proc = subprocess.run(
            cmd, cwd=REPO_ROOT, check=False, capture_output=True, text=True
        )
        last = proc
        combined = proc.stdout + proc.stderr
        if proc.returncode != 0 and (
            "not enough slots" in combined or "There are not enough slots" in combined
        ):
            continue
        break
    print(last.stdout, end="")
    if last.stderr:
        # The MPI launcher is chatty about TCP interfaces on this box; keep the
        # noise out of the transcript but never hide a real diagnostic.
        for line in last.stderr.splitlines():
            if "btl_tcp" in line or "Unable to find reachable pairing" in line:
                continue
            print(line, file=sys.stderr)
    return last


def run_amr(exe):
    proc = subprocess.run(
        [exe, "amr", CONFIG], cwd=REPO_ROOT, check=False, capture_output=True, text=True
    )
    print(proc.stdout, end="")
    if proc.returncode != 0:
        print("CHECKS FAILED: amr mode exited non-zero")
        sys.exit(1)
    return [kv(m) for m in AMR_RE.findall(proc.stdout)]


def main():
    exe = build()
    os.makedirs(OUT_DIR, exist_ok=True)
    failures = []
    notes = []

    # ── gate 1: the GRASS plugin path agrees with direct construction ──
    parity = []
    for nranks in (2, 3, 4, 8):
        proc = mpirun(nranks, [exe, "parity", CONFIG])
        rows = [kv(m) for m in PARITY_RE.findall(proc.stdout)]
        if proc.returncode != 0 or not rows:
            failures.append(f"parity at {nranks} ranks: no PARITY line or non-zero exit")
            continue
        parity.append((nranks, rows[0]))
        if rows[0]["status"] != "PASS":
            failures.append(f"parity at {nranks} ranks: {rows[0]['status']}")

    # ── gate 2: halo exactness, run over the ladder with uniform and with
    #           geometrically stretched y cell edges ──
    halo_rows = []
    for stretch in (False, True):
        for nranks, decomp, label in LADDER:
            full = label + (" stretched" if stretch else "")
            argv = [exe, "halo", CONFIG]
            if decomp:
                argv += ["--decomp", ",".join(str(d) for d in decomp)]
            if stretch:
                argv += ["--stretch-y"]
            proc = mpirun(nranks, argv)
            rows = [kv(m) for m in HALO_RE.findall(proc.stdout)]
            if proc.returncode != 0 or not rows:
                failures.append(f"halo {full}: non-zero exit or no HALO line")
                continue
            for r in rows:
                r["label"] = full
                halo_rows.append(r)
                if r["status"] != "PASS":
                    failures.append(f"halo {full} ng={r['ng']}: status={r['status']}")
                if float(r["forward_max_err"]) != EXACT:
                    failures.append(
                        f"halo {full} ng={r['ng']}: forward_max_err="
                        f"{r['forward_max_err']} is not bitwise zero"
                    )
                if float(r["spacing_max_dev"]) != EXACT:
                    failures.append(
                        f"halo {full} ng={r['ng']}: interior spacing deviates from the "
                        f"global edge array by {r['spacing_max_dev']}"
                    )

    diag_ghosts = sum(
        int(r["edge_ghosts"]) + int(r["corner_ghosts"]) for r in halo_rows
    )
    diag_filled = sum(
        int(r["edge_filled"]) + int(r["corner_filled"]) for r in halo_rows
    )
    diag_exact = sum(int(r["edge_exact"]) + int(r["corner_exact"]) for r in halo_rows)
    corner_probed = sum(int(r["corner_ghosts"]) for r in halo_rows)
    if diag_ghosts == 0:
        failures.append(
            "no edge or corner ghost was probed at all — the ladder no longer "
            "reaches a decomposition with diagonal neighbours, so the recorded "
            "limitation is untested"
        )
    if corner_probed == 0:
        failures.append(
            "no corner ghost was probed — the all-three-axes-split case is missing"
        )
    if diag_filled == 0:
        notes.append(
            f"RECORDED LIMITATION (not a gate): {diag_ghosts} edge/corner ghosts "
            "have an owner elsewhere in the domain and NONE was filled. "
            "UniformMesh's halo plan is face-only by design (see "
            "crates/field_core/src/halo.rs); a scheme reading a diagonal ghost "
            "is not safe under MPI on this substrate."
        )
    else:
        notes.append(
            f"RECORDED LIMITATION CHANGED: {diag_filled} of {diag_ghosts} "
            f"edge/corner ghosts were filled ({diag_exact} of them bitwise "
            "exact). The face-only halo limitation appears to have been lifted — "
            "update examples/VERIFICATION.md and this README."
        )

    geom_uniform = max(
        [float(r["ghost_geom_max_dev"]) for r in halo_rows if r["stretch_y"] == "false"]
        or [0.0]
    )
    geom_stretch = max(
        [float(r["ghost_geom_max_dev"]) for r in halo_rows if r["stretch_y"] == "true"]
        or [0.0]
    )
    notes.append(
        "RECORDED GEOMETRY DEVIATION (not a gate): a ghost cell's own "
        "FvMesh::cell_centroid differs from the value its owner computes for the "
        f"same global cell by up to {geom_uniform:.3e} with uniform cell edges and "
        f"{geom_stretch:.3e} with y stretched by {1.12}. UniformMesh extrapolates "
        "the ghost band's edges from the local spacing instead of slicing the "
        "global edge array, so ghost geometry is rank-dependent in the last bits "
        "(uniform) or materially (stretched). Every value this bench exchanges is "
        "bitwise exact because the oracle is a function of the global cell index; "
        "a solver that derives a quantity from a *ghost* centroid or spacing "
        "would not inherit that guarantee. Interior spacing is exact "
        "(spacing_max_dev == 0 everywhere), which is gated above."
    )

    # ── gate 3: partition invariance ──
    advect_rows = []
    ref_digest = None
    ref_path = None
    for nranks, decomp, label in LADDER:
        out = os.path.join(OUT_DIR, "advect_" + label.replace(" ", "_") + ".f64")
        argv = [exe, "advect", CONFIG, "--out", out]
        if decomp:
            argv += ["--decomp", ",".join(str(d) for d in decomp)]
        proc = mpirun(nranks, argv)
        rows = [kv(m) for m in ADVECT_RE.findall(proc.stdout)]
        if proc.returncode != 0 or not rows:
            failures.append(f"advect {label}: non-zero exit or no ADVECT line")
            continue
        r = rows[0]
        r["label"] = label
        if ref_digest is None:
            ref_digest, ref_path = r["digest"], out
            r["bitwise_identical"] = True
            r["max_abs_diff"] = 0.0
            r["ndiff"] = 0
        else:
            with open(ref_path, "rb") as f:
                a = f.read()
            with open(out, "rb") as f:
                b = f.read()
            same = a == b
            r["bitwise_identical"] = same and r["digest"] == ref_digest
            if len(a) != len(b):
                failures.append(f"advect {label}: gathered field has a different length")
                r["max_abs_diff"] = float("inf")
                r["ndiff"] = -1
            else:
                va = struct.unpack(f"<{len(a)//8}d", a)
                vb = struct.unpack(f"<{len(b)//8}d", b)
                diffs = [abs(x - y) for x, y in zip(va, vb)]
                r["max_abs_diff"] = max(diffs) if diffs else 0.0
                r["ndiff"] = sum(1 for d in diffs if d != 0.0)
            if not r["bitwise_identical"]:
                failures.append(
                    f"advect {label}: digest {r['digest']} != serial {ref_digest} "
                    f"({r['ndiff']} cells differ, max |delta| = {r['max_abs_diff']:.3e})"
                )
        advect_rows.append(r)

    # ── gate 4: AMR transfer ──
    amr_rows = run_amr(exe)
    for r in amr_rows:
        gated = not r["case"].startswith("hierarchy_stretch")
        for key in (
            "restrict_integral_rel",
            "prolong_integral_rel",
            "rpx_max_abs",
            "adjoint_rel",
        ):
            val = float(r[key])
            if gated and val > ROUNDOFF:
                failures.append(f"amr {r['case']}: {key} = {val:.3e} > {ROUNDOFF:.1e}")
    stretch = [r for r in amr_rows if r["case"].startswith("hierarchy_stretch")]
    if not stretch:
        failures.append("the stretched-grid hierarchy case did not run")
    else:
        st = stretch[0]
        if float(st["restrict_integral_rel"]) > ROUNDOFF:
            notes.append(
                "RECORDED DEFECT (not a gate): on a stretched grid "
                f"MeshHierarchy::restrict loses {float(st['restrict_integral_rel']):.3e} "
                "of the cell integral and is adjoint to prolongation only to "
                f"{float(st['adjoint_rel']):.3e}. crates/field_core/src/hierarchy.rs "
                "documents the operator as 'a volume-weighted mean; with equal child "
                "volumes it is the plain mean' but implements the plain mean "
                "unconditionally, so unequal children break both identities. "
                "field_amr::ForestMesh::restrict_to_base, which is genuinely "
                "volume-weighted, is exact on the same test."
            )
        else:
            notes.append(
                "RECORDED DEFECT CHANGED: the stretched-grid hierarchy now conserves "
                "the cell integral. MeshHierarchy::restrict appears to have been made "
                "volume-weighted — update examples/VERIFICATION.md and this README."
            )

    write_plot(halo_rows, advect_rows, amr_rows, parity, bool(failures))

    for n in notes:
        print()
        print(n)
    print()
    if failures:
        print(f"CHECKS FAILED: {len(failures)} gate(s) failed")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print(
        "ALL CHECKS PASSED: "
        f"{len(halo_rows)} halo cases bitwise exact, "
        f"{len(advect_rows)} decompositions bitwise identical to serial "
        f"(digest {ref_digest}), "
        f"{len(amr_rows)} AMR transfer cases, "
        f"{len(parity)} plugin-parity rank counts"
    )


# ───────────────────────── plotting (hand-built SVG) ─────────────────────────

INK = "#334155"
GRID = "#e2e8f0"
BLUE = "#2563eb"
GREEN = "#16a34a"
AMBER = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"


def esc(s):
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def txt(x, y, s, size=11, color=INK, anchor="start", weight="normal"):
    return (
        f'<text x="{x}" y="{y}" font-family="DejaVu Sans,Helvetica,Arial,sans-serif" '
        f'font-size="{size}" fill="{color}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{esc(s)}</text>'
    )


def write_plot(halo_rows, advect_rows, amr_rows, parity, failed):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    W, H = 1000, 760
    p = []
    p.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">'
    )
    p.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    p.append(
        txt(
            24,
            34,
            "FIELD bench_halo_partition — MPI correctness",
            size=19,
            weight="bold",
        )
    )
    status = "FAIL" if failed else "PASS"
    p.append(txt(W - 24, 34, status, size=19, color=RED if failed else GREEN,
                 anchor="end", weight="bold"))
    p.append(
        txt(
            24,
            54,
            "26x15x9 grid; every band is exact bitwise equality or a fixed 1e-13 "
            "round-off allowance, not a fitted tolerance",
            size=11,
            color="#64748b",
        )
    )

    # ── panel 1: partition invariance (bitwise identity to the serial run) ──
    x0, y0, x1, y1 = 60, 100, W - 230, 290
    p.append(txt(24, 86, "1 — partition invariance: gathered interior field vs the "
                         "single-rank run", size=13, weight="bold"))
    p.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
             f'fill="#f8fafc" stroke="{GRID}"/>')
    n = max(len(advect_rows), 1)
    step = (x1 - x0) / n
    for i, r in enumerate(advect_rows):
        cx = x0 + step * (i + 0.5)
        ok = r.get("bitwise_identical", False)
        col = GREEN if ok else RED
        # Exact identity has no magnitude to plot, so the marker is categorical:
        # a full-height bar means "bit-for-bit identical", a red stub means not.
        h = (y1 - y0 - 30) if ok else 12
        p.append(f'<rect x="{cx-step*0.3:.1f}" y="{y1-h:.1f}" width="{step*0.6:.1f}" '
                 f'height="{h:.1f}" fill="{col}" fill-opacity="0.85"/>')
        p.append(txt(cx, y1 + 16, r["label"], size=9, anchor="middle"))
        p.append(txt(cx, y1 + 28, f"{r['decomp']}", size=8, color="#64748b",
                     anchor="middle"))
        if not ok:
            p.append(txt(cx, y1 - h - 6, f"{r.get('ndiff','?')} cells",
                         size=8, color=RED, anchor="middle"))
    p.append(txt(x1 - 2, y0 - 6, "full bar = bit-for-bit identical to serial",
                 size=10, color=GREEN, anchor="end"))
    if advect_rows:
        # The digest value itself is machine-specific (libm and FMA differ between
        # x86-64 and aarch64), so it is deliberately NOT drawn: the figure has to
        # regenerate byte-identically on either host. The digest is in the
        # RESULT/ADVECT lines and in the README.
        p.append(txt(x1 + 12, y0 + 16, "compared as a digest of", size=10,
                     color="#64748b"))
        p.append(txt(x1 + 12, y0 + 30, "the raw IEEE-754 bytes", size=10,
                     color="#64748b"))
        p.append(txt(x1 + 12, y0 + 52,
                     f"{sum(1 for r in advect_rows if r.get('bitwise_identical'))}"
                     f" / {len(advect_rows)}", size=16, color=INK, weight="bold"))
        p.append(txt(x1 + 12, y0 + 68, "decompositions agree", size=10,
                     color="#64748b"))
        p.append(txt(x1 + 12, y0 + 86, f"steps = {advect_rows[0]['steps']}", size=10,
                     color="#64748b"))

    # ── panel 2: halo ghost coverage by class ──
    x0, y0, x1, y1 = 60, 372, W - 230, 540
    p.append(txt(24, 358, "2 — halo ghost coverage by class, summed over the whole "
                          "ladder (face / edge / corner)", size=13, weight="bold"))
    p.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
             f'fill="#f8fafc" stroke="{GRID}"/>')
    face_g = sum(int(r["face_ghosts"]) for r in halo_rows)
    face_e = sum(int(r["face_exact"]) for r in halo_rows)
    edge_g = sum(int(r["edge_ghosts"]) for r in halo_rows)
    edge_f = sum(int(r["edge_filled"]) for r in halo_rows)
    corner_g = sum(int(r["corner_ghosts"]) for r in halo_rows)
    corner_f = sum(int(r["corner_filled"]) for r in halo_rows)
    groups = [
        ("face ghosts", face_g, face_e, "bitwise exact", GREEN),
        ("edge ghosts", edge_g, edge_f, "filled", AMBER),
        ("corner ghosts", corner_g, corner_f, "filled", AMBER),
    ]
    top = max([g[1] for g in groups] + [1])
    gw = (x1 - x0) / 3
    for i, (name, total, got, what, col) in enumerate(groups):
        cx = x0 + gw * (i + 0.5)
        ht = (y1 - y0 - 34) * total / top
        hg = (y1 - y0 - 34) * got / top
        p.append(f'<rect x="{cx-52}" y="{y1-ht:.1f}" width="46" height="{ht:.1f}" '
                 f'fill="{BLUE}" fill-opacity="0.35"/>')
        p.append(f'<rect x="{cx+6}" y="{y1-hg:.1f}" width="46" height="{max(hg,1.5):.1f}" '
                 f'fill="{col}" fill-opacity="0.9"/>')
        p.append(txt(cx - 29, y1 - ht - 6, f"{total}", size=10, anchor="middle",
                     color=BLUE))
        p.append(txt(cx + 29, y1 - max(hg, 1.5) - 6, f"{got}", size=10,
                     anchor="middle", color=col))
        p.append(txt(cx, y1 + 16, name, size=10, anchor="middle"))
        p.append(txt(cx, y1 + 28, f"have an owner / {what}", size=8,
                     color="#64748b", anchor="middle"))
    p.append(txt(x1 + 12, y0 + 16, "face: PASS, gated", size=10, color=GREEN))
    p.append(txt(x1 + 12, y0 + 32, "edge+corner: 0 filled,", size=10, color=AMBER))
    p.append(txt(x1 + 12, y0 + 46, "recorded limitation", size=10, color=AMBER))
    p.append(txt(x1 + 12, y0 + 66, f"{len(halo_rows)} (ranks x ng) cases", size=10,
                 color="#64748b"))
    maxerr = max([float(r["forward_max_err"]) for r in halo_rows] or [0.0])
    p.append(txt(x1 + 12, y0 + 80, f"forward_max_err = {maxerr:.1e}", size=10,
                 color="#64748b"))
    geomdev = max([float(r["ghost_geom_max_dev"]) for r in halo_rows] or [0.0])
    p.append(txt(x1 + 12, y0 + 94, "ghost centroid dev", size=10, color="#64748b"))
    p.append(txt(x1 + 12, y0 + 108, f"= {geomdev:.1e} (recorded)", size=10,
                 color=AMBER))

    # ── panel 3: AMR transfer identities on a log scale ──
    x0, y0, x1, y1 = 60, 620, W - 230, 720
    p.append(txt(24, 606, "3 — AMR transfer identities (relative, log scale); the "
                          "dashed line is the 1e-13 round-off band",
                 size=13, weight="bold"))
    p.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
             f'fill="#f8fafc" stroke="{GRID}"/>')
    lo_e, hi_e = -17.0, -2.0

    def lx(v):
        v = max(v, 10.0 ** lo_e)
        f = (math.log10(v) - lo_e) / (hi_e - lo_e)
        return x0 + max(0.0, min(1.0, f)) * (x1 - x0)

    band = lx(ROUNDOFF)
    p.append(f'<line x1="{band:.1f}" y1="{y0}" x2="{band:.1f}" y2="{y1}" '
             f'stroke="{RED}" stroke-width="1.5" stroke-dasharray="5,4"/>')
    p.append(txt(band + 4, y0 + 12, "1e-13", size=9, color=RED))
    keys = [
        ("restrict_integral_rel", BLUE),
        ("prolong_integral_rel", GREEN),
        ("adjoint_rel", PURPLE),
        ("rpx_max_abs", AMBER),
    ]
    rowh = (y1 - y0) / max(len(amr_rows), 1)
    for i, r in enumerate(amr_rows):
        cy = y0 + rowh * (i + 0.5)
        p.append(txt(x0 - 6, cy + 4, r["case"], size=9, anchor="end"))
        for k, col in keys:
            v = float(r[k])
            cx = lx(v)
            bad = v > ROUNDOFF and not r["case"].startswith("hierarchy_stretch")
            p.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}" '
                     f'fill-opacity="{0.9 if not bad else 1.0}"/>')
            if v > ROUNDOFF:
                p.append(txt(cx + 7, cy + 4, f"{v:.1e}", size=8, color=col))
    for j, (k, col) in enumerate(keys):
        p.append(f'<circle cx="{x1+20}" cy="{y0+14+j*16}" r="4" fill="{col}"/>')
        p.append(txt(x1 + 30, y0 + 18 + j * 16, k, size=9, color="#64748b"))
    p.append(txt(24, H - 10,
                 "left of the dashed line = inside the round-off band; the "
                 "stretched-grid hierarchy row is a recorded defect, not a gate",
                 size=9, color="#64748b"))
    p.append("</svg>")
    with open(PLOT_PATH, "w") as f:
        f.write("\n".join(p) + "\n")
    print(f"wrote {os.path.relpath(PLOT_PATH, REPO_ROOT)}")


if __name__ == "__main__":
    main()
