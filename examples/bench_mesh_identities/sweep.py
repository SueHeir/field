#!/usr/bin/env python3
"""Gate FIELD's exact mesh-metric identities and regenerate the committed plot.

Identity checks only: no convergence ladder, no manufactured solution. Every
number is a residual in an identity that holds in closed form, so every band
below is a fixed constant and not one fitted to the output.

Three bands, pre-registered (see README.md for the derivations):

  EXACT     a count, or a residual that must vanish bit for bit. 0, no slack.
  ROUNDOFF  1e-14 on a residual normalised by the quantity whose floating-point
            cancellation produces the identity -- the cell volume for a volume,
            the face area for an area, the *domain* diagonal for a coordinate.
            ~45 ulp, so it absorbs an ulp-level difference between two hosts
            (and between two MPI ranks) and nothing larger.
  DEFECT    1e-9 on a residual normalised by the *cell* scale -- the magnitude a
            flux actually feels. Any real metric defect is O(1) here (the one
            this gate finds is 0.25), so this band is five orders of magnitude
            from any defect and three above the worst round-off ever measured.

Every row is now gated against one of those three bands. Five of them were
**pinned expected failures** until `field_amr`'s two face-geometry defects were
fixed (a coarse/fine centroid placed at the midpoint of the two cell *centres*,
and a same-level coarse interface emitted four times); the pin machinery below
is kept, with an empty table, because pinning a measured substrate defect to its
derived magnitude is part of this bench's method and the next one should not have
to rebuild it. See README.md, "The two defects this found".

No third-party Python (no numpy, no matplotlib): the plot is hand-built SVG so
it regenerates byte-identically on every host.
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))
import benchcompare  # noqa: E402

PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")
PLOT_PATH = os.path.join(PLOTS_DIR, "mesh_identities.svg")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
# A second architecture's copy of the same six cases, compared field by field
# and *reported* -- never gated. results/ is x86-64 Linux (the CI platform), so
# the second architecture is aarch64 Darwin. See `.github/scripts/benchcompare.py`.
ARCH_DIR = os.path.join(SCRIPT_DIR, "results_arm64")
# The stamped recorded-baseline comparison, rewritten on every run and citable
# only by the run that wrote it.
# Deliberately NOT inside results/: that directory is loaded wholesale as the
# record set, so a comparison record living in it would be read back as a
# seventh case and refuse the comparison it exists to describe.
CROSSCHECK = os.path.join(SCRIPT_DIR, "crosscheck.json")
# What a record pair must agree on before its numbers are worth diffing: a
# 4-rank record against a 1-rank one produces a number that means nothing.
TARGET_KEYS = ("case", "mode", "ranks", "decomp")

# --------------------------------------------------------------------------
# Bands
# --------------------------------------------------------------------------

EXACT = 0.0
ROUNDOFF = 1.0e-14
DEFECT = 1.0e-9
# Relative tolerance on a pinned value. The binary prints residuals to 12
# decimal places, so 1e-11 relative is tight against an exactly derived number
# and still immune to the last printed digit.
PIN_TOL = 1.0e-11

# Residuals gated at ROUNDOFF: each is normalised by the quantity whose
# cancellation produces it, so the band is a pure floating-point noise floor.
ROUNDOFF_KEYS = [
    "i1_closure",
    "i2_cond",
    "i3_vol",
    "i3_cellcent",
    "i3_area_local",
    "i3_area_ghost",
    "i3_cent_local",
    "i3_cent_ghost",
    "i3_spacing",
    "i4cf_telescope",
    "g_cent",
    "i5_vol",
    "i5_cellcent",
    "i5_normal",
    "i5_facecent",
]

# Residuals gated at DEFECT: normalised by the cell scale, so a genuine defect
# is O(1) and this band cannot be reached by round-off.
DEFECT_KEYS = ["i2_rel", "i3_cent_flat", "i3_cent_jump", "i3_lattice"]

# Counts and bitwise residuals that must be exactly zero.
EXACT_KEYS = [
    "cells_faceless",
    "cells_no_box",
    "i3_missing_sides",
    "i3_offaxis",
    "i3_cells_unmatched",
    "i3_boxes_unclaimed",
    "i3_ghostflag_bad",
    "i3_level_bad",
    "i4_reversed",
    "i4_pair_antisym",
    "i4_nonlocal_owners",
    "i4_orientation",
    "i4cf_antisym",
    "i4cf_reflux_missing",
    "i4cf_reflux_extra",
    "i4cf_reflux_level",
    "i5_cellcount",
    "i5_facecount",
    "i5_owned_differ",
    "i5_face_topology",
    "g_not_two",
    "g_same_rank",
    "g_nokey",
    "g_sign_bad",
    "g_area_bad",
]

# Expected failures, keyed by (family, metric). Each is either
#
#   ("pin", v)    the defect must be *exactly* its derived magnitude v, so the
#                 gate goes red if it grows AND red if it is fixed; or
#   ("floor", v)  the defect must still be present (residual >= v) but its
#                 magnitude is not a single derived number, so only its presence
#                 is gated.
#
# **Empty, deliberately.** This table carried five rows, all of them the two
# `field_amr::ForestMesh` face-geometry defects this bench localised:
#
#   i2_rel        0.25      a jump face's centroid sat 3*h_f/4 from the fine
#                           leaf's centre along the normal instead of h_f/2, so
#                           a fine leaf with 3 jump faces recovered 5V/4.
#   i3_cent_jump  0.25      the same deviation against the cell diagonal.
#   i3_cent_local 1/48      the same deviation against the domain diagonal.
#   i4_bytedups   2217      every same-level coarse interface emitted as its 4
#                           byte-identical fine sub-slots.
#   i2_cond       >= 1e-6   i2_rel through the condition-aware normalisation,
#                           which is origin-dependent and so could not be pinned
#                           to one number -- only its presence was gated.
#
# All five were fixed in `crates/field_amr/src/lib.rs` (the face between two
# leaves is the shared side of the *finer* of them), so all five are now gated
# against the same plain bands as every other row: i2_rel and i3_cent_jump at
# DEFECT, i2_cond and i3_cent_local at ROUNDOFF, i4_bytedups at exactly 0. A
# regression to the old geometry is O(1) in those bands and 2217 in that count,
# so the gate goes red on it rather than expecting it.
#
# The forest's *structural* counts moved with the fix and are re-derived in
# `expected_structure` below; they are the other half of the regression gate.
PINS = {}


def check_pin(where, key, got, pin, failures):
    """Gate one expected-failure row. Returns nothing; appends on violation."""
    kind, want = pin
    if kind == "pin":
        if abs(got - want) > PIN_TOL * max(1.0, abs(want)):
            failures.append(
                f"{where}: PINNED FAILURE {key} = {got:.12e} moved off its derived "
                f"value {want:.12e} -- if the substrate was fixed, promote this "
                f"row to the plain band"
            )
    elif got < want:
        failures.append(
            f"{where}: EXPECTED FAILURE {key} = {got:.12e} fell below its floor "
            f"{want:.12e} -- if the substrate was fixed, promote this row to the "
            f"plain band"
        )


# Structural counts the specification fixes exactly.
#
# The two structured families are 16**3 interior cells with `ng = 2`; the forest
# is a 6**3 coarse base grid with three cells split 2x2x2. Both face counts are
# derived, not measured -- see README.md, "Structural counts".
#
# `UniformMesh::for_each_face` emits, per interior cell, its three positive-axis
# faces, plus its low-side face when the cell sits on the *rank's* low edge. So a
# decomposed run legitimately emits more records than a serial one: one extra
# low-side plane per internal process-grid plane. Totalling over the ranks,
#
#     faces = 3 * prod(n) + sum_a np[a] * prod(n) / n[a]
#
# which is 13056 serial, 13312 on [2,1,1], 13568 on [2,2,1] or [1,2,2] and 13824
# on [4,1,1]. Gating that formula (rather than skipping the count under MPI) is
# what shows no subdomain-boundary face is dropped or double-emitted.
N_STRUCTURED = [16, 16, 16]


def expected_structure(family, d):
    """The counts the specification fixes for one IDENT row, or {} if none."""
    if family in ("uniform", "stretched"):
        n = N_STRUCTURED
        cells = n[0] * n[1] * n[2]
        np_ = [int(x) for x in str(d.get("decomp", "1,1,1")).split(",")]
        faces = 3 * cells + sum(np_[a] * cells // n[a] for a in range(3))
        # Physical-boundary faces are a property of the domain, not of the
        # process grid: the six global faces, and nothing a decomposition adds.
        boundary = 2 * sum(cells // n[a] for a in range(3))
        return {
            "cells_owned": cells,
            "faces": faces,
            "faces_boundary": boundary,
            # One face record per cell pair: a structured grid must never split
            # a face into sub-faces, and this is the figure that says so.
            "i4_pair_mult": 1,
        }
    if family == "forest":
        # One record per face. 739 same-level coarse interfaces (1344 adjacent
        # coarse pairs in the 8**3 ghost-inclusive base grid - 588 ghost/ghost -
        # 17 touching a refined cell), 16 coarse/fine interfaces x 4 fine
        # sub-faces, one fine/fine interface between the two adjacent refined
        # cells x 4, and 12 sibling interfaces inside each of the three refined
        # cells: 739 + 64 + 4 + 36 = 843.
        #
        # Before the `for_each_face` fix every same-level coarse interface was
        # emitted as its 4 fine sub-slots, which made these 2956 + 104 = 3060
        # records and 4 x 216 = 864 boundary records. Gating the corrected counts
        # is what makes the duplicate-emission regression visible as more than a
        # `i4_bytedups` number.
        return {
            "cells_owned": 237,
            "faces": 843,
            "faces_boundary": 216,
            "i3_jump_sides": 80,
            "i4cf_jump_faces": 64,
            "i4cf_jump_sides": 16,
            "i4cf_reflux_faces": 64,
            "i4cf_subfaces_modal": 4,
            # One record per cell pair, as on the structured families. A 2:1
            # interface is four *distinct* faces, one per fine leaf, so even an
            # AMR mesh that splits a coarse side has per-pair multiplicity 1.
            "i4_pair_mult": 1,
        }
    return {}


# (mode, ranks, forced decomposition) -- the serial run, the single-rank MPI
# control (which must find zero cross-rank faces), and three 4-rank process
# grids including two pencils, so the cross-rank antisymmetry is exercised on a
# split in each direction.
CASES = [
    ("serial", 1, None),
    ("mpi", 1, None),
    ("mpi", 2, None),
    ("mpi", 4, None),
    ("mpi", 4, "1,2,2"),
    ("mpi", 4, "4,1,1"),
]

IDENT_RE = re.compile(r"^IDENT (.*)$", re.M)
XFORM_RE = re.compile(r"^XFORM (.*)$", re.M)
HOST_RE = re.compile(r"^HOST (.*)$", re.M)


def kv(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def sh(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO_ROOT, check=True, **kwargs)


def build():
    sh(["cargo", "build", "--release", "-q", "-p", "bench_mesh_identities"])
    exe = os.path.join(REPO_ROOT, "target", "release", "bench_mesh_identities")
    if not os.path.exists(exe):
        print(f"CHECKS FAILED: binary not found at {exe}")
        sys.exit(2)
    return exe


def run_case(exe, mode, ranks, decomp):
    """Run one case, returning (stdout, label). Serial runs the binary directly;
    the MPI cases go through mpirun, retrying with whichever oversubscribe
    spelling this OpenMPI generation wants."""
    argv = [exe, mode] + ([decomp] if decomp else [])
    if mode == "serial":
        proc = subprocess.run(
            argv, cwd=REPO_ROOT, check=False, capture_output=True, text=True
        )
        print("+", " ".join(argv), flush=True)
    else:
        if shutil.which("mpirun") is None:
            print("CHECKS FAILED: mpirun not on PATH")
            sys.exit(2)
        last = None
        for extra in ([], ["--oversubscribe"], ["--map-by", ":OVERSUBSCRIBE"]):
            cmd = ["mpirun"] + extra + ["-np", str(ranks)] + argv
            print("+", " ".join(cmd), flush=True)
            last = subprocess.run(
                cmd, cwd=REPO_ROOT, check=False, capture_output=True, text=True
            )
            combined = last.stdout + last.stderr
            if last.returncode != 0 and "not enough slots" in combined:
                continue
            break
        proc = last
    for line in proc.stderr.splitlines():
        # The MPI launcher is chatty about TCP interfaces on this box; never
        # hide a real diagnostic, but keep that noise out of the transcript.
        if "btl_tcp" in line or "Unable to find reachable pairing" in line:
            continue
        print(line, file=sys.stderr)
    if proc.returncode != 0:
        print(proc.stdout, end="")
        print(f"CHECKS FAILED: {mode} ranks={ranks} exited {proc.returncode}")
        sys.exit(1)
    label = f"{mode}-r{ranks}" + (f"-{decomp.replace(',', '')}" if decomp else "")
    return proc.stdout, label


def check_row(kind, family, variant, label, d, failures, pins_seen):
    """Gate one IDENT or XFORM row. Appends a human-readable string per failure."""
    where = f"{label} {family}/{variant}"
    for key in EXACT_KEYS:
        if key in d and d[key] != EXACT:
            failures.append(f"{where}: {key} = {d[key]:g}, must be exactly 0")
    for key in ROUNDOFF_KEYS:
        if key not in d:
            continue
        pin = PINS.get((family, key))
        if pin is not None:
            pins_seen.add((family, key))
            check_pin(where, key, d[key], pin, failures)
            continue
        if d[key] > ROUNDOFF:
            failures.append(f"{where}: {key} = {d[key]:.6e} > {ROUNDOFF:g}")
    for key in DEFECT_KEYS:
        if key not in d:
            continue
        pin = PINS.get((family, key))
        if pin is not None:
            pins_seen.add((family, key))
            check_pin(where, key, d[key], pin, failures)
            continue
        if d[key] > DEFECT:
            failures.append(f"{where}: {key} = {d[key]:.6e} > {DEFECT:g}")
    if kind == "IDENT":
        for key, want in expected_structure(family, d).items():
            if key in d and d[key] != float(want):
                failures.append(
                    f"{where}: {key} = {d[key]:g}, specification fixes it at {want:g}"
                )
            elif key not in d:
                failures.append(f"{where}: {key} missing from the row")
        # `for_each_face` is documented to visit every face exactly once, so
        # this must be exactly 0 on every family. It is left pin-aware so a
        # future measured duplicate-emission defect can be recorded rather than
        # silently widening the check.
        if "i4_bytedups" in d:
            pin = PINS.get((family, "i4_bytedups"))
            if pin is None:
                if d["i4_bytedups"] != 0.0:
                    failures.append(
                        f"{where}: i4_bytedups = {d['i4_bytedups']:g}, must be 0 -- "
                        f"`for_each_face` is documented to visit every face once"
                    )
            else:
                pins_seen.add((family, "i4_bytedups"))
                check_pin(where, "i4_bytedups", d["i4_bytedups"], pin, failures)
        # Cross-rank faces: every one of them must be seen by both of its ranks.
        if "g_records" in d and d["g_records"] != d.get("g_expected"):
            failures.append(
                f"{where}: g_records = {d['g_records']:g} but the process grid "
                f"predicts {d.get('g_expected')}"
            )
        if "g_pairs" in d and d["g_records"] != 2.0 * d["g_pairs"]:
            failures.append(
                f"{where}: {d['g_records']:g} cross-rank records do not pair up "
                f"into {d['g_pairs']:g} faces"
            )


def main():
    exe = build()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    failures = []
    pins_seen = set()
    all_rows = []
    hosts = set()
    records = {}

    for mode, ranks, decomp in CASES:
        out, label = run_case(exe, mode, ranks, decomp)
        print(out, end="")
        case_host = "unrecorded"
        for m in HOST_RE.finditer(out):
            h = kv(m.group(1))
            case_host = f"{h.get('host', '?')}/{h.get('arch', '?')}"
            hosts.add(case_host)
        rows = []
        for kind, regex in (("IDENT", IDENT_RE), ("XFORM", XFORM_RE)):
            for m in regex.finditer(out):
                d = kv(m.group(1))
                family = d.get("family", "?")
                variant = d.get("variant", "?")
                rows.append(
                    {"kind": kind, "case": label, "family": family,
                     "variant": variant, **d}
                )
                check_row(kind, family, variant, label, d, failures, pins_seen)
        if not rows:
            failures.append(f"{label}: produced no IDENT/XFORM rows at all")
        all_rows.extend(rows)
        records[label] = {"case": label, "mode": mode, "ranks": ranks,
                          "decomp": decomp, "host": case_host, "rows": rows}
        with open(os.path.join(RESULTS_DIR, f"{label}.json"), "w") as f:
            # The host goes in the JSON on purpose -- a residual has to say
            # which architecture produced it -- which is also why it is *not* in
            # the SVG: the figure must regenerate byte-identically anywhere.
            json.dump(
                {"case": label, "mode": mode, "ranks": ranks,
                 "decomp": decomp, "host": case_host, "rows": rows},
                f, indent=1, sort_keys=True,
            )
            f.write("\n")

    # Every pre-registered pin must actually have been exercised: a pin that is
    # never reached is a gate that silently stopped gating.
    for key in PINS:
        if key not in pins_seen:
            failures.append(f"pinned row {key} was never produced by any case")

    # The forest family only runs serially (`ForestMesh` is single-rank by
    # construction: its halo plan is empty). Assert that rather than let a
    # missing arm look like a pass.
    fams = {(r["case"], r["family"]) for r in all_rows}
    if ("serial-r1", "forest") not in fams:
        failures.append("the forest family did not run in the serial case")
    if any(f == "forest" and c != "serial-r1" for c, f in fams):
        failures.append("the forest family ran under MPI, which it cannot support")
    multi = {c for c, f in fams if c.startswith("mpi-r4")}
    if len(multi) < 3:
        failures.append(f"expected three 4-rank process grids, got {sorted(multi)}")

    # ── record comparators (.github/scripts/benchcompare.py) ──────────────────────────
    # `results/*.json` is both this run's output and the committed record every
    # claim in README.md rests on, so the committed copy *is* the recorded
    # baseline: a re-run that moves a digit must say which one, and must not be
    # able to pass by dropping a case. `write=False` because the loop above
    # already wrote these files in this bench's own committed schema, byte for
    # byte, and adopting the shared module must not rewrite them. `numify`
    # because the rows are parsed from the binary's `k=v` stdout, so every
    # field arrives as a string and only the numeric path can tell a last-bit
    # difference from a real one.
    #
    # A *refusal* joins `failures`: a comparison that could not be performed
    # must never be quieter than one that ran and passed.
    failures += benchcompare.compare_and_report(
        records, RESULTS_DIR, target_keys=TARGET_KEYS, repo_root=REPO_ROOT,
        arch_dir=ARCH_DIR, crosscheck=CROSSCHECK, set_target="bench_mesh_identities",
        write=False, transform=benchcompare.numify,
    )

    write_plot(all_rows, bool(failures))

    print()
    print(f"hosts: {', '.join(sorted(hosts))}")
    print(summary_table(all_rows))
    if failures:
        print()
        for f in failures:
            print("FAIL:", f)
        print(f"CHECKS FAILED: {len(failures)} gate violation(s)")
        sys.exit(1)
    pin_note = (
        f"{len(PINS)} pinned substrate defect rows held at their derived values"
        if PINS
        else "no pinned expected failures: every row is gated against a plain band"
    )
    print(
        "ALL CHECKS PASSED: "
        f"{len(all_rows)} rows over {len(CASES)} cases; "
        f"round-off band {ROUNDOFF:g}, defect band {DEFECT:g}; {pin_note}"
    )
    return 0


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def worst(rows, keys):
    v = 0.0
    for r in rows:
        for k in keys:
            if k in r and isinstance(r[k], float):
                v = max(v, r[k])
    return v


def summary_table(rows):
    fams = []
    for r in rows:
        if r["family"] not in fams:
            fams.append(r["family"])
    lines = [
        "| family | case | round-off worst (band 1e-14) | defect worst (band 1e-9) | exact-zero counts |",
        "|---|---|---:|---:|---|",
    ]
    for fam in fams:
        cases = []
        for r in rows:
            if r["family"] == fam and r["case"] not in cases:
                cases.append(r["case"])
        for case in cases:
            sub = [r for r in rows if r["family"] == fam and r["case"] == case]
            ro_keys = [k for k in ROUNDOFF_KEYS if (fam, k) not in PINS]
            df_keys = [k for k in DEFECT_KEYS if (fam, k) not in PINS]
            bad = sum(
                1
                for r in sub
                for k in EXACT_KEYS
                if isinstance(r.get(k), float) and r[k] != 0.0
            )
            lines.append(
                f"| {fam} | {case} | {worst(sub, ro_keys):.3e} | "
                f"{worst(sub, df_keys):.3e} | {'all 0' if bad == 0 else f'{bad} NON-ZERO'} |"
            )
    for (fam, key), (kind, want) in sorted(PINS.items()):
        got = [r[key] for r in rows if r["family"] == fam and key in r]
        if kind == "pin":
            ok = bool(got) and all(
                abs(g - want) <= PIN_TOL * max(1.0, abs(want)) for g in got
            )
            label, verdict = f"derived {want:.6e}", "held" if ok else "MOVED"
        else:
            ok = bool(got) and all(g >= want for g in got)
            label = f"present, >= {want:.0e}"
            verdict = "present" if ok else "GONE (promote the row)"
        span = (
            f"{min(got):.6e} .. {max(got):.6e}"
            if got and min(got) != max(got)
            else (f"{max(got):.6e}" if got else "nan")
        )
        lines.append(f"| {fam} | EXPECTED-FAIL {key} | {label} | {span} | {verdict} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Plot (hand-built SVG, byte-reproducible)
# --------------------------------------------------------------------------

INK = "#14181f"
MUTED = "#6b7482"
GRID = "#d8dde4"
OK = "#1f7a5a"
BAD = "#b3331f"
PIN = "#9a6b12"


def esc(s):
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def txt(x, y, s, size=11, color=INK, anchor="start", weight="normal"):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="{size}" fill="{color}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{esc(s)}</text>'
    )


def write_plot(rows, failed):
    """One log-axis strip per (family, case): the worst round-off residual, the
    worst cell-scale residual, and the two bands. A pinned substrate defect, if
    `PINS` carries any, is drawn in its own colour so the figure never implies an
    arm is clean when it is not.
    """
    lo, hi = 1e-18, 1e0
    W, H = 980, 70
    left, right = 230, 40
    plot_w = W - left - right

    def px(v):
        v = max(v, lo)
        f = (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        return left + f * plot_w

    entries = []
    seen = []
    for r in rows:
        key = (r["family"], r["case"])
        if key not in seen:
            seen.append(key)
    for fam, case in seen:
        sub = [r for r in rows if r["family"] == fam and r["case"] == case]
        ro_keys = [k for k in ROUNDOFF_KEYS if (fam, k) not in PINS]
        df_keys = [k for k in DEFECT_KEYS if (fam, k) not in PINS]
        # Counts are not plottable on a residual axis.
        pin_keys = [k for (f, k) in PINS if f == fam and k != "i4_bytedups"]
        entries.append(
            (fam, case, worst(sub, ro_keys), worst(sub, df_keys), worst(sub, pin_keys))
        )

    H = 150 + 22 * len(entries)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        txt(20, 30, "FIELD mesh-metric identities - exact checks only, no convergence ladder",
            size=15, weight="bold"),
        txt(20, 50,
            "worst residual per mesh family and run; bands are fixed constants, "
            "not fitted to the output", size=11, color=MUTED),
        txt(20, 66,
            "the host is deliberately NOT in this figure: it is printed to the "
            "console and stored in results/*.json, so the SVG stays "
            "byte-identical on every host", size=10, color=MUTED),
    ]

    y0 = 92
    for e in range(-18, 1, 3):
        x = px(10.0 ** e)
        out.append(
            f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" '
            f'y2="{y0 + 22 * len(entries) + 8:.1f}" stroke="{GRID}" stroke-width="1"/>'
        )
        out.append(txt(x, y0 - 6, f"1e{e}", size=9, color=MUTED, anchor="middle"))

    for name, val, col in (("round-off band 1e-14", ROUNDOFF, MUTED),
                           ("defect band 1e-9", DEFECT, PIN)):
        x = px(val)
        out.append(
            f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" '
            f'y2="{y0 + 22 * len(entries) + 8:.1f}" stroke="{col}" '
            f'stroke-width="1.5" stroke-dasharray="4 3"/>'
        )

    y = y0 + 16
    for fam, case, ro, df, pin in entries:
        out.append(txt(20, y + 4, f"{fam}  /  {case}", size=11))
        for val, col, r in ((ro, OK if ro <= ROUNDOFF else BAD, 4.0),
                            (df, OK if df <= DEFECT else BAD, 3.0)):
            if val > 0.0:
                out.append(
                    f'<circle cx="{px(val):.1f}" cy="{y:.1f}" r="{r}" fill="{col}"/>'
                )
            else:
                out.append(
                    f'<rect x="{px(lo) - 3:.1f}" y="{y - 3:.1f}" width="6" height="6" '
                    f'fill="{col}"/>'
                )
        if pin > 0.0:
            out.append(
                f'<path d="M {px(pin):.1f} {y - 5:.1f} L {px(pin) + 5:.1f} {y:.1f} '
                f'L {px(pin):.1f} {y + 5:.1f} L {px(pin) - 5:.1f} {y:.1f} Z" '
                f'fill="{PIN}"/>'
            )
        y += 22

    y += 10
    out.append(txt(20, y, "square at the left edge = exactly 0", size=10, color=MUTED))
    if any(e[4] > 0.0 for e in entries):
        out.append(
            txt(250, y, "diamond = pinned substrate defect (recorded, not fixed here)",
                size=10, color=PIN)
        )
    out.append(
        txt(20, y + 15,
            "GATE: " + ("FAILED" if failed else "PASSED"),
            size=11, weight="bold", color=BAD if failed else OK)
    )
    out.append("</svg>")
    with open(PLOT_PATH, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    sys.exit(main())
