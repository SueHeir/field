#!/usr/bin/env python3
"""Run FIELD's MPI-correctness ladder and regenerate the committed plot.

Six gates, each with its own pass band (see README.md):

  parity  the GRASS plugin path builds the same partition and the same halo
          index lists as a direct `from_config_decomposed` call.
  halo    every ghost the plan promises is *bitwise* equal to the owner's value,
          nothing outside the plan is written, reverse exchange accumulates
          exactly, and a single-rank run has an empty plan. Run at both halo
          topologies: `face_only` (faces exact, diagonals measured as never
          filled) and `full26` (faces *and* diagonals exact). Run at the fixed
          ng ladder *and* at the widest band each decomposition can carry (ng ==
          the thinnest interior extent on a split axis), one layer below the
          refusal.
  refuse  `UniformMesh::try_from_config_decomposed_with` refuses exactly those
          (process grid, rank, ng) combinations whose ghost band is wider than
          the rank's interior on a split axis — the configurations that used to
          send ghost cells as owned interior data, silently.
  advect  the gathered interior field after N steps is bitwise identical to the
          single-rank run at every rank count and decomposition in the ladder,
          for a face-only donor-cell stencil *and* for a 27-point stencil that
          reads all 26 neighbours on a corner-complete plan. The same 27-point
          case on a face-only plan must *differ* — the negative control that
          makes the diagonal coverage load-bearing.
  amr     prolongation/restriction conserve the cell integral and are adjoint to
          round-off across a real refinement jump.
  amrmpi  the same four identities across a *distributed* refinement jump (one
          ForestMesh block per rank) at 1, 2 and 4 ranks, all-reduced before the
          ratio — plus the falsification that makes the reduction load-bearing: a
          restriction that loses 1/16 of the integral in a region rank 0 does not
          own, which the rank-local checker reports as PASS and the comm-aware
          one rejects.

Nothing here is recorded-but-ungated any more. Two outcomes used to be: the
ghost band's geometry disagreed with its owner's on a stretched axis, and
`MeshHierarchy::restrict` was not conservative on one. Both are fixed in the
substrate, so both became gates (`ghost_geom_max_dev == 0.0` exactly on every
row; the stretched hierarchy's conservation and adjointness below 1e-14) and an
opposite regression now fails the sweep instead of printing a paragraph asking
for a doc update on every run.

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
REFUSE_RE = re.compile(r"^REFUSE (.*)$", re.M)
ADVECT_RE = re.compile(r"^ADVECT (.*)$", re.M)
AMR_RE = re.compile(r"^AMR (.*)$", re.M)
AMRMPI_RE = re.compile(r"^AMRMPI (.*)$", re.M)
PARITY_RE = re.compile(r"^PARITY (.*)$", re.M)

# Bands. Nothing here is fitted to the output: 0.0 is exact bitwise equality and
# 1e-13 is a fixed round-off allowance on a relative floating-point identity.
EXACT = 0.0
ROUNDOFF = 1.0e-13
# The tighter band for the two AMR identities the volume-weighted restriction
# fixed (see gate 4). One decade inside ROUNDOFF, not fitted to the measurement.
STRETCH_BAND = 1.0e-14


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


# Rank counts for the distributed AMR identities. The global base grid's x
# extent (`amr.mpi_base[0] = 8`) must divide by each of them, so that the mesh is
# the *same* mesh at every rank count and the reduced residuals are comparable
# across the ladder.
AMRMPI_RANKS = [1, 2, 4]

# How closely the reduced residual of the leaky construction must agree across
# rank counts. The size of the defect is a property of the construction, not of
# the decomposition, so the reduced number must be the same at 1, 2 and 4 ranks
# — but it is a sum in a different order each time, so the band is a relative
# round-off allowance rather than bitwise.
AMRMPI_INVARIANCE_REL = 1.0e-9


def run_amrmpi(exe, nranks):
    proc = mpirun(nranks, [exe, "amrmpi", CONFIG])
    if proc.returncode != 0:
        return None, [kv(m) for m in AMRMPI_RE.findall(proc.stdout)]
    return proc, [kv(m) for m in AMRMPI_RE.findall(proc.stdout)]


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

    # ── gate 2: halo exactness, run over the ladder at both halo topologies,
    #           with uniform and with geometrically stretched y cell edges ──
    halo_rows = []
    for topology in ("face_only", "full26"):
        for stretch in (False, True):
            for nranks, decomp, label in LADDER:
                full = f"{label} {topology}" + (" stretched" if stretch else "")
                argv = [exe, "halo", CONFIG, "--topology", topology]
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
                    r["ranks"] = nranks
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

    def rows_for(topology, refusal):
        """Halo rows for one topology, split into refusal rows and data rows."""
        out = []
        for r in halo_rows:
            is_refusal = int(r["refusal_expected"]) > 0 or int(r["refused"]) > 0
            if r["topology"] == topology and is_refusal == refusal:
                out.append(r)
        return out

    # ── the over-wide ghost band: refused, not mis-packed ──
    #
    # These are the cases the bench used to *skip* rather than trigger. Each row
    # must have refused on exactly the ranks whose interior is too thin, and must
    # report a non-zero count of ghost cells the pre-refusal packing would have
    # sent as owned interior data (otherwise the row is not actually probing the
    # defect).
    refusal_rows = rows_for("face_only", True) + rows_for("full26", True)
    if not refusal_rows:
        failures.append(
            "no over-wide ghost band was probed at all — probe_overwide is off or "
            "the ladder has no decomposition with a thin rank, so the refusal path "
            "is untested"
        )
    for r in refusal_rows:
        if int(r["refused"]) != int(r["refusal_expected"]):
            failures.append(
                f"halo {r['label']} ng={r['ng']}: {r['refused']} rank(s) refused the "
                f"ghost band but {r['refusal_expected']} should have"
            )
        if int(r["legacy_ghost_sends"]) <= 0:
            failures.append(
                f"halo {r['label']} ng={r['ng']}: refusal row reports no mis-packed "
                "sends, so it is not probing the defect"
            )
    refused_cases = len(refusal_rows)
    mispacked_avoided = sum(int(r["legacy_ghost_sends"]) for r in refusal_rows)

    # ── the widest ghost band the plan can carry: exact, not merely accepted ──
    #
    # One layer below the refusal. The binary adds `ng = (thinnest interior
    # extent on a split axis)` to every multi-rank case's ladder, so the send
    # block spans the rank's whole interior on that axis and every index the
    # packer emits sits at the edge of the legal range. Three things are gated:
    # every multi-rank case must have probed it (a dropped `probe_widest` would
    # otherwise silently narrow the deepest band tested to 3), those rows must be
    # accepted and exact, and the probe must somewhere reach *deeper* than the
    # fixed ladder -- if `max(ng_ladder)` ever grows past every decomposition's
    # capacity the row would be real but vacuous.
    widest_rows = [r for r in halo_rows if r["at_widest"] == "true"]
    # The serial case splits no axis, so neither probe fires there: its rows are
    # exactly the configured ng_ladder.
    fixed_ladder_max = max(
        (int(r["ng"]) for r in halo_rows if r["ranks"] == 1), default=0
    )
    missing_widest = []
    for r in halo_rows:
        if r["ranks"] == 1 or int(r["widest_legal_ng"]) == 0:
            continue
        key = (r["label"], r["decomp"])
        if not any(
            w["label"] == r["label"] and w["decomp"] == r["decomp"] for w in widest_rows
        ):
            if key not in missing_widest:
                missing_widest.append(key)
    for label, decomp in missing_widest:
        failures.append(
            f"halo {label} ({decomp}): the widest legal ghost band was never probed, "
            "so the deepest packing this gate exercises is whatever the fixed "
            "ng_ladder happens to contain"
        )
    for r in widest_rows:
        if int(r["refused"]) != 0 or int(r["refusal_expected"]) != 0:
            failures.append(
                f"halo {r['label']} ng={r['ng']}: the widest *legal* ghost band was "
                "refused; the refusal rule and this probe disagree about the limit"
            )
        elif r["status"] != "PASS":
            failures.append(
                f"halo {r['label']} ng={r['ng']}: widest legal ghost band is not exact"
            )
    deepest = max((int(r["ng"]) for r in widest_rows), default=0)
    if deepest <= fixed_ladder_max:
        failures.append(
            f"the widest-band probe never exceeded the fixed ng_ladder "
            f"(deepest {deepest} vs ladder max {fixed_ladder_max}), so it adds no "
            "coverage and the 'widest stencil the plan supports' claim is untested"
        )
    widest_faces = sum(int(r["face_ghosts"]) for r in widest_rows)
    widest_diag = sum(
        int(r["edge_ghosts"]) + int(r["corner_ghosts"]) for r in widest_rows
    )
    notes.append(
        f"WIDEST LEGAL GHOST BAND: {len(widest_rows)} rows ran at ng equal to the "
        "thinnest interior extent on a split axis -- the widest band a UniformMesh "
        f"plan can carry, one layer below the refusal -- reaching ng = {deepest} "
        f"against a fixed ladder that stops at {fixed_ladder_max}. "
        f"{widest_faces} face and {widest_diag} edge/corner ghosts were exchanged "
        "at those widths, all bitwise exact. At ng == extent the send block is the "
        "rank's entire interior on that axis, so the packer's indices are at the "
        "edge of the legal range in both directions."
    )

    # ── diagonal coverage, per topology ──
    def diag(rows, key):
        return sum(int(r[key]) for r in rows)

    face_only_data = rows_for("face_only", False)
    full26_data = rows_for("full26", False)
    fo_diag = diag(face_only_data, "edge_ghosts") + diag(face_only_data, "corner_ghosts")
    fo_filled = diag(face_only_data, "edge_filled") + diag(face_only_data, "corner_filled")
    f26_diag = diag(full26_data, "edge_ghosts") + diag(full26_data, "corner_ghosts")
    f26_filled = diag(full26_data, "edge_filled") + diag(full26_data, "corner_filled")
    f26_exact = diag(full26_data, "edge_exact") + diag(full26_data, "corner_exact")
    f26_corner = diag(full26_data, "corner_ghosts")
    fo_corner = diag(face_only_data, "corner_ghosts")

    if fo_diag == 0 or f26_diag == 0:
        failures.append(
            "no edge or corner ghost was probed at one of the topologies — the "
            "ladder no longer reaches a decomposition with diagonal neighbours, so "
            "neither the limitation nor its fix is tested"
        )
    if fo_corner == 0 or f26_corner == 0:
        failures.append(
            "no corner ghost was probed — the all-three-axes-split case is missing"
        )
    # The face-only default must still be face-only: a diagonal ghost it fills
    # would mean the two topologies had stopped differing.
    if fo_filled != 0:
        failures.append(
            f"face_only plan filled {fo_filled} of {fo_diag} diagonal ghosts; the "
            "default topology is documented as face-only and the full26 gate is "
            "meaningless if they agree"
        )
    # The corner-complete plan must deliver every one of them, bitwise.
    if f26_filled != f26_diag or f26_exact != f26_diag:
        failures.append(
            f"full26 plan filled {f26_filled} and got {f26_exact} bitwise exact of "
            f"{f26_diag} diagonal ghosts with an owner — a corner-complete plan "
            "must deliver all of them"
        )

    notes.append(
        f"DIAGONAL COVERAGE: of {fo_diag} edge/corner ghosts with an owner "
        f"elsewhere in the domain, the face_only plan fills {fo_filled} and the "
        f"full26 plan fills {f26_filled} ({f26_exact} of them bitwise exact). The "
        "face-only default is unchanged and still unsafe for a diagonal-reading "
        "scheme; HaloTopology::Full26 is the opt-in that makes it safe, and "
        "HaloPlan::require_diagonal_coverage is how a consumer refuses the "
        "default loudly instead of reading stale data."
    )
    notes.append(
        f"OVER-WIDE GHOST BANDS: {refused_cases} ladder cases now request a ghost "
        f"band wider than some rank's interior. Every one was refused by exactly "
        f"the ranks that cannot carry it, avoiding {mispacked_avoided} cells that "
        "the pre-refusal packing would have taken from the opposite ghost band and "
        "sent to a neighbour as owned interior data, with matching buffer sizes "
        "and no error. These are the cases the bench used to skip."
    )

    data_rows = face_only_data + full26_data
    # ── gate 2b: ghost geometry is partition-invariant, bitwise ──
    #
    # This used to be a RECORDED GEOMETRY DEVIATION note, printed loudly and
    # gated on nothing: `UniformMesh` extrapolated the ghost band's edges from
    # the *local* end spacing instead of slicing the global edge array, so a
    # ghost's `cell_centroid` disagreed with its owner's by up to 1.6e-01 of a
    # length unit on a 1.12-stretched axis. The constructor now slices the global
    # edge array wherever the ghost has an owner, which makes the agreement
    # exact, so the measurement became a gate: an opposite regression now fails
    # the sweep instead of printing a paragraph asking for a doc update.
    #
    # The band is exactly 0.0 and not a tolerance on purpose. A ghost's edges and
    # its owner's are now the same two f64s combined by the same expression, so
    # anything other than bitwise equality means they stopped being that — which
    # is the defect, not round-off.
    geom_offenders = [
        (r, float(r["ghost_geom_max_dev"]))
        for r in data_rows
        if float(r["ghost_geom_max_dev"]) != EXACT
    ]
    for r, v in geom_offenders:
        failures.append(
            f"halo ranks={r['ranks']} decomp={r['decomp']} ng={r['ng']} "
            f"topology={r['topology']} stretch_y={r['stretch_y']}: "
            f"ghost_geom_max_dev = {v:.3e} != 0. A ghost cell's own "
            "FvMesh::cell_centroid must be bitwise what its owner computes for the "
            "same global cell — UniformMesh slices both out of the same global edge "
            "array. A non-zero value means the ghost band is being extrapolated "
            "from local spacing again, which makes every quantity a solver derives "
            "from ghost geometry depend on the decomposition."
        )
    notes.append(
        f"GHOST GEOMETRY (gated at exactly 0.0): over {len(data_rows)} halo rows, "
        "uniform and stretched, a ghost cell's own FvMesh::cell_centroid is "
        "bitwise equal to the value its owner computes for the same global cell, "
        f"and {len(geom_offenders)} row(s) deviate. Interior spacing is exact on "
        "the same rows (spacing_max_dev == 0, gated above). This was a recorded "
        "defect of up to 1.6e-01 on a 1.12-stretched axis before the ghost band "
        "was sliced from the global edge array; it is a gate now, so the opposite "
        "regression fails rather than prints."
    )

    # ── gate 3: partition invariance, for both stencils ──
    #
    # `upwind` reads axis neighbours only, which a face-only plan supports; it is
    # the gate that was already here. `box27` reads all 26 neighbours, so it is
    # only invariant on a corner-complete plan — and the same case on a face-only
    # plan is run as a negative control, where it must *differ*.
    advect_rows = []
    digests = {}
    for stencil, topology in (("upwind", "face_only"), ("box27", "full26")):
        ref_digest = None
        ref_path = None
        for nranks, decomp, label in LADDER:
            tag = f"{stencil}_{label}".replace(" ", "_")
            out = os.path.join(OUT_DIR, "advect_" + tag + ".f64")
            argv = [exe, "advect", CONFIG, "--out", out, "--stencil", stencil,
                    "--topology", topology]
            if decomp:
                argv += ["--decomp", ",".join(str(d) for d in decomp)]
            proc = mpirun(nranks, argv)
            rows = [kv(m) for m in ADVECT_RE.findall(proc.stdout)]
            if proc.returncode != 0 or not rows:
                failures.append(f"advect {stencil} {label}: non-zero exit or no ADVECT line")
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
                    failures.append(
                        f"advect {stencil} {label}: gathered field has a different length"
                    )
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
                        f"advect {stencil} {label}: digest {r['digest']} != serial "
                        f"{ref_digest} ({r['ndiff']} cells differ, max |delta| = "
                        f"{r['max_abs_diff']:.3e})"
                    )
            advect_rows.append(r)
        digests[stencil] = ref_digest

    # ── the negative control: the same 27-point stencil on a face-only plan ──
    #
    # Without this, "box27 is partition-invariant on a full26 plan" could be true
    # for a stencil that never actually reached a diagonal ghost. The 8-rank
    # 2x2x2 decomposition is the only shape in the ladder with corner neighbours.
    nc_out = os.path.join(OUT_DIR, "advect_box27_face_only_2x2x2.f64")
    proc = mpirun(
        8,
        [exe, "advect", CONFIG, "--out", nc_out, "--stencil", "box27",
         "--topology", "face_only", "--decomp", "2,2,2"],
    )
    nc_rows = [kv(m) for m in ADVECT_RE.findall(proc.stdout)]
    nc_digest = nc_rows[0]["digest"] if nc_rows else None
    nc_ndiff = None
    nc_maxdiff = None
    if proc.returncode != 0 or not nc_rows:
        failures.append("negative control (box27 on a face-only plan): no ADVECT line")
    else:
        ref = os.path.join(OUT_DIR, "advect_box27_1_auto.f64")
        with open(ref, "rb") as f:
            a = f.read()
        with open(nc_out, "rb") as f:
            b = f.read()
        va = struct.unpack(f"<{len(a)//8}d", a)
        vb = struct.unpack(f"<{len(b)//8}d", b)
        nc_ndiff = sum(1 for x, y in zip(va, vb) if x != y)
        nc_maxdiff = max((abs(x - y) for x, y in zip(va, vb)), default=0.0)
        if nc_digest == digests["box27"] or nc_ndiff == 0:
            failures.append(
                "negative control: a 27-point stencil on a FACE-ONLY halo plan "
                "reproduced the serial result exactly. Either the stencil no longer "
                "reads a diagonal ghost, or the face-only plan has started filling "
                "them — either way the full26 gate above is vacuous."
            )
        else:
            notes.append(
                "NEGATIVE CONTROL: the same 27-point stencil on a face-only plan, 8 "
                f"ranks at 2x2x2, differs from the serial result in {nc_ndiff} of "
                f"{len(va)} cells, max |delta| = {nc_maxdiff:.3e} (digest "
                f"{nc_digest} vs {digests['box27']}). That is the silent corruption "
                "the stale diagonal ghosts cause, measured — and what "
                "HaloTopology::Full26 fixes."
            )

    # ── gate 4: AMR transfer ──
    amr_rows = run_amr(exe)
    # Every case is gated, including the stretched hierarchy.
    #
    # The stretched row used to be *excluded* from the loop below and reported as
    # a RECORDED DEFECT instead: `MeshHierarchy::restrict` documented itself as "a
    # volume-weighted mean; with equal child volumes it is the plain mean" but
    # implemented the plain mean unconditionally, so unequal children broke both
    # conservation and adjointness. It is genuinely volume-weighted now, and the
    # measured values on the stretched ladder are ~6e-16 and ~8e-16 — a factor of
    # ten inside the band below. The branch that printed "RECORDED DEFECT
    # CHANGED: ... update examples/VERIFICATION.md and this README" therefore
    # fired on *every* run, asking for a doc update that had already happened.
    # Both numbers are gates now, so the regression that would reintroduce the
    # defect fails the sweep instead of printing a request.
    for r in amr_rows:
        for key in (
            "restrict_integral_rel",
            "prolong_integral_rel",
            "rpx_max_abs",
            "adjoint_rel",
        ):
            val = float(r[key])
            if val > ROUNDOFF:
                failures.append(f"amr {r['case']}: {key} = {val:.3e} > {ROUNDOFF:.1e}")
    stretch = [r for r in amr_rows if r["case"].startswith("hierarchy_stretch")]
    if not stretch:
        failures.append("the stretched-grid hierarchy case did not run")
    else:
        st = stretch[0]
        # A tighter band than ROUNDOFF for the two identities the volume weighting
        # fixed, so this row cannot drift back a decade and still pass. Not fitted
        # to the output: 1e-14 is two orders above the ~6e-16 measured and two
        # below the 1e-13 generic allowance, i.e. it is the generic band less one
        # decade, chosen because a volume-weighted restriction on a 1.12-graded
        # ladder has no reason to be worse than that.
        for key in ("restrict_integral_rel", "adjoint_rel"):
            val = float(st[key])
            if val > STRETCH_BAND:
                failures.append(
                    f"amr {st['case']}: {key} = {val:.3e} > {STRETCH_BAND:.0e}. "
                    "MeshHierarchy::restrict must be volume-weighted; the plain "
                    "mean breaks cell-integral conservation and adjointness to "
                    "prolongation whenever the children have unequal volumes, "
                    "which is every stretched grid."
                )
        notes.append(
            "STRETCHED HIERARCHY (gated, was a recorded defect): on a 1.12-graded "
            f"ladder MeshHierarchy::restrict conserves the cell integral to "
            f"{float(st['restrict_integral_rel']):.3e} and is adjoint to "
            f"prolongation to {float(st['adjoint_rel']):.3e}, both gated below "
            f"{STRETCH_BAND:.0e}. Before the operator was made volume-weighted "
            "these were the two numbers this script printed as a defect it would "
            "not fail on; they are now gates, so the opposite regression fails."
        )

    # ── gate 5: the refusal matrix (serial, no launcher) ──
    proc = subprocess.run(
        [exe, "refuse", CONFIG], cwd=REPO_ROOT, check=False, capture_output=True, text=True
    )
    print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, file=sys.stderr, end="")
    refuse_rows = [kv(m) for m in REFUSE_RE.findall(proc.stdout)]
    refuse_row = refuse_rows[0] if refuse_rows else None
    if proc.returncode != 0 or not refuse_row:
        failures.append("refuse mode: non-zero exit or no REFUSE line")
    else:
        if refuse_row["status"] != "PASS" or int(refuse_row["failures"]) != 0:
            failures.append(
                f"refuse mode: {refuse_row['failures']} of {refuse_row['checked']} "
                "(process grid, rank, ng, topology) combinations disagreed with the "
                "refusal rule"
            )
        if int(refuse_row["refused"]) == 0 or int(refuse_row["accepted"]) == 0:
            failures.append(
                "refuse mode: the matrix is one-sided (all refused or all accepted), "
                "so it is not testing the rule"
            )
        if int(refuse_row["mispacked_sends_avoided"]) == 0:
            failures.append(
                "refuse mode: no refused combination would have mis-packed anything, "
                "so the matrix is not probing the defect"
            )

    # ── gate 6: the same four identities, distributed and all-reduced ──
    #
    # Two things are gated here and they are different. The `forest_slab` rows
    # are the positive gate: a real distributed refinement jump satisfies all
    # four identities to round-off at 1, 2 and 4 ranks, and every rank gets the
    # same verdict. The `forest_slab_leaky` rows are the *falsification*: the
    # same mesh with a restriction that loses 1/16 of the integral where rank 0
    # cannot see it. The reduced check must reject it at every rank count, and at
    # 2 and 4 ranks some rank's unreduced check must have been fooled — otherwise
    # the construction is not probing the hole the reduction exists to close.
    amrmpi_rows = []
    leaky_reduced = {}
    for nranks in AMRMPI_RANKS:
        proc, rows = run_amrmpi(exe, nranks)
        if proc is None or len(rows) != 2:
            failures.append(f"amrmpi at {nranks} rank(s): non-zero exit or missing rows")
            amrmpi_rows.extend(rows)
            continue
        for r in rows:
            amrmpi_rows.append(r)
            if r["status"] != "PASS":
                failures.append(
                    f"amrmpi {r['case']} at {nranks} rank(s): the binary's own gate failed"
                )
            # The ranks' blocks must tile the global domain, which is a fact no
            # rank-local check can see.
            if float(r["volume_rel"]) > ROUNDOFF:
                failures.append(
                    f"amrmpi {r['case']} at {nranks} rank(s): interior parent volumes sum to "
                    f"{float(r['volume_rel']):.3e} away from the domain volume"
                )
            # Every rank must receive the same reduced verdict, exactly.
            if float(r["comm_worst_spread"]) != EXACT:
                failures.append(
                    f"amrmpi {r['case']} at {nranks} rank(s): the reduced residual differs "
                    f"between ranks by {float(r['comm_worst_spread']):.3e}"
                )
            # The problem must be the same problem at every rank count.
            if int(r["n_leaf_global"]) != int(amrmpi_rows[0]["n_leaf_global"]) or int(
                r["refined_global"]
            ) != int(amrmpi_rows[0]["refined_global"]):
                failures.append(
                    f"amrmpi {r['case']} at {nranks} rank(s): the distributed mesh is not the "
                    "same mesh as at one rank "
                    f"({r['n_leaf_global']} leaves / {r['refined_global']} refined vs "
                    f"{amrmpi_rows[0]['n_leaf_global']} / {amrmpi_rows[0]['refined_global']})"
                )
            if r["case"] == "forest_slab":
                for key in (
                    "comm_restrict_integral_rel",
                    "comm_prolong_integral_rel",
                    "comm_rpx_max_abs",
                    "comm_adjoint_rel",
                ):
                    if float(r[key]) > ROUNDOFF:
                        failures.append(
                            f"amrmpi forest_slab at {nranks} rank(s): {key} = "
                            f"{float(r[key]):.3e} > {ROUNDOFF:.1e}"
                        )
                if r["recovery_comm_ok"] != "true" or r["recovery_local_ok"] != "true":
                    failures.append(
                        f"amrmpi forest_slab at {nranks} rank(s): the leaf -> parent recovery "
                        "was rejected"
                    )
            else:
                leaky_reduced[nranks] = float(r["comm_restrict_integral_rel"])
                if r["comm_verdict"] != "FAIL":
                    failures.append(
                        f"amrmpi forest_slab_leaky at {nranks} rank(s): the comm-aware check "
                        "accepted a non-conservative restriction"
                    )
                if r["recovery_comm_ok"] != "false":
                    failures.append(
                        f"amrmpi forest_slab_leaky at {nranks} rank(s): the reduced leaf -> "
                        "parent recovery accepted an operator with restrict(1) != 1"
                    )
                if nranks > 1:
                    if r["serial_verdict"] != "PASS" or r["local_pass_somewhere"] != "true":
                        failures.append(
                            f"amrmpi forest_slab_leaky at {nranks} rank(s): the rank-local "
                            "check was not fooled, so this row is not probing the hole"
                        )
                    if float(r["serial_worst_spread"]) <= 0.0:
                        failures.append(
                            f"amrmpi forest_slab_leaky at {nranks} rank(s): the rank-local "
                            "verdict does not vary between ranks"
                        )
                elif r["serial_verdict"] != "FAIL":
                    failures.append(
                        "amrmpi forest_slab_leaky at 1 rank: the unreduced check must catch a "
                        "defect inside the only rank's own subdomain"
                    )
    # The size of the defect is a property of the construction, so the reduced
    # residual must not depend on how the mesh was split.
    if len(leaky_reduced) == len(AMRMPI_RANKS):
        ref = leaky_reduced[AMRMPI_RANKS[0]]
        for nranks, val in leaky_reduced.items():
            if ref == 0.0 or abs(val - ref) / ref > AMRMPI_INVARIANCE_REL:
                failures.append(
                    f"amrmpi forest_slab_leaky: the reduced restriction residual moved with the "
                    f"rank count ({val:.17e} at {nranks} vs {ref:.17e} at {AMRMPI_RANKS[0]})"
                )
    if amrmpi_rows:
        fooled = [
            r
            for r in amrmpi_rows
            if r["case"] == "forest_slab_leaky"
            and int(r["ranks"]) > 1
            and r["serial_verdict"] == "PASS"
        ]
        if fooled:
            notes.append(
                "FALSIFICATION (gated): a restriction that loses "
                f"{float(fooled[0]['comm_restrict_integral_rel']):.3e} of the cell integral in "
                "the half of the domain rank 0 does not own is reported as "
                f"serial_worst={float(fooled[0]['serial_worst']):.3e} -> PASS by the rank-local "
                "checker on "
                + ", ".join(f"{r['ranks']} ranks" for r in fooled)
                + f", and as comm_worst={float(fooled[0]['comm_worst']):.3e} -> FAIL by the "
                "all-reduced one. That gap is the correctness hole "
                "field_transfer::identity::IdentityReduction closes, measured."
            )

    write_plot(
        halo_rows,
        advect_rows,
        amr_rows,
        parity,
        {
            "fo_diag": fo_diag,
            "fo_filled": fo_filled,
            "f26_diag": f26_diag,
            "f26_filled": f26_filled,
            "f26_exact": f26_exact,
            "refused_cases": refused_cases,
            "mispacked_avoided": mispacked_avoided,
            "widest_rows": len(widest_rows),
            "deepest_ng": deepest,
            "ladder_max_ng": fixed_ladder_max,
            "nc_ndiff": nc_ndiff,
            "refuse": refuse_row,
        },
        bool(failures),
    )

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
        f"{len(halo_rows)} halo cases ({refused_cases} of them refused ghost bands, "
        f"{len(widest_rows)} at the widest legal band, deepest ng={deepest}), "
        f"{f26_exact} diagonal ghosts bitwise exact on full26 and {fo_filled} filled "
        "on face_only, "
        f"{len(advect_rows)} decomposition/stencil runs bitwise identical to serial "
        f"(digests upwind {digests['upwind']}, box27 {digests['box27']}), "
        f"negative control differs in {nc_ndiff} cells, "
        f"{refuse_row['checked'] if refuse_row else 0} refusal-matrix combinations, "
        f"{len(amr_rows)} AMR transfer cases, "
        f"{len(amrmpi_rows)} distributed AMR transfer cases at "
        f"{'/'.join(str(n) for n in AMRMPI_RANKS)} ranks, "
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


def write_plot(halo_rows, advect_rows, amr_rows, parity, extra, failed):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    W, H = 1200, 900
    p = []
    p.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">'
    )
    p.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    p.append(
        txt(24, 34, "FIELD bench_halo_partition — MPI correctness", size=19,
            weight="bold")
    )
    status = "FAIL" if failed else "PASS"
    p.append(txt(W - 24, 34, status, size=19, color=RED if failed else GREEN,
                 anchor="end", weight="bold"))
    p.append(
        txt(24, 54,
            "26x15x9 grid; every band is exact bitwise equality or a fixed 1e-13 "
            "round-off allowance, not a fitted tolerance",
            size=11, color="#64748b")
    )

    # ── panel 1: partition invariance, both stencils ──
    x0, y0, x1, y1 = 60, 100, W - 250, 300
    p.append(txt(24, 86, "1 — partition invariance: gathered interior field vs the "
                         "single-rank run, per stencil", size=13, weight="bold"))
    p.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
             f'fill="#f8fafc" stroke="{GRID}"/>')
    n = max(len(advect_rows), 1)
    step = (x1 - x0) / n
    groups = []
    for i, r in enumerate(advect_rows):
        cx = x0 + step * (i + 0.5)
        ok = r.get("bitwise_identical", False)
        col = GREEN if ok else RED
        # Exact identity has no magnitude to plot, so the marker is categorical:
        # a full-height bar means "bit-for-bit identical", a red stub means not.
        h = (y1 - y0 - 42) if ok else 12
        p.append(f'<rect x="{cx-step*0.32:.1f}" y="{y1-h:.1f}" width="{step*0.64:.1f}" '
                 f'height="{h:.1f}" fill="{col}" fill-opacity="0.85"/>')
        p.append(txt(cx, y1 + 14, r["label"], size=8, anchor="middle"))
        p.append(txt(cx, y1 + 25, f"{r['decomp']}", size=7, color="#64748b",
                     anchor="middle"))
        if not ok:
            p.append(txt(cx, y1 - h - 6, f"{r.get('ndiff','?')} cells",
                         size=8, color=RED, anchor="middle"))
        if not groups or groups[-1][0] != r["stencil"]:
            groups.append([r["stencil"], cx, cx])
        else:
            groups[-1][2] = cx
    for name, gx0, gx1 in groups:
        p.append(f'<line x1="{gx0-step*0.4:.1f}" y1="{y0+6}" x2="{gx1+step*0.4:.1f}" '
                 f'y2="{y0+6}" stroke="{INK}" stroke-width="1"/>')
        p.append(txt((gx0 + gx1) / 2, y0 + 20, f"stencil = {name}", size=10,
                     anchor="middle", color=INK, weight="bold"))
    p.append(txt(x1 - 2, y0 - 6, "full bar = bit-for-bit identical to serial",
                 size=10, color=GREEN, anchor="end"))
    agree = sum(1 for r in advect_rows if r.get("bitwise_identical"))
    p.append(txt(x1 + 12, y0 + 16, "compared as a digest of", size=10, color="#64748b"))
    p.append(txt(x1 + 12, y0 + 30, "the raw IEEE-754 bytes", size=10, color="#64748b"))
    p.append(txt(x1 + 12, y0 + 54, f"{agree} / {len(advect_rows)}", size=16,
                 color=INK, weight="bold"))
    p.append(txt(x1 + 12, y0 + 70, "runs agree with serial", size=10, color="#64748b"))
    if advect_rows:
        p.append(txt(x1 + 12, y0 + 88, f"steps = {advect_rows[0]['steps']}", size=10,
                     color="#64748b"))
    # The digest value itself is machine-specific (libm and FMA differ between
    # x86-64 and aarch64), so it is deliberately NOT drawn: the figure has to
    # regenerate byte-identically on either host.
    p.append(txt(x1 + 12, y0 + 110, "box27 reads all 26", size=10, color=PURPLE))
    p.append(txt(x1 + 12, y0 + 124, "neighbours; it is only", size=10, color=PURPLE))
    p.append(txt(x1 + 12, y0 + 138, "invariant on a full26 plan", size=10,
                 color=PURPLE))

    # ── panel 2: ghost coverage by class and topology ──
    x0, y0, x1, y1 = 60, 382, W - 250, 560
    p.append(txt(24, 368, "2 — ghost coverage by class, summed over the ladder: "
                          "face-only plan vs 26-neighbour plan", size=13,
                 weight="bold"))
    p.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
             f'fill="#f8fafc" stroke="{GRID}"/>')

    def tot(topology, key):
        return sum(
            int(r[key])
            for r in halo_rows
            if r["topology"] == topology
            and int(r["refusal_expected"]) == 0
            and int(r["refused"]) == 0
        )

    bars = []
    for topology in ("face_only", "full26"):
        bars.append((f"face\n{topology}", tot(topology, "face_ghosts"),
                     tot(topology, "face_exact"), GREEN))
        bars.append((f"edge\n{topology}", tot(topology, "edge_ghosts"),
                     tot(topology, "edge_exact"),
                     GREEN if topology == "full26" else AMBER))
        bars.append((f"corner\n{topology}", tot(topology, "corner_ghosts"),
                     tot(topology, "corner_exact"),
                     GREEN if topology == "full26" else AMBER))
    top = max([b[1] for b in bars] + [1])
    gw = (x1 - x0) / len(bars)
    for i, (name, total, got, col) in enumerate(bars):
        cx = x0 + gw * (i + 0.5)
        ht = (y1 - y0 - 40) * total / top
        hg = (y1 - y0 - 40) * got / top
        p.append(f'<rect x="{cx-46}" y="{y1-ht:.1f}" width="42" height="{ht:.1f}" '
                 f'fill="{BLUE}" fill-opacity="0.35"/>')
        p.append(f'<rect x="{cx+4}" y="{y1-hg:.1f}" width="42" height="{max(hg,1.5):.1f}" '
                 f'fill="{col}" fill-opacity="0.9"/>')
        p.append(txt(cx - 25, y1 - ht - 6, f"{total}", size=9, anchor="middle",
                     color=BLUE))
        p.append(txt(cx + 25, y1 - max(hg, 1.5) - 6, f"{got}", size=9,
                     anchor="middle", color=col))
        cls, topo = name.split("\n")
        p.append(txt(cx, y1 + 14, cls, size=10, anchor="middle"))
        p.append(txt(cx, y1 + 26, topo, size=8, color="#64748b", anchor="middle"))
    p.append(txt(x1 + 12, y0 + 16, "pale = have an owner", size=10, color=BLUE))
    p.append(txt(x1 + 12, y0 + 30, "solid = bitwise exact", size=10, color=INK))
    p.append(txt(x1 + 12, y0 + 52,
                 f"{extra['fo_filled']} of {extra['fo_diag']}", size=14,
                 color=AMBER, weight="bold"))
    p.append(txt(x1 + 12, y0 + 66, "diagonal ghosts filled", size=9, color="#64748b"))
    p.append(txt(x1 + 12, y0 + 78, "by the face-only plan", size=9, color=AMBER))
    p.append(txt(x1 + 12, y0 + 100,
                 f"{extra['f26_exact']} of {extra['f26_diag']}", size=14,
                 color=GREEN, weight="bold"))
    p.append(txt(x1 + 12, y0 + 114, "diagonal ghosts exact", size=9, color="#64748b"))
    p.append(txt(x1 + 12, y0 + 126, "on the full26 plan", size=9, color=GREEN))
    maxerr = max([float(r["forward_max_err"]) for r in halo_rows] or [0.0])
    p.append(txt(x1 + 12, y0 + 148, f"forward_max_err = {maxerr:.1e}", size=9,
                 color="#64748b"))
    # The ghost band's depth, not just its direction coverage: the deepest row
    # is ng == the thinnest interior extent on a split axis, one layer below the
    # width the plan refuses.
    p.append(txt(x1 + 12, y0 + 162,
                 f"widest legal band: ng = {extra['deepest_ng']}", size=9,
                 color="#64748b"))
    p.append(txt(x1 + 12, y0 + 174,
                 f"({extra['widest_rows']} rows; fixed ladder stops at "
                 f"{extra['ladder_max_ng']})", size=9, color="#64748b"))

    # ── panel 3: the refusal path and the negative control ──
    x0, y0, x1, y1 = 60, 642, W - 250, 726
    p.append(txt(24, 628, "3 — the two defects this bench now gates, not just "
                          "measures", size=13, weight="bold"))
    p.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" '
             f'fill="#f8fafc" stroke="{GRID}"/>')
    rf = extra["refuse"] or {}
    tiles = [
        (f"{extra['refused_cases']}", "ladder cases with a ghost band wider than a "
         "rank's interior — all refused", AMBER),
        (f"{extra['mispacked_avoided']}", "ghost cells those cases would have sent "
         "as owned interior data", RED),
        (f"{rf.get('checked', '?')}", "(grid, rank, ng, topology) combinations in "
         "the refusal matrix, 0 wrong", GREEN),
        (f"{extra['nc_ndiff']}", "cells wrong when the 27-point stencil runs on a "
         "face-only plan (negative control)", RED),
    ]
    tw = (x1 - x0) / len(tiles)
    for i, (value, label, col) in enumerate(tiles):
        cx = x0 + tw * i + 14
        p.append(txt(cx, y0 + 34, value, size=22, color=col, weight="bold"))
        words = label.split()
        lines, cur = [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 34:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w).strip()
        lines.append(cur)
        for j, ln in enumerate(lines[:3]):
            p.append(txt(cx, y0 + 52 + j * 11, ln, size=8, color="#64748b"))
        if i:
            p.append(f'<line x1="{x0+tw*i:.1f}" y1="{y0+8}" x2="{x0+tw*i:.1f}" '
                     f'y2="{y1-8}" stroke="{GRID}"/>')
    p.append(txt(x1 + 12, y0 + 20, f"parity: {len(parity)} rank counts", size=10,
                 color="#64748b"))
    p.append(txt(x1 + 12, y0 + 36, f"halo cases: {len(halo_rows)}", size=10,
                 color="#64748b"))

    # ── panel 4: AMR transfer identities on a log scale ──
    x0, y0, x1, y1 = 60, 790, W - 250, 870
    p.append(txt(24, 776, "4 — AMR transfer identities (relative, log scale); the "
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
            # Every row is gated now, the stretched hierarchy included.
            bad = v > ROUNDOFF
            p.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{col}" '
                     f'fill-opacity="{0.9 if not bad else 1.0}"/>')
            if v > ROUNDOFF:
                p.append(txt(cx + 7, cy + 4, f"{v:.1e}", size=8, color=col))
    for j, (k, col) in enumerate(keys):
        p.append(f'<circle cx="{x1+20}" cy="{y0+14+j*16}" r="4" fill="{col}"/>')
        p.append(txt(x1 + 30, y0 + 18 + j * 16, k, size=9, color="#64748b"))
    p.append(txt(24, H - 10,
                 "left of the dashed line = inside the round-off band; every row "
                 "is gated, the stretched-grid hierarchy included (at 1e-14)",
                 size=9, color="#64748b"))
    p.append("</svg>")
    with open(PLOT_PATH, "w") as f:
        f.write("\n".join(p) + "\n")
    print(f"wrote {os.path.relpath(PLOT_PATH, REPO_ROOT)}")


if __name__ == "__main__":
    main()
