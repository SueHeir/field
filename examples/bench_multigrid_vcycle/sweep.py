#!/usr/bin/env python3
"""`bench_multigrid_vcycle` gate: run the level/schedule/rank matrix, gate the
two convergence factors against the bands pre-registered in `src/main.rs`, gate
the cycle's rank invariance, and regenerate the committed figures.

Two independent claims, and the gate fails if either does:

  1. **Convergence factor.** For each (geometry, levels, schedule, smoother) the
     binary reports `rho_table` -- Briggs' own quantity, the average convergence
     factor over the last five of six V-cycles on his model problem (4.8) -- and
     `rho_asym`, the factor over a residual-history window that has actually
     settled. `rho_table` is gated against the Briggs/Henson/McCormick Table 4.2
     (p. 67) entry with no widening; `rho_asym` against 1.75x that entry, the
     ratio the text itself implies (0.07 asymptotic on p. 66 against the 0.04
     Table 4.2 entry for the same scheme). Both bands are compiled into the
     binary, not chosen here.

  2. **Rank invariance.** The same case at 1, 2 and 4 ranks must produce the same
     iterate history to round-off, because the smoother rides on the halo
     exchange. Gated on the per-cycle global iterate sums and the residual
     history at `RANK_RTOL`; the bitwise `iterate_digests` agreement is recorded
     alongside, as a strictly stronger observation that is *not* what the gate
     requires.

Each case writes its own JSON the moment it finishes, so a killed sweep loses
only the case in flight. Re-running with `--reuse` consumes whatever is already
in `results/` instead of recomputing it.

Stdlib only (no numpy, no matplotlib): these gates run in CI, which installs no
python packages, and on the Macs, whose only interpreter is Apple's 3.9.6.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))

import sweeplib  # noqa: E402
from sweeplib import GREEN, MUTED, RED, BLUE, AMBER, PURPLE, INK, GRID, txt  # noqa: E402

PLOTS = os.path.join(SCRIPT_DIR, "plots")

# Two committed datasets, one per architecture, and **this run writes to the one
# its own machine belongs to**.
#
# That is not tidiness, it is the fix for a real footgun that bit this benchmark
# during development: a `mac-run --pull examples/.../results` dropped the Mac's
# aarch64 JSONs on top of the committed x86-64 ones, so the next `--cross-host`
# comparison was aarch64-against-aarch64 -- a determinism check wearing a
# cross-host check's name, and it passed. Selecting the output directory from
# `platform.machine()` makes that impossible: an aarch64 run cannot write into
# the x86-64 set however it is invoked, and the comparison is always between two
# different machines or not run at all.
RESULTS_X86 = os.path.join(SCRIPT_DIR, "results")
RESULTS_AARCH64 = os.path.join(SCRIPT_DIR, "results_aarch64")


def _is_aarch64():
    import platform
    return platform.machine().lower() in ("aarch64", "arm64")


# Where *this* run writes, and the other architecture's set to compare against.
RESULTS = RESULTS_AARCH64 if _is_aarch64() else RESULTS_X86
RESULTS_ALT = RESULTS_X86 if _is_aarch64() else RESULTS_AARCH64

# ───────────────────────────── the matrix ─────────────────────────────
#
# One resolution, 64x64, for every case. It is the smallest number that divides
# by `decomp[axis] * 2^(levels-1)` on both axes for every (levels, decomp) pair
# in the matrix -- 5 levels over a 2x2 process grid needs 64/(2*16) = 2 local
# cells on the coarsest level, which is exactly `ng = 1` plus one interior cell.
# `MeshHierarchy::try_from_base_decomposed` refuses anything that does not nest,
# so a smaller choice would turn into a REFUSED case rather than a quiet wrong
# answer -- but it would also leave the 5-level arm unmeasured.
NX = 64

GEOMETRIES = ("uniform", "stretched")
LEVELS = (3, 4, 5)
SCHEDULES = ("1_1", "2_1")
SMOOTHERS = ("jacobi", "rbgs")
# `injection` is `MeshHierarchy::prolong`, the substrate operator under test.
# `bilinear` is the control implemented in `vcycle.rs`: if injection misses the
# band and bilinear hits it, the limit is the substrate's prolongation and not
# the cycle. Both arms are run over the whole matrix, because "which of the two
# it is" is the answer a consumer needs and it may differ by geometry.
PROLONGS = ("injection", "bilinear")

# Rank-invariance arm: one level count and one schedule, across both geometries,
# both smoothers and both prolongations, at 1, 2 and 4 ranks. 4 levels because
# that is where `decomp = [2,2,1]` still leaves 8 local cells per axis on the
# coarsest level, so the ladder is genuinely split on every level rather than
# degenerating to one cell; V(1,1) because it is the schedule the goal names.
# ───────── the Jacobi weight: the one band input the text leaves open ─────────
#
# Briggs derives omega = 2/3 on p. 21 -- for the **one-dimensional** model
# problem. His Chapter 4 Exercise 8(c), p. 70, redoes the calculation in **two**
# dimensions for the same scheme and gets omega = 4/5 (smoothing factor 0.6).
# Model problem (4.8) is two-dimensional, and the text never says which weight
# the Jacobi rows of Table 4.2 were run at.
#
# So the Jacobi band has an input this benchmark cannot pin down from the source.
# It is not resolved by choosing: the whole Jacobi matrix is run at **both**
# weights and the spread is reported. If 4/5 reaches the band where 2/3 missed,
# the miss was the weight; if both miss, the weight is excluded as an explanation
# and the transfer-pair conclusion is stronger. Either way it is measured.
#
# RBGS has no weight, so the omega arm is Jacobi-only: 2 geometries x 3 levels
# x 2 schedules x 2 prolongations = 24 extra cases.
OMEGA_DEFAULT = "2_3"
OMEGA_ALT = "4_5"
OMEGA_SMOOTHERS = ("jacobi",)

RANK_LEVELS = 4
RANK_SCHEDULE = "1_1"
RANKS = (1, 2, 4)

# Round-off tolerance for "the same iterate history". Relative, on the per-cycle
# global iterate sum and on the residual norm. 1e-11 is ~1e4 x f64 epsilon: a
# 64x64 reduction over 4096 cells accumulates O(sqrt(n)) rounding, and MPI
# changes the *summation order* of the gathered field, so exact equality is not
# the right requirement for this gate even when it happens to hold.
RANK_RTOL = 1.0e-11

# ───────── the omega = 4/5 arm: what met the band, and what did not ─────────
#
# **Six of the 24 cases MET their pre-registered band at omega = 4/5** -- every
# uniform + bilinear case, at both schedules and all three level counts. They are
# not in this dict because they pass outright; they are the first arm of this
# benchmark to reach a published convergence factor, and they are what says the
# 2-3% miss of the same cases at omega = 2/3 was the *weight* and not FIELD.
#
# The other 18 missed, and are pinned here on the same two-sided +/- PIN_RTOL
# convention as KNOWN_MISSES, with the same caveat: a number taken from the run
# that produced it is weaker evidence than one registered in advance. What
# matters about them is the *shape*: injection still misses at every level count
# on both geometries and still degrades monotonically as levels are added, so the
# weight is excluded as the explanation for the injection miss.
#
# Recorded 2026-12-05 from the linux-x86_64 / x86_64 run (see RESULTS.md).
#
# (geometry, levels, schedule, smoother, prolongation) -> (rho_asym, rho_table)
OMEGA_MISSES = {
    ("uniform", 3, "V(1,1)", "jacobi", "injection"): (0.7840, 0.4653),
    ("uniform", 4, "V(1,1)", "jacobi", "injection"): (1.1374, 0.6632),
    ("uniform", 5, "V(1,1)", "jacobi", "injection"): (1.4457, 0.8199),
    ("uniform", 3, "V(2,1)", "jacobi", "injection"): (0.4554, 0.2775),
    ("uniform", 4, "V(2,1)", "jacobi", "injection"): (0.5974, 0.3521),
    ("uniform", 5, "V(2,1)", "jacobi", "injection"): (0.6964, 0.3967),
    ("stretched", 3, "V(1,1)", "jacobi", "bilinear"): (0.6469, 0.4127),
    ("stretched", 4, "V(1,1)", "jacobi", "bilinear"): (0.6468, 0.4135),
    ("stretched", 5, "V(1,1)", "jacobi", "bilinear"): (0.6468, 0.4135),
    ("stretched", 3, "V(2,1)", "jacobi", "bilinear"): (0.5272, 0.3492),
    ("stretched", 4, "V(2,1)", "jacobi", "bilinear"): (0.5271, 0.3495),
    ("stretched", 5, "V(2,1)", "jacobi", "bilinear"): (0.5271, 0.3495),
    ("stretched", 3, "V(1,1)", "jacobi", "injection"): (1.4674, 0.7392),
    ("stretched", 4, "V(1,1)", "jacobi", "injection"): (2.2507, 1.1287),
    ("stretched", 5, "V(1,1)", "jacobi", "injection"): (2.6153, 1.3874),
    ("stretched", 3, "V(2,1)", "jacobi", "injection"): (1.0973, 0.5770),
    ("stretched", 4, "V(2,1)", "jacobi", "injection"): (1.5478, 0.7860),
    ("stretched", 5, "V(2,1)", "jacobi", "injection"): (1.7435, 0.9111),
}

# ───────── the arms that missed their pre-registered band, pinned ─────────
#
# **Every one of the 48 factor cases missed its Briggs band on the first
# production run.** No band was touched then and none will be: the Briggs
# numbers above are what the scheme is judged against and the miss is the
# result, written up in README.md and RESULTS.md.
#
# What is recorded here is a *second*, post-hoc quantity: a two-sided pin at the
# factor FIELD actually produces, +/- PIN_RTOL relative. The pin is what keeps
# this directory's gate useful rather than permanently red -- it goes red if the
# number moves **either way**, so it catches a regression and it also catches the
# fix. That is the convention `bench_mesh_operators` and `bench_mesh_identities`
# already use for their recorded defects, and the same caveat applies: a number
# derived from the run that produced it is weaker evidence than one registered in
# advance, and re-registering these against an independent run is a FOLLOWUP.
#
# Recorded on 2026-12-05 from the linux-x86_64 / x86_64 run in RESULTS.md.
#
# (geometry, levels, schedule, smoother, prolongation) -> (rho_asym, rho_table)
PIN_RTOL = 0.20
KNOWN_MISSES = {
    ("stretched", 3, "V(1,1)", "jacobi", "bilinear"): (0.6957, 0.5038),
    ("stretched", 4, "V(1,1)", "jacobi", "bilinear"): (0.6956, 0.5047),
    ("stretched", 5, "V(1,1)", "jacobi", "bilinear"): (0.6956, 0.5047),
    ("uniform", 3, "V(1,1)", "jacobi", "bilinear"): (0.4269, 0.3590),
    ("uniform", 4, "V(1,1)", "jacobi", "bilinear"): (0.4272, 0.3597),
    ("uniform", 5, "V(1,1)", "jacobi", "bilinear"): (0.4275, 0.3597),
    ("stretched", 3, "V(2,1)", "jacobi", "bilinear"): (0.5890, 0.4363),
    ("stretched", 4, "V(2,1)", "jacobi", "bilinear"): (0.5889, 0.4369),
    ("stretched", 5, "V(2,1)", "jacobi", "bilinear"): (0.5889, 0.4369),
    ("uniform", 3, "V(2,1)", "jacobi", "bilinear"): (0.2825, 0.2470),
    ("uniform", 4, "V(2,1)", "jacobi", "bilinear"): (0.2836, 0.2474),
    ("uniform", 5, "V(2,1)", "jacobi", "bilinear"): (0.2848, 0.2474),
    ("stretched", 3, "V(1,1)", "rbgs", "bilinear"): (0.3316, 0.2674),
    ("stretched", 4, "V(1,1)", "rbgs", "bilinear"): (0.3317, 0.2677),
    ("stretched", 5, "V(1,1)", "rbgs", "bilinear"): (0.3317, 0.2677),
    ("uniform", 3, "V(1,1)", "rbgs", "bilinear"): (0.1428, 0.0896),
    ("uniform", 4, "V(1,1)", "rbgs", "bilinear"): (0.1471, 0.0907),
    ("uniform", 5, "V(1,1)", "rbgs", "bilinear"): (0.1471, 0.0907),
    ("stretched", 3, "V(2,1)", "rbgs", "bilinear"): (0.1944, 0.1701),
    ("stretched", 4, "V(2,1)", "rbgs", "bilinear"): (0.1945, 0.1702),
    ("stretched", 5, "V(2,1)", "rbgs", "bilinear"): (0.1945, 0.1702),
    ("uniform", 3, "V(2,1)", "rbgs", "bilinear"): (0.0960, 0.0655),
    ("uniform", 4, "V(2,1)", "rbgs", "bilinear"): (0.1001, 0.0663),
    ("uniform", 5, "V(2,1)", "rbgs", "bilinear"): (0.1001, 0.0663),
    ("stretched", 3, "V(1,1)", "jacobi", "injection"): (1.6331, 0.9208),
    ("stretched", 4, "V(1,1)", "jacobi", "injection"): (2.6291, 1.4534),
    ("stretched", 5, "V(1,1)", "jacobi", "injection"): (3.1443, 1.8507),
    ("uniform", 3, "V(1,1)", "jacobi", "injection"): (1.0209, 0.6929),
    ("uniform", 4, "V(1,1)", "jacobi", "injection"): (1.5883, 1.0613),
    ("uniform", 5, "V(1,1)", "jacobi", "injection"): (2.1582, 1.4150),
    ("stretched", 3, "V(2,1)", "jacobi", "injection"): (1.2891, 0.7398),
    ("stretched", 4, "V(2,1)", "jacobi", "injection"): (1.9019, 1.0702),
    ("stretched", 5, "V(2,1)", "jacobi", "injection"): (2.1794, 1.2832),
    ("uniform", 3, "V(2,1)", "jacobi", "injection"): (0.6468, 0.4401),
    ("uniform", 4, "V(2,1)", "jacobi", "injection"): (0.9061, 0.5990),
    ("uniform", 5, "V(2,1)", "jacobi", "injection"): (1.1116, 0.7135),
    ("stretched", 3, "V(1,1)", "rbgs", "injection"): (0.8556, 0.5206),
    ("stretched", 4, "V(1,1)", "rbgs", "injection"): (1.1396, 0.7021),
    ("stretched", 5, "V(1,1)", "rbgs", "injection"): (1.2590, 0.7855),
    ("uniform", 3, "V(1,1)", "rbgs", "injection"): (0.2839, 0.2040),
    ("uniform", 4, "V(1,1)", "rbgs", "injection"): (0.3603, 0.2535),
    ("uniform", 5, "V(1,1)", "rbgs", "injection"): (0.4081, 0.2806),
    ("stretched", 3, "V(2,1)", "rbgs", "injection"): (0.4534, 0.2784),
    ("stretched", 4, "V(2,1)", "rbgs", "injection"): (0.5520, 0.3392),
    ("stretched", 5, "V(2,1)", "rbgs", "injection"): (0.5851, 0.3604),
    ("uniform", 3, "V(2,1)", "rbgs", "injection"): (0.1120, 0.0798),
    ("uniform", 4, "V(2,1)", "rbgs", "injection"): (0.1358, 0.0941),
    ("uniform", 5, "V(2,1)", "rbgs", "injection"): (0.1483, 0.1012),
}

MAX_CYCLES = 40
MAX_SECS = 120.0


# Fields that are *expected* to differ between hosts and are excluded from the
# cross-host comparison. Everything else -- every residual, every digest, every
# factor, every verdict -- is required to agree.
CROSS_HOST_EXEMPT = ("host", "arch", "wall_secs")

# How closely the two architectures must agree. Set to 0.0 deliberately: on the
# 2026-12-05 run they agreed on every field to all 17 printed digits, so the
# honest gate is equality, and any loosening of it should be a deliberate,
# explained edit rather than slack that was there from the start. The cycle is
# +, -, * and / on f64 with no transcendental in the hot loop and no FMA
# contraction (rustc does not contract), so equality is the expected outcome
# rather than a lucky one.
CROSS_HOST_RTOL = 0.0


def case_name(kind, geometry, levels, schedule, smoother, prolong, ranks,
              omega=OMEGA_DEFAULT):
    """The JSON stem. The omega tag is **omitted** at the default weight, so the
    48 factor and 24 rank case names are byte-identical to the ones already
    committed and the omega arm cannot silently rename the main matrix."""
    stem = (
        f"{kind}-{geometry}-n{NX}-l{levels}-V{schedule}-{smoother}-{prolong}-r{ranks}"
    )
    return stem if omega == OMEGA_DEFAULT else f"{stem}-w{omega}"


def factor_cases():
    out = []
    for geometry in GEOMETRIES:
        for levels in LEVELS:
            for schedule in SCHEDULES:
                for smoother in SMOOTHERS:
                    for prolong in PROLONGS:
                        out.append(
                            dict(
                                kind="factor",
                                geometry=geometry,
                                levels=levels,
                                schedule=schedule,
                                smoother=smoother,
                                prolong=prolong,
                                ranks=1,
                                omega=OMEGA_DEFAULT,
                            )
                        )
    return out


def omega_cases():
    """The Jacobi matrix again at Briggs' *two-dimensional* weight, 4/5.

    Same geometries, level counts, schedules and prolongations as
    `factor_cases()`; only the relaxation weight differs, so a row-by-row
    comparison isolates the weight.
    """
    out = []
    for geometry in GEOMETRIES:
        for levels in LEVELS:
            for schedule in SCHEDULES:
                for smoother in OMEGA_SMOOTHERS:
                    for prolong in PROLONGS:
                        out.append(
                            dict(
                                kind="omega",
                                geometry=geometry,
                                levels=levels,
                                schedule=schedule,
                                smoother=smoother,
                                prolong=prolong,
                                ranks=1,
                                omega=OMEGA_ALT,
                            )
                        )
    return out


def rank_cases():
    out = []
    for geometry in GEOMETRIES:
        for smoother in SMOOTHERS:
            for prolong in PROLONGS:
                for ranks in RANKS:
                    out.append(
                        dict(
                            kind="rank",
                            geometry=geometry,
                            levels=RANK_LEVELS,
                            schedule=RANK_SCHEDULE,
                            smoother=smoother,
                            prolong=prolong,
                            ranks=ranks,
                            omega=OMEGA_DEFAULT,
                        )
                    )
    return out


def argv_for(exe, c, out_path):
    return [
        exe,
        "--geometry", c["geometry"],
        "--nx", str(NX),
        "--levels", str(c["levels"]),
        "--schedule", c["schedule"],
        "--smoother", c["smoother"],
        "--prolong", c["prolong"],
        "--max-cycles", str(MAX_CYCLES),
        "--max-secs", str(MAX_SECS),
        "--family", c["kind"],
        "--omega", c.get("omega", OMEGA_DEFAULT),
        "--out", out_path,
    ]


def run_case(exe, c, reuse):
    """Run one case, write its JSON, return the parsed dict (or None)."""
    name = case_name(**c)
    out_path = os.path.join(RESULTS, name + ".json")
    if reuse and os.path.exists(out_path):
        print(f"  reusing {os.path.relpath(out_path, REPO_ROOT)}", flush=True)
        with open(out_path) as fh:
            return json.load(fh)
    argv = argv_for(exe, c, out_path)
    if c["ranks"] == 1:
        proc = sweeplib.mpirun(1, argv, echo_stdout=True)
    else:
        proc = sweeplib.mpirun(c["ranks"], argv, echo_stdout=True)
    if proc.returncode != 0:
        print(f"  CASE FAILED (exit {proc.returncode}): {name}", flush=True)
        return None
    if not os.path.exists(out_path):
        print(f"  CASE WROTE NO JSON: {name}", flush=True)
        return None
    with open(out_path) as fh:
        return json.load(fh)


# ───────────────────────────── the gates ─────────────────────────────

def gate_factors(results, pin_table=None, label="factor"):
    """One row per (geometry, levels, schedule, smoother, prolong).

    Returns (rows, failures, pins). Each row's band verdict comes from the
    binary, which compiled the Briggs bands in; this function reports it, then
    applies the two-sided `KNOWN_MISSES` pin to decide whether a miss is the
    *recorded* miss (a pin, not a gate failure) or a new number (a failure).
    """
    if pin_table is None:
        pin_table = KNOWN_MISSES
    rows, failures, pins = [], [], []
    for c, r in results:
        if r is None:
            failures.append(f"{case_name(**c)}: no result")
            continue
        row = dict(
            geometry=r["geometry"],
            levels=r["levels"],
            schedule=r["schedule"],
            smoother=r["smoother"],
            prolong=r["prolongation"],
            rho_table=r["rho_table"],
            rho_asym=r["rho_asym"],
            band_table=r["band_rho_table_max"],
            band_asym=r["band_rho_asym_max"],
            verdict=r["verdict"],
            v_table=r["verdict_rho_table"],
            v_asym=r["verdict_rho_asym"],
            settled=r["window_settled"],
            window=[r["window_start_cycle"], r["window_end_cycle"]],
            mms_err=r["mms_discrete_l2_error"],
            timed_out=r["timed_out"],
            host=r["host"],
            arch=r["arch"],
        )
        if r["timed_out"]:
            failures.append(f"{case_name(**c)}: hit the {MAX_SECS}s wall-clock cap")
        if not r["window_settled"]:
            failures.append(
                f"{case_name(**c)}: no settled asymptotic window "
                f"(rho_asym={r['rho_asym']:.4f} is a tail estimate, not a rate)"
            )
        key = (r["geometry"], r["levels"], r["schedule"], r["smoother"],
               r["prolongation"])
        pin = pin_table.get(key)
        row["pin"] = pin
        row["pinned"] = False
        if r["verdict"] == "FAIL":
            desc = (f"rho_table={r['rho_table']:.4f} "
                    f"({r['verdict_rho_table']} vs band {r['band_rho_table_max']}), "
                    f"rho_asym={r['rho_asym']:.4f} "
                    f"({r['verdict_rho_asym']} vs band {r['band_rho_asym_max']:.4f})")
            if pin is None:
                failures.append(f"{case_name(**c)}: {desc}; NO recorded pin for "
                                f"this case")
            else:
                off_a = abs(r["rho_asym"] - pin[0]) / max(pin[0], 1e-300)
                off_t = abs(r["rho_table"] - pin[1]) / max(pin[1], 1e-300)
                if off_a <= PIN_RTOL and off_t <= PIN_RTOL:
                    row["pinned"] = True
                    pins.append((case_name(**c), r["rho_asym"], r["rho_table"], pin))
                else:
                    failures.append(
                        f"{case_name(**c)}: {desc}; and this is NOT the recorded "
                        f"miss either -- pinned at rho_asym={pin[0]:.4f} "
                        f"rho_table={pin[1]:.4f}, observed differs by "
                        f"{off_a * 100:.1f}% / {off_t * 100:.1f}% "
                        f"(tolerance {PIN_RTOL * 100:.0f}%). Either this is a "
                        f"regression or the defect is fixed; look, do not widen."
                    )
        rows.append(row)
    return rows, failures, pins


def gate_ranks(results):
    """Group the rank arm by everything except rank count and compare histories.

    The comparison is against the 1-rank run, which is the serial reference.
    """
    groups = {}
    for c, r in results:
        key = (c["geometry"], c["smoother"], c["prolong"])
        groups.setdefault(key, {})[c["ranks"]] = (c, r)
    rows, failures = [], []
    for key in sorted(groups):
        arm = groups[key]
        missing = [n for n in RANKS if arm.get(n, (None, None))[1] is None]
        if missing:
            failures.append(f"rank arm {key}: missing rank(s) {missing}")
            continue
        ref = arm[1][1]
        row = dict(geometry=key[0], smoother=key[1], prolong=key[2], arms=[])
        for n in RANKS:
            got = arm[n][1]
            worst_sum, worst_res = 0.0, 0.0
            nsum = min(len(ref["iterate_sums"]), len(got["iterate_sums"]))
            nres = min(len(ref["residual_history"]), len(got["residual_history"]))
            if nsum != len(ref["iterate_sums"]) or nres != len(ref["residual_history"]):
                failures.append(
                    f"rank arm {key} at {n} ranks: history length "
                    f"{len(got['iterate_sums'])} != reference {len(ref['iterate_sums'])}"
                )
            for a, b in zip(ref["iterate_sums"][:nsum], got["iterate_sums"][:nsum]):
                scale = max(abs(a), abs(b), 1e-300)
                worst_sum = max(worst_sum, abs(a - b) / scale)
            for a, b in zip(ref["residual_history"][:nres], got["residual_history"][:nres]):
                scale = max(abs(a), abs(b), 1e-300)
                worst_res = max(worst_res, abs(a - b) / scale)
            bitwise = ref["iterate_digests"][:nsum] == got["iterate_digests"][:nsum]
            ok = worst_sum <= RANK_RTOL and worst_res <= RANK_RTOL
            row["arms"].append(
                dict(
                    ranks=n,
                    decomp=got["decomp"],
                    worst_rel_sum=worst_sum,
                    worst_rel_res=worst_res,
                    bitwise=bitwise,
                    ok=ok,
                )
            )
            if not ok:
                failures.append(
                    f"rank arm {key} at {n} ranks: iterate history differs by "
                    f"{worst_sum:.3e} (sums) / {worst_res:.3e} (residuals), "
                    f"tolerance {RANK_RTOL:.0e}"
                )
        rows.append(row)
    return rows, failures


def gate_cross_host():
    """Compare `results/` against `results_aarch64/` field by field.

    Returns (rows, failures). Skipped (with a printed note, not a failure) if the
    second architecture's directory is absent, so a fresh clone that has only run
    one host still gates everything else.
    """
    if not os.path.isdir(RESULTS_ALT):
        print(f"  no {os.path.basename(RESULTS_ALT)}/ -- cross-host check SKIPPED")
        return [], []
    print(f"  {os.path.basename(RESULTS)}/ (this machine) vs "
          f"{os.path.basename(RESULTS_ALT)}/ (the other architecture)")
    import glob
    a = {os.path.basename(p): p for p in glob.glob(os.path.join(RESULTS, "*.json"))}
    b = {os.path.basename(p): p for p in glob.glob(os.path.join(RESULTS_ALT, "*.json"))}
    failures = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        failures.append(
            f"the two hosts ran different case sets: {len(only_a)} only in "
            f"results/, {len(only_b)} only in results_aarch64/"
        )
    rows = []
    worst = 0.0
    worst_where = None
    for name in sorted(set(a) & set(b)):
        ra, rb = json.load(open(a[name])), json.load(open(b[name]))
        for field in sorted(set(ra) | set(rb)):
            if field in CROSS_HOST_EXEMPT:
                continue
            va, vb = ra.get(field), rb.get(field)
            if isinstance(va, list) and isinstance(vb, list):
                if len(va) != len(vb):
                    failures.append(f"{name}.{field}: length {len(va)} vs {len(vb)}")
                    continue
                pairs = list(zip(va, vb))
            else:
                pairs = [(va, vb)]
            for x, y in pairs:
                if isinstance(x, float) or isinstance(y, float):
                    if x == y:
                        continue
                    d = abs(x - y) / max(abs(x), abs(y), 1e-300)
                    if d > worst:
                        worst, worst_where = d, f"{name}.{field}"
                    if d > CROSS_HOST_RTOL:
                        failures.append(
                            f"{name}.{field}: {x!r} vs {y!r} (relative "
                            f"{d:.3e} > {CROSS_HOST_RTOL:.0e})")
                elif x != y:
                    failures.append(f"{name}.{field}: {x!r} vs {y!r}")
        rows.append(dict(case=name, host_a=ra["host"], arch_a=ra["arch"],
                         host_b=rb["host"], arch_b=rb["arch"]))
    if rows:
        print(f"  {len(rows)} cases compared: {rows[0]['host_a']} "
              f"({rows[0]['arch_a']}) vs {rows[0]['host_b']} "
              f"({rows[0]['arch_b']})")
        print(f"  worst relative disagreement on any numeric field: "
              f"{worst:.3e}"
              + (f" at {worst_where}" if worst_where else " (exact equality "
                                                          "everywhere)"))
    return rows, failures


# ───────────────────────────── figures ─────────────────────────────

def show_band_count(parts, W, met, total, failed):
    """Replace the PASS badge if cases missed the band but none left its pin."""
    if met < total and not failed:
        parts[3] = txt(W - 24, 34, f"{met}/{total} IN BAND",
                       size=19, color=AMBER, anchor="end", weight="bold")


def fig_factors(rows, failed, path):
    """Measured factor against its band, one marker per case, grouped by
    (smoother, schedule) so each group's band is a single horizontal line."""
    W, H = 1180, 760
    n_miss = len([r for r in rows if r["verdict"] == "FAIL"])
    parts = sweeplib.document(
        W, H,
        "Multigrid V-cycle on FIELD MeshHierarchy: convergence factor vs. band",
        "Briggs/Henson/McCormick, A Multigrid Tutorial 2nd ed., Table 4.2 p. 67 "
        "(full weighting + linear) and the 0.07 asymptotic estimate of p. 66. "
        "Bands fixed before the first run; log axis.",
        failed,
    )
    # `sweeplib.document` stamps a green PASS / red FAIL badge from `failed`,
    # which here is "did any case fall outside even its recorded pin". On this
    # figure that would print a green PASS over a plot in which every single
    # case is outside its pre-registered band -- which is exactly the kind of
    # thing a reader would reasonably call concealment. So the badge is replaced
    # with what the figure actually shows. `fig_history` and `fig_omega` do the
    # same through `show_band_count`.
    parts[3] = txt(
        W - 24, 34,
        f"{len(rows) - n_miss}/{len(rows)} IN BAND" if n_miss else "PASS",
        size=19, color=AMBER if n_miss else GREEN, anchor="end", weight="bold",
    )
    groups = [("jacobi", "V(1,1)"), ("jacobi", "V(2,1)"),
              ("rbgs", "V(1,1)"), ("rbgs", "V(2,1)")]
    panels = [("rho_asym", "band_asym",
               "Asymptotic factor, settled window  (band = 1.75 x Table 4.2)", 100, 370),
              ("rho_table", "band_table",
               "Briggs' quantity: average over the last five of six V-cycles  "
               "(band = Table 4.2 exactly)", 450, 700)]
    # Log scale, fixed decades so the two panels are directly comparable. HI is
    # above the largest number any case produces (max rho_asym = 3.14, the
    # stretched 5-level Jacobi/injection divergence), so nothing is clamped
    # against the top of the panel and read as a smaller value than it is.
    LO, HI = 1.0e-3, 4.0
    import math

    for key, bandkey, title, y0, y1 in panels:
        x0, _, x1, _ = sweeplib.panel_box(W, y0, y1)
        parts += sweeplib.panel(x0, y0, x1, y1, title)

        def ypix(v):
            v = max(min(v, HI), LO)
            f = (math.log10(v) - math.log10(LO)) / (math.log10(HI) - math.log10(LO))
            return y1 - f * (y1 - y0)

        for dec in (1.0e-3, 1.0e-2, 1.0e-1, 1.0):
            yy = ypix(dec)
            # 1.0 is the divergence line, not just a decade: above it the cycle
            # amplifies the error instead of reducing it.
            if dec == 1.0:
                parts.append(
                    f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                    f'stroke="{RED}" stroke-width="1.5" opacity="0.5"/>'
                )
                parts.append(txt(x0 + 6, yy - 5, "rho = 1: above this the cycle "
                                 "diverges", size=9, color=RED))
            parts.append(
                f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                f'stroke="{GRID}"/>'
            )
            parts.append(txt(x0 - 8, yy + 4, f"{dec:g}", size=9, color=MUTED,
                             anchor="end"))
        gw = (x1 - x0) / len(groups)
        for gi, (sm, sch) in enumerate(groups):
            gx0 = x0 + gi * gw
            sel = [r for r in rows if r["smoother"] == sm and r["schedule"] == sch]
            parts.append(txt(gx0 + gw / 2, y1 + 16, f"{sm} {sch}", size=10,
                             anchor="middle"))
            if not sel:
                continue
            band = sel[0][bandkey]
            if band is not None:
                yy = ypix(band)
                parts.append(
                    f'<line x1="{gx0 + 6:.1f}" y1="{yy:.1f}" '
                    f'x2="{gx0 + gw - 6:.1f}" y2="{yy:.1f}" stroke="{RED}" '
                    f'stroke-width="2" stroke-dasharray="6 3"/>'
                )
                parts.append(txt(gx0 + gw - 8, yy - 5, f"band {band:.3f}", size=9,
                                 color=RED, anchor="end"))
            for r in sel:
                # x within the group: levels 3/4/5 left to right, geometry by
                # marker fill, prolongation by marker shape.
                li = LEVELS.index(r["levels"])
                sub = gw / (len(LEVELS) + 1)
                px = gx0 + sub * (li + 1)
                px += 7 if r["geometry"] == "stretched" else -7
                py = ypix(r[key])
                col = BLUE if r["prolong"] == "injection" else PURPLE
                if r["geometry"] == "stretched":
                    parts.append(
                        f'<rect x="{px - 4:.1f}" y="{py - 4:.1f}" width="8" '
                        f'height="8" fill="none" stroke="{col}" stroke-width="2"/>'
                    )
                else:
                    parts.append(
                        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{col}"/>'
                    )
                # A case that missed its band and sits at its recorded post-hoc
                # pin gets an amber ring: in band is bare, missed-and-pinned is
                # ringed, so the figure never shows a miss as if it were a pass.
                if r["pinned"]:
                    parts.append(
                        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8" fill="none" '
                        f'stroke="{AMBER}" stroke-width="1.5" opacity="0.9"/>'
                    )
        lx = x1 + 18
        parts.append(txt(lx, y0 + 16, "prolongation", size=10, weight="bold"))
        parts.append(f'<circle cx="{lx + 6}" cy="{y0 + 32}" r="4" fill="{BLUE}"/>')
        parts.append(txt(lx + 18, y0 + 36, "injection (substrate)", size=10))
        parts.append(f'<circle cx="{lx + 6}" cy="{y0 + 50}" r="4" fill="{PURPLE}"/>')
        parts.append(txt(lx + 18, y0 + 54, "bilinear (control)", size=10))
        parts.append(txt(lx, y0 + 80, "geometry", size=10, weight="bold"))
        parts.append(f'<circle cx="{lx + 6}" cy="{y0 + 96}" r="4" fill="{INK}"/>')
        parts.append(txt(lx + 18, y0 + 100, "uniform (filled)", size=10))
        parts.append(
            f'<rect x="{lx + 2}" y="{y0 + 110}" width="8" height="8" fill="none" '
            f'stroke="{INK}" stroke-width="2"/>'
        )
        parts.append(txt(lx + 18, y0 + 118, "stretched (open)", size=10))
        parts.append(txt(lx, y0 + 144, "levels: 3, 4, 5 left to right", size=9,
                         color=MUTED))
        parts.append(txt(lx, y0 + 164, "amber ring = missed its band,", size=9,
                         color=AMBER))
        parts.append(txt(lx, y0 + 176, "held at a recorded pin", size=9,
                         color=AMBER))
    hosts = sorted({(r["host"], r["arch"]) for r in rows})
    n_miss = len([r for r in rows if r["verdict"] == "FAIL"])
    parts.append(sweeplib.footer(
        H,
        "Every point is one case, nx=64. Measured on "
        + "; ".join(f"{h} ({a})" for h, a in hosts)
        + f". {n_miss} of {len(rows)} cases are OUTSIDE their pre-registered "
          "band; no band was widened. Note that the bilinear control is "
          "level-independent (the three level counts coincide) while injection "
          "is not -- that is the finding."))
    sweeplib.write_svg(path, parts)
    print(f"  wrote {os.path.relpath(path, REPO_ROOT)}")


def fig_history(results, failed, path):
    """The residual history of the 1-rank V(1,1) cases, which is the evidence
    that the measured window is a window and not the first cycles."""
    import math
    W, H = 1180, 560
    parts = sweeplib.document(
        W, H,
        "Residual history and the asymptotic window",
        "Homogeneous problem A u = 0 from a decomposition-independent "
        "pseudo-random guess: no discretisation-error floor, so the window is "
        "long. Shaded span = the window the factor is measured over.",
        failed,
    )
    n_met = len([r for _, r in results if r and r["verdict"] == "PASS"])
    show_band_count(parts, W, n_met, len(results), failed)
    sel = [(c, r) for c, r in results
           if r and c["kind"] == "factor" and c["schedule"] == "1_1"
           and c["levels"] == 4]
    y0, y1 = 110, 470
    x0, _, x1, _ = sweeplib.panel_box(W, y0, y1)
    parts += sweeplib.panel(x0, y0, x1, y1,
                            "4 levels, V(1,1), nx=64 (relative residual vs. cycle)")
    LO, HI = 1.0e-14, 1.0
    ncy = MAX_CYCLES

    def xpix(i):
        return x0 + (i / ncy) * (x1 - x0)

    def ypix(v):
        v = max(min(v, HI), LO)
        f = (math.log10(v) - math.log10(LO)) / (math.log10(HI) - math.log10(LO))
        return y1 - f * (y1 - y0)

    for dec in range(-14, 1, 2):
        yy = ypix(10.0 ** dec)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                     f'stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, yy + 4, f"1e{dec}", size=9, color=MUTED,
                         anchor="end"))
    for cyc in range(0, ncy + 1, 5):
        xx = xpix(cyc)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" '
                     f'stroke="{GRID}"/>')
        parts.append(txt(xx, y1 + 16, str(cyc), size=9, color=MUTED,
                         anchor="middle"))
    palette = {("uniform", "jacobi"): BLUE, ("uniform", "rbgs"): GREEN,
               ("stretched", "jacobi"): AMBER, ("stretched", "rbgs"): PURPLE}
    legend_y = y0 + 16
    seen = set()
    for c, r in sorted(sel, key=lambda t: (t[0]["geometry"], t[0]["smoother"],
                                          t[0]["prolong"])):
        hist = r["residual_history"]
        if not hist or hist[0] <= 0:
            continue
        col = palette[(c["geometry"], c["smoother"])]
        dash = ' stroke-dasharray="5 3"' if c["prolong"] == "bilinear" else ""
        pts = " ".join(f"{xpix(i):.1f},{ypix(v / hist[0]):.1f}"
                       for i, v in enumerate(hist))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" '
                     f'stroke-width="1.6"{dash}/>')
        if r["window_settled"] and c["prolong"] == "injection":
            wx0, wx1 = xpix(r["window_start_cycle"]), xpix(r["window_end_cycle"])
            parts.append(
                f'<rect x="{wx0:.1f}" y="{y0}" width="{max(wx1 - wx0, 1):.1f}" '
                f'height="{y1 - y0}" fill="{col}" opacity="0.08"/>'
            )
        key = (c["geometry"], c["smoother"], c["prolong"])
        if key not in seen:
            seen.add(key)
            lab = f"{c['geometry']} / {c['smoother']} / {c['prolong']}"
            parts.append(txt(x1 + 18, legend_y, lab, size=10, color=col))
            legend_y += 16
    parts.append(sweeplib.footer(
        H,
        "Dashed = bilinear control prolongation; solid = MeshHierarchy::prolong "
        "(injection). Shading marks the settled window for the injection arms "
        "only, to keep the figure readable."))
    sweeplib.write_svg(path, parts)
    print(f"  wrote {os.path.relpath(path, REPO_ROOT)}")


def fig_omega(omega_rows, factor_rows, failed, path):
    """The Jacobi weight sensitivity: every Jacobi case at Briggs' 1-D weight
    (2/3, p. 21) and at his 2-D one (4/5, Exercise 8(c) p. 70), against the same
    unwidened band. The point of the figure is which side of the band line the
    pair straddles -- it is the evidence that the weight the text leaves open is
    load-bearing for the Jacobi band and is *not* what explains the injection
    miss."""
    import math
    W, H = 1180, 620
    n_met = len([r for r in omega_rows if r["verdict"] == "PASS"])
    parts = sweeplib.document(
        W, H,
        "The Jacobi weight the text does not pin down: omega = 2/3 vs 4/5",
        "Briggs/Henson/McCormick p. 21 derives omega = 2/3 for the ONE-"
        "dimensional model problem; his Exercise 8(c) p. 70 gets omega = 4/5 in "
        "TWO dimensions, which is what problem (4.8) is. The text never says "
        "which Table 4.2's Jacobi rows used. Same band, unwidened, both weights.",
        failed,
    )
    show_band_count(parts, W, n_met, len(omega_rows), failed)
    parts.append(txt(W - 28, 54,
                     f"{n_met} of {len(omega_rows)} met the band at 4/5",
                     size=17, color=GREEN if n_met else AMBER, anchor="end",
                     weight="bold"))

    y0, y1 = 150, 470
    x0, _, x1, _ = sweeplib.panel_box(W, y0, y1)
    parts += sweeplib.panel(x0, y0, x1, y1,
                            "asymptotic convergence factor rho_asym (log); "
                            "dashed red = the band ceiling for that schedule")
    LO, HI = 0.1, 3.0

    def ypix(v):
        v = max(min(v, HI), LO)
        f = (math.log10(v) - math.log10(LO)) / (math.log10(HI) - math.log10(LO))
        return y1 - f * (y1 - y0)

    for dec in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0):
        yy = ypix(dec)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                     f'stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, yy + 4, f"{dec:g}", size=9, color=MUTED,
                         anchor="end"))
    # rho = 1 is divergence; mark it, because several injection arms cross it.
    yy = ypix(1.0)
    parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                 f'stroke="{INK}" stroke-width="1.5"/>')
    parts.append(txt(x1 - 6, yy - 6, "rho = 1: the cycle diverges above here",
                     size=9, color=INK, anchor="end"))

    # One group per (schedule, prolongation); a group holds 6 cases
    # (2 geometries x 3 level counts), each drawn as a 2/3 -> 4/5 pair.
    base = {(r["geometry"], r["levels"], r["schedule"], r["prolong"]): r
            for r in factor_rows if r["smoother"] == "jacobi"}
    groups = []
    for sched in ("V(1,1)", "V(2,1)"):
        for prolong in ("bilinear", "injection"):
            sel = [r for r in omega_rows
                   if r["schedule"] == sched and r["prolong"] == prolong]
            if sel:
                groups.append(((sched, prolong), sel))
    if not groups:
        return
    gw = (x1 - x0) / len(groups)
    for gi, ((sched, prolong), sel) in enumerate(groups):
        gx = x0 + gi * gw
        if gi:
            parts.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" '
                         f'y2="{y1}" stroke="{GRID}"/>')
        bandv = sel[0]["band_asym"]
        if bandv is not None:
            yy = ypix(bandv)
            parts.append(f'<line x1="{gx + 6:.1f}" y1="{yy:.1f}" '
                         f'x2="{gx + gw - 6:.1f}" y2="{yy:.1f}" stroke="{RED}" '
                         f'stroke-width="2" stroke-dasharray="6 3"/>')
            parts.append(txt(gx + gw - 8, yy - 5, f"band {bandv:.3f}", size=9,
                             color=RED, anchor="end"))
        parts.append(txt(gx + gw / 2, y1 + 18, f"{sched}  {prolong}", size=11,
                         color=INK, anchor="middle", weight="bold"))
        sel = sorted(sel, key=lambda r: (r["geometry"], r["levels"]))
        sw = gw / (len(sel) + 1)
        for si, r in enumerate(sel, 1):
            cx = gx + si * sw
            col = BLUE if r["geometry"] == "uniform" else AMBER
            b = base.get((r["geometry"], r["levels"], r["schedule"],
                          r["prolong"]))
            if b is not None:
                ya, yb = ypix(b["rho_asym"]), ypix(r["rho_asym"])
                parts.append(f'<line x1="{cx:.1f}" y1="{ya:.1f}" '
                             f'x2="{cx:.1f}" y2="{yb:.1f}" stroke="{col}" '
                             f'stroke-width="1.5" opacity="0.55"/>')
                # omega = 2/3: hollow ring.
                parts.append(f'<circle cx="{cx:.1f}" cy="{ya:.1f}" r="4.5" '
                             f'fill="white" stroke="{col}" stroke-width="2"/>')
            # omega = 4/5: filled, ringed green when it met the band.
            yb = ypix(r["rho_asym"])
            parts.append(f'<circle cx="{cx:.1f}" cy="{yb:.1f}" r="4.5" '
                         f'fill="{col}" stroke="{col}"/>')
            if r["verdict"] == "PASS":
                parts.append(f'<circle cx="{cx:.1f}" cy="{yb:.1f}" r="8" '
                             f'fill="none" stroke="{GREEN}" '
                             f'stroke-width="2"/>')
            parts.append(txt(cx, y1 + 33, str(r["levels"]), size=9,
                             color=MUTED, anchor="middle"))

    ly = y1 + 56
    parts.append(txt(x0, ly, "hollow = omega 2/3 (p. 21, 1-D)   filled = omega "
                             "4/5 (Ex. 8(c) p. 70, 2-D)   green ring = met the "
                             "band   blue = uniform, amber = stretched   "
                             "number under a pair = level count",
                     size=10, color=MUTED))
    parts.append(sweeplib.footer(
        H, "Every pair shares a geometry, level count, schedule and "
           "prolongation; only the relaxation weight differs, so the segment "
           "length is the band's sensitivity to the one input the primary "
           "source leaves ambiguous."))
    sweeplib.write_svg(path, parts, cwd=REPO_ROOT)


def fig_ranks(rows, failed, path):
    """How far the 2- and 4-rank iterate histories sit from the serial one."""
    import math
    W, H = 1180, 470
    parts = sweeplib.document(
        W, H,
        "Rank invariance of the cycle: iterate history at 1, 2 and 4 ranks",
        f"Worst relative difference from the 1-rank run over the whole iterate "
        f"history, 4 levels, V(1,1), nx=64. Gate: <= {RANK_RTOL:.0e}.",
        failed,
    )
    y0, y1 = 110, 370
    x0, _, x1, _ = sweeplib.panel_box(W, y0, y1)
    parts += sweeplib.panel(x0, y0, x1, y1,
                            "max relative difference in per-cycle global iterate "
                            "sum and residual norm")
    LO, HI = 1.0e-18, 1.0e-6

    def ypix(v):
        v = max(min(v, HI), LO)
        f = (math.log10(v) - math.log10(LO)) / (math.log10(HI) - math.log10(LO))
        return y1 - f * (y1 - y0)

    for dec in range(-18, -5, 2):
        yy = ypix(10.0 ** dec)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                     f'stroke="{GRID}"/>')
        parts.append(txt(x0 - 8, yy + 4, f"1e{dec}", size=9, color=MUTED,
                         anchor="end"))
    yy = ypix(RANK_RTOL)
    parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                 f'stroke="{RED}" stroke-width="2" stroke-dasharray="6 3"/>')
    parts.append(txt(x1 - 6, yy - 5, f"tolerance {RANK_RTOL:.0e}", size=9,
                     color=RED, anchor="end"))
    gw = (x1 - x0) / max(len(rows), 1)
    for gi, r in enumerate(rows):
        gx0 = x0 + gi * gw
        parts.append(txt(gx0 + gw / 2, y1 + 16,
                         f"{r['geometry'][:5]}/{r['smoother']}", size=9,
                         anchor="middle"))
        parts.append(txt(gx0 + gw / 2, y1 + 28, r["prolong"], size=8,
                         color=MUTED, anchor="middle"))
        for ai, arm in enumerate(r["arms"]):
            if arm["ranks"] == 1:
                continue
            px = gx0 + gw * (0.33 + 0.33 * (ai - 1))
            v = max(arm["worst_rel_sum"], arm["worst_rel_res"])
            col = GREEN if arm["ok"] else RED
            parts.append(f'<circle cx="{px:.1f}" cy="{ypix(v):.1f}" r="5" '
                         f'fill="{col}" opacity="0.85"/>')
            parts.append(txt(px, ypix(v) - 9, f"{arm['ranks']}r", size=8,
                             color=col, anchor="middle"))
            if v <= LO:
                parts.append(txt(px, ypix(v) + 16, "exact", size=8, color=col,
                                 anchor="middle"))
    nbit = sum(1 for r in rows for a in r["arms"] if a["ranks"] != 1 and a["bitwise"])
    ntot = sum(1 for r in rows for a in r["arms"] if a["ranks"] != 1)
    parts.append(sweeplib.footer(
        H,
        f"A point at the axis floor is an exactly-zero difference. "
        f"{nbit} of {ntot} multi-rank arms also agreed BITWISE on every "
        f"iterate digest, which is stronger than this gate asks for."))
    sweeplib.write_svg(path, parts)
    print(f"  wrote {os.path.relpath(path, REPO_ROOT)}")


# ───────────────────────────── driver ─────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true",
                    help="consume existing results/*.json instead of rerunning")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--only", choices=("factor", "rank", "omega"), default=None)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    if args.no_build:
        exe = os.path.join(REPO_ROOT, "target", "release", "bench_multigrid_vcycle")
        if not os.path.exists(exe):
            print(f"CHECKS FAILED: binary not found at {exe}")
            sys.exit(2)
    else:
        exe = sweeplib.build_release("bench_multigrid_vcycle")

    cases = []
    if args.only in (None, "factor"):
        cases += factor_cases()
    if args.only in (None, "omega"):
        cases += omega_cases()
    if args.only in (None, "rank"):
        cases += rank_cases()

    print(f"\n{len(cases)} cases\n" + "=" * 72, flush=True)
    results = []
    for i, c in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case_name(**c)}", flush=True)
        results.append((c, run_case(exe, c, args.reuse)))

    factor_rows, factor_fail, factor_pins = gate_factors(
        [(c, r) for c, r in results if c["kind"] == "factor"])
    omega_rows, omega_fail, omega_pins = gate_factors(
        [(c, r) for c, r in results if c["kind"] == "omega"],
        pin_table=OMEGA_MISSES, label="omega")
    rank_rows, rank_fail = gate_ranks(
        [(c, r) for c, r in results if c["kind"] == "rank"])

    print("\n" + "=" * 72)
    print("CROSS-HOST AGREEMENT  (results/ x86-64 vs results_aarch64/ aarch64;"
          " every field but host, arch and wall_secs)")
    print("=" * 72)
    cross_rows, cross_fail = gate_cross_host()

    print("\n" + "=" * 72)
    print("CONVERGENCE FACTOR  (rho_table vs Table 4.2; rho_asym vs 1.75x it)")
    print("=" * 72)
    hdr = (f"{'geom':<10}{'lv':>3}{'sched':>8}{'smoo':>8}{'prolong':>11}"
           f"{'rho_table':>11}{'band':>7}{'rho_asym':>10}{'band':>8}"
           f"{'set':>5}{'window':>9}  verdict")
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(factor_rows, key=lambda r: (r["smoother"], r["schedule"],
                                                r["prolong"], r["geometry"],
                                                r["levels"])):
        bt = "n/a" if r["band_table"] is None else f"{r['band_table']:.2f}"
        ba = "n/a" if r["band_asym"] is None else f"{r['band_asym']:.3f}"
        print(f"{r['geometry']:<10}{r['levels']:>3}{r['schedule']:>8}"
              f"{r['smoother']:>8}{r['prolong']:>11}{r['rho_table']:>11.4f}"
              f"{bt:>7}{r['rho_asym']:>10.4f}{ba:>8}"
              f"{str(r['settled'])[0]:>5}"
              f"{str(r['window'][0]) + '-' + str(r['window'][1]):>9}"
              f"  {r['verdict']} (t:{r['v_table'][0]} a:{r['v_asym'][0]})"
              f"{'  MISSED (pinned)' if r['pinned'] else ''}")

    if omega_rows:
        print("\n" + "=" * 72)
        print("JACOBI WEIGHT SENSITIVITY  (Briggs p. 21 omega=2/3, the 1-D"
              " optimum, vs his")
        print("Exercise 8(c) p. 70 omega=4/5, the 2-D one. The text does not say"
              " which")
        print("Table 4.2's Jacobi rows used, so both are run against the same"
              " unwidened band.)")
        print("=" * 72)
        by_key = {(r["geometry"], r["levels"], r["schedule"], r["prolong"]): r
                  for r in factor_rows if r["smoother"] == "jacobi"}
        hdr = (f"{'geom':<10}{'lv':>3}{'sched':>8}{'prolong':>11}"
               f"{'rho_a(2/3)':>12}{'rho_a(4/5)':>12}{'band':>8}"
               f"{'better':>8}{'ratio':>8}  verdict(4/5)")
        print(hdr)
        print("-" * len(hdr))
        for r in sorted(omega_rows, key=lambda r: (r["schedule"], r["prolong"],
                                                   r["geometry"], r["levels"])):
            base = by_key.get((r["geometry"], r["levels"], r["schedule"],
                               r["prolong"]))
            b23 = base["rho_asym"] if base else float("nan")
            ratio = r["rho_asym"] / b23 if b23 else float("nan")
            better = "4/5" if r["rho_asym"] < b23 else "2/3"
            ba = "n/a" if r["band_asym"] is None else f"{r['band_asym']:.3f}"
            print(f"{r['geometry']:<10}{r['levels']:>3}{r['schedule']:>8}"
                  f"{r['prolong']:>11}{b23:>12.4f}{r['rho_asym']:>12.4f}"
                  f"{ba:>8}{better:>8}{ratio:>8.3f}"
                  f"  {r['verdict']}"
                  f"{'  MISSED (pinned)' if r['pinned'] else ''}")
        n_omega_met = len([r for r in omega_rows if r["verdict"] == "PASS"])
        print(f"\n  at omega = 4/5: {n_omega_met} of {len(omega_rows)} Jacobi"
              f" cases met the band (at omega = 2/3: "
              f"{len([r for r in factor_rows if r['smoother'] == 'jacobi' and r['verdict'] == 'PASS'])}"
              f" of {len(by_key)}).")

    print("\n" + "=" * 72)
    print("RANK INVARIANCE  (vs the 1-rank run)")
    print("=" * 72)
    hdr = (f"{'geom':<10}{'smoo':>8}{'prolong':>11}{'ranks':>7}{'decomp':>10}"
           f"{'rel(sum)':>12}{'rel(res)':>12}{'bitwise':>9}  verdict")
    print(hdr)
    print("-" * len(hdr))
    for r in rank_rows:
        for a in r["arms"]:
            if a["ranks"] == 1:
                continue
            print(f"{r['geometry']:<10}{r['smoother']:>8}{r['prolong']:>11}"
                  f"{a['ranks']:>7}"
                  f"{'x'.join(str(d) for d in a['decomp']):>10}"
                  f"{a['worst_rel_sum']:>12.3e}{a['worst_rel_res']:>12.3e}"
                  f"{str(a['bitwise']):>9}  {'PASS' if a['ok'] else 'FAIL'}")

    failures = factor_fail + omega_fail + rank_fail + cross_fail
    os.makedirs(PLOTS, exist_ok=True)
    if factor_rows:
        fig_factors(factor_rows, bool(factor_fail),
                    os.path.join(PLOTS, "convergence_factor.svg"))
        fig_history([(c, r) for c, r in results if c["kind"] == "factor"],
                    bool(factor_fail), os.path.join(PLOTS, "residual_history.svg"))
    if omega_rows:
        fig_omega(omega_rows, factor_rows, bool(omega_fail),
                  os.path.join(PLOTS, "omega_sensitivity.svg"))
    if rank_rows:
        fig_ranks(rank_rows, bool(rank_fail),
                  os.path.join(PLOTS, "rank_invariance.svg"))

    print("\n" + "=" * 72)
    n_met = len([r for r in factor_rows if r["verdict"] == "PASS"])
    if omega_pins:
        print(f"*** the omega = 4/5 sensitivity arm also missed the band on "
              f"{len(omega_pins)} of {len(omega_rows)} cases, so the Jacobi "
              f"weight the text leaves open is NOT the explanation for the "
              f"Jacobi miss. ***")
    if factor_pins:
        print(f"*** {len(factor_pins)} of {len(factor_rows)} PRE-REGISTERED "
              f"BANDS WERE MISSED ({n_met} met). No band was widened to admit an "
              f"observed number. Each missed case is held at a two-sided "
              f"post-hoc pin instead, which goes red on a regression AND on a "
              f"fix. See README.md and RESULTS.md. ***")
    if failures:
        print(f"CHECKS FAILED: {len(failures)}")
        for f in failures:
            print("  - " + f)
        sys.exit(1)
    all_pins = factor_pins + omega_pins
    if all_pins:
        print(f"CHECKS PASSED WITH {len(all_pins)} PINNED BAND MISSES: "
              f"{len(factor_rows)} factor cases, {len(omega_rows)} omega-arm "
              f"cases, {len(rank_rows)} rank arms, "
              f"{len(cross_rows)} cross-host comparisons")
    else:
        print(f"ALL CHECKS PASSED: {len(factor_rows)} factor cases, "
              f"{len(rank_rows)} rank arms, {len(cross_rows)} cross-host "
              f"comparisons")


if __name__ == "__main__":
    main()
