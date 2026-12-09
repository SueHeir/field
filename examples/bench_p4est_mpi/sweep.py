#!/usr/bin/env python3
"""Gate the multi-rank p4est forest on its *real* result, over a rank ladder.

What this replaces, and why it moved
------------------------------------
This is `crates/field_p4est/tests/mpi_two_rank_gate.py`, moved into an
`examples/bench_<name>/` directory. The old file worked and was run by nothing:
CI discovers gates from the `[gate]` block of each `examples/*/bench.toml`
(`.github/scripts/registry.py gates`, one step in `.github/workflows/ci.yml`), and a
python script sitting next to a crate test has no fragment to be discovered
from. A worker reported that hole twice. A gate nobody runs cannot stop the
defect it was written for from coming back, so the gate is now an example.

Three things changed with the move, beyond the location:

  * **A ladder, not two rank counts.** `np = 1, 2, 3, 4, 6, 8` instead of
    `1, 2`, which is the same ladder `bench_halo_partition` runs on
    `UniformMesh`. 3 and 6 matter because they are not powers of two, so a
    partition cannot be "half of a half" of the forest.
  * **Values, not only bookkeeping.** The binary now fills owned cells from a
    rank-independent analytic function of cell centroid, runs
    `halo_exchange_forward`, `halo_exchange_forward_all` and
    `halo_exchange_reverse_all`, and reports the worst error and the bit-exact
    column counts. Before, nothing in this gate would have noticed an exchange
    that moved the wrong cell's number.
  * **WITHHELD rungs are recorded, not papered over.** A host that cannot place
    N ranks even with both over-subscribe spellings gets `WITHHELD np=N` with
    the launcher's own complaint quoted, and the band is *not* widened to
    accommodate it. `np = 1` and `np = 2` are mandatory: if either is withheld
    the gate fails, because then nothing cross-rank was proved at all.

What is gated
-------------
  1. **`mpirun`'s own exit code is 0, at every rung.** That is the defect this
     file exists for. A libtest binary from `field_p4est` passes every
     assertion on every rank and still makes `mpirun` exit 1, because
     `ForestGrid::new` calls `MPI_Init` and libtest ends the process without
     the matching `MPI_Finalize`; OpenMPI's `prterun` turns that into a
     non-zero job exit. `main.rs` here is a plain `[[bin]]` that owns `main`
     and finalizes on every rank, and this check is what keeps that true.
  2. **Every rank's own verdict.** The binary prints one `P4EST_MPI ... status=`
     line per rank; all of them must say `PASS`, and there must be exactly one
     per rank. A silent rank is a failure, not a pass -- which is what reading
     only `mpirun`'s exit code would make it.
  3. **Per-link sizes against p4est's own per-peer counts** -- not against each
     other. `HaloLink`'s doc comment in `field_core` says both cell lists have
     equal length; on a forest they do not, from np = 6 upward (measured: at
     np = 6 rank 3's link to rank 0 carries 53 sends and 42 recvs, and rank 0's
     link to rank 3 the mirror image). The exchange is still correct, and the
     value checks below prove it at every rung. `asym_links` is **reported**,
     because per-link asymmetry is a property of the partition rather than a
     defect; what is gated is that each link's recv count is exactly p4est's
     ghost count from that peer and its send count exactly p4est's mirror count
     to it, and that no peer p4est names is missing a link.
  4. **The rank-summed, partition-invariant quantities.** Local leaf volumes
     must sum to the domain volume, local leaf counts to p4est's own global
     leaf count, and the global leaf count must be *identical* at every rung:
     the same forest, however it is cut up. The halo plan's recv/send totals
     must match p4est's ghost/mirror counts, and above np = 1 both must be
     non-zero -- otherwise "the multi-rank path works" would be provable by a
     binary that never built a seam.
  5. **The halo moved the owner's numbers.** Every received ghost column must
     equal its owner's value within round-off (and is measured bit-exact);
     no ghost may still hold the prefill poison; no local cell may have been
     overwritten by a forward exchange; and every mirrored cell's reverse
     accumulation must equal its own value plus one contribution per link that
     mirrors it.

Stdlib only, like every other gate in this repo (`.github/scripts/sweeplib.py`). Run it
from anywhere:

    python3 examples/bench_p4est_mpi/sweep.py

or exactly as CI does:

    python3 .github/scripts/registry.py gates --only bench_p4est_mpi

It needs a p4est install the build script can find; `bench.toml` declares
`needs_p4est = true`, so the runner refuses rather than silently skipping
unless it is given `--allow-skip-p4est`. On elizabeth-hpc that means
`P4EST_PREFIX=$HOME/.local/p4est-validation`; on the Mac minis `~/compute/env.sh`
exports it already (p4est 2.8.7 under `~/compute/opt/p4est`), so a `mac-run`
command line needs nothing.
"""

from __future__ import annotations

import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))
import sweeplib  # noqa: E402  (after the sys.path fix-up)
from sweeplib import (  # noqa: E402
    AMBER,
    BLUE,
    GREEN,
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
    txt,
    write_svg,
)

PACKAGE = "bench_p4est_mpi"

# The forest in `main.rs`: 4x4x1 brick over [0,1]x[0,1]x[0,0.25].
DOMAIN_VOLUME = 0.25
VOLUME_TOL = 1e-9
CLOSURE_TOL = 1e-9
# Round-off band on the exchanged values, matching FWD_TOL / REV_TOL in main.rs.
VALUE_TOL = 1e-13

# The ladder. 1 and 2 are mandatory (see the module docstring); 3, 4, 6 and 8
# may be WITHHELD by a host that cannot place them.
RANK_LADDER = (1, 2, 3, 4, 6, 8)
MANDATORY_RANKS = (1, 2)

PLOT = os.path.join(SCRIPT_DIR, "plots", "p4est_mpi_ladder.svg")

failures: list[str] = []
withheld: list[tuple[int, str]] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  FAIL {msg}")


def withhold(nranks: int, why: str) -> None:
    withheld.append((nranks, why))
    print(f"  WITHHELD np={nranks}: {why}")


def run_at(exe: str, nranks: int):
    """Run one rung. Returns `(rows, status)` with status in PASS/FAIL/WITHHELD."""
    proc = mpirun(nranks, [exe], echo_stdout=True)
    print(f"  MPIRUN_EXIT_np{nranks}={proc.returncode}")
    rows = [kv(l) for l in proc.stdout.splitlines() if l.startswith("P4EST_MPI ")]

    # A launcher that refuses to place the ranks is a host limitation, not a
    # result. `sweeplib.mpirun` has already retried plain, `--oversubscribe`
    # and `--map-by :OVERSUBSCRIBE`; if it still complains about slots and the
    # binary never produced a single line, there is nothing to measure. This is
    # recorded as WITHHELD and the band is left exactly where it is.
    if sweeplib.launch_complaint(proc) and not rows:
        complaint = next(
            (
                l.strip()
                for l in (proc.stderr or "").splitlines()
                if any(c in l.lower() for c in sweeplib.LAUNCH_COMPLAINTS)
            ),
            "launcher declined to place the ranks",
        )
        if nranks in MANDATORY_RANKS:
            fail(
                f"np={nranks}: the launcher could not place {nranks} rank(s) "
                f"({complaint}). np={MANDATORY_RANKS} are mandatory: without them "
                f"nothing cross-rank is proved."
            )
            return rows, "FAIL"
        withhold(nranks, f"launcher could not place {nranks} ranks: {complaint}")
        return rows, "WITHHELD"

    # (1) the defect itself.
    #
    # The MPI_Finalize attribution is only made when the ranks actually ran and
    # reported: that defect's signature is *every rank passing* and `mpirun`
    # exiting non-zero anyway. With no `P4EST_MPI` line at all, nothing got far
    # enough to finalize anything and naming the defect would be a wrong
    # diagnosis -- measured, build-queue job 8425, 2026-12-05: a hostfile
    # carrying `max_slots` makes this OpenMPI 5.0.x `mpirun` *segfault*
    # (`returncode` -11) rather than decline the placement, and the old message
    # blamed that on the MPI_Finalize defect at all four rungs above np = 2.
    if proc.returncode != 0:
        if rows:
            fail(
                f"np={nranks}: mpirun exited {proc.returncode} though {len(rows)} rank(s) "
                f"reported; a green multi-rank run must exit 0 (this is the "
                f"MPI_Finalize defect this gate exists for)"
            )
        else:
            fail(
                f"np={nranks}: mpirun exited {proc.returncode} and no rank produced a "
                f"P4EST_MPI line, so nothing ran; this is not the MPI_Finalize defect "
                f"and not a placement refusal either (those are WITHHELD above) -- "
                f"check the launcher"
            )
    # (2) every rank's own verdict, and no missing ranks.
    if len(rows) != nranks:
        fail(f"np={nranks}: got {len(rows)} P4EST_MPI lines, expected {nranks}")
        return rows, "FAIL"
    if sorted(int(r["rank"]) for r in rows) != list(range(nranks)):
        fail(f"np={nranks}: ranks reported are {[r['rank'] for r in rows]}")
    for r in rows:
        if int(r["size"]) != nranks:
            fail(f"np={nranks}: rank {r['rank']} reports size={r['size']}")
        if r["status"] != "PASS":
            fail(f"np={nranks}: rank {r['rank']} reports status={r['status']}")
        if float(r["worst_closure"]) >= CLOSURE_TOL:
            fail(
                f"np={nranks}: rank {r['rank']} worst per-cell closure "
                f"{r['worst_closure']} >= {CLOSURE_TOL:g}"
            )
    return rows, ("FAIL" if failures else "PASS")


def gate_sums(nranks: int, rows: list[dict]) -> dict:
    """(3) and (4): the rank-summed quantities. Returns the per-np summary."""

    def total(key, cast=int):
        return sum(cast(r[key]) for r in rows)

    def worst(key):
        return max(float(r[key]) for r in rows)

    volume = total("local_volume", float)
    leaves = total("local_leaves")
    ghosts = total("ghosts")
    mirrors = total("mirrors")
    recv = total("recv_total")
    send = total("send_total")
    cf_faces = total("coarse_fine_faces")
    cross_rank = total("cross_rank_refinement_faces")
    links = total("links")
    asym = total("asym_links")

    fwd_checked = total("fwd_checked")
    fwd_bitexact = total("fwd_bitexact")
    fwd_unwritten = total("fwd_unwritten")
    fwd_clobbered = total("fwd_local_clobbered")
    fwd_err = worst("fwd_err")
    rev_accum = total("rev_accumulated")
    rev_mismatch = total("rev_mismatch")
    rev_err = worst("rev_err")
    spread = worst("ghost_spread")

    # ── the ownership directory, compared *between* processes ───────────────
    #
    # `main.rs` already checks, on every rank, the biconditional
    # `owner_rank_at(p) == Some(r)  <=>  rank r's find_leaf_at(p) is Some(_)`.
    # What a single process cannot check is that all of them name the *same*
    # owner for the same point: a directory that answered "me" everywhere would
    # satisfy the biconditional on no rank, but a directory that answered a
    # consistent lie would satisfy it on none either -- what it could do is
    # answer differently depending on who asks, which is exactly the shape of
    # the closed-boundary defect `main` fixed in `shim.c`. So the owners of the
    # 15 leaf-corner / face-centre probes are compared across ranks here.
    #
    # Carried over from `crates/field_p4est/tests/mpi_two_rank_gate.py`, which
    # this file replaces, and strengthened: that file ran at np = 1 and 2 only.
    owners_seen = {r["boundary_owners"] for r in rows}
    if len(owners_seen) != 1:
        per_rank = ", ".join(f"rank {r['rank']}→{r['boundary_owners']}" for r in rows)
        fail(
            f"np={nranks}: ranks disagree on the boundary-probe owners; "
            f"owner_rank_at must answer the same for a point whoever asks: {per_rank}"
        )
    else:
        owners = sorted(owners_seen)[0].split(",")
        if len(owners) != 15:
            fail(f"np={nranks}: expected 15 boundary-probe owners, got {len(owners)}")
        # Indices 0..13 are the 8 domain corners then the 6 face centres, in the
        # order `BOUNDARY_PROBES` lists them; index 14 is the domain centre.
        # Any probe on the domain's *upper* boundary (x=1, y=1 or z=0.25) lies
        # in no half-open leaf and must be `x`; every other must name a rank in
        # range. Hard-coded from that list rather than recomputed, so a change
        # to either side has to be made deliberately on both.
        upper = {1, 2, 3, 4, 5, 6, 7, 9, 11, 13}
        for i, o in enumerate(owners):
            if i in upper:
                if o != "x":
                    fail(
                        f"np={nranks}: upper-boundary probe #{i} claims owner {o}; "
                        f"half-open leaves contain no such point"
                    )
            elif not (o.isdigit() and 0 <= int(o) < nranks):
                fail(
                    f"np={nranks}: in-domain probe #{i} has owner {o!r}, "
                    f"expected a rank in 0..{nranks}"
                )

    globals_seen = {int(r["global_leaves"]) for r in rows}
    if len(globals_seen) != 1:
        fail(f"np={nranks}: ranks disagree on the global leaf count: {sorted(globals_seen)}")
    global_leaves = sorted(globals_seen)[0]

    if abs(volume - DOMAIN_VOLUME) >= VOLUME_TOL:
        fail(
            f"np={nranks}: Σ local volume {volume!r} differs from the domain volume "
            f"{DOMAIN_VOLUME} by {abs(volume - DOMAIN_VOLUME):.3e} >= {VOLUME_TOL:g}"
        )
    if leaves != global_leaves:
        fail(f"np={nranks}: Σ local leaves {leaves} != p4est global leaf count {global_leaves}")
    if recv != ghosts:
        fail(f"np={nranks}: Σ halo recv {recv} != Σ p4est ghosts {ghosts}")
    if send != mirrors:
        fail(f"np={nranks}: Σ halo send {send} != Σ p4est mirrors {mirrors}")
    if cf_faces <= 0:
        fail(f"np={nranks}: no coarse/fine faces; the refinement produced no AMR seam")

    # ── (4) the values ──────────────────────────────────────────────────────
    if fwd_err > VALUE_TOL:
        fail(
            f"np={nranks}: worst forward ghost value error {fwd_err:.3e} > {VALUE_TOL:g}; "
            f"the halo delivered a number that is not its owner's"
        )
    if rev_err > VALUE_TOL:
        fail(
            f"np={nranks}: worst reverse accumulation error {rev_err:.3e} > {VALUE_TOL:g}"
        )
    if fwd_unwritten:
        fail(
            f"np={nranks}: {fwd_unwritten} ghost column(s) still hold the prefill poison; "
            f"the forward exchange never wrote them"
        )
    if fwd_clobbered:
        fail(f"np={nranks}: {fwd_clobbered} local cell(s) overwritten by a forward exchange")
    if fwd_bitexact != fwd_checked:
        fail(
            f"np={nranks}: {fwd_checked - fwd_bitexact} of {fwd_checked} ghost column(s) "
            f"are not bit-exact (within the {VALUE_TOL:g} band, but the analytic field has "
            f"one evaluation site per cell, so exactness is the expected result -- see "
            f"README.md)"
        )
    if rev_mismatch:
        fail(f"np={nranks}: {rev_mismatch} local cell(s) hold a non-bit-exact reverse sum")

    if nranks == 1:
        if ghosts or mirrors:
            fail(f"np=1: cross-rank layer is not a no-op ({ghosts} ghosts, {mirrors} mirrors)")
        if fwd_checked or rev_accum:
            fail(
                f"np=1: the exchange had work to do ({fwd_checked} ghost columns, "
                f"{rev_accum} reverse accumulations); the serial path must be untouched"
            )
    else:
        if ghosts <= 0 or mirrors <= 0:
            fail(
                f"np={nranks}: no cross-rank ghost layer ({ghosts} ghosts, {mirrors} mirrors); "
                f"a multi-rank gate with no seam proves nothing"
            )
        if fwd_checked <= 0:
            fail(f"np={nranks}: no ghost column was checked; the value gate is vacuous here")
        if rev_accum <= 0:
            fail(f"np={nranks}: no local cell received a reverse contribution")
        if spread <= 0.0:
            fail(
                f"np={nranks}: the analytic field is constant over the ghosts "
                f"(spread {spread:.3e}); a permuted pairing would pass"
            )
        # `cross_rank_refinement_faces` is *reported*, not gated. p4est cuts the
        # forest at a Morton-order boundary, so whether that cut happens to fall
        # on a level change is a property of the partition, not of the code
        # under test. The benchmark that does gate a cross-rank *refinement*
        # seam tunes its forest for one: `examples/p4est_crossrank_halo`.

    print(
        f"  np={nranks}: leaves={leaves} (global {global_leaves}) volume={volume!r} "
        f"ghosts={ghosts} mirrors={mirrors} links={links} asym_links={asym} "
        f"coarse_fine_faces={cf_faces} cross_rank_refinement_faces={cross_rank}"
    )
    print(
        f"        values: fwd_checked={fwd_checked} bitexact={fwd_bitexact} "
        f"unwritten={fwd_unwritten} clobbered={fwd_clobbered} fwd_err={fwd_err:.3e} | "
        f"rev_accumulated={rev_accum} rev_mismatch={rev_mismatch} rev_err={rev_err:.3e} | "
        f"ghost_spread={spread:.6e}"
    )
    return {
        "nranks": nranks,
        "global_leaves": global_leaves,
        "leaves": leaves,
        "volume": volume,
        "ghosts": ghosts,
        "mirrors": mirrors,
        "links": links,
        "asym_links": asym,
        "coarse_fine_faces": cf_faces,
        "cross_rank_refinement_faces": cross_rank,
        "fwd_checked": fwd_checked,
        "fwd_bitexact": fwd_bitexact,
        "fwd_err": fwd_err,
        "rev_accumulated": rev_accum,
        "rev_err": rev_err,
        "spread": spread,
    }


# ────────────────────────────── the figure ──────────────────────────────

def draw(summaries: list[dict], failed: bool) -> None:
    """Three panels: the ladder's ghost/mirror counts, the value errors against
    the band, and the per-rung verdict strip including any WITHHELD rung."""
    W, H = 1000, 760
    parts = document(
        W, H,
        "field_p4est multi-rank forest: rank ladder + halo value exchange",
        "2256-leaf 4x4x1 brick forest, levels 1-3. One bar per rung; WITHHELD rungs are "
        "shown as such, not interpolated.",
        failed,
    )

    rungs = list(RANK_LADDER)
    withheld_n = {n for n, _ in withheld}
    by_n = {s["nranks"]: s for s in summaries}

    # ── panel 1: cross-rank surface per rung ───────────────────────────────
    x0, y0, x1, y1 = panel_box(W, 96, 300)
    parts += panel(x0, y0, x1, y1, "Cross-rank surface: Σ p4est ghosts = Σ halo recv (and mirrors)")
    gmax = max([s["ghosts"] for s in summaries] + [1])
    bw = (x1 - x0) / (len(rungs) * 1.6)
    for i, n in enumerate(rungs):
        cx = x0 + (i + 0.5) * (x1 - x0) / len(rungs)
        if n in withheld_n or n not in by_n:
            parts.append(txt(round(cx, 1), (y0 + y1) / 2, "WITHHELD", size=11, color=AMBER,
                             anchor="middle", weight="bold"))
            parts.append(txt(round(cx, 1), y1 + 16, f"np={n}", size=11, color=MUTED, anchor="middle"))
            continue
        s = by_n[n]
        h = (y1 - y0 - 10) * s["ghosts"] / gmax
        parts.append(
            f'<rect x="{cx - bw / 2:.1f}" y="{y1 - h:.1f}" width="{bw:.1f}" '
            f'height="{h:.1f}" fill="{BLUE}" opacity="0.85"/>'
        )
        parts.append(txt(round(cx, 1), round(y1 - h - 6, 1), str(s["ghosts"]), size=10, color=BLUE,
                         anchor="middle", weight="bold"))
        parts.append(txt(round(cx, 1), y1 + 16, f"np={n}", size=11, color=MUTED, anchor="middle"))
        parts.append(txt(round(cx, 1), y1 + 30, f"{s['links']} links", size=9, color=MUTED,
                         anchor="middle"))
    parts.append(txt(x1 + 14, y0 + 16, "Σ ghosts over ranks", size=10, color=BLUE))
    parts.append(txt(x1 + 14, y0 + 32, "= Σ halo recv (gated)", size=10, color=MUTED))
    parts.append(txt(x1 + 14, y0 + 48, "= Σ mirrors = Σ halo send", size=10, color=MUTED))
    parts.append(txt(x1 + 14, y0 + 72, "np=1 must be 0 (serial", size=10, color=MUTED))
    parts.append(txt(x1 + 14, y0 + 86, "path untouched)", size=10, color=MUTED))

    # ── panel 2: value errors vs the band ──────────────────────────────────
    x0, y0, x1, y1 = panel_box(W, 380, 560)
    parts += panel(x0, y0, x1, y1,
                   f"Halo value error per rung, against the {VALUE_TOL:g} round-off band")
    # Everything measures exactly 0, which a log axis cannot draw. Say so in
    # words rather than inventing a floor: a drawn 1e-18 would be a lie.
    band_y = y0 + 28
    parts.append(
        f'<line x1="{x0 + 10}" y1="{band_y}" x2="{x1 - 10}" y2="{band_y}" '
        f'stroke="{RED}" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )
    parts.append(txt(x0 + 14, band_y - 6, f"band: |error| <= {VALUE_TOL:g}", size=10, color=RED))
    zero_y = y1 - 40
    parts.append(
        f'<line x1="{x0 + 10}" y1="{zero_y}" x2="{x1 - 10}" y2="{zero_y}" '
        f'stroke="{GREEN}" stroke-width="1.5"/>'
    )
    parts.append(txt(x0 + 14, zero_y - 6, "measured: exactly 0 (bit-exact)", size=10,
                     color=GREEN))
    for i, n in enumerate(rungs):
        cx = x0 + (i + 0.5) * (x1 - x0) / len(rungs)
        if n in withheld_n or n not in by_n:
            parts.append(txt(round(cx, 1), zero_y, "—", size=13, color=AMBER, anchor="middle"))
            parts.append(txt(round(cx, 1), y1 - 10, f"np={n}", size=11, color=MUTED, anchor="middle"))
            continue
        s = by_n[n]
        col = GREEN if max(s["fwd_err"], s["rev_err"]) == 0.0 else AMBER
        parts.append(f'<circle cx="{cx:.1f}" cy="{zero_y}" r="5" fill="{col}"/>')
        parts.append(txt(round(cx, 1), y1 - 10, f"np={n}", size=11, color=MUTED, anchor="middle"))
        parts.append(txt(round(cx, 1), y1 - 24, f"{s['fwd_checked']} cols", size=9, color=PURPLE,
                         anchor="middle"))
    parts.append(txt(x1 + 14, y0 + 16, "forward: every ghost column", size=10, color=MUTED))
    parts.append(txt(x1 + 14, y0 + 30, "vs its owner's value", size=10, color=MUTED))
    parts.append(txt(x1 + 14, y0 + 50, "reverse: owner's own value +", size=10, color=MUTED))
    parts.append(txt(x1 + 14, y0 + 64, "one contribution per link", size=10, color=MUTED))
    parts.append(txt(x1 + 14, y0 + 84, "cols = ghost columns checked", size=10, color=PURPLE))

    # ── panel 3: the invariants, as a table ────────────────────────────────
    x0, y0, x1, y1 = panel_box(W, 630, 712)
    parts += panel(x0, y0, x1, y1, "Partition invariance across the ladder")
    leaf_set = sorted({s["global_leaves"] for s in summaries})
    vol_set = sorted({repr(s["volume"]) for s in summaries})
    lines = [
        f"global leaf count: {', '.join(str(v) for v in leaf_set)}"
        f"  ({'identical at every rung' if len(leaf_set) == 1 else 'DIFFERS'})",
        f"Σ local leaf volume: {', '.join(vol_set)}"
        f"  ({'identical' if len(vol_set) == 1 else 'DIFFERS'})",
        "rungs run: " + ", ".join(
            f"np={s['nranks']}" for s in summaries
        ) + ("" if not withheld else "   WITHHELD: " + ", ".join(
            f"np={n}" for n, _ in withheld
        )),
    ]
    for j, line in enumerate(lines):
        parts.append(txt(x0 + 12, y0 + 22 + 22 * j, line, size=11,
                         color=AMBER if "DIFFERS" in line else MUTED))

    parts.append(footer(
        H,
        "examples/bench_p4est_mpi — regenerate with python3 examples/bench_p4est_mpi/sweep.py. "
        "Bands and honest weaknesses: examples/bench_p4est_mpi/README.md and examples/VERIFICATION.md.",
    ))
    write_svg(PLOT, parts)


def main() -> int:
    exe = build_release(PACKAGE)
    summaries = []
    for nranks in RANK_LADDER:
        print(f"\n--- mpirun -np {nranks} ---")
        rows, status = run_at(exe, nranks)
        if status == "WITHHELD":
            continue
        if len(rows) == nranks:
            summaries.append(gate_sums(nranks, rows))

    # Partition invariance: the same forest, cut up differently.
    if len(summaries) >= 2:
        seen = {s["global_leaves"] for s in summaries}
        if len(seen) != 1:
            fail(
                "global leaf count depends on the rank count: "
                + ", ".join(f"np={s['nranks']}→{s['global_leaves']}" for s in summaries)
            )
        volumes = {repr(s["volume"]) for s in summaries}
        if len(volumes) != 1:
            fail(f"Σ local volume depends on the rank count: {sorted(volumes)}")
        # Coarse/fine face totals are comparable across rank counts only when no
        # coarse/fine face straddles a rank seam -- such a face is held by both
        # of its ranks and would be counted twice. That is exactly what
        # `cross_rank_refinement_faces == 0` says, so the check is made
        # conditional on it rather than assumed.
        if all(s["cross_rank_refinement_faces"] == 0 for s in summaries):
            cf = {s["coarse_fine_faces"] for s in summaries}
            if len(cf) != 1:
                fail(
                    "coarse/fine face total depends on the rank count with no "
                    "seam-straddling coarse/fine face: "
                    + ", ".join(
                        f"np={s['nranks']}→{s['coarse_fine_faces']}" for s in summaries
                    )
                )
        else:
            print(
                "  note: a coarse/fine face straddles a rank seam at some rung, so the "
                "coarse/fine face total is not compared across rank counts"
            )
    elif not failures:
        fail(
            f"only {len(summaries)} rung(s) produced a result; partition invariance "
            f"needs at least two"
        )

    if summaries:
        draw(summaries, bool(failures))

    print()
    for n, why in withheld:
        print(f"WITHHELD np={n}: {why}")
    print(
        "RESULT "
        + " ".join(
            f"np{s['nranks']}_leaves={s['global_leaves']} np{s['nranks']}_ghosts={s['ghosts']} "
            f"np{s['nranks']}_fwd_cols={s['fwd_checked']} np{s['nranks']}_fwd_err={s['fwd_err']:.3e} "
            f"np{s['nranks']}_rev_err={s['rev_err']:.3e}"
            for s in summaries
        )
        + f" rungs_run={len(summaries)} rungs_withheld={len(withheld)}"
        + f" checks_failed={len(failures)} status={'PASS' if not failures else 'FAIL'}"
    )
    if failures:
        print(f"CHECKS FAILED: {len(failures)} check(s)")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
