#!/usr/bin/env python3
"""Gate the multi-rank p4est test binary on its *real* result.

Why a script and not just `cargo test`
--------------------------------------
`tests/mpi_two_rank.rs` is the only test target in `field_p4est` that is
meaningful on more than one rank, and `cargo test` runs it on exactly one.
This script runs the same binary at every rank count in `RANK_COUNTS`
(`np = 1`, `2` and `4`) and gates four separate things:

  1. **`mpirun`'s own exit code is 0.** That is the defect this file exists
     for. A libtest binary from this crate passes every assertion on every
     rank and still makes `mpirun` exit 1, because `ForestGrid::new` calls
     `MPI_Init` and libtest ends the process without the matching
     `MPI_Finalize`; OpenMPI's `prterun` turns that into a non-zero job exit.
     `tests/mpi_two_rank.rs` uses `harness = false` so it can finalize, and
     this check is what keeps that true.
  2. **Every rank's own verdict.** The binary prints one `P4EST_MPI ... status=`
     line per rank; all of them must say `PASS`, and there must be exactly one
     per rank. A silent rank is a failure, not a pass -- which is what reading
     only `mpirun`'s exit code would make it.
  3. **Cross-rank agreement on the ownership directory.** Each rank prints the
     owner it computed for all eight domain corners and all six face centres as
     `boundary_owners=`; the lists must be **identical** on every rank. Each
     rank already checks its own answers against p4est's rank-local leaf search
     inside the binary, but only a comparison *between* processes can show that
     two ranks never claim the same point -- which is the failure mode that
     would route one coupled sample to two fluid ranks. There is no MPI binding
     in that test binary, so this is where it has to happen.
  4. **The rank-summed, partition-invariant quantities.** Local leaf volumes
     must sum to the domain volume, local leaf counts to p4est's own global
     leaf count, and the global leaf count must be *identical* at every rank
     count: the same forest, however it is cut up. The halo plan's recv/send
     totals must match p4est's ghost/mirror counts, and at np = 2 both must be
     non-zero -- otherwise "the multi-rank path works" would be provable by a
     binary that never built a seam.

Stdlib only, like every other gate in this repo. Run it from anywhere:

    python3 crates/field_p4est/tests/mpi_two_rank_gate.py

It needs a p4est install the build script can find (`P4EST_PREFIX=...` on
hosts where p4est is in a private directory -- see the repo README).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))

sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))
from sweeplib import kv, mpirun  # noqa: E402  (after the sys.path fix-up)

TEST_TARGET = "mpi_two_rank"
DOMAIN_VOLUME = 0.25
VOLUME_TOL = 1e-9
CLOSURE_TOL = 1e-9
# np = 4 is in the ladder for a measured reason, not for symmetry: it is the
# lowest rank count on this 4x4x1 brick at which p4est's bit-interleaved tree
# numbering puts a brick cell's Morton tree index on a different rank from the
# lexicographic one. `owner_rank_at` used to assume the lexicographic order and
# named the wrong rank for *strictly interior* points from here up (measured
# 2026-12-05; see examples/VERIFICATION.md). np = 1 and np = 2 cannot see it.
RANK_COUNTS = (1, 2, 4)
# Eight domain corners + six face centres, matching `BOUNDARY_PROBES` in
# tests/mpi_two_rank.rs.
BOUNDARY_PROBES = 14

failures: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  FAIL {msg}")


def build_test_binary() -> str:
    """`--no-run` build of the one test target, returning its executable path.

    The path is read out of cargo's own JSON artifact stream rather than
    guessed: a `harness = false` test binary lands in `target/release/deps/`
    under a hashed name, so there is nothing to guess.
    """
    cmd = [
        "cargo", "test", "--release", "-p", "field_p4est",
        "--test", TEST_TARGET, "--no-run",
        "--message-format=json-render-diagnostics",
    ]
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=REPO_ROOT, check=False, capture_output=True, text=True)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        print(f"CHECKS FAILED: building the {TEST_TARGET} test binary exited {proc.returncode}")
        sys.exit(2)
    exe = None
    for line in proc.stdout.splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        target = msg.get("target") or {}
        if (
            msg.get("reason") == "compiler-artifact"
            and target.get("name") == TEST_TARGET
            and "test" in (target.get("kind") or [])
            and msg.get("executable")
        ):
            exe = msg["executable"]
    if exe is None or not os.path.exists(exe):
        print(f"CHECKS FAILED: cargo reported no executable for test target {TEST_TARGET}")
        sys.exit(2)
    print(f"  test binary: {exe}")
    return exe


def run_at(exe: str, nranks: int) -> list[dict]:
    proc = mpirun(nranks, [exe], echo_stdout=True)
    print(f"  MPIRUN_EXIT_np{nranks}={proc.returncode}")
    # (1) the defect itself.
    if proc.returncode != 0:
        fail(
            f"np={nranks}: mpirun exited {proc.returncode}; a green multi-rank run "
            f"must exit 0 (this is the MPI_Finalize defect)"
        )
    rows = [kv(l) for l in proc.stdout.splitlines() if l.startswith("P4EST_MPI ")]
    # (2) every rank's own verdict, and no missing ranks.
    if len(rows) != nranks:
        fail(f"np={nranks}: got {len(rows)} P4EST_MPI lines, expected {nranks}")
        return rows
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
    gate_boundary_owners(nranks, rows)
    return rows


def gate_boundary_owners(nranks: int, rows: list[dict]) -> None:
    """(3) every rank must answer the same owner for every boundary probe.

    `boundary_owners` is a comma-separated list, one entry per probe, in the
    order the test binary declares: the eight domain corners first, then the six
    face centres. `x` means "no owner", which is what the half-open convention
    gives for a point on the domain's *upper* boundary.
    """
    if any("boundary_owners" not in r for r in rows):
        fail(f"np={nranks}: a rank printed no boundary_owners field")
        return
    lists = {r["rank"]: r["boundary_owners"].split(",") for r in rows}
    widths = {len(v) for v in lists.values()}
    if widths != {BOUNDARY_PROBES}:
        fail(
            f"np={nranks}: boundary_owners has {sorted(widths)} entries, "
            f"expected {BOUNDARY_PROBES}"
        )
        return
    distinct = {tuple(v) for v in lists.values()}
    if len(distinct) != 1:
        for probe in range(BOUNDARY_PROBES):
            answers = {rk: v[probe] for rk, v in lists.items()}
            if len(set(answers.values())) != 1:
                fail(
                    f"np={nranks}: ranks disagree on the owner of boundary probe "
                    f"{probe}: {answers}"
                )
        return
    owners = sorted(distinct)[0]
    # Every named owner must be a real rank, and at least one probe must be
    # owned -- an all-`x` list would make the agreement check vacuous.
    for probe, value in enumerate(owners):
        if value == "x":
            continue
        if not value.lstrip("-").isdigit() or not 0 <= int(value) < nranks:
            fail(f"np={nranks}: boundary probe {probe} names owner {value!r}")
    if all(v == "x" for v in owners):
        fail(f"np={nranks}: no boundary probe has an owner; the check is vacuous")
    print(
        f"  np={nranks}: boundary_owners identical on all {nranks} rank(s): "
        f"{','.join(owners)}"
    )


def gate_sums(nranks: int, rows: list[dict]) -> dict:
    """(4) the rank-summed quantities. Returns the per-np summary."""
    def total(key, cast=int):
        return sum(cast(r[key]) for r in rows)

    volume = total("local_volume", float)
    leaves = total("local_leaves")
    ghosts = total("ghosts")
    mirrors = total("mirrors")
    recv = total("recv_total")
    send = total("send_total")
    cf_faces = total("coarse_fine_faces")
    cross_rank = total("cross_rank_refinement_faces")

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
    if nranks == 1:
        if ghosts or mirrors:
            fail(f"np=1: cross-rank layer is not a no-op ({ghosts} ghosts, {mirrors} mirrors)")
    else:
        if ghosts <= 0 or mirrors <= 0:
            fail(
                f"np={nranks}: no cross-rank ghost layer ({ghosts} ghosts, {mirrors} mirrors); "
                f"a multi-rank gate with no seam proves nothing"
            )
        # `cross_rank_refinement_faces` is *reported*, not gated. p4est cuts the
        # forest at a Morton-order boundary, so whether that cut happens to fall
        # on a level change is a property of the partition, not of the code
        # under test; on this layout it measures 0 at np = 2. The benchmark that
        # does gate a cross-rank *refinement* seam tunes its forest for one:
        # `examples/p4est_crossrank_halo`. Gating it here would be a check that
        # passes or fails on how p4est chose to cut, which is not a defect.

    print(
        f"  np={nranks}: leaves={leaves} (global {global_leaves}) volume={volume!r} "
        f"ghosts={ghosts} mirrors={mirrors} coarse_fine_faces={cf_faces} "
        f"cross_rank_refinement_faces={cross_rank}"
    )
    return {
        "nranks": nranks,
        "global_leaves": global_leaves,
        "leaves": leaves,
        "volume": volume,
        "ghosts": ghosts,
        "mirrors": mirrors,
        "coarse_fine_faces": cf_faces,
        "cross_rank_refinement_faces": cross_rank,
    }


def main() -> int:
    exe = build_test_binary()
    summaries = []
    owned_patterns: dict[int, str] = {}
    for nranks in RANK_COUNTS:
        print(f"\n--- mpirun -np {nranks} ---")
        rows = run_at(exe, nranks)
        if rows and all("boundary_owners" in r for r in rows):
            owners = rows[0]["boundary_owners"].split(",")
            owned_patterns[nranks] = "".join(
                "." if v == "x" else "o" for v in owners
            )
        if len(rows) == nranks:
            summaries.append(gate_sums(nranks, rows))

    # Which probes have an owner at all is a property of the half-open
    # convention, not of the cut, so it must not move with the rank count.
    # *Which* rank owns them of course does.
    if len(owned_patterns) == len(RANK_COUNTS) and len(set(owned_patterns.values())) != 1:
        fail(
            "the set of boundary probes with an owner depends on the rank count: "
            + ", ".join(f"np={n}→{p}" for n, p in sorted(owned_patterns.items()))
        )

    # Partition invariance: the same forest, cut up differently.
    if len(summaries) == len(RANK_COUNTS):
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
        # Compared across exactly those rank counts whose cut straddles no
        # coarse/fine face -- a rank count that does straddle one is excluded
        # rather than disabling the comparison for the others.
        clean = [s for s in summaries if s["cross_rank_refinement_faces"] == 0]
        if len(clean) >= 2:
            cf = {s["coarse_fine_faces"] for s in clean}
            if len(cf) != 1:
                fail(
                    "coarse/fine face total depends on the rank count with no "
                    "seam-straddling coarse/fine face: "
                    + ", ".join(
                        f"np={s['nranks']}→{s['coarse_fine_faces']}" for s in clean
                    )
                )
        excluded = [s["nranks"] for s in summaries if s["cross_rank_refinement_faces"]]
        if excluded:
            print(
                "  note: a coarse/fine face straddles a rank seam at "
                f"np={excluded}, so those rank counts are left out of the "
                "coarse/fine face comparison"
            )

    print()
    print(
        "RESULT "
        + " ".join(
            f"np{s['nranks']}_leaves={s['global_leaves']} np{s['nranks']}_ghosts={s['ghosts']}"
            for s in summaries
        )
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
