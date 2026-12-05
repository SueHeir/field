#!/usr/bin/env python3
"""Gate the multi-rank p4est test binary on its *real* result.

Why a script and not just `cargo test`
--------------------------------------
`tests/mpi_two_rank.rs` is the only test target in `field_p4est` that is
meaningful on more than one rank, and `cargo test` runs it on exactly one.
This script runs the same binary under `mpirun -np 1` and `mpirun -np 2` and
gates three separate things:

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
  3. **The rank-summed, partition-invariant quantities.** Local leaf volumes
     must sum to the domain volume, local leaf counts to p4est's own global
     leaf count, and the global leaf count must be *identical* at np = 1 and
     np = 2: the same forest, however it is cut up. The halo plan's recv/send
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
RANK_COUNTS = (1, 2)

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
    return rows


def gate_sums(nranks: int, rows: list[dict]) -> dict:
    """(3) the rank-summed quantities. Returns the per-np summary."""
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
    for nranks in RANK_COUNTS:
        print(f"\n--- mpirun -np {nranks} ---")
        rows = run_at(exe, nranks)
        if len(rows) == nranks:
            summaries.append(gate_sums(nranks, rows))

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
                "  note: a coarse/fine face straddles a rank seam, so the "
                "coarse/fine face total is not compared across rank counts"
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
