# `bench_p4est_mpi` — the multi-rank p4est forest gate, in CI, over a rank ladder, with values

**Evidence tier: verification** (exact internal identities and a
rank-independent analytic oracle — no external experiment, no independent
numerical reference). Write-up with the measured numbers:
[`examples/VERIFICATION.md`](../VERIFICATION.md), section
*"The multi-rank p4est gate, in CI, over a rank ladder, with values
(`bench_p4est_mpi`)"*.

---

## Why this directory exists

A worker reported the same hole twice: `crates/field_p4est/tests/
mpi_two_rank_gate.py` **existed**, **passed** on linux-x86_64 and on macos-arm64-b,
and **ran automatically nowhere**. CI discovers gates from the `[gate]` block of
each `examples/*/bench.toml` — one step, `python3 tools/registry.py gates`,
which finds them — and a python script sitting next to a crate test has no
fragment to be discovered from. A gate nobody runs cannot stop the defect it
was written for from coming back.

So the gate is an example now, wired into exactly the same discovery as every
other gate in this repo:

```
$ python3 tools/registry.py gates
::group::gate bench_p4est_mpi (examples/bench_p4est_mpi/sweep.py)
$ python3 examples/bench_p4est_mpi/sweep.py
...
::: PASS bench_p4est_mpi (exit 0)
```

Two files moved out of `crates/field_p4est/tests/` and the crate's `[[test]]`
block went with them:

| was | is now |
|---|---|
| `tests/mpi_two_rank.rs` (`harness = false` test target) | `examples/bench_p4est_mpi/main.rs` (plain `[[bin]]`) |
| `tests/mpi_two_rank_gate.py` (run by nothing) | `examples/bench_p4est_mpi/sweep.py` (run by `tools/registry.py gates`) |

`cargo test -p field_p4est` still runs that crate's remaining coverage — on the
base this is measured against (`5c26fda`), **five** libtest tests (1 in the lib,
2 in `tests/forest_mesh.rs`, 2 in `tests/partition_directory.rs`) plus two
custom-harness targets (`tests/brick_tree_map.rs` and `tests/empty_rank_owner.rs`),
all passing. What it no longer carries is the `mpi_two_rank` target that CI could
not discover.

## The defect this gate protects

`ForestGrid::new` → `amr_init` calls `MPI_Init` when nothing else has, and
`amr_finalize` owns the matching `MPI_Finalize` (`crates/field_p4est/csrc/
shim.c`). libtest owns `main` in a `#[test]` binary, runs its tests on a thread
pool in an unspecified order, and ends the process itself — so no `#[test]`
function can be the last thing that runs, and nothing in a libtest binary from
`field_p4est` ever reaches `field_p4est::finalize()`.

Measured, 2026-12-05, on linux-x86_64 and macos-arm64-b: a libtest binary from that
crate under `mpirun -np 2` passes every assertion on every rank and `mpirun`
still exits **1**, because OpenMPI's `prterun` reports that the processes
"called MPI_Init ... but exited without calling MPI_Finalize". **Any CI step or
sweep that gates on `mpirun`'s exit code reads green tests as a failure** —
which is exactly what a gate must not do. `main.rs` here owns `main`, so it can
run the checks, finalize on every rank, and only then exit 0; `sweep.py` gates
`mpirun`'s exit code at every rung, which is what keeps that true.

On a **failed** check `main.rs` exits 101 *without* finalising, deliberately.
`MPI_Finalize` is collective, and so are the halo exchanges; a rank that
abandoned a check part-way may have skipped collectives its peers are still
inside, so finalising after a failure can deadlock instead of failing. Every
check runs to completion into a list of complaints, and a non-empty list prints
`status=FAIL` and exits. The ugly `prterun` message is then the *correct*
signal instead of a false one.

## What is new beyond the move

### 1. A rank ladder, not two rank counts

`np = 1, 2, 3, 4, 6, 8` — the same ladder `bench_halo_partition` runs on
`UniformMesh` and `bench_periodic_halo` runs on the periodic wrap, neither of
which had ever run on a forest mesh. `3` and `6` matter because they are not
powers of two: a 3-way or 6-way Morton cut of a 2:1-balanced forest cannot be
"half of a half", so the seams are genuinely different shapes rather than
refinements of the np = 2 seam.

### 2. An actual value exchange

Everything the old gate checked was *bookkeeping*: offsets, counts, lengths,
whether a seam exists. None of it would have noticed an exchange that moved the
wrong cell's number, or no number at all, as long as the buffer lengths matched.
This binary now:

1. evaluates a **rank-independent analytic function of the cell centroid** once
   per cell, into tables covering owned cells and ghosts alike;
2. fills owned cells from those tables and **poisons every ghost** with
   `-9.87654321e30`;
3. runs all three drivers —
   [`halo_exchange_forward`](../../crates/field_core/src/halo.rs) on a
   single-column store, `halo_exchange_forward_all` on a two-store registry
   (a scalar plus a 3-vector, four interleaved `f64` per cell: the path physics
   actually calls), and `halo_exchange_reverse_all` on a reverse-only
   accumulator;
4. requires every received ghost column to equal its owner's value, and every
   mirrored cell's reverse accumulation to equal its own value plus one
   contribution per link that mirrors it.

The analytic field is deliberately non-symmetric and not separable
(`11·xy − 13·yz + 17·zx` and friends). A permuted-but-same-length
`send_cells`/`recv_cells` pairing passes the size assertions inside
`exchange_batch` and delivers wrong-neighbour values **silently**; only a field
that distinguishes the cells can catch that. `ghost_spread` — the range of the
analytic scalar over the ghosts actually exchanged — is reported and gated
`> 0` above np = 1, which is the evidence that it does distinguish them.

### 3. WITHHELD rungs, not a widened band

A host that cannot place *N* ranks — after `sweeplib.mpirun` has already
retried plain, `--oversubscribe` and the OpenMPI 5.x `--map-by :OVERSUBSCRIBE`
spelling — gets `WITHHELD np=N` with the launcher's own complaint quoted, and
the band is left exactly where it is. `np = 1` and `np = 2` are mandatory: if
either is withheld the gate **fails**, because then nothing cross-rank was
proved at all.

### 4. The old test's boundary probes, kept and gated over the ladder

Deleting `crates/field_p4est/tests/mpi_two_rank.rs` would otherwise have cost
the probe coverage `main` had just added to it. It is ported here instead:
`BOUNDARY_PROBES` (the eight domain corners and six face centres),
`on_upper_boundary`, the `eps = 0.25 · cell_size_at_level(3)` nudge-inward probe
and the `boundary_owners=` report field in `main.rs`, and the cross-rank
comparison of those owners in `sweep.py`. Both are strengthened rather than
transcribed: a 15th probe is added — the domain centre `[0.5, 0.5, 0.125]`, a
corner shared by eight level-3 leaves — and `sweep.py` now pins *which* entries
must be `x` and that the rest must name a rank in range, where the old gate
compared the strings between ranks without checking their content. The old test
ran at np = 1 and 2; these run at all six rungs, which is where the
interior-corner split that `main` has since fixed used to live.

## Running it

```sh
# exactly as CI does
python3 tools/registry.py gates --only bench_p4est_mpi

# or directly
python3 examples/bench_p4est_mpi/sweep.py
```

It needs a p4est install the build script can find. `bench.toml` declares
`needs_p4est = true`, so `registry.py gates` **refuses** rather than silently
skipping when there is none, unless it is given `--allow-skip-p4est` (CI does
not pass it).

| host | how p4est is found |
|---|---|
| CI (`ubuntu-24.04`) | `apt install libp4est-dev`; the workflow sets `P4EST_PREFIX=/usr` |
| linux-x86_64 | `P4EST_PREFIX=$HOME/.local/p4est-validation` |
| macos-arm64-a / macos-arm64-b | nothing to set: `~/compute/env.sh` exports `P4EST_PREFIX=$HOME/compute/opt/p4est` (p4est 2.8.7), and `mac-run` sources it |

## The forest

Fixed in `main.rs`, with no `config.toml`, on purpose: a gate whose forest can
be tuned from outside is a gate that can be tuned until it passes.

- 4 × 4 × 1 brick of trees over `[0,1] × [0,1] × [0,0.25]`, so the tree extent
  is `0.25` on every axis and cells stay isotropic at every level.
- `min_level = 1` → 128 base leaves; refined to level 3 inside a sphere of
  radius `0.30` about the domain centre → **2256 leaves**, 64 coarse and 2192
  fine, 704 coarse/fine faces at np = 1.
- Domain volume `0.25` exactly, and every leaf volume is a negative power of
  two, so the volume sum is exact in binary floating point rather than nearly
  exact.

## Measured, on both arches

Both hosts, same ladder, same gate. The agreement is stronger than "every gated
integer matches": the **whole `P4EST_MPI` line is byte-identical** between
`x86_64-unknown-linux-gnu` and `aarch64-apple-darwin` for all 24 rank-lines
across the six rungs — including `ghost_spread`, which is an `f64` range over
the exchanged ghosts and the one reported field that is not an integer — as are
the `RESULT` line and all six `boundary_owners` strings. Checked by diffing the
two logs rather than by eye (see the fifth-base section in
[`VERIFICATION.md`](../VERIFICATION.md) for the commands).

| | linux-x86_64 | macos-arm64-a |
|---|---|---|
| target | `x86_64-unknown-linux-gnu` | `aarch64-apple-darwin` (`uname -m` = `arm64`) |
| launcher | Open MPI 5.0.x `mpirun` (PRRTE) | Open MPI 5.0.11 |
| p4est | `P4EST_PREFIX=$HOME/.local/p4est-validation` | 2.8.7 at `$HOME/compute/opt/p4est`, from `~/compute/env.sh`; nothing set on the `mac-run` line |
| how | build-queue jobs 8367 / 8385 / 8443 / **8451**, and job **8511** on the fifth base (`origin/main` `95e7e9d`) | `mac-run --host macos-arm64-a` (job on the fifth base), earlier `--host auto`; `MAC_RUN_HOST=macos-arm64-a`, `slot=2/4` |
| verdict | `rungs_run=6 rungs_withheld=0 checks_failed=0 status=PASS` | same |
| worst forward / reverse error | `0.000e0` at every rung | `0.000e0` at every rung |

| np | Σ leaves (global) | Σ ghosts = Σ recv | Σ mirrors = Σ send | links | asym. | fwd cols | rev accum. | `boundary_owners` |
|---|---|---|---|---|---|---|---|---|
| 1 | 2256 (2256) | 0 | 0 | 0 | 0 | 0 | 0 | `0,x,x,x,x,x,x,x,0,x,0,x,0,x,0` |
| 2 | 2256 (2256) | 296 | 296 | 2 | 0 | 1480 | 296 | `0,x,x,x,x,x,x,x,1,x,0,x,1,x,1` |
| 3 | 2256 (2256) | 904 | 904 | 6 | 0 | 4520 | 828 | `0,x,x,x,x,x,x,x,1,x,0,x,2,x,2` |
| 4 | 2256 (2256) | 624 | 624 | 12 | 0 | 3120 | 560 | `0,x,x,x,x,x,x,x,2,x,1,x,3,x,3` |
| 6 | 2256 (2256) | 1546 | 1546 | 30 | 20 | 7730 | 1214 | `0,x,x,x,x,x,x,x,3,x,1,x,4,x,5` |
| 8 | 2256 (2256) | 1668 | 1668 | 50 | 40 | 8340 | 1218 | `0,x,x,x,x,x,x,x,4,x,2,x,6,x,6` |

**25,190 forward ghost columns** across the ladder, every one bit-identical to
its owner's value on both hosts; **4,116 reverse accumulations**, every one
bit-exact against own-value + one contribution per mirroring link. Σ local leaf
volume is `0.25` exactly at every rung. Per-cell geometric closure is
`worst_closure=0.000e0` on every rank at every rung.

Supporting gates on the final tree — the **fifth** base, `origin/main`
`95e7e9d`, linux-x86_64 jobs **8511 / 8513 / 8518 / 8519** and `macos-arm64-b`:
`tools/registry.py gates --only bench_p4est_mpi` → `::: PASS bench_p4est_mpi
(exit 0)`; `tools/registry.py gates` (the whole suite, as CI runs it, on
`macos-arm64-b`) → **16 passed, 0 failed, 0 skipped of 16**; `tools/registry.py check`
→ *17 example directories, 17 fragments, 16 gates, INDEX.md fresh* (same under
`tomllib` on 3.12 and the `minitoml` fallback on the Macs' python 3.9.6);
`cargo clippy -p bench_p4est_mpi --all-targets -- -D warnings` → exit 0;
`cargo test --workspace` → **191 passed, 0 failed, 10 ignored**; and with
`P4EST_PREFIX` **unset**, `cargo build` and `cargo test` both exit 0 (the
bare-clone gate the `default-members` glob rewrite had to preserve).

> Both exit codes in that last pair, and clippy's, are read from the command
> itself and not from the tail of a pipe. An earlier draft of this run's job
> script wrote `cargo clippy … | tail -10; echo $?`, which reports *`tail`'s*
> status and would have called a red clippy green; the numbers above come from
> re-runs that redirect to a file and read `$?` directly.

## Pass bands

Everything below is gated by `sweep.py` at **every** rung that is not WITHHELD.

| gated quantity | band |
|---|---|
| `mpirun`'s own exit code | `== 0` |
| one `P4EST_MPI` line per rank, each `status=PASS` | exactly `np` lines, ranks `0..np` |
| per-cell geometric closure, per rank (Σ area-normal = 0) | `< 1e-9` |
| Σ local leaf volume = domain volume | `< 1e-9` absolute |
| Σ local leaves = p4est's own global leaf count | exact |
| global leaf count, and Σ local volume, independent of rank count | exact |
| Σ halo-plan recv = Σ p4est ghosts; Σ send = Σ mirrors | exact |
| per-link recv count = p4est's ghost count from that peer; send count = its mirror count to it | exact |
| every peer p4est exchanges with has exactly one halo link | exact |
| cross-rank layer is an exact no-op at np = 1, non-empty above it | exact / `> 0` |
| **forward**: every received ghost column vs its owner's value | `\|err\| <= 1e-13`, **and** bit-exact |
| **forward**: ghost columns still holding the prefill poison | `== 0` |
| **forward**: local cells overwritten by a forward exchange | `== 0` |
| **reverse**: every mirrored cell's sum vs own value + one contribution per mirroring link | `\|err\| <= 1e-13`, **and** bit-exact |
| **reverse**: local cells receiving a contribution, above np = 1 | `> 0` |
| `ghost_spread` of the analytic scalar over the exchanged ghosts, above np = 1 | `> 0` |
| coarse/fine face total independent of rank count | exact, **only when** no coarse/fine face straddles a seam at any rung |

### Why a bit-exact band is legitimate here

The band on the exchanged values is stated as round-off (`1e-13` absolute,
~`1e-14` relative on an O(10) field), because "a halo moved the right number"
is a round-off claim in general. Bit-exactness is gated *as well*, and that is
sound only because of how the oracle is built: the analytic field has **exactly
one evaluation site per cell** — the three `want_*` tables — and a ghost's
centroid is its owner's centroid bit-for-bit, so `want_*[ghost]` on the receiver
is the same `f64` as `want_*[owner]` on the sender with no second
floating-point evaluation anywhere that an inliner could contract differently.
A design that re-derived the expected value at the comparison site could not
honestly gate exactness, and this one would have to drop the exactness gate if
the tables were ever removed. The measured value is `0.000e0` at every rung on
both hosts.

## Honest weaknesses

- **Both arches are measured, and they agree exactly — but on two
  OpenMPI 5.0.11 builds, which is the remaining single point of failure.** The
  full ladder ran on `macos-arm64-a` (`arm64`, macOS, p4est
  2.8.7 at `$HOME/compute/opt/p4est`) and on linux-x86_64 (`x86_64-linux`,
  p4est at `~/.local/p4est-validation`), and every gated integer — global
  leaves, per-rung ghost and mirror totals, link counts, `asym_links`,
  coarse/fine face totals, `fwd_checked`, `rev_accumulated` — is **identical**
  between them at all six rungs, as are all six `boundary_owners` strings. Both
  hosts report `fwd_err = rev_err = 0.000e0`. What that does *not* cover: both
  hosts run OpenMPI 5.0.11, so the ladder has never run on an OpenMPI 4.x or an
  MPICH launcher, and the `OMPI_MCA_rmaps_base_oversubscribe` fallback in
  `bench.toml` is 4.x-only spelling that no host here can exercise.
- **The over-subscribe retry ladder is PROVOKED and works; the WITHHELD path
  still is not, and this run establishes *why* it cannot be here.** The first
  draft recorded both as "coded and reasoned, not provoked". Half of that is now
  closed, and closing it turned up a defect — see the next item.

  Neither host has to over-subscribe on its own: linux-x86_64 has 32 cores and
  a Mac mini 12, so `-np 8` fits in physical cores and `sweeplib.mpirun`'s
  first, flagless attempt succeeds. So the host was constrained instead, by
  **environment alone** — a `PRTE_MCA_prte_default_hostfile` naming
  `localhost slots=2`, which is the same kind of knob `bench.toml`'s
  `[gate.env]` already uses, with no edit to the gate.

  | provocation | expected | measured |
  |---|---|---|
  | 2 slots, over-subscription allowed (job **8401**) | plain attempt refused at np ≥ 3, `--oversubscribe` rescues it, gate PASS | **as expected**: `+ mpirun -np 3 …` then `+ mpirun --oversubscribe -np 3 …` → `MPIRUN_EXIT_np3=0`, and likewise at np = 4, 6, 8; `rungs_run=6 rungs_withheld=0 checks_failed=0 status=PASS` |
  | same, on the **pre-fix** `sweeplib` (job **8393**) | — | `FAIL` at np = 3, 4, 6, 8, the retry ladder never firing — the defect below |
  | 2 slots + `:NOOVERSUBSCRIBE` mapping policy (jobs 8393, 8401) | np ≥ 3 WITHHELD | **not provoked**: an explicit `--oversubscribe` on the command line *overrides* the MCA mapping policy, so the retry places the ranks anyway and the gate PASSes with 0 withheld |
  | hostfile `max_slots=2`, a cap `--oversubscribe` cannot exceed (job **8425**) | np ≥ 3 WITHHELD | **not provoked**: this OpenMPI 5.0.x `mpirun` **segfaults** (`returncode` −11, `Segmentation fault (core dumped)`) instead of declining, even for `-np 8 /bin/true`. A launcher crash is not a placement refusal, so recording it as WITHHELD would be wrong |

  So: **the retry ladder is measured, and the WITHHELD branch is still only
  reasoned.** It is unreachable on either host available here, because every
  mechanism that caps placement either loses to the `--oversubscribe` flag or
  crashes the launcher. It remains reachable in principle on a launcher that
  declines cleanly — an OpenMPI 4.x, an MPICH, or a resource-manager allocation
  — and on the CI runner, whose core count is below 8. The goal asked for an
  honest record of a host that cannot over-subscribe 8 ranks; the honest record
  is that no host here can be made to refuse cleanly, and the band was not
  widened to pretend otherwise.
- **A `sweeplib` defect this provocation found, affecting every rank-ladder gate
  in the repo, now fixed.** `sweeplib.launch_complaint()` decided "did the
  launcher refuse?" by looking for `"not enough slots"`, `"slots"` or
  `"oversubscribe"` in the output. On linux-x86_64, PRRTE's install is missing
  its help-text files, so a refusal prints only its *topic name*:

      Sorry!  You were supposed to get help about:
          prte-rmaps-base:alloc-error
      But I couldn't open the help file:
          .../prrte3/share/prte/help-prte-rmaps-base.txt: No such file or directory.

  The words being matched on live in the file that could not be opened. So
  `launch_complaint` said `False`, `mpirun` was run **once**, the entire
  over-subscribe retry ladder never fired, and the refusal was reported as a
  benchmark failure — `bench_p4est_mpi` blaming it on the very MPI_Finalize
  defect the gate exists to catch, and recording FAIL where its own documented
  contract says WITHHELD (job 8393). A gate whose WITHHELD path cannot be
  reached does not have one. Fixed by adding `"rmaps-base:alloc-error"` to
  `LAUNCH_COMPLAINTS` — matched on the topic name, because the prose is exactly
  what is missing. This is a shared-harness change, so its blast radius was
  measured rather than argued: `python3 tools/registry.py gates`, the whole
  repo's suite as CI runs it, is **`::: PASS` on all 15 gates** afterwards (job
  **8401**). It can only ever widen what counts as a refusal, and only on a run
  that has already exited non-zero, so it cannot turn a passing gate red.
  Scope of that measurement, exactly: 15 gates were what the repo had when job
  8401 ran. A 16th, `bench_graded_x_axis`, landed on `origin/main` while this
  branch was finishing and this branch was rebased onto it; that gate was **not**
  covered by job 8401's all-gates run. It now is: on the fifth base the whole
  suite was re-run on `macos-arm64-b` and reports **16 passed, 0 failed, 0 skipped of
  16**, so the blast-radius claim is measured over every gate in the repo rather
  than over the 15 that existed when the fix was made.
- **`bench_p4est_mpi`'s own failure message was misattributing crashes, now
  fixed.** It asserted "this is the MPI_Finalize defect" on *any* non-zero
  `mpirun` exit. That defect's signature is every rank passing and `mpirun`
  exiting non-zero anyway, so the attribution is only sound when ranks actually
  reported; with zero `P4EST_MPI` lines nothing got far enough to finalize. The
  `max_slots` segfault above made it say so four times in one run. The message
  now splits on whether any rank reported.
- **One rank-count-dependent quantity is reported, not gated.** The coarse/fine
  face *total* is compared across rungs only when no coarse/fine face straddles
  a rank seam at any rung, because such a face is held by both of its ranks and
  would be double-counted. On this forest that condition **fails** from np = 3
  up (`cross_rank_refinement_faces` = 160 at np = 3, 280 at np = 6, 408 at
  np = 8), so across the full ladder the comparison is skipped and a note is
  printed. The np = 1 / 2 / 4 subset does satisfy it (all zero) and agrees at
  704, but the gate does not currently exploit that.
- **Per-link asymmetry is reported, not gated, and it contradicts a documented
  contract.** `field_core`'s `HaloLink` doc comment says "Both lists have equal
  length". On a forest they do not, from np = 6 up: measured at np = 6, rank 3's
  link to rank 0 carries **53 sends and 42 recvs** and rank 0's link to rank 3
  the mirror image; at np = 8, 40 of the 50 links are asymmetric. The exchange
  is still correct — every value check is bit-exact at those rungs — because
  `exchange_batch` needs this rank's send size to match the *peer's* recv size
  for the same link, not its own. The equality check inherited from the old
  gate was therefore a wrong check that survived because it had never run above
  np = 2; it is replaced by the per-peer tie-back above. The doc comment is a
  `field_core` `src/` issue this benchmark does not own and is reported as a
  follow-up.
- **The `origin/main` collision is resolved, not outstanding** (it was recorded
  as outstanding in the first draft of this directory). This branch is now
  rebased onto `dbff790`, which contains `ed57cf2` / `ad84df8` — the commits
  that fixed `owner_rank_at`'s containment rule in `csrc/shim.c` and added
  boundary probes to the two files this change deletes. The `modify/delete`
  conflict the first draft predicted did not materialise, because those two
  commits had already landed in this branch's merge base; the three conflicts
  that did (`Cargo.lock`, `examples/INDEX.md`, `examples/VERIFICATION.md`) are
  additive-registry ones and both sides were kept. Their boundary probes **are**
  ported here — see `BOUNDARY_PROBES` in `main.rs` and the cross-rank
  `boundary_owners` comparison in `sweep.py` — so deleting the old test target
  costs no probe coverage, and those probes now run at six rank counts instead
  of two.
- **Two directory defects this gate's first draft reported as open are
  CLOSED on today's `main`, and are now gated here rather than reported.**
  Retraction, because the first draft of this README asserted them as live:
  - the **closed upper boundary** case — `owner_rank_at([1.0, 1.0, 0.25])`
    answering `Some(rank)` on whichever rank asked, while `find_leaf_at`
    answered `None` everywhere;
  - the **interior leaf corner** case — at the domain centre
    `[0.5, 0.5, 0.125]`, a corner shared by eight level-3 leaves, the directory
    naming rank 2 while p4est's own `find_leaf_at` found the leaf on rank 3, at
    np = 4, 6 and 8.

  Both were real on the base that draft measured (`c74de9b`, build-queue job
  7440). `ed57cf2` then landed on `main` and rewrote
  `partition_point_owner_cb` in `csrc/shim.c` to use `[qlo, qhi)` on every
  axis, the same half-open rule `search_point_qf` uses — "which is what makes
  `amr_forest_owner_rank` and `amr_forest_search_point` answer about the same
  cell". Re-measured on the rebased branch at all six rungs on both hosts
  (linux-x86_64 job 8367; `macos-arm64-a`): the biconditional holds for every one of
  the 15 `BOUNDARY_PROBES`, including both of those points, and all ranks agree
  on `boundary_owners` at every rung. So the follow-ups those cases generated
  are closed, and the probes that found them are gated again — at six rank
  counts, which is strictly more than the np = 1, 2 the old test reached and is
  where the interior-corner split lived.

  What is *not* retracted: the first draft's leaf-interior probes (odd multiples
  of 1/64, a half-cell offset from every leaf boundary at every level) are kept
  alongside the boundary ones, because they probe the common case and would
  survive a future regression of the containment rule as a clean control.
- **No AMR order of accuracy, and no physics.** This is a halo and bookkeeping
  gate on a forest. It says nothing about the accuracy of anything computed on
  that forest; the coarse/fine flux treatment, the restriction/prolongation
  operators and the observed order are gated elsewhere
  (`bench_mesh_operators`, `dev_field_efvm`).
- **One forest.** One brick, one refinement criterion, one level range. A
  defect that only appears for a deeper forest, an anisotropic brick, a
  periodic connectivity or a dynamically re-refined forest would not be caught.
- **Static forest.** `refine` runs once, before the mesh is built. Nothing here
  re-partitions mid-run, so the halo plan is never rebuilt and
  `ForestMesh::rebuild`'s plan is untested at any rank count.

## Files

| file | what it is |
|---|---|
| `main.rs` | the gate binary: one `P4EST_MPI` line per rank, owns `main` so it can finalize |
| `sweep.py` | the gate: runs the ladder, parses those lines, applies the bands, regenerates the plot |
| `bench.toml` | the registry fragment — what makes CI discover this gate at all |
| `plots/p4est_mpi_ladder.svg` | committed figure, regenerated by `sweep.py` |
| `Cargo.toml` | the package; `grass_mpi` is a direct dependency only because the exchange drivers take a `&dyn CommBackend` |
| `.gitignore` | this example's own scratch output |
| `README.md` | this file |

Touched outside this directory, and why each was unavoidable:

| file | why |
|---|---|
| `crates/field_p4est/tests/mpi_two_rank.rs`, `…_gate.py` | **deleted** — they *are* `main.rs` and `sweep.py` here; leaving copies behind would mean two gates to keep in step, one of which CI still could not find |
| `crates/field_p4est/Cargo.toml` | drops the now-dangling `[[test]]` block for the deleted target |
| `Cargo.toml` (root) | `default-members`' `examples/bench_*` glob matched this directory and cargo cannot subtract a name from a glob; rewritten as the pair `examples/bench_[!p]*` + `examples/bench_p[!4]*` |
| `tools/sweeplib.py` | one entry added to `LAUNCH_COMPLAINTS`; without it the over-subscribe retry ladder and the WITHHELD path in this gate are both unreachable on this launcher. Shared harness — see the weakness, and the all-15-gates blast-radius run |
| `tools/registry.py` | its error message told the reader to do the thing cargo cannot do |
| `.github/workflows/ci.yml` | comment only: what this gate's ladder means on a 4-core runner. The step itself needed no edit, which is the point |
| `examples/INDEX.md`, `examples/VALIDATION.md`, `examples/VERIFICATION.md`, `examples/ADDING-AN-EXAMPLE.md` | this benchmark's own rows and section, plus the naming convention the glob encodes |
