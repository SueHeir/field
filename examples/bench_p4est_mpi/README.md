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
mpi_two_rank_gate.py` **existed**, **passed** on elizabeth-hpc and on mini-2,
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

`cargo test -p field_p4est` still runs that crate's serial coverage
(`tests/forest_mesh.rs`, `tests/partition_directory.rs`, the lib tests); what it
no longer carries is a test target that only ever meant anything under `mpirun`.

## The defect this gate protects

`ForestGrid::new` → `amr_init` calls `MPI_Init` when nothing else has, and
`amr_finalize` owns the matching `MPI_Finalize` (`crates/field_p4est/csrc/
shim.c`). libtest owns `main` in a `#[test]` binary, runs its tests on a thread
pool in an unspecified order, and ends the process itself — so no `#[test]`
function can be the last thing that runs, and nothing in a libtest binary from
`field_p4est` ever reaches `field_p4est::finalize()`.

Measured, 2026-12-05, on elizabeth-hpc and mini-2: a libtest binary from that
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
| elizabeth-hpc | `P4EST_PREFIX=$HOME/.local/p4est-validation` |
| mini-1 / mini-2 | nothing to set: `~/compute/env.sh` exports `P4EST_PREFIX=$HOME/compute/opt/p4est` (p4est 2.8.7), and `mac-run` sources it |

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

- **Everything measured here is x86_64-linux. The aarch64 arm is WITHHELD.**
  `mac-run --host mini-2 --wait 4200` was launched and never got a slot
  (`active=4/4`, at times `5/4`, for 104 minutes, while mini-1 stayed `BAD
  cargo -V failed/hung`), so the four new rungs, the bit-exactness of all
  25,190 ghost columns and the reverse accumulation are unverified on a Mac.
  Details and what specifically is unverified: `examples/VERIFICATION.md`.
- **`np = 8` was not actually oversubscribed anywhere it ran.** elizabeth-hpc
  has 32 cores and a Mac mini has 12, so `-np 8` fits in physical cores on both
  and `sweeplib.mpirun`'s first (flagless) attempt succeeds. The
  over-subscription path — the `--oversubscribe` / `--map-by :OVERSUBSCRIBE`
  retry ladder and the `OMPI_MCA_*` fallbacks in `bench.toml` — is therefore
  **exercised only on a CI runner with fewer than 8 cores**, and no WITHHELD
  rung has ever been produced by a real launcher refusal. The WITHHELD path is
  reasoned and coded, not provoked.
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
- **This directory is based on `c74de9b`; `origin/main` moved to `5c1dc20`
  under it, and the two commits it gained (`ed57cf2`, `ad84df8`) change the two
  files this change deletes.** They fix `owner_rank_at`'s containment rule in
  `csrc/shim.c` and add 113 lines of boundary probes to the old test plus 110 to
  the old gate. A merge reports `CONFLICT (modify/delete)` on both; the correct
  resolution is to take the delete and port their additions here. Not done:
  the collision surfaced with under 40 minutes of this goal's budget left. See
  `examples/VERIFICATION.md`, "Collision with `origin/main`".
- **Two pre-existing directory defects found and deliberately not gated**
  (the second is probably already fixed by `ed57cf2` above and must be
  re-measured before being treated as open).
  `grid.owner_rank_at` is not rank-consistent for a point that lies exactly on
  a leaf boundary:
  - on the **closed upper boundary** of the domain, `[1.0, 1.0, 0.25]` answers
    `Some(0)` on rank 0 and `Some(1)` on rank 1 at np = 2, while `find_leaf_at`
    answers `None` everywhere (leaves are half-open);
  - on an **interior leaf corner**, the two disagree about *which* rank owns the
    point. At the domain centre `[0.5, 0.5, 0.125]` — a corner shared by eight
    level-3 leaves — the directory said rank 2 while p4est's own rank-local
    `find_leaf_at` found the leaf on rank 3 at np = 4, with the same split at
    np = 6 and np = 8 (elizabeth-hpc, build-queue job 7440, 2026-12-05). At
    np = 1, 2, 3 the Morton cut falls elsewhere and they agree, which is why
    this never showed up before the ladder existed.

  Both are `field_p4est` `src/` defects this gate does not own, so its probes
  are now odd multiples of 1/64 — a half-cell offset from every leaf boundary at
  every level on this forest — and both cases are reported as follow-ups.
  A coupling consumer that routes by `owner_rank_at` on a support touching a
  leaf boundary will route the same point to two different ranks.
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
