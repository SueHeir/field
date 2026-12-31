# bench_graded_x_axis — FIELD's x-axis mesh grading, gated

**What this directory is, and is not.** The substrate feature it gates —
`UniformMeshConfig::x_edges` and `UniformMesh`'s per-raw-index `dx_arr` — is
*already on `main`*, landed by `80dbaaf` together with its in-crate tests
(including `hierarchy::tests::the_transfer_pair_is_conservative_and_adjoint_on_an_x_graded_ladder`)
and `crates/field_core/MIGRATING-x_edges.md`. This directory adds no
`field_core` code and changes none: it is the **examples-side gate** that
substrate change left to be built — the four cases, the 4-rank MPI ladder, the
bench-level restrict/prolong conservation pair, `sweep.py`, the committed plot
and the `VERIFICATION.md` entry.

Until `80dbaaf`, `UniformMeshConfig` had `y_edges` and `z_edges` and no
`x_edges`, and `UniformMesh` carried a scalar `dx`
(`crates/field_core/src/uniform.rs`, pre-change lines 40–42 and 143–144, where
`build_global_edges` was called for y and z only). Three measured consequences:

1. **A mesh graded in x could not be built at all.** x is the axis a plume
   impinging *normal* to a surface has to grade on, and the axis a 1-D
   through-thickness conduction stack grades on. Every such case had to be set
   up transposed onto y or z — a modelling constraint imposed by the substrate,
   not by the physics.
2. **`StructuredMesh::spacing(0, i)` ignored `i`.** A consumer that graded x
   would have read a wrong spacing with nothing raised anywhere.
3. **A bug confined to the x index arithmetic was invisible to every gate in
   the repo**, because every gate ran x uniform. The y and z halves of
   `cell_volume`, `cell_centroid`, `for_each_face`, the ghost band and
   `MeshHierarchy::restrict`/`prolong` were gated; the x halves were not.
   `field_core::verify::interior_spacing_deviation` literally looped
   `for axis in 1..3`, and **it still does on today's `main`** — widening it to
   `0..3` is a one-line, numerically inert change to `field_core/src/`, which
   this examples-only goal is scoped out of. So this bench measures the x column
   itself, in `interior_spacing_deviation_all_axes` in `src/main.rs`, against the
   same `field_core::verify::CellOracle` the library function uses. That
   duplication is deliberate and is listed as a weakness below; the loop bound
   belongs in `field_core`, and is carried as a FOLLOWUP.

This directory closes (3) and gates (1) and (2).

**Evidence tier: *exact identity* + *closed form*** (FIELD's sharpest tiers).
Every number below is either the residual of an identity that holds exactly for
any mesh of axis-aligned boxes, or a comparison against the closed-form
geometric grading law derived independently of the mesh. Nothing converges,
nothing is fitted, no band depends on resolution. See
[Where this is weak](#where-this-is-weak).

## Result in one line

**PASS.** On an x-graded mesh every cell volume is **bitwise** the product of its
three edge-array widths; the per-cell discrete divergence of a linear field
closes to 4.1e-14 relative; `spacing(0, i)` matches the closed-form grading law
to 3.7e-16 of the domain length at five ratios; every ghost at 1, 2 and 4 ranks
is **bitwise** the owner's value with the ghost band's own geometry **bitwise**
the global oracle's and the gathered-field digests bitwise equal to serial on all
seven decompositions; and the restrict/prolong pair is conservative and adjoint
to 9.1e-16 on a 4-level x-graded ladder with coarse x faces a **bitwise** subset
of the fine ones. The two falsifications keep those zeros from being vacuous:
the Gauss closure separates right from plausibly-wrong by **16 orders of
magnitude** (4.1e-14 against 1.6e+02), and the ghost geometry's exact 0.0
separates the global-edge slice from the old local extrapolation by
**5.4e-04 m** — 1.1 % of the domain and 20.5× the first cell's own width.

## The mesh

48 × 12 × 8 cells over `[0, 0.05] × [0, 0.4] × [0, 0.3]` m, `ng = 2`, x on
geometric cell edges of common ratio **1.12** clustering at `x = 0` — the
impingement surface. 1.12 is the ratio FIELD's existing stretched cases use on
y, kept identical so the x path is compared at the same stiffness rather than a
flattering one. The three axis lengths and cell counts are mutually distinct, so
an axis transposition cannot pass any check by coincidence.

At that grading the first cell is **2.616e-05 m** against a uniform `dx` of
**1.042e-03 m**: a factor **39.8**. That ratio is the modelling cost of the
missing feature — a wall-normal problem on this stand-off either accepted a
40×-too-thick first cell or was transposed.

## The four gates and their bands

Bands were written down before the first run. `EXACT` means **bitwise**.

| gate | quantity | band | measured |
|---|---|---|---|
| **closure** | `cell_volume` vs the product of the three edge-array widths | `EXACT` | **0.0** (both cases) |
| | per-cell Gauss closure `Σ_f F·A / V` vs `a + b + c` | `≤ 1e-12` rel | **4.14e-14** |
| | each boundary patch's summed area vs the bounding-box face | `≤ 1e-13` rel | **6.94e-16** |
| | `Σ_c V_c` vs the box volume | `≤ 1e-13` rel | **1.02e-14** |
| **spacing** | `spacing(0, i)` vs `w_i = L(r−1)r^i/(r^n−1)`, relative to `L` | `≤ 1e-14` | **3.75e-16** |
| | same, relative to the cell itself | `≤ 5e-12` | **5.27e-13** (at `r = 0.9`) |
| | x centroid vs `lo + L(r^i−1)/(r^n−1) + w_i/2`, relative to `L` | `≤ 1e-14` | **4.16e-16** |
| | `Σ_i w_i` vs `L` | `≤ 1e-13` rel | **2.22e-16** |
| **halo** | received ghost vs the global `CellOracle` | `EXACT` | **0.0**, 7/7 rows |
| | ghost band's own centroid vs the oracle | `EXACT` | **0.0**, 7/7 rows |
| | interior `spacing` vs the global spacing, **all three axes** (y, z via `field_core::verify::interior_spacing_deviation`; x via this bench's own `interior_spacing_deviation_all_axes`, same oracle) | `EXACT` | **0.0**, 7/7 rows |
| | ghosts never written / writes outside the plan | `0` | **0 / 0** |
| | `digest(u)` and `digest(V)` of the gathered interior vs 1 rank | `EXACT` | equal, 7/7 rows |
| **ladder** | restriction / prolongation cell-integral loss | `≤ 1e-13` rel | **4.54e-16 / 9.07e-16** |
| | `R(P(x)) − x` | `≤ 1e-15` abs | **3.33e-16** |
| | adjointness under the volume-weighted inner product | `≤ 1e-13` rel | **5.95e-16** |
| | coarse x cell width vs its two fine children's sum | `EXACT` | **0.0**, 3/3 levels |

Two bands deserve their reasons stated.

**Why `spacing` carries two bands.** A graded axis builds its edges by cumulative
addition and the mesh then differences them, so the *absolute* error in a width
is ~`ulp(L)` wherever that width sits. Relative to the width itself that is
amplified by `L/w_i`, which reaches 1.5e3 at the thin end of the `r = 0.9` rung.
Both normalisations are reported so the band on each is the one the arithmetic
actually supports; the `/L` band is the tight gate.

**Why `R(P(x)) − x` is not bitwise.** `restrict` divides by the summed child
volume, so the round trip is `v·(ΣV/ΣV)` — one rounding step, ~1 ulp on an O(1)
field. 1e-15 absolute, not 0.

## The two falsifications

All-zeros results are worth nothing unless the computation that would have
produced a non-zero is shown to produce one. Two are recorded on the identical
mesh with the identical assembly:

| falsification | what it does | must exceed | measured |
|---|---|---|---|
| `div_max_rel_one_x_width` | re-runs the Gauss closure with **one** x width for every cell — the scalar `dx` the mesh used to carry — rescaling the y/z face areas and moving the x face centroids to `cc ± dx_flat/2` | `≥ 1.0` | **1.616e+02** |
| `legacy_ghost_x_dev` | the x-centroid deviation the **old** ghost rule would have produced on this graded axis: extrapolate the whole band from the rank's *local* end spacing instead of slicing the global edge array (what `field_core` did for y and z before 2026-11), over the `[2,1,1]`, `[3,1,1]`, `[4,1,1]` and `[6,1,1]` ladder | `≥ 1e-5` m | **5.372e-04** m |

So the Gauss closure separates right from plausibly-wrong by **16 orders of
magnitude**, and `ghost_geom_max_dev == 0.0` separates the global-edge slice from
the local extrapolation by a deviation of 5.4e-04 m — 1.1 % of the 0.05 m domain,
and **20.5× the first cell's own width**. The sweep *fails* if either
falsification falls to round-off, so a future change that quietly makes a gate
vacuous is caught.

## The rank ladder

| ranks | decomposition | why it is in the ladder |
|---|---|---|
| 1 | `[1,1,1]` | the serial baseline every digest is compared against; no links at all |
| 2 | auto → `[2,1,1]` | splits the graded axis |
| 2 | forced `[2,1,1]` | same shape by the other route, so a `factor_decomposition` change cannot silently drop the only x-split rung |
| 4 | auto → `[4,1,1]` | four graded-x blocks, thinnest interior 12 cells |
| 4 | forced `[4,1,1]` | as above |
| 4 | forced `[2,2,1]` | x **and** y split together |
| 4 | forced `[1,4,1]` | splits only y, so the graded axis is whole on every rank — the digest must *still* match, which catches a graded-x geometry that depends on `offset[0]` being zero |

## Reproducing

```sh
python3 examples/bench_graded_x_axis/sweep.py      # builds, runs all four modes, writes the plot
```

The four modes can be run by hand too:

```sh
cargo run --release -p bench_graded_x_axis -- closure
cargo run --release -p bench_graded_x_axis -- spacing
cargo run --release -p bench_graded_x_axis -- ladder
mpirun -np 4 target/release/bench_graded_x_axis halo --decomp 4,1,1
```

`sweep.py` writes `plots/graded_x_axis.svg` (hand-built SVG, no numpy and no
matplotlib) and `results/graded_x_axis.txt` (the untouched stdout of all four
modes). Both regenerate **byte-identically on the same architecture** — that is
the gate's reproduction check, and it is what `git status` being clean after the
CI command measures. Across architectures they do **not**, in two measured ways
that are quantified under [Linux vs macOS](#linux-vs-macos); the plot is
committed from the Linux arm.

### Hosts

Every number in this file was measured on 2026-12-05, on **three hosts across
two architectures**, all on the same base: `main` at **dbff790**.

`main` moved under this branch **twice** while it was open — from **80dbaaf**
(the commit that landed `x_edges`) to **3f42048**, and then on to **dbff790** —
and **every arm was re-measured on each new base**, rather than any arm being
carried over on an older one. The two moves are not equivalent, and the
difference is worth stating because the second is exactly the case where
carrying a number over would have been wrong:

- `git diff --stat 80dbaaf 3f42048 -- crates/ tools/sweeplib.py tools/registry.py`
  is **empty**. Everything between those two bases is other benchmarks' records
  plus the new `tools/benchcompare.py`, so that rebase could not have moved a
  number.
- `git diff --stat 3f42048 dbff790 -- crates/` is **not** empty: 108 lines in
  `crates/field_core/src/hierarchy.rs` and one in `crates/field_core/src/verify.rs`.
  `38eca70` adds `MeshHierarchy::try_from_base_decomposed` (purely additive — no
  existing code path is edited) and `8c22281` adds the four missing
  `x_edges: None,` literals. `hierarchy.rs` is the file this bench's `ladder`
  mode exercises, so re-measuring on dbff790 is load-bearing here rather than
  ceremonial.

It came back **inert, measured rather than inferred**: the macos-arm64-b raw record on
dbff790 is byte-identical, all 32 lines including every `LADDER` row, to the
macos-arm64-b record measured on 3f42048 — which was in turn byte-identical to the
80dbaaf run. The decomposed `MeshHierarchy` moved no gated number on this
bench.

- **linux-x86_64** (`x86_64-unknown-linux-gnu`, rustc 1.96.1, python 3.14.4),
  through the local build queue (`qsub -q build`, job 8391) — **PASS, exit 0**,
  52 s wall for `cargo build --release` over the whole workspace *plus* the
  gate. `cargo build --release` on its own exited **0** on this base, which is
  the retraction recorded under
  [The base was red](#the-base-was-red-and-main-has-since-fixed-it). Raw
  output: `results/graded_x_axis.txt`. The committed `plots/graded_x_axis.svg`
  is this run.
- **macos-arm64-a**, `MAC_RUN_HOST=macos-arm64-a` (Apple M6, 12 cores,
  `aarch64-apple-darwin`, Darwin 27.2.0 arm64, rustc 1.100.1, OpenMPI 5.0.11,
  python 3.9.6), through `~/projects/fleet/bin/mac-run --host macos-arm64-a` —
  **CHECKS PASSED**, `sweep.py` exit 0, `mac-run` exit 0, 2 s wall. macos-arm64-a was
  oversubscribed by other fleet agents (`mac-run --status` reported
  `active=5/4`) for about nine minutes; `mac-run` was given
  `MAC_RUN_WAIT=2700` and queued for a slot rather than being abandoned, which
  is why this arm exists at all — an earlier sitting recorded it WITHHELD for
  exactly that contention. Raw output, with the host in its header:
  `results/graded_x_axis-macos-arm64-a.txt`.
- **macos-arm64-b**, `MAC_RUN_HOST=macos-arm64-b` (same hardware and
  toolchain), through `mac-run --host macos-arm64-b` — **CHECKS PASSED**, `sweep.py`
  exit 0, `mac-run` exit 0, 3 s wall off a warm sccache. Raw output:
  `results/graded_x_axis-macos-arm64-b.txt`.

**The two Macs reproduce each other exactly, in both artefacts.** The macos-arm64-a
and macos-arm64-b raw files are **byte-identical in all 32 lines, `digest_u`
included**, and so is the SVG each regenerates (sha256
`3a6b6a1c2dc5536b…` on both; the committed Linux figure is
`4062c6c6daf50ef3…`). That is a stronger
statement than "both passed": it says the 4-rank ladder's gathered-field digests
are a property of the architecture and toolchain, not of the individual machine,
so a future one-host disagreement is a real signal rather than noise. An earlier
macos-arm64-b run on the 80dbaaf base produced the same file byte for byte as the
3f42048 re-run, and the 3f42048 run the same file byte for byte as the dbff790
re-run, which is the rebase-inertness claim above, measured on all three
bases.

`python3 tools/registry.py gates --only bench_graded_x_axis` — the exact
command CI runs — is **PASS (exit 0)** on linux-x86_64, and `git status
--porcelain` immediately afterwards named **neither artefact**: `sweep.py`
rewrote both `results/graded_x_axis.txt` and `plots/graded_x_axis.svg` in place
and reproduced them byte-for-byte, so the committed artefacts are exactly what
this tree regenerates rather than a snapshot of some earlier tree. On the
3f42048 run that status was literally empty; on the dbff790 re-run (job 8391)
it listed the two documentation files this sitting was mid-edit on
(`examples/INDEX.md`, `examples/bench_graded_x_axis/README.md`) and nothing
else — which is the same claim, stated honestly rather than by stopping the
clock at a convenient moment.

That check is **architecture-local, and only CI's architecture is clean.** Run
the same gate on either Mac and the tree would *not* come back clean: the
regenerated record differs in `digest_u` on 7 lines and the regenerated SVG in
10 of 166 lines. Both deltas are measured and fully accounted for below; neither
is a gate failure (`sweep.py` exits 0 on all three hosts, because no gate
compares against a committed artefact). It is recorded because a reader who runs
the gate on a Mac and sees a dirty tree should know that is expected, and which
exact lines to expect. `git status` on a `mac-run` host cannot be used for this
at all — `mac-run` does not ship `.git`, so git there reports
`not a git repository`; the Mac deltas above were measured by capturing the
regenerated bytes in the same remote invocation and diffing locally.

**No gated number is a timing.** The wall times above are reported only to show
the sweep is cheap; no band reads one, and none should ever be compared between
linux-x86_64 and a Mac. The host therefore matters here only for
floating-point reproducibility — but it is recorded anyway, in every raw file's
header, because the fleet rule is to record it for any number from a Mac.

### The base was red, and `main` has since fixed it

**Status on the base this is measured on (dbff790): green, and that is a
retraction.** Earlier revisions of this record reported the base as red and
carried it as a FOLLOWUP. `8c22281` landed on `main` on 2026-12-05 and added
the four missing `x_edges: None,` literals, so the finding is resolved
upstream rather than still outstanding. The history is kept below because the
measurement happened and a reader comparing this record against an older copy
of it should be able to see which way it moved.

On **80dbaaf and 3f42048**, `cargo build --release` and
`cargo test --release -p field_core --lib` both **failed on `origin/main`
itself**, before this branch touched anything. The 3f42048 check was run on a
**pristine tree with none of this branch in it** (`git archive origin/main |
tar -x` into a scratch directory, then build), so it was not an artefact of the
worktree:

```text
cargo build --release                       -> BUILD_RC=101
  error[E0063]: missing field `x_edges` in initializer of `UniformMeshConfig`
    --> examples/bench_amr_conservation/main.rs:797:23
cargo test --release -p field_core --lib    -> LIBTEST_RC=101
  error[E0063]: missing field `x_edges` ... crates/field_core/src/hierarchy.rs:844:19
  error[E0063]: missing field `x_edges` ... crates/field_core/src/verify.rs:1117:20
```

Four exhaustive `UniformMeshConfig` literals predate `x_edges` and were merged
after it without a rebase, so they are missing the new field (the build aborts
at the first, so the fourth is identified by inspection rather than by its own
error):

| site | added by |
|---|---|
| `crates/field_core/src/hierarchy.rs:844` (test module) | `07561af` |
| `crates/field_core/src/verify.rs:1117` (test module) | `07561af` |
| `examples/bench_amr_conservation/main.rs:797` | `fdbfbe7` |
| `examples/bench_ghost_band_bc_order/src/main.rs:174` | `b40f25e` |

Each needed one line, `x_edges: None,`, and no case of theirs changed (they
grade y and/or z, or nothing). `git diff origin/main -- crates/ examples/bench_amr_conservation examples/bench_ghost_band_bc_order`
was **empty** for this branch, so none of it was this branch's doing, and this
branch could not fix it: the goal is examples-only and three of the four sites
belong to `field_core` or to another agent's benchmark. It was reported as a
FOLLOWUP, and `8c22281` — a different goal, on `main` — made exactly those four
one-line additions. All four sites carry `x_edges: None,` on dbff790, and the
whole-workspace release build is green there (below), so **this branch no
longer carries that FOLLOWUP**.

Green on the base this is measured on, dbff790:

```text
cargo build --release          (the whole workspace)    -> exit 0   job 8391
cargo clippy --release -p bench_graded_x_axis --all-targets -- -D warnings
                                                        -> exit 0   job 8398
cargo test --release -p field_core --lib   -> 102 passed, 0 failed   job 8398
  ... including hierarchy::tests::
      the_transfer_pair_is_conservative_and_adjoint_on_an_x_graded_ladder -> ok
cargo test --release -p field_transfer                  -> 21 passed, 0 failed
cargo test --release -p field_core --test derive        ->  6 passed, 0 failed
cargo test --release -p field_core --test periodic_halo_ladder
                                                        ->  9 passed, 0 failed
cargo test --release -p field_core --test solve_primitives
                                                        ->  1 passed, 0 failed
                                                            (the four: job 8400)
python3 tools/registry.py gates --only bench_graded_x_axis -> PASS, exit 0
```

The third line is the one that moved. On 80dbaaf and 3f42048 that command did
not compile; on dbff790 it passes, and the single test the goal names as this
bench's in-crate counterpart —
`the_transfer_pair_is_conservative_and_adjoint_on_an_x_graded_ladder` — passes
with it, so the in-crate identity and this examples-side gate are now green on
one base at the same time.

`dev_field_efvm` is **unaffected by construction**: it depends on
`../field/crates/field_core` by path, and this branch's diff contains no
`crates/` change at all (`git diff origin/main --stat -- crates/` is empty), so
its view of FIELD is byte-identical to `main`'s. The downstream obligation the
FIELD rule imposes belongs to the substrate PR that landed `x_edges`, and
`crates/field_core/MIGRATING-x_edges.md` records it.

## Where this is weak

1. **Only geometric grading is gated.** `UniformMeshConfig::geometric_x_edges`
   is the only x grading this bench exercises. An arbitrary user-supplied
   `x_edges` array — non-monotone, with a zero-width cell, with a huge jump
   between adjacent cells — is **not** tested, and the mesh builder does not
   validate monotonicity on any axis. A hand-built `x_edges` that is subtly
   wrong will produce negative volumes with no error raised. This is a
   pre-existing property of `y_edges`/`z_edges` too; see the FOLLOWUPs.
2. **No physics runs on an x-graded mesh here.** Every check is geometric or a
   transfer identity. A graded x axis changes the *truncation error* of every
   flux stencil above it — a MUSCL slope on a non-uniform grid is not the
   uniform expression — and nothing in this directory touches that. A
   wall-normal-in-x order-of-accuracy study belongs in `dev_field_efvm`, and
   until one exists the claim is "the geometry is right", not "the solver is
   right on it".
3. **The Gauss closure is linear-exact only.** `F = (a·x, b·y, c·z)` is the
   field for which the midpoint face rule is exact. It therefore cannot
   distinguish a correct face centroid from one that happens to be right to
   first order. A quadratic test field would need a second-order face
   quadrature the mesh does not supply, so this is the sharpest statement
   available from the stored metrics alone.
4. **`halo` runs at `ng = 2` only.** `bench_halo_partition` sweeps the ghost
   width and the widest legal band; this bench does not, and a graded-x bug that
   only appears at `ng = 3` or at the widest band would not be seen. Extending
   that bench's ladder to an x-graded case is a FOLLOWUP (its ladder belongs to
   a concurrent goal).
5. **A periodic *and* graded x axis is untested.** `main` carries
   `HaloPeriodicity`'s per-axis rank wrap, and it reaches the graded-x ghost band
   (a wrapped x ghost is the periodic image of its owner's global edge, the same
   rule y and z got in `bench_periodic_halo`), but every run here is
   non-periodic in x. `field_core`'s own
   `a_wrapped_ghost_on_a_graded_axis_is_the_image_of_its_owner_not_an_extrapolation`
   covers the rule on y only. Gating the wrap on a graded x axis is a FOLLOWUP;
   `bench_periodic_halo`'s ladder belongs to another bench's goal.
6. **The corner-complete topology is untested on a graded x axis.** Everything
   here runs `HaloTopology::FaceOnly`. The diagonal links' index arithmetic is
   gated in `bench_halo_partition`, but not with x graded.
7. **Only the cell-centred `UniformMesh` is covered.** `field_amr::ForestMesh`
   and `field_p4est` are not built from a graded `UniformMeshConfig` here, so
   whether a refinement forest over a graded base is correct is unknown.
8. **The ladder is serial.** `bench_halo_partition`'s `amrmpi` mode gates the
   transfer identities *all-reduced* across ranks; this bench's `ladder` mode is
   single-rank, so an x-graded transfer bug confined to a non-root subdomain
   would not be seen here.
9. **The x spacing column is checked by a copy of a library function.**
   `field_core::verify::interior_spacing_deviation` still loops `for axis in
   1..3`, so this bench carries `interior_spacing_deviation_all_axes`, a
   nine-line `0..3` transcription of it over the same `CellOracle`. The *gate*
   is as strong as the library one — same oracle, same comparison, bitwise — but
   it is a second copy, so a future change to the library function's semantics
   would not propagate here, and any other bench that grades x would have to
   copy it again. The fix is the one-line loop bound in `field_core`; it is a
   FOLLOWUP rather than part of this PR because this goal is examples-only.
10. **The committed plot is reproducible on one architecture only.** The Linux
    gate regenerates `plots/graded_x_axis.svg` byte-for-byte; a macOS re-run
    does not, in 10 of 166 lines. Both causes are measured and neither touches
    a gated number — 7 lines are the `digest_u` text the figure prints, and the
    other 3 are 5 coordinates moved by a 1-ulp `math.log10` difference between
    glibc and macOS `libm` (see [Linux vs macOS](#linux-vs-macos)). The
    practical limit: the artefact-reproduction check is only meaningful on the
    host the plot was committed from, so it cannot become a cross-host CI gate
    as written. The delta is **per-architecture, not per-machine** — the two
    Macs regenerate the same SVG byte for byte (`3a6b6a1c2dc5536b…`) — so the
    check *would* be meaningful if it were made per-architecture, and that is
    the shape the FOLLOWUP should take rather than deleting it.
11. **The falsifications are reconstructions, not reverts.**
    `legacy_ghost_x_dev` restates the old extrapolation rule in this bench's own
    code rather than running the old substrate. It is therefore self-consistent
    in the same way `field_core`'s
    `the_extrapolated_ghost_band_is_what_slicing_replaced` test is: it measures
    what the documented old rule *would* give, not what the old binary *did*
    give.

## Linux vs macOS

Worth recording precisely, because the answer is sharper than "within
tolerance", and it was measured rather than assumed: the two raw files were
diffed line by line.

```text
diff results/graded_x_axis-macos-arm64-b.txt results/graded_x_axis.txt
  -> 7 of 32 lines differ
diff <(sed 's/digest_u=[0-9a-f]*//' macos-arm64-b) <(sed 's/digest_u=[0-9a-f]*//' linux)
  -> no output: byte-identical
```

So **every** `CLOSURE`, `LEGACY`, `SPACING` and `LADDER` number, and every
`HALO` field but one, is **bit-identical** between
`x86_64-unknown-linux-gnu` (linux-x86_64, rustc 1.96.1, OpenMPI 4.1) and
`aarch64-apple-darwin` (`MAC_RUN_HOST=macos-arm64-b`, rustc 1.100.1,
OpenMPI 5.0.11) — the same printed digits, not merely inside the band. That
includes `digest_v`, the digest of the gathered **cell-volume** field:
`de9f8f8395aeeb23` on both, on all seven ladder rows. The mesh geometry is
reproducible across the two architectures.

The one field that differs is `digest_u`, the digest of the gathered **analytic
scalar**: `f6400ae141bee1d1` on Linux, `77123db0c940db5f` on macOS, on all
seven rows. `field_core::verify::analytic_scalar` is a polynomial with `x*x*x`
and `x*y` terms, which aarch64 contracts into FMAs and x86_64 (without `-C
target-feature=+fma`) does not, so the two evaluate it to different last bits.

That does not weaken the gate. The invariance claim is *within one run*: each
rank ladder is compared against **its own** single-rank baseline on the same
machine, so the comparison is bitwise and the cross-platform difference is
orthogonal to it. It is called out because a reader who diffs the committed
`results/graded_x_axis.txt` against a macOS re-run will see exactly one field
change and should know it is FMA contraction in the *test field* rather than a
geometry or halo difference. The geometry digest is the one that would have
indicted the substrate, and it agrees exactly.

### The plot is not cross-architecture reproducible, and the second reason is not FMA

The committed SVG is regenerated byte-for-byte by the Linux gate, but a macOS
re-run of `sweep.py` produces a **different file**: `10 of 166 lines` differ
(`4062c6c6…` on Linux, `3a6b6a1c…` on both Macs — the two Macs agree with each
other byte for byte here too). The two causes were separated by measurement
rather than guessed at:

```text
# 7 of the 10: the plot prints digest_u, truncated to 10 hex digits,
# once per ladder row.
  <text …>77123db0c9</text>      (macOS)   vs   f6400ae141   (Linux)
# the remaining 3: three <polyline> elements. Within them only
# 5 of 144 coordinate pairs differ, each in the last digit of y:
  356.17021276595744,470.6410123138425    (macOS)
  356.17021276595744,470.64101231384245   (Linux)
```

The first cause is the FMA contraction already described — it reaches the plot
because the plot draws the digest. The second is **not** FMA and not Rust at
all: it is `math.log10` in `sweep.py`'s own axis mapping. Probed directly, with
the 48 geometric widths computed in Python on both hosts:

```text
widths            48 of 48 bit-identical (same repr on both hosts)
math.log10(w_i)   2 of 48 differ, by 1 ulp, at i = 14 and i = 28
                  i=14  -3.8933723834235288 (glibc)  -3.893372383423529 (macOS)
                  i=28  -3.204320066040986  (glibc)  -3.2043200660409856 (macOS)
```

So the *inputs* to the plot are bit-identical across the two architectures — the
numbers the gate actually judges — and the divergence is introduced downstream
of every gate, by the platform `libm`'s `log10` being correctly rounded on
neither platform's guarantee (C does not require it) and differing in the last
bit at two of forty-eight arguments. `log10` appears in `sweep.py` only to map
residuals and widths onto a log axis; no band and no PASS/FAIL reads it.

Two consequences worth stating plainly. First, the plot is a **rendering of**
the evidence, not evidence: the record file is the artefact to diff, and it is
cross-architecture identical except for the one documented field. Second, this
bench cannot adopt a "committed plot must regenerate byte-identically" gate
across hosts without either dropping the digest from the figure or quantising
the coordinates; that is recorded as a weakness and a FOLLOWUP rather than
papered over by rounding the numbers until the hosts agree.

## A downstream consequence, stated plainly

Adding a public field to `UniformMeshConfig` breaks every **exhaustive** struct
literal of it. That is the substrate change's consequence, not this directory's,
and it is already written up where it belongs:
[`crates/field_core/MIGRATING-x_edges.md`](../../crates/field_core/MIGRATING-x_edges.md),
with the mechanical `dev_field_efvm` patch next to it as
`crates/field_core/DOWNSTREAM-x_edges.patch`. In short: 22 literals in five
sibling repos (`dev_field_efvm` 14, `dev_couple_dem_cfd` 4,
`dev_couple_sph_cfd` 2, `dev_field_fem` 1, `dev_couple_matrix` 1) each need the
same one-line `x_edges: None,`. Those are other repositories' PRs; this one
neither makes nor needs them, and no measurement here depends on them.

## What is reusable

See the PR's `PROMOTE:` FOLLOWUPs. In short, three things in `src/main.rs` are
generic mesh diagnostics rather than anything about x grading, and other benches
already restate them in their own words:

- `cell_integral` and `inner` — `Σ_c V_c u_c` and the volume-weighted inner
  product over a mesh's interior. `bench_hierarchy_restrict` and
  `bench_amr_conservation` each carry their own copy.
- the per-cell Gauss-closure assembly in `closure` — accumulate `Σ_f F·A` per
  cell from `for_each_face` and divide by `cell_volume`. `bench_mesh_identities`
  and `bench_mesh_operators` each carry their own.
- `interior_spacing_deviation_all_axes` — which should not exist at all; it is a
  nine-line copy of a `field_core` function whose loop bound needs widening.

Nothing is moved in this PR: the benchmark PR stays a benchmark PR.
