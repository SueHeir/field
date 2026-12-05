# bench_graded_x_axis — FIELD's x-axis mesh grading, gated

`UniformMeshConfig` had `y_edges` and `z_edges`. It had no `x_edges`, and
`UniformMesh` carried a scalar `dx`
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
   `for axis in 1..3`.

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
of the fine ones. The two falsifications separate those zeros from vacuity by 14
and 16 orders of magnitude.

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
| | interior `spacing` vs the global spacing, **all three axes** | `EXACT` | **0.0**, 7/7 rows |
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
matplotlib, so it regenerates byte-identically) and `results/graded_x_axis.txt`
(the untouched stdout of all four modes).

### Hosts

Run twice, in full:

- **mini-2** (`Elizabeths-Mac-Mini-2`, Apple M6, 12 cores,
  `aarch64-apple-darwin`, OpenMPI 5.0.11) through
  `~/projects/fleet/bin/mac-run` — exit 0, 6 s wall including the release
  build. Raw output: `results/graded_x_axis-mini-2.txt`.
- **elizabeth-hpc** (`x86_64-unknown-linux-gnu`, rustc 1.96.1, OpenMPI 4.1) —
  exit 0. Raw output: `results/graded_x_axis.txt`, and the committed
  `plots/graded_x_axis.svg` is this run (it is the run `sweep.py` wrote last,
  and the one `tools/registry.py gates` reproduces in CI).

See [Linux vs macOS](#linux-vs-macos) for exactly which numbers agreed — the
answer is "all of them but one, and that one is the test field, not the mesh".

Nothing here is a timing, so the host matters only for floating-point
reproducibility.

**Re-measured after a rebase.** `main` moved three times while this branch was
open — the per-axis periodic rank wrap, the stretched-ghost global-edge slice,
and `field_amr`'s face-centroid fix all landed — so the whole sweep was re-run
on the rebased base (`main` 5c1dc20). Every `CLOSURE`, `LEGACY`, `SPACING` and
`LADDER` number and every `HALO` field came back **byte-identical** to the
pre-rebase run on the same host, so none of those three changes interacts with x
grading. `mini-1` was `BAD` both sittings (`cargo -V` times out on it), so both
macOS arms are mini-2.

What the Linux re-run proves beyond "PASS": `sweep.py` rewrote
`results/graded_x_axis.txt` and `plots/graded_x_axis.svg` in place and
`git status` came back **clean**, so the committed artefacts are byte-exactly
what this tree regenerates. The rest of that sitting, on elizabeth-hpc:

```text
cargo build --release --workspace          # P4EST_PREFIX=~/.local/p4est-validation
                                           #   -> exit 0 (all 6 crates incl. field_p4est)
cargo test --release -p field_core -p field_transfer
                                           #   -> 134 passed, 0 failed, 8 ignored (MPI-only)
python3 examples/bench_graded_x_axis/sweep.py
                                           #   -> CHECKS PASSED, exit 0, git clean
```

The downstream tier was re-checked against this same tree: `dev_field_efvm`
with the one-line `x_edges: None,` patch (`DOWNSTREAM-x_edges.patch`) applied
gives `cargo check --workspace` exit 0, `cargo check --workspace --all-targets`
exit 0, and `cargo test --workspace` **all green** (every suite `ok`, 0 failed),
including its 66 s and 162 s convergence tests. That was run in a scratch graft
(`field`, `grass` and `dev_field_efvm` as siblings, field's workspace grass
deps repointed at the sibling so only one copy of `grass_app` is in the graph —
two copies produce `ScheduleSet` trait-bound errors that have nothing to do with
this change).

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
5. **A periodic *and* graded x axis is untested.** The rebase wired
   `HaloPeriodicity`'s per-axis wrap into the graded-x ghost band (a wrapped
   x ghost is now the periodic image of its owner's global edge, the same rule
   y and z got in `bench_periodic_halo`), but every run here is non-periodic in
   x. `field_core`'s own
   `a_wrapped_ghost_on_a_graded_axis_is_the_image_of_its_owner_not_an_extrapolation`
   covers the rule on y only. Gating the wrap on a graded x axis is a FOLLOWUP;
   `bench_periodic_halo`'s ladder belongs to a concurrent goal.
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
9. **The falsifications are reconstructions, not reverts.** `legacy_ghost_x_dev`
   restates the old extrapolation rule in this bench's own code rather than
   running the old substrate. It is therefore self-consistent in the same way
   `field_core`'s `the_extrapolated_ghost_band_is_what_slicing_replaced` test
   is: it measures what the documented old rule *would* give, not what the old
   binary *did* give.

## Linux vs macOS

Worth recording precisely, because the answer is sharper than "within
tolerance".

Every `CLOSURE`, `LEGACY`, `SPACING` and `LADDER` number is **bit-identical**
between `x86_64-unknown-linux-gnu` (elizabeth-hpc, rustc 1.96.1, OpenMPI 4.1)
and `aarch64-apple-darwin` (mini-2, current stable, OpenMPI 5.0.11) — not merely
inside the band, the same printed digits. So is `digest_v`, the digest of the
gathered **cell-volume** field: `de9f8f8395aeeb23` on both. The mesh geometry is
reproducible across the two architectures.

`digest_u`, the digest of the gathered **analytic scalar** field, does **not**
match: `f6400ae141bee1d1` on Linux, `77123db0c940db5f` on macOS.
`field_core::verify::analytic_scalar` is a polynomial with `x*x*x` and `x*y`
terms, which aarch64 contracts into FMAs and x86_64 (without `-C
target-feature=+fma`) does not, so the two evaluate it to different last bits.

That does not weaken the gate. The invariance claim is *within one run*: each
rank ladder is compared against **its own** single-rank baseline on the same
machine, so the comparison is bitwise and the cross-platform difference is
orthogonal to it. It is called out because a reader who diffs the committed
`results/graded_x_axis.txt` against a Linux re-run will see exactly one field
change, and should know it is FMA contraction in the test field rather than a
geometry or halo difference. The geometry digest is the one that would have
indicted the substrate, and it agrees.

## A downstream consequence, stated plainly

Adding a public field to `UniformMeshConfig` breaks every **exhaustive** struct
literal of it. Inside this repo this branch adds that one line —
`x_edges: None,`, with a comment where the file is somebody else's benchmark —
at **23** sites outside this directory, two of which `main` added under the
branch (its periodic-wrap tests). None of their cases changed: every one of
them grades y and/or z or nothing at all.

Outside it there are 22, in five sibling repos: `dev_field_efvm` (14),
`dev_couple_dem_cfd` (4), `dev_couple_sph_cfd` (2), `dev_field_fem` (1),
`dev_couple_matrix` (1). Every one needs the same one-line addition and nothing
else. `DOWNSTREAM-x_edges.patch` in this directory is the mechanical patch for
`dev_field_efvm`, generated and used to prove that tier still builds; the other
four are a `grep -n 'z_edges: ' -r <repo>` away. They are carried as FOLLOWUPs
because they are other repositories' PRs, not this one's.

## What is reusable

See the PR's `PROMOTE:` FOLLOWUPs. In short: the per-cell Gauss-closure assembly
and the "falsify the gate by recomputing it wrongly" pattern are both generic
mesh diagnostics that three other benches restate in their own words.
