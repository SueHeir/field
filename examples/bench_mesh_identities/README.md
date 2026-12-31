# bench_mesh_identities — FIELD's mesh metrics, against closed form

Every finite-volume result on FIELD — `dev_field_efvm`'s fluxes, `dev_field_fem`'s
element Jacobians, `dev_field_lbm`'s streaming — reads five numbers out of the
mesh substrate and trusts them without checking: a **cell volume**, a **face
area**, a **face normal**, a **face centroid**, and the promise that the normal
one cell sees across a face is the exact negation of what the cell on the other
side sees. A wrong one of those is an **O(1), refinement-proof** error in every
flux above it, and it never presents as "the mesh is broken". It presents as
"the solver is a bit off".

Before this directory, FIELD gated those numbers through two `#[test]`s in
`field_amr` on one hard-coded refinement pattern, and `field_core`'s own
`UniformMesh` geometry tests never looked at a face centroid at all.

This bench checks them against **closed form**, on three mesh families, serially
and under MPI. It is deliberately the cheap, exact half of the problem:

> **Identity checks only. No convergence ladder and no manufactured solution.**

Every number here is the residual in an identity that holds exactly, in the
continuum, for any mesh made of axis-aligned boxes. Nothing converges, nothing is
fitted, no band depends on resolution, and the whole sweep runs in seconds. That
is the point — see [The follow-on rung](#the-follow-on-rung) for what is
deliberately *not* here and why.

**Evidence tier: *exact identity*** (FIELD's sharpest tier), with two parts
flagged ***self-consistent***: the analytic geometry of the ghost band *outside
the physical domain* is the substrate's own documented extrapolation rule
restated, and the reflux cross-check compares two enumerations built in the same
loop. Both are called out in [Where this is weak](#where-this-is-weak), which
also records that the ghost band *inside* the domain is no longer in that
position — it has an independent reference now, the owner rank's own geometry,
and this bench's oracle reads it the same way the owner does.

## Result in one line

All three families satisfy **every** identity to round-off (most of them to
*exactly* zero) on **all six runs** — including bitwise-exact normal
antisymmetry across the ghost layer on four ranks — and `for_each_face` emits
every face exactly once on all three.

That is a **change of result**. As first measured, `field_amr`'s `ForestMesh`
satisfied every **area** and **volume** identity exactly — the 2:1 sub-faces
telescope perfectly — but **failed the two identities that read a face
centroid**, by exactly the derived magnitude, and emitted every same-level
coarse face four times. Both defects are now fixed in
`crates/field_amr/src/lib.rs`; see [The two defects this
found](#the-two-defects-this-found) for the measurement, the algebra and the
fix. The five rows that were pinned expected failures are now gated against the
same plain bands as everything else, so the gate goes **red on a regression**
rather than expecting the defect.

Two of the eighteen runs used to be **red**, and the red was *this bench's*
fault: `629ab09` changed `UniformMesh` to slice every in-domain ghost edge out
of the global edge array, and `StructuredSpec::boxes` went on extrapolating the
rank-local end spacing, so the `stretched` family's two 4-rank arms that split a
graded axis failed by exactly `r^ng − 1`. The oracle now slices the global array
too, the gate is green, and the derivation and the before/after exit codes are
in [The gate was red because the oracle was
stale](#the-gate-was-red-because-the-oracle-was-stale).

## The five identities

| id | identity | reads |
|---|---|---|
| **I1** | `Σ_f ± A_f n̂_f = 0` over the closed surface of every owned cell | areas, normals |
| **I2** | `V = (1/3) ∮ x·n dA`, from the **stored** face areas and face centroids | areas, normals, **centroids** |
| **I3** | stored face area and face centroid equal the analytic values of the cell's box; so do `cell_volume`, `cell_centroid` and `StructuredMesh::spacing` | everything |
| **I4** | the normal the two cells sharing a face see is an exact negation — within a rank, **across the ghost layer** (cross-rank), and **across a 2:1 coarse/fine face** | normals |
| **I5** | every metric is invariant under a uniform translation and scales as `λ¹` (centroids), `λ²` (areas), `λ³` (volumes) under a uniform dilation | everything |

Why these five and not others. I1 is the sharpest single statement that face
geometry is self-consistent; a mesh that fails it has a conservation error no
refinement removes. I2 is the only identity here that reads the face **centroid**,
so it is what separates "the areas telescope" from "the face is sampled in the
wrong place" — and it is exact for a box precisely because the face centroid is
the area-weighted mean of the face, which is the claim under test. I3 is the
direct comparison against closed form, the one that catches an area that is right
in aggregate but wrong per face. I4 is what a conservative flux needs and what
every halo exchange and every reflux pass silently assumes. I5 catches the class
of bug that no identity on a single mesh can see: a metric built from a
hard-coded unit assumption, a dimensionally wrong product, or a centroid taken
as a midpoint of *indices* rather than of coordinates. All five hold for any
axis-aligned box mesh, which is why one implementation runs on all three
families.

### How the analytic truth is produced

The comparison is only meaningful if the "exact" value does not come from the
thing under test. For every cell, `src/main.rs` builds a `CellBox` — exact
centre and exact extents — from the **mesh specification** (domain bounds, cell
counts, the stretch edge array, the refinement list) and never from
`cell_volume`, `cell_centroid` or `spacing`. On the forest the match is made
through a quarter-cell integer lattice: a two-level 2:1 forest can only place a
leaf centre at `lo + k·(dc/4)`, and `k`'s parity fixes the level, so the integer
coordinate of a *reported* centroid determines the whole analytic box and the
residual from the integer is itself the centroid-exactness measurement.

## The three mesh families

| family | mesh | what it adds |
|---|---|---|
| `uniform` | `UniformMesh`, 16³ cells, `ng = 2`, unit cube | every edge length a power of two, so every analytic value is exactly representable and the identities can be expected at *exactly* zero, not merely inside the band |
| `stretched` | `UniformMesh`, 16³, `ng = 2`, box `1×2×3`, geometric `y_edges` (ratio 1.15, expanding) and `z_edges` (ratio 0.9, **contracting**) | per-cell varying `dy`/`dz`, a non-cubic domain, and no exactly representable widths, so the round-off band has to do real work. x stays uniform: `UniformMesh` carries explicit edges only in y and z |
| `forest` | `field_amr::ForestMesh`, 6³ coarse base cells on a `1.5³` box (`dc = 0.25`), three coarse cells split 2×2×2 | a **2:1 refined patch**. The refinement list is two *adjacent* coarse cells plus one *isolated* one, which covers all three interface kinds in one mesh: coarse/coarse, fine/fine (inside the patch), and 2:1 coarse/fine (all six sides of the isolated cell, and the outer sides of the patch) |

Each family runs at five variants of the map `x → s·x + t`, which is what feeds
I5: `base` (identity), `translate` (`t = (0.37, −1.25, 2.5)` — deliberately
mixing an exactly representable offset with one that is not, so the run cannot
pass by accident on dyadic arithmetic), `dilate2` (`s = 2`, exact), `dilate1p3`
(`s = 1.3`, not exact) and `shrink` (`s = 1/16`, the small-`s` direction, where a
dimensionally wrong product shows up with the opposite sign).

## The runs

| case | what it is |
|---|---|
| `serial-r1` | all three families, all five variants, single process |
| `mpi-r1` | the single-rank MPI control: the two structured families must find **zero** cross-rank faces |
| `mpi-r2` | two ranks, `factor_decomposition`'s own choice |
| `mpi-r4` | four ranks, `factor_decomposition`'s own choice (`2,2,1` on a 16³ grid) |
| `mpi-r4-122` | four ranks forced to `1,2,2` — a y/z split |
| `mpi-r4-411` | four ranks forced to `4,1,1` — an x pencil |

The 4-rank runs are what make I4 a measurement rather than a restatement. Within
one rank FIELD emits one record per face, consumed `+area_normal` by the `owner`
and `−area_normal` by the `other`, so antisymmetry is *structural*. At a
subdomain boundary it is not: the face is emitted **twice**, once by each rank,
from independent coordinate arrays and independent index arithmetic. The bench
keys every such face by its **global** geometric identity (axis, global
cell-edge plane index along that axis, and the two global transverse cell
indices), gathers them to rank 0, and requires each key to appear exactly twice,
from two different ranks, with the signed normal an exact **bitwise** negation
(`n_a + n_b == 0.0`, no tolerance) and the stored area bitwise equal. Three
process grids are run so the split is exercised on each axis.

`ForestMesh` is single-rank by construction — its halo plan is empty and
`field_amr`'s own docs call it "a pure-Rust, single-rank demonstration" — so the
forest arm runs serially only. `sweep.py` asserts that rather than letting a
missing arm look like a pass. The coarse/fine half of I4 is therefore where the
forest's antisymmetry is measured.

## The bands, pre-registered

Three constants, fixed before the first run, none of them fitted to output.

| band | value | applies to | why that number |
|---|---|---|---|
| **EXACT** | `0`, no slack | every count, and every residual that must vanish bit for bit | a count is an integer; a bitwise identity has no round-off |
| **ROUNDOFF** | `1e-14` | residuals normalised by the quantity whose floating-point cancellation produces the identity | ≈ 45 ulp at f64. Each identity is O(10) operations on operands of like magnitude, so the bound is a small multiple of `eps`; 45 ulp leaves room for an ulp-level difference between two hosts, two architectures, or two MPI ranks, and for nothing larger |
| **DEFECT** | `1e-9` | residuals normalised by the **cell** scale | a real metric defect is O(1) in cell units — the one this gate found was `0.25`. `1e-9` is five orders of magnitude below any defect and three above the worst round-off ever measured here (`2.3e-14`) |

### Why two bands and not one

A coordinate residual has two honest normalisations and they answer different
questions, so the bench reports both.

Divide the deviation by the **domain** diagonal and you get the floating-point
noise floor, because the absolute error in a coordinate is bounded by
`eps·|x|` — a figure a fixed band can be stated against. Divide it by the
**cell** diagonal and you get the magnitude a flux actually feels, which is what
a defect is O(1) in. Neither alone is honest: a cell-relative round-off band
silently *widens* as the domain moves away from the origin (the translated
stretched case reaches `2.3e-14` in cell units from pure round-off, with
`|x|/h ≈ 41`), and a domain-relative defect band silently *narrows* as the mesh
is refined. So `i3_cent_local` / `i3_cent_ghost` are domain-normalised and gated
at ROUNDOFF, and `i3_cent_flat` / `i3_cent_jump` are cell-normalised and gated at
DEFECT. The same reasoning splits I2: `i2_cond` divides by `(1/3) Σ|x_f·A_f n̂_f|`,
the sum of the term magnitudes the identity cancels, and is gated at ROUNDOFF;
`i2_rel` divides by the cell volume and is gated at DEFECT.

### Pinned expected failures — now none

Five rows were **pinned to a derived value** rather than passed, each asserting
that a measured substrate defect was *exactly* its predicted magnitude — so the
gate went red if the defect grew, **and** red if the defect was fixed, which was
the signal to promote the row to a plain band. Pinning an exactly derived number
is not widening a band: `1e-14` and `1e-9` were untouched, and no row was moved
into a pin after seeing a number.

**All five have now been promoted**, because both defects were fixed in
`crates/field_amr/src/lib.rs` (the face between two leaves is the shared side of
the *finer* of them). The table is kept because it is the derivation a reader
needs to check the regression gate, and because the magnitudes are what a
regression would look like:

| former pinned row | derived value | now gated at | derivation |
|---|---|---|---|
| `forest i2_rel` | `0.25` | DEFECT `1e-9` | a jump face's stored centroid sat `3h_f/4` from the fine leaf's centre along the normal instead of `h_f/2`, so that face contributed `h_f³/4` instead of `h_f³/6` — an **excess of `h_f³/12` per jump face**. A fine leaf with 3 jump faces recovered `V + 3·V/12 = 5V/4`, a relative error of exactly **1/4** (the sign was **high**, not low). Transverse offsets cancelled exactly: `x_f·n̂` reads only the normal component, and `i1_closure = 0`, so the recovered volume was origin-independent |
| `forest i3_cent_jump` | `0.25` | DEFECT `1e-9` | the stored centroid sat `(h_f/4, h_f/4, h_f/4)` from the true sub-face centroid, i.e. `√3·h_f/4`, against a cell diagonal of `√3·h_f`: exactly **1/4** |
| `forest i3_cent_local` | `1/48` | ROUNDOFF `1e-14` | the same deviation against the **domain** diagonal: `(√3·dc/8) / (√3·1.5)` = **1/48** |
| `forest i4_bytedups` | `2217` | EXACT `0` | every record of one `(owner, other)` pair was byte-identical (the centroid was a function of the pair alone), so the count was 3 per same-level coarse interface. This mesh has 739: `1344` adjacent coarse pairs `− 588` ghost/ghost `− 17` touching a refined cell. `3 × 739 = ` **2217** |
| `forest i2_cond` | *(not pinnable)* | ROUNDOFF `1e-14` | the same defect as `i2_rel` through the condition-aware normalisation. That divisor grows as the domain moves away from the origin, so the residual was origin-dependent (`1.1e-2` translated, `5.3e-2` at the origin) and only its *presence* could be gated |

A regression to the old geometry is `0.25` against a `1e-9` band, `1/48` against
a `1e-14` band, and `2217` against an exact zero — three independent red rows,
plus three structural counts (`faces`, `faces_boundary`, `i4_pair_mult`) that the
duplicate emission also moves. That is what "promote the row so the gate goes red
on regression" bought.

## Measured results

### How the committed numbers were produced

Two architectures, by the convention `tools/benchcompare.py` fixes for this
directory: `results/*.json`, `plots/mesh_identities.svg` and `crosscheck.json`
come from **`linux-x86_64`** (x86-64 Linux, rustc 1.96.1, `build` queue) — the
platform CI gates on — and `results_arm64/*.json` from **`macos-arm64-b`**
(aarch64 Darwin, current stable rustc) via `mac-run`. Both arms ran the CI entry
point, `python3 tools/registry.py gates --only bench_mesh_identities`, so what is
recorded here is the gate and not a hand-driven invocation of `sweep.py`. The
whole sweep is seconds-cheap by design — six processes, the largest four ranks —
so it can never be the arm of a goal that runs out of wall clock.

**One host short of what was intended, and said rather than hidden.**
`results_arm64/` previously came from `macos-arm64-a`; it now comes from `macos-arm64-b`
because `macos-arm64-a` was at its `mac-run` slot limit with other agents' jobs for the
whole measurement window (`mac-run --status` → `OK active=4/4`, repeatedly, over
about an hour) and never got a slot. So this revision has **two** hosts and two
architectures, not three, and the aarch64 arm is one machine. `macos-arm64-b` ran the
full six-case sweep twice, before and after the final doc edits, and reproduced
`results_arm64/` byte for byte the second time; four of its six files differ
from `macos-arm64-a`'s previous copy in the `host` string alone.

**The gate passes on both architectures and the two records are bit-identical**
over every compared field; the cross-architecture comparator reports that rather
than gating it, for the reason given in [The record
comparators](#the-record-comparators). `i3_vol` and `i3_cellcent` are
`0.000000000000e0` on every `stretched` case on both.

**One thing this does *not* make green, and it is not this bench.** On the same
host and the same tree, `cargo test --release` (the default-member set, which is
CI's second step) fails to **compile** at
`examples/bench_amr_conservation/main.rs:797` — `error[E0063]: missing field
x_edges in initializer of UniformMeshConfig`, from `field_core`'s new x-grading
axis. That file is untouched by this change and the same error is on
`origin/main` at `3f42048`; the *Validation gates* step is now green, and that
one is the step this benchmark owns, but FIELD's CI job still stops before
reaching it. Recorded here rather than silently fixed, because an example that
is not this one is out of scope; it is carried as a `FOLLOWUP`.

**All six runs are now green, on all three families:**

| family | runs | worst round-off residual (band `1e-14`) | worst cell-scale residual (band `1e-9`) | exact-zero counts |
|---|---|---:|---:|---|
| `uniform` | all 6 | `4.649e-15` | `4.750e-15` | all 0 |
| `stretched` | all 6 | `8.565e-15` | `2.314e-14` | all 0 |
| `forest` | serial | `1.348e-16` | `3.553e-15` | all 0 |

| former pinned row | before the fix | after the fix | gated at |
|---|---|---|---|
| `forest i2_rel` | `2.500000e-01`, all 5 variants | `≤ 1.212806e-15` | DEFECT `1e-9` |
| `forest i3_cent_jump` | `2.500000e-01`, all 80 jump sides | `≤ 7.889078e-16` | DEFECT `1e-9` |
| `forest i3_cent_local` | `2.083333e-02` (= 1/48) | `≤ 1.348e-16` | ROUNDOFF `1e-14` |
| `forest i4_bytedups` | `2217` | `0` | EXACT `0` |
| `forest i2_cond` | `1.100191e-02 .. 5.263158e-02` | `≤ 1.347562e-16` | ROUNDOFF `1e-14` |
| `forest faces` / `faces_boundary` / `i4_pair_mult` | `3060` / `864` / `4` | `843` / `216` / `1` | derived counts, exact |

What the family rows mean in detail:

- **`uniform`** — every identity satisfied; `i1_closure` is **exactly 0.0** at
  every variant, and so are `i2_cond`, `i2_rel`, `i3_vol`, `i3_area_*`,
  `i3_cent_*`, `i3_spacing` and every `i5_*` row at `base`, `dilate2` and
  `shrink`, the three variants whose arithmetic is exactly representable. The
  `translate` and `dilate1p3` variants sit at a few `1e-15`, which is the
  round-off the band exists for.
- **`stretched`** — same, with the largest figures in the sweep: `i3_cent_flat`
  reaches `2.314e-14` in *cell* units on the translated case, where
  `|x|/h ≈ 41`, and `7.12e-16` in *domain* units on the same row. That pair is
  the clearest illustration of why two normalisations are reported. All six of
  its runs now report the **identical** worst figures — `8.565e-15` round-off
  and `2.314e-14` cell-scale — and `i3_vol` and `i3_cellcent` are **exactly
  `0.0`** on every one of them, serial and 4-rank alike. That is not a
  tolerance being met; it is the partition-invariance of `629ab09` showing up as
  a bitwise identity once the oracle reads the global edge array the way the
  owner rank does. Two of these six runs were red before that change landed in
  the oracle — see the next section.
- **`forest`** — now every identity to round-off, areas, volumes *and* sampling
  points: `i1_closure`, `i3_area_local`, `i3_area_ghost`, `i3_vol`,
  `i3_cellcent`, `i3_lattice`, `i4cf_telescope` and `i4cf_antisym` are still
  exactly `0.0`, `i3_cent_flat` and `i3_cent_jump` are now both at round-off,
  and `i4_bytedups` is `0`.

**Structural counts**, all derived rather than measured and all matched exactly.
Three of the forest rows moved with the `for_each_face` fix and are the other
half of the regression gate — a duplicate-emission regression shows up here as
well as in `i4_bytedups`:

| count | derived | measured |
|---|---|---|
| `uniform`/`stretched` face records | `3·Π n + Σ_a np[a]·Π n / n[a]` | 13056 serial, 13312 on `[2,1,1]`, 13568 on `[2,2,1]` and `[1,2,2]`, 13824 on `[4,1,1]` |
| `uniform`/`stretched` records per cell pair | 1 (a structured grid never splits a face) | `i4_pair_mult = 1` |
| `uniform`/`stretched` physical-boundary faces | `2·Σ_a Π n / n[a]` = 1536, independent of the process grid | 1536 |
| `forest` face records | `739` coarse/coarse `+ 4·16` coarse/fine `+ 4·1` fine/fine across the patch `+ 12·3` sibling | **843** (was 3060) |
| `forest` physical-boundary faces | `6·36`, the base grid's own sides, one record each | **216** (was 864) |
| `forest` records per cell pair | 1, as on the structured families: a 2:1 interface is four *distinct* faces, one per fine leaf | **`i4_pair_mult = 1`** (was 4) |
| `forest` coarse/fine interfaces | 6 around the isolated refined cell `+ 5 + 5` around the adjacent pair | `i4cf_jump_sides = 16`, `i4cf_jump_faces = 64`, 4 sub-faces each |
| `forest` jump-adjacent `(cell, side)` pairs | 16 coarse sides `+ 64` fine sides | `i3_jump_sides = 80` |

**I4 across the ghost layer**, the part that needs more than one rank:
`Σ_a (np[a]−1)·256` cross-rank faces — **256** at 2 ranks (`[2,1,1]`), **512** at
`[2,2,1]` and `[1,2,2]`, **768** at the `[4,1,1]` pencil — each seen by exactly
two ranks, with the signed normal an exact **bitwise** negation and the stored
area bitwise equal. `g_not_two`, `g_same_rank`, `g_sign_bad`, `g_area_bad` and
`g_nokey` are **0** at every grid, and `g_cent ≤ 4.75e-16` of the domain
diagonal. The single-rank MPI control finds **0** cross-rank faces, as it must.

### The gate was red because the oracle was stale

For two revisions of this directory `sweep.py` exited **1** with **20
violations**, all of them `stretched` `i3_vol` / `i3_cellcent` on the two 4-rank
grids that split a **stretched** axis (`mpi-r4` = `2,2,1`, `mpi-r4-122` =
`1,2,2`), and that red was the one thing keeping FIELD's CI *Validation gates*
step failing. **It was this bench's own analytic model that was wrong, not
`UniformMesh`.** That is now fixed in `StructuredSpec::boxes`.

**Before and after, exit codes read from the process and not from a pipe**, both
through the CI entry point (`python3 tools/registry.py gates --only
bench_mesh_identities`) rather than `sweep.py` directly:

| tree | host | gate exit | result |
|---|---|---:|---|
| the oracle as it stood (`main` at `5c1dc20`) | `macos-arm64-b` / aarch64 | **1** | `CHECKS FAILED: 20 gate violation(s)` |
| this branch | `macos-arm64-b` / aarch64 | **0** | `ALL CHECKS PASSED: 117 rows over 6 cases` |
| this branch | `linux-x86_64` / x86-64 | **0** | `ALL CHECKS PASSED: 117 rows over 6 cases` |

The 20 before-violations were exactly the ten `stretched` variants × two metrics
on the two grids, at the magnitudes derived below:

```
mpi-r4      stretched/{base,translate,dilate2,dilate1p3,shrink}
            i3_vol      = 3.225000e-01   i3_cellcent = 7.942712e-03
mpi-r4-122  stretched/{base,translate,dilate2,dilate1p3,shrink}
            i3_vol      = 6.327160e-01   i3_cellcent = 1.251831e-02
```

**The derivation, which is what identifies the stale side.** The residuals are
exactly `1.15² − 1 = 0.3225` on the y-split grid and `1.15²/0.9² − 1 =
0.632716` when y and z are both split. A linear extrapolation gives the `k`-th
ghost the end cell's own width where the truth is that width graded `k` cells
further on, so the relative *width* error is a clean power of the ratio —
`r^k − 1` on the low side, `r^−k − 1` on the high side — and relative *volume*
errors multiply across axes. At `ng = 2` that is `1.15²` on the `2,2,1` grid (a
y-low ghost) and `1.15²/0.9²` on `1,2,2` (y-low and z-high in one corner cell),
to the last printed digit. Nothing but a geometric-against-linear comparison
produces powers of the ratio on the nose, which is what says the comparison, not
the mesh, is at fault. `src/main.rs`'s ghost-box model built the band as
`interior[0] − k·d_left`, which is **verbatim the rule `field_core` used before
commit `629ab09`** ("make stretched-mesh ghost geometry partition-invariant").
That commit changed the substrate to slice every ghost edge out of the *global*
array wherever the ghost has an owner — the right rule, and exactly the one this
README's [Where this is weak](#where-this-is-weak) item 1 said the substrate
*should* adopt. `629ab09` and this bench's green run were developed on branches
that forked from each other and met for the first time in the merge `bf2cc65`,
with nobody re-running the sweep. **The substrate was right and the bench's
"exact" model was stale**, so the oracle is what moved.

`StructuredSpec::boxes` now takes every edge out of `self.edges(d)` wherever the
global edge index `off − ng + k` is in `[0, n_global]`, and extrapolates from
the **global** end spacing only outside the physical domain — the same two
branches, in the same order, as `field_core`'s `build_local_arrays`. The result
is not "inside the band" but **bitwise**: `i3_vol` and `i3_cellcent` are
`0.000000000000e0` on every `stretched` case, serial and 4-rank alike, and all
six `stretched` runs now report the identical worst figures. The out-of-domain
band is untouched, which is why the boundary ranks' numbers and the whole serial
run are unchanged to the last digit from the previously committed records.

Nothing in `field_core`, `field_amr` or any other `src/` was touched: the whole
change is `examples/bench_mesh_identities/src/main.rs`, and the diff is confined
to the per-axis edge loop inside `StructuredSpec::boxes`.

The committed `results/*.json`, `results_arm64/*.json`,
`plots/mesh_identities.svg` and `crosscheck.json` are the green run. The plot's
own footer now says `GATE: PASSED`.

## The two defects this found

Both were in `field_amr::ForestMesh`, both were first measured here, and **both
are now fixed** — see [The fix](#the-fix) below for the one statement they both
follow from. The sections below are written in the past tense and kept in full:
the algebra is what the regression gate is derived from, and the reproducers are
what a reader checks it with.

### 1. A coarse/fine face centroid was the midpoint of the two cell centres

`ForestMesh::from_config` set, for every face it emitted:

```rust
let centroid = [
    0.5 * (leaves[owner].center[0] + leaves[other].center[0]),
    /* ... */
];
```

For a **same-level** face that is the face centre, and the bench measured it as
exactly right (`i3_cent_flat = 0`, every variant). Across a **2:1** interface it
was not. Take the coarse cell's lower corner as the origin and let `dc` be the
coarse width. A fine leaf in the `(+,+,+)` octant has its centre at
`0.75·dc` on each axis; the coarse neighbour across `+x` has its centre at
`(1.5, 0.5, 0.5)·dc`. The midpoint is `(1.125, 0.625, 0.625)·dc`, while the true
centroid of that fine sub-face is `(1.0, 0.75, 0.75)·dc` — off by `dc/8` along
the normal **and** `dc/8` on *both* transverse axes.

Consequences, as measured:

- **`i2_rel = 0.25` exactly**: a jump-adjacent fine cell's volume, recovered from
  its own stored face metrics by the divergence theorem, was 25% **high**. Any
  discretisation that integrates a flux at the face centroid — a diffusive flux,
  an FEM face integral, a second-order reconstruction — inherited that as an O(1)
  error in every jump-adjacent cell.

  The signed deviation `(1/3)∮x·n / V − 1` took exactly **three** non-zero
  values on this mesh, and all three follow from the one defect — `+k/12` for a
  fine leaf with `k` jump faces, `−m/24` for a coarse cell with `m` jump sides:

  | signed deviation | cells | which |
  |---|---:|---|
  | `+1/4` | 16 | fine leaves with 3 jump faces (all 8 of the isolated patch, plus the 8 outer-corner leaves of the adjacent pair) |
  | `+1/6` | 8 | fine leaves with 2 jump faces — the leaves of the adjacent pair whose third outward face is the fine/fine interface, which is sampled correctly |
  | `−1/24` | 16 | the coarse cell on the other side of each of the 16 coarse/fine interfaces |

  `i2_rel` is a maximum of absolute values, so it reported `0.25`; the spectrum
  above is what the sign-carrying probe measured. The `−1/24` row is the same
  arithmetic from the coarse side: the four sub-face centroids all sat `dc/8`
  *inside* the true face plane, so the coarse cell's jump side contributed
  `dc³/8` instead of `dc³/6`.
- **`i3_cent_jump = 0.25` exactly**, on all 80 jump-adjacent `(cell, side)`
  pairs, at every one of the five transform variants.
- Nothing else: `i1_closure`, `i3_area_local`, `i3_area_ghost`, `i3_vol`,
  `i3_cellcent`, `i4cf_telescope` and `i4cf_antisym` were all exactly 0 on the
  same mesh. **The areas and volumes were right; only the sampling point was
  wrong.** That is the sharpest possible localisation of the defect, and it is
  why I2 is in this bench at all: no area-only identity can see it.

Minimal reproducer (no MPI, no solver, `cargo test`-sized):

```rust
use field_amr::{ForestConfig, ForestMesh};
use field_core::{AdaptiveMesh, FvMesh};   // AdaptiveMesh: `cell_level` lives there

let mesh = ForestMesh::from_config(&ForestConfig {
    ncx: 3, ncy: 3, ncz: 3,
    bounds_lo: [0.0; 3], bounds_hi: [3.0; 3],
    refine: vec![[1, 1, 1]],              // one 2:1 patch, dc = 1.0
});
// Recover each cell's volume from its own stored face metrics:
//     V = (1/3) * sum_f (+/-) x_f . (A_f n_f)
let mut v = vec![0.0; mesh.n_cells_total()];
mesh.for_each_face(&mut |f| {
    let xn = (0..3).map(|d| f.centroid[d] * f.area_normal[d]).sum::<f64>();
    v[f.owner] += xn / 3.0;
    v[f.other] -= xn / 3.0;
});
for c in 0..mesh.n_cells_total() {
    if mesh.is_local_cell(c) && mesh.cell_level(c) == 1 {
        // FAILS: v[c] is 1.25 * mesh.cell_volume(c) for all 8 fine leaves of
        // this single-patch mesh (each has 3 jump faces). The 6 coarse cells
        // across the interface sit at 1 - 1/24 of their volume.
        assert!((v[c] / mesh.cell_volume(c) - 1.0).abs() < 1e-12);
    }
}
```

That reproducer now passes. Before the fix it failed on all 8 fine leaves and
all 6 coarse neighbours of the single-patch mesh; it is committed as
`field_amr`'s `divergence_theorem_volume_from_stored_face_metrics`, run at three
configurations including one with non-dyadic bounds.

### 2. `for_each_face` emitted a same-level coarse face four times

`FvMesh::for_each_face` is documented to "visit every face exactly once".
`ForestMesh` walks fine-slot interfaces, so a same-level coarse/coarse interface
was emitted as its 4 fine sub-slots — and because the record's centroid and
area-normal were both functions of the cell pair alone, those 4 records were
**byte-identical**. `i4_bytedups = 2217` (derived above).

This broke **no identity in this bench**: the four quarter-areas telescope to the
coarse area exactly (`i3_area_local = 0`), and the ±convention kept the pair
antisymmetric (`i4_pair_antisym = 0`). It was still a real contract violation,
and it mattered for any face loop that is not a pure sum — a face count, a
per-face limiter, a face-indexed array, an `O(n_faces)` cost model, or a scheme
that writes rather than accumulates (`dev_field_lbm`'s streaming is one). It also
made the forest's face work 4× larger than it needed to be on every same-level
interface.

### The fix

Both defects follow from the same missing statement, and one sentence fixes
both:

> The face between two leaves is the **shared side of the finer of them**.

In `ForestMesh::from_config` that single statement decides all three of the
things that were wrong:

| it decides | consequence |
|---|---|
| **the centroid** | transverse axes: the finer leaf's centre, which *is* the centre of the face's own footprint. Normal axis: the plane where the two leaves meet, i.e. the finer leaf's own side. Defect 1 gone — and note the old midpoint is still right whenever the two leaves are the same size, which is exactly why `i3_cent_flat` was already 0 |
| **the area** | the finer leaf's side area. Same-level interfaces now carry the **full** shared side rather than a quarter of it, 2:1 interfaces still carry one fine sub-face each |
| **which slot pair emits it** | a 2:1 face is reached from exactly one slot pair, because a fine leaf occupies a single slot. A same-level face is reached from 2×2 slot pairs, because both leaves span two slots on each transverse axis — so only the lowest emits, and the other three are skipped. Defect 2 gone |

No area and no volume moved: `4·(dc/2)²` and `dc²` are the same number bit for
bit, because halving and quadrupling are exact in binary floating point, so
`i3_area_local` and `i4cf_telescope` are still exactly `0` at every variant.

Both defects were first found by the predecessor goal
`cfd-field-mesh-metrics-retry` (branch `auto/cfd-field-mesh-metrics-retry`,
commit `ba9b003`), then re-derived here from closed form rather than inherited,
with the analytic magnitudes added. The fix landed on branch
`auto/cfd-field-amr-face-geometry-defects`.

## The follow-on rung

**Deliberately not here: the operator MMS.** That rung now exists, as
[`examples/bench_mesh_operators/`](../bench_mesh_operators/README.md): a
manufactured-solution convergence ladder for the face divergence and the
two-point Laplacian, on three mesh families, with a pre-registered order band
per arm. It is a separate directory, not a section of this one, and the rest of
this section records why.

Why it is a separate rung and not this one. The identities above are *necessary
and not sufficient*: a mesh can get every area, every volume and every sampling
point exactly right and still be inconsistent at higher order, and nothing in
this directory would notice. But an MMS ladder is a different kind of
experiment — it needs several resolutions, a wall-clock budget, a convergence
estimator and a band derived from an analysis of the stencil, and it can *fail
for reasons that have nothing to do with the mesh*. Two previous attempts
(`cfd-field-mesh-metric-operator-mms`, `cfd-field-mesh-metrics-retry`) tried to
land the identities and the ladder together on a four-family, five-level scope
and ran out of wall clock, losing both. Splitting them means the exact half can
never be the thing that does not finish: this whole sweep runs in seconds and is
deterministic.

The ladder is also now **better posed** because of the fix above, and that is
measured rather than argued. `bench_mesh_operators` was built while defect 1 was
still live and pre-registered four of its thirty bands *to the defect*: FIELD's
face divergence at a 2:1 interface read order **0** in `L∞` — an `O(1)`,
refinement-proof error — which is the same arithmetic as `i2_rel = 0.25`, seen
through a different instrument. With the fix in, those four bands were
re-registered at the counterfactual arm's band and the measured order moved
`−0.014 → +0.884`. So:

- an AMR divergence arm that reads a degraded order is now a statement about the
  **operator** (a quadrature-order mismatch between the two sides of a coarse
  cell), not about the mesh's sampling point;
- the residual first order at the jump is what a flux correction, not a better
  centroid, has to fix — which is a sharper conclusion than either bench could
  have reached alone.

The same confound is **not** removed on `field_p4est`, which neither bench
measures: no p4est arm exists in either. An earlier revision of this README said
the predecessor goal had found the same defect on a real p4est forest; that
claim is unsupported and withdrawn — see [What this bench does not
cover](#what-this-bench-does-not-cover).

## Who else reads these metrics

FIELD's rule for anything that lands in `field` itself is "useful for me, and
useful for someone else". The *directory* adds no `src/`; the change that fixed
the two defects it found does, in `crates/field_amr/src/lib.rs`, and the rule is
why that was allowable: a face centroid and a once-per-face face loop are
generic mesh-substrate geometry with named second and third consumers, not CFD
physics. That is also why the contract is gated at the substrate level rather
than inside `dev_field_efvm`:

- **`dev_field_fem`** — its element Jacobians and face integrals read exactly
  these metrics. A finite-element face integral is evaluated *at the face
  centroid*, so defect 1 below was an O(1) error in a `dev_field_fem` face term
  on any AMR mesh, by the same arithmetic that made `i2_rel = 0.25`. Its element
  volumes are `cell_volume` and nothing else. Defect 2 mattered to it twice
  over: a face-indexed array of basis-function traces would have had four
  aliasing entries per same-level interface.
- **`dev_field_lbm`** — its streaming step relies on exactly the antisymmetry
  I4 gates: a population that leaves one cell across a face must arrive in the
  neighbour across the same face with the opposite sign, or mass is created at
  the interface. On a decomposed run that is the cross-rank antisymmetry the
  4-rank arm measures bitwise. Streaming across a 2:1 interface also needs the
  face *centroid* to interpolate the incoming population from, which is defect
  1; and LBM streaming **writes** rather than accumulates, so defect 2 was not
  merely wasted work for it — four writes of the same face would have been four
  chances to overwrite.
- `dev_field_efvm`'s inviscid and viscous fluxes, and any future
  conduction/material-response solver: a diffusive flux is a face integral, and
  one that does not close loses energy.

## What this bench does not cover

| not covered | why |
|---|---|
| **order of accuracy of any operator** | the follow-on rung, above. These identities are necessary, not sufficient |
| **`field_p4est`'s forest** | p4est is a C dependency the Macs do not have, and the Macs are this track's first-choice compute. This bench has no p4est arm and does not claim one. **One correction to the previous revision of this row:** it said the predecessor branch found "the *same* coarse/fine centroid defect" on a real p4est forest, so the finding was not `field_amr`-specific. Reading today's `crates/field_p4est/src/mesh.rs`, that does not look right — `make_face` is handed the **finer** cell's `size` and `center` on both sides of a 2:1 interface (the `Coarser` arm passes the local fine cell's, the `Finer` arm explicitly passes `fine.size` / `fine.center`) and sets `centroid[axis] += sign * 0.5 * size[axis]`, which is exactly the corrected `field_amr` rule; and it emits one record per face, so it has no byte-duplicate defect either. That is **code inspection, not a measurement**: it was not re-run, because p4est is absent from the Macs and `linux-x86_64`'s build queue was saturated. Treat the old claim as unsupported and this one as a lead, and see the `FOLLOWUP` for a real p4est arm |
| **non-axis-aligned meshes** | every identity here is specialised to boxes (I3 compares against a `CellBox`). A general polyhedral mesh would satisfy I1, I2, I4 and I5 unchanged but needs a different I3 |
| **more than two refinement levels** | `ForestMesh` is two-level by construction. A 4:1 interface is untested anywhere in FIELD |
| **dynamic regridding** | nothing here rebuilds a mesh mid-run |
| **the halo *exchange*** | `bench_halo_partition` gates that. This bench reads ghost-cell *geometry* only, and never moves a field value |

## Where this is weak

1. ***Self-consistent* outside the domain; partition-invariant, not
   independent, inside it.** The caveat this item used to carry has split in
   two, and both halves have moved since it was written.

   **Outside** the physical domain no rank owns the cell, so there is still no
   independent definition of the truth. `UniformMesh` extrapolates the global end
   spacing outward, the analytic ghost boxes here restate that same rule, and for
   that band I3 therefore checks only that `cell_volume`, `cell_centroid`,
   `spacing` and the stored face areas are *mutually consistent* with it — never
   that the rule is the right one. `bench_stretched_ghost_geometry` is where that
   question is pushed as far as it can be: it gates the out-of-domain band against
   the documented linear continuation **as the documented choice**, and separately
   *measures* the gap against continuing the grading instead
   (`outside_geometric_gap_rel`) — a figure this bench cannot even see.

   **Inside** the domain the caveat is gone. An in-domain ghost has an owner, and
   therefore two independent references: the owner's own `cell_centroid` /
   `cell_volume`, and the closed form of the stretching law. `UniformMesh` now
   slices every such edge straight out of the global edge array, so the two ranks
   evaluate the same expression on the same two `f64`s and agree **bitwise**
   (`629ab09`, on `main`). The wrapped-ghost half — a periodic ghost is the
   opposite end's cell displaced by one period, not a linear continuation off the
   wrong end's spacing — is fixed on the `cfd-field-stretched-ghost-geometry`
   branch, where `bench_stretched_ghost_geometry` is the multi-rank gate for both
   halves. An earlier revision of this item said a ghost band's geometry "should
   be sliced from the global edge array" and called the deviation an open defect
   "recorded by `bench_halo_partition`"; both halves are now fixed, and that
   bench's ladder reports `ghost_geom_max_dev = 0.000e+00` on every row, uniform
   and stretched alike.

   The oracle has now caught up. `StructuredSpec::boxes` used to build the whole
   ghost band by extrapolating the *rank-local* end spacing — precisely the rule
   `UniformMesh` stopped using — which on a uniform axis agreed to within a
   rounding step and on a split geometric axis put the **bench** on the wrong side
   of the comparison, by `r^ng − 1`, for 20 rows. It now slices `self.edges(d)`
   wherever the global edge index is in range and extrapolates from the global end
   spacing only outside the domain. See [The gate was red because the oracle was
   stale](#the-gate-was-red-because-the-oracle-was-stale) for the derivation and
   the before/after exit codes.

   **The honest residual weakness is what the in-domain check now *is*.** The
   oracle and the substrate evaluate the same rule on the same global edge array,
   so they agree bitwise — which is a strong statement about
   partition-invariance and a weak one about the *rule*. What is genuinely
   independent here is that the closed-form geometric law
   (`geometric_edges`, a partial-sum formula rather than a running product) and
   `UniformMesh`'s array arrive at the same edges at all, and that every rank
   agrees with every other. A conceptual error shared by both — a stretching law
   that is not the intended one — would pass. Putting the owner rank's
   *exchanged* value on the other side of the comparison, rather than a restated
   rule, is carried as a `FOLLOWUP`; it is what would make this an exchange-level
   check rather than a geometry-level one.

2. ***Self-consistent*, the reflux cross-check.** `i4cf_reflux_*` compares
   `for_each_face`'s jump faces against `AdaptiveMesh::for_each_coarse_fine_face`.
   Both lists are built in the same loop in `ForestMesh::from_config`, so
   agreement proves they are kept in sync, not that either is right. The
   *analytic* half of the coarse/fine check (`i4cf_telescope`, against the
   `CellBox` side area) carries the real content.
3. **I4's within-rank half is structural.** One record per face plus the
   ±convention makes it an identity about the bench's own bookkeeping. What is
   gated is everything that would break it — `i4_reversed` (a pair emitted in
   both orientations would add instead of cancel), `i4_nonlocal_owners`,
   `i4_orientation` — plus the genuinely independent cross-rank and analytic
   coarse/fine halves. Stated so nobody reads `i4_pair_antisym = 0` as more than
   it is.
4. **One resolution per family.** These are exact identities, so a resolution
   sweep adds nothing in principle — but it means a bug that only appears at,
   say, `ng = 1` or a 1-cell-thick rank is not covered here. The rank ladder in
   `bench_halo_partition` covers the thin-rank direction.
5. **Not an independent reference.** Everything here is FIELD against closed-form
   geometry. It is *verification*, never *validation*: no experiment and no other
   code is involved, which is why the entry lives in `VERIFICATION.md`.
6. **The fix is gated by this bench and by `field_amr`'s own unit tests, and by
   nothing else.** The three tests added alongside the fix
   (`divergence_theorem_volume_from_stored_face_metrics`,
   `face_centroid_is_the_face_centre_not_the_centre_midpoint`,
   `every_face_is_emitted_exactly_once`) are the same identities as I2, I3 and
   `i4_bytedups`, re-asserted inside the crate so a `cargo test -p field_amr`
   catches a regression without the sweep. They are *not* an independent second
   opinion — they read the same closed-form geometry. What no test here covers is
   whether a **solver** built on the corrected metrics now converges at the
   right order at a refinement jump; that is the follow-on rung, below, and the
   reason this fix makes that rung better posed rather than redundant.
7. **The pin machinery is now unexercised.** `PINS` is empty, so `check_pin` and
   the "a pin that is never reached is a gate that silently stopped gating"
   guard run against nothing. Both are kept deliberately — pinning a measured
   substrate defect at its derived magnitude is part of this bench's method, and
   the five entries it carried are documented above — but a reader should know
   that path is no longer covered by a passing run.

## Running it

```
python3 examples/bench_mesh_identities/sweep.py     # the whole gate; exit 0 = pass
```

`sweep.py` builds `--release`, runs all six cases, gates every row, writes
`results/*.json` and regenerates `plots/mesh_identities.svg`. It needs `mpirun`
on `PATH` and no third-party Python (the SVG is hand-built, so it regenerates
byte-identically on every host). The binary can also be driven directly:

```
cargo run --release -p bench_mesh_identities -- serial
mpirun -np 4 target/release/bench_mesh_identities mpi
mpirun -np 4 target/release/bench_mesh_identities mpi 1,2,2
```

## The record comparators

`sweep.py` now diffs its own numbers, through `tools/benchcompare.py`, which is
the single implementation of two comparators several FIELD benchmarks were
writing for themselves.

**Recorded baseline — `results/` against its committed self.** Every run writes
`results/*.json` and then diffs it, field by field over the whole nested
record, against the copy committed at `HEAD`. This is the regression check that
needs no second committed directory: the committed records *are* the recorded
"before". It **refuses**, and fails the sweep, rather than reporting, when the
two sides are not comparable — a case added or dropped, a field added or
dropped at any depth, a changed sample count, or a case pair whose declared
target differs. Comparing the intersection instead would mean that deleting a
case from the baseline made the check easier.

**Cross-architecture — `results/` against `results_arm64/`.** `results/` is
x86-64 Linux, the platform CI gates on; `results_arm64/` is the same cases on
aarch64 Darwin (a Mac mini). Reported, **never gated**: a last-bit difference
from FMA contraction or a different libm is a legitimate platform difference,
not a regression, and failing a build over one would make a new host a red
build. The comparison exists so that a change which *does* perturb it is
visible.

Only `host`, `arch` and `wall_seconds` are ignored. Everything else in the
record is compared, including fields no gate reads — a comparator that skips
whatever happens to differ proves nothing.

`crosscheck.json` holds the recorded-baseline comparison stamped with the run
that produced it. It is expected to change whenever the sweep is re-run, and
that diff is the point: `benchcompare.cite_comparison()` refuses to quote a
committed comparison into a document unless the run identity on the record is
the run writing the document, so a document whose numbers were left behind by a
later run cannot pass silently.
