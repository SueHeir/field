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
position — it has an independent reference now, and this bench's oracle has not
caught up to it.

## Result in one line

The two structured families satisfy **every** identity to round-off (most of them
to *exactly* zero), including bitwise-exact normal antisymmetry across the ghost
layer on four ranks — with the one exception dated at the top of
[Measured results](#measured-results), where `629ab09`'s change to `UniformMesh`'s
ghost edges left *this bench's* analytic boxes behind and the stretched family's
two 4-rank arms now fail. `field_amr`'s `ForestMesh` satisfies every **area** and
**volume** identity exactly — the 2:1 sub-faces telescope perfectly — and **fails
the two identities that read a face centroid**, by exactly the derived magnitude.
That failure is recorded here and fixed elsewhere: this change is examples-only.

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
| **DEFECT** | `1e-9` | residuals normalised by the **cell** scale | a real metric defect is O(1) in cell units — the one this gate finds is `0.25`. `1e-9` is five orders of magnitude below any defect and three above the worst round-off ever measured here (`2.3e-14`) |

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

### Pinned expected failures

Four rows are **pinned to a derived value**, not passed. Each asserts that a
known substrate defect is *exactly* its predicted magnitude — so the gate goes
red if the defect grows, **and** red if the defect is fixed, which is the signal
to promote the row to a plain band. Pinning an exactly derived number is not
widening a band: `1e-14` and `1e-9` are untouched, and no row was moved into a
pin after seeing a number.

| pinned row | derived value | derivation |
|---|---|---|
| `forest i2_rel` | `0.25` | a jump face's stored centroid sits `3h_f/4` from the fine leaf's centre along the normal instead of `h_f/2`, so that face contributes `h_f³/4` instead of `h_f³/6` — an **excess of `h_f³/12` per jump face**. A fine leaf with 3 jump faces recovers `V + 3·V/12 = 5V/4`, a relative error of exactly **1/4** (the sign is **high**, not low). Transverse offsets cancel exactly: `x_f·n̂` reads only the normal component, and `i1_closure = 0`, so the recovered volume is origin-independent |
| `forest i3_cent_jump` | `0.25` | the stored centroid sits `(h_f/4, h_f/4, h_f/4)` from the true sub-face centroid, i.e. `√3·h_f/4`, against a cell diagonal of `√3·h_f`: exactly **1/4** |
| `forest i3_cent_local` | `1/48` | the same deviation against the **domain** diagonal: `(√3·dc/8) / (√3·1.5)` = **1/48** |
| `forest i4_bytedups` | `2217` | every record of one `(owner, other)` pair is byte-identical (the centroid is a function of the pair), so the count is 3 per same-level coarse interface. This mesh has 739: `1344` adjacent coarse pairs `− 588` ghost/ghost `− 17` touching a refined cell. `3 × 739 = ` **2217** |

## Measured results

> **Superseded in part — 2026-12-05.** Everything below this note was measured
> before [`629ab09`](../VERIFICATION.md) landed on `main`. Against `main` at
> `d2dfa15` the `stretched` family's two **4-rank** arms now **FAIL**, because
> this bench's analytic ghost boxes and `UniformMesh` no longer agree on what an
> *in-domain* ghost's cell edges are. Nothing else moved; no band and no pinned
> value is touched; the committed `results/*.json` and `plots/` here are still
> the earlier passing run, left alone deliberately; and the substrate is not at
> fault. Measured on `mini-2` (Apple M6, `aarch64-apple-darwin`, OpenMPI
> 5.0.11) through `~/projects/fleet/bin/mac-run`, exit code read directly:
>
> ```
> python3 tools/registry.py gates --only bench_mesh_identities   ->  exit 1
>
>   stretched mpi-r4     (2,2,1)   i3_vol = 3.225000e-01   i3_cellcent = 7.942712e-03
>   stretched mpi-r4-122 (1,2,2)   i3_vol = 6.327160e-01   i3_cellcent = 1.251831e-02
>   20 violations: those two rows, each across all five variants
> ```
>
> Both magnitudes are **derived**, which is what identifies the cause. `629ab09`
> made an in-domain ghost's edges a slice of the *global* edge array;
> `StructuredSpec::boxes` still extrapolates the *rank-local* end spacing, so a
> ghost `k` layers past a rank seam is given the seam cell's width instead of the
> true one — wrong by exactly `r^k` on an axis graded at ratio `r`. At `ng = 2`
> that is `1.15² − 1 = 0.3225` for the y-split, and `1.15²/0.9² − 1 = 0.632716`
> for the corner ghost of the y-and-z split; the centroid figures follow from the
> same two edge arrays. `mpi-r4-411` is clean because it pencils on **x**, the one
> axis that stays uniform, and `mpi-r2` because `factor_decomposition` splits x
> there too. See *Where this is weak*, item 1: the oracle is what has to catch up,
> and that is a change to this bench's code.

Run on **two hosts**: `mini-1` (Apple M6, `aarch64-apple-darwin`, OpenMPI
5.0.11) through `~/projects/fleet/bin/mac-run`, and `elizabeth-hpc` (x86-64
Linux, `build` queue). `cargo test --release` also passes on the Mac (64 tests,
exit 0) against this branch. The whole sweep takes **1.19 s** on `mini-1` with a
warm build cache — it is seconds-cheap by design, so it can never be the arm of
a goal that runs out of wall clock. See [VERIFICATION.md](../VERIFICATION.md)
for the exact commands and exit codes.

**The two hosts agree to the last printed digit.** `plots/mesh_identities.svg`
regenerates **byte-identically** on both (`sha256 dd0f0a5d…`), and the six
committed `results/*.json` differ between the Mac run and the Linux run in
**exactly one line each** — the `host` field. The committed artifacts are the
`mini-1` run; elizabeth-hpc is the confirming second host. That is worth
recording rather than assuming: FIELD's own guidance warns that f64 results can
differ in the last bits between `aarch64-apple-darwin` and `x86_64-linux`, and
these identities are immune because their arithmetic is a handful of
exactly-representable products and one division, with no FMA-contractible
reduction long enough to diverge.

`sweep.py` gates **117 rows over 6 cases** and prints this table (numbers from
`elizabeth-hpc`, x86-64; the per-case host is recorded in `results/*.json`):

| family | runs | worst round-off residual (band `1e-14`) | worst cell-scale residual (band `1e-9`) | exact-zero counts |
|---|---|---:|---:|---|
| `uniform` | all 6 | `4.649e-15` | `4.750e-15` | all 0 |
| `stretched` | all 6 | `8.565e-15` | `2.314e-14` | all 0 |
| `forest` | serial | `1.139e-16` | `3.553e-15` | all 0 |

| expected-failure row | gated as | measured |
|---|---|---|
| `forest i2_rel` | derived `2.500000e-01` | `2.500000e-01`, all 5 variants — **held** |
| `forest i3_cent_jump` | derived `2.500000e-01` | `2.500000e-01`, all 80 jump sides — **held** |
| `forest i3_cent_local` | derived `2.083333e-02` (= 1/48) | `2.083333e-02` — **held** |
| `forest i4_bytedups` | derived `2217` | `2217` — **held** |
| `forest i2_cond` | present, `>= 1e-6` (origin-dependent, so not pinned) | `1.100191e-02 .. 5.263158e-02` — **present** |

What the three family rows mean in detail:

- **`uniform`** — every identity satisfied; `i1_closure` is **exactly 0.0** at
  every variant, and so are `i2_cond`, `i2_rel`, `i3_vol`, `i3_area_*`,
  `i3_cent_*`, `i3_spacing` and every `i5_*` row at `base`, `dilate2` and
  `shrink`, the three variants whose arithmetic is exactly representable. The
  `translate` and `dilate1p3` variants sit at a few `1e-15`, which is the
  round-off the band exists for.
- **`stretched`** — same, with the largest figures in the sweep: `i3_cent_flat`
  reaches `2.314e-14` in *cell* units on the translated case, where
  `|x|/h ≈ 41`, and `7.12e-16` in *domain* units on the same row. That pair is
  the clearest illustration of why two normalisations are reported.
- **`forest`** — every **area** and **volume** identity exactly 0:
  `i1_closure`, `i3_area_local`, `i3_area_ghost`, `i3_vol`, `i3_cellcent`,
  `i4cf_telescope` and `i4cf_antisym` are all `0.0`, and `i3_cent_flat` (the
  non-jump sides) is `0.0` too. Only the two identities that read a **coarse/fine
  face centroid** fail, and they fail by exactly their derived magnitude.

**I4 across the ghost layer**, the part that needs more than one rank:
`Σ_a (np[a]−1)·256` cross-rank faces — **256** at 2 ranks (`[2,1,1]`), **512** at
`[2,2,1]` and `[1,2,2]`, **768** at the `[4,1,1]` pencil — each seen by exactly
two ranks, with the signed normal an exact **bitwise** negation and the stored
area bitwise equal. `g_not_two`, `g_same_rank`, `g_sign_bad`, `g_area_bad` and
`g_nokey` are **0** at every grid, and `g_cent ≤ 4.75e-16` of the domain
diagonal. The single-rank MPI control finds **0** cross-rank faces, as it must.

**Structural counts**, all derived rather than measured and all matched exactly:

| count | derived | measured |
|---|---|---|
| `uniform`/`stretched` face records | `3·Π n + Σ_a np[a]·Π n / n[a]` | 13056 serial, 13312 on `[2,1,1]`, 13568 on `[2,2,1]` and `[1,2,2]`, 13824 on `[4,1,1]` |
| `uniform`/`stretched` records per cell pair | 1 (a structured grid never splits a face) | `i4_pair_mult = 1` |
| `uniform`/`stretched` physical-boundary faces | `2·Σ_a Π n / n[a]` = 1536, independent of the process grid | 1536 |
| `forest` face records | `4·739` coarse/coarse `+ 4·16` coarse/fine `+ 4·1` fine/fine across the patch `+ 12·3` sibling | 3060 |
| `forest` coarse/fine interfaces | 6 around the isolated refined cell `+ 5 + 5` around the adjacent pair | `i4cf_jump_sides = 16`, `i4cf_jump_faces = 64`, 4 sub-faces each |
| `forest` jump-adjacent `(cell, side)` pairs | 16 coarse sides `+ 64` fine sides | `i3_jump_sides = 80` |

The plot (`plots/mesh_identities.svg`) carries the same information on a log
axis, with the two bands drawn and the pinned forest defect in its own colour so
the figure never implies the forest arm is clean. **The host is deliberately not
in the figure**, so it regenerates byte-identically on every host; provenance
lives in `results/*.json` and in VERIFICATION.md instead.

## The two defects this found

Both are in `field_amr::ForestMesh` and both are **recorded, not patched**: this
benchmark is examples-and-docs only, so a fix in `crates/field_amr/src/lib.rs` is
out of scope by construction. A `FOLLOWUP` goal carries each one with the
reproducer below.

### 1. A coarse/fine face centroid is the midpoint of the two cell centres

`ForestMesh::from_config` sets, for every face it emits:

```rust
let centroid = [
    0.5 * (leaves[owner].center[0] + leaves[other].center[0]),
    /* ... */
];
```

For a **same-level** face that is the face centre, and the bench measures it as
exactly right (`i3_cent_flat = 0`, every variant). Across a **2:1** interface it
is not. Take the coarse cell's lower corner as the origin and let `dc` be the
coarse width. A fine leaf in the `(+,+,+)` octant has its centre at
`0.75·dc` on each axis; the coarse neighbour across `+x` has its centre at
`(1.5, 0.5, 0.5)·dc`. The midpoint is `(1.125, 0.625, 0.625)·dc`, while the true
centroid of that fine sub-face is `(1.0, 0.75, 0.75)·dc` — off by `dc/8` along
the normal **and** `dc/8` on *both* transverse axes.

Consequences, as measured:

- **`i2_rel = 0.25` exactly**: a jump-adjacent fine cell's volume, recovered from
  its own stored face metrics by the divergence theorem, is 25% **high**. Any
  discretisation that integrates a flux at the face centroid — a diffusive flux,
  an FEM face integral, a second-order reconstruction — inherits that as an O(1)
  error in every jump-adjacent cell.

  The signed deviation `(1/3)∮x·n / V − 1` takes exactly **three** non-zero
  values on this mesh, and all three follow from the one defect — `+k/12` for a
  fine leaf with `k` jump faces, `−m/24` for a coarse cell with `m` jump sides:

  | signed deviation | cells | which |
  |---|---:|---|
  | `+1/4` | 16 | fine leaves with 3 jump faces (all 8 of the isolated patch, plus the 8 outer-corner leaves of the adjacent pair) |
  | `+1/6` | 8 | fine leaves with 2 jump faces — the leaves of the adjacent pair whose third outward face is the fine/fine interface, which is sampled correctly |
  | `−1/24` | 16 | the coarse cell on the other side of each of the 16 coarse/fine interfaces |

  `i2_rel` is a maximum of absolute values, so it reports `0.25`; the spectrum
  above is what the sign-carrying probe measures. The `−1/24` row is the same
  arithmetic from the coarse side: the four sub-face centroids all sit `dc/8`
  *inside* the true face plane, so the coarse cell's jump side contributes
  `dc³/8` instead of `dc³/6`.
- **`i3_cent_jump = 0.25` exactly**, on all 80 jump-adjacent `(cell, side)`
  pairs, at every one of the five transform variants.
- Nothing else: `i1_closure`, `i3_area_local`, `i3_area_ghost`, `i3_vol`,
  `i3_cellcent`, `i4cf_telescope` and `i4cf_antisym` are all exactly 0 on the
  same mesh. **The areas and volumes are right; only the sampling point is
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

The fix is local and does not change any area: the centroid of the face between
`owner` and `other` is the owner's own side centre offset from the *finer* cell's
centre by half that cell's width along the normal, with **no** transverse offset.

### 2. `for_each_face` emits a same-level coarse face four times

`FvMesh::for_each_face` is documented to "visit every face exactly once".
`ForestMesh` walks fine-slot interfaces, so a same-level coarse/coarse interface
is emitted as its 4 fine sub-slots — and because the record's centroid and
area-normal are both functions of the cell pair alone, those 4 records are
**byte-identical**. `i4_bytedups = 2217` (derived above).

This breaks **no identity in this bench**: the four quarter-areas telescope to the
coarse area exactly (`i3_area_local = 0`), and the ±convention keeps the pair
antisymmetric (`i4_pair_antisym = 0`). It is still a real contract violation, and
it matters for any face loop that is not a pure sum — a face count, a per-face
limiter, a face-indexed array, an `O(n_faces)` cost model, or a scheme that
writes rather than accumulates. It also makes the forest's face work 4× larger
than it needs to be on every same-level interface.

Both defects were first found by the predecessor goal
`cfd-field-mesh-metrics-retry` (branch `auto/cfd-field-mesh-metrics-retry`,
commit `ba9b003`). This bench re-derives both from closed form rather than
inheriting the finding, and adds the analytic magnitudes.

## The follow-on rung

**Deliberately not here: the operator MMS.** The next rung is to measure the
**observed order of accuracy** of the discrete operators built on these metrics —
a manufactured-solution convergence ladder for the face divergence and the
Laplacian, on the same three families, with a pre-registered order band per arm.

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

The ladder is also now **better posed** because of what is above: it is known
from this bench that the p4est and `field_amr` coarse/fine *sampling point* is
wrong, so an AMR arm that reads first order at a refinement jump has a geometric
explanation already in hand rather than a confound.

Scope for that rung, as a proposed goal: `examples/bench_mesh_operators/`,
MMS only, reusing `src/identities.rs`'s harvest and `CellBox` machinery, one
process per resolution under a hard wall-clock cap, band pre-registered per arm.

## Who else reads these metrics

FIELD's rule for anything that lands in `field` itself is "useful for me, and
useful for someone else". This bench adds no `src/`, but the *contract* it gates
has named second and third consumers, and that is why it is gated at the
substrate level rather than inside `dev_field_efvm`:

- **`dev_field_fem`** — its element Jacobians and face integrals read exactly
  these metrics. A finite-element face integral is evaluated *at the face
  centroid*, so defect 1 above is an O(1) error in a `dev_field_fem` face term
  on any AMR mesh, by the same arithmetic that makes `i2_rel = 0.25`. Its element
  volumes are `cell_volume` and nothing else.
- **`dev_field_lbm`** — its streaming step relies on exactly the antisymmetry
  I4 gates: a population that leaves one cell across a face must arrive in the
  neighbour across the same face with the opposite sign, or mass is created at
  the interface. On a decomposed run that is the cross-rank antisymmetry the
  4-rank arm measures bitwise.
- `dev_field_efvm`'s inviscid and viscous fluxes, and any future
  conduction/material-response solver: a diffusive flux is a face integral, and
  one that does not close loses energy.

## What this bench does not cover

| not covered | why |
|---|---|
| **order of accuracy of any operator** | the follow-on rung, above. These identities are necessary, not sufficient |
| **`field_p4est`'s forest** | p4est is a C dependency the Macs do not have, and the Macs are this track's first-choice compute. The predecessor branch's stage 1 did run the same closed-cell and enumeration checks on a real p4est forest on `elizabeth-hpc` and found the *same* coarse/fine centroid defect, so the finding is not `field_amr`-specific — but this bench does not re-measure it, and does not claim to |
| **non-axis-aligned meshes** | every identity here is specialised to boxes (I3 compares against a `CellBox`). A general polyhedral mesh would satisfy I1, I2, I4 and I5 unchanged but needs a different I3 |
| **more than two refinement levels** | `ForestMesh` is two-level by construction. A 4:1 interface is untested anywhere in FIELD |
| **dynamic regridding** | nothing here rebuilds a mesh mid-run |
| **the halo *exchange*** | `bench_halo_partition` gates that. This bench reads ghost-cell *geometry* only, and never moves a field value |

## Where this is weak

1. ***Self-consistent* outside the domain; a stale oracle inside it.** The
   caveat this item used to carry has split in two, and only one half survives.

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

   What is actually weak now is **this bench's oracle**, not the substrate.
   `StructuredSpec::boxes` still builds the ghost band by extrapolating the
   *rank-local* end spacing — precisely the rule `UniformMesh` stopped using. On a
   uniform axis the two agree to within a rounding step, so five of the six cases
   are unaffected; wherever a *geometric* axis is actually split, the oracle is the
   wrong side of the comparison and the gate fails. That is measured, derived and
   dated in the note at the top of *Measured results*. Correcting it means
   changing this bench's code, which the revision that found it was not scoped to
   do. Interior owned cells have no such caveat in any case.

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
6. **The pins are a judgement call.** Pinning a defect at its derived magnitude
   keeps the gate green while a known bug is present. The alternative — exiting
   non-zero until the substrate is fixed — would make this sweep permanently red
   in CI and train everyone to ignore it. The pins are tight (`1e-12` around an
   analytically derived number) and the derivation is in the table above, so a
   reader can check the arithmetic rather than trust the number.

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
