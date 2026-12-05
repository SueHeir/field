# `bench_hierarchy_restrict` — is `MeshHierarchy`'s restriction conservative and adjoint on a stretched ladder?

**Evidence tier: verification (identity + closed form).** No experiment, no
independent code. The references are exact mathematical identities and one
closed-form integral, so the pass band is round-off rather than a physical
tolerance. This says nothing about multigrid *convergence rate* — see
*Where this is weak*.

**Result: PASS.** Over a four-level stretched ladder, the volume-weighted
restriction holds both multigrid transfer identities and the closed-form cell
average to `<= 5.82e-15` relative, everywhere; the unweighted mean it replaced
is wrong by up to `4.54e-02` on the same mesh. Run on `Elizabeths-Mac-Mini-2`
(`aarch64-apple-darwin`), 2026-12-05, against this branch's final base
(`origin/main` `5c1dc20`) — every number below is from that tree.

---

## The problem

`field_core::MeshHierarchy` is FIELD's coarsen/refine ladder plus the two
grid-transfer operators a geometric-multigrid solve rides on:

- **restriction** `R` (fine → coarse): each coarse value from its fine children,
- **prolongation** `P` (coarse → fine): piecewise-constant injection.

A conservative multigrid cycle needs three identities from that pair:

```
(1) R(P x) = x                              partition of unity
(2) Σ_C V_C (R u)_C = Σ_c v_c u_c           the cell integral survives
(3) ⟨P x, u⟩_V,fine = ⟨x, R u⟩_V,coarse     R = P* in the finite-volume metric
```

(1) holds for any averaging rule. (2) and (3) are bought **entirely by weighting
the restriction by cell volume**:

```
(R u)_C = ( Σ_{c ∈ children(C)} v_c u_c ) / ( Σ_{c ∈ children(C)} v_c )
```

An unweighted `Σ children / count` satisfies (1) and breaks (2) and (3) the
moment a coarse cell's children have unequal volumes — which is every stretched
grid, i.e. every wall-resolved CFD mesh and every graded conduction mesh.
`hierarchy.rs` used to do exactly that while its own module doc promised the
volume-weighted mean. `bench_halo_partition` measured the damage on 2026-12-05
(2.09e-04 relative cell-integral loss, 4.36e-04 relative adjointness error on
its 24x16x8 ratio-1.12 ladder) and recorded it rather than fixing it, while
`field_amr::ForestMesh::restrict_to_base` one crate over was already exactly
0.0 on the same two identities because it weights leaf values by leaf volume.
The weighting landed in `field_core` on 2026-12-05 (`629ab09`).

**This benchmark is the standing gate that keeps it landed**, on a case chosen
to be harder than the unit tests': four levels rather than three, two stretched
axes rather than one, and a stretching-ratio ladder so the defect reads as a
trend instead of a single number.

## The mesh

```
base         32 x 32 x 8 interior cells, ng = 1, on [0, 1.3] x [0, 0.75] x [0, 0.45]
levels       4, by 2:1 coarsening:  32x32x8 -> 16x16x4 -> 8x8x2 -> 4x4x1
transfers    3 per case (L0->L1, L1->L2, L2->L3)
stretching   geometric common ratio on y, and on z for the headline case;
             x is always uniform (UniformMeshConfig has no x_edges)
```

The coarsest level is `4x4x1` — genuinely 2-D, which is where a real V-cycle
bottoms out, and the rung at which the accumulated child-volume spread is
largest.

Five cases:

| case | ratio y | ratio z | worst child-volume spread (L0 / L1 / L2) |
|---|---|---|---|
| `uniform` | 1.00 | 1.00 | 1.000 / 1.000 / 1.000 |
| `y1.06` | 1.06 | 1.00 | 1.060 / 1.124 / 1.262 |
| `y1.12` | 1.12 | 1.00 | 1.120 / 1.254 / 1.574 |
| `y1.30` | 1.30 | 1.00 | 1.300 / 1.690 / 2.856 |
| `yz1.12` | 1.12 | 1.20 | 1.344 / 1.806 / 3.263 |

"Child-volume spread" is `max / min` child volume within a coarse cell. It is
the quantity that decides whether the two averaging rules are even different
operators, so it is reported and gated, not assumed. It grows with every level
a stretched axis is coarsened, which is why the deepest transfer is the worst
one.

Two manufactured fields, because (2) and (3) are exact for *any* field:

- **`multilinear`** — `0.531 + 1.9x - 2.7y + 1.1z + 3.3xy - 0.7yz + 2.1xz +
  1.45xyz`. Every term is at most first degree in each coordinate.
- **`transcendental`** — `0.4 + sin(1.7x + 0.9y - 1.3z) + 0.5 cos(2.1x - 0.6y)`,
  whose cell average is nothing nice, which is what a solver's residual
  actually is.

## The independent reference

Identities (1)–(3) relate the operator to itself and to its partner. A gate
built only from them could in principle be satisfied by two mutually consistent
*wrong* operators. So there is a fourth check against a closed-form answer this
code does not compute the same way.

> For a **multilinear** `f`, the exact cell average over an axis-aligned box is
> `f` evaluated at the box centroid — the mean of a product of separable
> coordinates over a box is the product of the coordinate means.

`UniformMesh::cell_centroid` is the exact edge midpoint (`0.5 (e_lo + e_hi)`)
and `coarsen_config` decimates the fine edge array, so a coarse cell's edges are
two of its children's edges. Two exact consequences follow:

- **`analytic_max_rel`** — restricting the exact *fine* cell averages of a
  multilinear `f` must reproduce the exact *coarse* cell averages, cell by cell:
  `(R f̄)_C = f(centroid of C)`. This is pointwise, strictly stronger than the
  aggregate identity (2) — it cannot be satisfied by an operator that merely
  moves error around inside a coarse cell — and it is read off the coarse mesh's
  own geometry, not the fine mesh's.
- **`domain_rel`** — `Σ_c v_c f̄_c` must equal the closed-form
  `V_Ω · f(centroid of Ω) = 9.358366113281249e-01` on **every** level. This pins
  the edge arrays and `coarsen_config`'s decimation of them independently of any
  transfer, so a mesh-geometry regression cannot hide behind a transfer that is
  self-consistently wrong.

The unweighted mean fails `analytic_max_rel` on a stretched ladder for the same
reason it fails (2) and (3), which is asserted, so the check cannot quietly
become vacuous.

## The pass bands

Fixed as constants at the top of `sweep.py` **before the first run** and not
fitted to its output.

| band | value | why that number |
|---|---|---|
| `ROUNDOFF` | `1e-13` | What "exact in real arithmetic" costs in f64 here. The largest sum is over 8192 cells; naive summation of `N` terms carries at worst `~N·eps` (7e-12 at `N = 2^15`) and in practice `~sqrt(N)·eps` (~2e-14). `1e-13` is about 450 eps: loose enough that a summation-order or FMA-contraction difference between x86_64/Linux and aarch64/macOS cannot trip it, and nine orders of magnitude below the defect it has to separate from. |
| `DEFECT` | `1e-5` | The floor the **unweighted** operator must *exceed* on every stretched rung. Without it a green run could mean "both operators are fine on this mesh", i.e. that the benchmark measures nothing. A control, not a result. |
| `SPREAD` | `1.05` | The worst child-volume spread a stretched rung must reach, and the uniform rung must be `1.0` exactly. Same purpose: with equal children the two rules are one operator. |

Nine gates use them:

| gate | statement |
|---|---|
| `g_cons` | weighted: relative cell-integral loss `< 1e-13`, every case, level, field |
| `g_adj` | weighted: relative adjointness error `< 1e-13`, likewise |
| `g_analytic` | weighted: pointwise vs the closed-form coarse cell average `< 1e-13` |
| `g_rpx` | weighted: `R(P x) = x` to `< 1e-13` |
| `g_geom` | every level's `Σ v_c f̄_c` vs the closed-form domain integral `< 1e-13` |
| `g_control` | on `uniform`, the **unweighted** operator is also `< 1e-13` — weighting must not move an answer that was already right |
| `g_defect` | on every stretched case the unweighted operator exceeds `1e-5` on both identities |
| `g_unequal` | child-volume spread `> 1.05` on every stretched rung, exactly `1.0` on `uniform` |
| `g_ladder` | the ladder really is 4 levels, 3 transfers, dims `32x32x8 → 4x4x1` |

## Result

`Elizabeths-Mac-Mini-2`, `aarch64-apple-darwin`, 2026-12-05. Worst over the
three transfers and both fields, relative:

| case | cell integral (2) | | adjointness (3) | | vs closed form | |
|---|---|---|---|---|---|---|
| | unweighted | **weighted** | unweighted | **weighted** | unweighted | **weighted** |
| `uniform` | 1.068e-15 | **1.424e-15** | 1.068e-15 | **8.546e-16** | 4.123e-16 | **4.611e-16** |
| `y1.06` | 2.354e-03 | **4.810e-15** | 2.867e-03 | **4.603e-16** | 5.157e-03 | **3.424e-16** |
| `y1.12` | 6.561e-03 | **8.016e-16** | 7.306e-03 | **4.803e-15** | 1.403e-02 | **3.130e-16** |
| `y1.30` | 2.851e-02 | **3.084e-15** | 2.575e-02 | **5.816e-15** | 4.479e-02 | **3.601e-16** |
| `yz1.12` | 4.261e-02 | **3.407e-15** | 4.432e-02 | **1.470e-15** | 4.544e-02 | **4.294e-16** |

The headline four-level, two-axis case `yz1.12`, per transfer, multilinear
field — the defect grows by roughly the child-volume spread at each level while
the weighted operator does not move:

| transfer | spread | cell integral before → after | adjointness before → after | closed form before → after |
|---|---|---|---|---|
| L0 → L1 | 1.344x | 3.253e-03 → **1.780e-15** | 3.272e-03 → **1.470e-15** | 4.061e-03 → **3.216e-16** |
| L1 → L2 | 1.806x | 1.246e-02 → **8.304e-16** | 1.259e-02 → **4.527e-16** | 1.455e-02 → **2.698e-16** |
| L2 → L3 | 3.263x | 4.261e-02 → **1.186e-16** | 4.432e-02 → **1.825e-16** | 4.544e-02 → **4.294e-16** |

Supporting gates: `g_geom` worst `2.610e-15` over all 20 levels; `g_rpx` worst
`4.005e-16`; `g_control` worst `1.068e-15` (the unweighted operator on the
uniform mesh, i.e. volume weighting changed nothing where nothing needed
changing); `g_defect` smallest `2.733e-05` (the `y1.06` L0 rung, the weakest
stretching in the sweep); `g_unequal` smallest stretched spread `1.060x` and
uniform `|spread - 1| = 0` exactly.

**Cross-architecture: 96 of the 97 records the binary prints are byte-identical**
between `aarch64-apple-darwin` (release, Mac mini) and `x86_64-unknown-linux-gnu`
(debug, elizabeth-hpc). One is not, and it is the interesting one: the `y1.06`
L1 weighted-transcendental adjointness residual is exactly `0.000000e0` on
x86_64 and `1.844927e-16` on aarch64 — one rounding of a sum that otherwise
cancels exactly, which is what FMA contraction does, and three orders of
magnitude inside `ROUNDOFF`. The band was sized for exactly that and it is
recorded here rather than tuned away. Every gated quantity, and every number in
the tables above, is identical on both.

## Where this is weak

- **It does not test a multigrid solve.** Nothing here runs a V-cycle, so the
  benchmark says nothing about convergence rate, smoother interaction, or
  coarse-grid correction quality. It gates the *precondition* for a conservative
  cycle, not the cycle. `examples/matrixfree_laplacian` and
  `examples/fem_poisson` are the nearest things to a solver gate; neither drives
  this hierarchy yet. **This is the biggest gap.**
- **Single rank.** `MeshHierarchy` coarsens each rank's *local* interior by
  design (`hierarchy.rs`, "Scope"), so there is no cross-rank agglomeration to
  test and this benchmark launches no MPI. Partition invariance of the
  underlying mesh geometry is `bench_halo_partition`'s and
  `bench_periodic_halo`'s job, not this one's; if cross-rank coarsening is ever
  added, none of these gates covers it.
- **x is never stretched.** `UniformMeshConfig` has no `x_edges`, so the
  unequal-child condition is only ever produced on y and z. A bug specific to
  the x index arithmetic in `restrict` would be invisible here. (`g_ladder` and
  the non-cubic domain make a wholesale axis transposition visible, which is
  less than coverage.)
- **Geometric stretching only.** All five cases grade geometrically. A
  hyperbolic-tangent or wall-function distribution is a different edge array and
  is not tested, though nothing in the operator can see the difference.
- **`P` is injection.** The adjointness statement is about piecewise-constant
  prolongation. If `P` ever becomes linear interpolation, `R` has to change with
  it and gate `g_adj` is the thing that would go red — correctly, but the
  benchmark would then be asserting a superseded contract until updated.
- **The closed-form check only binds multilinear fields.** For the
  transcendental field there is no exact cell average to compare against, so
  only the two self-consistency identities apply to it.
- **`DEFECT = 1e-5` has 2.7x headroom**, not orders of magnitude: the weakest
  rung (`y1.06`, L0) measures `2.733e-05`. If someone weakens the stretching in
  `CASES`, `g_defect` is the gate that would notice, and it would notice with
  little margin. Do not lower the ratios.

## Running it

```sh
python3 examples/bench_hierarchy_restrict/sweep.py     # builds, runs, gates, redraws plots/
cargo run --release -p bench_hierarchy_restrict        # the raw k=v records
cargo test --release -p field_core hierarchy           # the same identities as unit tests
```

The gate is serial and finishes in well under a second once built; the release
build dominates. `plots/hierarchy_restrict.svg` is regenerated by `sweep.py`
and is hand-built SVG (no matplotlib), so it redraws byte-identically from the
same numbers.
