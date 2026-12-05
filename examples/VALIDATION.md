# FIELD Scientific Validation

This document is restricted to **physical/scientific validation**: cases where a
FIELD-hosted computation is compared against an *independent* reference — a
closed-form analytical solution, an experimental or empirical result, a published
simulation, or another code.

Numerical convergence, conservation identities, reproducibility, MPI correctness,
and API contracts are tracked separately in
[`VERIFICATION.md`](VERIFICATION.md).

The intent is to be useful *and* honest: each entry states its evidence tier, the
reference, the pass band, the current measured result and how that result was
obtained, and then says plainly where the check is weak — an idealization, a band
far looser than the achieved error, a regime that is never reached, or a check
that is really self-consistent (confirming that an operator returns its own
input).

> **Read this first: FIELD is a substrate, so most of its evidence is
> verification, not validation.** FIELD owns meshes, per-cell field storage, halo
> communication, transfer operators, and the solver seams. It deliberately owns
> **no physics** — no flux function, equation of state, constitutive law, or
> boundary condition. There is therefore very little in `crates/*/src` that
> *can* be validated against an experiment, because there is nothing in it that
> predicts a physical measurement. What FIELD can be held to is that a physics
> solver riding it reproduces an exact solution at the solver's design order, and
> that its discrete operators satisfy identities that are checkable in closed
> form. Everything below is one of those two things. Only **two** entries
> (`fem_poisson`, `lbm_poiseuille`) solve a PDE and compare against an exact
> solution; the rest are exact discrete-operator or geometric identities.

**Evidence tiers** (decreasing strength):

| Tier | Meaning |
|---|---|
| *Exact PDE solution* | A PDE is solved on a FIELD mesh and compared against a closed-form solution of that PDE, with a design order of accuracy to hit. The strongest evidence FIELD has. |
| *Cross-code* | Agreement with an independently written solver. In FIELD's case the only available cross-code partner (`dev_field_lbm`) rides the **same** substrate, so this tests implementation consistency, not physical correctness. |
| *Exact discrete identity* | A closed-form statement about the discrete operator itself (hand-computed stencil output, a geometric closure identity, interpolation exactness for a polynomial the kernel reproduces). Sharp, but a statement about mathematics, not about nature. |
| *Self-consistent* | The reference is produced by the same construction being tested, so a systematic error common to both is invisible. Called out explicitly wherever it applies. |

**What was run for this document, and when.** Everything reported as a "measured"
result below was executed on this machine on **2026-11-28** from commit `d46caf2`
(branch `auto/sg-field-validation-index`), on the `build` queue, with
`P4EST_PREFIX=$HOME/.local/p4est-validation`. Exit codes were captured directly
from each process, not inferred from log text:

```
cargo build --release --workspace --all-targets        BUILD_EXIT=0
cargo test --workspace                                 TEST_EXIT=0   (56 passed, 0 failed, 6 doctests ignored)
python3 examples/fem_poisson/sweep.py                   FEM_EXIT=0
python3 examples/lbm_poiseuille/sweep.py                LBM_EXIT=0
python3 examples/mpm_elastic_bar/sweep.py               MPM_EXIT=0
cargo run --release -p matrixfree_laplacian             MFL_EXIT=0
python3 examples/p4est_crossrank_halo/sweep.py          P4EST_EXIT=0
```

Every committed plot under `examples/*/plots/` regenerated **byte-identically**
(`git status --porcelain` was empty after the full run), so the committed figures
and the numbers quoted here are the same run. No band, tolerance, config, or line
of physics was changed while producing this document.

**Inventory completeness.** FIELD has **six** example binaries
(`bench_halo_partition`, `fem_poisson`, `lbm_poiseuille`, `matrixfree_laplacian`,
`mpm_elastic_bar`, `p4est_crossrank_halo`), **five** `sweep.py` gates, **five**
per-example READMEs (`matrixfree_laplacian` has none), and **56** Rust tests
across five library crates. (`bench_halo_partition` was added on **2026-12-05**
on branch `auto/cfd-field-halo-partition-invariance`; everything else in this
paragraph was counted on 2026-11-28. It is a *verification* gate — MPI
correctness and discrete identities, no physics — so it is documented in
[`VERIFICATION.md`](VERIFICATION.md#uniformmesh-halo-exactness-partition-invariance-amr-transfer-bench_halo_partition),
not here.) There is **no `validation/manifest.toml`** in this repo — unlike
`dev_soil_sph`, `dev_soil_peri`, and `dev_field_efvm`, FIELD has no declarative
validation/demo manifest, so this document and `VERIFICATION.md` are the only
machine-independent record of what is claimed. The previous
`examples/VALIDATION.md` listed exactly one entry (`p4est_crossrank_halo`) and
asserted no tier, band, or result; it is superseded by this file, and
`p4est_crossrank_halo` is reclassified to `VERIFICATION.md` because it validates
data motion, not physics.

---

# Tier 1 — Exact PDE solutions

The only FIELD evidence that a *solver* on the substrate gets physics right.

## `fem_poisson` — P1 finite elements against a manufactured solution

**Tier:** exact PDE solution (analytical). **Not** self-consistent: the error is
measured against the closed-form solution, not against a finer grid.

`examples/fem_poisson` solves the steady Poisson problem

```
-∇²u = f   on Ω = (0,1)²,     u = 0 on ∂Ω
```

with continuous P1 (linear-triangle) finite elements on FIELD's `UniformMesh`
(each Cartesian cell split into two triangles), assembling a sparse `K u = b` and
taking **one** global sparse-Cholesky solve inside a custom GRASS
`PoissonSolveSet` — no pseudo-time loop.

**Reference.** Method of manufactured solutions with `u = sin(πx) sin(πy)`, so
`f = 2π² sin(πx) sin(πy)` and the homogeneous Dirichlet data `u = 0` on the unit
square is *exact*. P1 elements are second-order accurate in L², so the discrete
error must fall like `O(h²)`
(C. Johnson, *Numerical Solution of Partial Differential Equations by the Finite
Element Method*). The L² error is a **true** error: the binary integrates
`‖u_h − u‖_L²` per triangle with 3-point edge-midpoint quadrature (exact for
quadratics) against `exact(x,y)`, and the L∞ error is the max nodal deviation
(`examples/fem_poisson/main.rs:300`–`339`).

**Pass band** (`examples/fem_poisson/sweep.py:47`–`52`): resolution ladder
`n ∈ {16, 32, 64, 128}`; L² must decrease strictly with refinement; every
successive observed order `p = log₂(e_coarse / e_fine)` must satisfy
`1.8 ≤ p ≤ 2.2`; and the mean observed order must be `≥ 1.9`. Theory is exactly
2.0.

**Current result — measured, by running it** (`FEM_EXIT=0`, `ALL CHECKS PASSED`):

| n | h | DOFs | nnz | L² error | L∞ error | observed order |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 6.2500e-02 | 289 | 1,521 | 8.598385e-03 | 9.570351e-03 | — |
| 32 | 3.1250e-02 | 1,089 | 6,609 | 2.166397e-03 | 2.405317e-03 | 1.989 |
| 64 | 1.5625e-02 | 4,225 | 27,537 | 5.426594e-04 | 6.021268e-04 | 1.997 |
| 128 | 7.8125e-03 | 16,641 | 112,401 | 1.357313e-04 | 1.505816e-04 | 1.999 |

Mean observed order **1.995** against theory 2.000; all 3 order checks inside
`[1.8, 2.2]`. **PASS.**

![P1 FEM Poisson L2 convergence](fem_poisson/plots/l2_convergence.svg)

*Measured L² error against the P1 `O(h²)` reference slope, with the
`1.8 ≤ p ≤ 2.2` band and the mean-order gate. Regenerated byte-identically by
this run.*

**Honest read.** This is FIELD's strongest piece of evidence and it is a real
one: the order estimate uses true errors against a closed-form solution, the
observed order converges monotonically toward 2.000 from below exactly as P1
theory predicts, and nothing about the band was fitted to the output. Its limits:

- **No boundary-data error is exercised.** The manufactured solution is chosen so
  that `u = 0` on the entire boundary, which is precisely the homogeneous
  Dirichlet condition the assembler implements by elimination. A sign or scaling
  error in *inhomogeneous* Dirichlet data would be invisible. The sibling
  `dev_field_fem` uses `u = sin πx sin πy sin πz + xy + z`, which has non-zero
  Dirichlet data, and so does test that path.
- **2-D only, and only on the unit square.** `config.toml` documents that the
  solver requires `nz = 1` and the unit-square domain. Mesh anisotropy, stretched
  axes (`y_edges`/`z_edges`), and 3-D element geometry are untested here.
- **Serial only.** This gate never runs under MPI, so it does not test that the
  FIELD decomposition is invisible to an implicit global solve. `dev_field_fem`
  does: it reports identical L² error to every printed digit at 1, 2 and 4 ranks
  for 64³ and 128³. FIELD has no equivalent.
- **The P1 element and the manufactured data live in the example, not in
  `field_core`.** That is the correct architecture, but it means this gate
  validates `examples/fem_poisson`'s FEM code plus FIELD's mesh geometry
  (`dims`, `spacing`, `cell_centroid`, node layout). A FIELD geometry bug would
  show up here; a FIELD halo or transfer bug would not, because this example uses
  neither.
- **`sweep.py`'s own docstring calls this "Richardson self-convergence."** That
  wording understates the check — the errors being differenced are true errors
  against the exact solution, not differences between grids. The gate is stronger
  than its documentation claims.

## `lbm_poiseuille` — D2Q9 BGK channel flow against the exact parabola

**Tier:** exact PDE solution (analytical) **plus** cross-code against
`dev_field_lbm`. The cross-code leg is weak — see the honest read.

`examples/lbm_poiseuille` runs a force-driven D2Q9 BGK lattice-Boltzmann channel
flow on `UniformMesh`, with periodic streamwise boundaries and **halfway
bounce-back** walls. The D2Q9 stencil, collision operator, forcing, and walls are
all in the example; FIELD supplies the ghost-inclusive structured indexing, the
`FieldData` column holding the 9 populations, and the GRASS schedule.

**Reference.** The exact steady solution of the incompressible Navier–Stokes
equations for plane Poiseuille flow,

```
u(y) = g y (H − y) / (2 ν),    y = j + ½,  H = ny,
```

with the BGK viscosity relation `ν = c_s²(τ − ½) = (τ − ½)/3`, `c_s² = 1/3`
(S. Chen and G. D. Doolen, "Lattice Boltzmann Method for Fluid Flows", *Annu.
Rev. Fluid Mech.* **30**, 329–364, 1998).

**Pass band** (`examples/lbm_poiseuille/sweep.py:26`–`28`): relative profile L²
error `≤ 3.5e-02`; absolute profile L∞ error `≤ 3.5e-06`; relative mass drift
`≤ 1.0e-11`. Single case: `nx=64, ny=32, τ=0.8, force_x=1.0e-6, steps=16000`.

**Current result — measured, by running it** (`LBM_EXIT=0`, `ALL CHECKS
PASSED`):

```
RESULT nx=64 ny=32 steps=16000 tau=0.800000 nu=1.00000000e-1 force_x=1.00000000e-6
       ux_max=1.27809974e-3 ux_exact_max=1.27875000e-3
       l2_relative=6.95529662e-4 linf_abs=6.50262477e-7 mass_drift=1.09179332e-12
```

| Quantity | Result | Band | Margin |
|---|---:|---:|---:|
| relative profile L² | 6.955297e-04 | ≤ 3.5e-02 | 50× inside |
| absolute profile L∞ | 6.502625e-07 | ≤ 3.5e-06 | 5.4× inside |
| relative mass drift | 1.091793e-12 | ≤ 1.0e-11 | 9.2× inside |

**PASS.**

![Poiseuille measured velocity profile against the analytic parabola](lbm_poiseuille/plots/poiseuille_profile.svg)

*Measured profile against the analytic parabola, the absolute L∞ tolerance band,
and the two profile-error pass limits. Regenerated byte-identically by this run.*

**Cross-code consistency with `dev_field_lbm` (taken from committed output, not
re-executed here).** `dev_field_lbm` contains an independently written D2Q9
implementation with both BGK and TRT collisions, and its committed
`validation/poiseuille.csv` records the *same* case — BGK, `τ = 0.8`, `ny = 32`,
`force = 1.0e-6` — at `l2_relative = 6.953506e-04`. FIELD's
`lbm_poiseuille` gives `6.955297e-04`. The two agree to a relative difference of
**2.6e-04**, and the residual difference is consistent with the step counts:
`dev_field_lbm` runs 31,116 steps (chosen so the slowest start-up mode
`exp(−νπ²t/H²)` has decayed by `e^-30`), while this example runs 16,000, so the
FIELD case is marginally less converged in time. I did **not** run
`dev_field_lbm`; this number is read from its checked-in CSV.

**Honest read.** The parabola is a genuine exact solution and the measured error
is small, but this entry is much weaker than its PASS suggests:

- **The band is ~50× looser than the achieved L² error.** A solution 50 times
  worse than the current one would still pass the L² gate. The gate as written
  does not distinguish "correct" from "roughly right"; it only catches gross
  breakage. (The L∞ band, at 5.4× margin, is the tighter of the two.) I have not
  narrowed it — tightening a band is a physics/policy decision, and is filed as a
  follow-up below rather than done here.
- **The residual 7e-04 is a known model error that the band absorbs rather than
  resolves.** BGK is TRT with magic parameter `Λ = (τ − ½)²`, so halfway
  bounce-back places the wall *exactly* halfway only at `τ = ½ + √(3/16) ≈
  0.9330127`. This example runs `τ = 0.8`, off that value, so the wall "slips"
  and the profile acquires a viscosity-dependent error. `dev_field_lbm`
  demonstrates this directly: its committed CSV shows BGK at
  `τ = 0.9330127` giving `9.96e-12` while `τ ∈ {0.6, 0.8, 1.0, 1.5}` give
  `1.27e-03, 6.95e-04, 4.46e-04, 5.79e-03`, and its TRT column is `≤ 1.2e-11`
  at *every* `τ`. So FIELD's residual is the expected BGK wall slip, not a
  substrate defect — but nothing in this repo *says* that, and the 3.5e-02 band
  is wide enough to pass the entire BGK `τ` range without noticing.
- **One grid, one `τ`, one forcing, one step count.** There is no grid-refinement
  ladder, so no order of accuracy is measured; there is no `τ` sweep, so the
  viscosity relation `ν = (τ − ½)/3` is confirmed at a single point; and
  `steps=16000` is a fixed number rather than a decay criterion, so "steady
  state" is asserted, not demonstrated.
- **Serial only, and the halo is never exercised.** `ny = 32` on one rank means
  no MPI decomposition, so the streaming step never crosses a rank boundary.
  `dev_field_lbm` reports checksums agreeing to 14 digits across 1/2/3/4/8 ranks;
  FIELD's own LBM example has no such check.
- **The cross-code leg tests consistency, not correctness.** Both
  implementations ride the *same* FIELD substrate, use the same halfway
  bounce-back convention, and share the same analytic reference formula. A common
  error in the substrate geometry or in the wall-position convention would cancel
  out of the comparison. It is still worth having: it localizes the 7e-04
  residual to the collision model rather than to FIELD.

---

# Tier 2 — Exact discrete-operator and geometric identities

These compare a FIELD operator against a result that can be written down in
closed form. They are sharp — several would catch a real bug — but they are
statements about discrete mathematics, not predictions of a measurement. None of
them is evidence that FIELD reproduces an experiment.

## `matrixfree_laplacian` / `laplacian_apply_matches_hand_computed_case` — hand-computed stencil output

**Tier:** exact discrete identity. **Reference:** worked out by hand,
independently of the code.

The same case appears twice: as the runnable example
`examples/matrixfree_laplacian/main.rs` and as the asserted integration test
`crates/field_core/tests/solve_primitives.rs::laplacian_apply_matches_hand_computed_case`.
A 3×1×1 interior `UniformMesh` with unit spacing and one ghost layer is filled —
interior *and* ghosts — with `u(i_raw) = i_raw³`, constant in y and z. Then the
y- and z-second-differences vanish identically (equal neighbours), and the
x-second-difference of `i³` is exactly `(i−1)³ − 2i³ + (i+1)³ = 6i`, so for
`A = −∇²` with `h = 1` the three owned cells must hold `[−6, −12, −18]`.

**Pass band:** each component within `1e-12` of the hand-computed value
(both the example's `assert!` and the test's).

**Current result — measured, by running it:** the example prints
`matrix-free negative Laplacian apply: [-6.0, -12.0, -18.0]` with `MFL_EXIT=0`,
and the test passes inside `cargo test --workspace` (`TEST_EXIT=0`).

**Honest read.** The reference really is independent — `6i` is derived on paper,
not from the code — and it pins down the stencil's sign, its `1/h²` scaling, and
that ghost cells are read while only owned cells are written. But it is a single
3-cell case with `h = 1` on every axis, so **a uniform error in the spacing
normalization would not be caught**: with `h = 1`, `1/h²` is 1 and `h` could be
confused with `h²`, or with `2h`, without changing the answer. The sibling
`crates/field_core/src/operator.rs` tests do not cover this either. Also, the
`LinearOperator` seam ships **no solver**, so this validates one `apply`, not a
solve; the only actual Poisson *solve* evidence is `fem_poisson` (direct sparse
Cholesky) and, outside this repo, `grass`'s `matrix_free_poisson_cg`, which gates
observed order `> 1.95` on a manufactured solution at 15/31/63 points per side.
Finally, the example duplicates the test's operator verbatim, so the two are not
independent of each other — only of the hand calculation.

## `field_transfer` gather exactness — constant and linear fields

**Tier:** exact discrete identity. **Reference:** the known reproduction order of
the trilinear (CIC) kernel.

Two tests in `crates/field_transfer/src/lib.rs` check that `gather` reproduces
exactly the polynomials a trilinear kernel is supposed to reproduce:

- `gather_preserves_constant` — a spatially uniform cell field (`3.75`) gathers
  to `3.75` at every particle, within `1e-12`.
- `gather_is_linearly_exact` — the cell field `f(x) = 2x + 3y − z`, sampled at
  cell centroids, gathers to its exact pointwise value at every particle, within
  `1e-12`. Trilinear interpolation is first-order exact, so this holds only if
  the eight weights *and* the eight cell addresses are both right.

A third, `stencil_partitions_unity`, checks that the 8-point CIC stencil's
weights sum to 1 within `1e-14` and that each weight lies in `[0,1]`, over a
sprinkling of interior particles.

**Pass band:** `1e-12` absolute (gather exactness), `1e-14` absolute (partition
of unity), `[0,1]` per weight.

**Current result — measured, by running it:** all three pass in
`cargo test --workspace` (field_transfer: 8 passed, 0 failed; `TEST_EXIT=0`).

**Honest read.** `gather_is_linearly_exact` is the strongest of the three and a
genuinely independent check — a wrong weight ordering, a transposed axis, or an
off-by-one cell address all break linear exactness while leaving partition of
unity intact. The limits are real, though: the kernel is only *first*-order
exact, so this says nothing about the error on a curved field; the particles are
confined to `[0.2, 0.8]³` on an 8³ grid with two ghost layers, so the
near-boundary stencil (where the cell bracket is partly in ghosts) is only
exercised by the separate `out_of_domain_particles_are_handled` skip test; and
the mesh has uniform spacing on all three axes, so an axis-dependent spacing bug
would be invisible exactly as in the Laplacian case above. There is **no
convergence study** of the transfer error against a smooth field, which is what
would turn this from an identity check into an accuracy claim.

## `field_amr` and `field_p4est` — geometric closure of the coarse/fine face list

**Tier:** exact geometric identity. Total volume is an **independent** reference
(the domain volume is known from the config); per-cell area closure is an exact
consequence of the divergence theorem on a closed polyhedron.

Two independent AMR meshes — the pure-Rust two-level `field_amr::ForestMesh` and
the p4est-backed `field_p4est::ForestMesh` — are checked the same way:

- **Total interior leaf volume equals the domain volume.** `field_amr`
  (`leaf_counts_and_volumes`): `Σ V_c` over interior leaves must equal `0.25`
  (a `1 × 1 × 0.25` box) within `1e-12`, and the leaf count must be exactly
  `108 + 4×7 = 136` for a 2×2 refined block (32 fine leaves). `field_p4est`
  (`p4est_forest_mesh_is_closed_and_conservative`): same `0.25` within `1e-9`,
  on a genuinely refined forest with mixed levels asserted non-empty.
- **Every interior leaf is a closed control volume.** For each owned cell, the
  signed face area-normals must sum to zero on each axis — within `1e-12`
  (`field_amr`) and `1e-9` (`field_p4est`). This must hold *across* coarse/fine
  interfaces, where one coarse face is faced by four fine ones.
- **Coarse/fine interfaces actually exist.** `coarse_fine_faces_detected` and the
  p4est equivalent require at least one coarse/fine face, so the closure check
  above is not vacuously passing on a uniform mesh.

**Pass band:** as listed — `1e-12` / `1e-9` absolute, exact leaf counts, and
strictly positive coarse/fine face counts.

**Current result — measured, by running it:** `field_amr` 6/6 passed,
`field_p4est` 1 + 2 + 1 = 4/4 passed, within `cargo test --workspace`
(`TEST_EXIT=0`).

**Honest read.** Volume-sum-equals-domain is the one genuinely external number
here, and it is a strong check on the AMR leaf bookkeeping: a double-counted or
dropped leaf changes it immediately. Area closure is sharper than it looks for
AMR, because the hanging-node case is exactly where a face list usually goes
wrong. What it does *not* do: closure and volumes are both computed from the same
mesh construction, so a systematic error in the *level-to-size* mapping (every
cell uniformly too big by the same factor) would preserve closure and would break
the volume sum only if the domain extent were also wrong — it isn't, so this pair
is mostly but not entirely independent. More importantly, closure says nothing
about *accuracy*: a geometrically perfect AMR face list can still carry a
first-order flux where the design is second-order. FIELD has **no order-of-
accuracy test on either AMR mesh**. `dev_field_efvm` does have one —
`crates/test_cfd/tests/p4est_isentropic_vortex_order.rs` fits the L1 density rate
of the Shu isentropic vortex (ICASE Report 97-65, 1998, §4.1) on a statically
refined p4est forest against the flux path's design order — and it reports that
the current generic p4est flux path is piecewise-constant Rusanov, i.e. design
order **1**. That is the benchmark FIELD is missing and `dev_field_efvm` has.

## `field_amr` / `MeshHierarchy` — restriction/prolongation transfer bound

**Tier:** exact discrete identity for the round trip that must be exact;
*self-consistent* with a hand-tuned band for the one that cannot be.

Three related checks:

- `field_amr::restriction_of_prolongation_is_identity_on_base_level` — prolong a
  base-level field to the AMR leaves and restrict it back: `R(P(x)) = x` to
  within `1e-14`. This is an exact algebraic identity for a conservative
  volume-weighted restriction of a piecewise-constant prolongation, and it is a
  real constraint: wrong child-volume weights break it.
- `field_core::hierarchy::restriction_of_prolongation_is_identity_on_a_manufactured_field`
  — the same identity on the geometric-multigrid ladder, to `1e-14`, with
  `ladder_dims_halve_each_level` and `prolongation_fills_every_child_with_its_parent`
  pinning the coarsening and the injection, and `odd_axis_is_rejected` checking
  that a non-halvable axis is refused rather than silently truncated.
- `field_amr::prolong_restrict_of_smooth_amr_field_is_near_identity` — the
  *other* order, `P(R(u))`, which **cannot** be exact for piecewise-constant
  prolongation of a sloped field. Band: max error `< 2.2e-02` and RMS
  `< 1.3e-02` on `u = 0.2x + 0.1y + 0.05z + 1`.

**Current result — measured, by running it:** all pass
(`field_amr` 6/6, `field_core` 31/31; `TEST_EXIT=0`).

**Honest read.** `R(P(x)) = x` to `1e-14` is a clean exact identity and belongs
here. `P(R(u))` does not, and I am flagging it as the weakest entry in this
document: the test's own comment says the error is "bounded by the field gradient
times the child-centroid offset", but the band is **not** that bound — it is two
numbers, `2.2e-02` and `1.3e-02`, with no derivation shown, on one specific
linear field and one specific refined block. A derived bound would be
`|∇u|·max|child offset|`, computable in closed form from the config and the slope;
until the band is replaced by that expression it is a regression guard fitted to
the current output, not a validation against a reference, and it would not notice
a change that stayed inside the fitted numbers. I have not changed it.

---

## Summary table

"How measured" is either *ran it* (executed on 2026-11-28, exit code captured) or
*committed output* (read from a file in another repo and not re-executed).

| Entry | Reference | Tier | Pass band | Current result | How measured | Main weakness |
|---|---|---|---|---|---|---|
| `fem_poisson` | MMS, `u = sin πx sin πy`, exact solution of −∇²u = f; P1 is O(h²) | exact PDE solution | every order in `[1.8, 2.2]`, mean ≥ 1.9, L² monotone | **PASS**; orders 1.989 / 1.997 / 1.999, mean **1.995**, finest L² 1.357e-04 | ran it, `FEM_EXIT=0` | homogeneous Dirichlet only (no boundary-data error exercised); 2-D unit square; serial only |
| `lbm_poiseuille` | exact plane-Poiseuille NS solution; Chen & Doolen 1998 BGK `ν = (τ−½)/3` | exact PDE solution | L²_rel ≤ 3.5e-02, L∞ ≤ 3.5e-06, mass drift ≤ 1e-11 | **PASS**; L²_rel 6.955297e-04, L∞ 6.502625e-07, drift 1.091793e-12 | ran it, `LBM_EXIT=0` | band 50× looser than the error; one grid / one τ / no ladder; residual is the known BGK wall slip (exact only at τ ≈ 0.933); serial |
| `lbm_poiseuille` vs `dev_field_lbm` | independently written D2Q9 BGK, matched case (τ=0.8, ny=32, f=1e-6) | cross-code (same substrate) | none — informational | agree to **2.6e-04** relative (6.955297e-04 vs 6.953506e-04) | committed output (`dev_field_lbm/validation/poiseuille.csv`); not re-executed | both ride the *same* FIELD substrate and share the wall convention, so a common error cancels; not a gate |
| `matrixfree_laplacian` + `solve_primitives` | hand-computed `−∇²i³ = −6i` ⇒ `[−6, −12, −18]` | exact discrete identity | each component within 1e-12 | **PASS**; printed `[-6.0, -12.0, -18.0]` | ran it, `MFL_EXIT=0`; test in `TEST_EXIT=0` | `h = 1` on all axes, so a spacing-normalization error is invisible; one `apply`, no solve; example duplicates the test |
| `field_transfer` gather exactness | trilinear/CIC reproduces constants and linear fields exactly | exact discrete identity | 1e-12 absolute (gather), 1e-14 (Σw = 1) | **PASS**; 8/8 field_transfer tests | ran it, `TEST_EXIT=0` | only first-order exactness tested; particles confined to `[0.2,0.8]³`; uniform spacing; no transfer-error convergence study |
| `field_amr` / `field_p4est` geometric closure | domain volume 0.25 (external); divergence theorem on a closed polyhedron | exact geometric identity | volume within 1e-12 / 1e-9; per-cell Σ area-normal = 0 within 1e-12 / 1e-9; ≥ 1 coarse/fine face | **PASS**; field_amr 6/6, field_p4est 4/4 | ran it, `TEST_EXIT=0` | closure says nothing about order of accuracy; no AMR order test on either mesh (cf. `dev_field_efvm` p4est isentropic-vortex order gate) |
| `R(P(x)) = x` (`field_amr`, `MeshHierarchy`) | exact algebraic identity for conservative restriction of constant prolongation | exact discrete identity | 1e-14 absolute | **PASS** | ran it, `TEST_EXIT=0` | tests the round trip, not transfer accuracy |
| `P(R(u))` near-identity (`field_amr`) | "gradient × child offset" bound, asserted but not derived | self-consistent, band fitted | max < 2.2e-02, RMS < 1.3e-02 | **PASS** | ran it, `TEST_EXIT=0` | **weakest entry here**: band is two hand-tuned numbers on one linear field, not the stated analytical bound |

## What is not validated

- **No experiment, anywhere.** Every reference above is analytical or a discrete
  identity. FIELD has zero comparisons against measured data, and as a
  physics-free substrate it arguably cannot have one on its own — but the
  corollary is that no entry in this document is evidence about physical reality.
- **No independent code.** The only cross-code comparison available
  (`dev_field_lbm`) rides the same substrate. There is no comparison against
  OpenFOAM, Palabos, deal.II, AMReX, or any solver outside this stack, so
  "FIELD's mesh geometry is right" rests entirely on internal identities.
- **Compressible / hyperbolic physics.** FIELD's `FvMesh` face view exists for
  Godunov finite volume, and nothing in this repo ever runs a Riemann flux. The
  Shu isentropic vortex, Sod shock tube, and advected-pulse order gates all live
  in `dev_field_efvm`, not here.
- **AMR accuracy.** Covered above: geometric closure yes, order of accuracy no,
  on either AMR backend. AMR **refluxing** — the whole reason `AdaptiveMesh`
  exposes coarse/fine face pairs — has no gate at all.
- **Reverse (accumulate) halo exchange, on the p4est forest.** As of
  **2026-12-05** `halo_exchange_reverse_all` *is* exercised multi-rank, by
  `examples/bench_halo_partition` on `UniformMesh` at 1/2/3/4/6/8 ranks. It has
  still never run on `field_p4est::ForestMesh`, and the AMR reflux it exists for
  still has no gate at all. See `VERIFICATION.md`.
- **Diagonal (edge/corner) ghosts in a *solver*.** As of **2026-12-05**
  `UniformMesh` has an opt-in 26-neighbour halo plan
  (`HaloTopology::Full26`), and `bench_halo_partition` gates it: all 50,488
  owned edge/corner ghosts across the ladder — including the deep diagonal
  blocks a 7-layer ghost band creates — are delivered bitwise exactly,
  against **0** on the face-only default, and a 27-point stencil is
  byte-identical across 11 decompositions on it while being wrong in every cell
  of the field on a face-only plan. What is *not* validated is any solver: no
  physics tier in this repo uses the corner-complete plan, and
  `dev_field_lbm` (D3Q19/D3Q27 streaming), `dev_field_fem` (mixed-derivative
  element stencils) and `dev_couple_*` (IBM image points) are the consumers that
  need to adopt it.
- **Ghost-band geometry.** Still open: on a stretched y axis a ghost cell's
  centroid is off by up to `1.64e-01` (≈3.3 cells) from its owner's at the
  widest ghost band the plan carries, and `3.2e-02` at `ng ≤ 3`, because the
  ghost edges are extrapolated rather than sliced from the global edge array —
  so the error accumulates per ghost layer.
  Recorded in `VERIFICATION.md` and filed as a follow-up. The 26-neighbour plan
  does not change it: the diagonal ghosts it now fills carry correct values and
  the same wrong geometry.
- **Multi-rank *physics*.** The substrate's data motion is now gated on 1/2/3/4/6
  and 8 ranks, bitwise (`bench_halo_partition`), and the p4est forward halo at
  `np = 2`. But no *solver* — `fem_poisson`, `lbm_poiseuille` — has an MPI leg,
  so no decomposed physics result is compared against anything.
- **Stretched / non-uniform meshes, in a solver.** `UniformMeshConfig` accepts
  `y_edges` and `z_edges`, and `StructuredMesh::spacing` is per-index for that
  reason. `bench_halo_partition` now runs its halo ladder with a stretched y axis
  (interior spacing exact, ghost geometry wrong — above), but every *validated*
  case in this document still uses uniform spacing on all axes, and `z_edges`
  stretching is exercised nowhere. Two separate entries above note that this
  makes an `h` vs `h²` confusion undetectable.
- **`field_print`, VTK, restart.** The README's "Next" list names a `field_print`
  crate; it does not exist, so there is no I/O or restart evidence of any kind.

---

## Missing validation

Ranked by how much physics FIELD *implements* and does **not** validate against
an independent reference. Each is emitted as a `FOLLOWUP` line so the planner can
turn it into a benchmark goal. Where a sibling repo already has the benchmark for
the same physics (found with
`~/projects/repo-atlas/bin/atlas similar field <path> --other-repos`), it is named
— those are specifications to port, not work to invent.

**1. ~~Reverse (accumulate) halo exchange is completely untested.~~ Closed for
`UniformMesh` on 2026-12-05, still open for the p4est forest.**
`bench_halo_partition`'s `halo` mode now calls `halo_exchange_reverse_all` on 1,
2, 3, 4, 6 and 8 ranks and requires each interior cell to have accumulated
exactly one neighbour contribution per link that sends it, compared with the
identical floating-point operation sequence so the check is exact. What remains
uncovered: the reverse driver on `field_p4est::ForestMesh`, and the actual AMR
reflux use it exists for (see item 4).

**2. ~~No `UniformMesh` solve under MPI.~~ Closed on 2026-12-05.**
`bench_halo_partition` builds the structured mesh on 1/2/3/4/6/8 real ranks
through the production plugin stack, exchanges a multi-column payload across
every seam with bitwise-exact ghosts, and requires the gathered trajectory after
40 advection steps to be **byte-identical** to the single-rank run at 11
decompositions including odd and forced-pencil grids. What remains: no *solver*
(`fem_poisson`, `lbm_poiseuille`) has an MPI leg, so the gate covers the
substrate's data motion rather than a decomposed physics result — the shape
`dev_field_fem` demonstrates (identical L² to every printed digit at 1/2/4 ranks)
is still worth having for FIELD's own FEM example (see item 7).

**3. No order-of-accuracy gate on either AMR mesh.** Both `field_amr` and
`field_p4est` are proven geometrically closed and conservative, and neither is
proven accurate. `dev_field_efvm`'s
`crates/test_cfd/tests/p4est_isentropic_vortex_order.rs` is the direct template:
Shu's isentropic vortex (ICASE 97-65, §4.1) on a statically refined forest, base
resolution swept ×2, fitted L1 rate gated against the flux path's design order.

**4. No AMR reflux gate.** `AdaptiveMesh` exposes coarse/fine face pairs and
`for_each_coarse_fine_face` exists; nothing checks that a flux correction across
a hanging-node interface conserves the integral. This is the single feature that
distinguishes `AdaptiveMesh` from `FvMesh`, and it is unvalidated.

**5. `lbm_poiseuille`'s band is 50× looser than its own result, and the case
sits off the BGK-exact `τ`.** Two separable fixes: run the τ ladder
`{0.6, 0.8, 0.9330127, 1.0, 1.5}` and gate each point against the
viscosity-dependent BGK wall-slip reference (`dev_field_lbm` has the measured
curve and the `τ = ½+√(3/16)` derivation); and add a grid ladder so an order of
accuracy is measured instead of a single-point error. Do **not** simply tighten
3.5e-02 without the ladder — the error is τ-dependent, so a tight single-point
band would be fitted to one case.

**6. `mpm_elastic_bar` validates transfer identities but never the elastic
bar.** The example computes `E_elastic = 1.750000e-04` at every resolution and
gates nothing on it; the four gated quantities are all conservation identities
(see `VERIFICATION.md`). `dev_soil_mpm`'s `vibrating_bar` is the matching
benchmark for the same physics: Sulsky, Chen & Schreyer (1994), `L = 1 m`,
`E = 100 Pa`, `ρ = 1 kg/m³`, released with `v(x) = v₀ sin(πx/2L)`, exact
centre-of-mass velocity `(2v₀/π) cos ωt` with `ω = πc/2L`; it gates period error,
COM-velocity error and energy drift at 1% / 3% / 2%, and includes a pure-PIC
negative control that must **fail** the energy gate.

**7. `fem_poisson` never exercises inhomogeneous Dirichlet data, 3-D, or MPI.**
`dev_field_fem` already does all three with `u = sin πx sin πy sin πz + xy + z`
and a `1.8 ≤ p ≤ 2.3` band, reporting 1.99–2.00 from 16³ to 128³ and identical
errors at 1/2/4 ranks. Porting its manufactured solution into FIELD's own gate
would close the hole without new physics.

**8. No hyperbolic/Godunov case ever runs on `FvMesh`.** The face-based trait
family exists for finite-volume flux assembly and this repo never assembles a
flux. `dev_field_efvm`'s `examples/periodic_advected_pulse` (smooth advection
order) and `examples/poisson_mms` are the nearest siblings; a linear-advection
order gate on `UniformMesh` would be the cheapest way to put FIELD's own face
view under test.

**9. No transfer-accuracy convergence study.** `field_transfer` is proven exact
for constants and linear fields and conservative to round-off; nobody has
measured its error on a smooth non-linear field as the grid refines, so its
actual order is unstated. `dev_soil_pic` and `dev_couple_matrix` are the other
consumers of this operator.

**10. No stretched-mesh case anywhere.** `y_edges`/`z_edges` and per-index
`spacing` are implemented and never validated; as noted twice above, uniform
spacing on all axes also hides `h` vs `h²` errors in the Laplacian and transfer
checks.

```
FOLLOWUP: field-lbm-fem-adopt-full26-halo — have dev_field_lbm's D3Q19/D3Q27 streaming, dev_field_fem's mixed-derivative element stencils and dev_couple_*'s IBM image points build their mesh with UniformMeshPlugin::new(cfg).with_halo_topology(HaloTopology::Full26) and call HaloPlan::require_diagonal_coverage at setup, then add a multi-rank invariance leg to each. The substrate side landed 2026-12-05 (field_core, gated by examples/bench_halo_partition: 50,488 owned diagonal ghosts delivered bitwise exactly, out to the widest ghost band the plan can carry, a 27-point stencil byte-identical across 11 decompositions, and the same stencil wrong in all 3,510 cells on a face-only plan). Nothing in the stack consumes it yet, so every tier that reads a diagonal ghost is still running on the face-only default. (Closes field-uniformmesh-diagonal-halo and field-halo-plan-reject-overwide-ghost-band on the substrate side.)
FOLLOWUP: field-p4est-corner-ghost-classification — classify p4est_crossrank_halo's received ghosts by face / edge / corner and gate that at least one corner ghost is received and exact. field_p4est's HaloPlan is now declared HaloTopology::Full26 on the strength of p8est_ghost_new(.., P8EST_CONNECT_FULL) in crates/field_p4est/csrc/shim.c, which is a code reading, not a measurement; a consumer that calls HaloPlan::require_diagonal_coverage on a forest mesh is trusting that declaration.
FOLLOWUP: field-periodic-26-neighbour-halo — give UniformMesh periodic axes and make the 26-neighbour plan wrap across them. A D3Q27 lattice Boltzmann (the first intended consumer of HaloTopology::Full26) normally runs periodic, and today no UniformMesh halo link ever wraps, so bench_halo_partition cannot probe a periodic diagonal link at all.
FOLLOWUP: field-p4est-reverse-and-registry-halo-gate — extend examples/p4est_crossrank_halo (or add examples/bench_p4est_registry_halo/) to call halo_exchange_forward_all and halo_exchange_reverse_all on field_p4est::ForestMesh at np = 2 and np = 4, with a multi-column payload, gating ghost values bitwise and reverse accumulation against the exact per-link sum. bench_halo_partition now gates both drivers on UniformMesh at 1/2/3/4/6/8 ranks; neither has ever run on a p4est forest, and np = 2 is still the only p4est rank count. (Supersedes field-reverse-halo-exchange-gate and field-uniformmesh-mpi-invariance, both closed for UniformMesh by bench_halo_partition on 2026-12-05.)
FOLLOWUP: field-ghost-band-geometry-from-global-edges — fix UniformMesh::from_config_decomposed to build the ghost band's cell edges by slicing the global edge array (extended by one period of the stretch) instead of extrapolating interior_edges[0] - k*d_left. Measured by examples/bench_halo_partition on 2026-12-05: with y stretched by ratio 1.12 a ghost cell's own FvMesh::cell_centroid is off by up to 1.64e-01 from what its owner computes for the same global cell — about 3.3 nominal 0.05 cells — growing with ng (2.7e-3 at ng=1, 2.6e-2 at ng=3, 1.64e-1 at ng=13, the widest band the plan can carry at 2 ranks). Interior spacing is exact. Any physics deriving a quantity from a ghost centroid or ghost spacing (viscous stress with non-uniform spacing, gradient reconstruction, interpolation) loses partition invariance on a stretched mesh. Latent today because dev_field_efvm's cases are uniform.
FOLLOWUP: field-meshhierarchy-volume-weighted-restriction — make MeshHierarchy::restrict actually volume-weighted, as hierarchy.rs already documents it to be ("a volume-weighted mean; with equal child volumes it is the plain mean") rather than acc/count unconditionally, and add the unequal-child case to its unit tests. Measured by examples/bench_halo_partition on 2026-12-05: with a geometrically stretched y axis the operator loses 2.09e-04 of the cell integral and is adjoint to prolongation only to 4.36e-04, while field_amr::ForestMesh::restrict_to_base — genuinely volume-weighted — is exactly 0.0 on the same identities across a real refinement jump. The correct operator already exists one crate over.
FOLLOWUP: field-ci-mpi-backend-feature-gate — add a CI job that builds with --features mpi_backend. All five sweep.py gates, including both multi-rank ones, now run on every push and PR (bench_halo_partition was added 2026-12-05), so the sweep half of this follow-up is closed; the feature itself is compiled by nothing. The README's claim that "--features mpi_backend compiles" is verified by no automated check, and bench_halo_partition deliberately supplies its own "comm" capability provider rather than enabling that feature, because enabling it from an example unifies it across the whole workspace build — so field_core::CommPlugin's backend selection is covered by nothing.
FOLLOWUP: field-amr-order-of-accuracy — add examples/bench_amr_order/ porting dev_field_efvm/crates/test_cfd/tests/p4est_isentropic_vortex_order.rs: Shu isentropic vortex (ICASE 97-65, 1998, sec 4.1) on a statically refined field_p4est forest, base resolution swept x2, fitted L1 density rate gated against the flux path's design order. Report the measured order honestly even if it is 1.
FOLLOWUP: field-amr-reflux-conservation — add examples/bench_amr_reflux/ gating that a flux correction across coarse/fine hanging-node faces conserves the volume integral to 1e-12 on both field_amr::ForestMesh and field_p4est::ForestMesh. AdaptiveMesh's coarse/fine face pairs exist for refluxing and refluxing has no gate.
FOLLOWUP: field-lbm-tau-and-grid-ladder — extend examples/lbm_poiseuille/sweep.py with a tau ladder {0.6, 0.8, 0.9330127, 1.0, 1.5} and a grid ladder, gating each tau against the BGK wall-slip reference from dev_field_lbm/validation/poiseuille.csv (exact only at tau = 0.5 + sqrt(3/16)) and gating an observed order on the grid ladder. The present single-point 3.5e-02 L2 band is 50x looser than the achieved 6.955e-04.
FOLLOWUP: field-mpm-vibrating-bar-reference — add examples/bench_mpm_vibrating_bar/ porting dev_soil_mpm's vibrating_bar: Sulsky, Chen & Schreyer (1994), L=1 m, E=100 Pa, rho=1, v(x)=v0 sin(pi x / 2L), exact COM velocity (2 v0/pi) cos(omega t), omega = pi c / 2L; gate period error, COM-velocity error and energy drift at 1%/3%/2% plus the pure-PIC negative control that must fail the energy gate. mpm_elastic_bar currently prints E_elastic and gates nothing on it.
FOLLOWUP: field-fem-poisson-3d-inhomogeneous-mpi — extend examples/fem_poisson to a 3-D manufactured solution with non-zero Dirichlet data (dev_field_fem uses u = sin pi x sin pi y sin pi z + x y + z) and add a 1/2/4-rank invariance leg, so the FEM gate exercises boundary data, 3-D geometry and the decomposition instead of only the 2-D homogeneous unit square.
FOLLOWUP: field-fvmesh-advection-order — add examples/bench_advection_order/ assembling a first- and second-order flux through FvMesh::for_each_face for linear advection of a smooth periodic pulse on UniformMesh, gating the fitted L1 order against each scheme's design order. No example in field ever assembles a finite-volume flux, which is what FvMesh exists for; dev_field_efvm/examples/periodic_advected_pulse is the template.
FOLLOWUP: field-transfer-accuracy-order — add examples/bench_transfer_order/ measuring the field_transfer scatter/gather error on a smooth non-linear field across a grid ladder and gating the observed order, so the operator has a stated accuracy rather than only exactness for constants and linear fields.
FOLLOWUP: field-stretched-mesh-validation — add a stretched-axis case (UniformMeshConfig y_edges / z_edges) to the fem_poisson or advection order gate, so per-index StructuredMesh::spacing is validated. Every current gate uses dx = dy = dz, which also makes an h-vs-h-squared normalization error undetectable in the Laplacian and transfer checks.
```
