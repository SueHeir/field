# bench_mesh_operators — observed order of accuracy, by MMS, on FIELD's three mesh families

`bench_mesh_identities` established that FIELD's mesh substrate stores the right
*numbers*: every cell volume, face area, face normal and face centroid matches
closed form to round-off on all three mesh families, serially and under MPI, and
the two places where it does not are localised to the digit. Those are **exact
identities** — necessary, and not sufficient. A mesh can get every area, every
volume and every sampling point exactly right and still carry a discrete
operator that is *inconsistent*: that converges to the wrong thing, or does not
converge at all. No identity in that directory would notice.

This directory is the other half. It measures the **observed order of accuracy**
of the two discrete operators every finite-volume scheme on FIELD is built from,
against a manufactured solution, on a refinement ladder:

| operator | discrete form | who reads it |
|---|---|---|
| **face divergence** | `D_c = (1/V_c) Σ_f s_f ( F(x_f) · A_f n̂_f )` | `dev_field_efvm`'s flux loop; every conservation law on FIELD |
| **two-point Laplacian** | `L_c = (1/V_c) Σ_f s_f A_f (u_o − u_c) / (n̂_f·(x_o − x_c))` | `matrixfree_laplacian`, `bench_conduction_transient`, every conduction and viscous term |

> **MMS only. The identities are not repeated here.** Closed-cell closure, the
> divergence-theorem volume, stored-versus-analytic metrics, pair antisymmetry
> and transform covariance are gated in `examples/bench_mesh_identities/` and
> this bench does not re-measure any of them. The handful of `PRE` numbers below
> are **preconditions of this bench's own construction** (see
> [Preconditions](#preconditions-not-identities)), not a second copy of that gate.

**Scope, honestly.** This is a *verification* benchmark of the mesh substrate's
operator consistency, tier **self-convergence against a manufactured solution**
— the reference is a closed-form field this bench chose, differentiated
analytically, so the comparison is exact but it is not independent of FIELD. It
establishes order of accuracy and nothing about any physical model.

## What is run

Three mesh families, six resolutions each, **one process per resolution**:

| family | mesh | ladder (`n`) | why this family |
|---|---|---|---|
| `uniform` | `field_core::UniformMesh`, `n³` cells on `[0,1]³`, 2 ghost layers | 8, 16, 24, 32, 48, 64 | the baseline every order band is calibrated against |
| `graded` | the same `UniformMesh` with explicit `y_edges`/`z_edges`: y **expands** by a total factor 3 from first cell to last, z **contracts** by a total factor 1/3, x uniform | 8, 16, 24, 32, 48, 64 | a non-uniform box mesh is where a two-point gradient first loses order. x stays uniform because `UniformMesh` carries explicit edges only in y and z |
| `forest` | `field_amr::ForestMesh`, `n³` coarse base cells, every coarse cell whose centre lies in the ball `‖x − (0.52, 0.48, 0.55)‖ < 0.28` split 2×2×2 | 8, 12, 16, 24, 32, 40 | a real 2:1 refinement interface, which is where both operators are expected to behave differently and for *different* reasons |

18 cases, each a separate process, each under a hard `--max-secs` cap, launched
several at a time with `mac-run --host auto` so both Macs work concurrently.

**The graded family is refined by keeping the map and raising `n`**, not by
keeping the per-cell ratio. The per-cell ratio is `q = R^(1/(n−1))`, so `q → 1`
as `n` grows and the sequence samples one fixed smooth stretching map
`x = φ(ξ)` ever more finely. This is not a detail — it is the difference between
order 2 and order 0 for the Laplacian arm, derived in
[Where the bands come from](#where-the-bands-come-from), and `MESH … grade_dq`
is reported at every rung so a reader can verify which sequence was actually
run.

**The forest family is refined by keeping the refined *region* fixed**, not the
refined index list. A fixed index list would place the 2:1 interface somewhere
different at every rung and the interface error would be measured on a different
problem each time. The ball's centre is off-centre and its radius is not a
multiple of any coarse width, so the interface cuts the base grid differently at
every rung and no rung can pass by a symmetry accident.

## The manufactured fields

Both are closed form, analytic on all of `R³`, with analytic derivatives
(`src/mms.rs`):

```text
u(x)   = sin(k₁·x + p₁) + 0.6 cos(k₂·x + p₂)
Δu(x)  = −|k₁|² sin(k₁·x + p₁) − 0.6 |k₂|² cos(k₂·x + p₂)

F(x)   = [ sin(a·x + pₐ),  cos(b·x + p_b),  sin(c·x + p_c) ]
∇·F(x) = aₓ cos(a·x + pₐ) − b_y sin(b·x + p_b) + c_z cos(c·x + p_c)
```

with `k₁ = (1.9, 1.3, −0.8)`, `k₂ = (−1.2, 1.7, 1.4)`, `a = (1.3, −0.9, 1.7)`,
`b = (−1.1, 1.5, 0.8)`, `c = (0.7, 1.1, −1.9)` and phases `0.57, 2.71, 0.31,
1.07, 2.13`.

Three choices that matter:

1. **Nothing is axis-aligned and nothing is separable.** A tensor-product
   manufactured solution cannot excite a cross-derivative error, and the 2:1
   interface error measured below is *entirely* a transverse-gradient effect. A
   separable field is the classic way an MMS ladder passes while the operator is
   broken.
2. **`F` is neither solenoidal nor a gradient**, and it is a different field from
   `u`, so the divergence arm and the Laplacian arm are not secretly the same
   measurement.
3. **`|k| ≈ 2.4–2.5`**, so at the coarsest rung of every family (`h = 1/8`) the
   resolution parameter `|k|·h ≈ 0.31`: the ladder *starts* inside the asymptotic
   range instead of climbing into it, which is what makes a six-rung fit
   meaningful.

**No boundary condition is involved.** The manufactured fields are analytic
everywhere, so a ghost cell is seeded with the exact value at its own centroid
and a physical-boundary face is evaluated at its own centroid like any other
face. A boundary-condition error would be a second source of truncation error
and would make the measured order a statement about two things at once.

**Point values in, point values out.** Cell values are `u` at the stored cell
centroid; the discrete operator's output is compared against the exact operator's
*point value* at the same centroid. The alternative (cell averages) differs by
`O(h²)` and so cannot change any order band here, but it would change the
constants; the convention is stated because it has to be the same one at every
rung.

## The two variants, and why there are two

The divergence arm is run twice on the forest family, with **one** thing
different:

| variant | face quadrature point |
|---|---|
| `stored` | `Face::centroid`, exactly as `ForestMesh` stores it. **This is what every solver on FIELD reads today.** |
| `corrected` | `Face::centroid` on a same-level face; at a 2:1 interface, the geometrically correct face centroid instead, rebuilt from the analytic `CellBox`es as the side centroid of whichever of the two cells is finer, because the finer cell's side is entirely contained in the coarser cell's side and *is* the face |

The variants therefore differ **only at a 2:1 interface** — which is exactly
`bench_mesh_identities`' defect 1 (a coarse/fine face centroid is stored as the
midpoint of the two cell centres, `dc/8` wrong along the normal and `dc/8` wrong
on both transverse axes). Same-level faces are passed through **by
construction** rather than recomputed: the stored midpoint already *is* the face
centre there and that bench measures it as exactly right (`i3_cent_flat = 0`),
but recomputing it through the `CellBox` lattice would reach the same point by a
different floating-point expression and differ in the last ulp. Passing it
through is what makes `PRE … div_flat_delta` a **bit-exact** zero and the pair a
controlled experiment on exactly one quantity.

The Laplacian is **not** run in two variants, because it cannot be: the
two-point flux never reads `Face::centroid` at all. It is therefore
*structurally immune* to defect 1, and a failure of its AMR arm cannot be
explained by it. That is the point of saying so here rather than leaving it a
confound — see [Which explanation applies](#which-explanation-applies-where).

## Where the bands come from

Every band below was derived from the stencil before the first production run
and **is not adjusted after seeing data**. The derivations live in doc comments
on the two operators in `src/mms.rs`; the summary:

### Face divergence, box mesh, correct sampling point → order 2

For a box cell the operator is the midpoint rule applied once per side to
`∮F·n dA`, whose exact value is `V_c · avg_c(∇·F)` by the divergence theorem.
Midpoint on a side of extent `(h₁, h₂)` errs by
`(A/24)(h₁² ∂₁² + h₂² ∂₂²)(F·n) + O(h⁴)`; the cell average differs from the
centroid point value by `(1/24) Σ_d h_d² ∂_d²(∇·F) + O(h⁴)`. Both are
`O(h_local²)` on **any** box mesh, graded or not. **Order 2**, and the only way
to lose it is a face whose quadrature point is not the face's area-weighted
centre.

### Face divergence at a 2:1 interface, stored sampling point → order 0

On the **coarse** side the four stored sub-face centroids sit at transverse
offsets `(±dc/8, ±dc/8)` — the right pattern, contracted by a half — so the
first-order transverse errors cancel exactly in the sum over the four
sub-faces. The normal offset does not cancel: all four sit `dc/8` *inside* the
true face plane. The coarse side therefore contributes
`A·(F·n)|_{x_f − n dc/8} = A(F·n)|_{x_f} − A(dc/8)∂_n(F·n) + …`, and dividing by
`V = dc³` leaves `−(1/8)∂_n(F·n)`: **independent of `dc`**.

On the **fine** side there is one sub-face and nothing cancels; the error is
`(1/4)` times a fixed combination of first derivatives, again `dc`-independent.

So the jump-cell error does not shrink under refinement: **order 0** in `L∞`.
This is the same arithmetic that makes `bench_mesh_identities` report
`i2_rel = 0.25` and a signed `−1/24` on the coarse side — put `F = x`, for which
`∂_n(F·n) = 1`, and the coarse-side prediction `−1/8` of `∮x·n/V` is exactly
that bench's `−1/24` of `(1/3)∮x·n/V`. The two benches are measuring one defect
through two different instruments and agree to the digit.

Because the jump cells occupy a volume fraction `O(h)` (a fixed interface area,
cells of size `h`), an `O(1)` error there reads **order 0 in `L∞`, 1/2 in `L2`
and 1 in `L1`**. All three are gated; reporting only `L2` is how a surface
defect gets mistaken for half-order convergence of the scheme.

### Two-point Laplacian, uniform and smoothly graded → order 2

On a box mesh whose two cells across a face share their transverse centroid
coordinates the operator separates exactly into three one-dimensional operators.
With `a = h_o/2`, `b = h_c/2`, `d = a + b`:

```text
(u(x_f + a) − u(x_f − b)) / d  =  u'(x_f) + ((a − b)/2) u''(x_f) + O(h²)
```

so the face gradient is second order **iff `h_o − h_c = O(h²)`**. Uniform: the
difference is exactly 0. Smooth map `x = φ(ξ)` with `ξ` uniform:
`h_j = φ'(ξ_j)Δξ`, so `h_{j+1} − h_j = φ''Δξ² + O(Δξ³) = O(h²)`, and the two
neighbouring first-order face errors differ by `O(Δξ³)`, which the outer `1/h_c`
turns back into `O(h²)`. **Order 2.**

Refining at a *fixed* per-cell ratio `q` instead gives `h_{j+1} − h_j = (q−1)h_j`
and a residual `((q−1)²/4q)·u''` that is `O(1)` — that ladder would read **order
0** and would be measuring the mesh sequence, not the operator. This is why the
graded family is defined by a fixed *total* stretch and why `grade_dq` (the
worst per-cell width jump, `q − 1`) is reported at every rung and gated to decay
like `h`.

### Two-point Laplacian at a 2:1 interface → order −1

At a 2:1 face the two cell centroids are **not** collinear with the face normal:
the fine leaf's centre is offset `dc/4` transversely on two axes from its coarse
neighbour's. Then

```text
(u_o − u_c)/d = ∂_n u + (∇_t u · Δx_t)/(n̂·Δx) + O(h),
   |Δx_t| = √2 dc/4,   n̂·Δx = 3dc/4   ⇒   |Δx_t|/(n̂·Δx) = √2/3 = 0.4714
```

The transverse term is an **`O(1)` error in the gradient**, `h`-independent.
Multiplied by `A_f` and divided by `V_c` that is `O(h^{-1})` in the Laplacian, so
a jump-adjacent **fine** cell's error *grows* under refinement: **order −1** in
`L∞`, and with the `O(h)` volume fraction, **−1/2 in `L2`** and **0 in `L1`**.
On the coarse side the four sub-faces carry the four sign combinations of
`±∂_{t1} ± ∂_{t2}` and the `O(1)` term cancels, leaving `O(1)` in the Laplacian.

`PRE … nonorth_jump` measures `|Δx_t|/(n̂·Δx)` directly and is gated at
`√2/3`, so the stated cause is a measured number and not an assertion.

## Pre-registered pass bands

Order is the **least-squares slope of `log|e|` against `log h`** over the
**finest four rungs** of the ladder (`h = 1/n`, nominal). The full-ladder slope
and every successive-pair order are reported too, and appear in the plot, but
the gate is the finest-four slope — that is the asymptotic claim, and fixing
*which* fit is gated before the run is as much a part of pre-registration as the
band is.

| # | family | operator | variant | cell set | norm | predicted | pass band |
|---|---|---|---|---|---|---|---|
| 1 | `uniform` | div | stored | all | L∞, L2, L1 | 2 | `[1.85, 2.15]` |
| 2 | `uniform` | lap | stored | all | L∞, L2, L1 | 2 | `[1.85, 2.15]` |
| 3 | `graded` | div | stored | all | L∞, L2, L1 | 2 | `[1.80, 2.20]` |
| 4 | `graded` | lap | stored | all | L∞, L2, L1 | 2 | `[1.80, 2.20]` |
| 5 | `forest` | div | stored | all | L∞ | 0 | `[−0.25, 0.25]` |
| 6 | `forest` | div | stored | all | L2 | 1/2 | `[0.25, 0.75]` |
| 7 | `forest` | div | stored | all | L1 | 1 | `[0.75, 1.25]` |
| 8 | `forest` | div | stored | jump | L∞ | 0 | `[−0.25, 0.25]` |
| 9 | `forest` | div | stored | flat | L∞, L2, L1 | 2 | `[1.70, 2.30]` |
| 10 | `forest` | div | corrected | all | L∞, L2, L1 | 2 | `[1.70, 2.30]` |
| 11 | `forest` | div | corrected | jump | L∞ | 2 | `[1.70, 2.30]` |
| 12 | `forest` | lap | stored | all | L∞ | −1 | `[−1.25, −0.75]` |
| 13 | `forest` | lap | stored | all | L2 | −1/2 | `[−0.75, −0.25]` |
| 14 | `forest` | lap | stored | all | L1 | 0 | `[−0.25, 0.25]` |
| 15 | `forest` | lap | stored | jump | L∞ | −1 | `[−1.25, −0.75]` |
| 16 | `forest` | lap | stored | flat | L∞, L2, L1 | 2 | `[1.70, 2.30]` |

The bands widen from `±0.15` on the uniform family to `±0.20` graded and `±0.30`
on the forest for a stated reason, not to make a pass easier: the uniform ladder
has one cell size and a clean `h²` constant; the graded ladder's `L∞` lives in
the largest cell and its ratio to the nominal `h` only becomes constant
asymptotically; the forest ladder mixes two cell sizes and its refined-cell
*count* changes by a few per cent from rung to rung as the ball cuts the base
grid differently, which is a real few-per-cent wobble in the fitted slope. The
derived non-integer orders (`±1/2`) keep `±0.25`, because a fractional order
comes from a volume-fraction argument whose constant also only settles
asymptotically.

### Preconditions (not identities)

Fixed, non-fitted gates. These are the assumptions this bench's own construction
rests on; if one fails, the order numbers above are meaningless rather than
merely out of band.

| row | required | why this bench needs it |
|---|---|---|
| `cells_nofaces` | `= 0`, every rung | a cell with no faces would silently contribute a zero-divergence error |
| `nonorth_flat` | `≤ 1e-15`, every rung, every family | the structured and same-level stencils must be exactly orthogonal, or the "order 2" prediction does not apply to them |
| `nonorth_jump` | `|x − √2/3| ≤ 1e-12` on `forest` | the stated *cause* of arms 12–15, measured |
| `grade_dq` | `= 0` on `uniform`; fitted slope vs `h` over the finest 4 rungs in `[0.90, 1.10]` on `graded` (the derivation gives `1 + h/(1−h)`, so `≈ 1.03` over that window) | the graded ladder is a smooth map refined, not a fixed ratio refined — the thing arm 4's band depends on |
| `lattice_res` | `≤ 1e-9` on `forest` | the analytic `CellBox` lattice matched the mesh's leaves, so `corrected` is built on the right geometry |
| `parity_bad`, `level_bad`, `ghostflag_bad` | `= 0` on `forest` | ditto |
| `vol_rel`, `cellcent_rel` | `≤ 1e-14` on `forest` | ditto. (`bench_mesh_identities` proves these against closed form on its own meshes; this is the same check on *this* bench's meshes, which are different meshes) |
| `div_flat_delta` | `= 0` exactly on `forest` | the null test of the `corrected` variant: it must change nothing away from a jump |

## Which explanation applies where

The point of pre-registering two different AMR predictions is that the forest
family has **two** independent geometric problems at a 2:1 interface, and a
single "the AMR arm is first order" line would conflate them. They are
distinguished here by construction, not by argument:

| arm | reads `Face::centroid`? | reads the centroid-to-centroid vector? | explanation | how it is isolated |
|---|---|---|---|---|
| div, `stored` | **yes** | no | **`bench_mesh_identities` defect 1** — the stored coarse/fine face centroid is the midpoint of the two cell centres | arm 10/11: re-sampling at the geometrically correct face centroid and changing **nothing else** restores order 2. `div_flat_delta = 0` proves nothing else changed |
| lap | **no** | **yes** | **centroid non-collinearity**, inherent to cell-centred two-point flux across a 2:1 interface. Not defect 1 | the operator does not read the quantity defect 1 corrupts, so defect 1 cannot be the cause. `nonorth_jump = √2/3` measures the quantity that is the cause |
| either, `flat` set | — | — | nothing: these are same-level stencils | arms 9 and 16, order 2 on the same meshes and the same run |

So an AMR arm reading a degraded order here has a named geometric explanation
with a controlled experiment behind it, which is what this rung was supposed to
deliver. Note that the Laplacian's problem is **not a FIELD defect**: a two-point
flux across a non-matching interface is first order in the gradient in *any*
cell-centred FV code, which is why production AMR codes add a correction
(a gradient reconstruction, a deferred correction, or a flux-register/refluxing
step). FIELD's `AdaptiveMesh::for_each_coarse_fine_face` exists for exactly that
and this bench deliberately does **not** use it — the measurement here is of the
*uncorrected* operator, which is what a solver that ignores refluxing gets.

## What the three missed bands turned out to be

Five of the 30 pre-registered order bands were missed, on three arms. **The
bands are unchanged.** What follows is a *second*, post-hoc derivation of each —
written after the run, labelled as such, and confirmed by a cell-set split that
was also added after the run (the `interior`/`bdry` and `jumpcoarse`/`jumpfine`
sets in `src/main.rs`, reported in their own "post-hoc diagnostics" section of
the sweep and gated nowhere). Each missed arm is then **pinned two-sided** at
the derived order, ±0.25, so this gate goes red if the number moves either
way — including if it gets *fixed*, which is the signal that the pin exists to
produce. That is the convention `bench_mesh_identities` uses for the two
`ForestMesh` defects it found, and it carries the same caveat: a band derived
from the data that produced it is weaker evidence than one registered in
advance, and re-registering these five against an independent run is a
FOLLOWUP, not a claim made here.

### A. The graded Laplacian is first order in the boundary cell layer only

| set | `L∞` | `L2` | `L1` |
|---|---|---|---|
| `interior` (post-hoc) | **+1.994** | +2.024 | +2.021 |
| `bdry` (post-hoc) | **+1.018** | +1.071 | +1.097 |
| `all` (pre-registered, band `[1.80, 2.20]`) | **+1.018** ✗ | +1.552 ✗ | +1.972 ✓ |

`UniformMesh`'s ghost layer repeats the **outermost interior cell's width**
outward. On a graded axis the interior widths satisfy
`h_{j+1} − h_j = φ''Δξ² + O(Δξ³) = O(h²)`, smoothly in `ξ`; the ghost instead
gives `h_0 − h_{−1} = 0` **exactly**. Recall the face-gradient error from the
band derivation: `((a − b)/2) u''` with `a − b = (h_{j+1} − h_j)/2`. So

- an **interior** face errs by `((h_{j+1} − h_j)/4) u'' = O(h²)`, smooth in `ξ`;
- the **boundary** face errs by exactly `0`.

The Laplacian is the difference of two neighbouring face errors over `h_c`. In
the interior those two errors are two samples of one smooth `O(h²)` function, so
their difference is `O(h³)` and the Laplacian error is `O(h²)` — the
pre-registered prediction, and `interior` measures **+1.994**. In the one boundary
cell, one of the two is anomalously `0`, nothing cancels, and the error is
`O(h²)/h = O(h)`.

The `all` numbers are then forced: a first-order error on a one-cell-deep layer
of volume fraction `O(h)` gives `L∞ ~ h`, `L2 ~ h·√h = h^1.5`, `L1 ~ h·h = h²`.
Measured **1.018 / 1.552 / 1.972** against derived **1 / 1.5 / 2**.

Three independent confirmations that the cause is the ghost *width* and not the
operator or the grading:

- `uniform lap bdry` = **+1.987**. With `q = 1` the constant-width ghost *is* the
  map's continuation, and the boundary layer is second order.
- `graded div bdry` = **+1.981**. The face divergence evaluates `F` at face
  centroids and never reads a cell-to-cell distance, so it does not see the
  ghost width at all.
- `grade_dq slope` = **+1.043**, inside its own precondition band, so the graded
  ladder really is one smooth map refined and the `O(h²)` interior argument
  applies.

**This is a FIELD finding, not a bench artefact.** On a graded `UniformMesh` the
two-point Laplacian is second order in the interior and **first order in the
boundary cell layer**, because the ghost extrapolation does not continue the
stretching map. Extrapolating the ghost width by the map's own ratio
(`h_{−1} = h_0 / q`) would restore it; that is a `crates/field_core` change, out
of scope for an examples-and-docs benchmark, and is carried as a FOLLOWUP with
this bench as the reproducer. `bench_mesh_identities` already flags the
constant-width extrapolation as the soft spot in its own ghost geometry ("the
only possible definition of the truth outside the domain"); this quantifies what
it costs.

### B. Correcting the coarse/fine centroid buys consistency, not second order

| set | `L∞` | `L2` | `L1` |
|---|---|---|---|
| `jumpfine` (post-hoc) | **+2.024** | +1.978 | +1.977 |
| `jumpcoarse` (post-hoc) | **+0.884** | +0.972 | +0.977 |
| `jump` (pre-registered, band `[1.70, 2.30]`) | **+0.884** ✗ | +0.996 | +1.031 |
| `all` (pre-registered, band `[1.70, 2.30]`) | **+0.884** ✗ | +1.589 ✗ | +1.997 ✓ |

The band derivation above said "the midpoint rule errs by `(A/24)(h₁²∂₁² +
h₂²∂₂²)(F·n)`, so the operator is `O(h²)`". That step skipped a cancellation it
was silently relying on. Divided by `V`, a *single* face's midpoint error is
`A h² / V = O(h)`, not `O(h²)`. Second order on a box mesh comes from the two
**opposite** faces of each axis: their errors enter `Σ_f s_f ∫F·n` with opposite
signs and differ only by the `O(h)` variation of `(∂₁² + ∂₂²)(F·n)` across the
cell, so

```text
(A h²/24)[ g(x + h/2) − g(x − h/2) ] / V  =  (h⁴/24)(h ∂_x g)/h³  =  O(h²),
                                              g = (∂_y² + ∂_z²) F_x
```

That cancellation is **unconditional only while every side of the cell is
integrated by the same rule.** At a 2:1 interface with the corrected sampling
point it is not. The coarse cell's jump side is integrated by a **2×2 composite**
midpoint rule — four quarter-faces of extent `h/2` each — whose error is a
*quarter* of the single-face rule's:

```text
single    : (A/24)( h²∂₁² + h²∂₂² ) g
composite : 4 · (A/4)/24 · ( (h/2)²∂₁² + (h/2)²∂₂² ) g  =  (A/24)(h²/4)(∂₁² + ∂₂²) g
```

The opposite side still uses the single rule, so the residual is `3/4` of one
side's error instead of `O(h)` of it:

```text
Σ_f s_f (error)  ≈  (A h²/24)[ g/4 − g ]  =  −(3/4)(A h²/24) g
   divided by V  =  −(h/32)(∂_y² + ∂_z²) F_x        →   order 1
```

The **fine** side of the same interface keeps the single-face rule on all six of
its own faces, keeps the cancellation, and keeps order 2 — which is exactly the
`jumpfine` = **+2.024** / `jumpcoarse` = **+0.884** split measured, and it is why
the pre-registered `jump` band failed while the pre-registered `flat` band passed
at **+1.974**.

So, as a result about FIELD:

> **Correcting the stored coarse/fine face centroid raises the AMR face
> divergence from *inconsistent* (order 0, an `O(1)` refinement-proof error) to
> *consistent* (order 1). It does not restore second order.** Second order at a
> 2:1 interface additionally needs the two sides of the coarse cell integrated at
> matching order — a genuine flux correction (`AdaptiveMesh::for_each_coarse_fine_face`
> exists for this) or a higher-order quadrature on the non-jump sides. A better
> sampling point is necessary and not sufficient.

That is a sharper statement than the pre-registered band would have produced if
it had passed, and it is the kind of thing an MMS rung is for. It also means
`bench_mesh_identities`' defect 1 is a real `O(1)` bug *and* fixing it alone will
not give `dev_field_efvm` a second-order AMR flux divergence.

### C. What the pre-registration got right about the AMR Laplacian

Not a miss, recorded because the post-hoc split confirms a *mechanism* the band
table asserted in advance. The band derivation claimed the `O(1)` transverse
gradient error cancels over the coarse cell's four sub-faces and does not cancel
on the fine side. Measured:

| set | `L∞` | reading |
|---|---|---|
| `jumpfine` | **−0.940** | order −1: the error **grows** under refinement, as derived |
| `jumpcoarse` | **+0.011** | order 0: the `O(1)` term cancelled, leaving `O(1)`, as derived |
| `flat` | **+1.982** | order 2 |

So the two sides of the interface behave differently in exactly the way the
pre-registered derivation said, and the `all`-set orders (`−0.940`, `−0.420`,
`+0.073` against derived `−1`, `−1/2`, `0`) follow from the `O(h)` volume
fraction of the interface layer.

## Running it

```sh
python3 examples/bench_mesh_operators/sweep.py              # the gate: PASS/FAIL
python3 examples/bench_mesh_operators/sweep.py --local      # skip mac-run, run here
python3 examples/bench_mesh_operators/sweep.py --jobs 4     # concurrent mac-run jobs
```

`sweep.py` builds the binary, launches one process per `(family, n)` case
(by default through `mac-run --host auto`, several at a time), parses the
`MESH` / `PRE` / `OP` lines, fits the orders, gates them against the table
above, writes `results/*.json` and regenerates `plots/mesh_operators.svg`.
Every case carries `--max-secs`; a rung that exceeds it prints `WITHHELD` and
the sweep records it as withheld rather than failing the gate, so a wall-clock
problem can never be mistaken for a numerical one.

A single case, by hand:

```sh
cargo run --release -p bench_mesh_operators -- forest 16
```

## Results

**25 of 30 pre-registered order bands met; three arms missed and explained after
the fact; nothing withheld.** Three headline numbers, all on
`field_amr::ForestMesh` or a graded `UniformMesh`:

| | measured |
|---|---|
| FIELD's face divergence at a 2:1 interface | order **−0.014** — an `O(1)` error, flat across a factor 5 in `h`. Away from the interface, **+1.974** |
| FIELD's two-point Laplacian at a 2:1 interface | order **−0.940** — the error *grows* from 39.6 to 180.0 as `h` shrinks 5× |
| re-sampling at the correct coarse/fine face centroid | order **−0.014 → +0.884**: inconsistent to consistent, **not** to second order |

See [`RESULTS.md`](RESULTS.md) for the full table, the ladder as run, the host,
and the commits the bands were pre-registered at.

## Where this is weak

1. **The reference is this bench's own analytic field, not an external code.**
   Tier *self-convergence against a manufactured solution*: it is exact and it
   is sharp about order, but it is not independent evidence against anything
   outside FIELD. A second operator with the same sign error in the same place
   would agree with it.
2. **Serial only.** Every case is one process. The operators are local stencils
   and the halo exchange that would feed them across a rank boundary is gated
   separately (`bench_halo_partition`, `bench_periodic_halo`, and
   `bench_mesh_identities`' cross-rank I4), but *this* bench does not prove that
   a decomposed run reproduces these orders. That is a real gap and it is the
   obvious next rung.
3. **Two operators, not the scheme.** A face divergence and a diffusive flux are
   the two commonest operators but they are not a solver: no limiter, no
   reconstruction, no time integration, no Riemann solve. An MMS ladder on
   `dev_field_efvm`'s actual flux function is a different and harder
   benchmark.
4. **`field_p4est`'s forest is not covered.** p4est is a C library the Macs do
   not have and the Macs are this track's first-choice compute, so the AMR arm
   runs on `field_amr::ForestMesh`. `bench_mesh_identities` found the *same*
   coarse/fine centroid defect on a real p4est forest on `elizabeth-hpc`, so the
   defect is not `field_amr`-specific — but the *order* measured here is, and
   this bench does not claim otherwise.
5. **Only one refinement pattern, and only two levels.** `ForestMesh` is
   two-level by construction. A three-level hierarchy, or a 4:1 jump, would be a
   different stencil and is not measured. The ball is one shape; a planar
   interface or a single isolated cell would weight the coarse and fine sides of
   the interface differently.
6. **`x` is uniform in the graded family.** `UniformMesh` carries explicit edges
   only in y and z, so the graded family grades two axes out of three. A fully
   graded mesh would exercise the same one-dimensional argument on a third axis
   and should give the same answer, but it is not run.
7. **The `L∞` norms are maxima over a cell set, not pointwise bounds on a
   function.** They are the right thing to gate — a solver feels the worst cell —
   but a single anomalous cell moves them, and on the forest family the cell set
   membership itself changes slightly from rung to rung as the ball cuts the
   base grid differently. That wobble is the stated reason the forest bands are
   `±0.30` rather than `±0.15`.
8. **The bands are a judgement call.** They come from a stencil analysis of
   *this* discretisation, derived and committed before the first production run
   (see `RESULTS.md` for the commit), and a band is a claim about the asymptotic
   constant settling within six rungs. Six rungs over a factor 8 in `h` is
   enough for a clean `h²`; it is thinner evidence for the fractional orders in
   arms 6 and 13, where the volume-fraction constant settles more slowly.
9. **Five of the 30 bands were missed, and their replacements are post-hoc.**
   The pins in [What the three missed bands turned out to
   be](#what-the-three-missed-bands-turned-out-to-be) are derived from a second
   stencil expansion, but they were written *after* seeing the numbers they are
   pinned to, and the diagnostic cell sets that confirm them were added after
   too. That is strictly weaker evidence than the 25 bands that were registered
   in advance and met, and it is why the derived orders are carried as a
   FOLLOWUP to be re-registered against an independent run rather than
   presented as a prediction this bench verified. The honest reading of this
   directory is: **25 of 30 pre-registered bands met; three arms explained after
   the fact.**
10. **`forest div corrected` is not a scheme anybody runs.** It is a *diagnostic
    counterfactual*: FIELD does not sample at the corrected point, so arm 10/11
    measures what would happen if `ForestMesh` were fixed, not what happens
    today. Arm 5 is the number a solver on FIELD actually gets.
11. **The order fit is a least-squares slope, not a Richardson estimate with an
    error bar.** Six rungs, no uncertainty quantification, and the finest-four
    window was chosen in advance but is still a window. The successive-pair
    orders are in `results/operators.json` for anyone who wants to see how
    steady the convergence is rung by rung.

## Who else reads these operators

FIELD's rule for anything that lands in `field` itself is "useful for me, and
useful for someone else". This bench adds no `src/` — it is examples-and-docs
only, and both defects it touches are *recorded* in `bench_mesh_identities`
rather than patched here. The contract it gates has named consumers beyond CFD:

- **`dev_field_efvm`** — the face divergence *is* its flux loop. Arm 5 says
  that on a `ForestMesh` with 2:1 refinement its conservation-law residual
  carries an `O(1)` error in every jump-adjacent cell that refinement never
  removes.
- **`dev_field_fem`** — its face integrals are evaluated at the face centroid,
  so arm 5's cause (defect 1) is an `O(1)` error in an FEM face term on any AMR
  mesh, by the same arithmetic.
- **a conduction / material-response solver** — the two-point Laplacian is the
  conduction operator. Arm 12 says an AMR conduction solve on `ForestMesh`
  *diverges* at the interface without a flux correction, which is a
  design constraint on any such solver and not a tuning parameter.
