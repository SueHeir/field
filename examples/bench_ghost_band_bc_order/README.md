# `bench_ghost_band_bc_order` — which ghost-band continuation rule keeps a boundary condition second order on a graded axis

**Evidence tier: verification (MMS / manufactured solution, exact cell averages
in closed form).** There is no experiment and no external code here. What is
measured is the observed order of accuracy of a discretisation against an exact
solution, and the independent reference is the analytic derivation in
"Pre-registered order bands" below, written down before the first production run.

## The open defect this settles

On a **non-periodic** axis a ghost cell outside the physical domain has no owner
rank, so unlike every other ghost its edges cannot be sliced out of the global
edge array. `field_core::UniformMesh` continues the **end spacing linearly**
(`crates/field_core/src/uniform.rs`, `edge_at`):

```rust
if g < 0            { global_edges[0]        + (g as f64) * d_first }
else if g > n_global { global_edges[n_global] + ((g - n_global) as f64) * d_last }
```

so every out-of-domain ghost gets the outermost *interior* cell's width. On a
graded axis that is **not** the stretching map's own continuation. Two other
rules are equally defensible:

| rule | low-side widths, outward | high-side widths, outward |
|---|---|---|
| `linear` — today's FIELD rule | `d₀, d₀, d₀, …` | `d_{n−1}, d_{n−1}, …` |
| `geometric` — continue the grading | `d₀/q, d₀/q², …` | `d_{n−1}·q, d_{n−1}·q², …` |
| `mirrored` — reflect the interior | `d₀, d₁, d₂, …` | `d_{n−1}, d_{n−2}, …` |

`examples/bench_stretched_ghost_geometry` measured that `linear` and `geometric`
disagree by up to **`5.122e-01` of the axis extent** at `ratio = 1.35`,
`ng = 3`, and **deliberately refused to gate any of the three**, because picking
one is a choice and nobody had the data:

> Whether a boundary condition imposed through that band is still second-order
> on a strongly graded mesh is a convergence study with a known solution, which
> this is not.

This is that convergence study.

**The `5.122e-01` is reproduced here, independently.** This bench's own geometry
code, which never reads that bench, prints
`GEOM rule=geometric vs=linear layer=3 dhi=5.12157626565694191e-1` for
`ny = 11`, `ratio = 1.35`, `ng = 3`. So the quantity that number is, which the
prose did not state, is now pinned: it is the **centre** of the *third*
out-of-domain ghost at the *high* (coarse) end, as a fraction of the axis
extent. Closed form: `1.9025 · d_{n−1}/L`.

## The problem

`−u'' = f` on `y ∈ [0, 1]`, cell-centred finite volume on a geometrically graded
y axis of a real `field_core::UniformMesh` (`nx = nz = 8`, `ny = n`, `ng = 3`,
non-periodic on every axis so the y band really is out-of-domain).

**Manufactured solution:** `u(y) = sin(k y + φ)`, `k = 2.3`, `φ = 0.37`. Exact
cell average over any interval, in closed form and valid outside `[0,1]` too
(which is what a ghost cell needs):

```
ū[a,b] = ( cos(k a + φ) − cos(k b + φ) ) / ( k (b − a) )
```

and `f = −u'' = k² u`, so `f̄ = k² ū` **exactly** — the right-hand side carries
no quadrature error of its own. `u(0) = 0.3616`, `u(1) = 0.4536`,
`u'(0) = +2.1445`, `u'(1) = −2.0509`: all four non-zero, and the two slopes of
opposite sign, so neither a Dirichlet nor a Neumann datum is a hidden zero and a
sign error cannot cancel between the ends.

**Operator:** the two-point face gradient
`Ĝ_m = (U_m − U_{m−1})/(c_m − c_{m−1})`, and nothing else. That is the operator
`field_core`'s own diffusive flux is, and it is the only one that reads a
cell-to-cell distance across a boundary face.

**The condition is imposed by filling a ghost cell**, not by substituting a
special boundary-flux formula — because that is how FIELD's BC plugins work, and
it is the only path on which the ghost geometry can matter at all. Five fills,
each affine in the owning cell (`U_ghost = α·U_own + β`), shown at the low end:

| fill | low end | reads ghost geometry? |
|---|---|---|
| `dir_aware` | `U₋₁ = U₀ + (g − U₀)(c₋₁ − c₀)/(E₀ − c₀)` | yes, the centroid |
| `dir_alg` | `U₋₁ = 2g − U₀` | **no** |
| `neu_aware` | `U₋₁ = U₀ − s·(c₀ − c₋₁)` | yes, the centroid |
| `neu_alg` | `U₋₁ = U₀ − s·h₀`, `h₀ = spacing(1,0)` | **no** |
| `prescribed` | `U₋₁ = ū` over the ghost cell's own span | yes, the span |

`s` is the prescribed `du/dy` at the wall, not the outward-normal flux: an
unsigned convention would let a sign error cancel between the two ends.

**Seven arms.** A pure-Neumann problem is singular, so each Neumann arm pairs the
condition under test with `dir_aware` at the other end — the fill already shown
insensitive to the rule — and both ends are run separately because with
`ratio > 1` the low end is the *fine*, clustered end and the high end the
*coarse* one.

| arm | low end | high end |
|---|---|---|
| `dir_aware` | `dir_aware` | `dir_aware` |
| `dir_alg` | `dir_alg` | `dir_alg` |
| `neu_lo_aware` | `neu_aware` | `dir_aware` |
| `neu_lo_alg` | `neu_alg` | `dir_aware` |
| `neu_hi_aware` | `dir_aware` | `neu_aware` |
| `neu_hi_alg` | `dir_aware` | `neu_alg` |
| `prescribed` | `prescribed` | `prescribed` |

**Two measurements, both reported, because they do not answer the same question.**

1. `tau` — the truncation error of the operator *with the fill in place*,
   `τ_j = −(Ĝ_{j+1} − Ĝ_j)/h_j − f̄_j`, on the **exact** cell averages. This is
   consistency.
2. `err` — the error of the **solved** field against the exact cell averages.
   This is the observed order of accuracy in the usual sense.

They differ, and the difference is the single most important thing in this
directory. A localised `O(1)` inconsistency at a **Dirichlet** boundary is
damped by a discrete Green's function that *vanishes* there and costs the
solution nothing; the same inconsistency at a **Neumann** boundary is not damped
and costs a whole order. A study reporting only `tau` would condemn every
Dirichlet arm; one reporting only `err` would miss the band defect entirely.

**Cell sets:** `all`, `bdry` (both end cells), `interior`, and `bdry_lo` /
`bdry_hi` (the single end cell). The end-resolved sets are necessary, not
cosmetic: a `dir_aware` end carries an irreducible `O(1)` truncation error of
its own (the half-cell one-sided wall gradient, `= −u''/3` at that wall), which
would mask in `L∞` everything the Neumann end under test does.

## The two mesh families, and why the primary one is not the literal reading

This is the most consequential choice in the bench.

- **`map` — the primary family.** The label `ratio` fixes a *total* stretch
  `R = ratio¹⁰`, and the per-cell ratio at `n` cells is `q = R^(1/n)`. Every rung
  is then the same fixed smooth stretching map `y(ξ) = (R^ξ − 1)/(R − 1)` sampled
  more finely: `max h / min h = R` at every rung, and `q − 1 = ln(R)/n = O(h)`.
  At `n = 10` the per-cell ratio **is** the label, exactly.

  | label | `R = max h / min h` |
  |---|---|
  | 1.0 | 1.00 (the uniform control) |
  | 1.1 | 2.59 |
  | 1.2 | 6.19 |
  | 1.35 | 20.1 |

- **`fixed` — the literal reading, reported and gating nothing.** The goal that
  commissioned this bench named the ratios as per-cell ratios. Holding `q` fixed
  while `n` grows does **not** refine a map: the coarsest cell stays
  `(q−1)/q ≈ 0.26` of the axis at *every* rung, so the coarse end is never
  resolved and no scheme can converge there. Its fitted exponents are reported
  as **NOT-AN-ORDER**. Rungs whose `max h / min h` exceeds `1e8` are **withheld**
  rather than reported, because the tridiagonal elimination at that spread is
  round-off, not arithmetic.

`q − 1` is measured at every rung (`MESH grade_dq`) and its decay rate is a
**precondition**, not an assumption: on `map` it must decay like `h`.

**Ladder: `n ∈ {10, 20, 40, 80, 160}`** — five levels, a factor 16 in `h`. The
fit is the least-squares slope of `log(error)` against `log(1/n)` over the
**finest four** rungs. Which fit is gated is fixed here, before the run: a sweep
free to choose its window after seeing the data has no band at all.

## Pre-registered order bands

Derived analytically below, committed before the first production run. The
derivation, once, for the low end; `h` is the local cell width, `u''` and `u'''`
are `O(1)`.

The two-point gradient between cells `m−1` and `m` approximates `u'` at the
**midpoint of the two centres**, which sits at `E_m + (h_m − h_{m−1})/4`, so

```
  Ĝ_m = u'(E_m) + C·(h_m − h_{m−1})·u'' + O(h²)
```

For *interior* faces `h_m − h_{m−1}` is a smooth `O(h²)` function of `ξ`, so the
two face errors either side of a cell are two samples of one smooth function,
their difference is `O(h³)`, and `τ = O(h²)`. At the **boundary** face
everything depends on what the band and the fill do:

| at the boundary face `E₀` | `Ĝ₀` error | `τ` at that cell | solution |
|---|---|---|---|
| `dir_aware`, any rule — ghost coordinate **cancels algebraically**, `Ĝ₀ = (U₀−g)/(h₀/2)` | `(h₀/3)u''` = `O(h)` | `O(1)` | `O(h²)`: Dirichlet Green's function vanishes at the wall |
| `dir_alg`, `linear`/`mirrored` — **bitwise the same scheme** as `dir_aware`, since `c₀ − c₋₁ = h₀` exactly | `O(h)` | `O(1)` | `O(h²)` |
| `dir_alg`, `geometric` — implied wall at `E₀ + h₀(1−1/q)/4`, an `O(h²)` misplacement | `O(h)` | `O(1)` | `O(h²)` |
| `neu_aware`, any rule — `Ĝ₀ = s` **exactly** | `0` | `O(h)` | `O(h²)` |
| `neu_alg`, `linear`/`mirrored` — `h₀/(c₀−c₋₁) = 1` exactly | `0` | `O(h)` | `O(h²)` |
| `neu_alg`, `geometric` — `h₀/(c₀−c₋₁) = 2/(1+1/q) = 1 + O(h)` | `s(q−1)/2` = `O(h)` | `O(1)` | **`O(h)`**: Neumann Green's function does **not** vanish at the wall |
| `prescribed`, `linear`/`mirrored` — `h₀ − h₋₁ = 0` **exactly**, anomalous against a smooth `O(h²)` | `0` | `O(h)` | `O(h²)` |
| `prescribed`, `geometric` — `h₀ − h₋₁ = h₀(1−1/q)`, the map's own continuation | smooth `O(h²)` | `O(h²)` | `O(h²)` |

That gives the bands. **Fit window: finest 4 of 5 rungs. Family `map` only.**

### Gate A — solution order, `set=all`, `err_linf`

| arms | rules | ratios | predicted | band |
|---|---|---|---|---|
| all seven | all three | all four | **2.0** | `[1.80, 2.20]` |
| except `neu_lo_alg`, `neu_hi_alg` | `geometric` | 1.1, 1.2, 1.35 | **1.0** | `[0.80, 1.20]` |

### Gate B — truncation order at the end under test, `tau_linf`

| arm | set | rules | ratios | predicted | band |
|---|---|---|---|---|---|
| `dir_aware`, `dir_alg` | `bdry_lo`, `bdry_hi` | all | all | **0.0** | `[−0.20, 0.20]` |
| `neu_lo_aware` | `bdry_lo` | all | all | **1.0** | `[0.80, 1.20]` |
| `neu_hi_aware` | `bdry_hi` | all | all | **1.0** | `[0.80, 1.20]` |
| `neu_lo_alg` | `bdry_lo` | `linear`, `mirrored` | all | **1.0** | `[0.80, 1.20]` |
| `neu_hi_alg` | `bdry_hi` | `linear`, `mirrored` | all | **1.0** | `[0.80, 1.20]` |
| `neu_lo_alg`, `neu_hi_alg` | resp. | `geometric` | 1.0 | **1.0** | `[0.80, 1.20]` |
| `neu_lo_alg`, `neu_hi_alg` | resp. | `geometric` | 1.1, 1.2, 1.35 | **0.0** | `[−0.20, 0.20]` |
| `prescribed` | `bdry_lo`, `bdry_hi` | all | 1.0 | **2.0** | `[1.80, 2.20]` |
| `prescribed` | `bdry_lo`, `bdry_hi` | `linear`, `mirrored` | 1.1, 1.2, 1.35 | **1.0** | `[0.80, 1.20]` |
| `prescribed` | `bdry_lo`, `bdry_hi` | `geometric` | 1.1, 1.2, 1.35 | **2.0** | `[1.80, 2.20]` |

The `prescribed` / `linear` / graded row is a prediction this bench shares with
an already-landed result: `examples/bench_mesh_operators` measured
`graded lap bdry = +1.018` and `uniform lap bdry = +1.987` for exactly this
ghost content. Agreement there is a cross-check between two independently
written benches; disagreement would be a defect in one of them.

### Preconditions — exact, not fitted

| check | requirement | why |
|---|---|---|
| `CHECK centroid_dev` | **exactly `0.0`** | the `linear` rule in this bench *is* `UniformMesh`'s, bitwise, ghost band included — without this the bench measures a model |
| `CHECK width_dev` | **exactly `0.0`** | ditto for widths. `dx = dz = 2⁻³` and the domain is the unit cube, so `cell_volume/(dx·dz)` recovers `dy_arr[jr]` by an exact power-of-two scaling |
| `CHECK spacing_dev` | **exactly `0.0`** | `spacing(1,j)` is the accessor the `neu_alg` fill calls |
| `IDENT mir_lin_l1_lo/hi` | **exactly `0.0`** | the layer-1 identity: `mirrored` and `linear` are the *same cell* at the first ghost layer, on both ends, for every `q` |
| `IDENT geo_lin_l1_lo/hi` at `ratio = 1.0` | **exactly `0.0`** | all three rules collapse on the control |
| every `ARM`/`FLUX` number at `ratio = 1.0` | **bitwise equal across the three rules** | ditto, end to end |
| `dir_aware` vs `dir_alg` for `linear`, `mirrored` | **bitwise equal**, every case | the geometric-free mirror fill and the geometry-aware fill are the *same scheme* when the band is linear |
| `MESH grade_dq` slope vs `h`, family `map` | `[0.90, 1.10]` | the `map` ladder really is one smooth map refined |
| `MESH spread`, family `map` | constant across rungs to `≤ 1e-9` relative | ditto |

### Amendments made after the first production run

Recorded here so the diff against the pre-registration commit is readable. **No
order band in Gate A or Gate B was touched.** What changed is three
*preconditions* whose pre-registration arithmetic was wrong, and the addition of
a `KNOWN_MISSES` pin table for the sixteen gated rows that missed, exactly as
`bench_mesh_operators` and `bench_mesh_identities` do. Both are set out in full
in RESULTS.md.

| registered as | actually | amended to |
|---|---|---|
| `dir_aware` ≡ `dir_alg` **bitwise** | the same *scheme*, but two different f64 expression trees, amplified by the elimination's conditioning; worst measured `1.42e-12` relative | `≤ 1e-10` relative |
| `grade_dq` **exactly 0** at `ratio = 1.0` | `geometric_edges` is bitwise uniform at `q = 1`, but `grade_dq` is a ratio of differences of its edges and carries `O(n·eps)` | `≤ 1e-13` |
| `max h / min h` **constant** across `map` rungs | wrong closed form: it is `q^(n−1) = R^((n−1)/n)`, approaching `R` from below | checked against that closed form to `≤ 1e-12` relative, which is stricter than constancy |

## How to run it

```sh
python3 examples/bench_ghost_band_bc_order/sweep.py            # both Macs, 41 cases
python3 examples/bench_ghost_band_bc_order/sweep.py --local     # run here
python3 examples/bench_ghost_band_bc_order/sweep.py --only map
```

Forty-one independent single-process cases — two families × four ratios × five
rungs, plus the one `fixed 1.35 11` geometry case that reproduces the
`5.122e-01` figure. Nothing in a case depends on any other case, which is why
the ladder can be run several at a time through `mac-run --host auto`. The gate
regenerates `plots/ghost_band_bc_order.svg` and writes
`results/ghost_band_bc_order.json`.

## Weaknesses

Stated plainly, because several of them bound the recommendation.

1. **One manufactured solution family.** A single-mode sine, one wavenumber
   (`k = 2.3`). Every order here is the order of *this* `u`. A solution with a
   boundary layer of its own, or whose high derivatives are not all `O(1)`,
   could interact with the grading differently — in particular a solution whose
   `u''` vanishes at a wall would make the `dir_*` arms' `O(1)` truncation
   error disappear and change which arm is the binding one.
2. **One axis, and it cannot be the interesting one.** Only y (and z) can be
   graded in `UniformMesh`; there is no `x_edges`, x carries a scalar `dx`. So
   this is a 1-D study along y embedded in a 3-D mesh, and a *multi-axis* band —
   the corner ghosts, where two graded continuations meet — is not measured at
   all.
3. **A two-point operator only, which is why `mirrored` cannot be
   separated from `linear`.** The two rules are *bitwise the same cell* at the
   first ghost layer, on both ends, for every `q` (precondition `IDENT`, and the
   algebra is in `src/geom.rs`). A two-point operator reads only that layer.
   Every number this bench reports for `mirrored` is therefore identical to
   `linear` by construction, and the bench says so rather than claiming to have
   measured a tie. Separating them needs a wide-stencil consumer — a MUSCL
   slope, a WENO reconstruction, `dev_field_fem`'s element Jacobians — and that
   is a different bench. The per-layer geometric disagreement is reported
   (`GEOM`) so the size of what is unmeasured is at least on the record: at
   `ratio = 1.35`, `n = 11`, layer 3, `mirrored` differs from `linear` by
   `1.305e-01` of the extent and `geometric` by `5.122e-01`.
4. **The order fit is a least-squares slope over four rungs, and it is reported
   as `PEGGED` if it leaves `[−1.0, 4.0]`** rather than quoted as a result. An
   exponent at a scan bound is a statement that the data is not a power law, not
   a measurement of one.
5. **The `fixed` family measures nothing and is labelled NOT-AN-ORDER.** It is
   reported because the commissioning goal named the ratios as per-cell ratios
   and the deviation should be visible, not because its exponents mean
   anything. Three of its twenty rungs are additionally withheld for mesh
   spread.
6. **No MPI, and the band under test is the one case MPI cannot reach.** An
   out-of-domain ghost at a physical boundary is owned by nobody, so it is the
   same cell at one rank as at sixty-four, and a decomposition sweep would add
   no information. `bench_stretched_ghost_geometry` is the gate that proves that
   partition-invariance; this bench depends on it and does not re-establish it.
7. **A recommendation about FIELD, measured outside FIELD.** The three rules are
   implemented in this bench, not in `crates/field_core`. The `CHECK`
   precondition is what closes that gap for *one* of them — `linear` here is
   bitwise `UniformMesh`'s — but the two alternatives are this bench's
   arithmetic, and landing either in FIELD is a change whose own numbers would
   have to be re-measured against this ladder.

## Result

See `RESULTS.md` (written after the run) and
`examples/VERIFICATION.md`, "Ghost-band continuation rule and boundary-condition
order on a graded axis (`bench_ghost_band_bc_order`)".
