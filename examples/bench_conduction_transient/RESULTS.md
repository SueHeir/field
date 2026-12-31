# `bench_conduction_transient` — measured results

**Run of record: 2026-12-05**, branch `auto/cfd-field-transient-conduction-verification`
rebased onto `origin/main` **`91c4f53`**.

Two hosts, the full sweep on each, **20 gates PASS and 0 FAIL on both**:

| | host | how | wall |
|---|---|---|---|
| `data/` | **`linux-x86_64`** (`x86_64-linux`) | `build` queue, job **6785** | 71 s |
| `data_mac/` | **`macos-arm64-b`** (`aarch64-macos`) | `mac-run --host auto`, exit **0** | 33 s |

Both directories are committed. Every number in this document is read back out of
them, and all of it can be re-asserted without re-running anything:

```bash
python3 examples/bench_conduction_transient/sweep.py --check       # the 20 gates, from data/
python3 examples/bench_conduction_transient/sweep.py --cross-host  # data/ vs data_mac/
```

**What the two hosts agree on, and the one thing they do not.** Over every
numeric field in all 13 records, excluding only the deliberately-unstable
negative-control rows (see `maxprinciple`), the worst relative disagreement
between the two architectures is **2.36e-09**, and that single worst case is an
`L∞` *diagnostic*, not a gate; every **gated** figure agrees to the last digit
printed here. The one genuine difference is the rank-ladder digest:
`e07d11d97d487c99` on `linux-x86_64`, `2edc5cc3492cacd6` on `macos-arm64-b`. That is
the expected FMA-contraction / libm difference, and it is why the
decomposition-invariance claim is stated as **"the same digest at 1, 2, 4 and 8
ranks *on one host*"** rather than "the same digest everywhere". Nothing in the
verdict table depends on which host it ran on.

No number in this document is a timing or a throughput except the wall-clock
column above, which names its host.

---

## Verdicts

| mode | tier | band | measured | verdict |
|---|---|---|---|---|
| `selfcheck` | exact identity | worst residual `< 1e-6` rel. | **5.134e-07** | **PASS** |
| `case-a` spatial order (`t = 0.008`) | analytic solution | `[1.85, 2.15]` | **2.0003**, R² 1.000000 | **PASS** |
| `case-a` fully discrete order | analytic solution | `[1.85, 2.15]` | **2.0008** | **PASS** |
| `case-a` non-contamination | exact bound + measurement | `< 1e-10` both ways | analytic **2.664e-15**, measured **1.319e-15** | **PASS** |
| `case-b` spatial order | analytic solution | `[1.85, 2.15]` | **2.0005**, R² 1.000000 | **PASS** |
| `case-b` fully discrete order | analytic solution | `[1.85, 2.15]` | **2.0004** | **PASS** |
| `case-b` series truncation | rigorous bound | ≥ 100× below the finest L2 | **2.169e+20×** | **PASS** |
| `case-c` uniform spatial order | analytic solution | `[1.85, 2.15]` | **1.9228**, R² 0.999942 | **PASS** |
| `case-c` stretched order | analytic solution | `[1.5, 2.3]`, reported | **1.9682**, R² 0.999986 | **PASS** |
| `time-ladder` uniform | self-convergence | `[0.9, 1.15]` | **1.0293** | **PASS** |
| `time-ladder` stretched | self-convergence | `[0.9, 1.15]` | **1.0275** | **PASS** |
| `maxprinciple` at/inside the limit | exact identity | no violation at `dt/dt_limit ≤ 1` | **0.000e+00** in all 8 configurations | **PASS** |
| `maxprinciple` negative controls | negative control | some `dt > dt_limit` must violate | first violation at **×2.0** in all 4 configurations | **PASS** |
| `enthalpy` uniform | exact identity | `< 1e-12` rel. over 4000 steps | **4.253e-15** (19.2 ε) | **PASS** |
| `enthalpy` stretched | exact identity | `< 1e-12` rel. over 4000 steps | **4.830e-15** (21.8 ε) | **PASS** |
| `amr` `R(P(x)) = x`, uniform | exact identity | `< 1e-14` | **1.110e-16** | **PASS** |
| `amr` `R(P(x)) = x`, stretched | exact identity | `< 1e-14` | **1.665e-16** | **PASS** |
| `amr` cell integral, uniform | exact identity | `< 1e-13` | **1.420e-14** | **PASS** |
| `amr` cell integral, **stretched** | exact identity | `< 1e-13` | **2.293e-14** | **PASS** |
| `ranks` ladder | decomposition invariance | same digest at 1/2/4/8 on one host | all four `e07d11d97d487c99` (linux-x86_64) / `2edc5cc3492cacd6` (macos-arm64-b), **bitwise identical** within each host | **PASS** |

Two quantities are **reported, not gated**: the `case-a` and `case-b`
temporal/spatial error ratios (−0.46 and −0.43). They exist to justify fitting
the spatial order from the time-Richardson field rather than from the raw ladder;
see `case-a` below.

Total wall clock on `linux-x86_64`: **~71 s** (`case-c` 44.0 s, `case-a` 10.4 s,
`case-b` 3.4 s, `time-ladder` 2.1 s, `maxprinciple` 0.9 s, `amr` 0.8 s,
`enthalpy` 0.4 s, `selfcheck` 0.004 s, rank ladder ~0.4 s total).

---

## `selfcheck` — the analytic forms against the PDE

Worst relative PDE residual by case, `h = 3e-3`, 4th-order central differences:

| case | worst relative residual |
|---|---|
| (a) semi-infinite `erfc` | **5.13e-07** (at `x = 0.05`, `t = 0.002` — the closest sample to the surface singularity, as expected) |
| (b) finite-slab series | **7.60e-08** |
| (c) 3-D product mode | **8.72e-11** |

Boundary and initial conditions, all exact to the printed precision: (a) surface
`= 1.0`, far field `= 0.0`, `t→0⁺ = 0.0`; (b) both walls `= 0.0`; (c)
`max |T|` on any of the six faces `= 0.0`. `erf(z) + erfc(z) − 1` over 600
samples spanning the branch point: **exactly 0.0**.

That the residual is largest for (a) and smallest for (c) is the expected
ordering: the `erfc` solution has the steepest higher derivatives near the
surface, so the finite-difference reference is weakest there; the single
separable mode has the mildest, so the residual there is down at the stencil's
round-off floor.

This mode is what stands in for the page citation the goal asked for and could
not be obtained — see "Provenance of the analytic solutions" in the README, which
states plainly what was and was not verified.

## `case-a` — semi-infinite slab, `erfc`

Ladder `nx = 128, 256, 512, 1024` (`σ = dt α / h² = 0.1667`), three sample times.
**Spatial** L2 (time-Richardson field, so the `O(dt)` term is removed):

| `t` | `nx=128` | `256` | `512` | `1024` | pairwise orders | fit | R² |
|---|---|---|---|---|---|---|---|
| 0.002 | 3.1567e-04 | 7.8773e-05 | 1.9684e-05 | 4.9205e-06 | 2.003, 2.001, 2.000 | **2.0011** | 1.000000 |
| 0.004 | 1.8747e-04 | 4.6824e-05 | 1.1703e-05 | 2.9257e-06 | 2.001, 2.000, 2.000 | **2.0006** | 1.000000 |
| 0.008 | 1.1140e-04 | 2.7838e-05 | 6.9586e-06 | 1.7396e-06 | 2.001, 2.000, 2.000 | **2.0003** | 1.000000 |

The gate is taken at the **latest** sample time, `t = 0.008`, because that is the
time at which the far boundary has had longest to contaminate the comparison. The
two earlier times are recorded as `gated: false` and are there to show the order
is not an artefact of one time level.

**Non-contamination, checked not assumed.** At `t = 0.008`, `√(αt) = 0.0894`, so
`L/√(αt) = 11.2`:

- analytic reach at the far face, `erfc(L / 2√(αt))` = **2.664e-15**;
- **measured** departure of the last interior cell from `T_i` = **1.319e-15**.

Both are five orders below the `1e-10` band, and the measured figure is the one
that matters — it is what would actually corrupt the comparison.

**Temporal/spatial error decomposition.** At the stability CFL the measured ratio
`e_t / e_s` is **−0.46**: the temporal error is 46% of the spatial error *in
magnitude and of opposite sign*, so the raw (fully discrete) L2 is about half the
spatial L2. The two orders happen to agree to 4 decimal places here (2.0008 vs.
2.0003) because both terms are `O(h²)` at fixed `σ`, but they are reported
separately rather than conflated — see the `case-c` note below for what happens
when this cancellation is *not* benign.

**`field_transfer::gather` point read-out** at `x = 0.01, 0.05, 0.12` (CIC
applied 3, skipped 0 on every rung), worst `abs_dev` from the analytic point
value over all three probes × three times:

| `nx` | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|
| worst probe deviation | 8.08e-05 | **1.12e-04** | 8.83e-06 | 6.96e-06 |

**This is deliberately not gated, and it is not monotone** — `nx = 256` is worse
than `nx = 128`. That is expected for a CIC gather at a *fixed physical point*:
the interpolation error depends on where the sample point falls inside its cell,
and refining the mesh moves it. Two of the three probes land near a cell centre
at one resolution and near a face at the next. The read-out is here to show that
`field_transfer::gather` is wired up and returns the right field to within the
discretization error, not to measure an order; the order is measured by the L2
ladder above, over all cells, where there is no sample-placement artefact.

`interior_spacing_max_rel_dev = 0.000e+00` on every rung: this bench's geometry
table and FIELD's mesh agree exactly about the mesh being run.

## `case-b` — finite slab, eigenfunction series

Ladder `nx = 64, 128, 256, 512`, `t = 0.02`. Spatial order **2.0005**, R²
0.9999999849, pairwise 2.001, 2.000, 2.000. Fully discrete order **2.0004**.
Temporal/spatial ratio **−0.43**.

**Series truncation.** 8 retained odd harmonics up to `n = 15`; rigorous tail
bound **1.258e-26**, which is **2.169e+20×** below the finest resolved L2
(2.7283e-06). The gate asks for 100×. The reference is nowhere near being the
limiting term.

## `case-c` — 3-D product mode, uniform and stretched

Ladder `n = 16, 24, 32, 48` per axis, `t = 0.02` (decay factor 0.5531),
`dt ≤ 0.1 h³` — the `h³` bound was the active one (`dt_bound = "h3"`) on **every
rung of both variants**, so the temporal error is `O(h³)` and what is fitted is
the spatial order.

| variant | `n=16` | `24` | `32` | `48` | pairwise | fit | R² |
|---|---|---|---|---|---|---|---|
| uniform | 3.2870e-04 | 1.5263e-04 | 8.7674e-05 | 3.9767e-05 | 1.892, 1.927, 1.950 | **1.9228** | 0.999942 |
| stretched `y`/`z` | 1.0668e-03 | 4.8340e-04 | 2.7419e-04 | 1.2277e-04 | 1.952, 1.971, 1.982 | **1.9682** | 0.999986 |

Measured cell-width ratio on the stretched axes: **3.82 → 3.98** across the
ladder, converging to the map's `(1+A)/(1−A) = 4.0`.

**What stretching costs the order: essentially nothing, and the stretched ladder
is actually the cleaner of the two.** Both pairwise sequences approach 2 from
below, which is the normal asymptotic signature of a second-order scheme; the
stretched one is *closer* to 2 at every rung. The absolute error is **3.2×
larger** on the stretched mesh at matched nominal `h`, which is the real cost —
the fine cells buy nothing here because the solution has no boundary layer to
resolve, while the coarse cells (1.6× the nominal width) pay the full `h²`
penalty. So stretching does not degrade the *order* of this stencil on a smoothly
stretched mesh; it degrades the *constant*. That is the honest answer the goal
asked for, and it is a measurement, not an argument.

The stretched band is `[1.5, 2.3]` rather than `[1.85, 2.15]`. That is deliberate
and is a weakness, recorded as one: the conservative non-uniform stencil is only
*formally* first-order consistent pointwise, so the wide band was set before the
measurement rather than fitted to it. The measured 1.9682 sits comfortably inside
the narrow band too; the wide one is not load-bearing here.

**The measurement that made this gate trustworthy** (recorded here from the
run that motivated the `dt ≤ β h³` rule; it is *not* reproducible from the
committed JSON, because the committed configuration is the `h³` one). With `dt`
at the stability CFL instead (`dt = 0.5/max D_c`, `dt ∝ h²`), the same uniform
ladder reported a fitted order of **4.53** (L2 of 6.392e-05, 3.670e-06,
5.711e-07, 1.106e-07 at `n = 8, 16, 24, 32`). That number is real and it is not the stencil's order: on a
single separable mode the spatial error (discrete `λ_h < λ`) and forward Euler's
temporal error have opposite signs and cancel systematically, order by order in
`h`. Gating on it would have been gating on a cancellation. The `dt ≤ β h³` rule
exists because of that measurement, and `dt_bound` is recorded per rung so a
reader can see which constraint was active.

## `time-ladder` — temporal order at fixed grid

`n = 16`, `t = 0.02`, reference = the same grid at `dt₀/128` (6656 steps uniform,
26752 stretched).

| variant | pairwise orders | fit | R² |
|---|---|---|---|
| uniform | 1.016, 1.025, 1.048 | **1.0293** | 0.999948 |
| stretched `y`/`z` | 1.012, 1.024, 1.048 | **1.0275** | 0.999940 |

First order, as forward Euler must be. The drift above 1.0 at the coarse end of
the ladder is the `O(dt²)` term, and it shrinks with `dt` as it should (1.048 at
the largest `dt` down to 1.012 at the smallest).

## `maxprinciple` — the discrete maximum principle

`dt_limit = 1 / max_c D_c`, `n = 16`, 400 steps, 2 meshes × 2 initial conditions
× 6 step multipliers = 24 runs. Tolerance `5.684e-12` (64 ε × 400 steps).

| `dt / dt_limit` | result, all 4 configurations |
|---|---|
| 0.999 | overshoot **0.0**, undershoot **0.0** |
| 1.000 | overshoot **0.0**, undershoot **0.0** |
| 1.05 | overshoot **0.0**, undershoot **0.0** |
| 1.25 | overshoot **0.0**, undershoot **0.0** |
| 2.00 | violates, 4/4: overshoot **7.37e+24** (stretched / product mode) to **3.01e+81** (uniform / box) |
| 4.00 | violates, 4/4: overshoot **1.59e+202** (stretched / product mode) to **1.24e+248** (uniform / box) |

**A real finding, and the reason the gate was rewritten mid-run.** The first
version of this mode asserted that `1.05` and `1.25` *must* violate, and it
failed — they do not, in any of the four configurations, with overshoot exactly
`0.000e+00`. That is correct behaviour, not a bug: `dt · max_c D_c ≤ 1` is a
**sufficient** condition for monotonicity (it makes the update a convex
combination), not a sharp one. Past it, the cell attaining `max D_c` acquires a
negative self-weight, which *permits* an overshoot without forcing one for a
given initial state. The gate now asks the weaker, true thing — no violation at
`dt ≤ dt_limit`, and *some* larger multiplier must violate, so the band has
teeth — and reports the first violating multiplier (**2.0** everywhere) as a
measurement. The band was not widened to make something pass; the claim was
corrected to the one the evidence supports.

The box-indicator initial condition, which has a genuine discontinuity, overshoots
*more* than the smooth mode once past the limit on both meshes — 3.01e+81 vs.
3.59e+70 (uniform) and 2.76e+29 vs. 7.37e+24 (stretched), at ×2.0 — which is the
expected ordering and is why both ICs are run. The stretched mesh blows up less
violently than the uniform one at the same *multiple* of its own limit, because
its `dt_limit` is set by the single smallest cell while most cells are coarser,
so fewer cells are actually unstable.

**These are the rows that differ between the two hosts**, by up to 15% relative at
`×2.0`. That is not a portability problem: an unstable forward-Euler run amplifies
round-off by `(1 − dt·D)ⁿ` over 400 steps, so the two architectures' last-bit
differences are magnified to any size at all. What the gate asserts about them is
only *that* they violate, which both hosts agree on, at the same multiplier.

## `enthalpy` — insulated total-enthalpy conservation

All six sides adiabatic, `n = 16`, 4000 steps, non-symmetric smooth bump initial
condition.

| mesh | `dt` | worst relative drift | in units of ε |
|---|---|---|---|
| uniform | 5.858e-04 | **4.253e-15** | 19.2 |
| stretched `y`/`z` | 2.022e-04 | **4.830e-15** | 21.8 |

Round-off, as the flux-form scheme requires — and **the stretched mesh is no
worse than the uniform one** (21.8 ε vs. 19.2 ε), which is the point: the
conservative non-uniform form conserves `Σ V_c T_c` exactly in exact arithmetic
regardless of stretching.

## `amr` — restriction of a transient field

32³ base, 4-level `MeshHierarchy`, the field produced by the case-(c) solve.

`R(P(x)) = x` to **1.110e-16** (uniform) and **1.665e-16** (stretched) — one ulp.

| mesh | level transition | cell-integral relative change | restricted-field L2 vs. analytic |
|---|---|---|---|
| uniform | 32³→16³ | 1.420e-14 | 1.102e-07 |
| uniform | 16³→8³ | 3.501e-15 | 1.086e-07 |
| uniform | 8³→4³ | 9.724e-16 | 1.025e-07 |
| stretched | 32³→16³ | 2.293e-14 | 2.583e-04 |
| stretched | 16³→8³ | 1.944e-16 | 2.474e-04 |
| stretched | 8³→4³ | 2.527e-15 | 1.898e-04 |

On both meshes the restricted field loses essentially no accuracy down three
levels, and on the stretched mesh it *improves* slightly — the signature of a
restriction that computes the true coarse cell average rather than an unweighted
mean of unequal children.

**This gate is a closed finding, and that history is the reason to trust it.**
When this bench was first written, the stretched-mesh cell integral was
*reported but not gated*, because `field_core::MeshHierarchy::restrict` was an
unweighted mean of the eight children (`acc / count`) and therefore could not
preserve `Σ V_c T_c` across children of unequal volume. This bench measured that
at **4.3e-03 → 6.4e-02** relative, growing as the mesh coarsened, against
1.4e-14 on the uniform mesh, and raised it as a finding rather than patching the
substrate. `origin/main` **`629ab09`** — *"field: make stretched-mesh ghost
geometry partition-invariant, and the multigrid restriction actually
volume-weighted"*, another agent's change — fixed it. The same measurement now
reads **2.293e-14**, and the restricted-field L2 on the stretched mesh improved
by ~50× (1.30e-02 → 1.90e-04 at the coarsest level).

The check has therefore been **promoted from a reported NOTE to a live gate**, at
the same `1e-13` band the uniform mesh already used. A regression in that
operator now turns this bench red instead of quietly changing a printed number.
That is a gate being strengthened, not widened.

## `ranks` — decomposition invariance

`n = 25` per axis (odd deliberately, see below), stretched `y`/`z`, 300 steps,
`t_end = 6.18e-03`, `HaloTopology::FaceOnly`, `ng = 1`, one
`halo_exchange_forward_all` per step.

| ranks | `decomp` | ghost-spacing max rel. dev. | total enthalpy | L2 vs. analytic | digest (linux-x86_64) |
|---:|---|---|---|---|---|
| 1 | `[1,1,1]` | 1.3663e-14 | 2.148911843173836e-01 | 2.45636e-04 | `e07d11d97d487c99` |
| 2 | `[2,1,1]` | 1.3663e-14 | 2.148911843173854e-01 | 2.45636e-04 | `e07d11d97d487c99` |
| 4 | `[2,2,1]` | 1.3663e-14 | 2.148911843173836e-01 | 2.45636e-04 | `e07d11d97d487c99` |
| 8 | `[2,2,2]` | 1.3663e-14 | 2.148911843173837e-01 | 2.45636e-04 | `e07d11d97d487c99` |

**Bitwise identical across 1, 2, 4 and 8 ranks** — stated plainly: the gathered
global field is byte-for-byte the same, not merely close. The same holds on
`macos-arm64-b`, at its own digest `2edc5cc3492cacd6`.

Note that the *digest* is bitwise identical while the reported `total_enthalpy`
differs in its last two digits between rank counts. That is not a contradiction:
the digest is of the gathered field, which is identical; `total_enthalpy` is a
reduction *over* that identical field, and an MPI sum reassociates with the
decomposition. The invariant being claimed is the field, and it is the field that
is digested.

That the field invariance is bitwise is expected by construction rather than
lucky: every spacing the stencil uses is a function of the cell's *global* index
(`Geom`), the per-cell summation order over axes is fixed, and the halo exchange
is a bit copy, so nothing in the update reassociates when the decomposition
changes.

**`ghost_spacing_max_rel_dev` is now round-off at every rank count, and it has a
history worth keeping.** Before `629ab09`, at 4 and 8 ranks — where `y` and `z`
are split across the *stretched* axes — `UniformMesh`'s extrapolated ghost widths
differed from the true neighbour widths by **1.19e-02 relative**, about 1.2% of a
cell, while at 1 and 2 ranks (which split only the uniform `x`) the figure was
round-off. A stencil that took its spacings from `StructuredMesh::spacing` in the
ghost band would therefore have produced a *different answer at 4 and 8 ranks
than at 1*, and this rank ladder would have been measuring that discrepancy
rather than the halo exchange. It did not, because `Geom` is indexed globally.
That upstream fix slices the ghost band from the global edge array, and the column
is now 1.3663e-14 uniformly.

The design decision the old discrepancy motivated — taking every stencil spacing
from a *global* index rather than from the mesh's ghost band — is **kept
deliberately**. It is what makes the bitwise rank invariance a property of the
stencil rather than of whichever ghost-filling convention the substrate currently
uses, and this column is what would catch a regression in that convention.

**Why `n` is odd.** At `n = 24` the ladder also passed bitwise, but
`ghost_spacing_max_rel_dev` came out at round-off at *every* rank count even
*before* the fix — which looks like "the mesh's extrapolated ghost geometry agrees
with the global table" and was nothing of the kind. The stretch map satisfies
`g(1 − ξ) = 1 − g(ξ)`, so with an even `n` a two-way split falls exactly on the
symmetry point, where adjacent cell widths are equal and the discrepancy is
identically zero for a reason that has nothing to do with the halo. `n = 25`
moves the split off the symmetry point. Pre-fix, the figure went from 1.31e-14 to
1.19e-02, which is what turned this column from decoration into a measurement.
Post-fix it is round-off again — but now for the right reason, and only the odd
`n` distinguishes the two cases. That is why `n = 25` is kept.

(The ghost-geometry discrepancy is `bench_halo_partition`'s own gate; this bench
measures it incidentally and deliberately does not duplicate that sweep.)

---

## History: what this bench caught, and what happened to it

Both findings this bench originally raised have been **closed upstream by another
agent's change**, `origin/main` `629ab09`, and neither was fixed by this work:

| finding, as first measured here | status |
|---|---|
| `MeshHierarchy::restrict` is an unweighted child mean, so it does not conserve `Σ V_c T_c` on a stretched mesh — measured 4.3e-03 to 6.4e-02 relative | **closed.** Now volume-weighted; measured 2.293e-14, and the check is now a gate |
| `UniformMesh`'s extrapolated ghost widths disagree with the true neighbour widths by 1.19e-02 across a stretched rank boundary | **closed.** Ghost band now sliced from the global edge array; measured 1.3663e-14 at every rank count |

The `FOLLOWUP`s for both are withdrawn. This bench is now independent evidence
that those two fixes work: neither number is produced by the code that was fixed,
and both come from an external transient solve compared against closed-form
solutions — a different kind of witness than the fix's own unit tests.

The rebase onto current `origin/main` (`91c4f53`) changed **nothing** physically.
Every order, the enthalpy drift, the maximum-principle margins, the
non-contamination figures and the rank digest are identical to each digit printed
above; the JSON differs only in the last ulp or two of a few `L∞` diagnostics. A
clean re-verification rather than a new measurement.
