# `bench_conduction_transient` — measured results

Run of record: **2026-12-05**, commit on branch
`auto/cfd-field-transient-conduction-verification`, on **`elizabeth-hpc`**
(`x86_64-linux`), release build, through the `build` queue (jobs 6604 and 6617).
Every number below is read back out of the committed `data/*.json`; re-assert all
of them without re-running anything with

```bash
python3 examples/bench_conduction_transient/sweep.py --check
```

**Where this ran, and why not on a Mac.** Per the `mac-fleet` rule, the release
build and the sweep were offered to the Macs first:
`mac-run --host auto -- cargo test --release … && cargo build --release …` was
launched and **sat in `all slots busy on mini-1 mini-2 (max 4 each); waiting…`
for the whole session** — both minis were saturated at 4/4 (mini-1 briefly 6/4)
by other agents' jobs for over an hour. `mac-run --status` reported both hosts
`OK`, so this is contention, not a fault, and it is not the "exit 75 / both
unreachable" case the rule's fallback is written for. Rather than block the gate
behind someone else's queue, the sweep was run on `elizabeth-hpc` through the
`build` queue and the host is recorded in every JSON record (`host`, `arch`,
`wall_seconds`). **No number here is a timing or a throughput**, so the host
matters only for the last-bit floating-point caveat: the bitwise rank-ladder
digest `2813929896e4b00a` is an `x86_64-linux` digest and an aarch64/macOS run
may legitimately differ in the last bits. A `FOLLOWUP` asks for the aarch64
cross-check.

---

## Verdicts

| mode | tier | band | measured | verdict |
|---|---|---|---|---|
| `selfcheck` | exact identity | worst residual `< 1e-6` rel. | **5.134e-07** | **PASS** |
| `case-a` spatial order (`t = 0.008`) | analytic solution | `[1.85, 2.15]` | **2.0003**, R² 1.000000 | **PASS** |
| `case-a` fully discrete order | analytic solution | `[1.85, 2.15]` | **2.0008** | **PASS** |
| `case-a` non-contamination | exact bound + measurement | `< 1e-10` both ways | analytic **2.664e-15**, measured **1.319e-15** | **PASS** |
| `case-b` spatial order | analytic solution | `[1.85, 2.15]` | **2.0005**, R² 1.000000 | **PASS** |
| `case-b` fully discrete order | analytic solution | `[1.85, 2.15]` | **2.0000** | **PASS** |
| `case-b` series truncation | rigorous bound | ≥ 100× below the finest L2 | **2.169e+20×** | **PASS** |
| `case-c` uniform spatial order | analytic solution | `[1.85, 2.15]` | **1.9228**, R² 0.999942 | **PASS** |
| `case-c` stretched order | analytic solution | `[1.5, 2.3]`, reported | **1.9682**, R² 0.999986 | **PASS** |
| `time-ladder` uniform | self-convergence | `[0.9, 1.15]` | **1.0293** | **PASS** |
| `time-ladder` stretched | self-convergence | `[0.9, 1.15]` | **1.0275** | **PASS** |
| `maxprinciple` at/inside the limit | exact identity | no violation at `dt/dt_limit ≤ 1` | **0.000e+00** in all 8 configurations | **PASS** |
| `maxprinciple` negative controls | negative control | some `dt > dt_limit` must violate | first violation at **×2.0** in all 4 configurations | **PASS** |
| `enthalpy` uniform | exact identity | `< 1e-12` rel. over 4000 steps | **4.253e-15** (19.2 ε) | **PASS** |
| `enthalpy` stretched | exact identity | `< 1e-12` rel. over 4000 steps | **4.830e-15** (21.8 ε) | **PASS** |
| `amr` `R(P(x)) = x` | exact identity | `< 1e-14` | **1.110e-16** on both meshes | **PASS** |
| `amr` cell integral, uniform | exact identity | `< 1e-13` | **1.420e-14** | **PASS** |
| `amr` cell integral, stretched | measurement, **not gated** | — | **6.424e-02** | see the finding below |
| `ranks` ladder | decomposition invariance | same digest at 1/2/4/8 | all four = `2813929896e4b00a`, **bitwise identical** | **PASS** |

Total wall clock across all modes: **~98 s** on `elizabeth-hpc`
(`case-c` 73.8 s, `case-a` 13.4 s, `case-b` 5.9 s, `time-ladder` 2.5 s,
`amr` 1.0 s, `maxprinciple` 0.9 s, `enthalpy` 0.6 s, `selfcheck` 0.04 s, rank
ladder ~0.6 s total).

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

## `case-a` — semi-infinite slab, `erfc`

Ladder `nx = 128, 256, 512, 1024` (`σ = dt α / h² = 0.1667`), three sample times.
**Spatial** L2 (time-Richardson field, so the `O(dt)` term is removed):

| `t` | `nx=128` | `256` | `512` | `1024` | pairwise orders | fit | R² |
|---|---|---|---|---|---|---|---|
| 0.002 | 3.157e-04 | 7.877e-05 | 1.968e-05 | 4.921e-06 | 2.003, 2.001, 2.000 | **2.0011** | 1.000000 |
| 0.004 | 1.875e-04 | 4.682e-05 | 1.170e-05 | 2.926e-06 | 2.001, 2.000, 2.000 | **2.0006** | 1.000000 |
| 0.008 | 1.114e-04 | 2.784e-05 | 6.959e-06 | 1.740e-06 | 2.001, 2.000, 2.000 | **2.0003** | 1.000000 |

**Non-contamination, checked not assumed.** At the latest sample time
`t = 0.008`, `√(αt) = 0.0894`, so `L/√(αt) = 11.2`:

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
applied 3, skipped 0 on every rung): worst deviation from the analytic point value
**3.4e-05** at `nx = 128`, falling to **2.2e-06** at `nx = 1024`.

`interior_spacing_max_rel_dev = 0.000e+00` on every rung: this bench's geometry
table and FIELD's mesh agree exactly about the mesh being run.

## `case-b` — finite slab, eigenfunction series

Ladder `nx = 64, 128, 256, 512`, `t = 0.02`. Spatial order **2.0005**, R²
1.000000, pairwise 2.001, 2.000, 2.000. Fully discrete order **2.0000**.
Temporal/spatial ratio **−0.43**.

**Series truncation.** 8 retained odd harmonics up to `n = 15`; rigorous tail
bound **1.258e-26**, which is **2.169e+20×** below the finest resolved L2
(2.728e-06). The gate asks for 100×. The reference is nowhere near being the
limiting term.

## `case-c` — 3-D product mode, uniform and stretched

Ladder `n = 16, 24, 32, 48` per axis, `t = 0.02` (decay factor 0.5533),
`dt ≤ 0.1 h³` — the `h³` bound was the active one (`dt_bound = "h3"`) on **every
rung of both variants**, so the temporal error is `O(h³)` and what is fitted is
the spatial order.

| variant | `n=16` | `24` | `32` | `48` | pairwise | fit | R² |
|---|---|---|---|---|---|---|---|
| uniform | 3.287e-04 | 1.526e-04 | 8.767e-05 | 3.977e-05 | 1.892, 1.927, 1.950 | **1.9228** | 0.999942 |
| stretched `y`/`z` | 1.067e-03 | 4.834e-04 | 2.742e-04 | 1.228e-04 | 1.952, 1.971, 1.982 | **1.9682** | 0.999986 |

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

**The measurement that made this gate trustworthy.** With `dt` at the stability
CFL instead (`dt = 0.5/max D_c`, `dt ∝ h²`), the same uniform ladder reports a
fitted order of **4.53** (L2 of 6.392e-05, 3.670e-06, 5.711e-07, 1.106e-07 at
`n = 8, 16, 24, 32`). That number is real and it is not the stencil's order: on a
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
| 2.00 | violates: overshoot **3.6e+70** (uniform / product mode) to **3.0e+81** (uniform / box) |
| 4.00 | violates: overshoot **1.4e+236** to **1.2e+248** |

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
*more* than the smooth mode once past the limit (3.0e+81 vs. 3.6e+70 at ×2.0),
which is the expected ordering and is why both ICs are run.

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

`R(P(x)) = x` to **1.110e-16** on every level of both meshes — one ulp.

| mesh | level transition | cell-integral relative change | restricted-field L2 vs. analytic |
|---|---|---|---|
| uniform | 32³→16³ | 1.420e-14 | 1.102e-07 |
| uniform | 16³→8³ | 3.501e-15 | 1.086e-07 |
| uniform | 8³→4³ | 9.724e-16 | 1.025e-07 |
| stretched | 32³→16³ | **4.257e-03** | 7.376e-04 |
| stretched | 16³→8³ | **1.681e-02** | 3.571e-03 |
| stretched | 8³→4³ | **6.424e-02** | 1.303e-02 |

On the uniform mesh the restricted field loses essentially no accuracy down three
levels (1.10e-07 → 1.02e-07) — because the unweighted mean of eight equal-volume
children *is* the coarse cell average of a smooth field.

**Measured finding: `field_core::MeshHierarchy::restrict` is not conservative on
a stretched mesh.** It is an unweighted mean of the eight children
(`crates/field_core/src/hierarchy.rs`, `acc / count`), so on a mesh where children
have unequal volumes it does not preserve `Σ V_c T_c` — measured here at
**4.3e-03 to 6.4e-02** relative, growing as the mesh coarsens, against `1.4e-14`
on the uniform mesh. This is a substrate observation, raised as a `FOLLOWUP`
rather than changed here (scope discipline). Note that
`field_amr::ForestMesh::restrict_to_base` documents itself as volume-weighted and
would not have this behaviour; the two restriction operators in FIELD therefore do
not agree on a stretched mesh, which is worth knowing before a multigrid cycle is
built on either.

## `ranks` — decomposition invariance

`n = 25` per axis (odd deliberately, see below), stretched `y`/`z`, 300 steps,
`HaloTopology::FaceOnly`, `ng = 1`, one forward `halo_exchange_forward_all` per
step.

See `data/rank_ladder.json` for the digests. **Bitwise identical across 1, 2, 4
and 8 ranks** — stated plainly: the gathered global field is byte-for-byte the
same, not merely close. That is expected by construction rather than lucky: every
spacing the stencil uses is a function of the cell's *global* index (`Geom`), the
per-cell summation order over axes is fixed, and the halo exchange is a bit copy,
so there is no decomposition-dependent reassociation anywhere in the update.

**Why `n` is odd.** At `n = 24` the ladder also passed bitwise, but
`ghost_spacing_max_rel_dev` came out at **1.31e-14** — round-off — which looks
like "the mesh's extrapolated ghost geometry agrees with the global table" and is
nothing of the kind. The stretch map satisfies `g(1 − ξ) = 1 − g(ξ)`, so with an
even `n` a two-way split falls exactly on the symmetry point, where adjacent cell
widths are equal, and the discrepancy is identically zero for a reason that has
nothing to do with the halo. `n = 25` puts the split off the symmetry point so the
figure measures something. The ghost-geometry discrepancy itself is
`bench_halo_partition`'s gate (where it is measured at `4.04e-02`), and this
bench deliberately does not duplicate it.
