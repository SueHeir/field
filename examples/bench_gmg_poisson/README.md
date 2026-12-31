# `bench_gmg_poisson` — `field_gmg` driven as a conduction / Darcy solver

**What it is.** The verification gate for [`crates/field_gmg`](../../crates/field_gmg/):
a uniform Cartesian cell-centred grid with staggered face fields, and a symmetric
3-level geometric-multigrid-preconditioned conjugate-gradient (GMG-PCG) solve of
`-lap(phi) = f` and of the variable-coefficient / implicit-step operator
`sigma phi - div(beta grad phi) = f` (`GmgPcgSolver::with_coefficients`: a
positive coefficient per face, a non-negative diagonal per cell). This example is
a separate crate that uses only `field_gmg`'s public API, the way a non-CFD
consumer would: it solves **steady heat conduction** with constant and with
spatially varying `k(x)`, **series conduction through layers** with a `1e3`
conductivity contrast, an **implicit conduction step** (`sigma = rho c_p / dt`),
and **Darcy pore pressure**; it lifts its own non-homogeneous Dirichlet and
Neumann data into the right-hand side and reconstructs a Darcy face flux.

**Evidence tier.** Verification: method of manufactured solutions (MMS), exact
polynomial reproduction, discrete conservation identities and algebraic
symmetry. There is no physical experiment here, because `field_gmg` owns no
physics.

## Why this crate is in FIELD, and what is not

An earlier version of this branch added `field_incomp`, which put an
incompressible Navier-Stokes momentum step, WALE/Smagorinsky LES, direct-forcing
IBM and flow boundary conditions into FIELD. Review rejected it: that is CFD
physics, and FIELD owns none. Those modules are **removed** from this branch
(they remain in its history at `17468c5` for the port to `dev_field_efvm`).

What stayed is mesh-substrate machinery that two different tiers need unchanged:

| piece | material-response consumer (conduction / Darcy) | CFD consumer (a future projection solver in `dev_field_efvm`) |
|---|---|---|
| `MacGrid`, `ScalarField` | temperature, pore pressure on cell centres | pressure on cell centres |
| `FaceField` + `compute_divergence` | heat flux, Darcy flux `q = -K grad p`, `div q = s` | staggered velocity, `div u` |
| `GmgPcgSolver::new` | steady conduction / Darcy with constant `k`, `K` | pressure-projection Poisson solve |
| `GmgPcgSolver::with_coefficients`, `set_coefficients` | `k(x)` / `K(x)/mu` with jumps (harmonic face mean), implicit step `rho c_p/dt + K`, re-frozen per Picard iteration | variable-density projection `div((1/rho) grad p)`, implicit viscous step |
| `PoissonBc`, `add_dirichlet_lift`, `add_neumann_lift` | fixed-temperature / fixed-pressure faces, prescribed heat or mass inflow | outflow `p = 0`, wall `dp/dn = 0` |

**The named second consumer** is a downstream material-response tier. Its
cell-centred finite-volume conduction step solves `(rho c_p V / dt + K) T = b`,
where `K` is assembled from distance-weighted harmonic face conductances and a
Dirichlet wall adds a half-cell conductance to the diagonal; on a uniform box
that is `sigma phi - div(beta grad phi)` with `sigma = rho c_p / dt` and
`beta` the face conductance, which is what the `varmms` and `layered` cases
below exercise. Today it solves that system with Jacobi-preconditioned CG; this
crate is the multigrid-preconditioned replacement on Cartesian reference meshes
(the local mesh reference solutions that a peridynamic model must converge to).
An out-of-tree cross-check against that consumer's own frozen operator (same
mesh, layered and laterally varying `k`, three time steps) was run for this
change. The repository is private, so its code and numbers are not committed
here. The variable-coefficient operator was added on this branch for that consumer:
with constant `k` only, the crate could not represent a layered or charring
material at all.

**Downstream build gate.** [`downstream_gates.sh`](downstream_gates.sh) stages
`dev_field_efvm` next to a FIELD tree, redirects every `field_*` git dependency
onto it with a `[patch]` table (checked with `cargo tree -i field_core`), and
runs FIELD's tests, `dev_field_efvm`'s release build and its full test suite. It
was run for the base and for this branch; see
[`gates/SUMMARY.md`](gates/SUMMARY.md). The results are identical. The logs of
those runs hold cargo's output. The script now writes a short `gate.log` to commit;
its full logs stay out of git.

## Cases and bands

All bands were fixed from the method before the first run; none was fitted.

| case | what | band |
|---|---|---|
| `mms` | `phi = sin(a x + 0.5) cos(b y + 0.2) exp(c z) + linear`, unit cube, `n = 8, 16, 32, 64, 128` (up to 2.1 M cells), four boundary-type sets: all Dirichlet; Dirichlet x / Neumann y,z; all Neumann (singular); periodic x / Dirichlet y / Neumann z. All boundary data non-homogeneous, lifted by the consumer. | every successive L2 order in `[1.9, 2.1]` (design order 2); every solve converged to relative residual `<= 1e-12` |
| `mms2d` | the mixed set on a 2-D grid (`nz = 1`), `n = 16 .. 512` | same |
| `linear` | a linear field on two anisotropic boxes (`32x16x8` on `2 x 1 x 0.25`; `64^3` on `1 x 3 x 0.5`), Dirichlet on three faces, Neumann on three: the stencil and both lifts are exact for it | relative max error `<= 1e-10` (rtol `1e-14` x conditioning allowance `1e4`) |
| `darcy` | `-K lap p = s`, `K = 1e-3`, Gaussian injection source, prescribed inflow flux on `x_min`, `p = 0` on `x_max`, impermeable walls, `64^3` on `2 x 1 x 1`. Consumer rebuilds `q = -K grad p` into a `FaceField`. | per-cell `max|div q - s| / max|s| <= 1e-9`; global `|out - in - injected| / (in + injected) <= 1e-10` |
| `symmetry` | `<x, M^-1 y>` vs `<y, M^-1 x>` and `<x, L y>` vs `<y, L x>` on five grids: 2-D Neumann, 3-D mixed, 3-D periodic, odd periodic (damped-Jacobi path), and `64x64x32` (Rayon level 0) | both `<= 1e-12` relative, `<x, M^-1 x> > 0` |
| `falsify` | the Dirichlet ladder with the lift weight deliberately wrong (`1/h^2` instead of `2/h^2`) | must **fail** the MMS order band; the gate passes only if it does |
| threshold | on every run, the per-level Rayon flag | level parallel iff `cells >= 65_536` and `nz > 1` |
| `varmms` | `sigma phi - div(k grad phi) = f`, smooth `k = exp(0.6 sin(2x+0.3) + 0.3 cos 3y + 0.4 z)` (contrast ~7) evaluated at face centres, same `phi`. Ladder `mixed_k`: mixed D/N with all data non-homogeneous, `sigma = 0`. Ladder `neumann_sigma`: all-Neumann with `sigma = 50 (1 + 0.5 sin(pi x) cos(pi y))`, which the solver must report as non-singular. `n = 8 .. 128`. The consumer passes `beta_face * g` to both lifts. | each order in `[1.9, 2.1]`; converged to `<= 1e-12` |
| `layered` | three equal layers, `k = 0.05 / 50 / 0.5 W/m/K` (contrast `1e3`), `T = 1500 K / 300 K` on the two faces normal to the layers, adiabatic sides; interfaces on cell faces, face `k` = harmonic mean of the two cells. Layers normal to x (`48x8x8`, `96x32x32`) and to z (`16x16x96`). Exact solution: piecewise linear, flux `q = dT / sum(L_i/k_i)`, which the harmonic two-point stencil reproduces exactly. | max `|T - T_exact| / dT <= 1e-10` (rtol `1e-14` x conditioning `1e4`); every interior face flux within `1e-9` of `q` |
| `layered_falsify` | the `48x8x8` layered case with an **arithmetic** face mean, which is wrong at a jump | must **fail** the layered temperature band |
| `varsym` | `<x, M^-1 y>` vs `<y, M^-1 x>` and `<x, L y>` vs `<y, L x>` with white-noise face `beta = 10^U(-3,3)` (contrast `1e6`), with and without random `sigma in [0, 10]`, on six grids (2-D, 3-D, periodic, odd periodic, Rayon level 0); then a PCG solve | both `<= 1e-12`, `<x, M^-1 x> > 0`, solve converges (iterations reported, not gated) |

PCG iteration counts are recorded and plotted but **not gated** (see weaknesses).

The variable-coefficient bands follow the same derivations as the
constant-coefficient ones above. Unlike those, they were written after a first
exploratory run of the new cases on `macos-arm64-a`. No band was moved after it.

## Result: PASS

`python3 examples/bench_gmg_poisson/sweep.py`, every check green, on
`linux-x86_64` (x86_64 Linux, `qsub`), `macos-arm64-a` (Apple M6, `mac-run`); numbers
below are from `results/` (`x86_64.json`, `arm64.json`). Re-run 2026-12-09 at
the landing commit (branch `auto/cfd-field-gmg-poisson-substrate`) on
`linux-x86_64` and `macos-arm64-b`: every `RESULT` value bitwise identical to the
earlier run on both architectures except `secs=` (wall time, not gated; the Mac
was shared with other jobs, so its times are slower and say nothing). The two architectures
give identical PCG iteration counts, symmetry residuals and orders; only
roundoff-level quantities differ (Darcy imbalances by up to 13% of a `1e-14`
number, L2 errors by `<= 1.2e-7` relative), as expected from FMA contraction.

| case | measured |
|---|---|
| MMS L2 orders, all Dirichlet | 1.983, 1.993, 1.997, 1.999 |
| MMS L2 orders, mixed | 2.005, 2.001, 2.000, 2.000 |
| MMS L2 orders, all Neumann (singular) | 2.001, 2.000, 2.000, 2.000 |
| MMS L2 orders, periodic x | 2.038, 2.009, 2.002, 2.001 |
| MMS L2 orders, 2-D mixed | 2.001, 2.000, 2.000, 2.000, 2.000 |
| linear field, relative max error | `5.3e-15` (`32x16x8`), `1.8e-13` (`64^3`) |
| Darcy per-cell / global mass imbalance | `2.7e-12` / `4.3e-14` |
| preconditioner symmetry (worst of five grids) | `3.5e-14` |
| operator symmetry (worst of five grids) | `8.6e-15` |
| falsification (wrong lift) orders | `-0.004, -0.001, -0.000` — rejected, as required |
| PCG iterations, 3-D, `n = 8 → 128` | 8 → 15 (Dirichlet), 8 → 21 (mixed), 8 → 23 (Neumann), 9 → 21 (periodic) |
| PCG iterations, 2-D, `n = 16 → 512` | 8 → 55 |
| variable `k(x)` MMS orders, `mixed_k` | 2.002, 2.001, 2.000, 2.000 |
| variable `k(x)` MMS orders, `neumann_sigma` (non-singular via `sigma`) | 1.994, 1.998, 2.000, 2.000 |
| layered series conduction, contrast `1e3`: rel. temperature / flux error | `4.2e-14 / 5.1e-12` (`48x8x8`), `5.8e-14 / 1.7e-11` (z, `16x16x96`), `1.7e-13 / 1.4e-11` (`96x32x32`) |
| layered with an arithmetic face mean (falsification) | rel. temperature error `2.8e-2`, rejected as required |
| rough-coefficient symmetry, worst of six grids: `M^-1` / `L` | `4.4e-14` / `9.5e-15`; PCG converges in 123 – 290 iterations |
| PCG iterations, variable `k`, `n = 8 → 128` | 9 → 24 (`mixed_k`), 8 → 24 (`neumann_sigma`); layered 15 – 46 |
| constant-coefficient rows before vs after adding variable coefficients | bitwise identical on both hosts (all 38 `RESULT` rows except wall time) |

![convergence and iterations](plots/gmg_poisson.svg)

## Where this check is weak

- **Fixed 3-level hierarchy, so not mesh-independent.** The coarsest level grows
  with `n` (`16^3` at `n = 64`, `32^3` at `n = 128`) and is solved by a fixed 16
  symmetric Gauss-Seidel sweep pairs, so PCG iterations climb with refinement:
  8 → 23 in 3-D and 8 → 55 in 2-D (where each level only coarsens 4x). This is a
  property of the design the goal asked for, measured and plotted here, not
  gated. A consumer solving `n >> 128` per axis should raise `max_levels`.
- **2-D never uses Rayon.** `level_is_parallel` requires `nz > 1`, so a 2-D
  problem runs serially at every size (the `mms2d` row at 262 k cells shows `000`).
- **Uniform spacing only.** One `dx, dy, dz`; a stretched or graded mesh is
  outside this crate.
- **Coefficient-blind coarsening.** A coarse face's `beta` is the arithmetic mean
  of the fine faces that lie on it. That is cheap and keeps every level
  symmetric, but it does not see the coefficient structure. For smooth `k` and
  for layered `1e3` jumps PCG needs 9 – 46 iterations; white-noise `1e6`-contrast
  coefficients need 123 – 290. A consumer with rough, very high-contrast media
  (fibre-scale conductivity maps) would want operator-dependent (Galerkin)
  coarsening or AMG. Iteration counts are reported, not gated.
- **Face values are the consumer's job.** The crate takes `beta` per face and
  does not average cell properties itself. The `layered_falsify` case shows why
  the consumer must choose harmonic means at jumps.
- **MMS is smooth.** The manufactured fields are `C^inf`. Coefficient jumps are
  covered only by the 1-D-structured `layered` case and the `varsym` algebra, not
  by a convergence ladder. No case has a corner singularity or a source
  concentrated below the grid scale.
- **Single node.** No MPI decomposition; the Rayon slab parallelism only.
- **No timing claim.** The `secs=` field in `RESULT` lines is recorded for
  context only; nothing about speed is gated or claimed.
