# `bench_gmg_poisson` — `field_gmg` driven as a conduction / Darcy solver

**What it is.** The verification gate for [`crates/field_gmg`](../../crates/field_gmg/):
a uniform Cartesian cell-centred grid with staggered face fields, and a symmetric
3-level geometric-multigrid-preconditioned conjugate-gradient (GMG-PCG) solve of
`-lap(phi) = f`. This example is a separate crate that uses only `field_gmg`'s
public API, the way a non-CFD consumer would: it solves **steady heat conduction**
and **Darcy pore pressure**, lifts its own non-homogeneous Dirichlet and Neumann
boundary data into the right-hand side, and reconstructs a Darcy face flux.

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

| piece | CFD consumer (future `dev_field_efvm` projection solver) | non-CFD consumer (conduction / porous flow, demonstrated here) |
|---|---|---|
| `MacGrid`, `ScalarField` | pressure on cell centres | temperature, pore pressure on cell centres |
| `FaceField` + `compute_divergence` | staggered velocity, `div u` | Darcy flux `q = -K grad p`, heat flux, `div q = s` |
| `GmgPcgSolver` | pressure-projection Poisson solve | steady conduction `-k lap T = q'''`, Darcy `-K lap p = s` |
| `PoissonBc`, `add_dirichlet_lift`, `add_neumann_lift` | outflow `p = 0`, wall `dp/dn = 0` | fixed-temperature / fixed-pressure faces, prescribed heat or mass inflow |

The second consumer the FIELD rule asks for is the conduction / Darcy
material-response tier (the same consumer `bench_conduction_transient` names);
this example *is* that consumer, outside the crate, gated.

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

PCG iteration counts are recorded and plotted but **not gated** (see weaknesses).

## Result: PASS

`python3 examples/bench_gmg_poisson/sweep.py`, every check green, on
`elizabeth-hpc` (x86_64 Linux, `qsub`), `mini-1` (Apple M6, `mac-run`); numbers
below are from `results/` (`x86_64.json`, `arm64.json`). The two architectures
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
- **Uniform spacing and constant coefficient only.** `-lap` with one `dx, dy, dz`;
  a conduction problem with variable `k(x)` or a stretched mesh is outside this
  crate. Variable coefficients would be the natural next generic addition.
- **MMS is smooth.** The manufactured fields are `C^inf`; no case has a coefficient
  jump, a corner singularity or a source concentrated below the grid scale.
- **Single node.** No MPI decomposition; the Rayon slab parallelism only.
- **No timing claim.** The `secs=` field in `RESULT` lines is recorded for
  context only; nothing about speed is gated or claimed.
