# bench_amr_conservation — does FIELD's coarse/fine AMR interface conserve?

**Result: PASS.** Twelve cases (four mesh legs × a three-rung resolution
ladder), fourteen gates, all passing on `field_amr` as of this branch. The same
twelve cases against the **pre-fix** `field_amr` are committed alongside in
`out_prefix/` and show the defect this benchmark was written to catch: the
`ref_boundary` leg gained **1.2e-2 / 5.2e-3 / 2.6e-3** of total energy at
n = 16 / 32 / 64, with **the whole of it carried through the slip walls**.

Evidence tier: **exact identity** (a closed box conserves mass and energy to
round-off in any conservative discretisation — no external reference needed, and
no convergence argument), with an **unrefined-forest control** and a second
`UniformMesh` control at the same finest resolution.

---

## 1. Why this benchmark exists

`field_amr`'s module docs claimed conservation **by construction**: rather than a
separate reflux pass, `ForestMesh::for_each_face` emits one face per *fine*
sub-interface everywhere, so the solver's two-sided scatter sums the fine-face
fluxes into the coarse owner automatically. The crate's only conservation test
ran **5 steps of a 1.1× pressure pulse** and checked **mass**.

The fleet's `dev_field_efvm` Sedov benchmark measured something else. Reading
`dev_field_efvm/examples/bench_sedov_blast/out/*.json` directly (that example is
owned by a concurrent goal and is not touched here):

| case | mesh | cells | steps | energy drift at t = 0.5 | at t = 1.0 | mass drift at t = 1.0 |
|---|---|---|---|---|---|---|
| `amr_n400` | `ForestMesh`, one level refined | 150,320 | 3,406 | **3.241e-2** | **3.615e-2** | **7.08e-3** |
| `amr_n400_noref` | the *same* `ForestMesh`, empty refine list | 40,000 | 1,701 | −5.46e-14 | −1.40e-13 | 1.32e-13 |
| `ugen_n200` | `UniformMesh` via the generic-mesh path | 40,000 | 1,039 | −5.37e-14 | −1.40e-13 | 1.16e-13 |
| `hllc_n200` | `UniformMesh`, structured path | 40,000 | 1,039 | −5.33e-14 | −1.40e-13 | 1.16e-13 |

(The goal statement quotes 3.2e-2 over 2657 steps; that is the t = 0.5 sample of
`amr_n400`. By t = 1.0 / 3,406 steps it is 3.6e-2. Peak Mach vs the ambient
sound speed in that run is ≈ 320.)

So: eleven orders of magnitude of difference, attributable to turning refinement
on and nothing else. This benchmark is that defect reduced to FIELD's own tree,
with the controls and residuals that **localise** it, so the substrate could be
fixed and the fix gated here rather than downstream.

**And the fix was checked back against that case.** On 2026-12-05 `amr_n400` and
`amr_n400_noref` were re-run against the fixed `field_amr` from a throwaway tree
(that example cloned, never modified; output to a scratch directory, never to its
`out/`). `amr_n400`'s energy drift went **3.615e-2 → 1.359e-12** at t = 1.0 and
its mass drift **7.082e-3 → 1.945e-12**, a factor of 2.7e+10 and 3.6e+9 on the
identical configuration, while `amr_n400_noref` reproduced its committed
`-1.401e-13` exactly. The residual 1.4e-12 is ~9.7× that control rather than
round-off; the likely cause is that bench's **uncompensated** conserved-total
reduction over 150,320 cells, not the mesh, but confirming that means editing an
example this goal may not touch. Full numbers, and the two other riders that go
with them, in `examples/VERIFICATION.md`.

## 2. The configuration

A strong blast in a **closed box with slip walls on all six faces**, driven
across a 2:1 refinement jump.

| | |
|---|---|
| domain | `[-0.6, 0.6] × [-0.6, 0.6] × [-0.15, 0.15]` |
| initial state | `rho = 1`, `v = 0`; `p = 1` inside `r < 0.1`, `p = 1e-6` outside |
| pressure ratio | **1e6** |
| gas | ideal, `gamma = 1.4` |
| refined region | coarse cells with `x² + y² < 0.3²` |
| flux | HLLC, first order (piecewise-constant reconstruction) |
| time integration | forward Euler, `CFL = 0.4` on the finest cell width |
| `t_end` | 0.8 |
| peak Mach (vs ambient `c`) | **412 → 602** across the ladder |
| boundary condition | slip wall: reflect wall-normal momentum, copy the rest, **one write per boundary face into `Face::other`** |

The box is closed, so total mass and total energy are **exactly** conserved by
the continuum problem and by any conservative discretisation of it. Total
momentum changes only by the wall impulse, which the run accumulates and
subtracts.

The slip-wall fill is deliberately the *exact* pattern `dev_field_efvm`'s
`boundary_system` uses, and the only pattern `Face`'s contract permits.

### Four legs, so a failure is localised rather than merely detected

| leg | mesh | coarse/fine faces | refined cells touch a domain boundary |
|---|---|---|---|
| `ref_interior` | `ForestMesh` | yes | **no** (the block is kept off every wall) |
| `ref_boundary` | `ForestMesh` | yes | **yes** — the Sedov configuration (`ncz = 1` there makes *every* refined cell a z-boundary cell) |
| `noref` | `ForestMesh`, empty refine list, at the refined legs' **finest** h | no | — |
| `uniform` | `UniformMesh` at the same finest h | no | — |

`noref` is the control the gate compares the refined legs against; `uniform` is a
second, independent control that shares no code with `ForestMesh`. Both run at
the refined legs' finest cell width, so all four legs resolve the same finest
length scale and take the same number of steps.

### Three-rung ladder

`n` is coarse cells per side in x and y (`n/4` in z); the fine width is `h = L/2n`.

| `n` | `h_fine` | `ref_boundary` leaves | `noref` / `uniform` cells | steps |
|---|---|---|---|---|
| 16 | 3.75e-2 | 4,128 | 11,560 | 158 |
| 32 | 1.875e-2 | 26,120 | 78,408 | 330 |
| 64 | 9.375e-3 | 180,720 | 574,600 | 700 |

### Three residuals that say *which* piece is at fault

1. **`div_resid`** — the discrete divergence identity
   `Δ(Σ_c V_c U_c) + Σ_t Σ_boundary F·A dt = 0`, max over the five conserved
   components (normalised by `mass0`, `mass0·c0`, `energy0`). This holds iff the
   face list **telescopes**: every interior face's flux added to one cell and
   subtracted from exactly one other with the matching area. It is the
   **hanging-face flux emission** check, and it is blind to a wrong *value* of
   the flux.
2. **`wall_mass_leak` / `wall_energy_leak`** — `Σ_t Σ_boundary F·A dt` for mass
   and energy. A slip wall passes exactly zero of both. This is the
   **boundary-ghost** check.
3. **`mass_drift` / `energy_drift`** — the raw closed-box drift, which is the sum
   of the two above, and is the quantity the Sedov benchmark measured.

Plus four static, solve-free mesh audits, so the transfer operators are
exonerated (or implicated) by measurement and not by argument:

| audit | what it means |
|---|---|
| `audit_area_closure` | `max_c |Σ signed face areas|` per axis — is each control volume geometrically closed |
| `audit_telescope` | unit-flux telescoping residual `|Σ_local V_c rhs_c + Σ_boundary A| / Σ_boundary A` |
| `audit_aliased_ghosts` / `audit_aliased_boundary_faces` | ghost cells referenced by boundary faces with **two or more distinct owners**, and the faces attached to them. `Face`'s contract says a boundary face's `other` is *the* ghost on that side, which a BC plugin fills from `owner`; one ghost cannot hold the mirror state of several owners |
| `audit_restrict_integral_rel`, `audit_rpx_max_abs` | `restrict_to_base` conserves the cell integral; `restrict(prolong(x)) == x` |

All reductions are Neumaier-compensated. That is not decoration: a naive sum of
`V_c U_c` over 5.7e5 cells whose values span six orders of magnitude reached
**2.1e-12** at the finest rung — within 5× of the 1e-11 band — and because the
spatial distribution changes during the run, that error does *not* cancel
between `t = 0` and `t_end`. The same applies to the two static audits (see the
`sharpen the two static audits` commit on this branch): compensated, every
reduction sits at ~1e-16 and the gates measure the mesh instead of themselves.

## 3. Gates and bands

Fourteen gates, applied by `sweep.py` to all twelve cases. Bands are set at
**round-off scaled by the number of reductions** — this is an exact identity, so
the only honest band is "round-off", with the loose factor covering the 1e3
timesteps and 6e5 cells of the finest rung.

| # | gate | band | why that number |
|---|---|---|---|
| G0 | every case completed | `timed_out == false` and `t_final >= t_end` | a timed-out case must not silently pass |
| G1 | `energy_drift` | **≤ 1e-11** | exact identity; 1e3 steps × compensated reductions at ~1e-16 |
| G2 | `mass_drift` | **≤ 1e-12** | as G1; mass has no cancellation between components |
| G3 | `mom_resid` | **≤ 1e-11** | momentum minus the accumulated wall impulse |
| G4 | `div_resid` | **≤ 1e-11** | as G1 |
| G5 | `wall_mass_leak` | **≤ 1e-12** | a slip wall passes *exactly* zero mass |
| G6 | `wall_energy_leak` | **≤ 1e-12** | and exactly zero energy |
| G7 | `audit_aliased_ghosts`, `audit_aliased_boundary_faces` | **== 0** | an integer count; any nonzero value makes the BC ill-posed |
| G8 | `audit_area_closure` | **≤ 1e-12** | absolute, on areas of order 1e-3 |
| G9 | `audit_telescope` | **≤ 1e-12** | relative to the boundary area |
| G10 | `audit_restrict_integral_rel` | **≤ 1e-13** | relative |
| G11 | `audit_rpx_max_abs` | **≤ 1e-13** | absolute, on an O(1) probe field |
| G12 | positivity | `min_rho > 0`, `min_p > 0` at every sample | a drift measured on a run that went negative means nothing |
| G13 | refined-leg `energy_drift` / `max(noref, 1e-16)` at the same h | **≤ 10×** | the goal's actual question: *does turning refinement on cost conservation?* A factor of 10 on a round-off quantity is noise; the pre-fix ratio was **8.2e+13** |

The `1e-16` floor in G13's divisor is the round-off scale of a compensated
reduction of O(1) normalised values. Without it a control that conserves
*exactly* — `uniform_n64` already reaches `0.0` for both mass and energy — would
divide by zero and FAIL the gate precisely when the mesh is perfect. Below that
floor a ratio carries no information and G1's absolute `1e-11` band, five orders
of magnitude tighter than anything the ratio could catch, is the binding check.
It changes no committed number: every `noref` control in `out/` sits at 1.5e-16
to 1.7e-16, so every ratio printed below is what it was before the floor existed.
A `NaN` control still fails the gate.

No band was widened to make anything pass. G9 and G11 were originally violated
at n = 64 by their own summation error and probe scaling; the **diagnostics** were
sharpened (see section 6 and the commit named above), not the bands.

## 4. Measured results

Hosts: **three machines, two architectures, two toolchains.**

| committed as | host | arch / target | toolchain | what it is |
|---|---|---|---|---|
| `out/` | macos-arm64-b, Apple M6, 12 cores | `aarch64-apple-darwin` | `rustc 1.100.1` | the gated run; the plot is generated from it |
| — | macos-arm64-a, Apple M6, 12 cores | `aarch64-apple-darwin` | `rustc 1.100.1` | the same ladder, all twelve JSONs **byte-identical** to `out/` with `host` and `wall_seconds` removed |
| `out_x86/` | linux-x86_64, AMD Ryzen 9 9955HX, 32 threads | `x86_64-unknown-linux-gnu` | `rustc 1.96.1` | the same ladder on the **other architecture** |
| `out_prefix/` | macos-arm64-a | `aarch64-apple-darwin` | `rustc 1.100.1` | the pre-fix evidence (the "Before the fix" subsection below) |

`out_x86/` versus `out/`, compared field by field over **every numeric key of
every sample** — not just the gate quantities — ignoring only `host`, `arch` and
`wall_seconds`: **924 numeric fields, worst relative difference 0.0,
bit-identical.** `sweep.py` prints that comparison on every run and does **not**
gate it (see section 6 for why). So every number in this section is reproduced
on three machines, and across both a different CPU architecture and a different
rustc, bitwise.

Wall times are from the host that wrote the JSON. Mac and linux-x86_64 timings
are not comparable with each other.

![AMR conservation ladder](plots/amr_conservation.svg)

### After the fix (`out/`, gated) — ALL 14 GATES PASS

| leg | n | leaves | fine | c/f faces | steps | wall s | `mass_drift` | `energy_drift` | `div_resid` | `wall_E_leak` | aliased ghosts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ref_interior` | 16 | 2,672 | 832 | 672 | 158 | 0.0 | 2.570e-16 | 1.645e-16 | 2.570e-16 | 7.434e-18 | 0 |
| `ref_boundary` | 16 | 4,128 | 2,496 | 512 | 158 | 0.0 | 1.285e-16 | 1.495e-16 | 1.496e-16 | 1.416e-18 | 0 |
| `noref` | 16 | 11,560 | 0 | 0 | 158 | 0.2 | 1.285e-16 | 1.495e-16 | 1.468e-16 | 5.060e-18 | 0 |
| `uniform` | 16 | 11,560 | 0 | 0 | 158 | 0.2 | 1.285e-16 | 1.495e-16 | 1.515e-16 | 2.523e-18 | 0 |
| `ref_interior` | 32 | 20,296 | 9,984 | 3,200 | 327 | 0.6 | 1.285e-16 | 1.687e-16 | 1.674e-16 | 1.331e-18 | 0 |
| `ref_boundary` | 32 | 26,120 | 16,640 | 2,048 | 330 | 0.6 | 1.285e-16 | 1.687e-16 | 1.698e-16 | 1.940e-18 | 0 |
| `noref` | 32 | 78,408 | 0 | 0 | 330 | 1.9 | 1.285e-16 | 1.687e-16 | 1.696e-16 | 9.271e-19 | 0 |
| `uniform` | 32 | 78,408 | 0 | 0 | 330 | 2.7 | 1.285e-16 | **0.0** | 1.285e-16 | 3.290e-19 | 0 |
| `ref_interior` | 64 | 157,984 | 90,944 | 13,664 | 695 | 8.8 | 1.285e-16 | 1.671e-16 | 1.672e-16 | 5.237e-19 | 0 |
| `ref_boundary` | 64 | 180,720 | 116,928 | 8,192 | 700 | 9.4 | 1.285e-16 | 1.671e-16 | 1.669e-16 | 3.498e-19 | 0 |
| `noref` | 64 | 574,600 | 0 | 0 | 700 | 27.2 | 1.285e-16 | 1.671e-16 | 1.670e-16 | 2.086e-19 | 0 |
| `uniform` | 64 | 574,600 | 0 | 0 | 700 | 31.2 | **0.0** | **0.0** | 5.221e-19 | 6.852e-20 | 0 |

Static audits, after the fix: `audit_area_closure ≤ 4.337e-19`,
`audit_telescope ≤ 2.878e-15`, `audit_restrict_integral_rel = 0.0` **exactly**
on all nine forest cases, `audit_rpx_max_abs ≤ 4.441e-16`.

Gate summary as `sweep.py` prints it:

```
PASS  G0 every case completed   [12/12 cases, all reached t=0.8]
PASS  G energy_drift <= 1e-11   [worst 1.687e-16 (ref_interior_n32)]
PASS  G mass_drift <= 1e-12   [worst 2.570e-16 (ref_interior_n16)]
PASS  G mom_resid <= 1e-11   [worst 9.175e-19 (uniform_n32)]
PASS  G div_resid <= 1e-11   [worst 2.570e-16 (ref_interior_n16)]
PASS  G wall_mass_leak <= 1e-12   [worst 4.807e-19 (noref_n16)]
PASS  G wall_energy_leak <= 1e-12   [worst 7.434e-18 (ref_interior_n16)]
PASS  G ghost aliasing == 0   [worst (0, 0)]
PASS  G audit_area_closure <= 1e-12   [worst 4.337e-19 (ref_interior_n16)]
PASS  G audit_telescope <= 1e-12   [worst 2.878e-15 (noref_n64)]
PASS  G audit_restrict_integral_rel <= 1e-13   [worst 0.000e+00 (ref_interior_n16)]
PASS  G audit_rpx_max_abs <= 1e-13   [worst 4.441e-16 (ref_interior_n32)]
PASS  G positivity (rho>0, p>0)   [min rho 4.0062e-02]
PASS  G refined/control energy drift <= 10x   [worst 1.10x (ref_interior_n16)]
```

### Before the fix (`out_prefix/`, recorded, never gated)

Same twelve cases, same binary, same host, with `crates/field_amr/src/lib.rs`
reverted to commit **`73bb9ab5`** (the parent of the fix commit `fdbfbe7`).
Only the `ref_boundary` leg differs; every other case is bit-identical.

| leg | n | leaves | `mass_drift` | `energy_drift` | **`wall_E_leak`** | **`div_resid`** | `restrict_int` | `rpx` | aliased ghosts / faces |
|---|---|---|---|---|---|---|---|---|---|
| `ref_interior` | 16 | 2,672 | 2.570e-16 | 1.645e-16 | 6.846e-18 | 2.569e-16 | 0.0 | 3.331e-16 | 0 / 0 |
| **`ref_boundary`** | **16** | 3,400 | **1.496e-03** | **1.220e-02** | **1.220e-02** | 1.402e-16 | 0.0 | 3.331e-16 | **104 / 416** |
| `noref` | 16 | 11,560 | 1.285e-16 | 1.495e-16 | 4.189e-18 | 1.471e-16 | 0.0 | 2.220e-16 | 0 / 0 |
| `ref_interior` | 32 | 20,296 | 1.285e-16 | 1.687e-16 | 2.070e-18 | 1.669e-16 | 0.0 | 4.441e-16 | 0 / 0 |
| **`ref_boundary`** | **32** | 23,208 | **6.799e-04** | **5.193e-03** | **5.193e-03** | 1.641e-16 | 0.0 | 4.441e-16 | **416 / 1,664** |
| `noref` | 32 | 78,408 | 1.285e-16 | 1.687e-16 | 1.168e-18 | 1.695e-16 | 0.0 | 2.220e-16 | 0 / 0 |
| `ref_interior` | 64 | 157,984 | 1.285e-16 | 1.671e-16 | 7.206e-19 | 1.678e-16 | 0.0 | 4.441e-16 | 0 / 0 |
| **`ref_boundary`** | **64** | 169,352 | **2.828e-04** | **2.588e-03** | **2.588e-03** | 1.395e-16 | 0.0 | 4.441e-16 | **1,624 / 6,496** |
| `noref` | 64 | 574,600 | 1.285e-16 | 1.671e-16 | 4.449e-19 | 1.669e-16 | 0.0 | 2.220e-16 | 0 / 0 |

**What the four columns in bold say, and they say it unambiguously:**

- `wall_energy_leak` **equals** `energy_drift` to every digit printed, at all
  three rungs. The entire drift is flux through the slip walls. Nothing is lost
  in the interior.
- `div_resid` stays at **1.4e-16** while the drift is 1.2e-2 — a factor of
  **1e14**. The interior face list telescopes *perfectly*. The hanging-face flux
  emission, the thing the module docs called "conservative by construction", was
  **never** the defect. The goal statement's prior ("most likely a missing
  conservative flux correction at hanging faces") is measurably wrong.
- `audit_restrict_integral_rel = 0.0` and `audit_rpx_max_abs = 3.3e-16`,
  unchanged before and after. The prolongation and restriction operators are
  **exonerated** by measurement.
- `ref_interior` is at round-off *pre-fix*. The defect needs refined cells to
  **touch a boundary**. That is the whole localisation, in one row.
- `audit_aliased_ghosts` goes 104 → 416 → 1,624 as the ladder refines, and the
  drift goes 1.2e-2 → 5.2e-3 → 2.6e-3: **first-order in h, not converging away**.
  A conservation error that merely shrinks like `h` is still a conservation
  error, which is why the band is round-off and not `O(h²)`.
- Ratio against the unrefined-forest control at the same finest h (G13):
  **8.2e+13 ×** at n = 16. After the fix: **1.10 ×**.

## 5. The defect, and the fix

**The ghost band did not mirror refinement.**

`ForestMesh::from_config` refined the interior cells it was asked to and left
the ghost ring at the coarse level. So a refined coarse cell at a domain (or, in
the MPI design, a rank) boundary presented its **4 fine sub-faces against a
single coarse ghost cell**.

`Face`'s contract says a physical-boundary face's `other` is *the* ghost cell on
that side, which an owner-only boundary condition fills from `owner`. Four faces,
four different owners, **one storage slot**: the BC's last write won, the other
three faces read a neighbour state belonging to a different cell, the slip wall
therefore passed a nonzero mass and energy flux, and a closed box silently
stopped conserving. The same reasoning applies to a halo ghost, which likewise
carries exactly one neighbour cell's value.

The fix (commit `fdbfbe7`): **mirror refinement into the ghost band** — a ghost
coarse cell whose axis neighbour is refined is split too, so it carries the same
level as the cell it shadows. The split is always the full `2×2×2`, so leaf
volumes keep tiling the base grid exactly, which `restrict_to_base`,
`prolong_from_base` and `field_transfer`'s leaf→parent recovery all depend on.
The four outer children of a mirrored ghost are never referenced by a face; they
cost storage and nothing else.

Gated three ways: `audit_aliased_ghosts == 0` here (G7), the new
`field_amr` unit test `every_boundary_ghost_serves_exactly_one_owner`, and the
`leaf_counts_and_volumes` test's base-grid tiling assertion (mirroring must not
change the interior tiling, which the transfer operators depend on).

**A second defect in the same face walk, found independently and not claimed
here.** `Face::centroid` was the midpoint of the two cell centres, which is not
the face centroid whenever the two leaves differ in size. This branch first
carried its own fix for that, but the concurrent goal
`cfd-field-amr-face-geometry-defects` landed a more complete one on `main`
first — it also deduplicates same-level interfaces, which were being emitted as
4 byte-identical records — and **that** version is what survives here: the merge
resolution took `main`'s formulation wholesale and dropped this branch's. See
its own VERIFICATION entry, *The two `field_amr` face-geometry defects, fixed
and gated*, and `examples/bench_mesh_identities`, which is the benchmark that
localised it against closed form.

The interaction matters and is checked: once the ghost band mirrors refinement,
a boundary face between a refined interior leaf and its mirrored ghost is a
*same-level* (level-1/level-1) interface, so `main`'s "emit a same-level face
only from the lowest slot" rule applies to it. It still emits one face per fine
boundary leaf, each with its own ghost, because each fine leaf occupies a single
slot. Both crates' unit tests pass together — `every_face_is_emitted_exactly_once`
and `every_boundary_ghost_serves_exactly_one_owner` in the same run of 11.

Nothing in *this* benchmark reads `Face::centroid`, so it does not gate the
centroid's physical consequences; a position-dependent boundary condition, a
cut-cell geometry query or a distance-weighted reconstruction would.

### Why this is a FIELD change and not a `dev_field_efvm` change

FIELD takes code that is useful to more than one solver. This is generic
mesh-substrate AMR transfer machinery, and it cannot be fixed from outside: a
consumer cannot add ghost leaves to a `ForestMesh` it did not build. Named second
consumers:

- **`dev_field_lbm`'s AMR path** — the same coarse/fine flux matching and the
  same owner-only wall fill; a D3Q27 stream reading an aliased ghost gets another
  cell's distribution.
- **the downstream conduction tier** — an adapted heat-shield mesh must
  conserve enthalpy across a refinement jump, and a wall that leaks enthalpy is
  this same defect with a different conserved variable.

## 6. Where this benchmark is weak

Stated plainly, because the result is a PASS and a PASS is only as good as its
honesty:

- **Single rank, no MPI.** `field_amr` is a pure-Rust single-rank demonstration;
  there is no `mpi_backend` path to run. The ghost-aliasing argument applies
  *verbatim* to a halo ghost at a rank boundary, and the fix covers it by
  construction (it mirrors into the whole ghost band, not just the domain-
  boundary part), but **nothing here tests it under `mpirun`**. The p4est-backed
  `ForestMesh` in `field_p4est` — the one that *is* distributed — is a different
  implementation and is not exercised by this benchmark at all.
- **One refinement level, static.** 2:1 only, no 4:1, and no dynamic regridding.
  A conservative transfer during *re*-refinement is a separate question with no
  gate anywhere in this repo.
- **First order in space and time.** HLLC with piecewise-constant reconstruction
  and forward Euler. A MUSCL reconstruction across a hanging face has to choose
  a stencil, and a limiter at a 2:1 jump can break conservation in ways this
  benchmark cannot see. `dev_field_efvm` owns that question.
- **The energy drift is a scalar, and a scalar can hide structure.** Two equal
  and opposite leaks cancel in the total. `wall_*_leak` and `div_resid` narrow
  this a lot — they are separate signed accumulations — but a *spatial* audit of
  where flux is misassigned does not exist.
- **`audit_telescope` and `audit_restrict_*` are self-consistent.** They are
  computed by walking the same `for_each_face` / `restrict_to_base` they check.
  They can catch an inconsistency between the face list and the geometry; they
  cannot catch a face list that is internally consistent and physically wrong.
  The `uniform` leg is the real independent control, and it shares no code with
  `ForestMesh`.
- **Positivity, not accuracy.** Nothing here checks that the blast is *right* —
  no Sedov self-similar comparison, no shock position. That is
  `dev_field_efvm/examples/bench_sedov_blast`'s job, and this benchmark
  deliberately does not duplicate it. A scheme can be perfectly conservative
  and perfectly wrong.
- **Two gate quantities were sharpened mid-flight.** `audit_telescope` and
  `audit_rpx_max_abs` failed at n = 64 on their first full-ladder run because of
  their *own* summation error and probe scaling, not because of the mesh (1.627e-12
  and 3.411e-13 against 1e-12 and 1e-13 bands). They were fixed as diagnostics
  — compensated summation, O(1) probe — and now read 1.028e-15 and 4.441e-16.
  The honest read: the first two rungs of this ladder would not have caught that,
  and a fourth rung might expose something similar again.
- **The refined fraction is modest.** `r_refine = 0.3` of a 1.2-wide box: the
  refined block is ~20% of the cells. A mesh that is mostly fine, or a
  refinement pattern with many isolated single-cell patches, exercises more
  distinct face topologies than this does.
- **Three hosts, but still only two architectures and one compiler.** The
  ladder is bit-identical on `aarch64-apple-darwin` (both minis, `rustc 1.100.1`,
  Darwin 27.2.0, and again on macos-arm64-b after it updated to Darwin 27.2.1 — same
  bits) and `x86_64-unknown-linux-gnu` (linux-x86_64, `rustc 1.96.1`),
  over all 924
  numeric fields — so the result is not an artefact of one machine, one
  architecture or one rustc. What is *not* covered: no other compiler backend
  (no `cranelift`, no `-C target-cpu=native` build, no 32-bit target), no
  non-x86/non-ARM hardware, and no build with fast-math-like flags. The
  cross-architecture comparison is **reported, not gated**, deliberately: a
  last-bit difference from FMA contraction or a different libm is a legitimate
  platform difference, and hard-gating bitwise equality would turn a new host
  into a red build. The bands themselves have five orders of magnitude of
  headroom, so a last-bit platform difference could not flip a gate anyway.

## 7. Running it

```bash
# full ladder: build, run 12 cases, apply 14 gates, regenerate the plot
python3 examples/bench_amr_conservation/sweep.py

# split across both Macs, then gate together. Pin the hosts: two concurrent
# mac-run jobs from one worktree to the SAME Mac share a remote directory.
# The host names must be ones from your MAC_RUN_HOSTS.
mac-run --host macos-arm64-a --pull examples/bench_amr_conservation/out \
    -- 'python3 examples/bench_amr_conservation/sweep.py --run-only 16,32' &
mac-run --host macos-arm64-b --pull examples/bench_amr_conservation/out \
    -- 'python3 examples/bench_amr_conservation/sweep.py --run-only 64' &
wait
python3 examples/bench_amr_conservation/sweep.py --no-run   # gate + plot only
```

`sweep.py` exits **0** iff all fourteen gates pass, and nonzero otherwise. It
uses no third-party Python — the plot is hand-built SVG, so it regenerates
byte-identically.

`bench.toml` declares it as a gate, so `tools/registry.py gates` discovers it
and CI runs it with no edit to the workflow. That has **not** yet been observed
on a GitHub runner: the `noref` leg at n = 64 is 574,600 cells x 700 steps
single-threaded (81 s on an idle macos-arm64-b, 121 s on macos-arm64-a, **645 s on a loaded
linux-x86_64 with six cases running at once**). The whole ladder took 11 min
there under that load, which is the only x86-64 wall-clock datum there is; a
4-core GitHub runner is a different machine again, so `timeout_minutes = 30`
remains an estimate with roughly 3x headroom over the one loaded-x86
measurement, not a measurement on the runner itself.

**Load matters more than the hardware spread suggests.** The same `noref_n64`
case, same binary, same macos-arm64-b, was measured three times before the merge:
**80.7 s** (then-committed `out/`), **124.5 s** with ~10 other fleet agents
working, and **89.1 s** with macos-arm64-b at 4/4 `mac-run` slots. A 1.5x spread from
load alone. The committed `out/` now reports **27.2 s**, but that is **not** a
fourth sample of the same quantity — the face dedup described below cut this
leg's face work exactly 4x, so it is a different amount of work. None of the
wall times in this README is a clean hardware measurement, and none of them
should be read as a comparison between hosts.

Do **not** run two `mac-run` jobs from the same worktree against the same Mac
concurrently: they share one remote directory (`~/compute/work/<repo>-<worktree>`)
and `rsync --delete` over each other. That cost one ladder run on 2026-12-05 —
the second job's sync deleted `plots/` underneath the first job's script.

**`out_prefix/` is now two changes behind `out/`, not one — read it with that
in mind.** It was recorded against `field_amr` at `73bb9ab5`, which predates
*both* this branch's ghost-mirroring fix and the concurrent
`cfd-field-amr-face-geometry-defects` fix that `origin/main` landed underneath
this branch. An earlier revision of this README claimed that every leg except
`ref_boundary` was bit-identical between the two directories; that was true of
the pre-merge tree and is **no longer true**, because the face-geometry fix
deduplicates same-level face records and so perturbs the round-off-level
residuals on every `ForestMesh` leg. Measured field by field, excluding
`wall_seconds`:

| leg | differing numeric fields vs `out_prefix/` | why |
|---|---|---|
| `uniform` (×3) | **0** — bit-identical | `UniformMesh` does not use the forest face walk, so neither fix touches it |
| `ref_interior` (×3) | 18-20 | face dedup only: round-off in the residuals, plus `n_faces` |
| `noref` (×3) | 20-22 | face dedup only |
| `ref_boundary` (×3) | 45-48 | face dedup **and** the ghost-mirroring fix — the only leg where a *gated* quantity moves, from 1.2e-2 to 1.5e-16 |

So the clean separation still holds where it matters: `ref_boundary` is the only
leg whose conserved quantities change, and the other nine move only in digits
that were never gated. The three `uniform` cases remain bit-identical across
**macos-arm64-a** (where `out_prefix/` was written) and **macos-arm64-b** (`out/`), which is
still a free cross-machine reproduction, just a narrower one than before.

**A side effect worth recording.** The face dedup removed exactly the 4×
redundancy on same-level interfaces, and the `noref` leg is *all* same-level
interfaces: its face count fell exactly 4× (6,389,760 → 1,597,440 at n = 64) and
its wall time 117.2 s → 27.2 s on macos-arm64-b. More useful than the speedup is what
the count now equals — `noref_n64` emits **1,597,440** faces and `uniform_n64`
emits **1,597,440**. An unrefined `ForestMesh` and a `UniformMesh` at the same
resolution now agree on the face count exactly, which is an independent check on
the dedup that this benchmark gets for free from having both controls.

### Reproducing `out_prefix/`

```bash
git show 73bb9ab5:crates/field_amr/src/lib.rs > crates/field_amr/src/lib.rs
mac-run --host auto --pull examples/bench_amr_conservation/out_prefix -- 'set -e
  cargo build --release -p bench_amr_conservation
  mkdir -p examples/bench_amr_conservation/out_prefix
  for n in 16 32 64; do for leg in ref_interior ref_boundary noref uniform; do
    echo "$leg $n"; done; done | xargs -P 6 -n 2 bash -c \
    "target/release/bench_amr_conservation --leg \$0 --n \$1 --t-end 0.8 \
       --cfl 0.4 --max-secs 1500 \
       --out examples/bench_amr_conservation/out_prefix/\${0}_n\${1}.json"'
git checkout crates/field_amr/src/lib.rs
```

`out_prefix/` is read and reported by `sweep.py` as the recorded "before", and is
**never gated** — a pre-fix tree is expected to fail.

### Reproducing `out_x86/`

The x86-64 leg is the one thing that must *not* go to a Mac. On linux-x86_64,
through the build queue (never in the foreground — a release build in the
foreground starves the box):

```bash
qsub -N amr-x86-ladder -q build -d "$PWD" -- bash -lc '
  source ~/projects/.build-env
  export TMPDIR=$HOME/scratch/amr-x86        # /tmp is tmpfs on linux-x86_64
  cargo build --release -p bench_amr_conservation
  mkdir -p examples/bench_amr_conservation/out_x86
  for n in 16 32 64; do for leg in ref_interior ref_boundary noref uniform; do
    echo "$leg $n"; done; done | xargs -P 6 -n 2 bash -c \
    "target/release/bench_amr_conservation --leg \$1 --n \$2 --t-end 0.8 \
       --cfl 0.4 --max-secs 1500 \
       --out examples/bench_amr_conservation/out_x86/\${1}_n\${2}.json" _'
python3 examples/bench_amr_conservation/sweep.py --no-run   # prints the comparison
```

`sweep.py` then reports `out_x86/` against `out/` over every numeric field and
says `bit-identical` or names the worst-differing field and its relative
difference. It never gates it. On the merged tree the 12 cases were re-run as queue job
7667 (linux-x86_64, 2026-12-05, build included); the `noref_n64` long pole
reported **256.1 s** there against **27.2 s** on macos-arm64-b. Do not read that 9x as
a hardware comparison: linux-x86_64 was carrying ~20 other fleet agents at the
time and ran six of these cases concurrently, and the same leg's wall time on
one host already spans 1.5x from load alone (section above). The pre-merge
measurement of the same sweep, for the record, was **10 min 58 s** wall with the
long pole at 645.3 s (job 7308) — the drop is the face dedup, not the hardware.

`out_x86/` and `out/` are **bit-identical over all 924 numeric fields** on the
merged tree, which is the only claim this directory is here to support.
