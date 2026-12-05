# `bench_conduction_transient` — FIELD's transient-conduction verification gate

**What it is.** An explicit heat-equation (`∂T/∂t = α ∇²T`) stepper written
**entirely inside this example** — `field` `src/` is untouched — exercised against
three analytic solutions, with gates on spatial order, temporal order, the
discrete maximum principle, total-enthalpy conservation, AMR restriction, and
decomposition invariance across a 1/2/4/8-rank ladder.

**Why it exists.** Every numerical entry in
[`examples/VERIFICATION.md`](../VERIFICATION.md) before this one is steady
(`fem_poisson`, `matrixfree_laplacian`), algebraic (transfer conservation,
restriction adjointness), or a reproducibility digest of an *advection* step.
FIELD had **no** evidence that a time-dependent diffusion problem run on its mesh
reproduces a closed-form solution — and therefore no evidence, in a
time-dependent setting, for the three substrate identities such a solve rides on:

| substrate thing | what this bench makes it do |
|---|---|
| `field_core` halo exchange (`halo_exchange_forward_all`, `HaloPlan`) | one forward exchange per time step for hundreds of steps, with the 1/2/4/8-rank digest as the gate |
| `UniformMesh`'s **stretched** `y`/`z` spacing (`StructuredMesh::spacing`, `idx_raw`, `total_dims`) | the 7-point non-uniform second difference, with a 4-level ladder on a `max/min = 4` stretched mesh and a uniform control beside it |
| AMR restriction (`field_core::MeshHierarchy::restrict`/`prolong`) | applied to a field the *solver produced*, not to a static analytic field — the gap every earlier restriction check left |
| `field_transfer::gather` (cloud-in-cell) | point read-out of the temperature profile at fixed physical depths, which is how a probe or a coupled wall sensor samples the field |

## Second consumers

These identities are being built for two consumers besides CFD, and both are
named here and in [`examples/VERIFICATION.md`](../VERIFICATION.md):

- **the future TPS material-response / conjugate-heat-transfer solver.** In-depth
  conduction through a charring ablator, coupled at the wall to the gas-side
  solution, is a transient `∇·(k∇T)` solve on a stretched, adaptively-refined
  mesh. Its interior operator *is* the operator gated here, and its
  energy-accounting gate *is* the enthalpy identity gated here. Without this
  bench, the re-entry north star's material-response coupling would be built on a
  substrate whose transient behaviour had never been measured.
- **`dev_field_fem`**, which discretizes the same operator by a different route
  (element/DOF-centric rather than control-volume/face-centric). It needs exactly
  these analytic cases as *its* reference, and its results on them are directly
  comparable to the numbers in `data/` because the problems, constants, norms and
  bands are all stated here.

## The three analytic cases

Normalised throughout: `α = 1`, `L = 1`, temperatures `O(1)`, so no dimensional
constant hides in a formula. Volumetric heat capacity is absorbed into `α`.

### (a) Semi-infinite slab, step surface temperature — the `erfc` profile

`T(x,t) = T_i + (T_s − T_i) erfc( x / 2√(αt) )`, with `T_i = 0`, `T_s = 1`,
sampled at **three** times `t ∈ {0.002, 0.004, 0.008}` (`√(αt) = 0.045, 0.063,
0.089`). Ladder `nx ∈ {128, 256, 512, 1024}`, `y`/`z` insulated so the problem is
genuinely 1-D on the 3-D substrate. Each rung is run **twice**, at `dt` and at
`dt/4`, so the spatial order can be fitted from the time-Richardson field
`(4T(dt/4) − T(dt))/3` as well as from the raw ladder — see "Two orders", below.

**The non-contamination condition is checked, not assumed.** The mesh is finite
(`L = 1`, far face pinned at `T_i`), so it only stands in for a semi-infinite
solid while the step has not reached `x = L`. Both of these are measured at every
sample time and both must be below `1e-10` of the step height:

- the **analytic** reach, `erfc(L / 2√(αt))` — `2.4e-15` at the latest time;
- the **measured** departure of the last interior cell from `T_i`, which is the
  thing that would actually corrupt the comparison.

The reference is the exact **cell average** of `erfc` over each cell,
`(s/Δx)·[F(b/s) − F(a/s)]` with `F(u) = u·erfc(u) − e^{−u²}/√π`, not the centre
point value. A cell-centred finite-volume value approximates the average; using
the point value would inject an extra `O(h²)` term of unrelated provenance into
the measured error.

### (b) Finite slab, Dirichlet ends — the eigenfunction series

Slab `0 < x < L`, uniform initial `T_i = 1`, both faces held at `T_w = 0`:

```
T(x,t) = T_w + (T_i − T_w) · (4/π) Σ_{n odd} (1/n) sin(nπx/L) exp(−α n² π² t / L²)
```

(the even harmonics have zero overlap with a constant on `[0,L]`). Sampled at
`t = 0.02`; ladder `nx ∈ {64, 128, 256, 512}`.

**Truncation is bounded rigorously, not estimated.** Terms are accumulated until
one term's own magnitude bound falls below `1e-16`, then a further 64 terms are
summed *in absolute value* to produce the reported `series_tail_bound`. Because
`|sin| ≤ 1` and `|cell-averaged sin| ≤ 1`, that sum is a genuine upper bound on
the discarded tail. The gate requires the bound to be at least **100×** below the
finest rung's L2 error, so the reference cannot be what limits the measurement;
`sweep.py --check` prints the measured headroom factor.

### (c) 3-D product solution on a stretched mesh

`T = sin(πx/Lx) sin(πy/Ly) sin(πz/Lz) · exp(−απ²(Lx⁻²+Ly⁻²+Lz⁻²) t)`, zero on all
six faces, `t = 0.02` (decay factor `0.553`). Ladder `n ∈ {16, 24, 32, 48}` per
axis, run twice: **uniform** and **stretched**. `dt ≤ 0.1 h³`, so the temporal
error is subdominant and the fit is the spatial order — see "Two orders", below.

A single separable mode is used deliberately: it is an exact solution of the
continuous problem at *every* `t ≥ 0`, including `t = 0`, so unlike (b) there is
no series truncation and no initial-data discontinuity to confound the spatial
order. That is what makes it the clean case to put on a stretched mesh.

**The stretching.** A fixed, smooth, monotone map sampled at `ξ = i/n`:

```
g(ξ) = ξ − (A/2π) sin(2πξ),    A = 0.6,    g′(ξ) = 1 − A cos(2πξ) ∈ [0.4, 1.6]
```

so the cell-width ratio across each stretched axis is `(1+A)/(1−A) = 4`.
Sampling a *fixed map* at finer `n` is what makes the ladder a refinement of one
mesh family, so a fitted order means something. `UniformMesh` carries a single
`dx` and stretches only `y` and `z`, so `x` is a built-in uniform control inside
the same run; this is a property of the substrate, stated rather than worked
around.

## Provenance of the analytic solutions — read this

The goal for this bench required the series and `erfc` forms and all constants to
come from the primary source, **Carslaw & Jaeger, *Conduction of Heat in Solids*,
2nd ed. (Clarendon Press, Oxford, 1959)**, with section and equation numbers
quoted, and explicitly *not* from memory. Here is exactly what was and was not
achieved.

**Verified.** The chapter titles, against the publisher's own table of contents
(Oxford University Press, product page for ISBN 978-0-19-853368-9):

- Ch. I — *General Theory*
- Ch. II — *Linear Flow of Heat: The Infinite and Semi-infinite Solid*
- Ch. III — *Linear Flow of Heat in the Solid Bounded by Two Parallel Planes*

So case (a) belongs in Ch. II and case (b) in Ch. III, and that much is a citation
rather than a recollection.

**Partly verified, by secondary attribution only: case (a) is Section 2.5.** Two
independent secondary sources place the semi-infinite, prescribed-surface-
temperature derivation at C&J (1959) **Section 2.5** — a *Geophysical Journal
International* paper on underground heat conduction near a spherical
inhomogeneity, which says the result "is derived in a general form by Carslaw &
Jaeger (1959) (Section 2.5), using Duhamel's theorem", and a second,
independently retrieved secondary citation of the same section. That is
consistent with the verified Ch. II placement. It remains a *secondary*
attribution and is labelled as one everywhere in `data/*.json`.

**Not verified.** Equation numbers anywhere, and section numbers for cases (b)
and (c). The book is not on this machine and is not in the fleet's literature
cache (`~/.openclaw/workspace/coordinator/artifacts/cfd_literature/`, which holds
exactly one *citation* of it, in `nas_txt/scidb_10.2514_1.36575.txt`: "Carslaw,
H. S., and Jaeger, J. C., 'General Theory,' *Conduction of Heat in Solids*, 2nd
ed., Oxford Univ. Press, Oxford, 1959, pp. 1–49" — a page range for Ch. I, which
is not one of the chapters this bench draws on).

The full text could not be reached, and this was retried from scratch rather
than taken on trust from the first attempt. Three Internet Archive scans exist
(`conductionofheat0000hsca`, `conductionofheat0000hsca_w2d9`, and
`conductionheatin0000hsca` — the last of which the first attempt had not found).
All are lending-only. The third *does* list a 952 kB `_djvu.txt` and a 344 kB
`_hocr_searchtext.txt.gz` in its file manifest, but every route to their content
is closed: a direct fetch of the OCR text returns **HTTP 403, "Item not
available"**, and four separate search-inside endpoints — `ia-petabox`'s
`page_production/scrape.json`, `api.archivelab.org/books/<id>/searchinside`,
`ia-fts.archive.org/api/v1/search/inside/`, and the legacy `fulltext/inside.php`
— return empty, 404, or the same 403. The one item labelled a downloadable 1st
edition (`in.ernet.dli.2015.461869`) is a 13 kB stub with no pages.

So the conclusion stands, and not for want of trying: **do not cite equation
numbers from this bench**, and cite Section 2.5 for case (a) only as a secondary
attribution.

**What stands in for the page citation, and why it is stronger.** `mode
selfcheck` substitutes each closed form back into the PDE and its own boundary
and initial conditions, by 4th-order central differences, and requires the
residual to vanish to the difference stencil's own truncation level:

| checked | how |
|---|---|
| `∂T/∂t − α ∂²T/∂x²` for (a), (b) and (c) | 4th-order central differences, `h = 3e-3`, band `1e-6` relative |
| (a) surface value `= T_s`, far field `→ T_i`, `t→0⁺ → T_i` | direct evaluation |
| (b) both faces `= T_w`; mid-slab at `t→0⁺` reconstructs `T_i` | direct evaluation; the `t→0` row is reported, Gibbs-limited |
| (c) zero on all six faces | direct evaluation |
| `erf(z) + erfc(z) = 1` across the branch point of the two expansions | 600 samples |
| `erfc` itself | the unit tests in `specfun.rs` compare 16 values to `mpmath` at 40 decimal digits, straddling the branch point; the generator command is in the test's doc comment. Measured worst error `1.67e-15` relative / `<1e-15` absolute, so `erfc` is nowhere the limiting term — the test's doc comment explains why the relative figure is not a few ulp |

A misremembered constant — `4/π` wrong, even harmonics included, `2√(αt)` written
as `√(αt)` — produces an `O(1)` PDE residual there. So the constants in this
bench are *measured* to be right, not asserted to be right. The band is `1e-6`
rather than `1e-14` because the reference is a finite difference: at `h = 3e-3`
the 4th-order stencil's own truncation is `O(h⁴f⁽⁶⁾) ≈ 1e-8` and its round-off is
`O(ε/h²) ≈ 2e-11`. `1e-6` is two decades of headroom over that and eight decades
below a wrong constant.

**This is still a weakness, recorded as one.** Verification by substitution proves
the formulas solve the stated problems; it cannot prove they are the formulas
Carslaw & Jaeger print, nor catch a misstatement of the *problem* (a wrong
boundary condition would be self-consistently verified). A `FOLLOWUP` asks for a
copy of the book so the section and equation numbers can be filled in. Until
then, do not cite section numbers from this bench.

## The scheme

Conservative cell-centred second difference in flux form, forward Euler in time.
For cell `i` along one axis, widths `h`, centre distances `d_± = ½(h_i + h_{i±1})`:

```
(∂T/∂t)_i = α / h_i · [ (T_{i+1} − T_i)/d_+ − (T_i − T_{i−1})/d_− ]
```

summed over three axes. On a uniform axis this collapses to
`(T_{i−1} − 2T_i + T_{i+1})/h²`. On a stretched axis it is the *conservative*
non-uniform form — a genuine divergence of face fluxes, with the Cartesian face
areas cancelling into `1/h_i` — which is why total enthalpy is conserved to
round-off on a stretched mesh. Pointwise it is only **formally first-order
consistent** there; what that costs is measured in `case-c` rather than argued
(see "What stretching does to the order", below).

**Dirichlet is imposed at the face, not at the ghost centre.** With the ghost
centre a distance `d = ½(h + h_ghost)` out and the face at `h/2`, the ghost value
`G = T_i + (T_b − T_i)·d/(h/2)` makes the stencil's flux `(G − T_i)/d` equal the
exact wall flux `(T_b − T_i)/(h/2)`. That keeps the boundary second order on a
stretched mesh too, where `h_ghost ≠ h`. Adiabatic sides use `G = T_i`.

**Spacings come from a global edge table, not from the mesh's ghost band.**
`UniformMesh` *extrapolates* a ghost-band spacing from the rank's own local edges,
so on a stretched mesh under MPI rank `r`'s ghost width is not the width the
owning rank has. Taking the stencil's spacings from there would make the answer
depend on the decomposition, and the rank ladder would be measuring that instead
of the halo exchange. `Geom` supplies every width as a function of the cell's
**global** index, so the stencil is decomposition-independent by construction;
the deviation from `StructuredMesh::spacing` is then *reported*
(`interior_spacing_max_rel_dev`, which must be `0`, and
`ghost_spacing_max_rel_dev`, which is a measurement). This is the same discipline
`bench_halo_partition` uses for its advection stencil.

**The stability limit is exact, not a CFL-style estimate.** Define the stencil
diagonal

```
D_c = α Σ_axes ( c⁻ + c⁺ ) / h_a ,   c^± = 1/d_±  (interior / halo neighbour)
                                            2/h_a  (Dirichlet face — the ghost is slaved to the wall)
                                            0      (adiabatic face)
```

Every off-diagonal coefficient is non-negative and they sum to `D_c`, so the
forward-Euler update is a **convex combination** of `T_c`, its neighbours and the
wall values exactly when `dt·D_c ≤ 1`. Hence `dt_limit = 1/max_c D_c` is the
precise threshold of the discrete maximum principle, and `mode maxprinciple`
probes it from both sides.

## Gates, tiers and bands

Matching the structure of [`VALIDATION.md`](../VALIDATION.md) /
[`VERIFICATION.md`](../VERIFICATION.md): tier, band, result, and where it is weak.

| mode | tier | pass band |
|---|---|---|
| `selfcheck` | *Exact identity* (closed form vs. the PDE) | worst PDE/BC/IC residual `< 1e-6` relative |
| `case-a` | *Analytic solution* | spatial **and** fully discrete order ∈ `[1.85, 2.15]` at the latest time; non-contamination `< 1e-10` both ways |
| `case-b` | *Analytic solution* | spatial **and** fully discrete order ∈ `[1.85, 2.15]`; series tail bound ≥ 100× below the finest L2 |
| `case-c` uniform | *Analytic solution* | fitted spatial order ∈ `[1.85, 2.15]` |
| `case-c` stretched | *Analytic solution* | fitted order ∈ `[1.5, 2.3]` — a reported figure with a floor, see below |
| `time-ladder` | *Self-convergence* | fitted temporal order ∈ `[0.9, 1.15]` |
| `maxprinciple` | *Exact identity* | no bound violation at `dt/dt_limit ∈ {0.999, 1.0}`; **some** multiplier in `{1.05, 1.25, 2.0, 4.0}` must violate |
| `enthalpy` | *Exact identity* | `|Δ(Σ V_c T_c)| / Σ V_c T_c⁰ < 1e-12` over 4000 steps, insulated |
| `amr` | *Exact identity* + *Self-convergence* | `max\|R(P(x)) − x\| < 1e-14`; cell integral `< 1e-13` on **both** the uniform and the stretched mesh |
| `ranks` | *Decomposition invariance* | 1/2/4/8 ranks give the **same** field digest, on one host |

Measured results, the host they ran on, and the arch are in `data/*.json`
(`elizabeth-hpc`, `x86_64-linux`) and `data_mac/*.json` (`mini-2`,
`aarch64-macos`) — `host`, `arch` and `wall_seconds` on every record — and are
re-asserted without re-running anything by

```bash
python3 examples/bench_conduction_transient/sweep.py --check       # the 20 bands
python3 examples/bench_conduction_transient/sweep.py --cross-host  # data/ vs data_mac/
```

**See `RESULTS.md` for the measured numbers, both hosts, and the three
measurements that changed the design of these gates.**

Every banded quantity agrees on both hosts to every printed digit; `--cross-host`
puts a number on that, comparing all 1301 numeric fields and finding a worst
relative disagreement of **2.356e-09** (in an `L∞` diagnostic, not a gate). The
one thing that does *not* carry across is the bitwise rank digest
(`e07d11d97d487c99` on x86-64, `2edc5cc3492cacd6` on aarch64) — expected FMA/libm
difference, and the reason the decomposition-invariance claim is scoped to "the
same digest at 1, 2, 4 and 8 ranks **on one host**". `--cross-host` asserts both
halves of that: bitwise-identical within each host, and different across them.

The deliberately-unstable maximum-principle negative controls are the one place
the two hosts genuinely diverge (by up to 15% at `dt/dt_limit = 2`), because an
unstable forward-Euler run amplifies last-bit differences without limit. What the
gate claims about them — *that* they violate, and at which multiplier — is
identical on both, and `--cross-host` checks that separately rather than
comparing their magnitudes.

### What stretching does to the order — reported, not hidden

The uniform ladder carries the order-2 gate. The stretched ladder's order is
*reported*, with a floor of `1.5` so a collapse to first order would still be
caught. The reason is honest rather than defensive: the conservative non-uniform
second difference is formally only first-order consistent pointwise, yet on a
*smoothly* stretched mesh the leading error terms largely telescope and the
observed L2 order can be close to 2. Setting the stretched band to
`[1.85, 2.15]` would have been asserting the answer in advance.

**Measured answer: stretching costs the constant, not the order.** The stretched
fit (**1.968**) is *closer* to 2 than the uniform one (**1.923**), both
approaching 2 from below as a second-order scheme should, at a measured cell-width
ratio of 3.98. What stretching does cost is a **3.2× larger absolute error** at
matched nominal `h` — the fine cells buy nothing on a problem with no boundary
layer, while the 1.6×-wide cells pay the full `h²` penalty. Full numbers in
`RESULTS.md`.

### Two orders, from one ladder

`dt · D_c ≤ 1` forces `dt = O(h²)`, so forward Euler's `O(dt)` error is the
*same order* as the spatial error, and a raw ladder at fixed `σ = dt α / h²`
measures their sum. Both numbers are therefore reported:

- **fully discrete order** — the raw L2 at fixed `σ`. This is what a practitioner
  running at a fixed CFL fraction actually gets. A fitted value of 2 here does
  also *imply* the spatial stencil is at least second order, since the temporal
  term is exactly `O(h²)` at fixed `σ` and a first-order stencil would drag the
  total to `O(h)`.
- **spatial order** — fitted from the time-Richardson field
  `(4 T(dt/4) − T(dt)) / 3`, which cancels the `O(dt)` term exactly for a
  first-order integrator and leaves the solution of the semi-discrete system.
  Cases (a) and (b) run every rung twice to get it. Case (c) instead steps at
  `dt ≤ 0.1 h³` (affordable in 3-D at small `n`, not at `nx = 1024`), with
  `dt_bound` recorded per rung so a reader can see which constraint bound.

The measured temporal/spatial ratio is reported per rung
(`temporal_to_spatial_error_ratio`). This is not bookkeeping for its own sake:
with `dt ∝ h²` the case-(c) uniform ladder reports a fitted order of **4.53**,
because on a single separable mode the two errors have opposite signs and cancel
systematically. Gating on that would have been gating on a cancellation. See
`RESULTS.md`.

### The maximum-principle negative controls

The gate at `dt ≤ dt_limit` only means something if *some* larger step does break
monotonicity — a band that nothing can fail is not a gate. So multipliers
`{1.05, 1.25, 2.0, 4.0}` are probed and at least one must violate;
`first_violating_multiplier` records which, per configuration, and
`sweep.py --check` fails if none does.

**`dt_limit` is sufficient, not sharp, and the measurement says so.** An earlier
version of this mode asserted that `1.05` and `1.25` must violate, and that was
wrong: they do not, with overshoot exactly `0.000e+00` in all four
configurations. Beyond `dt_limit` the cell attaining `max D_c` acquires a
negative self-weight, which *permits* an overshoot without forcing one for a
given initial state; the first measured violation is at `×2.0`. The claim was
corrected to the one the evidence supports — the band was not widened to make
something pass.

Two initial conditions are used: the smooth product mode, and a cell-averaged
**box indicator** (`T = 1` in the central third, `0` outside), whose
discontinuity is the state most prone to overshoot — and which does indeed
overshoot more once past the limit.

### Why the temporal order is *self-convergence* and not *analytic solution*

Comparing a `dt` ladder to the analytic solution floors the error at the spatial
error, and no temporal order appears. So `time-ladder` compares each rung to the
**same grid** integrated with `dt_ref = dt_0/128`: the spatial error is identical
on every rung and cancels, leaving the time-integration error. That isolates the
order correctly but the reference is produced by the construction under test, so
the tier is *self-convergence*. It detects an inconsistent or wrongly-scaled time
integrator; it is not independent evidence of accuracy.

### AMR restriction — and a finding about `MeshHierarchy::restrict`, since closed

`mode amr` steps the 3-D case on a 32³ base, then restricts the **solver's own
field** down a 4-level `MeshHierarchy`, measuring three things per level:
`R(P(x)) = x` (gated to `1e-14`), the cell integral `Σ V_c T_c` before and after,
and the L2 of the restricted field against the analytic cell average on that
level.

When this bench was written, `MeshHierarchy::restrict` was an **unweighted** mean
of the eight children — exactly conservative on a uniform mesh, and **not**
conservative on a stretched one, where children have unequal volumes. This bench
measured that at **4.3e-03** (32³→16³) rising to **6.4e-02** (8³→4³) against
`1.4e-14` uniform, gated the cell integral on the uniform mesh only, *reported*
it on the stretched mesh, and raised the discrepancy as a `FOLLOWUP` rather than
patching substrate code (scope discipline).

**That finding is now closed**, by another agent's change rather than by this
work: `origin/main` `629ab09` made the operator volume-weighted. The same
measurement reads **2.293e-14**, the restricted field on the stretched mesh is
~50× more accurate, and the cell-integral check is **gated on both meshes** at
the same `1e-13` band — so a regression in that operator turns this bench red
instead of quietly changing a printed number. The `FOLLOWUP` is withdrawn.

Because this bench's numbers come from an external transient solve compared
against closed-form solutions, and not from the code that was fixed, they are
independent evidence that the fix works.

**Naming correction.** The goal for this bench said "`field_transfer`'s AMR
restriction". `field_transfer` is the **particle ⇄ mesh** (cloud-in-cell)
primitive; it has no AMR restriction. The AMR restriction operators in FIELD are
`field_core::MeshHierarchy::restrict`/`prolong` (uniform geometric-multigrid
transfer, used here) and `field_amr::ForestMesh::restrict_to_base` (a real
refinement jump, **not** exercised here — `ForestMesh` does not implement
`StructuredMesh`, so this stencil cannot run on it; a `FOLLOWUP` proposes the
forest variant). `field_transfer` *is* exercised, through `gather`, as the
point-sampling path in `case-a`.

## Running it

```bash
# release build (Macs first, per the mac-fleet rule)
mac-run -- cargo build --release -p bench_conduction_transient
mac-run -- cargo test  --release -p bench_conduction_transient

# serial modes need no launcher
B=target/release/bench_conduction_transient
$B selfcheck      --out examples/bench_conduction_transient/data/selfcheck.json
$B case-a         --out .../data/case_a_semi_infinite.json
$B case-b         --out .../data/case_b_finite_slab.json
$B case-c         --out .../data/case_c_product_3d.json
$B time-ladder    --out .../data/time_ladder.json
$B maxprinciple   --out .../data/maxprinciple.json
$B enthalpy       --out .../data/enthalpy.json
$B amr            --out .../data/amr_restriction.json

# the rank ladder
for n in 1 2 4 8; do mpirun --oversubscribe -np $n $B ranks --out .../data/ranks_$n.json; done

# or all of it, plus the checks and plots
python3 examples/bench_conduction_transient/sweep.py --run --check --plot
python3 examples/bench_conduction_transient/sweep.py           # check + plot from committed JSON only
```

`sweep.py --run` executes the cases; `sweep.py --check` re-asserts every pass band
from the **committed** JSON; `sweep.py --plot` regenerates `plots/` from the same
committed JSON. The last two need no Mac, no MPI and no release build, which is
why the JSON is committed and not just the pictures. `--plot` needs matplotlib and
says so and skips if it is absent; `--check` needs nothing but the standard
library.

Every mode takes `--max-secs S` (default 900). A mode that runs out of budget
records the rungs it skipped as `withheld` in its JSON and fails its gate, rather
than silently shortening the ladder.

## Where this is weak

Stated plainly, in rough order of how much it matters:

1. **No primary-source page citation.** Section and equation numbers in Carslaw &
   Jaeger could not be verified; see "Provenance", above. Substitution into the
   PDE stands in for it, which is a stronger check of the *formula* and no check
   at all of the *attribution*.
2. **One time integrator, first order.** Forward Euler only. Nothing here says
   anything about an implicit or higher-order stepper, which is what a stiff
   material-response solve will actually want. The maximum-principle and enthalpy
   identities would both need re-deriving for an implicit scheme.
3. **Constant `α`.** No temperature-dependent or anisotropic conductivity, no
   interface between materials, no pyrolysis source — i.e. none of the physics a
   TPS material-response solver adds *on top of* this operator. This is the
   substrate gate, not a material-response validation.
4. **Case (a) is a finite mesh pretending to be semi-infinite.** The pretence is
   checked explicitly and quantitatively, but it is still a pretence; at times
   beyond those sampled the comparison would be invalid and this bench would not
   notice unless the non-contamination gate were re-run.
5. **AMR is the uniform hierarchy, not a forest.** No real refinement jump, no
   coarse/fine flux correction, no hanging node. `field_amr::ForestMesh` is left
   to a follow-up.
6. **The stretched order band is wide (`[1.5, 2.3]`).** Deliberately — see above —
   but it means a genuine degradation from 2.0 to 1.6 would pass. The number is
   printed; a reviewer should read it, not just the verdict.
7. **`x` is never stretched**, because `UniformMesh` carries a single `dx`. The
   stretched cases exercise two axes out of three.
8. **The rank ladder runs one problem size.** `n = 25` stretched, 300 steps, at
   1/2/4/8 ranks. It does not sweep ghost width (`ng = 1` throughout, which is all
   a 7-point stencil needs) — `bench_halo_partition` is the bench that sweeps `ng`,
   and this one deliberately does not duplicate it. The bitwise claim is also
   **per host**: x86-64 and aarch64 give different digests (see above), so this
   gate would not catch a defect that happened to produce an architecture-shaped
   difference.
9. **Enthalpy conservation is gated on one mesh size** (16³) and one step count.
   The drift is round-off-limited, so it will grow slowly with step count; the
   band would need revisiting for a much longer run.

## Two reductions now come from the substrate (2026-12-05)

`stepper::local_enthalpy` and `main::cell_integral` were two copies of one loop
— `Σ_c V_c T_c` masked on `FvMesh::is_local_cell` so halo copies are never
double-counted — and `examples/bench_hierarchy_restrict` and `field_core`'s own
hierarchy tests carried two more. They are now
**`field_core::verify::volume_integral(&mesh, &field)`**, with
`volume_dot(&mesh, &a, &b)` (the volume-weighted inner product) and
`interior_max_abs` beside it. Both copies here are deleted; the call sites read
`volume_integral(mesh, t)`.

This changes **no number**, on either architecture. The helper keeps the same
ascending traversal, the same mask and the same multiplication grouping the
copies used, and that was checked rather than assumed — `sweep.py --run` was
re-executed on both hosts:

- **aarch64** (`Elizabeths-Mac-Mini-2`): all **1301** numeric fields of the
  resulting `data/` compared field-by-field against the committed `data_mac/`
  record — **1301/1301 identical, 0 differ**, `--cross-host` worst relative
  deviation `0.000e+00`, rank digest unchanged at `2edc5cc3492cacd6`.
- **x86-64** (`elizabeth-hpc`, queue job 7883): the regenerated `data/` is
  **byte-identical** to the committed x86-64 record except for the 16
  `wall_seconds` fields (13 files, 16 changed lines, and `data/` contains exactly
  16 `wall_seconds` lines), rank digest `e07d11d97d487c99`.

`--check` then re-asserted all 20 bands on both, `CHECKS PASSED`, with enthalpy
drift back at `4.253e-15` / `4.830e-15` and the AMR cell integral at `1.420e-14`
/ `2.293e-14`.

The one thing to know if you edit the helper: that bit-identity is a property of
*how it is written*. Replacing its naive sum with a compensated or
parallel-reduction one would change every figure in `data/`, legitimately — but
it is a result change and has to be recorded as one, not slipped in as a
cleanup. See `examples/VERIFICATION.md` for the full promotion entry, and
`field_core::verify`'s module docs for why the interior-only mask is not a
tolerance question.
