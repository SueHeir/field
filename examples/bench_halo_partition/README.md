# bench_halo_partition — FIELD's MPI-correctness gate

Before this bench, FIELD's own `examples/VERIFICATION.md` described the
`UniformMesh` MPI path as **"a hole, not a gate"**:

> No test or example ever constructs a `UniformMesh` on more than one real rank
> and exchanges data through it, and `crates/field_core/src/halo.rs` contains
> **zero** `#[test]`s.

Every `dev_field_efvm` result rides on that path — the halo exchange and the
partitioning are what a decomposed CFD run *is*. This bench closes the hole with
four gates run over a rank ladder, and records three substrate problems it
measured along the way (two limitations and one documentation-vs-code defect).

```bash
python3 examples/bench_halo_partition/sweep.py     # builds, runs the ladder, regenerates the plot
```

It runs as a CI gate on every push and pull request
(`.github/workflows/ci.yml`), so a regression in `halo.rs` or
`from_config_decomposed` fails the build rather than waiting for someone to
remember the sweep. The caveat is that a GitHub runner has 4 cores and the
ladder goes to 8 ranks, so everything above `-np 2` runs there under
`--oversubscribe` — a scheduling difference, not a numerical one, but it means
CI is not the place the un-over-subscribed ladder is measured.

It needs `mpirun` on `PATH` and nothing else — no numpy, no matplotlib (the
figure is hand-built SVG so it regenerates byte-identically). A single case can
be run directly:

```bash
cargo build --release -p bench_halo_partition
B=target/release/bench_halo_partition
C=examples/bench_halo_partition/config.toml
mpirun -np 8 $B parity  $C
mpirun -np 8 $B halo    $C --decomp 2,2,2 --stretch-y
mpirun -np 8 $B advect  $C --decomp 2,2,2 --out /tmp/u.f64
$B amr $C                                   # serial; creates no communicator
```

`sweep.py` writes the gathered fields it compares into
`examples/bench_halo_partition/out/`, which is git-ignored; only
`plots/halo_partition.svg` is committed.

![FIELD MPI correctness](plots/halo_partition.svg)

## The ladder

A deliberately awkward grid: **26 × 15 × 9**, non-cubic and not evenly divisible
by any rank count in the ladder, so every multi-rank case carries remainder
partitions (`base + 1` cells on the low ranks) — where off-by-one offset bugs
live.

| case | ranks | process grid | why it is in the ladder |
|---|---:|---|---|
| `1 auto` | 1 | `1,1,1` | serial negative control: the plan must be empty and no ghost may be written |
| `2 auto` | 2 | `2,1,1` | the minimal two-rank seam |
| `3 auto` | 3 | `3,1,1` | **odd** process grid; a middle rank with a neighbour on both sides |
| `4 auto` | 4 | `2,2,1` | two axes split at once |
| `6 auto` | 6 | `3,2,1` | **odd × even**, three distinct extents |
| `8 auto` | 8 | `4,2,1` | the rank count `factor_decomposition` actually picks at 8 |
| `4 y-pencil` | 4 | `1,4,1` | forced; a pencil on the *stretchable* axis |
| `4 z-pencil` | 4 | `1,1,4` | forced; the thin axis, which also makes `ng = 3` infeasible and exercises the skip path |
| `6 yz` | 6 | `1,3,2` | forced; x unsplit, so every ghost seam is transverse |
| `8 cube` | 8 | `2,2,2` | forced; **the only shape that creates corner ghosts** |
| `8 x-pencil` | 8 | `8,1,1` | forced; thinnest rank owns exactly 3 cells, so `ng = 3` is the **widest** ghost band a `UniformMesh` plan can carry there |

Each halo case runs at `ng ∈ {1, 2, 3}` (skipped, collectively, when `ng` exceeds
the thinnest rank's interior extent — `build_halo_plan` packs `ng` interior
layers and cannot honour more than a rank owns).

## Gate 1 — the GRASS plugin path (`parity`)

**Tier:** API contract.

The other two modes build their mesh with a direct
`UniformMesh::from_config_decomposed` call. This mode proves that is a legitimate
stand-in for what a real solver does: it builds the mesh through the production
plugin stack (`FieldRegistryPlugin` + `UniformMeshPlugin` + a live
`MpiCommBackend` under the `"comm"` capability) so `plugin::decompose_mesh` runs
as a `PreSetup` system on a real communicator, then requires the plugin-built
mesh to match the direct one on: the comm's recorded process grid and position,
the local interior extent, total dims, cell count, the first interior cell's
centroid (which pins the global offset), the halo link count, each link's
neighbour rank, and **every send and recv index list, element for element**. It
also requires `resize_fields` to have sized both registered columns to
`n_cells_total`.

**Pass band:** exact equality on all of the above, at 2, 3, 4 and 8 ranks.

**Honest weakness.** The example supplies its own `"comm"` provider rather than
using `field_core::CommPlugin`, because `CommPlugin` selects the real backend on
`field_core`'s `mpi_backend` feature, and enabling that feature from an example
unifies it across the whole workspace build — every other example would silently
acquire an MPI backend. So the one line of `CommPlugin` that picks
`MpiCommBackend` over `SingleProcessComm` is still not covered by anything, and
**`--features mpi_backend` is still built by no CI job** — this sweep running in
CI does not change that, and it needs its own job rather than another example.

## Gate 2 — halo exactness (`halo`)

**Tier:** exact identity (bitwise), with an independent oracle.

Every interior cell is filled from `FvMesh::cell_centroid` — the production
geometry — with a non-symmetric analytic function (polynomial + `sin` + `cos`,
with no symmetry under an axis swap, a reflection or a sign flip, so a
transposed or mirrored index list cannot pass by coincidence). Two columns are
exchanged through the registry entry point `halo_exchange_forward_all`: a scalar
`Vec<f64>` and a `Vec<[f64; 3]>`, so the moved payload is interleaved and
multi-component rather than one scalar. Every ghost cell is poisoned with
`-1.23456789012345e30` first.

The expected value of a ghost is computed from that ghost's **global integer
index**, not from its floating-point centroid, through an oracle that reproduces
`UniformMesh`'s own centre expression term for term. The owner and the checker
therefore evaluate the identical expression on identical inputs, which is what
makes a **bit comparison** legitimate rather than a floating-point accident.

Every ghost that has an owner somewhere in the global domain is classified by how
many axes it lies outside the local interior on: **1 = face, 2 = edge, 3 =
corner**.

**Pass band** (gated, multi-rank):

- every face ghost with an owner is **bitwise** equal to the owner's value
  (`face_exact == face_ghosts`, `face_unfilled == 0`, `forward_max_err == 0.0`
  exactly, not "small");
- `outside_writes == 0` — a ghost with no owner (outside the global domain) must
  still hold the poison value, i.e. the exchange wrote nothing outside its plan;
- `reverse_mismatch == 0` — `halo_exchange_reverse_all` must have accumulated
  into each interior cell exactly one neighbour contribution per link that sends
  it, compared against an expectation built with the identical floating-point
  operation sequence so the comparison stays exact;
- single rank: the plan is `is_serial()`, no ghost has an owner, nothing was
  written.

**Recorded, not gated:** edge and corner ghosts. `crates/field_core/src/halo.rs`
documents the `UniformMesh` plan as face-only — six axis slabs, no diagonal
neighbours. This bench *measures* that rather than assuming it, and reports how
many edge/corner ghosts have an owner elsewhere in the domain and how many were
filled. The sweep fails if the ladder stops probing them (a vacuous test is a
failure) but does not fail if the limitation is ever lifted; it prints a note
telling you to update the ledger instead.

**Honest weaknesses.**

- The oracle is a function of the global index, which the bench computes itself.
  It is *not* independent of FIELD's indexing convention — it is independent of
  FIELD's *communication*, which is what is under test. A systematically wrong
  global offset that both the mesh and the oracle shared would pass; the
  `parity` gate's centroid check and the advection gate's cross-decomposition
  comparison are what cover that.
- `ng` is probed to 3 and to the widest value the thinnest rank can carry, but
  the limit itself is not enforced by the substrate: if `ng` exceeds a rank's
  interior extent, `build_halo_plan` happily packs indices that land in the
  *ghost* band and sends them as owned data, silently. The bench skips those
  cases rather than triggering the corruption, and this is filed as a follow-up.
- Only `f64` and `[f64; 3]` columns are exchanged. `bool` and struct `Component`
  columns go through the same packing code, but are not exercised here.

## Gate 3 — partition invariance (`advect`)

**Tier:** decomposition invariance (bitwise).

N steps (40 by default) of deterministic linear advection with a sign-mixed
velocity `(0.7, −0.45, 0.3)` and a fixed `dt` (CFL ≈ 0.29, asserted < 1), using
sign-aware donor-cell upwinding — so **both** the low-side and the high-side
halo faces are read every step. Physical-domain boundaries use a zero-gradient
copy from the nearest interior cell *along that axis*, which is always owned by
the same rank, so the boundary value is identical for every decomposition. The
spacing comes from the config (`(hi − lo) / n`), not from
`StructuredMesh::spacing`, deliberately: see the geometry note below.

After the last step rank 0 gathers the global interior field in global `(i,j,k)`
order and reduces it to an FNV-1a digest of the raw little-endian IEEE-754
bytes; `--out` also writes those bytes.

**Pass band:** the digest, and the raw bytes, must be **identical** to the
single-rank run for every entry in the ladder. Not "agree to 14 digits" —
identical. The sweep additionally reports how many cells differ and the maximum
`|Δ|` when they do not.

**Why bitwise is the right band here, and not luck.** Each cell's update is a
fixed expression over values that the halo delivers as exact copies, with no
global reduction anywhere in the loop (`dt` is a constant, not a CFL-derived
all-reduce). So a cell's arithmetic does not depend on which rank owns it, and
anything weaker than bitwise equality would be hiding a defect.

**Honest weaknesses.**

- The stencil is first-order donor-cell and reads only axis neighbours at
  distance one. That is exactly what the face-only halo supports — which means
  this gate **cannot** detect the missing diagonal ghosts, and a real MUSCL or
  mixed-derivative scheme is not covered by it. Gate 2 is what measures that.
- Bitwise invariance is a statement about this machine and this binary. Compare
  digests only within one run of the sweep, never across machines or
  architectures: the aarch64 Macs and x86-64 Linux can differ in the last bits
  of `sin`/`cos` and under FMA contraction.
- No reduction, no I/O and no restart participates, so the gate says nothing
  about reproducibility of a run that does any of those. FIELD still has no
  determinism or restart gate at all.
- 40 steps on a 26 × 15 × 9 grid is small. It is enough for the upwind stencil
  to have swept information across every rank seam several times, but it is a
  correctness probe, not a stress test.

## Gate 4 — AMR transfer conservation (`amr`, serial)

**Tier:** exact identity.

Three cases, all checking the same four identities:

| identity | meaning |
|---|---|
| `restrict_integral_rel` | `Σ V_c u_c` is preserved by restriction (fine → coarse) |
| `prolong_integral_rel` | and by prolongation (coarse → fine) |
| `rpx_max_abs` | `R(P(x)) = x` on every populated coarse cell |
| `adjoint_rel` | `⟨P x, y⟩_fine = ⟨x, R y⟩_coarse` under the **volume-weighted** inner products — i.e. `R` is the adjoint of `P` |

- **`forest_jump`** — `field_amr::ForestMesh`: a genuine refinement jump, a 6 × 5
  × 4 coarse base grid with three interior cells split `2×2×2`, so coarse and
  fine leaves coexist and the transfer crosses a real coarse/fine interface. Its
  `restrict_to_base` is volume-weighted.
- **`hierarchy_uniform`** — `field_core::MeshHierarchy`, the uniform 2:1
  multigrid ladder (24 × 16 × 8, three levels), with equal child volumes.
- **`hierarchy_stretch_1.12`** — the same ladder with geometrically stretched y
  edges, so a coarse cell's two children have *unequal* volumes.

**Pass band:** all four identities `≤ 1e-13` relative for `forest_jump` and
`hierarchy_uniform`. The leaf → parent map the bench uses for the forest case is
recovered geometrically (`ForestMesh` keeps it private) and is itself checked:
`restrict(1) == 1` on every populated base cell, and the summed leaf volumes must
tile the ghost-inclusive base grid to `1e-12`.

**Recorded, not gated:** `hierarchy_stretch_1.12`. See the measured results.

**Honest weaknesses.**

- This is a **self-consistent** check in the strict sense: both operators and the
  volumes come from FIELD, so it confirms an internal algebraic identity, not
  agreement with an outside reference. It is still sharp — the identities are
  exact in closed form and nothing about them was fitted — but it is not
  validation.
- It is **serial**. Both transfer operators are rank-local by construction
  (`hierarchy.rs` says so explicitly: cross-rank coarsening is out of scope), so
  there is nothing multi-rank here to gate, and a future genuinely distributed
  coarsening would need a new gate.
- `field_amr::ForestMesh` is a two-level, statically refined, single-rank
  demonstrator. Dynamic regridding and p4est-backed forests are not covered.
- Conservation is checked on the *interior*; the ghost band's contribution is
  excluded on both levels rather than being separately verified.

## What this bench does not cover

- The p4est `ForestMesh` cross-rank path — that is
  `examples/p4est_crossrank_halo`, which this bench deliberately does not
  duplicate.
- `PartitionDirectory` ownership queries under MPI (still asserted only
  serially).
- Any physics. Every field here is a substrate column with an analytic value;
  nothing in this directory knows what a flux or an equation of state is.
- Performance. No timing is reported, because nothing here is a timing claim.

---

## Measured results

**What was run, and where.** `python3 examples/bench_halo_partition/sweep.py`,
on **2026-12-05**, on **three** hosts across **two** architectures:

| host | arch | MPI | result | digest |
|---|---|---|---|---|
| mini-2 (`Elizabeths-Mac-Mini-2`, Apple M6), via `~/projects/fleet/bin/mac-run` | `aarch64-apple-darwin` | OpenMPI 5.0.11 | exit `0`, `ALL CHECKS PASSED` | `01fa499138cb92c0` |
| mini-1 (`Elizabeths-Mac-Mini`, Apple M6), via `~/projects/fleet/bin/mac-run` | `aarch64-apple-darwin` | OpenMPI 5.0.11 | exit `0`, `ALL CHECKS PASSED` | `01fa499138cb92c0` |
| elizabeth-hpc, `build` queue | `x86_64-unknown-linux-gnu` | OpenMPI (system) | exit `0`, `ALL CHECKS PASSED` | `cc45a2eebc24d3f4` |
| GitHub Actions `ubuntu-24.04`, run [47463860888](https://github.com/SueHeir/field/actions/runs/47463860888) | `x86_64-unknown-linux-gnu` | OpenMPI 4.1.6, over-subscribed to 8 ranks on 4 cores | exit `0`, `ALL CHECKS PASSED` | `cc45a2eebc24d3f4` |

`sweep.py` prints `ALL CHECKS PASSED` as its last line and exits `0`; it prints
no `SWEEP_EXIT` token of its own, so grep for that line, not for an exit-code
label. The mini-1 row is an independent re-run (different host, same arch) that
reproduced every number in this file, including the committed figure byte for
byte.

All 11 decompositions agree with the single-rank run on **each** host; the two
*architectures* disagree with each other on the digest value, which is the
`sin`/`cos` and FMA difference the band is explicitly scoped to exclude. Within
an architecture the digest is stable across machines *and* across MPI
implementations: the two Macs agree exactly with each other on OpenMPI 5.0.11,
and elizabeth-hpc agrees exactly with the GitHub runner — different CPUs,
OpenMPI 5.0.x versus 4.1.6, and over-subscribed versus not. Every other number
below — ghost counts, `forward_max_err`, the AMR identities, the geometry
deviations — is identical on all four, and `plots/halo_partition.svg`
regenerates **byte-identically** (`sha256
5389ed3cc70b88c65633f9ce5971af681e02d0bec470aab8483dc8e9fcc360ac`) on the three
hosts where it was checked against the committed file.
The figure therefore deliberately does **not** draw the digest value; it draws
how many decompositions agree. No timing is claimed.

| gate | tier | result | band | status |
|---|---|---|---|---|
| plugin parity | API contract | 4 rank counts (2, 3, 4, 8), `bad_ranks = 0` on all | exact equality of process grid, extent, dims, centroid, and every halo index list | **PASS** |
| halo exactness | exact identity, bitwise | 64 (decomposition × `ng`) cases; **138,384** face ghosts with an owner, **all** bitwise exact; `forward_max_err = 0.0`; `outside_writes = 0`; `reverse_mismatch = 0`; `spacing_max_dev = 0` | exact `0.0`, not a tolerance | **PASS** |
| partition invariance | decomposition invariance, bitwise | 11 decompositions at 1/2/3/4/6/8 ranks, all digest `01fa499138cb92c0` after 40 steps; 0 cells differ | identical bytes to the single-rank run | **PASS** |
| AMR transfer | exact identity | `forest_jump`: `0.0`, `0.0`, `8.9e-16`, `0.0`. `hierarchy_uniform`: `1.0e-15`, `2.0e-15`, `1.8e-15`, `1.1e-15` | ≤ `1e-13` relative | **PASS** |

### Halo exactness, per case

`face_exact == face_ghosts` in every row, and `forward_max_err` is exactly `0.0`
in every row. Counts are summed over the whole communicator.

| ranks | process grid | thinnest extent | `ng` run | face ghosts (ng=1/2/3) | edge ghosts | corner ghosts |
|---:|---|---:|---|---|---:|---:|
| 1 | `1,1,1` | 9 | 1,2,3 | 0 / 0 / 0 (plan is `is_serial`) | 0 | 0 |
| 2 | `2,1,1` | 9 | 1,2,3 | 270 / 540 / 810 | 0 | 0 |
| 3 | `3,1,1` | 8 | 1,2,3 | 540 / 1080 / 1620 | 0 | 0 |
| 4 | `2,2,1` | 7 | 1,2,3 | 738 / 1476 / 2214 | 36 / 144 / 324 | 0 |
| 6 | `3,2,1` | 7 | 1,2,3 | 1008 / 2016 / 3024 | 72 / 288 / 648 | 0 |
| 8 | `4,2,1` | 6 | 1,2,3 | 1278 / 2556 / 3834 | 108 / 432 / 972 | 0 |
| 4 | `1,4,1` | 3 | 1,2,3 | 1404 / 2808 / 4212 | 0 | 0 |
| 4 | `1,1,4` | 2 | 1,2 (**ng=3 skipped**) | 2340 / 4680 / — | 0 | 0 |
| 6 | `1,3,2` | 4 | 1,2,3 | 1716 / 3432 / 5148 | 208 / 832 / 1872 | 0 |
| 8 | `2,2,2` | 4 | 1,2,3 | 1518 / 3036 / 4554 | 200 / 800 / 1800 | **8 / 64 / 216** |
| 8 | `8,1,1` | 3 | 1,2,3 (**ng = extent, the widest possible**) | 1890 / 3780 / 5670 | 0 | 0 |

The `1,1,4` row is the skip path in action: the thinnest rank owns 2 of the 9
z cells, so `ng = 3` would require `build_halo_plan` to pack 3 interior layers
from a 2-cell rank. The decision is taken collectively (an `all_reduce_min` over
the local extents) — if one rank skipped a case and another did not, the
reductions that follow would mismatch and hang.

### Recorded limitation 1 — no edge or corner ghost is ever filled

**18,048** edge/corner ghosts across the ladder have an owner elsewhere in the
global domain. **Zero** were filled: `edge_filled = 0` and `corner_filled = 0` in
every row.

This is the documented design of `crates/field_core/src/halo.rs` ("A
`UniformMesh` plan exchanges only the six axis-face slabs, not corner/edge
(diagonal) ghosts"), and it is sufficient for face-flux FVM and for separable
stencils. The bench's contribution is to make it a **measured, non-vacuous**
fact: 18,048 diagonal ghosts, every one of them stale, including corner ghosts
(only the forced `2,2,2` decomposition produces any — the auto decomposition at
8 ranks is `4,2,1`, which has no corners at all, so an unforced ladder would
never have probed them).

**Consequence for a consumer:** a scheme that reads a diagonal ghost — a mixed
derivative `∂²/∂x∂y`, trilinear sampling that straddles a subdomain corner, an
IBM image point, a 27-point stencil — is **not safe under MPI on this
substrate**, and the failure is silent (the ghost holds whatever was there
before, not a NaN).

### Recorded limitation 2 — ghost-band geometry is rank-dependent

A ghost cell's own `FvMesh::cell_centroid` differs from what its owner computes
for the same global cell by:

| cell edges | max deviation | relative to a cell width |
|---|---:|---|
| uniform | `2.220e-16` | ~4e-15 cells (last bits) |
| y stretched, ratio 1.12 | `4.037e-02` | **~0.8 of a nominal 0.05 cell** |

`UniformMesh::from_config_decomposed` builds the ghost band's cell edges by
*extrapolating* the local spacing (`interior_edges[0] − k·d_left`) rather than by
slicing the global edge array. On a uniform grid that is right to within a
rounding step. On a stretched grid the extrapolation is linear while the real
grid is geometric, so a ghost cell is placed at materially the wrong position —
and the deviation grows with `ng` (`2.7e-3` at `ng=1`, `1.1e-2` at `ng=2`,
`2.6e-2` at `ng=3` for `2,2,1`). The **interior** spacing is exact everywhere
(`spacing_max_dev == 0`, gated).

Everything this bench exchanges is still bitwise exact, because the oracle is a
function of the global cell *index*. But a physics tier that derives a quantity
from a ghost cell's centroid or spacing — a viscous stress with non-uniform
spacing, a gradient reconstruction, an interpolation — would **not** inherit the
partition invariance that gate 3 establishes, on a stretched grid. Filed as a
follow-up; FIELD's stretching support is y/z-only and `dev_field_efvm`'s current
cases are uniform, so this is latent rather than active.

### Recorded defect — `MeshHierarchy::restrict` is not volume-weighted

| case | `restrict_integral_rel` | `prolong_integral_rel` | `rpx_max_abs` | `adjoint_rel` |
|---|---:|---:|---:|---:|
| `forest_jump` (field_amr, real refinement jump) | `0.0` | `0.0` | `8.9e-16` | `0.0` |
| `hierarchy_uniform` (equal child volumes) | `1.0e-15` | `2.0e-15` | `1.8e-15` | `1.1e-15` |
| `hierarchy_stretch_1.12` (unequal children) | **`2.09e-04`** | `3.6e-16` | `1.8e-15` | **`4.36e-04`** |

`crates/field_core/src/hierarchy.rs` documents its restriction as "the finite-
volume / cell-centered full-weighting restriction (a volume-weighted mean; with
equal child volumes it is the plain mean)". The implementation is the plain
arithmetic mean **unconditionally** (`acc / count`). With equal child volumes
that is the same thing, which is why `hierarchy_uniform` is clean. With unequal
children it is not: the cell integral is lost at the `2e-4` level and `R` stops
being the adjoint of `P`. `field_amr::ForestMesh::restrict_to_base`, which really
is volume-weighted, is **exactly** `0.0` on the same two identities across a real
refinement jump — so the correct operator already exists in the repo, one crate
over.

This is reported, not fixed: this goal is `examples/`-only. It is filed as a
follow-up. Note that a stretched-grid geometric multigrid is not currently used
by anything in the stack, so like the geometry deviation this is latent.

### Caveats on the whole bench

- **Bitwise claims are per-machine.** The same ladder on elizabeth-hpc
  (x86-64 Linux) is internally consistent too, but produces digest
  `cc45a2eebc24d3f4` rather than `01fa499138cb92c0` — `sin`/`cos` and FMA
  contraction differ. Compare digests only within one sweep. The halo and AMR
  gates are machine-independent, because an exact copy is an exact copy and the
  AMR bands are relative.
- **Two gates share an oracle with the code under test.** The halo oracle
  reproduces `UniformMesh`'s own centre expression, and the AMR identities use
  FIELD's own volumes. Gate 3 (cross-decomposition identity) is the one check
  here with no shared oracle at all.
- **No physics, no performance, no restart.** FIELD still has no determinism or
  restart gate; this bench's digest is a cross-decomposition comparison inside a
  single sweep, not a recorded golden value.
- **CI runs the ladder over-subscribed.** The gate runs on every push and PR,
  but on 4 cores, so 3-, 4-, 6- and 8-rank rungs share cores there. The
  arrangement where each rank has a core of its own is measured only by hand,
  on the Macs and on elizabeth-hpc. That affects nothing numerical — the digest
  came out identical on the runner and on elizabeth-hpc — but a defect that
  needs genuine concurrency to appear would not be reliably reproduced in CI.
