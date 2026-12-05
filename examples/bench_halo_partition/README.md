# bench_halo_partition — FIELD's MPI-correctness gate

Before this bench, FIELD's own `examples/VERIFICATION.md` described the
`UniformMesh` MPI path as **"a hole, not a gate"**:

> No test or example ever constructs a `UniformMesh` on more than one real rank
> and exchanges data through it, and `crates/field_core/src/halo.rs` contains
> **zero** `#[test]`s.

(That quote is the state before this directory existed; `halo.rs` has five unit
tests now, and `field_core` has 43.)

Every `dev_field_efvm` result rides on that path — the halo exchange and the
partitioning are what a decomposed CFD run *is*. This bench closes the hole with
five gates run over a rank ladder.

**Two of the limitations it measured are now fixed in the substrate, and gated
here.** The first revision of this bench recorded them:

1. **18,048 diagonal ghosts, never written** (50,488 on the present, deeper
   ladder). A `UniformMesh` halo plan exchanged only the six axis-face slabs, so
   every edge and corner ghost that had an owner elsewhere in the domain held
   stale data — with no error of any kind. `field_core` now has an opt-in 26-neighbour plan
   (`HaloTopology::Full26`), and this bench runs the whole ladder at **both**
   topologies: faces exact either way, diagonals exact only on the
   corner-complete plan. The 27-point partition-invariance gate below is the
   consumer-level proof, with the face-only run as its negative control.
2. **A ghost band wider than a rank's interior was packed anyway.** The plan
   packed send indices `ng + g` for `g in 0..ng`, which run off the end of the
   interior block into the *opposite* ghost band once `ng > n[dim]`, so a rank
   sent ghost cells to a neighbour as owned interior data — matching buffer
   sizes, no size mismatch, no warning. `UniformMesh::try_from_config_decomposed`
   now returns `HaloPlanError::GhostBandWiderThanInterior` instead. This bench
   used to **skip** those cases rather than trigger the corruption; it now runs
   them and gates the refusal, plus a 492-combination refusal matrix.

**A third defect, found later and in the same constructor, is now gated by a
`field_core` unit test rather than here.** `nx/ny/nz` come from user TOML, and a
`decomp` handed straight to `try_from_config_decomposed_with` can be finer than
the cell count, which leaves the trailing process-grid positions with no cells at
all. Either way the axis has no cell edges, and the local-array builder indexed
`[1]` and `[n_global - 1]` off a one-element edge array — an index panic with a
backtrace into substrate internals rather than a named error. It is now
`DecompositionError::ZeroCellAxis`, naming the axis, the global counts, the
process grid and the rank position. The `ng = 0` form was not even reachable by
the halo-plan refusal above — a zero-wide ghost band never mis-packs — so that
case used to build a silently degenerate zero-cell mesh. Making it a *named*
error meant giving the fallible constructors one error type:
`try_from_config_decomposed[_with]` now return `DecompositionError`, with the
halo refusal wrapped as `DecompositionError::HaloPlan(..)` so `halo.rs` stays the
single owner of that variant and its fields. `from_config_decomposed`'s panic
message is forwarded verbatim and is unchanged. This bench's refusal matrix never
splits an axis finer than its cell count (26x15x9 against at most 8 parts), so it
sees no `ZeroCellAxis` — and it now fails loudly if it ever does, which is the
guard that the matrix is still testing what it claims to.

**The limitation this README used to carry as open is closed.** The third
revision recorded one: the ghost band's *geometry* was extrapolated from the
local end spacing rather than sliced from the global edge array, so a ghost's
`cell_centroid` disagreed with its owner's by up to `1.6e-01` of a length unit
on a stretched grid (`3.2e-02` over the `ng <= 3` rows alone), growing with the
band width. `UniformMesh` now slices every ghost edge it can out of the global
edge array and extrapolates only outside the physical domain, where no owner
exists, so **every row of this ladder reports `ghost_geom_max_dev = 0.000e+00`,
uniform and stretched alike** — the sweep's own recorded-deviation note now
prints zeros. That landed in `field_core` as
`cfd-field-stretched-ghost-and-restriction-retry`, which also made
`MeshHierarchy::restrict` volume-weighted; `examples/VERIFICATION.md` records
both with before/after numbers. **This paragraph, and three other numbers
further down, were left stale by that change and are corrected in the
fourth-revision note under *Measured results*.**

### What changed in `field_core`

Every one of these is generic mesh-substrate machinery with no physics in it.

| item | what it is |
|---|---|
| `halo::HaloTopology` | `FaceOnly` (default, the historical plan) or `Full26` (corner-complete) |
| `halo::HaloPlan::topology` / `::covers_diagonals()` | a plan says which neighbour directions it covers, so a generic consumer can ask. A serial plan covers everything (it has no cross-rank ghost at all) |
| `halo::HaloPlan::require_diagonal_coverage(consumer)` | the "refuse loudly" guard: panics at setup, naming the consumer, rather than letting it read stale diagonals for a whole run |
| `halo::HaloPlanError::GhostBandWiderThanInterior` | the refusal, naming the axis, `ng`, this rank's extent and the neighbour that would have received the mis-packed data |
| `UniformMesh::try_from_config_decomposed[_with]` | fallible construction, returning `DecompositionError`; `from_config_decomposed` keeps its signature and panics with the same message |
| `uniform::DecompositionError::ZeroCellAxis` | the zero-cell-axis refusal, naming the axis, the global counts, the process grid and this rank's position |
| `uniform::DecompositionError::HaloPlan` | wraps `HaloPlanError` so one error type covers both ways a partition can be unbuildable; `Display` forwards verbatim |
| `UniformMeshConfig::geometric_edges` / `::geometric_y_edges` / `::geometric_z_edges` | the geometric boundary-layer stretch, once. Widths in a common ratio, total extent exact, far edge pinned, `ratio == 1.0` bitwise the uniform axis |
| `UniformMeshConfig::axis_edges` | the edge array for an axis exactly as the mesh will build it — explicit `y_edges`/`z_edges` when given, the uniform split otherwise |
| `UniformMeshConfig::snap_to_face` / `::snap_to_interior_face` / `FaceSnap` | snap a geometry feature onto the nearest (or nearest interior) cell face and report the displacement **in cells** |
| `UniformMeshPlugin::with_halo_topology` | the opt-in through the plugin stack. Deliberately *not* a `UniformMeshConfig`/TOML field: a scheme that reads diagonals needs them in every run, so a user should not be able to configure it wrongly — and adding a field to `UniformMeshConfig` would break every downstream struct literal (`dev_field_efvm` has 17 of them) |
| `field_p4est`'s plan | now *declares* `HaloTopology::Full26`, which is true of a `P8EST_CONNECT_FULL` ghost layer (`crates/field_p4est/csrc/shim.c`) |

The face-only plan is **byte-identical** to what it was: the generalised builder
emits the six face links in the same order, with the same index order inside each
link (a unit test pins that), and the 20 diagonal links are only appended when
`Full26` is asked for. Nothing that does not opt in sees any change — except that
a configuration which used to corrupt data silently now refuses to build.

**Who needs this besides CFD** (the FIELD rule: useful to more than one tier):
`dev_field_lbm`'s D3Q19/D3Q27 streaming sends populations diagonally across
subdomain corners — exactly the links that were never exchanged;
`dev_field_fem`'s mixed-derivative element stencils and `dev_couple_*`'s IBM
image points read the same corner data. None of them has adopted it yet (filed
as a follow-up); `dev_field_lbm` builds its mesh with
`UniformMeshPlugin::new(grid)` today, one builder call away from the fix.

## The bench is now a consumer, not the author

Three pieces of machinery this bench grew for itself are not benchmark code at
all — they are the substrate's own *verification* machinery, and three other
mesh tiers each need them and each hand-rolled a weaker version. They have been
promoted into FIELD, and this bench now calls the promoted APIs. Nothing in the
move is physics; every input is a mesh, a global index, or a closure.

| promoted to | API | what the bench used to keep locally |
|---|---|---|
| `field_core::invariance` | `gather_cells_to_root`, `digest_f64`, `GlobalFieldSummary`, `partition_digest`, `global_index` | the gather-to-rank-zero-in-global-index-order path out of `run_advect`, and the FNV-1a-style digest over raw IEEE-754 bytes |
| `field_core::uniform` | `extent_offset` | the base/remainder partition split, restated here *and* inside `UniformMesh::try_from_config_decomposed_with`. Now one copy, called by both |
| `field_core::verify` | `CellOracle`, `analytic_scalar`, `analytic_vec3`, `POISON`, `prefill_interior_and_poison`, `HaloGeometry`, `GhostClass`, `tally_ghosts`, `GhostTally`, `ghost_centroid_deviation`, `interior_spacing_deviation` | the whole halo verification harness: the `Oracle` and its `centre`, the two non-symmetric analytic fields, the poison prefill, and the ghost classifier that labels a ghost face / edge / corner by how many axes it lies outside the interior on |
| `field_transfer::identity` | `TransferIdentityCheck`, `Level`, `TransferIdentities`, `ParentGrid`, `recover_leaf_parents`, `verify_leaf_parent_map`, and (gate 6) `IdentityReduction`, `CommReduction`, `SerialReduction`, `verify_leaf_parent_map_reduced` | the AMR transfer identity checker (restriction and prolongation conserving the cell integral, `R(P(x)) == x`, the volume-weighted adjointness test) together with the geometric leaf-to-parent recovery and its `restrict(1) == 1` and volume-tiling self-checks |
| `field_core::uniform` | `UniformMeshConfig::geometric_edges`, `::geometric_y_edges`, `::geometric_z_edges`, `::axis_edges`, `::snap_to_face`, `::snap_to_interior_face`, `FaceSnap` | `global_edges`, the geometric-stretch edge generator this bench used for its stretched pass. It was the **fourth** copy of the same construction (two `field_core` test modules, this bench, and `dev_field_efvm`'s Blasius plate in the algebraically identical `e^{a j/n}` parameterisation). The promoted version is bitwise the one this bench had, including the `ratio == 1.0` early return, so the stretched rows and the AMR stretched row below are unchanged |

**The second consumers, named** — this is the FIELD rule ("useful for me, and
useful for someone else"), so each promoted piece has to be wanted by a tier
other than CFD:

- **`dev_field_lbm`** and **`dev_field_fem`** — their `VALIDATION.md` documents
  hand-rolled, *weaker* versions of this bench's digest: checksums agreeing to
  **14 digits** rather than bitwise. Routed through
  `field_core::invariance::partition_digest` those become bitwise gates with no
  change of intent, and the difference is not cosmetic — a one-cell-stale halo
  perturbs a smooth field by a quantity that is indistinguishable from round-off
  at step one. `dev_field_lbm`'s D3Q27 stream also needs exactly the edge/corner
  columns of `GhostTally`, because a face-only plan is *correct* with zero
  diagonal ghosts filled and *broken* for D3Q27 in the same breath.
- **`dev_soil_mpm`** — runs the same `UniformMesh` halo for its background grid
  and today has **no halo gate of its own at all**. Its grid momentum column is
  a `Fn(cell) -> f64` like any other, so `field_core::verify` applies unchanged.
- **`field_amr`'s own `ForestMesh`**, plus a future **conduction or
  material-response solver** — the consumers of the transfer identities. The
  forest's restriction already rides them here; a material-response solver
  coupled to the CFD tier will add its own level-to-level transfer and needs the
  same four facts checked, not a convergence study that a non-conservative
  restriction would pass.

`global_edges` has now moved too (the promotion candidate the previous revision
recorded and deferred): it is `UniformMeshConfig::geometric_edges`, with the
per-axis `geometric_y_edges` / `geometric_z_edges` forms that take `n` and the
bounds from the config instead of from the caller, so the `n + 1` length
assertion the mesh makes cannot be violated by a hand-rolled call. The bench's
two call sites are now one builder call each, and the two identical copies in
`field_core`'s own test modules are gone. **It is bitwise the same
construction** — same accumulation order, same far-edge pinning, same
`ratio == 1.0` early return — so every stretched row and the AMR stretched
residual below are unchanged, which is checked rather than asserted (see
*Measured results*).

Alongside it went the other half of the same job: `snap_to_face` /
`snap_to_interior_face`, the "a geometry feature must land on a mesh line"
guard. A cell-centred scheme can only put a feature it treats as a
discontinuity on a cell *face*, so a nominal coordinate that is not a face sits
up to half a cell from where the solver actually puts it with no error raised
anywhere. `FaceSnap` reports the face index, the exact face coordinate, and the
displacement **in cells** — the number a convergence study has to state, because
a feature can be exactly on a face at one resolution and half a cell off at the
next. `dev_field_efvm`'s Blasius plate measured that: an unsnapped leading edge
was ±1.8 % of `x` at its first station on one rung of its ladder and exactly 0
on two others, enough to drive the observed order of `delta*` negative.

One thing deliberately did **not** move: the digest **multiplier is kept
bit-identical** to the one this bench has always used — one hex digit longer than the canonical FNV-64 prime — and documented as
such in `field_core::invariance`, because the whole value of a bitwise gate is
that its reference numbers do not move. Every digest in this README is
unchanged.

```bash
python3 examples/bench_halo_partition/sweep.py     # builds, runs the ladder, regenerates the plot
```

It needs `mpirun` on `PATH` and nothing else — no numpy, no matplotlib (the
figure is hand-built SVG so it regenerates byte-identically). A single case can
be run directly:

```bash
cargo build --release -p bench_halo_partition
B=target/release/bench_halo_partition
C=examples/bench_halo_partition/config.toml
mpirun -np 8 $B parity  $C
mpirun -np 8 $B halo    $C --decomp 2,2,2 --stretch-y --topology full26
mpirun -np 8 $B advect  $C --decomp 2,2,2 --out /tmp/u.f64
mpirun -np 8 $B advect  $C --decomp 2,2,2 --stencil box27 --topology full26
$B amr    $C                                # serial; creates no communicator
mpirun -np 4 $B amrmpi $C                   # distributed AMR transfer identities
$B refuse $C                                # serial; the refusal matrix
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
| `4 z-pencil` | 4 | `1,1,4` | forced; the thin axis, which also makes `ng = 3` infeasible on three of the four ranks and so exercises the **refusal** path |
| `6 yz` | 6 | `1,3,2` | forced; x unsplit, so every ghost seam is transverse |
| `8 cube` | 8 | `2,2,2` | forced; **the only shape that creates corner ghosts** |
| `8 x-pencil` | 8 | `8,1,1` | forced; thinnest rank owns exactly 3 cells, so `ng = 3` is the **widest** ghost band a `UniformMesh` plan can carry there |

Each halo case runs at `ng ∈ {1, 2, 3}`, at **both** halo topologies
(`face_only`, `full26`), with uniform and with stretched y edges — plus two
`ng` values derived per decomposition from the communicator-wide thinnest
interior extent on a split axis:

- **`probe_widest`** — `ng = thinnest`, the **widest ghost band the plan can
  carry on every rank**, one layer below the refusal. At that width the send
  block is the rank's *entire* interior on that axis, so every index the packer
  emits sits at the edge of the legal range in both directions. This matters
  because the fixed ladder stops at 3 while a two-rank x split of this grid can
  carry **13**: without this row the deepest packing the exactness gate ever
  exercised would be three layers, whatever the decomposition allowed, and the
  "widest stencil `halo.rs` supports" claim would rest on `8,1,1` alone.
- **`probe_overwide`** — `ng = thinnest + 1`, which no rank can pack. The plan
  must refuse it on exactly the ranks that cannot carry it. A case where `ng`
  exceeds some rank's extent is no longer skipped: the refusal *is* the gated
  result.

The two probes bracket the limit from both sides, which is what makes the limit
itself a measurement rather than a restatement of the code. Reduced over the
communicator, not per rank: a per-rank ladder would put ranks into collectives
their neighbours never enter.

| ranks | process grid | widest legal `ng` | `ng` actually run |
|---:|---|---:|---|
| 1 | `1,1,1` | — (nothing split) | 1, 2, 3 |
| 2 | `2,1,1` | **13** | 1, 2, 3, **13**, 14ʀ |
| 3 | `3,1,1` | **8** | 1, 2, 3, **8**, 9ʀ |
| 4 | `2,2,1` | **7** | 1, 2, 3, **7**, 8ʀ |
| 6 | `3,2,1` | **7** | 1, 2, 3, **7**, 8ʀ |
| 8 | `4,2,1` | **6** | 1, 2, 3, **6**, 7ʀ |
| 4 | `1,4,1` | 3 | 1, 2, **3**, 4ʀ |
| 4 | `1,1,4` | 2 | 1, **2**, 3ʀ |
| 6 | `1,3,2` | **4** | 1, 2, 3, **4**, 5ʀ |
| 8 | `2,2,2` | **4** | 1, 2, 3, **4**, 5ʀ |
| 8 | `8,1,1` | 3 | 1, 2, **3**, 4ʀ |

Bold is the widest-legal row; `ʀ` is a refusal row. Three decompositions
(`1,4,1`, `1,1,4`, `8,1,1`) are thin enough that their widest legal band is
already in the fixed ladder, so no extra row is added — the probe recognises
that rather than duplicating it.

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
**`--features mpi_backend` is still built by no CI workflow**.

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

**Pass band** (gated, multi-rank), at `--topology face_only`:

- every face ghost with an owner is **bitwise** equal to the owner's value
  (`face_exact == face_ghosts`, `face_unfilled == 0`, `forward_max_err == 0.0`
  exactly, not "small");
- `edge_filled == 0` and `corner_filled == 0` — the face-only plan must still be
  face-only. This is now a *gate*, not a recorded limitation: if the default plan
  ever started filling diagonals, the `full26` gate below would be comparing two
  identical things and silently stop proving anything;
- `outside_writes == 0` — a ghost with no owner (outside the global domain) must
  still hold the poison value, i.e. the exchange wrote nothing outside its plan;
- `reverse_mismatch == 0` — `halo_exchange_reverse_all` must have accumulated
  into each interior cell exactly one neighbour contribution per link that sends
  it, compared against an expectation built with the identical floating-point
  operation sequence so the comparison stays exact;
- single rank: the plan is `is_serial()`, no ghost has an owner, nothing was
  written.

**Pass band at `--topology full26`:** everything above, **plus** every edge and
corner ghost with an owner is filled and bitwise exact
(`edge_filled == edge_exact == edge_ghosts`,
`corner_filled == corner_exact == corner_ghosts`). The `reverse_mismatch == 0`
check is doing extra work here: with 26 links instead of 6, a plan whose blocks
overlapped would double-count a reverse contribution, and the expectation is
built by summing over the plan's own links, so an overlapping plan fails it.

**Pass band on the widest legal band:** every multi-rank decomposition must have
produced a row at `ng = thinnest split-axis extent`; that row must be
**accepted** (the refusal rule and this probe must agree about where the limit
is) and must meet its topology's exactness band above; and the probe must
somewhere reach *deeper* than the fixed `ng_ladder` — if it never did, it would
be adding no coverage and the sweep says so and fails.

The sweep also fails if the ladder stops *probing* diagonals at either topology,
or stops reaching a decomposition with corner neighbours — a vacuous gate is a
failed gate.

**Pass band on an over-wide `ng` (a refusal row):** the number of ranks that got
`Err(GhostBandWiderThanInterior)` equals the number whose own interior extent is
smaller than `ng` on a split axis — no more, no fewer — and the row's
`legacy_ghost_sends` (how many cells the pre-refusal packing would have taken
from the opposite ghost band) is non-zero, so the row is genuinely probing the
defect. No data is exchanged on such a row: the decision to abandon the case is
taken from a reduction over all ranks, because a per-rank refusal would otherwise
leave some ranks in collectives that others never enter.

**Honest weaknesses.**

- The oracle is a function of the global index, which the bench computes itself.
  It is *not* independent of FIELD's indexing convention — it is independent of
  FIELD's *communication*, which is what is under test. A systematically wrong
  global offset that both the mesh and the oracle shared would pass; the
  `parity` gate's centroid check and the advection gate's cross-decomposition
  comparison are what cover that.
- The refusal rows prove the plan *refuses*, not that the old packing was wrong
  in the way described: once the refusal exists, the mis-packed indices can no
  longer be produced to be counted. `legacy_ghost_sends` is therefore computed
  from a restatement of the old packing formula (see `legacy_mispacked_sends`,
  which documents the derivation), not measured from a live wrong plan. What *is*
  measured directly is the invariant on every accepted plan: no `send_cells`
  index is a ghost and no `recv_cells` index is interior (gate 5).
- Only `f64` and `[f64; 3]` columns are exchanged. `bool` and struct `Component`
  columns go through the same packing code, but are not exercised here.
- The widest-band probe is bounded by the **thinnest** rank in the communicator,
  because a wider band is exactly what the refusal rule rejects. So "the widest
  band the plan supports" means the widest band it supports *for this
  decomposition*; a band that would be legal on the fat ranks and illegal on the
  thin ones is tested only as a refusal, never as an exchange. There is no
  absolute maximum `ng` in `halo.rs` to probe — the limit is a per-rank extent,
  which is why it is probed per decomposition.
- Deep bands on this grid mean the ghost band reaches the *immediate* neighbour
  and no further (`ng ≤ min extent` globally guarantees it). A halo plan that
  needed to hop two ranks — which `UniformMesh` cannot express — is therefore
  not a case this gate rules out.

## Gate 3 — partition invariance (`advect`), two stencils

**Tier:** decomposition invariance (bitwise).

This gate runs twice over the whole ladder:

| run | stencil | halo topology | what it establishes |
|---|---|---|---|
| `upwind` | sign-aware donor-cell, axis neighbours only | `face_only` | the face-only plan is enough for a separable stencil |
| `box27` | 27-point, reads **all 26** neighbours with D3Q27-style distance weights (face 1, edge ½, corner ¼) | `full26` | the corner-complete plan makes a diagonal-reading scheme partition-invariant |

plus one **negative control**: `box27` on a `face_only` plan at 8 ranks,
`2,2,2` — the only shape in the ladder with corner neighbours. That run must
**differ** from the serial result. Without it, "box27 is invariant on a full26
plan" could be true of a stencil that never actually reached a diagonal ghost,
and the whole diagonal story would be unfalsifiable. It is gated in the
*opposite* direction: the sweep fails if the face-only run reproduces serial.

The `box27` step is `u ← u + c·Σ_d w_d (u_{c+d} − u_c)` over the 26 directions in
a fixed order, with `c·Σw = 0.7 < 1` asserted for stability. A fixed direction
order means every cell's update is the same floating-point operation sequence
regardless of which rank owns it, which is what keeps the band bitwise.

### The `upwind` run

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

- The `upwind` stencil is first-order donor-cell and reads only axis neighbours
  at distance one, so it **cannot** detect a missing diagonal ghost — which is
  precisely why the `box27` run exists. Neither stencil is a real MUSCL
  reconstruction: `box27` proves that *a* 27-point scheme is now invariant, not
  that any particular physics is.
- `box27` is a relaxation with a fixed coefficient, not a physical model. It is
  chosen for the stencil *shape* (every one of the 26 neighbours, with non-equal
  weights so a mis-addressed diagonal cannot cancel), not for its dynamics.
- The negative control is a single decomposition. It shows the face-only plan is
  wrong for this stencil at `2,2,2`; it does not enumerate every shape where it
  would be wrong.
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

**Recorded, not gated:** `hierarchy_stretch_1.12`. It *was* FIELD's recorded
non-conservative case; `629ab09` ("the multigrid restriction actually
volume-weighted", merged before this revision) fixed it, and both sweeps run for
gate 6 below confirm it on two architectures: `restrict_integral_rel`
`6.025517e-16`, `adjoint_rel` `7.556895e-16`, agreeing to every digit with the
value `examples/VERIFICATION.md` already records for that fix. The row stays
un-gated — `sweep.py` reports the change loudly rather than failing on an
improvement — but the `2.09e-4` / `4.36e-4` figures further down this file are
from before that fix and are kept only as the dated record of the runs that
produced them.

**Honest weaknesses.**

- This is a **self-consistent** check in the strict sense: both operators and the
  volumes come from FIELD, so it confirms an internal algebraic identity, not
  agreement with an outside reference. It is still sharp — the identities are
  exact in closed form and nothing about them was fitted — but it is not
  validation.
- It is **serial**, and that was a hole, not merely a limitation: the four
  identities are sums over a whole level, so running the checker on a
  partitioned mesh would have gated rank 0's subdomain and reported PASS for a
  distributed solver that is not conservative at all. That is what **gate 6**
  below closes; this gate stays serial on purpose (one rank, no launcher), and
  now says so through the type system — it calls
  `TransferIdentityCheck::run_serial`, which is the unreduced path spelled out.
- The *operators* here are still rank-local by construction (`hierarchy.rs` says
  so explicitly: cross-rank coarsening is out of scope). Gate 6 distributes the
  *mesh*, one block per rank, which is the pattern a block-adaptive AMR solver
  actually runs; a transfer whose stencil crosses a rank boundary (cross-rank
  coarsening) is still not covered by either gate.
- `field_amr::ForestMesh` is a two-level, statically refined, single-rank
  demonstrator. Dynamic regridding and p4est-backed forests are not covered.
- Conservation is checked on the *interior*; the ghost band's contribution is
  excluded on both levels rather than being separately verified.

## Gate 5 — the halo-plan refusal matrix (`refuse`, serial)

**Tier:** API contract (negative control).

A plan packs `ng` interior layers per face, so it can only be built when every
axis the decomposition *splits* is at least `ng` cells deep **on this rank**.
That is a per-rank property: remainder partitions give ranks different extents,
so the same `(grid, ng)` is legal on one rank and illegal on its neighbour. Over
six process grids (`1,1,1`, `8,1,1`, `1,8,1`, `1,1,8`, `2,2,2`, `4,2,1`), every
rank of each, `ng ∈ 1..=6` and both topologies — 492 combinations — the bench
requires:

- `try_from_config_decomposed_with` returns
  `Err(GhostBandWiderThanInterior { axis, ng, extent, neighbor })` **exactly**
  when `ng` exceeds this rank's extent on a split axis, and `Ok` otherwise. The
  rule is restated independently in the bench rather than imported;
- the error names a real axis, this rank's real extent on it, a real neighbour
  rank, and an axis that is actually split;
- **the invariant the refusal protects**, on every accepted plan: no `send_cells`
  index is a ghost cell, no `recv_cells` index is an interior cell, and the two
  lists have equal length. This is checked on all 280 accepted plans, face-only
  and corner-complete, and it is the check that would have failed before the
  refusal existed.

**Pass band:** 0 disagreements out of 492, with both outcomes present (a matrix
that only ever refuses, or only ever accepts, is not testing the rule).

**Honest weaknesses.**

- Serial and launcher-free: it builds every rank's partition in one process
  rather than on a real communicator. That is legitimate because
  `from_config_decomposed` is a pure function of `(config, decomp, pos)` — gate 1
  is what establishes that the plugin path passes the same arguments — but it is
  not an MPI test. The *multi-rank* refusal behaviour is gate 2's refusal rows.
- `ng ∈ 1..=6` on a 26x15x9 grid. A much wider band, or a grid with a zero-cell
  rank, is not probed (`factor_decomposition` refuses the latter separately).
- A serial mesh with `ng` wider than its own interior is deliberately **accepted**
  (no neighbour, no link, nothing to mis-pack). That is a choice, not an
  oversight: refusing it would break single-rank runs with deep stencils on small
  grids.

## Gate 6 — the AMR transfer identities under MPI (`amrmpi`, 1 / 2 / 4 ranks)

**Tier:** exact identity, plus a falsification.

### The hole this closes

Gate 4 runs the four identities through `field_transfer::identity`, and every
one of them is a **sum over a whole level**: `Σ V_c (R u)_c` against
`Σ V_f u_f`, `⟨P x, y⟩_V` against `⟨x, R y⟩_V`. On a mesh partitioned across
ranks a rank can only form its own partial sum, and a ratio of partial sums is
the residual of a different, smaller problem — the subdomain that formed it. As
first landed, the checker computed exactly that and said PASS, so a distributed
AMR solver losing mass anywhere outside rank 0's block would have been gated
green.

Three changes close it, in `field_transfer::identity`:

- `IdentityReduction` — `sum_f64`, `max_f64`, `any`, `n_ranks`: the four
  reductions the identities need, with no mention of MPI, so a tier with its own
  communicator can implement it;
- `CommReduction` / `SerialReduction` — the `grass_mpi` all-reduce and the
  identity. `TransferIdentityCheck::run` now **takes** a reduction and
  all-reduces both integrals, both inner products and the `R(P(x))` maximum
  *before* any ratio is formed; the unreduced path has to be asked for by name
  (`run_serial`), so a distributed call site cannot get it by default;
- `verify_leaf_parent_map_reduced` — the same fix for the recovery's verdict.
  Its two self-checks are each correct per rank; `Ok(())` on rank 0 is not.

### The mesh, and the construction that falsifies the serial check

One `field_amr::ForestMesh` block per rank, slab-partitioned along x over a
global **8 × 5 × 4** base grid (`amr.mpi_base`), with the refined cell set keyed
on the *global* base index — so at 1, 2 and 4 ranks it is the **same mesh**:
**363** interior leaves and **29** refined base cells at every rank count, which
the sweep gates. Each rank recovers its own leaf → base map geometrically
(`ParentGrid` is per-rank, origin and all), and the gate requires the interior
parent volumes to all-reduce to the domain volume — the one statement that the
ranks' blocks tile the domain, which no rank-local check can make.

Two operator pairs run over that mesh:

| case | restriction | prolongation |
|---|---|---|
| `forest_slab` | `ForestMesh::restrict_to_base`, unmodified | `prolong_from_base` |
| `forest_slab_leaky` | the same, then **1/16 of every owned coarse value above the global x midpoint is thrown away** | `prolong_from_base` |

At more than one rank that damaged region belongs entirely to ranks other than
0, so rank 0's own subdomain is *exactly* conservative. The ghost ring is left
undamaged deliberately: a ghost is a copy a halo exchange would have brought
from its owner, this mode exchanges nothing, and leaving it alone keeps rank 0's
view of its own data completely clean — which is the point.

### Pass band

- `forest_slab`: all four **reduced** identities `≤ 1e-13`, at 1, 2 and 4 ranks;
  the recovery accepted both locally and collectively; interior parent volumes
  all-reducing to the domain volume within `1e-13` relative; and
  `comm_worst_spread == 0.0` **exactly** — every rank must receive the same
  residual, because an all-reduce hands every rank one result.
- `forest_slab_leaky` is gated as a **falsification**: the reduced check must
  report FAIL and the reduced recovery must reject it at every rank count; at 2
  and 4 ranks some rank's *unreduced* check must have reported PASS
  (`local_pass_somewhere=true`) and the unreduced verdict must vary between
  ranks (`serial_worst_spread > 0`), or the construction is not probing the hole;
  at 1 rank the unreduced check must **catch** it, since the defect is then
  inside the only rank's own subdomain.
- The reduced residual of the leaky case must agree across the rank ladder to
  `1e-9` relative: the size of the defect is a property of the construction, not
  of the decomposition. (Relative, not bitwise — it is a sum in a different order
  at each rank count.)

### Honest weaknesses

- Like gate 4 this is **self-consistent**: both operators and the volumes come
  from FIELD. The identities are exact algebra and nothing is fitted, but no
  outside reference is involved.
- The transfer is still **rank-local per block**: every leaf's parent is on the
  leaf's own rank. A transfer whose stencil crosses a rank boundary (cross-rank
  coarsening, a refinement patch straddling a seam) is not covered by this gate
  either — what is now covered is that the *identities* are global even when the
  mesh is not. Prolongation is never damaged in the leaky case, so the
  prolongation integral is a control, not a probe.
- The partition is a 1-D slab along x, and the ladder is 1/2/4 ranks: the x
  extent of the base grid must divide by the rank count so the mesh is the same
  mesh at each rung. No remainder partitions and no 2-D/3-D process grid here,
  unlike the `halo` and `advect` ladders.
- The reduction order of `MPI_Allreduce` is not specified, so the reduced
  residuals are **not** claimed to be bitwise reproducible across rank counts —
  only within the relative band above. At one rank the all-reduce is a copy, so
  the reduced numbers there are bit-identical to the serial ones, which is what
  keeps gate 4's committed values from moving.
- The defect injected is a smooth multiplicative loss. A defect that cancels in
  the global sum but is locally wrong (a conservative *mis-placement* of mass)
  is invisible to all four identities, reduced or not; that is a property of the
  identities, and gate 4's README section already says so.

## What this bench does not cover

- The p4est `ForestMesh` cross-rank path — that is
  `examples/p4est_crossrank_halo`, which this bench deliberately does not
  duplicate.
- `PartitionDirectory` ownership queries under MPI (still asserted only
  serially).
- Any physics. Every field here is a substrate column with an analytic value;
  nothing in this directory knows what a flux or an equation of state is. The
  27-point stencil is a stencil *shape*, not a lattice-Boltzmann collision.
- Periodic axes. `UniformMesh` has none, so no halo link ever wraps; a
  26-neighbour plan on a periodic grid (which a D3Q27 LBM would want) is
  untested because it is unimplemented.
- The cost of the corner-complete plan. It builds 26 links instead of 6 and
  moves more data; nothing here measures that, and no timing is claimed.
- Performance. No timing is reported, because nothing here is a timing claim.

---

## Measured results

**What was run, and where.** `python3 examples/bench_halo_partition/sweep.py`,
on **2026-12-05**, on **four** hosts across **two** architectures:

| host | arch | MPI | result | upwind digest | box27 digest |
|---|---|---|---|---|---|
| elizabeth-hpc (`build` queue) | `x86_64-unknown-linux-gnu` | OpenMPI (system) | `SWEEP_EXIT=0`, `ALL CHECKS PASSED`, 28 s wall (46 s when the example had to be recompiled) | `cc45a2eebc24d3f4` | `43036fef2c5774f6` |
| mini-1 (`Elizabeths-Mac-Mini`, Apple M6), via `~/projects/fleet/bin/mac-run` | `aarch64-apple-darwin` | OpenMPI 5.0.11 | `ALL CHECKS PASSED`, 7.27 s wall | `01fa499138cb92c0` | `0dadffa51ff61025` |
| mini-2 (`Elizabeths-Mac-Mini-2`, Apple M6), via `mac-run` | `aarch64-apple-darwin` | OpenMPI 5.0.11 | `SWEEP_EXIT=0`, `ALL CHECKS PASSED`, 6.35 s wall | `01fa499138cb92c0` | `0dadffa51ff61025` |
| GitHub Actions `ubuntu-24.04` (CI gate, 4 cores) | `x86_64-unknown-linux-gnu` | OpenMPI 4.1.6 | step green, `ALL CHECKS PASSED` (run **47474398474**) | `cc45a2eebc24d3f4` | `43036fef2c5774f6` |

**Re-run after the promotion (2026-12-05).** Switching the bench from its local
copies to `field_core::invariance`, `field_core::verify`,
`field_core::uniform::extent_offset` and `field_transfer::identity` changed
**nothing** in the output. The full ladder was re-run on three of the four hosts
above and every number in every table in this section reproduced exactly:

| host | result | upwind digest | box27 digest | AMR stretched row |
|---|---|---|---|---|
| elizabeth-hpc (`build` queue) | `SWEEP_EXIT=0`, `ALL CHECKS PASSED`; 50 s wall on the first run (a full release rebuild), 2× | `cc45a2eebc24d3f4` | `43036fef2c5774f6` | `2.093420e-4` / `4.355878e-4` |
| mini-1 (`Elizabeths-Mac-Mini`), via `mac-run` | `SWEEP_EXIT=0`, `ALL CHECKS PASSED`, 10 s wall end-to-end | `01fa499138cb92c0` | `0dadffa51ff61025` | `2.093420e-4` / `4.355878e-4` |
| mini-2 (`Elizabeths-Mac-Mini-2`), via `mac-run` | `SWEEP_EXIT=0`, `ALL CHECKS PASSED`, 20 s then 13 s wall end-to-end, 2× | `01fa499138cb92c0` | `0dadffa51ff61025` | `2.093420e-4` / `4.355878e-4` |

mini-1's figure is from the first of the two sweeps; between that run and the
committed tree the only change under `crates/` outside a doc comment is one line
inside a `#[cfg(test)]` unit test in `field_transfer`, which the bench binary
does not compile. elizabeth-hpc and mini-2 both re-ran on the committed tree.

The summary line is character-for-character the same on all three: *196 halo
cases (40 of them refused ghost bands, 40 at the widest legal band, deepest
ng=13), 50488 diagonal ghosts bitwise exact on full26 and 0 filled on face_only,
22 decomposition/stencil runs bitwise identical to serial, negative control
differs in 3510 cells, 492 refusal-matrix combinations, 3 AMR transfer cases, 4
plugin-parity rank counts.* `plots/halo_partition.svg` regenerated
byte-identically on elizabeth-hpc (`git status` clean afterwards, same
`sha256 6752a720…`). The two recorded limitations came back at their recorded
values: the stretched-hierarchy restriction residual `2.093420e-4` and its
adjointness residual `4.355878e-4`, which is the point of having moved the
identity checker rather than rewritten it — the *recorded non-conservative* case
is produced by exactly the code that produces the passing ones.

**Re-run for the geometric-edge promotion (2026-12-05, fourth revision).**
Replacing this bench's local `global_edges` with
`UniformMeshConfig::geometric_edges` / `::geometric_y_edges`, and routing the
refusal matrix through the new `DecompositionError`, changed **nothing** in the
output — and that is not asserted, it is *differenced*: the same `sweep.py` was
run on elizabeth-hpc on the pre-change tree (`73bb9ab`, extracted with
`git archive` into a scratch directory) and on this branch, and the two runs
agree line for line over all **308** emitted `PARITY` / `HALO` / `REFUSE` /
`ADVECT` / `AMR` / `RESULT` records plus every summary paragraph, including
`plots/halo_partition.svg` **byte for byte**.

| quantity | this branch | pre-change tree `73bb9ab` | committed in this README before |
|---|---|---|---|
| `SWEEP_EXIT` / last line | `0` / `ALL CHECKS PASSED` | `0` / `ALL CHECKS PASSED` | same |
| upwind digest | `cc45a2eebc24d3f4` | `cc45a2eebc24d3f4` | same |
| `box27` on `full26` digest | `43036fef2c5774f6` | `43036fef2c5774f6` | same |
| negative control digest | `6ae981b07bf5a8fd` | `6ae981b07bf5a8fd` | same |
| halo / refuse / advect / AMR / parity counts | 196 / 492 / 22 / 3 / 4 | 196 / 492 / 22 / 3 / 4 | same |
| diagonal ghosts, `full26` / `face_only` | 50488 / 0 | 50488 / 0 | same |
| widest legal band reached | `ng = 13` | `ng = 13` | same |
| AMR `hierarchy_stretch_1.12`, restrict / adjoint | `6.025517e-16` / `7.556895e-16` | `6.025517e-16` / `7.556895e-16` | **`2.093420e-4` / `4.355878e-4` — stale** |
| recorded ghost-geometry deviation, uniform / stretched | `0.000e+00` / `0.000e+00` | `0.000e+00` / `0.000e+00` | **`3.2e-02` / `1.6e-01` — stale** |
| `sha256` of `plots/halo_partition.svg` | `f1f94c4fb2bcd4cc787b71e9e8a5f2f8e0b8f3cb6124e002b6fea751f412e754` | **identical** | **`6752a720cc…` — stale** |

Re-run on **mini-2** (`Elizabeths-Mac-Mini-2`, Apple M6, `aarch64-apple-darwin`,
OpenMPI 5.0.11) through `mac-run`: `exit=0 host=mini-2 wall=13s`,
`SWEEP_EXIT=0`, `ALL CHECKS PASSED`, the same summary line, and all three
aarch64 digests exactly as committed — `01fa499138cb92c0` (upwind),
`0dadffa51ff61025` (`box27` on `full26`), `ce6296fb3790a7a2` (negative control).
`plots/halo_partition.svg` comes out **byte-identical to elizabeth-hpc's**, which
it can because the figure draws no digest. mini-1 was at its `mac-run` slot cap
for the whole window, so only one Mac was used.

The three "stale" entries are **not** a change made here. They are the
`cfd-field-stretched-ghost-and-restriction-retry` fix landing in `field_core`
without this README and the committed SVG being regenerated: the pre-change tree
reproduces the new numbers exactly, so the drift predates this branch. They are
corrected above and the figure is regenerated here, because a committed artefact
that the code no longer produces is worse than no artefact. `sweep.py` itself
still prints `RECORDED DEFECT CHANGED: the stretched-grid hierarchy now
conserves the cell integral … update examples/VERIFICATION.md and this README` —
it is *designed* not to fail on an improvement, and retiring that branch of it
(the recorded-defect constant it carries) is left as a follow-up rather than
folded into this change.

The historical tables above are left as they were: each records what a *past*
run produced, and the `2.093420e-4` / `4.355878e-4` and `sha256 6752a720…`
values in them were true of the tree those runs were made on.

Gate-wise this branch is green on elizabeth-hpc:
`cargo clippy --release -p field_core -p field_transfer -p bench_halo_partition
--all-targets -- -D warnings` → exit `0`;
`RUSTFLAGS='-D warnings' cargo build -p field_core -p field_amr -p field_derive
-p field_transfer --lib` (the `missing_docs` docs-coverage gate) → exit `0`;
`cargo test --release` → exit `0`, **110 passed, 0 failed, 7 ignored** (99 and
`field_core`'s 68 lib tests on `origin/main`; `field_core` now has 76 lib tests
and 11 doctests, 5 of them running), and
`P4EST_PREFIX=~/.local/p4est-validation cargo test --release --workspace` → exit
`0`, **114 passed, 0 failed, 8 ignored**. Downstream, a scratch `dev_field_efvm`
repointed at this branch builds all targets in release (exit 0) and passes
`validation/run.sh smoke` → `ALL VALIDATIONS PASSED (mode=smoke)`, exit 0, with
the MUSCL leg's fitted order `2.064`. The clippy gate needed one unrelated fix to be green at all: clippy
1.96 rejects a `&dyn Fn(..)` parameter in a `field_core` test helper under
`clippy::type_complexity`, and the pre-change tree fails that check identically
(`cargo clippy --release -p field_core --all-targets -- -D warnings` → exit
`101` on `73bb9ab`), so the gate's previously recorded `exit 0` predates the
current toolchain. A type alias fixes it; no behaviour changes. `main` had
already recorded this independently (`examples/VERIFICATION.md`, the
`auto/cfd-field-corner-ghost-halo-26` entry, "Two pre-existing failures this run
surfaced, and did not fix" — the other one being this very plot). That entry
also notes a **second** clippy lint that only the Macs' newer clippy 1.100.0
emits (`clippy::manual_slice_fill` in `field_core::operator`); it is **not**
fixed here, so the exit 0 above is elizabeth-hpc's toolchain only.

`sweep.py` prints `ALL CHECKS PASSED` as its last line and exits `0`; it prints
no `SWEEP_EXIT` token of its own, so grep for that line, not for an exit-code
label. The `SWEEP_EXIT=0` values above are `$?` echoed by the job that ran it —
on the queue job for elizabeth-hpc and in the remote command for mini-2. The
mini-1 figure is the sweep's own `ALL CHECKS PASSED` plus the fact that the
`&&`-chained command after it ran, which is only reachable on exit 0; that job's
own exit code was spoiled by a `git status` tacked onto the end of the remote
command, since `mac-run` does not upload `.git`.

**Every count below is identical on all four hosts** — including the CI runner,
where the 3-, 4-, 6- and 8-rank rungs run **over-subscribed** on 4 cores and
still reproduce elizabeth-hpc's digests bit for bit — and
`plots/halo_partition.svg` regenerated **byte-identically** on the three hosts
that were checked for it at the time
(`sha256 6752a720cc41dcac33983264b1441f43ed98bc943eadc44dd9310e3155770e77`;
the committed figure is now
`sha256 f1f94c4fb2bcd4cc787b71e9e8a5f2f8e0b8f3cb6124e002b6fea751f412e754`,
regenerated after the stretched-ghost/restriction fix moved the AMR stretched
row — see the fourth-revision note above) — the figure deliberately draws no
digest for that reason. The two *architectures*
disagree on the digest values, which is the `sin`/`cos` and FMA difference the
band is explicitly scoped to exclude; all four digests
(`cc45a2eebc24d3f4` / `43036fef2c5774f6` on x86-64, `01fa499138cb92c0` /
`0dadffa51ff61025` on aarch64) are **unchanged** from the previous revision of
this bench on the same hosts, so adding the widest-band rows changed nothing
about either trajectory — as it should not, since `ng` affects only how much
halo is exchanged, not the stencil.

### Gate 6 re-run (2026-12-05): the distributed AMR identities

`sweep.py` was run twice for this revision, once per architecture, and the two
agree on every number in this subsection:

| host | arch | MPI | result | upwind digest | box27 digest | plot `sha256` |
|---|---|---|---|---|---|---|
| mini-2 (`Elizabeths-Mac-Mini-2`, Apple M6), via `mac-run` | `aarch64-apple-darwin` | OpenMPI 5.0.11 | `SWEEP_EXIT=0`, `ALL CHECKS PASSED` | `01fa499138cb92c0` | `0dadffa51ff61025` | `f1f94c4f…`, i.e. the committed bytes |
| elizabeth-hpc (`build` queue) | `x86_64-unknown-linux-gnu` | OpenMPI (system) | `SWEEP_EXIT=0`, `ALL CHECKS PASSED` | `cc45a2eebc24d3f4` | `43036fef2c5774f6` | — |

**Both digest pairs are unchanged** from the tables above, as are all four
AMR-identity rows and every count in the summary line (196 halo cases, 50,488
diagonal ghosts, 3,510 negative-control cells, 492 refusal combinations, 3 serial
AMR cases, 4 parity rank counts). The summary line gains exactly one clause —
*6 distributed AMR transfer cases at 1/2/4 ranks* — and nothing else moved. The
committed figure is **byte-identical** before and after this change: mini-2's
sweep regenerated `sha256 f1f94c4f…`, which is exactly what is already committed
(`3d832b8` on `main` regenerated it from `6752a720…` when `629ab09`'s
restriction fix moved the `hierarchy_stretch_1.12` markers inside the band). No
panel was added for this gate, deliberately: the figure's content is then
unchanged by this change, and the new gate is reported in the output lines, the
tables above and `sweep.py`'s summary line instead (see the follow-up).

| case | ranks | reduced (`comm_*`) residuals: restrict / prolong / `R(P(x))` / adjoint | rank-0 unreduced `serial_worst` | verdicts (serial → comm) | status |
|---|---:|---|---|---|---|
| `forest_slab` | 1 | `4.0e-16`, `2.0e-15`, `8.9e-16`, `3.5e-16` | `2.0e-15` | PASS → PASS | **PASS** |
| `forest_slab` | 2 | `4.0e-16`, `4.0e-16`, `8.9e-16`, `1.7e-16` | `5.8e-16` | PASS → PASS | **PASS** |
| `forest_slab` | 4 | `0.0`, `4.0e-16`, `8.9e-16`, `3.5e-16` | `4.4e-16` | PASS → PASS | **PASS** |
| `forest_slab_leaky` | 1 | `4.633443e-2`, `4.0e-16`, `2.653775e-1`, `4.676507e-2` | `2.653775e-1` | FAIL → FAIL | **PASS** (caught) |
| `forest_slab_leaky` | 2 | `4.633443e-2`, `4.0e-16`, `2.653775e-1`, `4.676507e-2` | **`5.818329e-16`** | **PASS** → FAIL | **PASS** (false PASS exhibited) |
| `forest_slab_leaky` | 4 | `4.633443e-2`, `4.0e-16`, `2.653775e-1`, `4.676507e-2` | **`4.440892e-16`** | **PASS** → FAIL | **PASS** (false PASS exhibited) |

Read the last two rows as the whole point of this gate. The transfer is the
*same* transfer in all three leaky rows — it loses **4.63 %** of the cell
integral, has an `R(P(x))` error of **0.27** and is adjoint to its prolongation
only to **4.68 %** — and the all-reduced checker says so identically at 1, 2 and
4 ranks (`comm_worst_spread = 0.0` exactly in every row: every rank gets the same
bits). The *unreduced* checker reports `5.8e-16` at 2 ranks and `4.4e-16` at 4,
i.e. **PASS**, because the damaged half of the domain is owned by ranks rank 0
knows nothing about; `serial_worst_spread = 2.653775e-1` is the same verdict
disagreeing between ranks. At 1 rank it has nowhere to hide and the two paths
agree to the last bit — which is also why gate 4's committed numbers do not move.

The recovery behaves the same way: at 2 and 4 ranks `recovery_local_ok=true` on
rank 0 while `recovery_comm_ok=false`, so `restrict(1) != 1` on a rank 0 cannot
see is caught only by `verify_leaf_parent_map_reduced`. The mesh is identical at
every rank count (**363** interior leaves, **29** refined base cells, interior
parent volumes all-reducing to the domain volume within `1.5e-15`), which the
sweep gates so that the comparison across the ladder stays honest.

| gate | tier | result | band | status |
|---|---|---|---|---|
| plugin parity | API contract | 4 rank counts (2, 3, 4, 8), `bad_ranks = 0` on all | exact equality of process grid, extent, dims, centroid, and every halo index list | **PASS** |
| halo exactness, `face_only` | exact identity, bitwise | 98 (decomposition × `ng` × stretch) rows, 20 of them refusal rows; **219,696** face ghosts with an owner, all bitwise exact; `forward_max_err = 0.0`; `edge_filled = corner_filled = 0`; `outside_writes = 0`; `reverse_mismatch = 0` | exact `0.0`, not a tolerance | **PASS** |
| halo exactness, `full26` | exact identity, bitwise | 98 rows, 20 of them refusal rows; the same 219,696 face ghosts **plus all 50,488 edge and corner ghosts** (48,888 edge + 1,600 corner), every one filled and bitwise exact; `reverse_mismatch = 0` with 26 links | exact `0.0` | **PASS** |
| widest legal ghost band | exact identity, bitwise | **40** rows at `ng =` the thinnest split-axis extent, reaching **`ng = 13`** against a fixed ladder that stops at 3; 220,872 face and 64,880 edge/corner ghosts exchanged at those widths, every one bitwise exact; every multi-rank decomposition probed, none refused | exact `0.0`; probe present on every multi-rank case and deeper than the fixed ladder somewhere | **PASS** |
| over-wide ghost band (ladder) | API contract | 40 rows; every one refused by exactly the ranks whose interior is too thin, avoiding **22,908** ghost-as-interior sends | `refused == refusal_expected > 0`, `legacy_ghost_sends > 0` | **PASS** |
| refusal matrix (`refuse`) | API contract, negative control | **492** (grid, rank, `ng`, topology) combinations: 212 refused, 280 accepted, **0** disagreements; the refused ones would have mis-packed **251,130** cells; no accepted plan sends a ghost or receives into an interior cell | 0 of 492 wrong, both outcomes present | **PASS** |
| partition invariance, `upwind` | decomposition invariance, bitwise | 11 decompositions at 1/2/3/4/6/8 ranks, all digest `cc45a2eebc24d3f4`, 0 cells differ | identical bytes to the single-rank run | **PASS** |
| partition invariance, `box27` on `full26` | decomposition invariance, bitwise | 11 decompositions, all digest `43036fef2c5774f6`, 0 cells differ | identical bytes to the single-rank run | **PASS** |
| negative control: `box27` on `face_only` | falsification | 8 ranks at `2,2,2`: **3,510 of 3,510** cells differ from serial, max \|Δ\| = **2.034e+00** (digest `6ae981b07bf5a8fd` vs `43036fef2c5774f6` on x86-64; `ce6296fb3790a7a2` vs `0dadffa51ff61025` on aarch64) | must **differ** | **PASS** |
| AMR transfer | exact identity | `forest_jump`: `0.0`, `0.0`, `8.9e-16`, `0.0`. `hierarchy_uniform`: `1.0e-15`, `2.0e-15`, `1.8e-15`, `1.1e-15` | ≤ `1e-13` relative | **PASS** |
| AMR transfer under MPI, `forest_slab` | exact identity (reduced) | 1/2/4 ranks, all four reduced residuals ≤ `2.0e-15`; `comm_worst_spread = 0.0`; 363 interior leaves and 29 refined base cells at every rank count; interior parent volumes all-reduce to the domain volume within `1.5e-15` | ≤ `1e-13` relative, spread exactly `0.0` | **PASS** |
| AMR transfer under MPI, `forest_slab_leaky` | falsification | the same transfer, losing `4.633443e-2` of the integral where rank 0 cannot see it: rejected by the reduced check at 1, 2 and 4 ranks; reported as `5.8e-16` → **PASS** by the unreduced check at 2 ranks and `4.4e-16` → **PASS** at 4 | reduced must FAIL everywhere; unreduced must be fooled at >1 rank and must catch it at 1 | **PASS** |

### Diagonal ghosts: the defect, and the opt-in that fixes it

Summed over the whole ladder (both stretch passes, every `ng` in the table
above — the fixed `{1,2,3}` plus each decomposition's widest legal band):

| | edge + corner ghosts with an owner | filled | bitwise exact |
|---|---:|---:|---:|
| `HaloTopology::FaceOnly` (default) | 50,488 | **0** | 0 |
| `HaloTopology::Full26` (opt-in) | 50,488 | **50,488** | **50,488** |

Per decomposition, at `ng = 1 / 2 / 3` (uniform pass; the stretched pass is
identical in counts), with `full26`, and then at that decomposition's **widest
legal** band:

| ranks | process grid | edge ghosts filled, `ng = 1/2/3` | corner ghosts filled | widest `ng` | edge / corner there |
|---:|---|---|---|---:|---|
| 1 | `1,1,1` | 0 / 0 / 0 (plan is `is_serial`) | 0 | — | — |
| 2 | `2,1,1` | 0 (no diagonal neighbour exists) | 0 | 13 | 0 / 0 |
| 3 | `3,1,1` | 0 | 0 | 8 | 0 / 0 |
| 4 | `2,2,1` | 36 / 144 / 324 | 0 | 7 | **1,764** / 0 |
| 6 | `3,2,1` | 72 / 288 / 648 | 0 | 7 | **3,528** / 0 |
| 8 | `4,2,1` | 108 / 432 / 972 | 0 | 6 | **3,888** / 0 |
| 4 | `1,4,1` | 0 | 0 | 3 | 0 / 0 |
| 4 | `1,1,4` | 0 | 0 | 2 | 0 / 0 |
| 6 | `1,3,2` | 208 / 832 / 1872 | 0 | 4 | **3,328** / 0 |
| 8 | `2,2,2` | 200 / 800 / 1800 | **8 / 64 / 216** | 4 | **3,200** / **512** |
| 8 | `8,1,1` | 0 | 0 | 3 | 0 / 0 |

The widest-band column is where most of the 50,488 diagonal ghosts live: a
diagonal link carries `ng³` cells at a corner and `ng²·extent` along an edge, so
going from three layers to seven multiplies the corner payload by an order of
magnitude. A plan that got the diagonal *direction* right but mis-strided a deep
diagonal block would pass at `ng = 1` and fail here.

Only the forced `2,2,2` decomposition produces corner ghosts at all — the auto
decomposition at 8 ranks is `4,2,1`, which has none, so an unforced ladder would
never probe them. Every one of these was stale before this change, and is
bitwise exact now; with `face_only` every one of them is still stale, which is
what the first table's top row gates.

**The consumer-level consequence**, from the partition-invariance gate: a
27-point stencil run for 40 steps on 8 ranks at `2,2,2` is **bit-for-bit
identical** to the single-rank result on a `full26` plan, and **wrong in every
one of the 3,510 cells** (max \|Δ\| 2.034, ~13% of the field's range) on a
`face_only` plan. That is the silent corruption, measured end to end rather
than inferred from ghost counts.

### Over-wide ghost bands: refused, not mis-packed

The ladder's 40 refusal rows (10 decompositions × 2 topologies × 2 stretch
passes; the serial case has no split axis so it contributes none):

| ranks | process grid | thinnest extent on a split axis | `ng` probed | ranks that refused | cells the old packing would have mis-sent |
|---:|---|---:|---:|---:|---:|
| 2 | `2,1,1` | 13 | 14 | 2 of 2 | 270 |
| 3 | `3,1,1` | 8 | 9 | 1 of 3 | 135 |
| 4 | `2,2,1` | 7 | 8 | 2 of 4 | 234 |
| 6 | `3,2,1` | 7 | 8 | 3 of 6 | 234 |
| 8 | `4,2,1` | 6 | 7 | 4 of 8 | 405 |
| 4 | `1,4,1` | 3 | 4 | 1 of 4 | 234 |
| 4 | `1,1,4` | 2 | **3** | 3 of 4 | 1,950 |
| 6 | `1,3,2` | 4 | 5 | 3 of 6 | 390 |
| 8 | `2,2,2` | 4 | 5 | 4 of 8 | 390 |
| 8 | `8,1,1` | 3 | 4 | 6 of 8 | 1,485 |

The `1,1,4` row at `ng = 3` is the case the previous revision of this bench
**skipped**: the thinnest rank owns 2 of the 9 z cells, so three of the four
ranks would have had to pack 3 interior layers out of a 2-cell interior. It now
runs, and the three thin ranks refuse while the 3-cell rank builds its plan
normally — which is why the gate compares the refusal count to a per-rank
expectation rather than to "all ranks" or "no ranks".

Note how partial the refusals are: in 8 of the 10 rows only *some* ranks refuse.
A refusal is a local property of a rank's own extent, which is exactly why
`try_from_config_decomposed` returns a `Result` the caller can reduce rather than
panicking in place — and why the bench takes the decision to abandon a case from
a reduction over the whole communicator.

### Recorded limitation — ghost-band geometry is rank-dependent (FIXED 2026-12-05)

> **Superseded.** `UniformMesh` now slices the ghost band's cell edges out of the
> global edge array, so a ghost cell's geometry is *bitwise* its owner's and the
> deviations tabulated below are both `0.0`. Branch
> `auto/cfd-field-stretched-ghost-and-restriction-retry`; gated by
> `a_stretched_ghost_centroid_is_bitwise_what_its_owner_computes` in
> `crates/field_core/src/uniform.rs` and re-confirmed by this bench's own binary
> (`ghost_geom_max_dev = 0.000000e0` in all 30 stretched `halo` cases at 2/4/8
> ranks). **The numbers in this section, and in `plots/halo_partition.svg`, are
> pre-fix:** `sweep.py` was not re-run, because re-running it belongs to whoever
> owns this benchmark. See `examples/VERIFICATION.md`.


A ghost cell's own `FvMesh::cell_centroid` differs from what its owner computes
for the same global cell by:

| cell edges | max deviation, `ng ≤ 3` | max deviation over the whole ladder (`ng` to 13) | relative to a cell width |
|---|---:|---:|---|
| uniform | `2.220e-16` | `3.331e-16` | ~7e-15 cells (last bits) |
| y stretched, ratio 1.12 | `3.218e-02` | **`1.643e-01`** | **~3.3 of a nominal 0.05 cell** |

The widest-band rows make this limitation *worse*, as the mechanism predicts:
the extrapolation error accumulates per ghost layer, so a 13-layer band is off
by four times what a 3-layer band is. That is a sharper measurement of the same
defect, not a new one.

`UniformMesh::try_from_config_decomposed` builds the ghost band's cell edges by
*extrapolating* the local spacing (`interior_edges[0] − k·d_left`) rather than by
slicing the global edge array. On a uniform grid that is right to within a
rounding step. On a stretched grid the extrapolation is linear while the real
grid is geometric, so a ghost cell is placed at materially the wrong position,
and the deviation grows with `ng`. The **interior** spacing is exact everywhere
(`spacing_max_dev == 0`, gated). This is unaffected by the 26-neighbour plan: the
diagonal ghosts it now fills carry correct *values* and the same wrong
*geometry*. Filed as a follow-up; FIELD's stretching support is y/z-only and
`dev_field_efvm`'s current cases are uniform, so this is latent rather than
active.

### Recorded defect — `MeshHierarchy::restrict` is not volume-weighted (FIXED 2026-12-05)

> **Superseded.** `MeshHierarchy::restrict` now divides by the summed child
> volume rather than the child count, so on the `hierarchy_stretch_1.12` row
> below `restrict_integral_rel` is `6.025517e-16` (was `2.09e-04`) and
> `adjoint_rel` is `7.556895e-16` (was `4.36e-04`). Branch
> `auto/cfd-field-stretched-ghost-and-restriction-retry`; gated by
> `restriction_conserves_the_cell_integral_and_is_the_adjoint_of_prolongation` in
> `crates/field_core/src/hierarchy.rs` and re-confirmed by this bench's `amr`
> mode. **The table below, and the plot, are pre-fix** for the same reason as
> above.


| case | `restrict_integral_rel` | `prolong_integral_rel` | `rpx_max_abs` | `adjoint_rel` |
|---|---:|---:|---:|---:|
| `forest_jump` (field_amr, real refinement jump) | `0.0` | `0.0` | `8.9e-16` | `0.0` |
| `hierarchy_uniform` (equal child volumes) | `1.0e-15` | `2.0e-15` | `1.8e-15` | `1.1e-15` |
| `hierarchy_stretch_1.12` (unequal children) | **`2.09e-04`** | `3.6e-16` | `1.8e-15` | **`4.36e-04`** |

`crates/field_core/src/hierarchy.rs` documents its restriction as "the finite-
volume / cell-centered full-weighting restriction (a volume-weighted mean; with
equal child volumes it is the plain mean)". The implementation is the plain
arithmetic mean **unconditionally** (`acc / count`). With unequal children the
cell integral is lost at the `2e-4` level and `R` stops being the adjoint of `P`.
`field_amr::ForestMesh::restrict_to_base`, which really is volume-weighted, is
exactly `0.0` on the same two identities across a real refinement jump — so the
correct operator already exists in the repo, one crate over. Reported, not fixed:
out of scope for this change, and nothing in the stack currently runs a
stretched-grid geometric multigrid.

### Caveats on the whole bench

- **Bitwise digest claims are per-machine.** `sin`/`cos` and FMA contraction
  differ between x86-64 Linux and the aarch64 Macs. Compare digests only within
  one sweep. The halo, refusal and AMR gates are machine-independent, because an
  exact copy is an exact copy, a refusal is a decision about integers, and the
  AMR bands are relative.
- **The workspace test suite is a Linux measurement.** `cargo test --release
  --workspace` cannot run on either Mac at all: `field_p4est`'s build script
  needs a p4est install the Macs do not have (`p4est headers not found`,
  `crates/field_p4est/build.rs:43`). Only this sweep and the non-p4est crates'
  tests are reproduced there. Both Macs sat at 4/4 `mac-run` slots for ~25
  minutes before a slot freed, so a reviewer re-running this should expect to
  queue.
- **Two gates share an oracle with the code under test.** The halo oracle
  reproduces `UniformMesh`'s own centre expression, and the AMR identities use
  FIELD's own volumes. The partition-invariance gates (both stencils) and the
  negative control are the checks here with no shared oracle at all.
- **`legacy_ghost_sends` is arithmetic, not a measurement of a live wrong plan.**
  Once the refusal exists, the mis-packed indices cannot be produced to be
  counted; the figure restates the old packing formula. The invariant that the
  refusal protects *is* measured on all 280 accepted plans.
- **No physics, no performance, no restart.** FIELD still has no determinism or
  restart gate; this bench's digests are cross-decomposition comparisons inside a
  single sweep, not recorded golden values. The 26-neighbour plan's cost (26
  links instead of 6) is not measured.
