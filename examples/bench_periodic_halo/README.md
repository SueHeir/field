# bench_periodic_halo — FIELD's periodic rank-wrap halo gate

`field_core` could build adjacent-rank halo links but had **no periodic wrap**.
On every axis, the rank at the edge of the process grid had no neighbour across
that face, so its ghost band there lay outside the global domain and had no
owner anywhere. That is correct for a wall or an inflow and wrong for a periodic
axis, where the owner of the low-side ghost band is the rank at the far end of
the same axis.

The consequence was not a wrong number; it was that a periodic problem **could
not be decomposed at all**. Measured by the `dev_field_efvm` workers:

- `cfd_boundary::validate_periodic_mesh` refused any decomposed periodic mesh,
  which kept every periodic benchmark from running under MPI;
- `bench_vortex_order`'s rank gate was forced onto transmissive sides instead of
  the periodic sides the isentropic-vortex case actually has;
- `bench_verification`'s periodic momentum-conservation gate stayed serial-only
  at `1e-11` over 1000 steps, while the multi-rank mass check could only reach
  40 steps at `1e-10`.

`HaloPeriodicity` is the per-axis opt-in that supplies the missing links. This
directory is the end-to-end gate on it, over a real communicator.

## Why this is in the substrate, and who else needs it

The wrap is **pure index arithmetic on the process grid**: which rank owns the
block on the other side of a face, and whether that rank is this one. No
physics, no boundary condition, no flux. It is generic mesh-substrate machinery
of exactly the kind every mesh tier on FIELD needs and none of them can express
from outside, because the plan is built inside `UniformMesh`'s constructor.

Its named second consumer is **`dev_field_lbm`**, which needs periodic channels
under MPI — a D3Q19/D3Q27 stream reads all 26 neighbours, so a periodic LBM
channel needs the wrap to deliver edge and corner ghosts, not just faces.
**`dev_field_fem`** needs the same for periodic unit cells (its element
stencils read a diagonal ghost for a mixed derivative), and so does the future
conduction / material-response solver, whose representative-volume problems are
periodic in all three directions by construction.

## The three things that made this more than "one more neighbour direction"

These are the reasons the wrap is a substrate change and not a one-line
`rem_euclid`, and each of them has its own gate below.

1. **Self-wrap.** A periodic axis the process grid does not split
   (`decomp[axis] == 1` — the usual case for a periodic channel decomposed along
   its *other* axes, and the only case for a single-rank run) wraps onto this
   rank. That is not a message; it is a local copy, from this rank's interior
   layers on one side into its own ghost band on the other. Those blocks are
   `HaloPlan::local_copies` and never reach the communicator — which is also
   what keeps a single-rank periodic run working against
   `grass_mpi::SingleProcessComm`, whose point-to-point methods are
   `unreachable!` **by design** ("on one rank every neighbor *is* this rank, so
   callers must take their local-copy branch").
2. **Two — or four — links to the same peer.** With `decomp[axis] == 2` a rank's
   low and high neighbours on that axis are the *same* rank. With
   `HaloTopology::Full26` on a 2x2 grid, as many as four of a rank's links land
   on one peer. The exchange moves **untagged** buffers, which MPI matches by
   post order, so the two ends of a channel must enumerate it in the same
   relative order or they deliver each other's blocks. They do, because every
   producer sorts a rank's links on a key that is provably equal at the two ends
   of a link and injective over the links to one peer: the canonical direction
   pair, then the bitmask of axes the link wrapped on. (`off` and `-off`
   canonicalise to the same pair; and if this rank's `off` link left the grid on
   axis `a`, the peer's `-off` link leaves it on `a` too — see
   `uniform.rs::link_order_key` for the argument.) The sort is **skipped
   entirely** when no axis wraps, so a non-periodic plan's link order is
   byte-for-byte what it always was.
3. **The exchange is now one batch.** The per-link "`Isend` then *blocking*
   receive" pattern is no longer obviously deadlock-free once a rank can hold
   several links to one peer, so `halo_exchange_forward_all` and friends post
   every swap through `CommBackend::sendrecv_batch_f64_into` and wait on all of
   them. The same bytes move between the same cells in the same order; that
   method is what GRASS added for exactly this case, and its serial backend
   services it directly ("periodic self-exchange").

A wrapped face also stops being a **physical boundary**, so `for_each_face`
emits no `patch` there and no boundary condition is applied on top of the halo.
Getting that wrong would be worse than the original hole: a BC would overwrite
the owner's value with a plausible one.

## What a periodic ghost's *geometry* is, and why it is not gated to zero

A periodic ghost carries the owner's **values**, bitwise. It does **not** carry
the owner's **coordinates**, and must not: the cell one layer past the high end
of a periodic axis is the *image* of the cell at the low end, one period to the
right, and a solver differencing across it needs the image position or its
gradients are wrong by a domain length. `UniformMesh` extrapolates the
out-of-domain band's edges from the global end spacing, which is exactly that
image, so the wrap needed no geometry change at all.

The bench therefore **reports** `ghost_geom_max_dev` — the largest gap between a
periodic ghost's own centroid and its owner's — as a measurement that *should*
be non-zero, equal to the domain period on the longest wrapped axis
(`2.0` on this grid's x axis). It is not a gate and not a defect. The one real
caveat: on a *stretched* periodic axis the extrapolated image spacing is the end
cell's width repeated, not the far end's, so a stretched axis that is also
periodic has a ghost band whose widths are not its images' widths. A stretched
periodic axis is physically unusual (periodicity implies homogeneity); the
`periodic=xz` case below is the realistic shape, with the stretched y axis kept
walled.

## Relation to the in-process ladder test

`crates/field_core/tests/periodic_halo_ladder.rs` gates the **same ladder**
without a launcher: it builds every rank's mesh in one process and exchanges
through the plans alone, pairing the `k`-th link from `a` to `b` with the `k`-th
from `b` to `a` exactly as untagged post-order matching does.

Both are needed and neither subsumes the other:

| | in-process test | this bench |
|---|---|---|
| failure it can see | the two ends of a channel disagree on which block is which | that, plus MPI transport, buffer sizing, the batched `sendrecv` |
| failure it cannot see | a transport or buffer-size bug | a decomposition outside the launcher's rank ladder |
| cost | milliseconds, in `cargo test` | `mpirun` at six rank counts |

The in-process test is the one that runs on every `cargo test`; this bench is
what `sweep.py` runs.

## The ladder

| ranks | process grid | what it reaches that nothing else does |
|---|---|---|
| 1 | `1x1x1` | *no links at all* — every one of the 26 wraps is a local copy. The configuration the serial backend could not service as a message. |
| 2 | `2x1x1` | `decomp[x] == 2`: the low and high x neighbours are the **same rank**, so two links share one channel. |
| 3 | `3x1x1` | an odd grid; the x wrap is a genuine third party, not the rank's own other side. |
| 4 | `2x2x1` | two axes at `decomp == 2` at once; up to four links on one peer with `Full26`. |
| 6 | `3x2x1` | odd × even. |
| 8 | `4x2x1` | the auto grid at eight ranks. |
| 2 | `1x2x1` forced | a y pencil: x and z wraps are local copies, y is a message. |
| 4 | `1x4x1`, `1x1x4` forced | pencils on the other two axes. |
| 6 | `1x3x2` forced | no x split at all, so every x wrap is local. |
| 8 | `2x2x2` forced | all three axes split and all three wrapped — the only shape with wrapped **corner** channels. |
| 8 | `8x1x1` forced | the thinnest ranks on this grid own 3 x cells, so the widest legal ghost band is 3. |

Each rung runs at **both** halo topologies, with the stretched y axis on and
off, and for both periodicity cases (`all` = fully periodic box / unit cell,
`xz` = periodic in the homogeneous directions with physical y walls — the
wall-resolved channel `dev_field_lbm` and `dev_field_fem` actually need).

The grid is `26 x 15 x 9`: not a multiple of 2, 3 or 4 on any axis, so every
rung gives ranks **unequal** interior extents and the wrapped channels connect
blocks whose neighbours differ in size. A grid that divided evenly would hide a
whole class of offset error.

The `ng` ladder is `1, 2, 3` plus **the widest band the decomposition can
carry**, which with every axis periodic is the communicator-wide minimum
interior extent over all three axes (not just the split ones — a periodic axis
has a neighbour across it even unsplit). At that width the send block is the
rank's entire interior on the thinnest axis, so every index the packer emits
sits at the edge of the legal range. On one rank that is `ng = 9`.

## Gate 1 — halo exactness (`halo`)

Fill every interior cell from the mesh's **production** `FvMesh::cell_centroid`,
through a three-column registry store (a scalar, a 3-vector and a reverse-only
accumulator, so the exchange moves an interleaved multi-component payload),
poison every ghost with `field_core::verify::POISON`, exchange, and then classify
every ghost.

**Pass band — all exact bitwise equality, no tolerance:**

| quantity | band |
|---|---|
| `wrap_exact` / `wrap_ghosts` (ghosts only the wrap can own) | all of them, on a `full26` plan |
| `wrap_unfilled` | 0 on a `full26` plan; `exact + unfilled == wrap_ghosts` on `face_only` |
| `wrap_ghosts` | **> 0** on every row — a halo gate that exchanged nothing is the one way this kind of test lies |
| `face_exact` / `face_ghosts`, `face_unfilled` | all / 0 |
| `edge_exact`, `corner_exact` (`full26`) | all |
| `edge_filled`, `corner_filled` (`face_only`) | 0 — the documented limitation, measured |
| `forward_max_err` | exactly `0.0` |
| `outside_writes` | 0 |
| `reverse_mismatch` | 0 |
| `boundary_faces` | 0 for `periodic=all`; **> 0** for `periodic=xz` |
| `links` on one rank | 0, and `local_copies` > 0 |

`wrap_ghosts` is counted separately from the face/edge/corner totals on purpose:
the whole-plan tally cannot distinguish "the adjacent-rank links still work"
from "the wrap works", and the second is what this bench exists for. A ghost
counts as wrap-owned when it lies outside the global domain on *periodic axes
only* — exactly the set that had no owner before.

**Why bitwise comparison is legitimate.** Every expected value is a pure
function of a cell's **global integer index**, never of its floating-point
centroid. A periodic ghost's owner index is that index taken modulo the global
extent (`HaloGeometry::global_of` with the periodicity declared), so the owner
and the ghost's holder evaluate the identical expression on identical inputs and
`==` on `f64` is meaningful rather than a floating-point accident. Because the
interior is filled from the production geometry and compared against the oracle,
the same check also pins the owner's interior geometry.

The analytic fields (`verify::analytic_scalar` / `analytic_vec3`) have no
symmetry under an axis swap, a reflection or a sign flip, so a transposed,
mirrored or component-shifted index list cannot pass by coincidence — which
matters more here than anywhere else, because a periodic wrap *is* a large index
permutation.

**Reverse exchange across the wrap** is gated in the same row: set every cell
(interior and ghost) from the global oracle, so a wrapped ghost holds its
owner's value, then require each interior cell to have accumulated exactly one
contribution per block that sends to it — cross-rank links first, in link order,
then the self-owned periodic copies, in theirs. The expected value is built with
the identical floating-point operation sequence, so the comparison stays exact.

## Gate 2 — partition invariance (`relax`)

40 steps of a deterministic **fully periodic 27-point relaxation**, gathered to
rank 0 in global index order with `invariance::gather_cells_to_root`, reduced to
a 64-bit FNV-style digest of the raw little-endian IEEE-754 bytes.

**Pass band: the digest is *identical* at every rung.** Not "agrees to 14
digits" — identical, which is what makes it a real gate. A tolerance comparison
cannot distinguish a correct answer from one whose periodic ghost is a cell
stale: that perturbs the interior by something that looks like round-off at step
one and like physics by step a thousand.

The stencil reads all 26 neighbours, so this is also the gate that the wrap
delivers **edge and corner** periodic ghosts and not only faces, at the level a
consumer sees.

Determinism is the caller's, not the halo's: floating-point addition is not
associative, so an accumulation order that depended on the local index range
would move the digest for a correct reason and make the gate useless. The
`(di,dj,dk)` table is traversed in a fixed order on every rank and the weights
(`1`, `1/2`, `1/4` by distance class) are exact binary fractions. The initial
condition is a function of the global cell index, so it is identical on every
decomposition by construction.

The digest **value** is deliberately not drawn in the figure: `libm` and FMA
differ between x86-64 and aarch64, so a committed digest would make the plot
host-specific. What is gated is that every rung of one run agrees with rung one
of the same run, which is host-independent.

## Gate 3 — the controls

Three ways gates 1 and 2 could be green for the wrong reason, each ruled out:

1. **The wrap must change the answer.** The same 40-step relaxation with
   `--periodic none` must give a *different* digest. Without the wrap the cells
   at the domain edge relax against never-written ghosts instead of against
   their periodic images — the silent wrong answer a periodic run on an
   unwrapped halo gives, measured.
2. **The relaxation must move the field.** The `--steps 0` digest must differ
   from the 40-step one, or the invariance gate is comparing initial conditions.
3. **The wrap must own something.** `wrap_ghosts > 0` is gated on every row, and
   a single-rank periodic plan is required to have **zero** links and non-zero
   local copies, so "it passed because it did nothing" is not available.

The in-process ladder test adds a fourth: with the wrap off, the ghosts the wrap
owns are unowned and must stay poisoned, which is the positive control's mirror.

## Running it

```
python3 examples/bench_periodic_halo/sweep.py
```

Builds `--release`, runs the whole ladder under `mpirun`, regenerates
`plots/periodic_halo.svg`, prints every gate's verdict and exits non-zero on any
failure. Individual runs:

```
# halo exactness, 8 ranks on the all-split cube, fully periodic, stretched y
mpirun -np 8 target/release/bench_periodic_halo halo \
    examples/bench_periodic_halo/config.toml \
    --decomp 2,2,2 --periodic all --topology full26 --stretch-y

# the partition-invariance digest at one rank (the reference)
mpirun -np 1 target/release/bench_periodic_halo relax \
    examples/bench_periodic_halo/config.toml --periodic all --stretch-y

# the no-wrap control
mpirun -np 1 target/release/bench_periodic_halo relax \
    examples/bench_periodic_halo/config.toml --periodic none --stretch-y
```

## What this bench does not cover

Stated plainly, because a gate that oversells itself is worse than no gate:

- **It is not physics.** Nothing here solves a conservation law. The relaxation
  is a deterministic stencil chosen to be bit-reproducible and to read all 26
  neighbours; it is not a scheme anyone would use and its result is not compared
  against anything outside this repo. Both gates are *self-consistent* in
  `VERIFICATION.md`'s sense: the reference is produced by the construction under
  test, at a different decomposition.
- **It does not gate the refusal.** `ng` wider than a rank's interior on a
  periodic axis is refused (the self-wrap would pack out of the interior block
  into the opposite ghost band); that is gated by a `field_core` unit test and by
  `bench_halo_partition`'s 492-combination refusal matrix. Here, an over-wide
  row would measure nothing, so over-wide `ng` values are dropped from the
  ladder and the rows that remain only have to be self-consistent about whether
  they refused.
- **One rank and `AMR`.** The wrap is only implemented for `UniformMesh`.
  `field_amr::ForestMesh` and `field_p4est`'s forest mesh build their own plans
  and are untouched: a periodic forest is a separate piece of work (p4est has its
  own periodic connectivity, which is the right way to get it there).
- **No timing.** Nothing here is a performance measurement. The batched exchange
  should be *faster* than the per-link blocking form it replaces, because
  independent swaps now overlap, but this bench does not measure that and no
  speedup is claimed.
- **Stretched periodic axes.** Gated for *value* exactness and invariance, but
  as noted above, a stretched axis that is also periodic has a ghost band whose
  cell widths are the end cell's repeated rather than its images'. No consumer
  should want that; it is not a case the bench calls correct, only one it
  measures as index-exact.

## Measured results

Regenerate with `sweep.py`; the committed figure is
[`plots/periodic_halo.svg`](plots/periodic_halo.svg). The run that produced the
committed figure is recorded in `examples/VERIFICATION.md`, with the host, the
commit and the exit codes.

## The record comparators

`sweep.py` now diffs its own numbers, through `tools/benchcompare.py`, which is
the single implementation of two comparators several FIELD benchmarks were
writing for themselves.

**Recorded baseline — `results/` against its committed self.** Every run writes
`results/*.json` and then diffs it, field by field over the whole nested
record, against the copy committed at `HEAD`. This is the regression check that
needs no second committed directory: the committed records *are* the recorded
"before". It **refuses**, and fails the sweep, rather than reporting, when the
two sides are not comparable — a case added or dropped, a field added or
dropped at any depth, a changed sample count, or a case pair whose declared
target differs. Comparing the intersection instead would mean that deleting a
case from the baseline made the check easier.

**Cross-architecture — `results/` against `results_arm64/`.** `results/` is
x86-64 Linux, the platform CI gates on; `results_arm64/` is the same cases on
aarch64 Darwin (a Mac mini). Reported, **never gated**: a last-bit difference
from FMA contraction or a different libm is a legitimate platform difference,
not a regression, and failing a build over one would make a new host a red
build. The comparison exists so that a change which *does* perturb it is
visible.

Only `host`, `arch` and `wall_seconds` are ignored. Everything else in the
record is compared, including fields no gate reads — a comparator that skips
whatever happens to differ proves nothing.

`crosscheck.json` holds the recorded-baseline comparison stamped with the run
that produced it. It is expected to change whenever the sweep is re-run, and
that diff is the point: `benchcompare.cite_comparison()` refuses to quote a
committed comparison into a document unless the run identity on the record is
the run writing the document, so a document whose numbers were left behind by a
later run cannot pass silently.

**What the cross-architecture arm measured, 2026-12-05.** 9 736 fields, 6/6…
3/3 cases: **28 differ, and all 28 are digests** — `relax/rows[*]/digest` and
the control's two. Every other field, including every residual and every ghost
count, is bit-identical between linux-x86_64 (x86-64 Linux) and macos-arm64-a
(aarch64 Darwin).

That is the expected result and not a defect: the digest is a hash of the
relaxed field, so a last-bit floating-point difference changes it completely,
and `bench_conduction_transient`'s own cross-host check records the same
expectation. What the gate above actually asserts is that the digest is
*identical across the whole rank ladder within one architecture*, and that still
holds on both: the x86-64 side reports one digest for rows 0–12 and another for
13–25, and the aarch64 side reports one digest for each of the same two groups.
The digests are deliberately **not** added to the ignored set — doing so would
also hide a digest regression within one architecture, which is exactly what the
recorded-baseline arm is there to catch.
