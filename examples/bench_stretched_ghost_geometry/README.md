# `bench_stretched_ghost_geometry` — the ghost band on a stretched mesh

**Evidence tier: exact geometric identity (verification, not validation).**
Nothing here is compared against an experiment or a published solution. Every
check is an identity that holds exactly, or to round-off, for any correct
implementation, so the pass band is a property of IEEE-754 arithmetic and not a
tolerance someone chose. See `examples/VERIFICATION.md` for where this sits
among FIELD's other gates.

## The defect this exists for

A cell-centred scheme on this substrate derives everything from three numbers
per cell: the centroid, the cell volume, and the face areas. Inside a rank's
owned block they come from the global cell-edge array and are not in dispute.
In the **ghost band** they were computed from a uniform-spacing assumption, and
on a stretched or graded mesh that is simply wrong — so every ghost centre, face
area and cell volume outside the owned block was wrong, and any gradient taken
across a block boundary was silently corrupted. Silently, because wrong geometry
produces a plausible number rather than a `NaN`.

The defect had two halves, measured separately.

**Half one — an adjacent rank's ghost.** `UniformMesh` built the band by
extrapolating the **rank-local** end spacing (`interior_edges[0] − k·d_left`)
instead of slicing the global edge array. On a uniform axis that is the same
number to within a rounding step; on a geometrically graded one the
extrapolation is linear while the grid is geometric, so a ghost cell's own
`cell_centroid` / `cell_volume` disagreed with what the cell's *owner* computes
— by up to **4.037e-02** on a 1.12-stretched 20-cell axis, about 0.8 of a
nominal 0.05 cell, growing with `ng`. That was fixed by slicing the global array
(`field_core`'s `the_extrapolated_ghost_band_is_what_slicing_replaced` keeps the
before/after reproducible from `cargo test` alone), and this benchmark is the
multi-rank gate that it stays fixed.

**Half two — a wrapped ghost.** On a periodic axis the cell one layer past the
high end **is** the cell at the low end, displaced by one period. The builder
instead continued the band linearly off the *opposite* end's spacing, which on a
graded axis is wrong by the whole first-to-last cell ratio. On this benchmark's
17-cell axis at ratio 1.35 that is a wrapped ghost **volume wrong by a factor of
2446** and a centre wrong by **0.645 of the axis extent** — numbers the gate
itself reports, in the `legacy_*` columns, because the binary reimplements the
old rule alongside the new one. That half was fixed here.

Neither half is CFD. The second consumers are **`dev_field_fem`**, whose element
Jacobians read ghost geometry on graded elements, and a **conduction tier that
grades its mesh into a heated surface** to resolve a thermal front — which is
precisely a strongly graded axis with a ghost band at the surface. Both would
carry the same defect, which is why the fix is in `field` and the gate is in
`field`'s own example set.

## What is checked

Run as `mpirun -np N bench_stretched_ghost_geometry geom config.toml
[--periodic …] [--topology …] [--decomp a,b,c]`. One `GEOM` line per
`(ng, stretch ratio)` rung, every number already reduced across the
communicator, so a printed line is the job's result and not rank 0's slice.

### The reference: the closed form of the stretching law

`UniformMeshConfig::geometric_edges` builds the grading by accumulating unit
widths `r^i`, dividing by their total, and pinning the far edge exactly. The
binary instead evaluates the partial-sum identity directly:

```
E(k) = lo + (hi − lo) · (r^k − 1) / (r^n − 1),     k = 0 … n
```

These are algebraically identical and numerically independent. Agreement is
therefore a measurement at round-off level and **not a tautology**, which is the
whole point: a gate that asked the mesh to agree with itself would pass for a
mesh with any self-consistent wrong law.

Extended to a signed global index, under the law the substrate documents:

| where the ghost is | the law | gated? |
|---|---|---|
| inside `[0, n]` — an adjacent rank owns it | `E(g)` | yes, round-off |
| outside, on a **periodic** axis | `E(g mod n) + ⌊g/n⌋·(hi − lo)` — the image | yes, round-off |
| outside, on a **non-periodic** axis | linear continuation of the end spacing | yes, round-off, *as the documented choice* |

### The five identities

1. **The owner's own cells** (`interior_centre_rel`, `interior_volume_rel`).
   Not a ghost check, but it pins the production geometry to the independent
   closed form, so a later ghost comparison cannot pass because both sides are
   wrong in the same way.
2. **In-domain ghost** (`inside_*`, and `xchg_adjacent_*`). Its edges are the
   global edges, so its centre and volume match the closed form to round-off —
   *and*, after a halo exchange carrying the owner's own centroid and volume,
   match the owner **bitwise**. `xchg_adjacent_centre_abs` and
   `xchg_adjacent_volume_abs` are gated at exactly `0.0`. This is the
   partition-invariance identity the whole halo design exists to guarantee.
3. **Wrapped ghost** (`wrapped_*`, `xchg_wrapped_*`). Centre and volume against
   the closed form's periodic image, and against the owner's exchanged values
   after subtracting exactly one period per wrapped axis. Round-off, not
   bitwise: the two edges are each displaced by the period before being
   differenced, and `(a+P) − (b+P)` is not `a − b` in IEEE-754.
4. **Out-of-domain ghost** (`outside_*`). Gated against the documented linear
   continuation. Also **measured** against continuing the grading
   (`outside_geometric_gap_rel`) — see the weaknesses below.
5. **Per-cell face-area closure** (`closure_max_abs`, `area_sum_rel`). Walking
   `FvMesh::for_each_face` and accumulating `+area_normal` into the owner and
   `−area_normal` into the other gives, for every interior cell, a signed sum of
   exactly `0.0` on each axis — an identity for any closed cell, and exactly
   zero in floating point because the two contributions to each component are
   the same `f64` with opposite signs. The magnitudes sum to
   `2(dx·dy + dy·dz + dz·dx)` to round-off. This pins the **face** half of the
   geometry — the areas, and which two cells each face joins — which the
   centroid and volume checks never see.

Two negative controls run alongside: `unowned_writes` counts ghosts that nothing
owns and that the plan wrote anyway (gated at 0), and `poisoned_ghosts` counts
owned ghosts a plan promised to fill and did not (gated at 0). A face-only plan
legitimately leaves owned edge and corner ghosts unwritten; those are counted
separately as `diagonal_unfilled` and reported, not failed — their *geometry* is
still gated, because a ghost's geometry does not depend on whether anything
wrote a value into it.

## The ladder

```
8 decompositions  x  3 periodicity cases  x  2 halo topologies
                  x  3 ghost widths  x  3 stretch ratios
```

| decomposition | why it is in the ladder |
|---|---|
| `1 serial` | the control: one rank owns everything, so only the boundary band exists |
| `2 auto`, `2 y-pencil` | the first cut; `y-pencil` forces the cut onto the **graded** axis |
| `4 auto`, `4 xy`, `4 x-pencil` | a graded axis cut two ways and an un-graded-axis cut |
| `4 y-pencil` | four slabs of a graded axis: 17 cells into 5/4/4/4, so each rank's local end spacing differs |
| `4 z-pencil` | 11 cells into 3/3/3/2, which at `ng = 3` is **refused by name** on the last rank — the rung that exercises the refusal rather than skipping it |

Periodicity: `none` (physical boundaries everywhere), `yz` (the wall-resolved
channel: periodic in the homogeneous directions, graded wall-normal axis with
walls), `all` (a fully periodic unit cell, the only case where every ghost has an
owner, so the wrapped band is exercised on all three axes).

Stretch ratios `1.0 / 1.12 / 1.35` on y, with the **reciprocal** on z, so y
clusters at its low end and z at its high end and a y↔z transpose in the
geometry cannot pass by symmetry. `1.0` is the uniform control: it must pass
identically, which is what says the gate did not quietly become a
stretched-mesh-only check. `1.12` is the wall-normal grading
`dev_field_efvm`'s Blasius plate and `bench_halo_partition`'s stretched case use.
`1.35` over 17 cells makes the last cell **121.7x** the first (`r^{n−1}`,
measured on the committed edge array) — the shape a conduction tier uses to
resolve a thermal front.

The grid, `23 x 17 x 11`, shares no factor with 2, 3 or 4, so **every** rung
hands the ranks unequal interior extents. That matters specifically for this
defect: a ghost band built from a rank's own end spacing is wrong by an amount
that depends on where the cut fell, so a grid that divided evenly would let
several wrong implementations agree with each other and pass.

## Pass band

| quantity | band | why that band |
|---|---|---|
| `closure_max_abs` | **exactly 0** | two contributions per component, same `f64`, opposite signs |
| `xchg_adjacent_centre_abs`, `xchg_adjacent_volume_abs` | **exactly 0** | ghost and owner slice the same two global edges with the same expression |
| `poisoned_ghosts`, `unowned_writes` | **exactly 0** | counts, not measurements |
| every `*_centre_rel` | **≤ 1e-14** | relative to the axis extent; two evaluation orders of the same algebra differ by `O(n·ε) ≈ 17·2.2e-16 ≈ 4e-15` |
| every `*_volume_rel`, `area_sum_rel`, `xchg_wrapped_*` | **≤ 1e-12** | a volume is a product of three such numbers, and the grading amplifies |
| `legacy_wrapped_centre_rel` | **> 1e-3** | *teeth*: the pre-fix rule must fail the band the new one passes |
| `legacy_wrapped_volume_rel` | **> 1.0** | *teeth*, as above |
| `outside_geometric_gap_rel` | measured, never gated | see below |

The two round-off bands are roughly 2x and 50x the largest value anywhere in the
ladder, and ten or more orders of magnitude below the defect they are there to
catch. They were not fitted to the output: they are `O(n·ε)` rounded up to the
next decade.

The *teeth* rows deserve their own note, because a green gate with no teeth is
the common failure mode of a verification test. `sweep.py` requires that on every
stretched rung with wrapped ghosts the pre-fix rule — reimplemented inside the
binary, not recalled from a log — misses the same identity by a wide margin, and
fails the whole run if no rung ever reached a stretched wrapped ghost. Without
that, a configuration change that quietly stopped building wrapped ghosts would
turn the gate vacuous while keeping it green.

## Result

Measured on 2026-12-05; see `examples/VERIFICATION.md` for the host, job ids and
exact invocations. Figures are from the committed ladder.

```
PASS — 414 live rows (18 refused by name), over 8 decompositions
       x 3 periodicity cases x 2 halo topologies x 3 ghost widths
       x 3 stretch ratios, at 1, 2 and 4 ranks.

worst ghost-centre deviation from the closed form     5.921e-16  (band 1e-14)
worst volume / face-area-sum deviation                3.857e-14  (band 1e-12)
per-cell signed face-area closure                     exactly 0
in-domain ghost vs its owner, centroid and volume     exactly 0  (bitwise)
owned ghosts left unfilled / unowned ghosts written   0 / 0

pre-fix rule on the same 184 stretched wrapped rows
  (teeth, reimplemented inside the binary):
  wrapped-ghost centre error                          up to 6.451e-01
  wrapped-ghost volume error                          up to 2446 x
out-of-domain band vs continuing the grading
  (measured, never gated)                             up to 5.122e-01
```

`plots/stretched_ghost_geometry.svg` is regenerated by `sweep.py`.

## Relation to the sibling gates

`bench_mesh_identities` landed on `main` while this branch was in flight and
**overlaps this one deliberately but not entirely**. Stating the overlap is
cheaper than letting a reader discover it:

| | `bench_mesh_identities` | this bench |
|---|---|---|
| closed-cell face-area closure | **I1**, on three mesh families (uniform, stretched `UniformMesh`, `field_amr`'s 2:1 `ForestMesh`) | identity 5, on the stretched `UniformMesh` only, but at 1/2/4 ranks under both halo topologies |
| stored metrics vs an analytic reference | **I3**, from analytic cell boxes built off the mesh *specification* | identities 1–4, from the **closed form of the grading law** extended to a signed global index |
| the **ghost band** | read, but its reference *restates* `UniformMesh`'s documented rule, so its own README calls that check self-consistent rather than independent | the whole subject: the reference is independent, and the band is split into in-domain / wrapped / out-of-domain, each with its own law |
| a **periodic** axis | not exercised at all (`HaloPeriodicity` does not appear in it) | 2 of the 3 periodicity cases, and the only place the wrapped image law is checked |
| face normals negating across a cut | **I4**, including cross-rank | not checked here |
| the halo *exchange* | explicitly out of scope | used, to compare a ghost against its owner's own two numbers |

So the honest summary is: the face-area closure is genuinely duplicated, and the
duplication is the argument for promoting one shared helper into
`field_core::verify` rather than for deleting either gate — see the `PROMOTE:`
follow-ups on this branch. Everything about a *periodic* graded ghost is only
here.

One claim in `bench_mesh_identities`'s own weakness section is now stale through
no fault of its author: it says a ghost band "should be sliced from the global
edge array" and that the deviation is "an open defect" recorded by
`bench_halo_partition`. That slicing fix landed on `main` in `629ab09`, and this
branch closes the periodic half. Correcting that paragraph belongs to whoever
owns that bench; it is a follow-up here, not an edit.

## Where this is weak

Read this section before citing the gate.

1. **The out-of-domain band at a physical boundary is a modelling choice, not an
   identity, and this gate cannot say it is right.** Outside the domain on a
   non-periodic axis there is no cell to be correct about. The substrate
   continues the *end spacing* linearly, so every ghost out there has the same
   width as the last interior cell. Continuing the geometric grading instead
   would put them at `d_last·r`, `d_last·r²`, …; a mirror reflection would put
   them at `d_last`, `d_{n−1}`, `d_{n−2}`, …. The first two disagree by up to
   **5.122e-01 of the axis extent** at ratio 1.35 and `ng = 3` on this ladder.
   The gate pins the documented choice so it cannot drift, and reports the gap
   so the size of the choice is visible; it does not and cannot establish that a
   boundary condition imposed through that band is second-order on a strongly
   graded mesh. That question needs a convergence study with a known solution,
   which is a different benchmark.
2. **The x axis cannot be graded at all.** `UniformMeshConfig` has `y_edges` and
   `z_edges` and no `x_edges`; `UniformMesh` carries a scalar `dx`. So the x-axis
   rows of this gate are a *uniform*-axis check wearing the same machinery, and
   on a periodic x axis the substrate reaches the round-off band by a different
   route (a linear continuation of a uniform axis, which coincides with the
   periodic image to round-off) rather than by taking the image. A mesh graded in
   x — a plume impinging on a surface normal to x, say — is not expressible
   today, so the gate says nothing about it.
3. **The grading law is the only one tested.** Every row uses a geometric
   grading, because that is the only stretch construction the substrate has. An
   arbitrary user-supplied `y_edges` array (a tanh grading, a two-sided
   boundary-layer grading, an imported mesh) goes through the identical code
   path, so there is good reason to expect it to hold — but "expect" is the right
   word, and `E(k) = …` would have to be replaced by the caller's own law to
   check it.
4. **Round-off, not bitwise, on a wrapped ghost.** A wrapped ghost agrees with
   its owner to `~1e-14` relative, not bit for bit, for the floating-point reason
   given above. A bitwise partition-invariance gate on a periodic *stretched*
   mesh therefore has to compare values, not geometry — which is exactly what
   `bench_periodic_halo` does. If a future solver needs bitwise agreement of
   derived geometric quantities across a periodic cut, this is the number that
   says it will not get it.
5. **Four ranks is the widest rung.** The ladder stops at 4 because the identity
   being checked is per-cell and local: a wider process grid adds more ghosts of
   the same four kinds, not a new kind. It does *not* probe the message sizing or
   the link ordering at scale — `bench_halo_partition` and `bench_periodic_halo`
   own that, to 8 ranks.
6. **No physics runs.** This gate builds meshes and exchanges geometry. It says
   that a gradient taken across a block boundary on a graded mesh now reads the
   right metrics; it does not say any particular discretisation using them is
   correct. `dev_field_efvm`'s own validation suite is what says that, and it was
   re-run against this change as a control.

## Reproducing

```sh
# the gate, exactly as CI runs it
python3 examples/bench_stretched_ghost_geometry/sweep.py

# or one rung by hand
cargo build --release -p bench_stretched_ghost_geometry
mpirun -np 4 ./target/release/bench_stretched_ghost_geometry \
    geom examples/bench_stretched_ghost_geometry/config.toml \
    --periodic yz --topology full26 --decomp 1,4,1
```

The in-process companions, which need no launcher and reach decompositions the
rank ladder cannot:

```sh
cargo test --release -p field_core --lib -- --nocapture uniform::tests::a_wrapped_ghost
cargo test --release -p field_core --lib -- --nocapture the_extrapolated_ghost_band
```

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
