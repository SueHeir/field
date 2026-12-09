# `bench_forest_multilevel_faces`

The face list of a **multi-level** `field_amr::ForestMesh`, against an
independent geometric oracle.

`examples/bench_mesh_identities` gates FIELD's exact geometric-metric identities
on three mesh families, one of which is a **two-level** `ForestMesh`. This is the
deeper rung of the same ladder: the same identities on a three-level forest, a
four-level one, and on deliberately **unbalanced** 4:1 and 8:1 jumps — none of
which any FIELD test reached before.

## Why it exists

`ForestMesh` builds its face list by walking a slot grid and asking, for each
pair of adjacent slots, whether they belong to different leaves. One face can be
reached from several slot pairs, so the walk needs an **emit-once rule**: which
of them is allowed to emit it. That rule was written as

```rust
if leaves[near].level == 0 && (here[o1] % 2 != 0 || here[o2] % 2 != 0) {
    continue;   // skip unless both leaves are level 0 and both slots are even
}
```

which is the correct predicate *exactly* when the deepest refinement anywhere in
the mesh is level 1 — and that was all `ForestMesh` could build. It passed by
accident, not by design, and FIELD had no test of a 4:1 interface anywhere.

The rule it was approximating is: the face between two leaves **is the finer
leaf's side**, that side spans `mfine = 2^(lmax − l_fine)` finest slots on each
transverse axis, so the face is reachable from `mfine²` slot pairs — and only the
**lowest** of them may emit. Slot blocks are dyadic and aligned, so that is
`slot % mfine == 0` on both transverse axes, which collapses to "level 0 and both
even" precisely when `lmax == 1`.

At `lmax = 2` the old predicate is wrong in **both directions at once**:

| interface | needs | the old rule did | effect |
|---|---|---|---|
| level 0 / level 0 | `% 4` | `% 2` | ¾ of those faces **dropped** |
| level 1 / level 1 | `% 2` | no test at all (`level == 0` never fired) | each emitted **4 times** |
| anything / level 2 | `% 1` | no test at all | correct, by luck |

Measured on the `three_level` mesh below, with the old predicate restored:

```
every_physical_face_is_emitted_exactly_once_on_a_multilevel_mesh
  three_level: emitted 4488 faces, geometric adjacency oracle expects 1302
multilevel_faces_close_every_control_volume
  three_level: cell 57 (level 0) axis 0 hi=false: side area 1 vs exact 0.25
multilevel_divergence_theorem_volume_from_stored_face_metrics
  three_level: cell 57 (level 0): divergence-theorem volume 0.4999999999999997
               vs stored 0.125, relative 2.999999999999998e0
multilevel_coarse_fine_faces_are_antisymmetric_and_telescope
  three_level: coarse cell 109 axis 1 hi=true: sub-faces total 1
               vs coarse side area 0.25
```

A 300% error in a cell volume recovered from the mesh's own stored metrics, and
3.4× the face records a physical count allows. So every AMR mesh deeper than two
levels was blocked — which both north-star CFD cases need (plume shock structure,
bow-shock standoff).

## Evidence tier

**Exact arithmetic identity, against an independently computed oracle.**

Nothing here converges, nothing is fitted, and no band depends on resolution.
Every identity holds in closed form, in the continuum, for any mesh made of
axis-aligned boxes, so a run either reproduces it to round-off or the mesh's
stored metrics are wrong. That is the same tier as `bench_mesh_identities`; see
`examples/VERIFICATION.md` for how FIELD uses the word.

## The four oracles

The point of this bench is that the numbers are not compared against the mesh's
own arithmetic. Four independent instruments, in increasing order of
independence:

1. **Analytic leaf boxes** — every leaf's centre, extents and level re-derived
   from the `ForestSpec` by direct arithmetic (`lo + (s + ½)·dc/2^d`). Gates
   `leaf_*` and `cells_oracle_delta`.
2. **Geometric-adjacency face list** — an O(N²) pass over those boxes: for every
   unordered leaf pair not both ghost, do the boxes touch on one axis with
   positive overlap on the other two, and if so what is the contact rectangle?
   This is a *different algorithm* from the slot walk. A box pair touches on at
   most one axis with at most one rectangle, so **"one oracle entry per adjacent
   pair" is the emit-once statement**. Gates `faces_oracle`,
   `faces_boundary_oracle`, `emit_mismatch`, `face_area`, `face_cent`.
3. **A closed-form hand count**, for the `jump41` case: **342** records, **54**
   of them on the domain boundary. Derived on paper (below), so the O(N²) pass is
   itself checked against arithmetic not done in code. Gates
   `faces_closed_form_delta`, `faces_boundary_closed_form_delta`.
4. **A closed-form area balance**, on every case. Each interior leaf's full
   surface is covered exactly once by face records, and a record is shared by two
   interior leaves unless it is a boundary record, so

   ```
   2·ΣA_f − ΣA_boundary = Σ_{interior c} surface(c)
   ```

   with the right-hand side computed from leaf extents alone. This needs **no
   pair enumeration at all**, so it cannot share a bug with instrument 2. Gates
   `area_balance`, and `area_balance_oracle` compares the mesh's leaf extents
   against the analytic ones through the same sum.

### The `jump41` closed-form count

A `3×3×3` interior base grid with one coarse ghost layer, so a `5×5×5`
ghost-inclusive base grid with raw indices `0..4`; interior is `1..3`. The centre
cell `[2,2,2]` is refined to depth 2, i.e. `4×4×4 = 64` leaves. Total leaves
`= 124 + 64 = 188`.

Face records = adjacent leaf pairs that are not both ghost. In three groups:

1. **Base/base pairs.** All adjacent base-cell pairs in the `5³` grid:
   `3 · (4·5·5) = 300`. A pair shares its two transverse coordinates, so if
   either of those is `0` or `4`, **both** cells are ghosts. Keeping only pairs
   with at least one interior cell: the two transverse coordinates must be in
   `{1,2,3}` (`3·3 = 9` combinations) and all 4 positions along the axis qualify
   (`i = 0..3`, each spanning at least one of `{1,2,3}`), so `9·4 = 36` per axis,
   `108` in all. Six of those involve the refined centre cell and are replaced by
   group 2, leaving **102**.
   Of the 108, those with *both* cells interior need `i ∈ {1,2}`: `9·2 = 18` per
   axis, `54` in all; so `108 − 54 = 54` have exactly one interior cell and are
   **boundary records**. None of those 54 touch the centre (all six of its
   neighbours are interior), so all 54 survive.
2. **Fine/base pairs across the 4:1 jump.** Each of the refined cell's six sides
   presents `4×4 = 16` fine leaves to one coarse neighbour: `6·16 = ` **96**. All
   six neighbours are interior, so none of these is a boundary record.
3. **Fine/fine pairs inside the block.** Internal adjacencies of a `4×4×4`
   block: `3 · (3·4·4) = ` **144**.

Total `= 102 + 96 + 144 = ` **342** records, of which **54** are boundary
records (and `48 + 96 + 144 = 288` are interior — which checks, since
`342 − 54 = 288`).

## The six meshes

| case | base grid | depths | levels | jump | why it is here |
|---|---|---|---|---|---|
| `two_level` | `4×4×1`, unit box ×0.25 | a `2×2` block at depth 1 | 2 | 2:1 | **control.** The exact mesh `bench_mesh_identities` already gates, built through the generalised path. Red if the generalisation changed the two-level answer |
| `three_level` | `5×5×5`, box `[−0.75,0.5,2.25]–[1.75,3,4.75]` | concentric shells, depth 0/1/2 | 3 | 2:1 | three levels, 2:1-balanced, on **translated non-dyadic** bounds. Carries a **level-1/level-2** jump, whose coarse side is *not* the base level — the case the old `level == 0` tests could not see |
| `four_level` | `7×7×7`, box `[0,7]³` | concentric shells, depth 0/1/2/3 | 4 | 2:1 | the ladder does not stop at three |
| `jump41` | `3×3×3`, box `[0,3]³` | one cell at depth 2 | 2 | **4:1** | the deliberate unbalanced jump, with the closed-form count above |
| `jump41_pair` | `5×4×4`, box `[0.37,−1.25,2.5]–[1.87,0.25,4]` | two adjacent cells at depth 2 | 2 | **4:1** | two adjacent 4:1 patches on translated non-dyadic bounds, so the mesh also carries a level-2/level-2 interface |
| `jump81` | `3×3×3`, box `[0,3]³` | one cell at depth 3 | 2 | **8:1** | the rule is general, not tuned to 4 |

2:1 balance is **not** required by this mesh and is violated on purpose in the
last three: the face list is derived from the geometry, not from an assumed level
difference, and those cases are what proves it.

## The bands, pre-registered

Three constants, the same three `bench_mesh_identities` uses, fixed before the
first run of this bench and not fitted to any output. They are in `sweep.py`,
and this file and `sweep.py` were committed before the bench was ever run (see
the branch history).

| band | value | applies to | why that number |
|---|---|---|---|
| **EXACT** | `0`, no slack | every count, and every residual that must vanish bit for bit | a count is an integer; a bitwise identity has no round-off |
| **ROUNDOFF** | `1e-14` | residuals normalised by the quantity whose floating-point cancellation produces the identity, or by the **domain** scale | ≈ 45 ulp at f64. Each identity is O(10) operations on operands of like magnitude; the global sums (`area_balance`, `volume_tiling`) are taken with compensated (Kahan–Babuška–Neumaier) summation so their floor is a few `eps` rather than `n·eps` — at `n ≈ 4·10⁴` naive summation alone would sit at `9e-12` and force a band three orders looser than the identity deserves |
| **DEFECT** | `1e-9` | residuals normalised by the **cell** scale | a real metric defect is O(1) in cell units — the two this mesh has actually had were `0.25` and `3.0`. `1e-9` is far below any defect and far above any round-off |

Why two bands for the same residual: dividing a coordinate deviation by the
*domain* diagonal gives the floating-point noise floor (the absolute error in a
coordinate is bounded by `eps·|x|`), which is what a fixed band can be stated
against; dividing by the *cell* diagonal gives the magnitude a flux actually
feels, which is what a defect is O(1) in. A cell-relative round-off band
silently widens as the domain moves away from the origin; a domain-relative
defect band silently narrows as the mesh is refined. So `leaf_cent` and
`face_cent` are domain-normalised at ROUNDOFF, and `i3_side_cent_flat` /
`i3_side_cent_jump` are cell-normalised at DEFECT. The argument is
`bench_mesh_identities`', and is reproduced here because the band table has to
stand on its own.

### Per-case structural expectations

These follow from each mesh's **specification**, not from its output, and are
gated exactly:

| case | `levels` | `level_max` | `cf_ratio_max` | `cf_subfaces_min` = `cf_subfaces_max` |
|---|---|---|---|---|
| `two_level` | 2 | 1 | 2 | 4 |
| `three_level` | 3 | 2 | 2 | 4 |
| `four_level` | 4 | 3 | 2 | 4 |
| `jump41` | 2 | 2 | 4 | 16 |
| `jump41_pair` | 2 | 2 | 4 | 16 |
| `jump81` | 2 | 3 | 8 | 64 |

`cf_subfaces = ratio²` is the geometric statement that a coarse side is tiled by
the fine sub-faces that cover it, with the ratio read from the two leaves' stored
extents rather than from either level.

`pair_mult_max = 1` on every case: one record per ordered cell pair, which is
`FvMesh::for_each_face`'s "visit every face exactly once" stated as an integer.

## What is gated

| key | band | identity |
|---|---|---|
| `cells_oracle_delta`, `leaf_level_bad`, `leaf_ghost_bad` | EXACT | the leaf set is the one the spec implies |
| `leaf_vol`, `leaf_size`, `leaf_cent` | ROUNDOFF | stored leaf metrics equal the analytic box |
| `faces` vs `faces_oracle`, `faces_boundary` vs `faces_boundary_oracle`, `emit_mismatch` | EXACT | **emit-once**: the emitted (axis, centroid, area) multiset *is* the geometric-adjacency oracle's |
| `faces_closed_form_delta`, `faces_boundary_closed_form_delta` | EXACT | and on `jump41`, the oracle itself equals a count done on paper |
| `pair_mult_max` = 1, `pair_reversed`, `nonlocal_owners`, `orientation_bad` | EXACT | one record per ordered pair, never both orientations, `owner` always local, normal points owner→other |
| `i1_closure` | ROUNDOFF | `Σ ± A n̂ = 0` over every owned leaf's closed surface |
| `i2_cond` / `i2_rel` | ROUNDOFF / DEFECT | `V = (1/3) ∮ x·n dA` from the **stored** centroids and areas |
| `i3_side_area`, `i3_missing_sides` | ROUNDOFF / EXACT | every side of every owned leaf carries records, summing to its exact area |
| `i3_side_cent_flat`, `i3_side_cent_jump` | DEFECT | the area-weighted mean of a side's stored centroids is the side's exact centre, reported separately for jump-adjacent sides so an AMR defect cannot hide in a global max |
| `cf_antisym`, `pair_antisym` | EXACT | the two views of an unordered pair, and the coarse and fine views of a jump side, sum to `0.0` bit for bit. **Constructive, not measured** — see weakness 7 |
| `cf_antisym_oracle` | ROUNDOFF | **normal antisymmetry, measured**: the fine sub-faces of a jump side, summed with the sign that points *out of the coarse leaf*, equal `+A·ê_out` with both `A` and `ê_out` from the coarse leaf's **analytic** box. Sign, axis and magnitude in one residual, against an instrument that never reads the mesh |
| `cf_telescope` | ROUNDOFF | the sub-faces of a jump side total the coarse leaf's analytic side area |
| `cf_ratio_bad`, `cf_subfaces_*`, `cf_ratio_max` | EXACT | sub-faces per jump side = (size ratio)², for ratio 2, 4 and 8 |
| `cf_reflux_missing`, `cf_reflux_extra`, `cf_reflux_level_bad` | EXACT | `for_each_face`'s jump faces and `AdaptiveMesh::for_each_coarse_fine_face` are the same multiset, with `level(coarse) < level(fine)` |
| `offaxis` | EXACT | every normal is exactly axis-aligned |
| `area_balance`, `area_balance_oracle` | ROUNDOFF | `2·ΣA_f − ΣA_bnd = Σ surface(c)`, with no pair enumeration |
| `volume_tiling` | ROUNDOFF | interior leaf volume tiles the domain |
| `transfer_rp` | ROUNDOFF | `R(P(x)) = x` still exact when a base cell restricts 64 or 512 children, not 8 |
| `faces`, `cells_owned`, `cf_jump_faces`, `cf_jump_sides`, `i3_jump_sides` | `> 0` | the case is not vacuous |

## Result

**PASS — 294/294 gated rows green across all 6 meshes** (49/49 per mesh), run on
`Elizabeths-Mac-Mini-2` (`aarch64-apple-darwin`) via `sweep.py`. Raw transcript
in [`results/serial.txt`](results/serial.txt), summary figure in
[`plots/forest_multilevel_faces.svg`](plots/forest_multilevel_faces.svg).

![Multi-level ForestMesh face identities](plots/forest_multilevel_faces.svg)

## Running it

```sh
python3 examples/bench_forest_multilevel_faces/sweep.py
```

Pure Rust, no MPI, no p4est, single rank, about a second of arithmetic after the
build. `field_amr::ForestMesh` is a single-rank mesh, so there is nothing to
launch under `mpirun`.

## Who else reads these metrics

The FIELD rule for adding to `field_amr`/`field_core` is "useful for me, and
useful for someone else". The generalised emit-once rule is generic mesh
substrate:

- **`dev_field_lbm`** — the streaming step moves populations across faces and
  needs the two sides of a refinement jump to see exactly antisymmetric normals,
  or populations are created at the interface. `cf_antisym` and `pair_antisym`
  are that statement, and `cf_subfaces = ratio²` is what tells the streaming
  step how many fine faces a coarse one is tiled by. This bench covers the
  single-rank case; the cross-rank case lives on `field_p4est`'s mesh (see
  "Where this is weak").
- **`dev_field_fem`** — multi-level element faces: a hanging-node constraint is
  built from exactly the coarse/fine face records this bench gates, and needs
  them deeper than two levels for an h-refined mesh.
- **`dev_field_efvm`** — the CFD consumer. Both north-star cases (plume shock
  structure, bow-shock standoff) need more than two levels to put fine cells
  where the shock is without refining the whole domain.

## Where this is weak

1. **Single rank, by construction.** `field_amr::ForestMesh` has an empty
   `HaloPlan` and no MPI. So the cross-rank half of the antisymmetry statement —
   the one `dev_field_lbm` most needs — is **not** tested here. It is tested at
   two levels on the p4est-backed mesh by `field_p4est/tests/mpi_two_rank.rs` and
   `examples/bench_mesh_identities`' MPI arms. A multi-level cross-rank gate is a
   follow-on, on `field_p4est`, and is recorded as one.
2. **`field_p4est::ForestMesh` is a different implementation and is not fixed
   here.** It gets its neighbour sets from p4est's own 2:1-balanced face queries
   rather than from a slot walk, so it never had this predicate; but it is also
   only ever *built* two-level in FIELD's tests, so its multi-level behaviour is
   untested, not proven. Stated as a gap, not as a pass.
3. **Refinement is uniform within a base cell.** That is what *block*-adaptive
   means, and it is `ForestMesh`'s design, but it means the jump geometries
   reachable here are the ones a block boundary can present. A genuinely
   arbitrary octree (p4est) can present a jump in the middle of a tree. The rule
   proved here is stated in terms of the finer leaf's slot footprint and does not
   depend on where the jump sits, but this bench does not *exercise* that case.
4. **The geometric-adjacency oracle shares the leaf-box construction with the
   mesh's own leaf list** (same walk order, so indices line up for the per-cell
   comparison). It does not share the *face* construction, which is the thing
   under test, and `area_balance` plus the `jump41` hand count cover the leaf
   boxes from two further directions — but a hypothetical error in both the
   mesh's and the oracle's *leaf* arithmetic would not be caught by instrument 2
   alone.
5. **No order-of-accuracy content.** This is an identity gate. Whether a
   finite-volume operator is second-order across a 4:1 jump is a different
   question, and FIELD has no AMR order test on either mesh —
   `examples/bench_mesh_operators` is the uniform/stretched ladder. Recorded as
   a follow-on.
6. **8:1 is as deep as a single jump goes here.** `MAX_DEPTH` is 8 and the rule
   is `% 2^(lmax − l)`, with no case distinction, so nothing special happens at
   16:1 — but nothing tests it either.
7. **`cf_antisym` and `pair_antisym` are constructive identities, not
   measurements, and are gated as regression guards only.** `ForestMesh` stores
   **one** record per physical face and a consumer reads it from both sides with
   opposite signs, so "the other side's view is the exact negation" is `-x` —
   true in IEEE for any value whatsoever, including a wrong one. Those two keys
   would go red only if the mesh began emitting both orientations of a pair with
   values that are not exact negations (which `pair_reversed` also watches), so
   they are worth gating and worth not overselling. The antisymmetry content that
   a refinement jump can actually get *wrong* is carried by `cf_antisym_oracle`
   (sign, axis and magnitude of a whole jump side against the analytic coarse
   box), by `i1_closure` (`Σ ± A n̂ = 0` around each closed leaf, where the two
   signs must cancel against *different* records), and by `orientation_bad` (the
   stored sign points owner→other). The cross-rank half — two ranks each holding
   one side of a jump — is weakness 1 and is not tested here at all.

## Measured results

Measured on `Elizabeths-Mac-Mini-2` (`aarch64-apple-darwin`) by
`python3 examples/bench_forest_multilevel_faces/sweep.py`, against FIELD `main`
at `5c26fda` (with ghost-band refinement mirroring extended to arbitrary depth).

### Structure and emit-once counts

| case | `cells_total` | `cells_owned` | `levels` | `faces` | `faces_oracle` | `faces_boundary` | `emit_mismatch` | `cf_jump_faces` | `cf_jump_sides` | `cf_ratio_max` | `cf_subfaces` | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `two_level` | 192 | 44 | 2 | 180 | 180 | 72 | 0 | 32 | 8 | 2 | 4 | PASS (49/49) |
| `three_level` | 588 | 370 | 3 | 1302 | 1302 | 150 | 0 | 312 | 78 | 2 | 4 | PASS (49/49) |
| `four_level` | 3564 | 3178 | 4 | 10374 | 10374 | 294 | 0 | 1848 | 462 | 2 | 4 | PASS (49/49) |
| `jump41` | 188 | 90 | 2 | 342 | 342 | 54 | 0 | 96 | 6 | 4 | 16 | PASS (49/49) |
| `jump41_pair` | 378 | 206 | 2 | 749 | 749 | 112 | 0 | 160 | 10 | 4 | 16 | PASS (49/49) |
| `jump81` | 636 | 538 | 2 | 1830 | 1830 | 54 | 0 | 384 | 6 | 8 | 64 | PASS (49/49) |

On `jump41`, `faces = 342` and `faces_boundary = 54` match the closed-form hand
derivation with `faces_closed_form_delta = 0` and
`faces_boundary_closed_form_delta = 0`. On every mesh `pair_mult_max = 1`,
`pair_reversed = 0`, `orientation_bad = 0`, `cf_reflux_missing = 0`, and
`cf_reflux_extra = 0`.

### Geometric and antisymmetry residuals

| case | `i1_closure` (`< 1e-14`) | `i2_rel` (`< 1e-9`) | `i3_side_area` (`< 1e-14`) | `i3_side_cent_jump` (`< 1e-9`) | `cf_antisym_oracle` (`< 1e-14`) | `cf_telescope` (`< 1e-14`) | `area_balance` (`< 1e-14`) | `transfer_rp` (`< 1e-14`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `two_level` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `7.59e-17` |
| `three_level` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `4.13e-16` |
| `four_level` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.66e-15` |
| `jump41` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` |
| `jump41_pair` | `5.22e-17` | `2.96e-15` | `3.70e-16` | `3.05e-15` | `3.70e-16` | `3.70e-16` | `1.13e-16` | `7.10e-16` |
| `jump81` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `3.92e-15` |

All five dyadic-bounds cases close to exact `0.0` on every geometric identity;
`jump41_pair` (translated non-dyadic bounds `[0.37, -1.25, 2.5]–[1.87, 0.25, 4]`)
stays below `3.1e-15` everywhere (well inside `ROUNDOFF = 1e-14` and
`DEFECT = 1e-9`).
