# Audit: every site in `field_p4est` that answers "which root tree?"

Companion to the brick-cell → root-tree map (`src/brick.rs`,
`csrc/shim.c:build_brick_tree_map`). The cross-rank routing defect fixed on
2026-12-05 was not a typo at one call site; it was a **shape**: every spatial
query in this crate had to answer "which root tree holds this point?" for
itself, and `p8est_connectivity_new_brick` does not number trees the obvious
way. It pads `(Tx, Ty, Tz)` up to powers of two and walks the padded box in a
bit-interleaved order, so

> the tree index of brick cell `(cx, cy, cz)` is **not** `cx + Tx*(cy + Ty*cz)`.

Measured (`map_agrees_with_p4est_on_every_padding_shape`): **27 of 30** trees
differ on a 3×5×2 brick, 94 of 105 on a 3×5×7, 80 of 90 on a 5×3×6 — and **56
of 64 on a 4×4×4**, whose every tree count is a power of two. Padding is not the
only thing that reorders; a Morton interleave is not a row-major walk even over
an exact power-of-two box. The two orders coincide only when the interleave has
nothing to shuffle: at most one axis with more than one tree, or every tree count
≤ 2 (measured true for `6×1×1`, `2×2×1`, `2×2×2`; false for `4×4×1` and `4×4×4`). The fix is not "stop doing arithmetic" — it is to do it **once**, at
construction, against the only authority there is
(`p8est_qcoord_to_vertex(conn, t, 0, 0, 0)` *is* tree `t`'s integer brick cell),
refuse to build a forest whose table is not a bijection onto the brick's cells,
and index that table from every query.

This file is the audit that closes the class rather than the one site. **Every**
function in the crate that could plausibly infer a tree index, a brick cell, or
a containment decision from physical coordinates is listed, with a verdict.
Line numbers are against this branch's tree.

Verdicts:

| verdict | meaning |
|---|---|
| **FIXED** | the site did, or could, derive a tree index itself; it now indexes the map (or *is* the map) |
| **CORRECT** | the site takes `which_tree` from p4est itself (callback argument, `tree_offsets`, local-tree iteration) and never infers one — unchanged |
| **N/A** | the site has no tree-index or point-containment decision in it at all |

Tally over the 50 rows below: **22 FIXED, 20 CORRECT, 8 N/A.** Three rows (27,
28, 45) group several lifecycle or accessor functions that share one trivially
N/A verdict, so the raw function count is higher than 50; nothing that makes a
spatial decision is grouped with anything else.

## `csrc/shim.c` — the C shim

| # | site | line | what it does with "which tree" | verdict |
|---|---|---|---|---|
| 1 | `build_brick_tree_map` | 59 | **the new single authority.** One `p8est_qcoord_to_vertex(conn, t, 0, 0, 0)` per tree at construction, rounded to an integer cell, inverted into `tree_of_cell`; returns 0 (→ `amr_forest_new` returns NULL) unless the result is a bijection onto `Tx*Ty*Tz` cells | **FIXED** (is the fix) |
| 2 | `brick_cell_index` | 53 | lexicographic index *into the table* — deliberately not a tree index. The one place the lexicographic order is still computed, and it addresses the map rather than p4est | **FIXED** (is the fix) |
| 3 | `amr_point_reduce` | 110 | **the one point → (brick cell, tree-local `P8EST_MAXLEVEL` qcoord) reduction.** Half-open `[lo, hi)` on every axis; written `(u >= 0 && u < T)` so NaN and a degenerate axis are *rejected*, not reduced. Previously each query had its own float containment rule | **FIXED** (is the fix) |
| 4 | `amr_point_to_tree` | 134 | reduction + one array index into the map. Every production point query goes through here | **FIXED** (is the fix) |
| 5 | `amr_forest_new` | 194 | builds the connectivity and calls (1) **before** `p8est_new_ext`, so a brick numbering this code cannot invert stops construction instead of surfacing later as a wrong owner rank | **FIXED** |
| 6 | `amr_forest_owner_rank` | 792 | **the defect site.** Was `cx + Tx*(cy + Ty*cz)` (wrong tree from np = 4 up, measured), then an O(trees) partition walk per point (correct, but lost the O(log P) query). Now: (4) plus `p8est_comm_find_owner` over the replicated markers, with a **constant** guess rather than `mpirank`, then a step to the first non-empty rank | **FIXED** |
| 7 | `amr_forest_search_point` | 630 | leaf search. It never did the bad arithmetic — it visited *every* root tree and tested a float bbox from two `p8est_qcoord_to_vertex` calls per quadrant — so it was correct and O(trees). Now it uses (4) and compares integers, which prunes a non-target tree in three compares **and** makes it share its containment rule with (6) | **FIXED** |
| 8 | `search_point_qf` | 540 | the descent callback for (7): pure integer containment, half-open on the high side | **FIXED** |
| 9 | `amr_forest_brick_cell_of_point` | 253 | (3) exposed, so a consumer gets the *same* half-open reduction rather than writing its own | **FIXED** (new) |
| 10 | `amr_forest_brick_tree_at_cell` | 239 | one table index, bounds-checked | **FIXED** (new) |
| 11 | `amr_forest_fill_brick_tree_map` | 248 | copies the whole table out in lexicographic cell order | **FIXED** (new) |
| 12 | `amr_forest_brick_trees` | 235 | `[Tx, Ty, Tz]`, a shape not an index | **FIXED** (new) |
| 13 | `amr_forest_tree_lower_corner` | 264 | `p8est_qcoord_to_vertex(conn, t, 0, 0, 0)` in physical units — the authority (1) is built from, exposed so the map is gated against **p4est** rather than against a second copy of the same belief | **FIXED** (new) |
| 14 | `amr_forest_owner_rank_by_partition_walk` | 743 | p8est walks its own global partition and supplies `which_tree`; assumes nothing about the numbering. Retained, exported, sharing no line with (6): it is the oracle and the "before" number | **CORRECT** (oracle only) |
| 15 | `partition_point_owner_cb` | 715 | callback for (14); `which_tree` is p4est's argument | **CORRECT** |
| 16 | `amr_forest_search_point_by_vertex_bbox` | 616 | the retained float leaf search; `which_tree` is p4est's argument, one tree visited at a time | **CORRECT** (oracle only) |
| 17 | `search_point_bbox_qf` | 584 | callback for (16); builds the bbox from p4est's `which_tree` | **CORRECT** |
| 18 | `amr_forest_overlapping_ranks` | 817 | *box* → ranks. A positive-volume box genuinely spans trees, so `p8est_search_partition` with p4est-supplied `which_tree` is the right shape, not a defect. Its **degenerate** (zero-volume) path delegates to (6) and therefore inherits the fix — which is how the half-open convention stays the same for a point and a collapsed box | **CORRECT** (point path inherits the fix) |
| 19 | `partition_overlap_cb` | 677 | callback for (18); `which_tree` from p4est | **CORRECT** |
| 20 | `partition_bounds` | 661 | quadrant → physical box from p4est's `which_tree`. The *inverse* direction (tree → coordinates), which is always safe: `p8est_qcoord_to_vertex` is the authority | **CORRECT** |
| 21 | `amr_forest_fill_leaves` | 404 | iterates `first_local_tree..last_local_tree` and writes `tree_id = t` — p4est's own index from p4est's own iteration | **CORRECT** |
| 22 | `amr_forest_fill_ghosts` | 860 | the ghost's tree comes from `ghost->tree_offsets`, p4est's own array | **CORRECT** |
| 23 | `refine_trampoline` | 283 | quadrant → physical centre/size from the callback's `which_tree`, handed to the user criterion. Inverse direction | **CORRECT** |
| 24 | `coarsen_trampoline` | 345 | same, for the sibling family | **CORRECT** |
| 25 | `amr_forest_face_neighbors` | 449 | p8est_mesh `quad_to_quad` / `quad_to_face` / `quad_to_half`; topology, no coordinates and no tree index | **N/A** |
| 26 | `amr_forest_cell_size_at_level` | 438 | `min(scale) / 2^level`; a length, no index | **N/A** |
| 27 | `amr_forest_{mpisize,mpirank,ghost_count,ghost_proc_offsets,mirror_send_count,mirror_proc_offsets,mirror_locals}` | 851–907 | counts and offset arrays straight out of p4est | **N/A** |
| 28 | `amr_init` / `amr_finalize` / `rebuild_mesh` / `amr_forest_destroy` / `amr_forest_write_vtk` | 145–192, 273, 392 | lifecycle; (28) also frees `tree_of_cell` | **N/A** |

## `src/` — the Rust surface

| # | site | line | verdict |
|---|---|---|---|
| 29 | `BrickTreeMap` (`src/brick.rs`) | 44–127 | the map type: `tree_at_cell`, `cell_of_tree`, `tree_ids`, `trees`, `n_trees`, and `is_lexicographic` (exposed so a test can assert it is **false** on the brick it checks — a `2×2×2` map test would pass against the old arithmetic, since there the Morton interleave of one bit per axis *is* the lexicographic index). `cell_of_tree` is built by inverting `tree_of_cell`, so the two directions cannot disagree | **FIXED** (is the fix) |
| 30 | `ForestGrid::new` (`src/forest.rs`) | 341 | reads the shim's table once, here, into the grid. The brick topology does not change under refine/coarsen — only the quadrants inside each tree do — so the map is built once and never invalidated | **FIXED** |
| 31 | `ForestGrid::owner_rank_at` | 700 | FFI to (6). Now O(log P) and no longer formally a function of who asked | **FIXED** |
| 32 | `ForestGrid::find_leaf_at` | 616 | FFI to (7) | **FIXED** |
| 33 | `ForestGrid::brick_cell_at` | 743 | FFI to (9) — the reduction, exposed | **FIXED** (new) |
| 34 | `ForestGrid::tree_at_point` | 764 | (33) composed with `BrickTreeMap::tree_at_cell`. **This is the query a coupling tier wants**: group/shard samples by root tree, or cross-check a `LeafInfo::tree_id` | **FIXED** (new) |
| 35 | `ForestGrid::brick_tree_map` | 733 | borrows the map, so no consumer re-derives the numbering | **FIXED** (new) |
| 36 | `ForestGrid::brick_tree_at_cell` | 785 | FFI to (10) | **FIXED** (new) |
| 37 | `ForestGrid::tree_lower_corner` | 775 | FFI to (13) | **FIXED** (new) |
| 38 | `ForestGrid::owner_rank_at_by_partition_walk` | 720 | FFI to (14); oracle | **CORRECT** (oracle only) |
| 39 | `ForestGrid::find_leaf_at_by_vertex_bbox` | 638 | FFI to (16); oracle | **CORRECT** (oracle only) |
| 40 | `ForestGrid::overlapping_ranks` | 795 | FFI to (18) | **CORRECT** |
| 41 | `ForestGrid::n_trees` | 813 | `trees_x*trees_y*trees_z` — a **count**, not an index, and cross-checked against `BrickTreeMap::n_trees()` in the gate | **CORRECT** |
| 42 | `ForestLayout::tree_extent` | 290 | the affine map's per-axis scale. Used by (3) in the shim and by the gate to invert p4est's vertex answer. No index | **CORRECT** |
| 43 | `ForestGrid::leaves` / `ghosts` | 496, 522 | carry `tree_id` from (21) / (22) | **CORRECT** |
| 44 | `ForestGrid::refine` / `coarsen` / `adapt` | 386, 427, 466 | user criterion receives a physical centre from (23) / (24) | **CORRECT** |
| 45 | `ForestGrid::{cell_size_at_level,uniform_count_at_level,leaf_count,n_local_leaves,mpisize,mpirank,layout,write_vtk,rebuild_leaf_cache,face_neighbors,ghost_proc_offsets,mirror_sends}` | 484–566, 806–840 | no tree index, no point containment | **N/A** |
| 46 | `ForestPartitionDirectory::owner_rank` (`src/partition.rs`) | 37 | delegates to (31). **The coupling-facing entry point**: `dev_couple_dem_cfd` routes a particle position through here, so it inherits both the correct tree and the O(log P) cost without changing a line | **CORRECT** (inherits the fix) |
| 47 | `ForestPartitionDirectory::overlapping_ranks` | 48 | delegates to (40) | **CORRECT** (inherits the fix) |
| 48 | `build_topology` / `ForestMesh` (`src/mesh.rs`) | 92, 251 | builds the flat cell + face list from `grid.leaves()` and `grid.ghosts()`; the tree index it sees is p4est's, and it makes no point query | **N/A** |
| 49 | `locate_in` (`src/mesh.rs`) | 327 | point → **old-geometry index** by linear scan over `(center, size)` boxes. No brick, no tree, and by construction not a partition query: it is solution transfer across a regrid on one rank. Correct as written, but O(N) per point — recorded as a follow-up, **not** changed here | **N/A** |
| 50 | `transfer_recursive` (`src/mesh.rs`) | 353 | sub-octant sampling through (49) | **N/A** |

## What this does *not* close

* `locate_in` (49) is still a linear scan. It is not a tree-index defect and it
  is rank-local, but it is the other per-point query in the crate and the only
  one left whose cost grows with the mesh. A follow-up.
* The empty-rank step in (6) — `p8est_comm_find_owner` can name a rank whose
  partition range is empty when several ranks share a marker, where the
  partition walk's `pfirst` is documented non-empty — is **not gated**. The
  in-process tests cannot produce an empty rank: a forest at `min_level >= 1`
  has at least 8 leaves per tree.
* The map is a property of a **brick** connectivity. A forest built from any
  other `p8est_connectivity_*` would need a different construction; `ForestGrid`
  only builds bricks, and (1) refuses anything whose tree count is not
  `Tx*Ty*Tz`.

## The gate

`tests/brick_tree_map.rs`, on a **3×5×2** brick over non-dyadic, off-origin
bounds. 3×5×2 is the smallest shape that pads asymmetrically on more than one
axis (3→4, 5→8, 2→2). `is_lexicographic()` is asserted **false** first, so the
rest of the file is a gate rather than a tautology: on a `2×2×2` brick the
bit-interleaved order *coincides* with the lexicographic one and a map test
there would pass against the very defect this replaced.
`map_agrees_with_p4est_on_every_padding_shape` then repeats the map-vs-p4est
check over five shapes — `3×5×2`, `3×5×7` (padded on all three axes, by three
different amounts), `5×3×6`, `4×4×1` (all powers of two and still **not**
lexicographic: 8 of 16 trees differ) and `6×1×1` (the one-dimensional case,
where it **is**) — so the claim about *which* shapes coincide is measured rather
than assumed.

1. `map_agrees_with_p4est_vertex_query_for_every_tree` — all 30 trees, both
   directions, against `tree_lower_corner` (= `p8est_qcoord_to_vertex`); the
   recovered logical coordinate is asserted integral to 1e-9 so a `round()`
   cannot paper over a disagreement; bijectivity; out-of-range → `None`; and
   every brick cell's centre reduces to that cell.
2. `fast_owner_query_matches_the_partition_walk_it_replaced` — 810 interior
   points, the O(log P) query against the O(trees) partition walk it shares no
   code with, each resolved leaf's p4est `which_tree` against the map, and the
   owner/leaf-search biconditional on every rank.
3. `point_reduction_is_half_open_on_every_axis` — both domain boundaries on all
   three axes, NaN, ±∞, and out-of-domain.
4. `exact_leaf_face_is_a_tie_between_adjacent_cells` — the one place the two
   containment bases legitimately differ, measured rather than asserted away.
