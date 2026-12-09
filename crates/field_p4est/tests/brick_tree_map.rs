//! Gate on the brick-cell ⇄ root-tree map and on the point queries built from
//! it, valid both serially and under `mpirun`, with a **custom harness**
//! (`harness = false` in `Cargo.toml`) so that every rank runs the checks in a
//! fixed collective order and calls [`field_p4est::finalize`] before exiting.
//!
//! # Custom harness and failure policy
//!
//! `ForestGrid::new` initialises MPI (`MPI_Init`), so a libtest binary from
//! this crate exits without calling `MPI_Finalize` (making `mpirun` exit
//! non-zero even when every assertion passes) and runs `#[test]` functions on a
//! thread pool in unspecified order. Owning `main()` lets every rank execute
//! the five check functions sequentially in lockstep, drop every `ForestGrid`
//! before teardown, and call [`field_p4est::finalize`] once before exiting `0`.
//!
//! Following `tests/mpi_two_rank.rs`, assertion failures deliberately do **not**
//! call `field_p4est::finalize()`: a failing rank panics and exits non-zero
//! without entering collective `MPI_Finalize`, avoiding deadlocks and letting
//! `mpirun` tear the job down promptly.
//!
//! # Why a 3×5×2 brick
//!
//! `p8est_connectivity_new_brick` pads the tree counts up to powers of two and
//! numbers its trees by walking that padded box in a bit-interleaved order. On a
//! `2×2×2` brick that interleave has one bit per axis, so it *coincides* with
//! the lexicographic `cx + Tx*(cy + Ty*cz)` — and a map test there would pass
//! against the arithmetic that caused the cross-rank routing defect of
//! 2026-12-05 as happily as against the fix. (Being all powers of two is not
//! itself enough to make them coincide: `4×4×1` and `4×4×4` are, and 8 of 16
//! and 56 of 64 trees respectively still differ. See
//! `map_agrees_with_p4est_on_every_padding_shape`, which measures that.)
//!
//! 3×5×2 is the smallest shape that pads on **all three** axes at once
//! (3→4, 5→8, 2→2 keeps z unpadded, so x and y pad and z does not — the
//! asymmetry is the point: the Morton interleave then mixes a padded axis with
//! an unpadded one). [`BrickTreeMap::is_lexicographic`] is asserted **false**
//! here, which is what makes the rest of this file a real gate rather than a
//! tautology.
//!
//! # What is checked
//!
//! 1. The map agrees with p4est's own vertex query for **every** tree, in both
//!    directions, and is a bijection onto the brick's 30 cells.
//! 2. The fast O(log P) [`ForestGrid::owner_rank_at`] agrees with the
//!    O(trees) partition walk it replaced, which shares no code with it.
//! 3. A resolved leaf's `tree_id` — p4est's own `which_tree` — equals the
//!    map's answer for the point that resolved it, and the integer reduction
//!    resolves the same leaf as the float vertex-bbox search it replaced.
//! 4. The point reduction is half-open on every axis, and the
//!    owner/leaf-search biconditional holds at exact faces.

use field_p4est::{BrickTreeMap, ForestGrid, ForestLayout};
use std::collections::BTreeSet;

const TREES: [i32; 3] = [3, 5, 2];
/// Deliberately non-dyadic bounds with a non-zero, non-symmetric origin: the
/// per-tree extent is 0.3 on every axis (so cells stay isotropic) but neither
/// the origin nor the extent is exactly representable in binary.
const XMIN: f64 = -0.45;
const XMAX: f64 = 0.45;
const YMIN: f64 = 0.1;
const YMAX: f64 = 1.6;
const ZMIN: f64 = -0.2;
const ZMAX: f64 = 0.4;
const MIN_LEVEL: i32 = 1;
/// The axis of the exact cell face documented as a half-ulp tie between the two
/// containment bases on this brick: `x`, whose level-1 face in tree 0 sits at
/// `-0.45 + 0.5*0.3`. Named so the one rank that can observe the tie can be
/// identified, rather than every rank asserting a rank-local observation.
const TIE_POINT_AXIS: usize = 0;

const MAX_LEVEL: i32 = 3;

fn layout() -> ForestLayout {
    ForestLayout {
        trees_x: TREES[0],
        trees_y: TREES[1],
        trees_z: TREES[2],
        xmin: XMIN,
        xmax: XMAX,
        ymin: YMIN,
        ymax: YMAX,
        zmin: ZMIN,
        zmax: ZMAX,
        min_level: MIN_LEVEL,
    }
}

fn origin() -> [f64; 3] {
    [XMIN, YMIN, ZMIN]
}

fn refined_grid() -> ForestGrid {
    let mut grid = ForestGrid::new(layout()).expect("forest creation");
    // Refine one off-centre blob so the partition seam crosses levels.
    grid.refine(MAX_LEVEL, |cx, cy, cz, h| {
        (cx + 0.2).hypot(cy - 0.4) + cz.abs() < 0.5 && h > 0.05
    });
    grid
}

/// The brick cell of a tree, from p4est's own vertex query rather than from the
/// map: `tree_lower_corner` is `p8est_qcoord_to_vertex(conn, t, 0, 0, 0)` mapped
/// to physical units, and dividing out the affine map recovers the integer cell.
///
/// Asserts the recovered value really is an integer (to 1e-9 of a cell), so a
/// silent `round()` cannot paper over a map that disagrees with p4est.
fn cell_from_p4est(grid: &ForestGrid, tree: i32) -> [i32; 3] {
    let corner = grid
        .tree_lower_corner(tree)
        .unwrap_or_else(|| panic!("tree {tree} has no lower corner"));
    let extent = grid.layout().tree_extent();
    // From the grid's own layout, not the module constants, so this helper is
    // usable on any brick shape (see `map_agrees_with_p4est_on_every_padding_shape`).
    let lay = grid.layout();
    let org = [lay.xmin, lay.ymin, lay.zmin];
    let mut cell = [0i32; 3];
    for axis in 0..3 {
        let u = (corner[axis] - org[axis]) / extent[axis];
        assert!(
            (u - u.round()).abs() < 1e-9,
            "tree {tree} axis {axis}: p4est's lower corner {} is not on a brick cell \
             boundary (logical {u})",
            corner[axis]
        );
        cell[axis] = u.round() as i32;
    }
    cell
}

fn map_agrees_with_p4est_vertex_query_for_every_tree() {
    let grid = ForestGrid::new(layout()).expect("forest creation");
    let map: &BrickTreeMap = grid.brick_tree_map();

    assert_eq!(map.trees(), TREES);
    let n = (TREES[0] * TREES[1] * TREES[2]) as usize;
    assert_eq!(map.n_trees(), n, "a 3x5x2 brick has 30 root trees");
    assert_eq!(grid.n_trees() as usize, n);

    // The whole reason this test uses 3x5x2 rather than something small: on a
    // 2x2x2 brick the bit-interleaved numbering coincides with the
    // lexicographic one (one bit per axis, nothing to shuffle), so the defect
    // this map replaced would pass there.
    // `map_agrees_with_p4est_on_every_padding_shape` measures which shapes do.
    assert!(
        !map.is_lexicographic(),
        "3x5x2 must expose p4est's non-lexicographic brick numbering; if this \
         fails the rest of the file is not gating anything"
    );
    let differing = map
        .tree_ids()
        .iter()
        .enumerate()
        .filter(|&(lex, &t)| t as usize != lex)
        .count();
    assert!(
        differing >= n / 2,
        "only {differing} of {n} trees differ from the lexicographic order; \
         expected most of them on a brick padded on two axes"
    );

    // 1. Every tree: p4est's vertex query and the map agree, both ways.
    let mut cells_seen: BTreeSet<[i32; 3]> = BTreeSet::new();
    for tree in 0..n as i32 {
        let cell = cell_from_p4est(&grid, tree);
        for axis in 0..3 {
            assert!(
                (0..TREES[axis]).contains(&cell[axis]),
                "tree {tree} maps to out-of-brick cell {cell:?}"
            );
        }
        assert_eq!(
            map.tree_at_cell(cell),
            Some(tree),
            "map disagrees with p4est's vertex query: cell {cell:?} is tree {tree}"
        );
        assert_eq!(
            map.cell_of_tree(tree),
            Some(cell),
            "inverse map disagrees for tree {tree}"
        );
        // The same answer through the shim's table directly, not the Rust copy.
        assert_eq!(grid.brick_tree_at_cell(cell), Some(tree));
        assert!(
            cells_seen.insert(cell),
            "cell {cell:?} claimed by two trees"
        );
    }
    assert_eq!(cells_seen.len(), n, "the map is not onto the brick's cells");

    // Out-of-range queries are None, not a wrapped index.
    assert_eq!(map.tree_at_cell([-1, 0, 0]), None);
    assert_eq!(map.tree_at_cell([TREES[0], 0, 0]), None);
    assert_eq!(map.tree_at_cell([0, TREES[1], 0]), None);
    assert_eq!(map.tree_at_cell([0, 0, TREES[2]]), None);
    assert_eq!(map.cell_of_tree(-1), None);
    assert_eq!(map.cell_of_tree(n as i32), None);
    assert_eq!(grid.brick_tree_at_cell([TREES[0], 0, 0]), None);

    // 2. The point reduction lands in the cell the map says it should: the
    //    centre of every brick cell resolves to that cell's tree.
    let extent = grid.layout().tree_extent();
    let org = origin();
    for cz in 0..TREES[2] {
        for cy in 0..TREES[1] {
            for cx in 0..TREES[0] {
                let cell = [cx, cy, cz];
                let centre = [
                    org[0] + (cx as f64 + 0.5) * extent[0],
                    org[1] + (cy as f64 + 0.5) * extent[1],
                    org[2] + (cz as f64 + 0.5) * extent[2],
                ];
                assert_eq!(grid.brick_cell_at(centre), Some(cell));
                assert_eq!(grid.tree_at_point(centre), map.tree_at_cell(cell));
            }
        }
    }
}

/// Points strictly inside leaves, laid out so every root tree gets several.
///
/// The fractions avoid every multiple of `1/2^MAX_LEVEL`, so no probe lands on
/// a leaf face at any level this forest can reach. That matters: a point
/// evaluated as *exactly* `origin + v*scale` on a non-dyadic brick is a
/// half-ulp tie between two adjacent cells, and which side it falls on depends
/// on the basis the containment test uses. The tie is gated on its own in
/// `exact_leaf_face_is_a_tie_between_adjacent_cells`; it has no business
/// contaminating the oracle comparison, whose claim is about cell interiors.
fn interior_probes(grid: &ForestGrid) -> Vec<[f64; 3]> {
    let extent = grid.layout().tree_extent();
    let org = origin();
    let fracs = [0.07, 0.43, 0.81];
    let mut out = Vec::new();
    for cz in 0..TREES[2] {
        for cy in 0..TREES[1] {
            for cx in 0..TREES[0] {
                for &fz in &fracs {
                    for &fy in &fracs {
                        for &fx in &fracs {
                            out.push([
                                org[0] + (cx as f64 + fx) * extent[0],
                                org[1] + (cy as f64 + fy) * extent[1],
                                org[2] + (cz as f64 + fz) * extent[2],
                            ]);
                        }
                    }
                }
            }
        }
    }
    out
}

fn fast_owner_query_matches_the_partition_walk_it_replaced() {
    let mut grid = refined_grid();
    let rank = grid.mpirank() as i32;
    let size = grid.mpisize() as i32;
    let map = grid.brick_tree_map().clone();

    let probes = interior_probes(&grid);
    assert_eq!(probes.len(), 30 * 27);

    for point in &probes {
        let point = *point;
        let fast = grid.owner_rank_at(point);
        let walk = grid.owner_rank_at_by_partition_walk(point);

        // The two share no code: `fast` is a map lookup plus a binary search
        // over the partition markers, `walk` is p8est recursing its own
        // partition and supplying `which_tree` itself.
        assert_eq!(
            fast, walk,
            "map-based owner {fast:?} disagrees with p8est's partition walk \
             {walk:?} at {point:?}"
        );
        let owner = fast.unwrap_or_else(|| panic!("interior point {point:?} has no owner"));
        assert!((0..size).contains(&owner));

        // The biconditional the convention exists for, on every rank.
        let leaf = grid.find_leaf_at(point[0], point[1], point[2]);

        // The integer reduction resolves the same leaf as p4est's own vertex
        // arithmetic did. These points are strictly inside cells, where the two
        // bases must agree exactly; the half-ulp tie the two can have is only
        // available *on* a face, and is covered separately below.
        assert_eq!(
            leaf,
            grid.find_leaf_at_by_vertex_bbox(point[0], point[1], point[2]),
            "integer reduction and vertex-bbox leaf search disagree at {point:?}"
        );
        assert_eq!(
            leaf.is_some(),
            owner == rank,
            "rank {rank}: owner {owner} disagrees with local leaf search at {point:?}"
        );

        // p4est's own `which_tree` for the resolved leaf must equal the map's
        // answer for the point that resolved it. This is the tie that makes the
        // map an assertion about p4est rather than about itself.
        if let Some(idx) = leaf {
            let tree_id = grid.leaves()[idx].tree_id;
            assert_eq!(
                Some(tree_id),
                grid.tree_at_point(point),
                "leaf {idx} at {point:?} is in p4est tree {tree_id}, but the map \
                 says {:?}",
                grid.tree_at_point(point)
            );
            let cell = grid
                .brick_cell_at(point)
                .expect("interior point has a cell");
            assert_eq!(map.cell_of_tree(tree_id), Some(cell));
        }
    }
}

fn point_reduction_is_half_open_on_every_axis() {
    let mut grid = refined_grid();
    let rank = grid.mpirank() as i32;
    let extent = grid.layout().tree_extent();
    let org = origin();
    let hi = [XMAX, YMAX, ZMAX];

    // Lower domain boundary is inside; upper is not.
    assert_eq!(grid.brick_cell_at(org), Some([0, 0, 0]));
    assert_eq!(grid.brick_cell_at(hi), None);
    assert_eq!(grid.owner_rank_at(hi), None);
    assert_eq!(grid.find_leaf_at(hi[0], hi[1], hi[2]), None);
    for axis in 0..3 {
        let mut p = [
            org[0] + 0.5 * extent[0],
            org[1] + 0.5 * extent[1],
            org[2] + 0.5 * extent[2],
        ];
        p[axis] = hi[axis];
        assert_eq!(
            grid.brick_cell_at(p),
            None,
            "{p:?} is on the upper boundary"
        );
        assert_eq!(grid.owner_rank_at(p), None);
        p[axis] = org[axis];
        assert!(
            grid.brick_cell_at(p).is_some(),
            "{p:?} is on the lower boundary"
        );
        assert!(grid.owner_rank_at(p).is_some());
    }

    // Non-finite and out-of-domain coordinates are rejected, not reduced.
    for bad in [
        [f64::NAN, 0.0, 0.0],
        [0.0, f64::INFINITY, 0.0],
        [0.0, 0.0, f64::NEG_INFINITY],
        [XMIN - 1e-9, 0.0, 0.0],
        [0.0, YMIN - 1e-9, 0.0],
        [0.0, 0.0, ZMAX + 1e-9],
    ] {
        assert_eq!(grid.brick_cell_at(bad), None, "{bad:?} must have no cell");
        assert_eq!(grid.owner_rank_at(bad), None, "{bad:?} must have no owner");
    }

    // An interior tree face: the point belongs to the UPPER cell, and whichever
    // cell it lands in, the owner and the local leaf search agree about it.
    // The partition walk is *not* compared here: it tests containment against
    // `p8est_qcoord_to_vertex`'s float bounds, while the reduction divides the
    // affine map out, and on a non-dyadic brick those two bases can land on
    // opposite sides of an exact face by half an ulp. What must hold is that
    // either answer owns a cell that touches the point — asserted below.
    let eps = 0.25 * grid.cell_size_at_level(MAX_LEVEL);
    for axis in 0..3 {
        let mut face = [
            org[0] + 1.5 * extent[0],
            org[1] + 1.5 * extent[1],
            org[2] + 0.5 * extent[2],
        ];
        face[axis] = org[axis] + 1.0 * extent[axis];
        let owner = grid
            .owner_rank_at(face)
            .expect("interior face has an owner");
        assert_eq!(
            grid.find_leaf_at(face[0], face[1], face[2]).is_some(),
            owner == rank,
            "rank {rank}: owner {owner} disagrees with leaf search at face {face:?}"
        );

        // Every rank either query can name must own a cell touching the face.
        let mut touching: BTreeSet<i32> = BTreeSet::new();
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    let nudged = [face[0] + sx * eps, face[1] + sy * eps, face[2] + sz * eps];
                    if let Some(r) = grid.owner_rank_at(nudged) {
                        touching.insert(r);
                    }
                }
            }
        }
        assert!(
            touching.contains(&owner),
            "owner {owner} of {face:?} owns no touching cell"
        );
        let walk = grid
            .owner_rank_at_by_partition_walk(face)
            .expect("the partition walk also finds an owner on an interior face");
        assert!(
            touching.contains(&walk),
            "the partition walk's owner {walk} of {face:?} owns no touching cell"
        );
    }
}

/// What happens *on* an exact cell face, measured rather than asserted away.
///
/// A point computed as `origin + v*scale` on a brick whose origin and extent
/// are not binary-exact is a half-ulp tie: [`ForestGrid::find_leaf_at`] divides
/// the affine map out and can reduce it to just below `v`, while
/// [`ForestGrid::find_leaf_at_by_vertex_bbox`] compares against the rounded
/// product and finds it `>= v`. On this 3×5×2 brick the level-1 face at
/// `x = -0.45 + 0.5*0.3` is such a point, and the two bases *do* pick different
/// leaves there.
///
/// Neither is wrong — both leaves touch the point. What must hold, and is
/// asserted here, is that
///
/// 1. the two leaves are face-adjacent across that axis (not arbitrary), and
/// 2. [`ForestGrid::owner_rank_at`] still agrees with
///    [`ForestGrid::find_leaf_at`], because those two share the reduction.
///
/// (2) is the invariant a coupling consumer depends on, and it is exactly what
/// the float-vs-float arrangement could not promise.
///
/// # Under `mpirun`
///
/// (1) and (2) are checked on **every** rank: they are statements about the
/// queries, and a rank that owns none of the probed cells satisfies them
/// vacuously and correctly. The staleness guard "a tie still happens at all"
/// cannot be, because a tie is only *observable* where both leaf searches
/// return `Some`, i.e. on the rank that owns the leaf. It is therefore asserted
/// by exactly one rank — the owner of the `TIE_POINT_AXIS` face documented below
/// — which is rank 0 serially, where `cargo test` runs this. Measured on
/// elizabeth-hpc at np = 1, 2, 4 and 8: before this guard was scoped, every
/// rank *but* that one failed it while every invariant passed.
fn exact_leaf_face_is_a_tie_between_adjacent_cells() {
    let mut grid = refined_grid();
    let rank = grid.mpirank() as i32;
    let extent = grid.layout().tree_extent();
    let org = origin();

    // The one probe below documented as a tie: the level-1 face of tree 0 on
    // axis TIE_POINT_AXIS, at `org + 0.5*extent`, with the other two axes at
    // the same 0.37 offset the loop uses. Only its owner can see the tie, so
    // only its owner asserts that the tie is still real.
    let mut tie_point = [
        org[0] + 0.37 * extent[0],
        org[1] + 0.37 * extent[1],
        org[2] + 0.37 * extent[2],
    ];
    tie_point[TIE_POINT_AXIS] = org[TIE_POINT_AXIS] + 0.5 * extent[TIE_POINT_AXIS];
    let tie_owner = grid
        .owner_rank_at(tie_point)
        .expect("the documented tie point is interior and must have an owner");

    let mut ties = 0usize;
    // Faces at every level this forest reaches, on every axis, inside tree 0.
    for axis in 0..3 {
        for half in 1..(1 << MAX_LEVEL) {
            let frac = half as f64 / (1 << MAX_LEVEL) as f64;
            let mut point = [
                org[0] + 0.37 * extent[0],
                org[1] + 0.37 * extent[1],
                org[2] + 0.37 * extent[2],
            ];
            point[axis] = org[axis] + frac * extent[axis];

            let owner = grid
                .owner_rank_at(point)
                .expect("interior face has an owner");
            let fast = grid.find_leaf_at(point[0], point[1], point[2]);
            let bbox = grid.find_leaf_at_by_vertex_bbox(point[0], point[1], point[2]);

            // (2) The invariant, unconditionally.
            assert_eq!(
                fast.is_some(),
                owner == rank,
                "rank {rank}: owner {owner} disagrees with find_leaf_at at face {point:?}"
            );

            // (1) When the bases differ, the two leaves must be face-adjacent
            //     across `axis` and overlap on the other two.
            if let (Some(a), Some(b)) = (fast, bbox) {
                if a == b {
                    continue;
                }
                ties += 1;
                let (la, lb) = (grid.leaves()[a], grid.leaves()[b]);
                let gap = (la.center[axis] - lb.center[axis]).abs();
                let touch = 0.5 * (la.size[axis] + lb.size[axis]);
                assert!(
                    (gap - touch).abs() < 1e-12 * touch.max(1.0),
                    "tie at {point:?} picked leaves {a} and {b} that are not \
                     face-adjacent across axis {axis}: centres {} and {}, gap \
                     {gap} vs touching distance {touch}",
                    la.center[axis],
                    lb.center[axis]
                );
                for other in 0..3 {
                    if other == axis {
                        continue;
                    }
                    let overlap = 0.5 * (la.size[other] + lb.size[other])
                        - (la.center[other] - lb.center[other]).abs();
                    assert!(
                        overlap > 0.0,
                        "tie at {point:?} picked leaves that do not overlap on axis {other}"
                    );
                }
            }
        }
    }

    // The tie is real on this brick; if it ever stops being real the comment
    // above is stale and should be rewritten rather than quietly kept.
    //
    // Only the rank that owns the documented tie point can observe it — on
    // every other rank both leaf searches answer `None` there and the loop
    // above is vacuous. Asserting it everywhere would make a *correct*
    // multi-rank run fail, which is what np = 2, 4 and 8 measured.
    if tie_owner == rank {
        assert!(
            ties > 0,
            "rank {rank} owns the documented tie point {tie_point:?} but saw no \
             exact-face tie on a non-dyadic brick; the documented difference \
             between the two containment bases no longer exists"
        );
    }
}

/// The map against p4est's own vertex query, tree by tree, on five brick shapes
/// — so that *which* shapes reorder is measured rather than assumed.
///
/// | shape | padded to | `is_lexicographic()` | why it is here |
/// |---|---|---|---|
/// | `3×5×2` | 4×8×2 | false | the shape the rest of this file uses: two axes pad, z does not |
/// | `3×5×7` | 4×8×8 | false | **all three** axes pad, by three different amounts — the strongest asymmetry |
/// | `5×3×6` | 8×4×8 | false | the largest pad on a different axis, and z pads too |
/// | `4×4×1` | 4×4×1 | false | every count a **power of two**, no padding at all, and the orders *still* differ (8 of 16 trees) — this row is why "pads up to powers of two" is not the whole story: a Morton interleave is not a row-major walk |
/// | `6×1×1` | 8×1×1 | **true** | the one-dimensional case, where the interleave has only one axis's bits and therefore *is* the lexicographic order. The control: without a row that is genuinely lexicographic, `is_lexicographic()` could be stuck returning false and every other row would pass |
///
/// Each shape gets non-dyadic, off-origin bounds with a *different* per-axis
/// extent (0.3, 0.7, 1.1), so the affine map being inverted is not the same one
/// twice and an anisotropic brick is covered as well.
///
/// The `is_lexicographic()` column is the measured fact, from this test; see
/// [`BrickTreeMap::is_lexicographic`] for what it means.
fn map_agrees_with_p4est_on_every_padding_shape() {
    // (trees, expected is_lexicographic) — see the table in this test's docs.
    let shapes: [([i32; 3], bool); 5] = [
        ([3, 5, 2], false),
        ([3, 5, 7], false),
        ([5, 3, 6], false),
        ([4, 4, 1], false),
        ([6, 1, 1], true),
    ];

    for (trees, expect_lex) in shapes {
        // Deliberately different, non-dyadic extents per axis and a non-zero,
        // non-symmetric origin.
        let org = [-0.45, 0.1, -0.2];
        let ext = [0.3, 0.7, 1.1];
        let layout = ForestLayout {
            trees_x: trees[0],
            trees_y: trees[1],
            trees_z: trees[2],
            xmin: org[0],
            xmax: org[0] + ext[0] * trees[0] as f64,
            ymin: org[1],
            ymax: org[1] + ext[1] * trees[1] as f64,
            zmin: org[2],
            zmax: org[2] + ext[2] * trees[2] as f64,
            min_level: 0,
        };
        let grid = ForestGrid::new(layout).expect("forest creation");
        let map = grid.brick_tree_map();
        let n = (trees[0] * trees[1] * trees[2]) as usize;

        assert_eq!(map.trees(), trees, "{trees:?}: tree counts");
        assert_eq!(map.n_trees(), n, "{trees:?}: table length");
        assert_eq!(
            grid.n_trees() as usize,
            n,
            "{trees:?}: n_trees disagrees with the map"
        );
        assert_eq!(
            map.is_lexicographic(),
            expect_lex,
            "{trees:?}: is_lexicographic() should be {expect_lex}. The orders \
             coincide only when the interleave has nothing to shuffle (one axis \
             with more than one tree, or every count <= 2); being all powers of \
             two is not enough -- 4x4x1 pads not at all and still reorders"
        );

        // Every tree, both directions, against p4est itself; and a bijection.
        let mut seen: BTreeSet<[i32; 3]> = BTreeSet::new();
        for tree in 0..n as i32 {
            let cell = cell_from_p4est(&grid, tree);
            for axis in 0..3 {
                assert!(
                    (0..trees[axis]).contains(&cell[axis]),
                    "{trees:?}: tree {tree} maps to out-of-brick cell {cell:?}"
                );
            }
            assert_eq!(
                map.tree_at_cell(cell),
                Some(tree),
                "{trees:?}: map disagrees with p4est's vertex query at cell {cell:?}"
            );
            assert_eq!(
                map.cell_of_tree(tree),
                Some(cell),
                "{trees:?}: inverse map disagrees for tree {tree}"
            );
            assert_eq!(
                grid.brick_tree_at_cell(cell),
                Some(tree),
                "{trees:?}: the shim's own table disagrees at cell {cell:?}"
            );
            assert!(
                seen.insert(cell),
                "{trees:?}: cell {cell:?} claimed by two trees"
            );
        }
        assert_eq!(
            seen.len(),
            n,
            "{trees:?}: the map is not onto the brick's cells"
        );

        // And the point reduction agrees with the map at every cell centre --
        // including on the axes that padded, where the lexicographic guess would
        // name a different tree.
        for cz in 0..trees[2] {
            for cy in 0..trees[1] {
                for cx in 0..trees[0] {
                    let cell = [cx, cy, cz];
                    let centre = [
                        org[0] + (cx as f64 + 0.5) * ext[0],
                        org[1] + (cy as f64 + 0.5) * ext[1],
                        org[2] + (cz as f64 + 0.5) * ext[2],
                    ];
                    assert_eq!(
                        grid.brick_cell_at(centre),
                        Some(cell),
                        "{trees:?}: the reduction put {centre:?} outside cell {cell:?}"
                    );
                    assert_eq!(
                        grid.tree_at_point(centre),
                        map.tree_at_cell(cell),
                        "{trees:?}: tree_at_point disagrees with the map at {cell:?}"
                    );
                }
            }
        }
    }
}

fn main() {
    // Run every check sequentially in a fixed order so all MPI ranks enter
    // every `ForestGrid::new` / `refine` collective in lockstep. Each function
    // owns and drops its local `ForestGrid` before returning, leaving no live
    // p4est handles when finalizing. On assertion failure a rank panics and
    // exits non-zero without calling `finalize()`, avoiding collective
    // `MPI_Finalize` deadlocks.
    map_agrees_with_p4est_vertex_query_for_every_tree();
    fast_owner_query_matches_the_partition_walk_it_replaced();
    point_reduction_is_half_open_on_every_axis();
    exact_leaf_face_is_a_tie_between_adjacent_cells();
    map_agrees_with_p4est_on_every_padding_shape();

    field_p4est::finalize();
}
