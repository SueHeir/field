//! Per-point cost of the forest's spatial queries, before and after the
//! brick-cell → tree map.
//!
//! Both implementations are in the shipped binary, which is what makes this a
//! before/after on **one** host and one forest rather than a comparison of two
//! builds:
//!
//! * `owner_rank_at_by_partition_walk` — the "before" shape. p8est recurses its
//!   own global partition and supplies `which_tree`, so it assumes nothing about
//!   the brick numbering, at the cost of one point callback per **root tree**
//!   per query.
//! * `owner_rank_at` — the "after". One `BrickTreeMap` lookup, then a binary
//!   search over the replicated partition markers: O(log P), no per-tree work.
//!
//! The same before/after is available for the rank-local leaf search, whose
//! float basis is kept as `find_leaf_at_by_vertex_bbox`: it builds a physical
//! bounding box from two `p8est_qcoord_to_vertex` calls per visited quadrant,
//! where `find_leaf_at` now prunes a non-target root tree in three integer
//! compares.
//!
//! The sweep raises the tree count per axis, so the curves separate in the
//! brick size — which is the whole claim.
//!
//! Run (release, or the numbers are meaningless):
//!
//! ```text
//! cargo run --release -p field_p4est --example point_query_cost -- [points] [max_level]
//! ```
//!
//! Every row also cross-checks, on every sampled point, the two owner queries
//! against each other **and** the map's tree against p4est's own `which_tree`
//! for the leaf the point resolved to, printing the disagreement count — so a
//! cost number can never be reported for a query that stopped being correct.
//! The owner half of that only bites under `mpirun` (serially every in-domain
//! point answers rank 0 either way); the `which_tree` half bites serially.

use field_p4est::{ForestGrid, ForestLayout};
use std::time::Instant;

/// Trees per axis for each row of the sweep (so 8, 64, 216, 512, 1000 trees).
const TREES_PER_AXIS: [i32; 5] = [2, 4, 6, 8, 10];

/// A deterministic, allocation-free scatter of sample points over the domain.
/// A plain LCG: the sample must be the same on every host and every run, and
/// must not favour cell centres (a lattice would hit faces systematically).
struct Lcg(u64);

impl Lcg {
    fn next_unit(&mut self) -> f64 {
        // Numerical Recipes' 64-bit LCG constants; we only need the high bits.
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn sample_points(n: usize, lo: [f64; 3], hi: [f64; 3]) -> Vec<[f64; 3]> {
    let mut rng = Lcg(0x5EED_1234_ABCD_0001);
    (0..n)
        .map(|_| {
            let mut p = [0.0; 3];
            for axis in 0..3 {
                // Half-open on purpose: the upper boundary has no owner, and a
                // timing loop must not spend its samples on `None`.
                p[axis] = lo[axis] + rng.next_unit() * (hi[axis] - lo[axis]);
            }
            p
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let points: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let max_level: i32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);

    println!("# field_p4est point-query cost");
    println!("# points={points} max_level={max_level}");
    println!(
        "# {:>5} {:>6} {:>8} {:>13} {:>13} {:>8} {:>12} {:>13} {:>8} {:>8}",
        "T/ax",
        "trees",
        "leaves",
        "owner_map_ns",
        "owner_walk_ns",
        "owner_x",
        "leaf_int_ns",
        "leaf_bbox_ns",
        "leaf_x",
        "disagree"
    );

    let mut all_agree = true;

    for &t in &TREES_PER_AXIS {
        // Isotropic cells: equal physical extent per tree on every axis. The
        // bounds are deliberately non-dyadic and off-origin.
        let extent = 0.3;
        let lo = [-0.45, 0.1, -0.2];
        let hi = [
            lo[0] + extent * t as f64,
            lo[1] + extent * t as f64,
            lo[2] + extent * t as f64,
        ];
        let layout = ForestLayout {
            trees_x: t,
            trees_y: t,
            trees_z: t,
            xmin: lo[0],
            xmax: hi[0],
            ymin: lo[1],
            ymax: hi[1],
            zmin: lo[2],
            zmax: hi[2],
            min_level: 1,
        };
        let mut grid = match ForestGrid::new(layout) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("forest creation failed at {t} trees/axis: {e}");
                std::process::exit(1);
            }
        };
        let centre = [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ];
        let radius = 0.25 * (hi[0] - lo[0]);
        grid.refine(max_level, |cx, cy, cz, h| {
            let r =
                ((cx - centre[0]).powi(2) + (cy - centre[1]).powi(2) + (cz - centre[2]).powi(2))
                    .sqrt();
            r < radius && h > 0.5 * extent / (1 << max_level) as f64
        });

        let probes = sample_points(points, lo, hi);

        // Correctness first: a cost number for a wrong query is worthless.
        //
        // Two independent checks, because on a single rank the owner comparison
        // alone is weak (every in-domain point answers 0 either way, so a wrong
        // *tree* would still agree). The second check is the one that bites
        // serially: p4est's own `which_tree` for the leaf the point resolved to
        // must equal the map's tree for that point. Under `mpirun` the owner
        // comparison becomes strong as well.
        let mut disagree = 0usize;
        for &p in &probes {
            if grid.owner_rank_at(p) != grid.owner_rank_at_by_partition_walk(p) {
                disagree += 1;
            }
            if let Some(idx) = grid.find_leaf_at(p[0], p[1], p[2]) {
                if Some(grid.leaves()[idx].tree_id) != grid.tree_at_point(p) {
                    disagree += 1;
                }
            }
        }
        if disagree != 0 {
            all_agree = false;
        }

        // Accumulate the answers so nothing can be optimised away.
        let start = Instant::now();
        let mut acc = 0i64;
        for &p in &probes {
            acc += grid.owner_rank_at(p).unwrap_or(-1) as i64;
        }
        let map_ns = start.elapsed().as_secs_f64() * 1e9 / points as f64;

        let start = Instant::now();
        let mut acc_walk = 0i64;
        for &p in &probes {
            acc_walk += grid.owner_rank_at_by_partition_walk(p).unwrap_or(-1) as i64;
        }
        let walk_ns = start.elapsed().as_secs_f64() * 1e9 / points as f64;

        let start = Instant::now();
        let mut acc_leaf = 0i64;
        for &p in &probes {
            acc_leaf += grid.find_leaf_at(p[0], p[1], p[2]).map_or(-1, |i| i as i64);
        }
        let leaf_ns = start.elapsed().as_secs_f64() * 1e9 / points as f64;

        let start = Instant::now();
        let mut acc_bbox = 0i64;
        for &p in &probes {
            acc_bbox += grid
                .find_leaf_at_by_vertex_bbox(p[0], p[1], p[2])
                .map_or(-1, |i| i as i64);
        }
        let bbox_ns = start.elapsed().as_secs_f64() * 1e9 / points as f64;
        assert_eq!(
            acc_leaf, acc_bbox,
            "the two leaf searches resolved different leaves on this sample"
        );

        assert_eq!(acc, acc_walk, "the two owner queries summed differently");
        assert!(
            acc_leaf >= -(points as i64),
            "leaf search accumulator sanity"
        );

        println!(
            "  {:>5} {:>6} {:>8} {:>13.1} {:>13.1} {:>7.1}x {:>12.1} {:>13.1} {:>7.1}x {:>8}",
            t,
            grid.n_trees(),
            grid.leaf_count(),
            map_ns,
            walk_ns,
            walk_ns / map_ns,
            leaf_ns,
            bbox_ns,
            bbox_ns / leaf_ns,
            disagree,
        );
    }

    println!(
        "# owner_map  = BrickTreeMap lookup + p8est_comm_find_owner  (O(log P))\n\
         # owner_walk = p8est_search_partition callback per root tree (O(T)) -- the \"before\"\n\
         # leaf_int   = same reduction, then integer containment in the descent\n\
         # leaf_bbox  = p8est_qcoord_to_vertex bbox per visited quadrant (O(T)) -- the \"before\""
    );
    if all_agree {
        println!("RESULT: all sampled points agree between the two owner queries");
    } else {
        println!("RESULT: FAIL - the two owner queries disagree on some sampled point");
    }

    field_p4est::finalize();
    if !all_agree {
        std::process::exit(1);
    }
}
