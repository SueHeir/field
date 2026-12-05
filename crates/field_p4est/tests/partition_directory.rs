//! Coupling ownership directory tests, valid both serially and under mpirun.
//!
//! The boundary test below is the in-process half of the gate on
//! `owner_rank_at`'s half-open convention: it asserts, **on whichever rank runs
//! it**, that the global owner directory and p4est's own rank-local leaf search
//! answer about the same cell at all eight domain corners and all six face
//! centres. That biconditional is what forces rank agreement — a rank that
//! named a different owner than its peers would be the one whose own leaf
//! search contradicted it. The cross-rank half (all ranks printing the same
//! owner list, compared between processes) is `tests/mpi_two_rank.rs` plus
//! `tests/mpi_two_rank_gate.py`.

use field_core::Bounds3;
use field_p4est::{ForestGrid, ForestLayout, ForestPartitionDirectory};

const XMIN: f64 = -1.0;
const XMAX: f64 = 1.0;
const YMIN: f64 = 0.0;
const YMAX: f64 = 1.0;
const ZMIN: f64 = 2.0;
const ZMAX: f64 = 2.5;
const MAX_LEVEL: i32 = 3;

fn layout() -> ForestLayout {
    ForestLayout {
        trees_x: 4,
        trees_y: 2,
        trees_z: 1,
        xmin: XMIN,
        xmax: XMAX,
        ymin: YMIN,
        ymax: YMAX,
        zmin: ZMIN,
        zmax: ZMAX,
        min_level: 1,
    }
}

/// The eight domain corners, then the six face centres, in that order.
fn boundary_probes() -> Vec<[f64; 3]> {
    let mut probes = Vec::with_capacity(14);
    for &x in &[XMIN, XMAX] {
        for &y in &[YMIN, YMAX] {
            for &z in &[ZMIN, ZMAX] {
                probes.push([x, y, z]);
            }
        }
    }
    let mid = [
        0.5 * (XMIN + XMAX),
        0.5 * (YMIN + YMAX),
        0.5 * (ZMIN + ZMAX),
    ];
    for axis in 0..3 {
        for &edge in &[[XMIN, YMIN, ZMIN][axis], [XMAX, YMAX, ZMAX][axis]] {
            let mut p = mid;
            p[axis] = edge;
            probes.push(p);
        }
    }
    probes
}

/// Whether any coordinate sits on the domain's **upper** boundary, which under
/// the half-open convention means no cell contains the point.
fn on_upper_boundary(point: [f64; 3]) -> bool {
    (0..3).any(|axis| point[axis] == [XMAX, YMAX, ZMAX][axis])
}

/// The same point moved a quarter of the finest cell off every upper boundary
/// it touches, so it lands strictly inside the cell that abuts that boundary.
fn nudged_inward(point: [f64; 3], eps: f64) -> [f64; 3] {
    let mut out = point;
    for axis in 0..3 {
        if out[axis] == [XMAX, YMAX, ZMAX][axis] {
            out[axis] -= eps;
        }
    }
    out
}

#[test]
fn directory_queries_current_adaptive_partition_without_communication() {
    let mut grid = ForestGrid::new(layout()).expect("forest creation");
    grid.refine(MAX_LEVEL, |cx, cy, _cz, h| {
        cx < 0.25 && cy < 0.75 && h > 0.04
    });

    let size = grid.mpisize() as i32;
    let rank = grid.mpirank() as i32;
    let probe_points = [
        [-1.0, 0.0, 2.0],
        [-0.75, 0.2, 2.1],
        [0.0, 0.5, 2.25],
        [0.8, 0.9, 2.4],
    ];
    // Cross-check the global owner directory against p8est's independent
    // rank-local leaf search on every process.
    for point in &probe_points[1..4] {
        let point = *point;
        let owner = grid.owner_rank_at(point).unwrap();
        assert_eq!(
            grid.find_leaf_at(point[0], point[1], point[2]).is_some(),
            owner == rank,
            "global owner must match local leaf search at {point:?}"
        );
    }

    let directory = ForestPartitionDirectory::new(&grid);
    assert_eq!(directory.role_size(), size);
    for point in probe_points {
        let owner = directory
            .owner_rank(point)
            .expect("in-domain point has an owner");
        assert!((0..size).contains(&owner));
        assert_eq!(
            directory.overlapping_ranks(Bounds3::new(point, point)),
            vec![owner]
        );
    }
    assert_eq!(directory.owner_rank([-1.01, 0.5, 2.25]), None);
    assert_eq!(directory.owner_rank([0.0, 1.01, 2.25]), None);

    let all: Vec<i32> = (0..size).collect();
    assert_eq!(
        directory.overlapping_ranks(Bounds3::new([-1.0, 0.0, 2.0], [1.0, 1.0, 2.5])),
        all,
    );

    let support = Bounds3::new([-0.1, 0.1, 2.1], [0.1, 0.9, 2.4]);
    let overlapping = directory.overlapping_ranks(support);
    assert!(!overlapping.is_empty());
    assert!(overlapping.windows(2).all(|pair| pair[0] < pair[1]));
    for point in [[0.0, 0.2, 2.2], [0.0, 0.5, 2.25], [0.0, 0.8, 2.3]] {
        assert!(overlapping.contains(&directory.owner_rank(point).unwrap()));
    }
}

/// All eight domain corners and all six face centres, gated on the half-open
/// convention `owner_rank_at` documents. Every assertion holds independently on
/// every rank, which is what makes this meaningful under `mpirun` as well as
/// serially.
#[test]
fn closed_boundary_ownership_is_half_open_and_agrees_with_leaf_search() {
    let mut grid = ForestGrid::new(layout()).expect("forest creation");
    grid.refine(MAX_LEVEL, |cx, cy, _cz, h| {
        cx < 0.25 && cy < 0.75 && h > 0.04
    });

    let size = grid.mpisize() as i32;
    let rank = grid.mpirank() as i32;
    // A quarter of the finest cell: large enough to clear any float wobble at
    // the boundary, small enough to stay inside the cell that abuts it.
    let eps = 0.25 * grid.cell_size_at_level(MAX_LEVEL);
    assert!(eps > 0.0, "finest cell size must be positive");

    for point in boundary_probes() {
        let owner = grid.owner_rank_at(point);
        let found_here = grid.find_leaf_at(point[0], point[1], point[2]).is_some();

        // The invariant the convention exists for: a point has an owner iff
        // that owner can resolve it to one of its own leaves. Checked on every
        // rank, so a rank that disagreed with its peers about the owner would
        // be the one that failed here.
        assert_eq!(
            found_here,
            owner == Some(rank),
            "rank {rank}: owner {owner:?} disagrees with local leaf search \
             ({found_here}) at {point:?}"
        );

        if on_upper_boundary(point) {
            // Half-open cells: nothing contains a point on the upper boundary.
            assert_eq!(
                owner, None,
                "rank {rank}: {point:?} is on the closed upper boundary and \
                 must have no owner under the half-open convention"
            );
            assert!(
                !found_here,
                "rank {rank}: find_leaf_at claims a leaf at upper-boundary \
                 point {point:?}"
            );
        } else {
            let owner = owner.unwrap_or_else(|| {
                panic!("rank {rank}: {point:?} is inside the half-open domain but has no owner")
            });
            assert!(
                (0..size).contains(&owner),
                "rank {rank}: owner {owner} of {point:?} outside 0..{size}"
            );
        }

        // Whatever the boundary rule, the cell that abuts the boundary is
        // owned, and by the rank whose leaf search finds it. Without this the
        // `None` above could be hiding a hole rather than a convention.
        let inside = nudged_inward(point, eps);
        let inside_owner = grid.owner_rank_at(inside).unwrap_or_else(|| {
            panic!("rank {rank}: nudged-inward point {inside:?} (from {point:?}) has no owner")
        });
        assert!(
            (0..size).contains(&inside_owner),
            "rank {rank}: owner {inside_owner} of {inside:?} outside 0..{size}"
        );
        assert_eq!(
            grid.find_leaf_at(inside[0], inside[1], inside[2]).is_some(),
            inside_owner == rank,
            "rank {rank}: owner {inside_owner} disagrees with local leaf search \
             at nudged-inward point {inside:?}"
        );
    }

    // The directory view must report exactly the same thing, including the
    // degenerate-support point query.
    let directory = ForestPartitionDirectory::new(&grid);
    for point in boundary_probes() {
        let owner = directory.owner_rank(point);
        let expected: Vec<i32> = owner.into_iter().collect();
        assert_eq!(
            directory.overlapping_ranks(Bounds3::new(point, point)),
            expected,
            "degenerate support at {point:?} must answer the point query"
        );
        assert_eq!(owner.is_none(), on_upper_boundary(point));
    }

    // A support with positive volume whose `hi` only *touches* the upper
    // boundary still overlaps the boundary cells: the convention is about
    // points, not about supports.
    let touching = Bounds3::new([0.0, 0.5, 2.25], [XMAX, YMAX, ZMAX]);
    assert!(
        !directory.overlapping_ranks(touching).is_empty(),
        "a positive-volume support touching the upper boundary must overlap some rank"
    );
}
