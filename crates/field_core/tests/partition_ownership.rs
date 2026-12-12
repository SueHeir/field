use field_core::{Bounds3, PartitionDirectory, UniformMeshConfig};

fn config() -> UniformMeshConfig {
    UniformMeshConfig {
        nx: 3,
        ny: 3,
        nz: 3,
        bounds_lo: [0.2, -0.2, 0.0],
        bounds_hi: [0.9, 0.6, 0.7],
        ..Default::default()
    }
}

#[test]
fn translated_high_has_an_owner() {
    let cfg = config();
    let directory = PartitionDirectory::from_uniform_config(&cfg, [2, 1, 1]);
    assert_eq!(directory.owner_rank([0.9, 0.0, 0.1]), Some(1));
}

#[test]
fn outward_rounding_does_not_create_exterior_overlap() {
    let cfg = config();
    let directory = PartitionDirectory::from_uniform_config(&cfg, [1, 2, 1]);
    let exterior = Bounds3::new([0.3, 0.6, 0.1], [0.4, 0.6_f64.next_up(), 0.2]);
    assert!(directory.overlapping_ranks(exterior).is_empty());
}

#[test]
fn seams_faces_and_corners_have_unique_coverage() {
    let cfg = config();
    let directory = PartitionDirectory::from_uniform_config(&cfg, [2; 3]);
    let probes = [0, 1, 2].map(|axis| {
        let lo = cfg.bounds_lo[axis];
        let seam = cfg.axis_edges(axis)[2];
        let hi = cfg.bounds_hi[axis];
        [
            (lo, 0),
            (lo.next_up(), 0),
            (seam.next_down(), 0),
            (seam, 1),
            (seam.next_up(), 1),
            (hi.next_down(), 1),
            (hi, 1),
        ]
    });
    for (x, px) in probes[0] {
        for (y, py) in probes[1] {
            for (z, pz) in probes[2] {
                let point = [x, y, z];
                let rank = 4 * px + 2 * py + pz;
                assert_eq!(directory.owner_rank(point), Some(rank), "{point:?}");
                assert_eq!(
                    directory.overlapping_ranks(Bounds3::new(point, point)),
                    [rank]
                );
                let owners: Vec<_> = directory
                    .extents()
                    .iter()
                    .filter(|extent| {
                        let b = extent.bounds;
                        (0..3).all(|i| {
                            b.lo[i] <= point[i]
                                && (point[i] < b.hi[i]
                                    || (point[i] == b.hi[i] && point[i] == cfg.bounds_hi[i]))
                        })
                    })
                    .map(|extent| extent.role_rank)
                    .collect();
                assert_eq!(owners, [rank], "{point:?}");
            }
        }
    }
}

#[test]
fn outside_and_nonfinite_points_are_unowned() {
    let cfg = config();
    let directory = PartitionDirectory::from_uniform_config(&cfg, [2; 3]);
    for axis in 0..3 {
        for value in [
            cfg.bounds_lo[axis].next_down(),
            cfg.bounds_hi[axis].next_up(),
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NAN,
        ] {
            let mut point = [0.4; 3];
            point[axis] = value;
            assert_eq!(directory.owner_rank(point), None);
            assert!(directory
                .overlapping_ranks(Bounds3 {
                    lo: point,
                    hi: point
                })
                .is_empty());
        }
    }
}

#[test]
#[should_panic(expected = "uniform edges")]
fn rejects_last_cell_collapsed_onto_high() {
    let mut cfg = config();
    cfg.nx = 2;
    cfg.bounds_lo[0] = 1.0_f64.next_up();
    cfg.bounds_hi[0] = cfg.bounds_lo[0].next_up();
    assert_eq!(cfg.axis_edges(0)[1], cfg.bounds_hi[0]);
    PartitionDirectory::from_uniform_config(&cfg, [2, 1, 1]);
}

#[test]
#[should_panic(expected = "uniform edges")]
fn rejects_interior_collapse_even_with_one_rank() {
    let mut cfg = config();
    cfg.bounds_lo[1] = 1.0;
    cfg.bounds_hi[1] = 1.0_f64.next_up().next_up();
    PartitionDirectory::from_uniform_config(&cfg, [1; 3]);
}

#[test]
#[should_panic(expected = "uniform edges")]
fn rejects_nonfinite_uniform_high() {
    let mut cfg = config();
    cfg.nz = 1;
    cfg.bounds_hi[2] = f64::INFINITY;
    PartitionDirectory::from_uniform_config(&cfg, [1; 3]);
}

#[test]
fn explicit_edges_are_not_replaced_by_uniform_bounds() {
    let mut cfg = config();
    let edges = [0.2, 0.31, 0.55, 0.9_f64.next_down()];
    cfg.x_edges = Some(edges.to_vec());
    let directory = PartitionDirectory::from_uniform_config(&cfg, [3, 1, 1]);
    for (extent, pair) in directory.extents().iter().zip(edges.windows(2)) {
        assert_eq!(extent.bounds.lo[0], pair[0]);
        assert_eq!(extent.bounds.hi[0], pair[1]);
    }
    assert_eq!(directory.owner_rank([edges[2], 0.0, 0.1]), Some(2));
    assert_eq!(directory.owner_rank([0.9, 0.0, 0.1]), None);
}

#[test]
fn invalid_explicit_edges_are_rejected_before_partitioning() {
    for edges in [
        vec![0.0, 0.7],
        vec![0.0, 0.3, 0.3, 0.7],
        vec![0.0, 0.4, 0.3, 0.7],
        vec![0.0, 0.3, 0.5, f64::NAN],
        vec![0.0, 0.3, 0.5, f64::INFINITY],
    ] {
        let mut cfg = config();
        cfg.z_edges = Some(edges);
        assert!(std::panic::catch_unwind(|| {
            PartitionDirectory::from_uniform_config(&cfg, [1; 3])
        })
        .is_err());
    }
}

#[test]
#[should_panic(expected = "uniform edges")]
fn rejects_overflow_hidden_inside_one_partition() {
    let mut cfg = config();
    cfg.bounds_hi[2] = f64::MAX;
    assert!(cfg.axis_edges(2)[2].is_infinite());
    PartitionDirectory::from_uniform_config(&cfg, [1; 3]);
}
