use field_core::{Bounds3, PartitionDirectory, UniformMeshConfig};
use std::collections::BTreeSet;

fn fixture() -> (PartitionDirectory, [Vec<f64>; 3]) {
    let cfg = UniformMeshConfig {
        nx: 5,
        ny: 7,
        nz: 3,
        bounds_lo: [-3.0, 1.0, -2.0],
        bounds_hi: [5.0, 10.0, 4.0],
        x_edges: Some(vec![-3.0, -2.75, -2.0, -1.0, 1.0, 5.0]),
        y_edges: Some(vec![1.0, 1.125, 1.5, 2.0, 3.0, 4.5, 7.0, 10.0]),
        z_edges: Some(vec![-2.0, -1.5, 0.5, 4.0]),
        ..Default::default()
    };
    (
        PartitionDirectory::from_uniform_config(&cfg, [2, 3, 2]),
        [0, 1, 2].map(|axis| cfg.axis_edges(axis)),
    )
}

fn check(directory: &PartitionDirectory, edges: &[Vec<f64>; 3], support: Bounds3) {
    assert!((0..3).all(|a| support.lo[a] < support.hi[a]));
    // Per-cell rank offsets for the 3+2, 3+2+2, and 2+1 cell splits.
    let x = [0, 0, 0, 6, 6];
    let y = [0, 0, 0, 2, 2, 4, 4];
    let z = [0, 0, 1];
    let mut expected = BTreeSet::new();
    for (i, dx) in x.into_iter().enumerate() {
        for (j, dy) in y.into_iter().enumerate() {
            for (k, dz) in z.into_iter().enumerate() {
                let cell = [i, j, k];
                if (0..3).all(|a| {
                    let lo = edges[a][cell[a]].max(support.lo[a]);
                    let hi = edges[a][cell[a] + 1].min(support.hi[a]);
                    hi > lo
                }) {
                    expected.insert(dx + dy + dz);
                }
            }
        }
    }
    assert_eq!(
        directory.overlapping_ranks(support),
        expected.into_iter().collect::<Vec<_>>(),
        "{support:?}"
    );
}

#[test]
fn exact_contacts_and_one_ulp_crossings_at_partition_corners() {
    let (directory, edges) = fixture();
    for seam in [
        [edges[0][3], edges[1][3], edges[2][2]],
        [edges[0][3], edges[1][5], edges[2][2]],
    ] {
        let intervals = seam.map(|s| {
            [
                (s.next_down(), s),
                (s, s.next_up()),
                (s.next_down(), s.next_up()),
            ]
        });
        for (x0, x1) in intervals[0] {
            for (y0, y1) in intervals[1] {
                for (z0, z1) in intervals[2] {
                    check(&directory, &edges, Bounds3::new([x0, y0, z0], [x1, y1, z1]));
                }
            }
        }
    }
}

#[test]
fn multi_cell_supports_inside_across_and_outside_domain_faces() {
    let (directory, edges) = fixture();
    let outer_lo = [-4.0, 0.0, -3.0];
    let outer_hi = [6.0, 11.0, 5.0];
    check(&directory, &edges, Bounds3::new(outer_lo, outer_hi));
    check(
        &directory,
        &edges,
        Bounds3::new([-2.5, 1.25, -1.75], [0.25, 4.5, 0.25]),
    );
    check(
        &directory,
        &edges,
        Bounds3::new([-1.0, 3.5, -3.0], [6.0, 11.0, 1.0]),
    );
    for axis in 0..3 {
        let low = edges[axis][0];
        let high = *edges[axis].last().unwrap();
        for (start, end) in [
            (outer_lo[axis], low),
            (outer_lo[axis], low.next_up()),
            (high.next_down(), outer_hi[axis]),
            (high, outer_hi[axis]),
            (high.next_up(), outer_hi[axis]),
        ] {
            let mut lo = outer_lo;
            let mut hi = outer_hi;
            lo[axis] = start;
            hi[axis] = end;
            check(&directory, &edges, Bounds3::new(lo, hi));
        }
    }
}
