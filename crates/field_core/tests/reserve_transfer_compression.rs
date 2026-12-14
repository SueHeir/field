use field_core::{two_point_laplacian, FvMesh, MeshHierarchy, StructuredMesh, UniformMeshConfig};
use std::fmt::Arguments;

fn check(actual: f64, expected: f64, context: Arguments<'_>) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "{context}: expected {expected}, got {actual}"
    );
}

#[test]
fn compressed_laplacian_has_nine_point_stencil() {
    let config = UniformMeshConfig {
        nx: 14,
        ny: 14,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [7.0, 7.0, 1.0],
        ..Default::default()
    };
    let h = MeshHierarchy::from_base(&config, 2);
    let fine = h.finest();
    let coarse = h.coarsest();
    assert_eq!(coarse.dims(), [7, 7, 1]);
    let mut impulse = vec![0.0; coarse.n_cells_total()];
    impulse[coarse.idx(3, 3, 0)] = 1.0;
    let mut u = vec![0.0; fine.n_cells_total()];
    h.prolong_multilinear(0, &impulse, &mut u);
    for i in 0..14 {
        for j in 0..14 {
            let value = u[fine.idx(i, j, 0)];
            u[fine.idx_raw(i + 1, j + 1, 0)] = value;
            u[fine.idx_raw(i + 1, j + 1, 2)] = value;
        }
    }

    let mut result = vec![0.0; coarse.n_cells_total()];
    h.restrict(0, &two_point_laplacian(fine, &u), &mut result);
    for i in 0usize..7 {
        for j in 0usize..7 {
            // Unit-spacing stencil of Dx + Dy + Dx Dy / 4.
            let expected = match (i.abs_diff(3), j.abs_diff(3)) {
                (0, 0) => -3.0,
                (0, 1) | (1, 0) => 0.5,
                (1, 1) => 0.25,
                _ => 0.0,
            };
            check(
                result[coarse.idx(i, j, 0)],
                expected,
                format_args!("cell ({i}, {j}, 0)"),
            );
        }
    }
}

#[test]
fn unequal_child_volumes_bias_repeated_round_trip_moments() {
    let mut edges = Vec::with_capacity(19);
    for j in 0..9 {
        let x = f64::from(4 * j);
        edges.extend([x, x + 1.0]);
    }
    edges.push(36.0);
    let config = UniformMeshConfig {
        nx: 18,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [36.0, 1.0, 1.0],
        x_edges: Some(edges),
        ..Default::default()
    };
    let h = MeshHierarchy::from_base(&config, 2);
    let coarse = h.coarsest();
    assert_eq!(coarse.dims(), [9, 1, 1]);
    let mut mass = vec![0.0; coarse.n_cells_total()];
    mass[coarse.idx(4, 0, 0)] = 1.0;
    let mut fine = vec![0.0; h.finest().n_cells_total()];

    for k in 1..=3 {
        h.prolong_multilinear(0, &mass, &mut fine);
        mass.fill(0.0);
        h.restrict(0, &fine, &mut mass);

        let distribution = (0..9).map(|i| (i as f64 - 4.0, mass[coarse.idx(i, 0, 0)]));
        let sum = distribution.clone().map(|(_, p)| p).sum::<f64>();
        check(sum, 1.0, format_args!("step {k} sum"));
        let mean = distribution.clone().map(|(x, p)| x * p).sum::<f64>() / sum;
        let variance = distribution
            .map(|(x, p)| (x - mean).powi(2) * p)
            .sum::<f64>()
            / sum;

        // Each step moves left with probability 3/16 and right with 1/16.
        let steps = f64::from(k);
        check(mean, -steps / 8.0, format_args!("step {k} mean"));
        check(
            variance,
            15.0 * steps / 64.0,
            format_args!("step {k} variance"),
        );
    }
}
