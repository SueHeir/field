use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

const H: [f64; 3] = [0.5, 1.0, 2.0];
const T: f64 = 1.0 / 16.0;

fn walk(mut check: impl FnMut(usize, &[(usize, [f64; 3])], &[f64])) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 11,
        ny: 11,
        nz: 11,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: H.map(|h| 11.0 * h),
        ..Default::default()
    });
    let center = H.map(|h| 5.5 * h);
    let mut u = vec![0.0; mesh.n_cells_total()];
    let mut owned = Vec::new();
    for (c, weight) in u.iter_mut().enumerate() {
        if mesh.is_local_cell(c) {
            let x = mesh.cell_centroid(c);
            if x == center {
                *weight = 1.0;
            }
            owned.push((c, std::array::from_fn(|i| (x[i] - center[i]).powi(2))));
        }
    }
    assert_eq!(owned.len(), 11 * 11 * 11);
    assert_eq!(u.iter().sum::<f64>(), 1.0);

    for step in 1..=4 {
        let lap = two_point_laplacian(&mesh, &u);
        for &(c, _) in &owned {
            u[c] += T * lap[c];
        }
        check(step, &owned, &u);
    }
}

#[test]
fn axial_fourth_moments_depend_on_spacing() {
    walk(|step, owned, u| {
        let k = step as f64;
        for (i, h) in H.into_iter().enumerate() {
            let moment: f64 = owned.iter().map(|&(c, x2)| u[c] * x2[i] * x2[i]).sum();
            let expected = 2.0 * k * T * h * h + 12.0 * k * (k - 1.0) * T * T;
            assert_eq!(moment, expected, "step {step}, axis {i}");
        }
    });
}

#[test]
fn mixed_moments_require_distinct_steps_and_weights_remain_probabilities() {
    walk(|step, owned, u| {
        let mut mass = 0.0;
        for &(c, _) in owned {
            assert!(u[c] >= 0.0, "step {step}, cell {c}: {}", u[c]);
            mass += u[c];
        }
        assert_eq!(mass, 1.0, "step {step}");

        let k = step as f64;
        let expected = 4.0 * k * (k - 1.0) * T * T;
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let moment: f64 = owned.iter().map(|&(c, x2)| u[c] * x2[i] * x2[j]).sum();
            assert_eq!(moment, expected, "step {step}, axes {i},{j}");
        }
    });
}
