use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::PI;

fn periodic_field(
    n: [usize; 3],
    h: [f64; 3],
    sample: impl Fn([usize; 3]) -> f64,
) -> (UniformMesh, Vec<f64>) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: n[0],
        ny: n[1],
        nz: n[2],
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: std::array::from_fn(|a| n[a] as f64 * h[a]),
        ..Default::default()
    });
    let values = (0..mesh.n_cells_total())
        .map(|c| {
            let x = mesh.cell_centroid(c);
            sample(std::array::from_fn(|a| {
                let i = (x[a] / h[a]).floor() as isize;
                i.rem_euclid(n[a] as isize) as usize
            }))
        })
        .collect();
    (mesh, values)
}

#[test]
fn mixed_periodic_product_has_discrete_eigenvalue() {
    let n = [7, 9, 10];
    let h = [0.25, 0.5, 0.125];
    let m = [1.0, 2.0, 3.0];
    let (mesh, u) = periodic_field(n, h, |idx| {
        let [x, y, z] =
            std::array::from_fn(|a| 2.0 * PI * m[a] * (idx[a] as f64 + 0.5) / n[a] as f64);
        x.sin() * y.cos() * z.sin()
    });
    let lambda: f64 = (0..3)
        .map(|a| -4.0 * (PI * m[a] / n[a] as f64).sin().powi(2) / h[a].powi(2))
        .sum();
    let lap = two_point_laplacian(&mesh, &u);
    let mut checked = 0;
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let expected = lambda * u[c];
        assert!(
            (lap[c] - expected).abs() <= 32.0 * f64::EPSILON * lambda.abs(),
            "cell {c}: got {}, expected {expected}",
            lap[c]
        );
        checked += 1;
    }
    assert_eq!(checked, n.iter().product::<usize>());
}

#[test]
fn even_checkerboard_reaches_spectral_endpoint_with_or_without_offset() {
    let n = [6, 8, 10];
    let h = [0.5, 0.125, 0.25];
    let (mesh, signs) = periodic_field(
        n,
        h,
        |[i, j, k]| {
            if (i + j + k) % 2 == 0 {
                1.0
            } else {
                -1.0
            }
        },
    );
    let shifted: Vec<_> = signs.iter().map(|s| 7.0 + s).collect();
    let lap = two_point_laplacian(&mesh, &signs);
    let shifted_lap = two_point_laplacian(&mesh, &shifted);
    let endpoint = -4.0 * h.iter().map(|d| 1.0 / (d * d)).sum::<f64>();
    let mut checked = 0;
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let expected = endpoint * signs[c];
        assert_eq!(lap[c], expected, "checkerboard at cell {c}");
        assert_eq!(shifted_lap[c], expected, "shifted checkerboard at cell {c}");
        checked += 1;
    }
    assert_eq!(checked, n.iter().product::<usize>());
}
