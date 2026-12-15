use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::{FRAC_PI_6, TAU};

fn chain(q: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: q,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [q as f64, 1.0, 1.0],
        ..Default::default()
    })
}

fn harper<const Q: usize>(mesh: &UniformMesh, u: &[f64; Q], ky: f64, wrap: f64) -> [f64; Q] {
    let mut field = vec![0.0; mesh.n_cells_total()];
    for (c, value) in field.iter_mut().enumerate() {
        let [x, y, _] = mesh.cell_centroid(c);
        let site = x.floor() as isize;
        let i = site.rem_euclid(Q as isize) as usize;
        *value = u[i];
        if site != i as isize {
            *value *= wrap;
        }
        if !(0.0..1.0).contains(&y) {
            *value *= (TAU * i as f64 / Q as f64 + ky).cos();
        }
    }

    let lap = two_point_laplacian(mesh, &field);
    let mut response = [f64::NAN; Q];
    for (c, value) in lap.iter().enumerate() {
        if mesh.is_local_cell(c) {
            let i = mesh.cell_centroid(c)[0].floor() as usize;
            response[i] = value + 4.0 * u[i];
        }
    }
    response
}

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "got {actual}, expected {expected}, absolute error {error}"
    );
}

#[test]
fn antiperiodic_three_site_chambers_polynomial() {
    let mesh = chain(3);
    let columns: [[f64; 3]; 3] = std::array::from_fn(|j| {
        let mut basis = [0.0; 3];
        basis[j] = 1.0;
        harper(&mesh, &basis, FRAC_PI_6, -1.0)
    });

    let permutations = [
        ([0, 1, 2], 1.0),
        ([1, 2, 0], 1.0),
        ([2, 0, 1], 1.0),
        ([0, 2, 1], -1.0),
        ([2, 1, 0], -1.0),
        ([1, 0, 2], -1.0),
    ];
    for (energy, expected) in [(0.0, 2.0), (1.0, -3.0), (2.0, -2.0), (3.0, 11.0)] {
        let mut det = 0.0;
        for (rows, sign) in permutations {
            let mut term = sign;
            for (j, i) in rows.into_iter().enumerate() {
                let diagonal = if i == j { energy } else { 0.0 };
                term *= diagonal - columns[j][i];
            }
            det += term;
        }
        check(det, expected);
    }
}

#[test]
fn periodic_four_site_band_touching_and_squared_projection() {
    let mesh = chain(4);
    let apply = |u: &[f64; 4]| harper(&mesh, u, 0.0, 1.0);
    let a = [1.0, -1.0, -1.0, -1.0];
    let b = [0.0, 1.0, 0.0, -1.0];
    for state in [&a, &b] {
        for value in apply(state) {
            check(value, 0.0);
        }
    }

    let dot = |x: &[f64; 4], y: &[f64; 4]| x.iter().zip(y).map(|(v, w)| v * w).sum::<f64>();
    for j in 0..4 {
        let mut basis = [0.0; 4];
        basis[j] = 1.0;
        let squared = apply(&apply(&basis));
        let alpha = dot(&basis, &a) / dot(&a, &a);
        let beta = dot(&basis, &b) / dot(&b, &b);
        for i in 0..4 {
            let projected = basis[i] - alpha * a[i] - beta * b[i];
            check(squared[i], 8.0 * projected);
        }
    }
}
