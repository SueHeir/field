use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

const T: f64 = 0.25;
// Index i represents n = i - 5, including the two axial ghosts.
type Line = [f64; 11];

fn profile(a: f64) -> (Line, Line) {
    let u: Line = std::array::from_fn(|i| (0.5_f64.atanh() * (i as f64 - 5.0 - a)).tanh());
    let w = u.map(|x| 1.0 - x * x);
    assert!(w.iter().all(|&y| y.is_finite() && y > 0.0));
    (u, w)
}

fn force(x: f64) -> f64 {
    2.0 * T * x * (1.0 - x * x) / (1.0 - T * x * x)
}

fn force_prime(x: f64) -> f64 {
    let q = x * x;
    2.0 * T * (1.0 + (T - 3.0) * q + T * q * q) / (1.0 - T * q).powi(2)
}

fn laplacian(line: &Line) -> [f64; 9] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 9,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [-4.5, -0.5, -0.5],
        bounds_hi: [4.5, 0.5, 0.5],
        ..Default::default()
    });
    let index = |c| (mesh.cell_centroid(c)[0] + 5.0).round() as usize;
    let field: Vec<_> = (0..mesh.n_cells_total()).map(|c| line[index(c)]).collect();
    let lap = two_point_laplacian(&mesh, &field);
    let mut owned = [f64::NAN; 9];
    for (c, value) in lap.into_iter().enumerate() {
        if mesh.is_local_cell(c) {
            owned[index(c) - 1] = value;
        }
    }
    assert!(owned.iter().all(|x| x.is_finite()));
    owned
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 2e-12,
        "got {actual}, expected {expected}"
    );
}

#[test]
fn shifted_kinks_and_translation_modes_are_stationary() {
    for a in [0.25, -0.5] {
        let (u, w) = profile(a);
        let lu = laplacian(&u);
        let lw = laplacian(&w);
        for i in 1..=9 {
            let x = u[i];
            check(u[i - 1], (x - 0.5) / (1.0 - 0.5 * x));
            check(u[i + 1], (x + 0.5) / (1.0 + 0.5 * x));
            check(lu[i - 1] + force(x), 0.0);
            check(lw[i - 1] + force_prime(x) * w[i], 0.0);
        }
    }
}

#[test]
fn dirichlet_hessian_equals_weighted_bond_energy() {
    let (u, w) = profile(-0.5);
    let mut v = [0.0; 11];
    for i in 1..=9 {
        v[i] = w[i] * ((i % 4) as f64 - 1.0);
    }
    let lv = laplacian(&v);
    let hessian: f64 = (1..=9)
        .map(|i| v[i] * (-lv[i - 1] - force_prime(u[i]) * v[i]))
        .sum();
    let bonds: f64 = (0..10)
        .map(|i| {
            let j = i + 1;
            w[i] * w[j] * (v[i] / w[i] - v[j] / w[j]).powi(2)
        })
        .sum();
    check(hessian, bonds);
    assert!(
        hessian > 6.0 && bonds > 6.0,
        "hessian={hessian}, bonds={bonds}"
    );
}
