use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

// Interleaved real and imaginary parts for sites -2..=2, then the side orbital.
type State = [f64; 12];
const CENTER: usize = 4;
const SIDE: usize = 10;

fn chain() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: 5,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [-2.5, -0.5, -0.5],
        bounds_hi: [2.5, 0.5, 0.5],
        ..Default::default()
    })
}

fn apply(mesh: &UniformMesh, u: State, left: [f64; 2], right: [f64; 2], g: f64, d: f64) -> State {
    let mut h = [f64::NAN; 12];
    let site = |c| mesh.cell_centroid(c)[0].round() as i32;
    for k in 0..2 {
        let field: Vec<_> = (0..mesh.n_cells_total())
            .map(|c| match site(c) {
                -3 => left[k],
                3 => right[k],
                n => u[2 * (n + 2) as usize + k],
            })
            .collect();
        let lap = two_point_laplacian(mesh, &field);
        for (c, value) in lap.iter().enumerate() {
            if mesh.is_local_cell(c) {
                let j = 2 * (site(c) + 2) as usize + k;
                h[j] = -value - 2.0 * u[j];
            }
        }
        h[CENTER + k] += g * u[SIDE + k];
        h[SIDE + k] = g * u[CENTER + k] + d * u[SIDE + k];
    }
    h
}

fn check(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 2e-12,
        "got {actual}, expected {expected}, error {error}"
    );
}

fn solve(residual: impl Fn(State) -> State) -> State {
    let offset = residual([0.0; 12]);
    let mut a = [[0.0; 12]; 12];
    let mut b = offset.map(|x| -x);
    for j in 0..12 {
        let mut basis = [0.0; 12];
        basis[j] = 1.0;
        let column = residual(basis);
        for i in 0..12 {
            a[i][j] = column[i] - offset[i];
        }
    }
    for j in 0..12 {
        let pivot = (j..12)
            .max_by(|&i, &k| a[i][j].abs().total_cmp(&a[k][j].abs()))
            .unwrap();
        a.swap(j, pivot);
        b.swap(j, pivot);
        let scale = a[j][j];
        assert!(scale.is_finite() && scale != 0.0);
        for x in &mut a[j] {
            *x /= scale;
        }
        b[j] /= scale;
        let row = a[j];
        for i in 0..12 {
            if i == j {
                continue;
            }
            let factor = a[i][j];
            for (x, y) in a[i].iter_mut().zip(row) {
                *x -= factor * y;
            }
            b[i] -= factor * b[j];
        }
    }
    b
}

#[test]
fn zero_energy_scattering_on_and_off_resonance() {
    let mesh = chain();
    for (d, expected) in [(0.0, [0.0, 0.0]), (1.0, [1.0 / 5.0, 2.0 / 5.0])] {
        let residual = |u: State| apply(&mesh, u, [-u[1], u[0] + 2.0], [-u[9], u[8]], 2.0, d);
        let u = solve(residual);
        for value in residual(u) {
            check(value, 0.0);
        }
        let t = [-u[8], -u[9]];
        let r = [-u[0] - 1.0, -u[1]];
        check(t[0], expected[0]);
        check(t[1], expected[1]);
        check(r[0], t[0] - 1.0);
        check(r[1], t[1]);
        check(r[0] * r[0] + r[1] * r[1] + t[0] * t[0] + t[1] * t[1], 1.0);
        if d == 0.0 {
            check(u[SIDE], 0.0);
            check(u[SIDE + 1], -1.0);
        }
    }
}

#[test]
fn localized_eigenstate_and_infinite_chain_norm() {
    let mesh = chain();
    let amplitude = |n: i32| 2.0_f64.powi(-n.abs());
    let mut u = [0.0; 12];
    for n in -2..=2 {
        u[2 * (n + 2) as usize] = amplitude(n);
    }
    u[SIDE] = -3.0 / 2.0;
    let h = apply(
        &mesh,
        u,
        [amplitude(-3), 0.0],
        [amplitude(3), 0.0],
        1.0,
        -11.0 / 6.0,
    );
    for (value, component) in h.into_iter().zip(u) {
        check(value, -2.5 * component);
    }
    let one_tail = amplitude(3).powi(2) / (1.0 - 0.25);
    check(
        u.iter().map(|x| x * x).sum::<f64>() + 2.0 * one_tail,
        47.0 / 12.0,
    );
}
