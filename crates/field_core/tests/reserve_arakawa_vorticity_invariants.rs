use field_core::operators::{face_divergence_pair, two_point_laplacian};
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::TAU;

const NX: usize = 6;
const NY: usize = 5;

fn mesh() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: NX,
        ny: NY,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [6.0, 10.0, 1.0],
        ..Default::default()
    })
}

fn refill(m: &UniformMesh, u: &mut [f64]) {
    for k in 0..3 {
        for j in 0..NY + 2 {
            for i in 0..NX + 2 {
                let c = m.idx_raw(i, j, k);
                if !m.is_local_cell(c) {
                    u[c] = u[m.idx((i + NX - 1) % NX, (j + NY - 1) % NY, 0)];
                }
            }
        }
    }
    assert!(u.iter().all(|v| v.is_finite()));
}

fn field(m: &UniformMesh, sample: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    let mut u = vec![f64::NAN; m.n_cells_total()];
    for j in 0..NY {
        for i in 0..NX {
            u[m.idx(i, j, 0)] = sample(i, j);
        }
    }
    refill(m, &mut u);
    u
}

fn gradient(m: &UniformMesh, u: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut x, mut y) = face_divergence_pair(m, |f| {
        let mean = (u[f.owner] + u[f.other]) * 0.5;
        (mean * f.area_normal[0], mean * f.area_normal[1])
    });
    refill(m, &mut x);
    refill(m, &mut y);
    (x, y)
}

fn jacobians(m: &UniformMesh, a: &[f64], b: &[f64]) -> Vec<(usize, f64, f64)> {
    let (ax, ay) = gradient(m, a);
    let (bx, by) = gradient(m, b);
    let product_gradient = |u: &[f64], v: &[f64]| {
        let uv = field(m, |i, j| {
            let c = m.idx(i, j, 0);
            u[c] * v[c]
        });
        gradient(m, &uv)
    };
    let (x_aby, _) = product_gradient(a, &by);
    let (_, y_abx) = product_gradient(a, &bx);
    let (_, y_bax) = product_gradient(b, &ax);
    let (x_bay, _) = product_gradient(b, &ay);
    let mut values = Vec::new();
    for c in 0..m.n_cells_total() {
        if m.is_local_cell(c) {
            let j1 = ax[c] * by[c] - ay[c] * bx[c];
            let j2 = x_aby[c] - y_abx[c];
            let j3 = y_bax[c] - x_bay[c];
            let s = j1 + j2 + j3;
            assert!(s.is_finite());
            values.push((c, j1, s));
        }
    }
    assert_eq!(values.len(), NX * NY);
    values
}

#[test]
fn cyclic_sum_cancels_both_vorticity_moments_unlike_j1() {
    let m = mesh();
    let a = field(&m, |i, j| {
        let (i, j) = (i as i32, j as i32);
        f64::from((3 * i * i + i * j + 2 * j * j + 5 * i + 3 * j) % 11 - 5)
    });
    let mut b = two_point_laplacian(&m, &a);
    refill(&m, &mut b);
    let mut sums = [0.0; 5];
    for (c, j1, s) in jacobians(&m, &a, &b) {
        sums[0] += s;
        sums[1] += a[c] * s;
        sums[2] += b[c] * s;
        sums[3] += a[c] * j1;
        sums[4] += b[c] * j1;
    }
    assert_eq!(sums, [0.0, 0.0, 0.0, -139.0625, 308.0703125]);
}

#[test]
fn separated_modes_match_centered_difference_symbol() {
    let m = mesh();
    let kx = TAU / 6.0;
    let ky = 2.0 * TAU / 5.0;
    let a = field(&m, |i, _| (kx * i as f64).cos());
    let b = field(&m, |_, j| (ky * j as f64).sin());
    let expected = field(&m, |i, j| {
        -(kx * i as f64).sin() * kx.sin() * (ky * j as f64).cos() * ky.sin() / 2.0
    });
    for (c, _, s) in jacobians(&m, &a, &b) {
        let actual = s / 3.0;
        assert!(
            (actual - expected[c]).abs() <= 2e-12,
            "cell {c}: {actual} vs {}",
            expected[c]
        );
    }
}
