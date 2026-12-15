use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "got {actual}, expected {expected}"
    );
}

fn periodic_lap<const N: usize>(values: &[f64; N]) -> [f64; N] {
    let ny = N / 4;
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [4.0, ny as f64, 1.0],
        ..Default::default()
    });
    let mut owned = [None; N];
    let mut padded = Vec::with_capacity(mesh.n_cells_total());
    for c in 0..mesh.n_cells_total() {
        let [x, y, _] = mesh.cell_centroid(c);
        let i = (x.floor() as isize).rem_euclid(4) as usize;
        let j = (y.floor() as isize).rem_euclid(ny as isize) as usize;
        let k = i + 4 * j;
        padded.push(values[k]);
        if mesh.is_local_cell(c) {
            assert!(owned[k].replace(c).is_none());
        }
    }
    let lap = two_point_laplacian(&mesh, &padded);
    owned.map(|c| lap[c.expect("missing owned cell")])
}

#[test]
fn only_the_middle_mode_crosses_zero_determinant() {
    let (a, b, du) = (0.25, 0.75, 0.125);
    let (u, v) = (1.0, 0.75);
    close(a - u + u * u * v, 0.0);
    close(b - u * u * v, 0.0);

    for (dv, middle_det) in [(2.0, 0.25), (2.5, 0.0), (3.0, -0.25)] {
        for (p, expected_det) in [
            ([1.0, 1.0, 1.0, 1.0], 1.0),
            ([1.0, 0.0, -1.0, 0.0], middle_det),
            ([1.0, -1.0, 1.0, -1.0], 1.5),
        ] {
            let norm_sq = p.iter().map(|x| x * x).sum::<f64>();
            let column = |x: [f64; 4], y: [f64; 4]| {
                let lx = periodic_lap(&x);
                let ly = periodic_lap(&y);
                let output = [0, 1, 2, 3].map(|i| {
                    let transfer = 2.0 * u * v * x[i] + u * u * y[i];
                    [-x[i] + transfer + du * lx[i], -transfer + dv * ly[i]]
                });
                [0, 1].map(|row| {
                    let coefficient = (0..4).map(|i| p[i] * output[i][row]).sum::<f64>() / norm_sq;
                    for i in 0..4 {
                        close(output[i][row], coefficient * p[i]);
                    }
                    coefficient
                })
            };
            let [m11, m21] = column(p, [0.0; 4]);
            let [m12, m22] = column([0.0; 4], p);
            let trace = m11 + m22;
            assert!(
                trace.is_finite() && trace < 0.0,
                "Dv={dv}, p={p:?}, trace={trace}"
            );
            close(m11 * m22 - m12 * m21, expected_det);
        }
    }
}

#[test]
fn finite_amplitude_pattern_balances_reaction_and_diffusion() {
    let (a, b, du, dv) = (47.0 / 256.0, 209.0 / 256.0, 1.0 / 16.0, 2.5);
    let p = [1.0, 1.0, -1.0, -1.0];
    let s: [f64; 16] = std::array::from_fn(|k| p[k % 4] * p[k / 4]);
    let u = s.map(|sign| 1.0 + sign / 2.0);
    let v = s.map(|sign| 45.0 / 64.0 - sign / 16.0);
    let lu = periodic_lap(&u);
    let lv = periodic_lap(&v);
    for k in 0..16 {
        let transfer = u[k] * u[k] * v[k];
        let ru = a - u[k] + transfer;
        let rv = b - transfer;
        close(ru, s[k] / 8.0);
        close(rv, -5.0 * s[k] / 8.0);
        close(ru + du * lu[k], 0.0);
        close(rv + dv * lv[k], 0.0);
    }
}
