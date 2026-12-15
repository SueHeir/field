use field_core::{two_point_laplacian, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

type Pair = (f64, f64);

fn derivative<const N: usize>(sample: impl Fn(isize) -> Pair) -> [Pair; N] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: N,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [N as f64, 1.0, 1.0],
        ..Default::default()
    });
    let mut re = vec![0.0; mesh.n_cells_total()];
    let mut im = vec![0.0; mesh.n_cells_total()];
    for i in 0..N + 2 {
        let q = sample(i as isize - 1);
        assert!(q.0.is_finite() && q.1.is_finite());
        for j in 0..3 {
            for k in 0..3 {
                let c = mesh.idx_raw(i, j, k);
                (re[c], im[c]) = q;
            }
        }
    }
    let lr = two_point_laplacian(&mesh, &re);
    let li = two_point_laplacian(&mesh, &im);
    std::array::from_fn(|i| {
        let c = mesh.idx(i, 0, 0);
        let (x, y) = (re[c], im[c]);
        let scale = 1.0 + x * x + y * y;
        let dx = 2.0 * y - scale * (li[c] + 2.0 * y);
        let dy = scale * (lr[c] + 2.0 * x) - 2.0 * x;
        assert!(dx.is_finite() && dy.is_finite(), "site {i}");
        (dx, dy)
    })
}

fn check(actual: f64, expected: f64, context: std::fmt::Arguments<'_>) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 2e-12,
        "{context}: got {actual}, expected {expected}"
    );
}

#[test]
fn traveling_pulse_matches_analytic_time_derivative() {
    let (b, k) = (0.8_f64, 0.6_f64);
    let v = 2.0 * b.sinh() * k.sin() / b;
    let w = 2.0 - 2.0 * b.cosh() * k.cos();
    for t in [-0.4, 0.75] {
        let s = |n: f64| b * (n - 0.3 - v * t);
        let pulse = |n: f64| {
            let amplitude = b.sinh() / s(n).cosh();
            let phase = k * n - w * t;
            (amplitude * phase.cos(), amplitude * phase.sin())
        };
        let d = derivative::<11>(|i| pulse((i - 5) as f64));
        for (n, (dx, dy)) in (-5..=5).zip(d) {
            let (x, y) = pulse(n as f64);
            let a = b * v * s(n as f64).tanh();
            check(dx, a * x + w * y, format_args!("real n={n}, t={t}"));
            check(dy, a * y - w * x, format_args!("imaginary n={n}, t={t}"));
        }
    }
}

#[test]
fn periodic_log_density_rate_equals_net_incoming_current() {
    const N: usize = 5;
    let q: [Pair; N] = [(1., 2.), (-2., 1.), (3., -1.), (-1., -2.), (2., 3.)];
    let expected = [-8., 12., 12., -16., 0.];
    let d = derivative::<N>(|i| q[i.rem_euclid(N as isize) as usize]);
    let current = |i: usize| {
        let (x, y) = q[i];
        let (u, v) = q[(i + 1) % N];
        2.0 * (x * v - y * u)
    };
    let mut total = 0.0;
    for (i, (dx, dy)) in d.into_iter().enumerate() {
        let (x, y) = q[i];
        let rate = 2.0 * (x * dx + y * dy) / (1.0 + x * x + y * y);
        let net = current((i + N - 1) % N) - current(i);
        check(net, expected[i], format_args!("net current at site {i}"));
        check(rate, net, format_args!("log-density rate at site {i}"));
        total += rate;
    }
    check(total, 0.0, format_args!("total log-density rate"));
}
