use field_core::{two_point_laplacian, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::PI;

const CENTER: usize = 16;
const N: usize = 2 * CENTER + 1;
const DT: f64 = PI / 512.0;
const TOL: f64 = 1e-11;
type State = [f64; N];

fn chain() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: N,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [-16.5, -0.5, -0.5],
        bounds_hi: [16.5, 0.5, 0.5],
        ..Default::default()
    })
}

fn site(i: usize) -> i32 {
    i as i32 - CENTER as i32
}

fn apply_h(mesh: &UniformMesh, psi: &State) -> State {
    let mut field = vec![0.0; mesh.n_cells_total()];
    for (i, &value) in psi.iter().enumerate() {
        for j in 0..3 {
            for k in 0..3 {
                field[mesh.idx_raw(i + 1, j, k)] = value;
            }
        }
    }
    let lap = two_point_laplacian(mesh, &field);
    std::array::from_fn(|i| -lap[mesh.idx(i, 0, 0)] + (4 * site(i) - 2) as f64 * psi[i])
}

fn factorial(n: i32) -> f64 {
    (1..=n).map(f64::from).product()
}

fn bessel_j(order: i32, x: f64) -> f64 {
    let p = order.abs();
    let sum: f64 = (0..16)
        .map(|k| (-1.0_f64).powi(k) * (x / 2.0).powi(2 * k + p) / (factorial(k) * factorial(k + p)))
        .sum();
    if order < 0 && p % 2 == 1 {
        -sum
    } else {
        sum
    }
}

fn check(actual: f64, expected: f64, context: std::fmt::Arguments<'_>) {
    assert!(
        (actual - expected).abs() <= TOL,
        "{context}: got {actual}, expected {expected}"
    );
}

#[test]
fn wannier_stark_modes_are_orthonormal_and_centered() {
    let mesh = chain();
    let modes = [-2, 0, 3].map(|m| {
        let psi: State = std::array::from_fn(|i| bessel_j(site(i) - m, 0.5));
        (m, psi)
    });
    for (a, (m, psi)) in modes.iter().enumerate() {
        let h = apply_h(&mesh, psi);
        for (i, &value) in h.iter().enumerate() {
            check(
                value,
                (4 * m) as f64 * psi[i],
                format_args!("m={m}, n={}", site(i)),
            );
        }
        for (other, phi) in &modes[..=a] {
            let overlap = psi.iter().zip(phi).map(|(u, v)| u * v).sum();
            check(
                overlap,
                if m == other { 1.0 } else { 0.0 },
                format_args!("overlap {m}, {other}"),
            );
        }
        let centroid = psi
            .iter()
            .enumerate()
            .map(|(i, u)| site(i) as f64 * u * u)
            .sum();
        check(centroid, *m as f64, format_args!("centroid m={m}"));
    }
}

fn taylor_step(mesh: &UniformMesh, re: &mut State, im: &mut State) {
    let (mut term_re, mut term_im) = (*re, *im);
    for degree in 1..=20 {
        let scale = DT / degree as f64;
        let h_re = apply_h(mesh, &term_re);
        let h_im = apply_h(mesh, &term_im);
        for i in 0..N {
            term_re[i] = scale * h_im[i];
            term_im[i] = -scale * h_re[i];
            re[i] += term_re[i];
            im[i] += term_im[i];
        }
    }
}

#[test]
fn bloch_packet_spreads_and_revives_after_one_period() {
    let mesh = chain();
    let mut delta = [0.0; N];
    delta[CENTER] = 1.0;
    let (mut re, mut im) = (delta, [0.0; N]);
    for step in 1..=256 {
        taylor_step(&mesh, &mut re, &mut im);
        if step % 64 != 0 {
            continue;
        }
        let t = step as f64 * DT;
        let x = (2.0 * t).sin();
        let mut norm = 0.0;
        let mut spread = 0.0;
        for i in 0..N {
            let n = site(i);
            let amplitude = bessel_j(n, x);
            let (sin, cos) = (n as f64 * (PI / 2.0 - 2.0 * t)).sin_cos();
            let error = (re[i] - amplitude * cos).hypot(im[i] - amplitude * sin);
            check(error, 0.0, format_args!("complex error step={step}, n={n}"));
            let probability = re[i].powi(2) + im[i].powi(2);
            norm += probability;
            spread += (n * n) as f64 * probability;
            if step == 256 {
                check(
                    (re[i] - delta[i]).hypot(im[i]),
                    0.0,
                    format_args!("revival error n={n}"),
                );
            }
        }
        check(norm, 1.0, format_args!("norm step={step}"));
        check(
            spread,
            x * x / 2.0,
            format_args!("second moment step={step}"),
        );
    }
}
