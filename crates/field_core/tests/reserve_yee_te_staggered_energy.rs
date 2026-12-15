use field_core::{
    face_divergence, face_divergence_pair, StructuredMesh, UniformMesh, UniformMeshConfig,
};
use std::f64::consts::PI;

const NX: usize = 6;
const NY: usize = 5;
const N: usize = NX * NY;
const DT: f64 = 0.25;
type Electric = [f64; N];
type Magnetic = [[f64; 2]; N];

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

fn site(i: usize, j: usize) -> usize {
    i % NX + NX * (j % NY)
}

fn step(mesh: &UniformMesh, e: &Electric, prev: &Magnetic) -> (Electric, Magnetic) {
    let (cx, cy) = face_divergence_pair(mesh, |face| {
        let [ax, ay, _] = face.area_normal;
        let [x, y, _] = face.centroid;
        // In logical coordinates the face lies at the lower edge of the right/top cell.
        let value = e[site(x as usize, (y / 2.0) as usize)];
        (-ay * value, ax * value)
    });
    let next: Magnetic = std::array::from_fn(|s| {
        let c = mesh.idx(s % NX, s / NX, 0);
        [prev[s][0] + DT * cx[c], prev[s][1] + DT * cy[c]]
    });
    let curl = face_divergence(mesh, |face| {
        let [ax, ay, _] = face.area_normal;
        let [x, y, _] = face.centroid;
        let i = x as usize;
        let j = (y / 2.0) as usize;
        ax * next[site(i + NX - 1, j)][1] - ay * next[site(i, j + NY - 1)][0]
    });
    let updated = std::array::from_fn(|s| e[s] + DT * curl[mesh.idx(s % NX, s / NX, 0)]);
    (updated, next)
}

fn check(label: &str, n: usize, site: Option<usize>, actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 2e-11,
        "{label} at n={n}, site={site:?}: got {actual}, expected {expected}"
    );
}

#[test]
fn fourier_mode_matches_integer_and_half_step_phases() {
    let mesh = mesh();
    let kx = 2.0 * PI / 6.0;
    let ky = 4.0 * PI / 5.0;
    let mu = 4.0 * (PI / 6.0).sin().powi(2) + (2.0 * PI / 5.0).sin().powi(2);
    let theta = 2.0 * (DT * mu.sqrt() / 2.0).asin();
    let phase = |s: usize| kx * (s % NX) as f64 + ky * (s / NX) as f64;
    let e0: Electric = std::array::from_fn(|s| phase(s).cos());
    let c0: Magnetic = std::array::from_fn(|s| {
        let p = phase(s);
        [(e0[s] - (p + ky).cos()) / 2.0, (p + kx).cos() - e0[s]]
    });
    let mut e = e0;
    let mut prev = c0.map(|b| b.map(|v| -DT * v / 2.0));
    for n in 0..12 {
        let (updated, next) = step(&mesh, &e, &prev);
        let scale = ((n as f64 + 0.5) * theta).sin() / mu.sqrt();
        for s in 0..N {
            check(
                "E",
                n + 1,
                Some(s),
                updated[s],
                e0[s] * ((n + 1) as f64 * theta).cos(),
            );
            check("Bx", n, Some(s), next[s][0], c0[s][0] * scale);
            check("By", n, Some(s), next[s][1], c0[s][1] * scale);
        }
        (e, prev) = (updated, next);
    }
}

#[test]
fn impulse_preserves_forward_divergence_and_staggered_energy() {
    let mesh = mesh();
    let mut e = [0.0; N];
    e[site(1, 2)] = 1.0;
    let mut prev = [[0.0; 2]; N];
    for n in 0..16 {
        let (updated, next) = step(&mesh, &e, &prev);
        let mut staggered = 0.0;
        let mut naive = 0.0;
        for s in 0..N {
            let (i, j) = (s % NX, s / NX);
            let [bx, by] = next[s];
            let div = next[site(i + 1, j)][0] - bx + (next[site(i, j + 1)][1] - by) / 2.0;
            check("div B", n, Some(s), div, 0.0);
            staggered += e[s] * e[s] + prev[s][0] * bx + prev[s][1] * by;
            naive += e[s] * e[s] + bx * bx + by * by;
        }
        check("staggered energy", n, None, staggered, 1.0);
        if n == 0 {
            check("same-time energy", n, None, naive, 1.15625);
        }
        (e, prev) = (updated, next);
    }
}
