use field_amr::{ForestMesh, ForestSpec};
use field_core::{face_divergence_pair, FvMesh};
use std::f64::consts::TAU;

type Triple = [f64; 3];
const LO: Triple = [-1.25, 0.5, -0.75];
const WIDTH: Triple = [1.0, 2.0, 0.5];
const OBLIQUE: Triple = [2.3, -1.7, 3.1];

fn forest() -> ForestMesh {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 1,
        ncz: 1,
        bounds_lo: LO,
        bounds_hi: [1.75, 2.5, -0.25],
        depth: vec![([1, 0, 0], 2), ([2, 0, 0], 1)],
    });
    assert_eq!(mesh.base_dims(), [5, 3, 3]);
    assert_eq!(mesh.n_local_cells(), 1 + 64 + 8);
    mesh
}

fn dot(a: Triple, b: Triple) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sinc(t: f64) -> f64 {
    if t == 0.0 {
        1.0
    } else {
        t.sin() / t
    }
}

fn endpoint_mean(k: Triple, lo: Triple, h: Triple) -> (f64, f64) {
    let (mut re, mut im) = (1.0, 0.0);
    for j in 0..3 {
        if k[j] == 0.0 {
            continue;
        }
        let (s0, c0) = (k[j] * lo[j]).sin_cos();
        let (s1, c1) = (k[j] * (lo[j] + h[j])).sin_cos();
        let a = (s1 - s0) / (k[j] * h[j]);
        let b = (c0 - c1) / (k[j] * h[j]);
        (re, im) = (re * a - im * b, re * b + im * a);
    }
    (re, im)
}

#[test]
fn integrated_face_divergence_matches_leaf_wave_means() {
    let mesh = forest();
    let b = [1.25, -0.75, 0.5];
    for k in [OBLIQUE, [2.3, 0.0, 3.1]] {
        let (real, imag) = face_divergence_pair(&mesh, |face| {
            let mut h = mesh.cell_size_at(face.owner);
            if mesh.is_local_cell(face.other) {
                let other = mesh.cell_size_at(face.other);
                if other[0] < h[0] {
                    h = other;
                }
            }
            let mut flux = dot(b, face.area_normal);
            for j in 0..3 {
                if face.area_normal[j] == 0.0 {
                    flux *= sinc(0.5 * k[j] * h[j]);
                }
            }
            let (s, c) = dot(k, face.centroid).sin_cos();
            (flux * c, flux * s)
        });
        let omega = dot(b, k);
        for cell in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
            let x = mesh.cell_centroid(cell);
            let h = mesh.cell_size_at(cell);
            let lo = std::array::from_fn(|j| x[j] - 0.5 * h[j]);
            let (re, im) = endpoint_mean(k, lo, h);
            let scale: f64 = (0..3).map(|j| 2.0 * b[j].abs() / h[j]).sum();
            let tol = 32.0 * f64::EPSILON * scale;
            let error = (real[cell] + omega * im).hypot(imag[cell] - omega * re);
            assert!(
                error <= tol,
                "cell {cell}, k={k:?}: error {error:e} > {tol:e}"
            );
        }
    }
}

#[test]
fn restriction_preserves_box_means_and_cancels_a_full_period() {
    let mesh = forest();
    let restrict = |values: &[f64]| {
        let mut base = vec![f64::NAN; mesh.n_base_cells_total()];
        mesh.restrict_to_base(values, &mut base);
        base
    };
    let tol = 64.0 * f64::EPSILON;
    for (k, full_period) in [(OBLIQUE, false), ([TAU, -1.7, 3.1], true)] {
        let mut cosine = Vec::new();
        let mut sine = Vec::new();
        let mut midpoint = Vec::new();
        let mut refined = 0;
        for cell in 0..mesh.n_cells_total() {
            let h = mesh.cell_size_at(cell);
            let amplitude: f64 = (0..3).map(|j| sinc(0.5 * k[j] * h[j])).product();
            let (s, c) = dot(k, mesh.cell_centroid(cell)).sin_cos();
            cosine.push(amplitude * c);
            sine.push(amplitude * s);
            midpoint.push(c);
            if full_period && mesh.is_local_cell(cell) && h[0] < WIDTH[0] {
                assert!(cosine[cell].hypot(sine[cell]) > 0.4, "cell {cell}");
                refined += 1;
            }
        }
        if full_period {
            assert_eq!(refined, 64 + 8);
        }
        let real = restrict(&cosine);
        let imag = restrict(&sine);
        for i in 0..3 {
            let parent = ((i + 1) * 3 + 1) * 3 + 1;
            let lo = [LO[0] + i as f64, LO[1], LO[2]];
            let (re, im) = endpoint_mean(k, lo, WIDTH);
            let error = (real[parent] - re).hypot(imag[parent] - im);
            assert!(
                error <= tol,
                "parent {i}, k={k:?}: error {error:e} > {tol:e}"
            );
            if full_period {
                assert!(real[parent].hypot(imag[parent]) <= tol, "parent {i}");
            } else if i == 1 {
                let sampled = restrict(&midpoint);
                assert!((sampled[parent] - re).abs() > 1e-4, "midpoint control");
            }
        }
    }
}
