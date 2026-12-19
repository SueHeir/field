use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

const A: usize = 0;
const B: usize = 1;
const ATTENUATION: [[f64; 2]; 2] = [[1.0, 3.0], [2.0, 1.0]];

fn close(actual: f64, expected: f64, tolerance: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= tolerance,
        "{actual} vs {expected}: error {error}"
    );
}

fn chords(
    mesh: &UniformMesh,
    start: [f64; 3],
    end: [f64; 3],
    material: impl Fn(usize, usize, usize) -> usize,
) -> Vec<(usize, f64)> {
    let delta: [f64; 3] = std::array::from_fn(|axis| end[axis] - start[axis]);
    let length = delta.iter().map(|d| d * d).sum::<f64>().sqrt();
    let [nx, ny, nz] = mesh.dims();
    let mut hits = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            'cell: for i in 0..nx {
                let center = mesh.cell_centroid(mesh.idx(i, j, k));
                let (mut enter, mut exit) = (0.0_f64, 1.0_f64);
                for (axis, index) in [i, j, k].into_iter().enumerate() {
                    let half = mesh.spacing(axis, index) * 0.5;
                    let lo = center[axis] - half - start[axis];
                    let hi = center[axis] + half - start[axis];
                    if delta[axis] == 0.0 {
                        if lo > 0.0 || hi < 0.0 {
                            continue 'cell;
                        }
                        continue;
                    }
                    let a = lo / delta[axis];
                    let b = hi / delta[axis];
                    enter = enter.max(a.min(b));
                    exit = exit.min(a.max(b));
                }
                if exit > enter {
                    hits.push((material(i, j, k), (exit - enter) * length));
                }
            }
        }
    }
    hits
}

fn transmission(hits: &[(usize, f64)], scale: f64) -> [f64; 2] {
    let mut depths = [0.0; 2];
    for &(material, length) in hits {
        let [mu_u, mu_v] = ATTENUATION[material];
        depths[0] += scale * mu_u * length;
        depths[1] += scale * mu_v * length;
    }
    depths.map(|depth| (-depth).exp())
}

#[test]
fn checkerboard_beam_hardening() {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 3,
        ny: 3,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [4.0, 3.0, 1.0],
        x_edges: Some(vec![0.0, 1.0, 3.0, 4.0]),
        y_edges: Some(vec![0.0, 1.0, 2.0, 3.0]),
        z_edges: Some(vec![0.0, 1.0]),
    });
    let hits = chords(&mesh, [0.0, 0.0, 0.5], [4.0, 3.0, 0.5], |i, j, _| {
        if (i + j) % 2 == 0 {
            A
        } else {
            B
        }
    });
    assert_eq!(hits.len(), 5);
    let mut lengths = [0.0; 2];
    for &(material, length) in &hits {
        lengths[material] += length;
    }
    close(lengths[A], 25.0 / 6.0, 1e-12);
    close(lengths[B], 5.0 / 6.0, 1e-12);

    let [u, v] = transmission(&hits, 1.0);
    let [u2, v2] = transmission(&hits, 2.0);
    let t = (u + v) / 2.0;
    let t2 = (u2 + v2) / 2.0;
    close(t2, 4.287470862883033e-6, 1e-16);
    close(t2 - t * t, (u - v).powi(2) / 4.0, 1e-16);
    assert!(t2 > 1.9 * t * t);
}

fn unmix(p: f64, q: f64) -> [f64; 2] {
    let u = (3.0 * p - q) / 2.0;
    let v = (3.0 * q - p) / 2.0;
    let (du, dv) = (-u.ln(), -v.ln());
    [(2.0 * dv - du) / 5.0, (3.0 * du - dv) / 5.0]
}

#[test]
fn detector_unmixing_at_simultaneous_x_z_crossing() {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 2,
        ny: 2,
        nz: 3,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 3.0, 6.0],
        x_edges: Some(vec![0.0, 1.0, 2.0]),
        y_edges: Some(vec![0.0, 1.0, 3.0]),
        z_edges: Some(vec![0.0, 1.0, 3.0, 6.0]),
    });
    let hits = chords(&mesh, [0.0; 3], [2.0, 3.0, 6.0], |i, j, k| {
        if (i, j, k) == (0, 1, 1) {
            A
        } else {
            B
        }
    });
    assert_eq!(hits.len(), 4);
    let [u, v] = transmission(&hits, 1.0);
    let p = (3.0 * u + v) / 4.0;
    let q = (u + 3.0 * v) / 4.0;
    close(p, 2.4109444926053376e-5, 1e-16);
    close(q, 6.698780741527314e-5, 1e-16);
    let [a, b] = unmix(p, q);
    close(a, 7.0 / 6.0, 1e-12);
    close(b, 35.0 / 6.0, 1e-12);
}
