use field_core::operators::face_divergence;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_3, FRAC_PI_4, PI};

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

struct Square {
    mesh: UniformMesh,
    nodes: [usize; 4],
}

impl Square {
    fn new() -> Self {
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 2,
            ny: 2,
            nz: 1,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [2.0, 2.0, 1.0],
            ..Default::default()
        });
        let mut nodes = [None; 4];
        let mut links = Vec::new();
        mesh.for_each_face(&mut |face| {
            let (a, b) = (face.owner, face.other);
            if !mesh.is_local_cell(a) || !mesh.is_local_cell(b) {
                return;
            }
            let [i, j] = [a, b].map(|cell| {
                let [x, y, _] = mesh.cell_centroid(cell);
                let index = match (x < 1.0, y < 1.0) {
                    (true, true) => 0,
                    (false, true) => 1,
                    (false, false) => 2,
                    (true, false) => 3,
                };
                assert_eq!(*nodes[index].get_or_insert(cell), cell);
                index
            });
            links.push((i.min(j), i.max(j)));
        });
        links.sort_unstable();
        assert_eq!(links, [(0, 1), (0, 3), (1, 2), (2, 3)]);
        Self {
            mesh,
            nodes: nodes.map(|n| n.expect("missing corner")),
        }
    }

    fn divergence(&self, currents: &[(usize, usize, f64)]) -> [f64; 4] {
        let div = face_divergence(&self.mesh, |face| {
            for &(source, destination, current) in currents {
                let (s, t) = (self.nodes[source], self.nodes[destination]);
                if (face.owner, face.other) == (s, t) {
                    return current;
                }
                if (face.owner, face.other) == (t, s) {
                    return -current;
                }
            }
            0.0
        });
        assert_eq!(div.len(), self.mesh.n_cells_total());
        for (cell, &value) in div.iter().enumerate() {
            assert!(value.is_finite());
            if !self.mesh.is_local_cell(cell) {
                close(value, 0.0);
            }
        }
        self.nodes.map(|cell| div[cell])
    }
}

#[test]
fn parallel_junction_interference() {
    let square = Square::new();
    for (a, b) in [(1.0, 1.0), (2.0, 1.0)] {
        for f in [0.0, FRAC_PI_3, PI, 3.0 * FRAC_PI_2] {
            let total = |d: f64| {
                let lower = a * (d + f / 2.0).sin();
                let upper = b * (d - f / 2.0).sin();
                let [bl, br, tr, tl] = square.divergence(&[(0, 1, lower), (3, 2, upper)]);
                close(bl, lower);
                close(tl, upper);
                let left = bl + tl;
                close(br + tr, -left);
                left
            };
            let c = total(0.0);
            let s = total(FRAC_PI_2);
            let power = a * a + b * b + 2.0 * a * b * f.cos();
            close(c * c + s * s, power);
            if a == b && f == PI {
                close(c, 0.0);
                close(s, 0.0);
                close(total(FRAC_PI_4), 0.0);
            } else {
                let peak = s.atan2(c);
                close(total(peak), power.sqrt());
                close(total(peak + PI), -power.sqrt());
            }
        }
    }
}

#[test]
fn equal_circulation_has_opposite_phase_stability() {
    let square = Square::new();
    let cycle = [(0, 1), (1, 2), (2, 3), (3, 0)];
    for (q, sign) in [(FRAC_PI_4, 1.0), (3.0 * FRAC_PI_4, -1.0)] {
        let current = q.sin();
        close(current, FRAC_1_SQRT_2);
        for value in square.divergence(&cycle.map(|(i, j)| (i, j, current))) {
            close(value, 0.0);
        }

        let columns = [0, 1, 2, 3].map(|k| {
            let mut v = [0.0; 4];
            v[k] = 1.0;
            square.divergence(&cycle.map(|(i, j)| (i, j, q.cos() * (v[i] - v[j]))))
        });
        for (mode, factor) in [
            ([1.0; 4], 0.0),
            ([1.0, 0.0, -1.0, 0.0], 2.0),
            ([0.0, 1.0, 0.0, -1.0], 2.0),
            ([1.0, -1.0, 1.0, -1.0], 4.0),
        ] {
            let eigenvalue = factor * sign * FRAC_1_SQRT_2;
            for row in 0..4 {
                let response = (0..4).map(|k| columns[k][row] * mode[k]).sum();
                close(response, eigenvalue * mode[row]);
            }
        }
    }
}
