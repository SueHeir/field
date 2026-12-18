use field_core::{two_point_laplacian, FvMesh, UniformMesh, UniformMeshConfig};
use std::{array, f64::consts::PI};

type State = [f64; 16];
type Matrix<const N: usize> = [[f64; N]; N];

fn plane() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [4.0, 4.0, 1.0],
        ..Default::default()
    })
}

fn apply(mesh: &UniformMesh, psi: &State, u: f64) -> State {
    let mut field = vec![0.0; mesh.n_cells_total()];
    let mut owned = [None; 16];
    for (c, value) in field.iter_mut().enumerate() {
        let [x, y, _] = mesh.cell_centroid(c);
        // Extend through both z ghosts, leaving the x/y ghosts zero.
        if (0.0..4.0).contains(&x) && (0.0..4.0).contains(&y) {
            let p = 4 * x as usize + y as usize;
            *value = psi[p];
            if mesh.is_local_cell(c) {
                assert!(owned[p].replace(c).is_none());
            }
        }
    }
    let lap = two_point_laplacian(mesh, &field);
    array::from_fn(|p| {
        let c = owned[p].expect("missing owned pair");
        -lap[c] + if p / 4 == p % 4 { u * psi[p] } else { 0.0 }
    })
}

fn angle(k: usize) -> f64 {
    PI * k as f64 / 5.0
}

fn energy(k: usize, l: usize) -> f64 {
    4.0 - 2.0 * angle(k).cos() - 2.0 * angle(l).cos()
}

#[test]
fn antisymmetric_modes_keep_the_free_energy() {
    let mesh = plane();
    let sine = |k, a: usize| (angle(k) * a as f64).sin();
    for k in 1..=4 {
        for l in k + 1..=4 {
            let psi: State = array::from_fn(|p| {
                let (i, j) = (p / 4 + 1, p % 4 + 1);
                sine(k, i) * sine(l, j) - sine(l, i) * sine(k, j)
            });
            assert!(psi.iter().map(|x| x * x).sum::<f64>() > 0.0);
            let h = apply(&mesh, &psi, 3.0);
            for p in 0..16 {
                let error = (h[p] - energy(k, l) * psi[p]).abs();
                assert!(
                    error < 1e-12,
                    "k={k}, l={l}, pair=({},{}), error={error}",
                    p / 4 + 1,
                    p % 4 + 1
                );
            }
        }
    }
}

fn assemble(mesh: &UniformMesh, u: f64) -> Matrix<16> {
    let mut h = [[0.0; 16]; 16];
    for col in 0..16 {
        let mut basis = [0.0; 16];
        basis[col] = 1.0;
        let image = apply(mesh, &basis, u);
        for (row, value) in h.iter_mut().zip(image) {
            row[col] = value;
        }
    }
    h
}

fn shifted_det<const N: usize>(mut m: Matrix<N>, shift: f64) -> f64 {
    for (i, row) in m.iter_mut().enumerate() {
        row[i] += shift;
    }
    // All shifted matrices here are positive definite.
    let mut det = 1.0;
    for k in 0..N {
        let pivot = m[k];
        assert!(pivot[k] > 0.0, "nonpositive pivot at {k}");
        det *= pivot[k];
        for row in &mut m[k + 1..] {
            let factor = row[k] / pivot[k];
            for j in k + 1..N {
                row[j] -= factor * pivot[j];
            }
        }
    }
    det
}

fn contact_ratio(t: f64) -> f64 {
    let phi = |k, a: usize| 0.4_f64.sqrt() * (angle(k) * a as f64).sin();
    let mut green = [[0.0; 4]; 4];
    for k in 1..=4 {
        for l in 1..=4 {
            let contact = |a| phi(k, a) * phi(l, a);
            for (a, row) in green.iter_mut().enumerate() {
                for (b, entry) in row.iter_mut().enumerate() {
                    *entry += 3.0 * contact(a + 1) * contact(b + 1) / (t + energy(k, l));
                }
            }
        }
    }
    shifted_det(green, 1.0)
}

#[test]
fn determinant_ratios_match_contact_green_and_exact_values() {
    let mesh = plane();
    let free = assemble(&mesh, 0.0);
    let interacting = assemble(&mesh, 3.0);
    for (t, exact) in [(2.0, 5543259.0 / 954800.0), (5.0, 15770986.0 / 4792275.0)] {
        let ratio = shifted_det(interacting, t) / shifted_det(free, t);
        let oracle = contact_ratio(t);
        assert!(
            (ratio - oracle).abs() < 1e-10,
            "t={t}, ratio={ratio}, oracle={oracle}"
        );
        assert!(
            (ratio - exact).abs() < 1e-10,
            "t={t}, ratio={ratio}, exact={exact}"
        );
    }
}
