use field_core::operators::face_divergence_pair;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn transport(a: &[f64], b: &[f64]) -> Vec<(f64, f64)> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: b.len(),
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [b.len() as f64, 1.0, 1.0],
        ..Default::default()
    });
    let site = |cell| mesh.cell_centroid(cell)[0] as usize;
    let (first, second) = face_divergence_pair(&mesh, |face| {
        if !mesh.is_local_cell(face.owner) || !mesh.is_local_cell(face.other) {
            return (0.0, 0.0);
        }
        let i = site(face.owner).min(site(face.other));
        let flux = 2.0 * a[i] * a[i] * face.area_normal[0];
        (flux, flux * (b[i] + b[i + 1]))
    });
    let mut owned = vec![(f64::NAN, f64::NAN); b.len()];
    for cell in (0..mesh.n_cells_total()).filter(|&cell| mesh.is_local_cell(cell)) {
        owned[site(cell)] = (first[cell], second[cell]);
    }
    owned
}

#[test]
fn five_site_fluxes_match_lax_commutator_diagonals() {
    type Matrix = [[f64; 5]; 5];

    fn product(x: &Matrix, y: &Matrix) -> Matrix {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..5).map(|k| x[i][k] * y[k][j]).sum()))
    }

    let a = [0.5, 1.0, 0.25, 0.75];
    let b = [1.0, -2.0, 4.0, -1.0, 3.0];
    let mut l = [[0.0; 5]; 5];
    let mut skew = [[0.0; 5]; 5];
    for (i, &value) in b.iter().enumerate() {
        l[i][i] = value;
    }
    for (i, &bond) in a.iter().enumerate() {
        l[i][i + 1] = bond;
        l[i + 1][i] = bond;
        skew[i][i + 1] = bond;
        skew[i + 1][i] = -bond;
    }

    let squared = product(&l, &l);
    let bl = product(&skew, &l);
    let lb = product(&l, &skew);
    let bl2 = product(&skew, &squared);
    let l2b = product(&squared, &skew);
    for (i, (first, second)) in transport(&a, &b).into_iter().enumerate() {
        assert_eq!(first, bl[i][i] - lb[i][i], "first channel, site {i}");
        assert_eq!(second, bl2[i][i] - l2b[i][i], "second channel, site {i}");
    }
}

#[test]
fn two_site_fluxes_and_bond_rate_match_analytic_derivatives() {
    let c = 1.25_f64;
    for t in [-0.5, 0.25] {
        let u = 2.0 * c * t;
        let a = c / u.cosh();
        let b = [c * u.tanh(), -c * u.tanh()];
        let rate = 2.0 * c * c / u.cosh().powi(2);
        let check = |actual: f64, expected: f64| {
            let error = (actual - expected).abs();
            assert!(
                error.is_finite() && error <= 1e-12,
                "t={t}: expected {expected}, got {actual}"
            );
        };
        let channels = transport(&[a], &b);
        check(channels[0].0, rate);
        check(channels[1].0, -rate);
        check(channels[0].1, 0.0);
        check(channels[1].1, 0.0);
        check(
            a * (b[1] - b[0]),
            -2.0 * c * c * u.sinh() / u.cosh().powi(2),
        );
    }
}
