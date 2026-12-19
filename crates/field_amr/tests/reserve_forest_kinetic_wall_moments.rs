use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

type Moments = [f64; 4];

fn moments(lo: f64, hi: f64) -> Moments {
    std::array::from_fn(|k| {
        let n = k as i32 + 1;
        (hi.powi(n) - lo.powi(n)) / f64::from(n)
    })
}

fn incident_fluxes(
    u: f64,
    integrate: impl Fn(Moments, Moments, Moments) -> [f64; 2],
) -> ([f64; 2], usize) {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 2,
        ncz: 2,
        bounds_lo: [-1.0; 3],
        bounds_hi: [1.0; 3],
        depth: vec![([0, 1, 0], 1), ([1, 0, 1], 1), ([1, 1, 0], 2)],
    });
    let mut fields = [(); 2].map(|_| vec![0.0; mesh.n_cells_total()]);
    let mut cuts = 0;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let [x, y, z] = mesh.cell_centroid(c);
        let [dx, dy, dz] = mesh.cell_size_at(c);
        let lo = x - dx / 2.0;
        let hi = x + dx / 2.0;
        if hi <= u {
            continue;
        }
        if lo < u {
            cuts += 1;
        }
        let integrals = integrate(
            moments(lo.max(u) - u, hi - u),
            moments(y - dy / 2.0, y + dy / 2.0),
            moments(z - dz / 2.0, z + dz / 2.0),
        );
        for (field, integral) in fields.iter_mut().zip(integrals) {
            field[c] = integral / mesh.cell_volume(c);
        }
    }
    let totals = fields.map(|field| {
        let mut base = vec![0.0; mesh.n_base_cells_total()];
        mesh.restrict_to_base(&field, &mut base);
        // Each parent has unit volume and ghost inputs are zero.
        base.iter().sum()
    });
    (totals, cuts)
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn stationary_aperture_selects_higher_energy_particles() {
    let ([flux, energy_flux], cuts) = incident_fluxes(0.0, |x, y, z| {
        let flux = x[1] * y[0] * z[0] / 8.0;
        let energy = (x[3] * y[0] * z[0] + x[1] * (y[2] * z[0] + y[0] * z[2])) / 16.0;
        [flux, energy]
    });
    assert_eq!(cuts, 0);
    check(flux, 1.0 / 4.0);
    let mean_energy = energy_flux / flux;
    check(mean_energy, 7.0 / 12.0);
    assert!(mean_energy > 1.0 / 2.0);
}

#[test]
fn moving_sticking_wall_reverses_tangential_impulse_with_correlation() {
    let u = -0.5;
    for sigma in [-1.0, 1.0] {
        let ([normal, tangential], cuts) = incident_fluxes(u, |q, y, z| {
            // vx = q + u in the correlated part of the density.
            let q2_x = q[3] + u * q[2];
            let q_x = q[2] + u * q[1];
            let normal = 1.5 * (q[2] * y[0] + 0.5 * sigma * q2_x * y[1]) * z[0] / 8.0;
            let tangential = (q[1] * y[1] + 0.5 * sigma * q_x * y[2]) * z[0] / 8.0;
            [normal, tangential]
        });
        assert!(cuts > 0);
        check(normal, 27.0 / 32.0);
        check(tangential, sigma * 3.0 / 64.0);
    }
}
