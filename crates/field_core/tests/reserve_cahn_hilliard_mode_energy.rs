use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn potential_derivative(u: f64) -> f64 {
    u * u * u - u
}

fn periodic_rates(nx: usize, ny: usize, u: &[f64]) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(u.len(), nx * ny);
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, 2.0 * ny as f64, 1.0],
        ..Default::default()
    });

    let mut owned = vec![usize::MAX; u.len()];
    let mut wrapped = Vec::with_capacity(mesh.n_cells_total());
    for c in 0..mesh.n_cells_total() {
        let [x, y, _] = mesh.cell_centroid(c);
        let i = (x.floor() as isize).rem_euclid(nx as isize) as usize;
        let j = ((y / 2.0).floor() as isize).rem_euclid(ny as isize) as usize;
        let p = i + nx * j;
        wrapped.push(p);
        if mesh.is_local_cell(c) {
            owned[p] = c;
        }
    }

    let lap = |values: &[f64]| -> Vec<f64> {
        let padded: Vec<_> = wrapped.iter().map(|&p| values[p]).collect();
        let result = two_point_laplacian(&mesh, &padded);
        owned.iter().map(|&c| result[c]).collect()
    };
    let mu: Vec<_> = u
        .iter()
        .zip(lap(u))
        .map(|(&v, lu)| potential_derivative(v) - lu / 8.0)
        .collect();
    let r = lap(&mu);
    assert!(mu.iter().chain(&r).all(|v| v.is_finite()));
    (mu, r)
}

#[test]
fn cubic_cosine_generates_second_and_third_harmonics() {
    let u = [6, 4, 0, -2, 0, 4].map(|v| f64::from(v) / 8.0);
    let (_, r) = periodic_rates(6, 1, &u);

    // For c_k = cos(k*pi*x/3), u = 1/4 + c_1/2. The nonconstant
    // terms of 64*mu are -16*c_1 + 6*c_2 + 2*c_3; L scales them by -1,-3,-4.
    let expected = [-10, 25, -7, -26, -7, 25].map(|v| f64::from(v) / 64.0);
    assert_eq!(r, expected);
}

#[test]
fn periodic_energy_derivative_equals_negative_dissipation_and_mass_rate_is_zero() {
    let (nx, ny) = (4, 3);
    let u = [-3, 2, 1, 4, 0, -2, 3, 1, 2, -1, -4, 0].map(|v| f64::from(v) / 4.0);
    let (mu, r) = periodic_rates(nx, ny, &u);
    assert_eq!(r.iter().sum::<f64>(), 0.0);

    let mut derivative = 0.0;
    let mut dissipation = 0.0;
    for y in 0..ny {
        for x in 0..nx {
            let p = x + nx * y;
            derivative += 2.0 * (u[p].powi(3) - u[p]) * r[p];
            let east = (x + 1) % nx + nx * y;
            let north = x + nx * ((y + 1) % ny);
            for (q, h) in [(east, 1.0), (north, 2.0)] {
                derivative += 2.0 * (u[q] - u[p]) * (r[q] - r[p]) / (8.0 * h * h);
                dissipation += 2.0 * ((mu[q] - mu[p]) / h).powi(2);
            }
        }
    }
    assert!(derivative.is_finite() && dissipation.is_finite());
    assert_eq!(derivative, -dissipation);
    assert_eq!(derivative, -14715.0 / 4096.0);
}
