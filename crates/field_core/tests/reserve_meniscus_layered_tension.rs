use field_core::operators::face_divergence;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn line(nx: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, 1.0, 1.0],
        ..Default::default()
    })
}

fn forces(mesh: &UniformMesh, heights: &[f64], gamma: &[f64]) -> Vec<f64> {
    face_divergence(mesh, |face| {
        let nx = face.area_normal[0];
        if nx.abs() < f64::EPSILON {
            return 0.0;
        }
        // Face x=j lies between heights j and j+1, starting with the left ghost.
        let j = face.centroid[0].round() as usize;
        let p = heights[j + 1] - heights[j];
        nx * gamma[j] * p / 1.0_f64.hypot(p)
    })
}

fn check(actual: f64, expected: f64, tolerance: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= tolerance,
        "got {actual}, expected {expected}, absolute error {error} exceeds {tolerance}"
    );
}

#[test]
fn meniscus_has_constant_young_laplace_pressure() {
    let mesh = line(6);
    let mut heights = [0.0; 8];
    for j in 0..7 {
        let s = -0.75 + j as f64 / 4.0;
        heights[j + 1] = heights[j] + s / (1.0 - s * s).sqrt();
    }

    let pressure = forces(&mesh, &heights, &[1.0; 7]);
    let mut integrated = 0.0;
    let mut count = 0;
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        check(pressure[c], 0.25, 1e-12);
        integrated += pressure[c] * mesh.cell_volume(c);
        count += 1;
    }
    assert_eq!(count, 6);
    check(integrated, 1.5, 1e-12);
}

#[test]
fn layered_kink_balances_then_matches_negative_energy_gradient() {
    let mesh = line(5);
    let heights: [f64; 7] = std::array::from_fn(|i| {
        let x = i as f64 - 3.0;
        if x < 0.0 {
            x * 0.75
        } else {
            x * 4.0 / 3.0
        }
    });
    let balanced = forces(&mesh, &heights, &[4.0, 4.0, 4.0, 3.0, 3.0, 3.0]);
    let gamma = [4.0, 4.0, 4.0, 5.0, 5.0, 5.0];
    let changed = forces(&mesh, &heights, &gamma);

    let energy = |delta: f64| {
        let mut h = heights;
        h[3] += delta;
        h.windows(2)
            .zip(gamma)
            .map(|(pair, tension)| tension * 1.0_f64.hypot(pair[1] - pair[0]))
            .sum::<f64>()
    };
    let step = 1e-5;
    let negative_gradient = (energy(-step) - energy(step)) / (2.0 * step);

    let mut sites = [false; 5];
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let i = mesh.cell_centroid(c)[0].floor() as usize;
        sites[i] = true;
        check(balanced[c], 0.0, 1e-12);
        if i == 2 {
            check(changed[c], 8.0 / 5.0, 1e-12);
            check(changed[c], negative_gradient, 1e-8);
        } else {
            check(changed[c], 0.0, 1e-12);
        }
    }
    assert_eq!(sites, [true; 5]);
}
