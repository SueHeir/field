use field_core::{face_divergence, FvMesh, UniformMesh, UniformMeshConfig};

const EDGES: [f64; 7] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0];

fn shell_masses(gravity: impl Fn(f64) -> f64) -> Vec<f64> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: EDGES.len() - 1,
        ng: 1,
        bounds_hi: [4.0, 1.0, 1.0],
        x_edges: Some(EDGES.to_vec()),
        ..Default::default()
    });
    let div = face_divergence(&mesh, |face| {
        let r = face.centroid[0];
        let area = face.area_normal[0];
        if area == 0.0 || r == 0.0 {
            0.0
        } else {
            r * r * gravity(r) * area
        }
    });
    let mut owned: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .collect();
    assert_eq!(owned.len(), EDGES.len() - 1);
    owned.sort_by(|&a, &b| mesh.cell_centroid(a)[0].total_cmp(&mesh.cell_centroid(b)[0]));
    owned
        .into_iter()
        .map(|c| -div[c] * mesh.cell_volume(c))
        .collect()
}

fn check_mass(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-11,
        "expected mass {expected}, got {actual}"
    );
}

#[test]
fn hollow_sphere_recovers_only_material_shell_masses() {
    let masses = shell_masses(|r| {
        if r <= 1.0 {
            0.0
        } else if r < 2.0 {
            -r + 1.0 / (r * r)
        } else {
            -7.0 / (r * r)
        }
    });
    let expected = [0.0, 0.0, 19.0 / 8.0, 37.0 / 8.0, 0.0, 0.0];
    for (&mass, exact) in masses.iter().zip(expected) {
        check_mass(mass, exact);
    }
    check_mass(masses.iter().sum(), 7.0);
}

fn plummer_mass_by_simpson(a: f64, b: f64) -> f64 {
    const N: u32 = 1024;
    let h = (b - a) / f64::from(N);
    let integrand = |r: f64| 15.0 * r * r / (1.0 + r * r).powf(2.5);
    let mut sum = integrand(a) + integrand(b);
    for i in 1..N {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * integrand(a + f64::from(i) * h);
    }
    sum * h / 3.0
}

#[test]
fn plummer_shell_masses_match_density_quadrature() {
    let masses = shell_masses(|r| -5.0 * r / (1.0 + r * r).powf(1.5));
    for (&mass, shell) in masses.iter().zip(EDGES.windows(2)) {
        assert!(mass > 0.0, "nonpositive mass {mass} in {shell:?}");
        check_mass(mass, plummer_mass_by_simpson(shell[0], shell[1]));
    }
    check_mass(masses.iter().sum(), 320.0 / 17.0_f64.powf(1.5));
}
