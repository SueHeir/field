use field_core::operators::{face_divergence, face_divergence_pair};
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn fixture(columns: [f64; 5]) -> (UniformMesh, Vec<f64>) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 5,
        ny: 2,
        nz: 2,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [5.0, 2.0, 3.0],
        ..Default::default()
    });
    let u = (0..mesh.n_cells_total())
        .map(|c| columns[mesh.cell_centroid(c)[0].clamp(0.0, 4.0) as usize])
        .collect();
    (mesh, u)
}

fn flux(a: f64, b: f64, n: f64) -> f64 {
    n * (a * a + a * b + b * b) / 6.0
}

fn check_budget(mesh: &dyn FvMesh, u: &[f64], div: &[f64], mass: f64, entropy: f64) {
    let mut total = 0.0;
    let mut weighted = 0.0;
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        assert!(div[c].is_finite(), "nonfinite divergence at cell {c}");
        let contribution = mesh.cell_volume(c) * div[c];
        total += contribution;
        weighted += u[c] * contribution;
    }
    for (name, actual, expected) in [("mass", total, mass), ("entropy", weighted, entropy)] {
        assert!(
            actual.is_finite() && (actual - expected).abs() <= 1e-12,
            "{name}: expected {expected}, got {actual}"
        );
    }
}

#[test]
fn burgers_divergence_matches_boundary_fluxes() {
    let (mesh, u) = fixture([1.0, -2.0, 0.0, 3.0, 2.0]);
    let div = face_divergence(&mesh, |f| flux(u[f.owner], u[f.other], f.area_normal[0]));

    // Boundary area times the change in u²/2 and u³/3, respectively.
    let mass = 6.0 * (4.0 - 1.0) / 2.0;
    let entropy = 6.0 * (8.0 - 1.0) / 3.0;
    check_budget(&mesh, &u, &div, mass, entropy);
}

#[test]
fn burgers_damping_adds_squared_jump_entropy_without_changing_mass() {
    let (mesh, u) = fixture([1.0, -2.0, 0.0, 3.0, -1.0]);
    let (undamped, damped) = face_divergence_pair(&mesh, |f| {
        let (a, b, n) = (u[f.owner], u[f.other], f.area_normal[0]);
        let q = flux(a, b, n);
        (q, q + 1.5 * n.abs() * (a - b))
    });

    let boundary_entropy = 6.0 * (-1.0 - 1.0) / 3.0;
    let squared_jumps = 9.0 + 4.0 + 9.0 + 16.0;
    check_budget(&mesh, &u, &undamped, 0.0, boundary_entropy);
    check_budget(
        &mesh,
        &u,
        &damped,
        0.0,
        boundary_entropy + 1.5 * 6.0 * squared_jumps,
    );
}
