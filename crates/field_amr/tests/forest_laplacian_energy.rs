use field_amr::{ForestMesh, ForestSpec};
use field_core::{two_point_laplacian, AdaptiveMesh, FvMesh};

fn forest() -> ForestMesh {
    ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0, 1.5, 0.5],
        depth: vec![([1, 0, 0], 1), ([2, 0, 0], 2)],
    })
}

fn sample(mesh: &ForestMesh, field: impl Fn(f64, f64, f64) -> f64) -> Vec<f64> {
    (0..mesh.n_cells_total())
        .map(|c| {
            let [x, y, z] = mesh.cell_centroid(c);
            field(x, y, z)
        })
        .collect()
}

fn weighted_dot(mesh: &ForestMesh, u: &[f64], v: &[f64]) -> f64 {
    (0..mesh.n_cells_total())
        .map(|c| mesh.cell_volume(c) * u[c] * v[c])
        .sum()
}

fn face_form(mesh: &ForestMesh, u: &[f64], v: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut ghost_terms = 0;
    let mut interface_terms = 0;
    mesh.for_each_face(&mut |face| {
        let (i, j) = (face.owner, face.other);
        let axis = face.area_normal.iter().position(|&a| a != 0.0).unwrap();
        // On Cartesian leaves only the two normal half-widths enter the projection.
        let distance = 0.5 * (mesh.cell_size_at(i)[axis] + mesh.cell_size_at(j)[axis]);
        let area = face.area_normal[axis].abs();
        assert!(area > 0.0 && distance > 0.0);
        let term = area / distance * (u[j] - u[i]) * (v[j] - v[i]);
        if term != 0.0 {
            if !mesh.is_local_cell(j) {
                ghost_terms += 1;
            } else if mesh.cell_level(i) != mesh.cell_level(j) {
                interface_terms += 1;
            }
        }
        sum += term;
    });
    assert!(ghost_terms > 0 && interface_terms > 0);
    sum
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-13 * expected.abs(),
        "actual {actual:e}, expected {expected:e}"
    );
}

#[test]
fn laplacian_is_volume_weighted_symmetric_including_ghosts() {
    let mesh = forest();
    let u = sample(&mesh, |x, y, z| x * x + y * z - z);
    let v = sample(&mesh, |x, y, z| x * y + y * y + 2.0 * z);
    let lu = two_point_laplacian(&mesh, &u);
    let lv = two_point_laplacian(&mesh, &v);
    let expected = -face_form(&mesh, &u, &v);
    assert_ne!(expected, 0.0);
    let lhs = weighted_dot(&mesh, &u, &lv);
    let rhs = weighted_dot(&mesh, &v, &lu);
    assert_close(lhs, rhs);
    assert_close(lhs, expected);
    assert_close(rhs, expected);
}

#[test]
fn laplacian_quadratic_form_is_negative_dirichlet_energy_including_ghosts() {
    let mesh = forest();
    let u = sample(&mesh, |x, y, z| x * z - y * y + 3.0 * z);
    let energy = face_form(&mesh, &u, &u);
    assert!(energy > 0.0);
    let lu = two_point_laplacian(&mesh, &u);
    assert_close(weighted_dot(&mesh, &u, &lu), -energy);
}
