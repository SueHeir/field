use field_amr::{ForestMesh, ForestSpec};
use field_core::{two_point_laplacian, FvMesh};

fn restricted_laplacian(mesh: &ForestMesh, base: &[f64]) -> Vec<f64> {
    let mut leaves = vec![0.0; mesh.n_cells_total()];
    mesh.prolong_from_base(base, &mut leaves);
    let laplacian = two_point_laplacian(mesh, &leaves);
    let mut result = vec![0.0; mesh.n_base_cells_total()];
    mesh.restrict_to_base(&laplacian, &mut result);
    assert!(result.iter().all(|v| v.is_finite()));
    result
}

fn check_parent(result: &[f64], index: usize, expected: f64) {
    let actual = result[index];
    assert!(
        (actual - expected).abs() <= 1e-12,
        "parent {index}: got {actual}, expected {expected}"
    );
}

#[test]
fn mixed_x_depths_weight_parent_jumps_by_normal_spacing() {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [6.0, 1.0, 3.0],
        depth: vec![([1, 0, 0], 2), ([2, 0, 0], 1)],
    });
    let [nx, ny, nz] = mesh.base_dims();
    let q = [0.0, 15.0, 9.0];
    let mut base = vec![0.0; mesh.n_base_cells_total()];
    for i in 0..nx {
        base[i * ny * nz..(i + 1) * ny * nz].fill(q[i.clamp(1, 3) - 1]);
    }
    let result = restricted_laplacian(&mesh, &base);

    // Full face area A divided by parent volume AH and the sum of normal
    // half-widths H(2^-di + 2^-dj)/2 gives 2/[H²(2^-di + 2^-dj)].
    // H = 2: (2/5)(15 - 0) = 6 and (2/3)(9 - 15) = -4.
    for (i, expected) in [6.0, -10.0, 4.0].into_iter().enumerate() {
        check_parent(&result, ((i + 1) * ny + 1) * nz + 1, expected);
    }
}

#[test]
fn mirrored_y_ghosts_receive_opposite_parent_contributions() {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 1,
        ncy: 2,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 3.0],
        depth: vec![([0, 0, 0], 1), ([0, 1, 0], 2)],
    });
    let [_, ny, nz] = mesh.base_dims();
    let center_line = |j: usize| (ny + j) * nz + 1;
    let mut base = vec![0.0; mesh.n_base_cells_total()];
    base[center_line(0)] = -1.0;
    base[center_line(3)] = 3.0;
    let result = restricted_laplacian(&mesh, &base);

    // Mirrored depths give 2^d/H²: 8 and 16 for H = 1/2.
    let mut expected = vec![0.0; base.len()];
    for (j, value) in [8.0, -8.0, 48.0, -48.0].into_iter().enumerate() {
        expected[center_line(j)] = value;
    }
    for (index, value) in expected.into_iter().enumerate() {
        check_parent(&result, index, value);
    }
}
