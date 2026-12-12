use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

fn forest() -> ForestMesh {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 2,
        ncz: 1,
        bounds_lo: [-2.0, 0.0, 0.0],
        bounds_hi: [4.0, 2.0, 0.5],
        depth: vec![([1, 0, 0], 2), ([2, 1, 0], 1)],
    });
    assert_eq!(mesh.base_dims(), [5, 4, 3]);
    assert_eq!(mesh.n_local_cells(), 4 + 64 + 8);
    mesh
}

fn leaf_fields(mesh: &ForestMesh) -> (Vec<f64>, Vec<f64>) {
    let mut means = Vec::new();
    let mut fluctuations = Vec::new();
    let mut integrals = [0.0; 60];
    let mut counts = [0; 60];
    for c in 0..mesh.n_cells_total() {
        let [x, y, z] = mesh.cell_centroid(c);
        let q = [(x + 2.0) / 2.0, y, 2.0 * z];
        let [i, j, k] = q.map(|v| (v.floor() + 1.0) as usize);
        let parent = (i * 4 + j) * 3 + k;
        let [dx, dy, dz] = q.map(|v| v - v.floor() - 0.5);
        // Reflection across the parent centre pairs equal volumes with opposite offsets.
        let fluctuation = 8.0 * dx - 4.0 * dy + 2.0 * dz;
        means.push(parent as f64 - 30.0);
        fluctuations.push(fluctuation);
        integrals[parent] += mesh.cell_volume(c) * fluctuation;
        counts[parent] += 1;
    }
    assert_eq!(counts[16], 1);
    assert_eq!(counts[28], 64);
    assert_eq!(integrals, [0.0; 60]);
    (means, fluctuations)
}

fn project(mesh: &ForestMesh, values: &[f64]) -> Vec<f64> {
    let mut base = vec![f64::NAN; mesh.n_base_cells_total()];
    let mut projected = vec![f64::NAN; mesh.n_cells_total()];
    mesh.restrict_to_base(values, &mut base);
    mesh.prolong_from_base(&base, &mut projected);
    projected
}

#[test]
fn restriction_removes_fluctuations_across_a_depth_two_jump() {
    let mesh = forest();
    let (_, fluctuations) = leaf_fields(&mesh);
    assert!(fluctuations.iter().any(|&v| v != 0.0));
    let mut base = vec![f64::NAN; mesh.n_base_cells_total()];
    mesh.restrict_to_base(&fluctuations, &mut base);
    assert_eq!(base, [0.0; 60]);
    assert_eq!(
        project(&mesh, &fluctuations),
        vec![0.0; mesh.n_cells_total()]
    );
}

#[test]
fn projection_is_idempotent_and_loses_only_fluctuation_energy() {
    let mesh = forest();
    let (means, fluctuations) = leaf_fields(&mesh);
    let values: Vec<_> = means
        .iter()
        .zip(&fluctuations)
        .map(|(m, f)| m + f)
        .collect();
    let projected = project(&mesh, &values);
    assert_eq!(projected, means);
    assert_eq!(project(&mesh, &projected), projected);

    let norm_squared = |field: &[f64]| {
        field
            .iter()
            .enumerate()
            .map(|(c, &v)| mesh.cell_volume(c) * v * v)
            .sum::<f64>()
    };
    let before = norm_squared(&values);
    let after = norm_squared(&projected);
    assert!(after < before);
    assert_eq!(before - after, norm_squared(&fluctuations));
}
