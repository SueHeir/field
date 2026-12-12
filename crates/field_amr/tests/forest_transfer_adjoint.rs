use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

fn check_adjoint(spec: ForestSpec) {
    let mesh = ForestMesh::from_spec(&spec);
    let counts = [spec.ncx, spec.ncy, spec.ncz];
    assert_eq!(mesh.base_dims(), counts.map(|n| n + 2));
    let [nx, ny, nz] = mesh.base_dims();
    let width = [0, 1, 2].map(|a| (spec.bounds_hi[a] - spec.bounds_lo[a]) / counts[a] as f64);
    let base_volume = width.iter().product::<f64>();

    // Small integers and dyadic volumes keep both inner products exact.
    let coarse: Vec<_> = (0..nx * ny * nz).map(|b| 2.0 * b as f64 - 71.0).collect();
    let leaf: Vec<_> = (0..mesh.n_cells_total())
        .map(|c| ((37 * c + 11) % 101) as f64 - 50.0)
        .collect();
    let mut prolonged = vec![f64::NAN; leaf.len()];
    let mut restricted = vec![f64::NAN; coarse.len()];
    mesh.prolong_from_base(&coarse, &mut prolonged);
    mesh.restrict_to_base(&leaf, &mut restricted);

    let mut sums = vec![0.0; coarse.len()];
    let mut children = vec![0usize; coarse.len()];
    let mut leaf_dot = 0.0;
    let mut refined_ghost = false;
    for c in 0..leaf.len() {
        let center = mesh.cell_centroid(c);
        let [i, j, k] = [0, 1, 2].map(|a| {
            let index = ((center[a] - spec.bounds_lo[a]) / width[a]).floor() + 1.0;
            assert!((0.0..(counts[a] + 2) as f64).contains(&index));
            index as usize
        });
        let b = (i * ny + j) * nz + k;
        assert_eq!(prolonged[c], coarse[b], "leaf {c}, parent {b}");
        sums[b] += leaf[c];
        children[b] += 1;
        let volume = mesh.cell_volume(c);
        refined_ghost |= !mesh.is_local_cell(c) && volume < base_volume;
        leaf_dot += volume * prolonged[c] * leaf[c];
    }
    assert!(refined_ghost);

    // Each block is uniformly subdivided, so its arithmetic mean is an
    // independent reference that does not use the mesh's volume weights.
    let mut base_dot = 0.0;
    for b in 0..coarse.len() {
        assert!(children[b] > 0, "empty parent {b}");
        assert_eq!(restricted[b], sums[b] / children[b] as f64, "parent {b}");
        base_dot += base_volume * coarse[b] * restricted[b];
    }
    assert_eq!(leaf_dot, base_dot, "<P coarse, leaf> != <coarse, R leaf>");
}

#[test]
fn adjoint_at_unbalanced_corner() {
    check_adjoint(ForestSpec {
        ncx: 4,
        ncy: 3,
        ncz: 2,
        bounds_lo: [-2.0, 1.0, -4.0],
        bounds_hi: [0.0, 7.0, 4.0],
        depth: vec![([0, 2, 0], 2), ([1, 2, 0], 1), ([3, 0, 1], 1)],
    });
}

#[test]
fn adjoint_across_both_ghost_layers_of_thin_slab() {
    check_adjoint(ForestSpec {
        ncx: 3,
        ncy: 2,
        ncz: 1,
        bounds_lo: [1.0, -1.0, 0.0],
        bounds_hi: [7.0, 1.0, 0.25],
        depth: vec![([1, 0, 0], 1), ([1, 1, 0], 2)],
    });
}
