use field_amr::{ForestMesh, ForestSpec};
use field_core::{face_divergence_pair, FvMesh};

fn check_mixed_fluxes(refined: [usize; 3]) {
    // Dyadic widths keep both the face sums and the analytic values exact.
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 3,
        ncz: 3,
        bounds_lo: [-3.5, 1.25, -2.0],
        bounds_hi: [-0.5, 7.25, -0.5],
        depth: vec![(refined, 2)],
    });

    let (a, b) = face_divergence_pair(&mesh, |face| {
        let [x, y, z] = face.centroid;
        let [nx, ny, nz] = face.area_normal;
        (
            x * y * nx + y * z * ny + z * x * nz,
            2.0 * x * z * nx - x * y * ny + 3.0 * y * z * nz,
        )
    });

    let mut checked = 0;
    for cell in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let [x, y, z] = mesh.cell_centroid(cell);
        assert_eq!(a[cell], y + z + x, "channel A, cell {cell}");
        assert_eq!(b[cell], 2.0 * z - x + 3.0 * y, "channel B, cell {cell}");
        checked += 1;
    }
    assert_eq!(checked, 26 + 4usize.pow(3));
}

#[test]
fn mixed_fluxes_across_all_six_sides_of_a_four_to_one_jump() {
    check_mixed_fluxes([1, 1, 1]);
}

#[test]
fn mixed_fluxes_at_a_four_to_one_jump_touching_three_boundaries() {
    check_mixed_fluxes([0, 2, 0]);
}
