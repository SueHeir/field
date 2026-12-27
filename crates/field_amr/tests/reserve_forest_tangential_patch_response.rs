use field_amr::{ForestMesh, ForestSpec};
use field_core::{two_point_laplacian, FvMesh};

fn patch() -> ForestMesh {
    ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [4.0, 2.0, 1.0],
        depth: vec![([1, 0, 0], 2)],
    })
}

fn coordinate_response(mesh: &ForestMesh, axis: usize) -> Vec<f64> {
    let u: Vec<_> = (0..mesh.n_cells_total())
        .map(|c| mesh.cell_centroid(c)[axis])
        .collect();
    two_point_laplacian(mesh, &u)
}

#[test]
fn tangential_y_bias_matches_each_fine_box_and_cancels_on_coarse_cell() {
    let mesh = patch();
    let response = coordinate_response(&mesh, 1);
    let owned: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .collect();
    assert_eq!(owned.len(), 65);
    let check = |center: [f64; 3], expected: f64| {
        let c = *owned
            .iter()
            .find(|&&c| mesh.cell_centroid(c) == center)
            .unwrap_or_else(|| panic!("missing owned box at {center:?}"));
        assert!(
            (response[c] - expected).abs() < 1e-13,
            "at {center:?}: got {}, expected {expected}",
            response[c]
        );
    };

    let coarse = [1.0, 1.0, 0.5];
    check(coarse, 0.0);
    let [dx, dy, dz] = [2.0 / 4.0, 2.0 / 4.0, 1.0 / 4.0];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                let x = 2.0 + (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dy;
                let z = (k as f64 + 0.5) * dz;
                let expected = if i == 0 {
                    (coarse[1] - y) / ((x - coarse[0]) * dx)
                } else {
                    0.0
                };
                check([x, y, z], expected);
            }
        }
    }
}

#[test]
fn normal_x_response_vanishes_on_every_owned_leaf() {
    let mesh = patch();
    let response = coordinate_response(&mesh, 0);
    let mut checked = 0;
    for (c, &value) in response.iter().enumerate() {
        if mesh.is_local_cell(c) {
            assert_eq!(value, 0.0, "at {:?}", mesh.cell_centroid(c));
            checked += 1;
        }
    }
    assert_eq!(checked, 65);
}
