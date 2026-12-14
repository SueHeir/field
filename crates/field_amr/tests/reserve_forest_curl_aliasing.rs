use field_amr::{ForestMesh, ForestSpec};
use field_core::{face_divergence, FvMesh};

fn forest() -> ForestMesh {
    ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [1.0, 0.0, 0.0],
        bounds_hi: [3.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 2)],
    })
}

fn check_owned(mesh: &ForestMesh, div: &[f64], coarse: f64, fine: f64) {
    assert_eq!(div.len(), mesh.n_cells_total());
    let mut counts = [0, 0];
    for (cell, &value) in div.iter().enumerate() {
        if !mesh.is_local_cell(cell) {
            continue;
        }
        let x = mesh.cell_centroid(cell)[0];
        assert!(x.is_finite());
        let parent = usize::from(x >= 2.0);
        counts[parent] += 1;
        let expected = [coarse, fine][parent];
        assert!(
            value.is_finite() && (value - expected).abs() <= 1e-12,
            "cell {cell} at x={x}: divergence {value}, expected {expected}"
        );
    }
    assert_eq!(counts, [1, 64]);
}

#[test]
fn exact_curl_flux_has_zero_divergence_on_every_owned_leaf() {
    let mesh = forest();
    let div = face_divergence(&mesh, |face| {
        let [x, y, _] = face.centroid;
        let [nx, ny, _] = face.area_normal;
        let w = nx.abs().sqrt();
        3.0 * x * (y * y + w * w / 12.0) * nx - y.powi(3) * ny
    });
    check_owned(&mesh, &div, 0.0, 0.0);
}

#[test]
fn centroid_curl_flux_has_signed_midpoint_defects() {
    let mesh = forest();
    let div = face_divergence(&mesh, |face| {
        let [x, y, _] = face.centroid;
        let [nx, ny, _] = face.area_normal;
        3.0 * x * y * y * nx - y.powi(3) * ny
    });

    // Midpoint minus exact mean on a +x trace is -x*w²/4.
    // The unit coarse cell has an unsplit left trace and 16 right tiles of total area one.
    let defect = |x: f64, w: f64| -x * w * w / 4.0;
    let h = 0.25;
    let coarse = defect(2.0, h) - defect(1.0, 1.0);
    // Equal-width fine traces give the x slope of the defect after volume division.
    let fine = -h * h / 4.0;
    check_owned(&mesh, &div, coarse, fine);
}
