use field_core::operators::{face_divergence, two_point_laplacian};
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

const WIDTHS: [f64; 3] = [1.0, 2.0, 4.0];

fn mesh() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 4,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: WIDTHS,
        ..Default::default()
    })
}

fn owned_cells(mesh: &dyn FvMesh) -> Vec<usize> {
    let cells: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&cell| mesh.is_local_cell(cell))
        .collect();
    assert_eq!(cells.len(), 4 * 4 * 4);
    cells
}

#[test]
fn face_divergence_cancels_directional_terms_but_preserves_a_source() {
    let mesh = mesh();
    let cells = owned_cells(&mesh);
    // The diagonal derivatives 2x, x, -3x are all nonzero at owned centroids.
    for source in [0.0, 1.0] {
        let divergence = face_divergence(&mesh, |face| {
            let [x, y, z] = face.centroid;
            let [ax, ay, az] = face.area_normal;
            x * x * ax + x * y * ay + (-3.0 * x * z + source * z * z) * az
        });
        for &cell in &cells {
            let z = mesh.cell_centroid(cell)[2];
            assert_eq!(
                divergence[cell],
                2.0 * source * z,
                "cell {cell}, source {source}"
            );
        }
    }
}

#[test]
fn channel_viscous_curvature_is_exact_for_each_wall_normal() {
    let mesh = mesh();
    let cells = owned_cells(&mesh);
    let nu = 0.125;
    let peak = 1.5;
    for (axis, width) in WIDTHS.into_iter().enumerate() {
        let velocity: Vec<_> = (0..mesh.n_cells_total())
            .map(|cell| {
                let s = mesh.cell_centroid(cell)[axis] / width;
                4.0 * peak * s * (1.0 - s)
            })
            .collect();
        let laplacian = two_point_laplacian(&mesh, &velocity);
        let expected = -8.0 * nu * peak / (width * width);
        for &cell in &cells {
            assert_eq!(nu * laplacian[cell], expected, "cell {cell}, axis {axis}");
        }
    }
}
