use field_core::{AxisCellSizes, StructuredMesh, UniformMesh, UniformMeshConfig};

const X: [f64; 3] = [-8.0, -7.5, -6.0];
const Y: [f64; 4] = [3.0, 5.0, 5.25, 6.25];
const Z: [f64; 5] = [10.0, 13.0, 13.75, 16.25, 17.5];

const DX: [f64; 2] = [0.5, 1.5];
const DY: [f64; 3] = [2.0, 0.25, 1.0];
const DZ: [f64; 4] = [3.0, 0.75, 2.5, 1.25];

fn mesh(x: &[f64], y: &[f64], z: &[f64]) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: x.len() - 1,
        ny: y.len() - 1,
        nz: z.len() - 1,
        ng: 1,
        bounds_lo: [x[0], y[0], z[0]],
        bounds_hi: [x[x.len() - 1], y[y.len() - 1], z[z.len() - 1]],
        x_edges: Some(x.to_vec()),
        y_edges: Some(y.to_vec()),
        z_edges: Some(z.to_vec()),
    })
}

fn check(
    mesh: UniformMesh,
    map: impl Fn([usize; 3], [f64; 3]) -> ([usize; 3], [f64; 3]),
    scale: f64,
) {
    let mut sizes = AxisCellSizes::new();
    let columns = sizes.refresh(&mesh);
    for (i, dx) in DX.into_iter().enumerate() {
        for (j, dy) in DY.into_iter().enumerate() {
            for (k, dz) in DZ.into_iter().enumerate() {
                let ([a, b, c], expected) = map([i, j, k], [dx, dy, dz]);
                let cell = mesh.idx(a, b, c);
                let actual = [0, 1, 2].map(|axis| columns.column(axis)[cell]);
                assert_eq!(actual, expected, "widths at ({a}, {b}, {c})");
                assert_eq!(
                    actual.into_iter().product::<f64>(),
                    scale * dx * dy * dz,
                    "width product at ({a}, {b}, {c})"
                );
            }
        }
    }
}

#[test]
fn translated_graded_widths_match_logical_indices() {
    check(mesh(&X, &Y, &Z), |ijk, widths| (ijk, widths), 1.0);
}

#[test]
fn dilating_y_changes_only_its_width() {
    let stretched = Y.map(|y| 4.0 * y);
    check(
        mesh(&X, &stretched, &Z),
        |ijk, [dx, dy, dz]| (ijk, [dx, 4.0 * dy, dz]),
        4.0,
    );
}

#[test]
fn cyclic_permutation_moves_dilated_y_to_x() {
    let stretched = Y.map(|y| 4.0 * y);
    check(
        mesh(&stretched, &Z, &X),
        |[i, j, k], [dx, dy, dz]| ([j, k, i], [4.0 * dy, dz, dx]),
        4.0,
    );
}
