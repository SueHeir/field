use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn line_mesh(nx: usize, ny: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, 1.0],
        ..Default::default()
    })
}

fn laplacian(mesh: &UniformMesh, axis: usize, owned: &[f64], ends: [f64; 2]) -> Vec<f64> {
    let site = |c| (mesh.cell_centroid(c)[axis] + 0.5) as usize;
    let cells = 0..mesh.n_cells_total();
    let input: Vec<_> = cells
        .clone()
        .map(|c| match site(c) {
            0 => ends[0],
            i if i == owned.len() + 1 => ends[1],
            i => owned[i - 1],
        })
        .collect();
    let result = two_point_laplacian(mesh, &input);
    let mut line = vec![f64::NAN; owned.len()];
    for c in cells.filter(|&c| mesh.is_local_cell(c)) {
        line[site(c) - 1] = result[c];
    }
    assert!(line.iter().all(|v| v.is_finite()));
    line
}

#[test]
fn quartic_with_two_exterior_zeros_has_constant_fourth_difference() {
    let mesh = line_mesh(9, 1);
    let u: Vec<_> = (1..=9)
        .map(|i| f64::from(i * (i + 1) * (10 - i) * (11 - i)))
        .collect();
    let w = laplacian(&mesh, 0, &u, [0.0; 2]);
    let load = laplacian(&mesh, 0, &w, [u[0], u[8]]);
    assert_eq!(load, [24.0; 9]);
}

#[test]
fn simply_supported_green_convolution_recovers_point_load() {
    fn g(i: i32, j: i32) -> i32 {
        i.min(j) * (8 - i.max(j))
    }

    let mesh = line_mesh(1, 7);
    let u: Vec<_> = (1..=7)
        .map(|i| f64::from((1..=7).map(|k| g(i, k) * g(k, 3)).sum::<i32>()))
        .collect();
    let w = laplacian(&mesh, 1, &u, [0.0; 2]);
    for i in 1..=7 {
        assert_eq!(w[i - 1], f64::from(-8 * g(i as i32, 3)), "site {i}");
    }
    let load = laplacian(&mesh, 1, &w, [0.0; 2]);
    assert_eq!(load, [0.0, 0.0, 64.0, 0.0, 0.0, 0.0, 0.0]);
}
