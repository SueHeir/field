use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn mesh(nx: usize, ny: usize) -> UniformMesh {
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

fn laplacian<const N: usize>(mesh: &UniformMesh, nx: usize, v: &[f64; N]) -> [f64; N] {
    let ny = N / nx;
    let mut field = vec![0.0; mesh.n_cells_total()];
    let mut owned = [usize::MAX; N];
    for (cell, value) in field.iter_mut().enumerate() {
        let [x, y, _] = mesh.cell_centroid(cell);
        // Ignore singleton coordinates to extend owned values across their faces.
        let i = x.floor() as isize;
        let j = if ny == 1 { 0 } else { y.floor() as isize };
        if (0..nx as isize).contains(&i) && (0..ny as isize).contains(&j) {
            let index = j as usize * nx + i as usize;
            *value = v[index];
            if mesh.is_local_cell(cell) {
                owned[index] = cell;
            }
        }
    }
    let lv = two_point_laplacian(mesh, &field);
    owned.map(|cell| lv[cell])
}

fn close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-12,
        "{actual} != {expected}"
    );
}

#[test]
fn least_concave_majorant_has_two_strict_contacts() {
    let mesh = mesh(7, 1);
    let g = [0.0, 6.0, 1.0, 2.0, 0.0, 4.0, 0.0];
    let mut v = g;
    for _ in 0..512 {
        let lv = laplacian(&mesh, 7, &v);
        v = std::array::from_fn(|i| {
            let continuation = v[i] + lv[i] / 2.0;
            assert!(continuation.is_finite());
            g[i].max(continuation)
        });
    }
    let lv = laplacian(&mesh, 7, &v);
    for (i, expected) in [3.0, 6.0, 5.5, 5.0, 4.5, 4.0, 2.0].into_iter().enumerate() {
        close(v[i], expected);
        match i + 1 {
            2 | 6 => assert!(lv[i].is_finite() && lv[i] < 0.0),
            _ => close(lv[i], 0.0),
        }
    }
}

#[test]
fn discounted_center_switches_from_continuation_to_stopping() {
    let mesh = mesh(3, 3);
    // m = (2+c)/5 and c = max(p, 4m/5): continuation gives 21c = 8,
    // while stopping gives c = p.
    for (p, center, midpoint) in [(0.25, 8.0 / 21.0, 10.0 / 21.0), (0.5, 0.5, 0.5)] {
        let g = [1.0, 0.0, 1.0, 0.0, p, 0.0, 1.0, 0.0, 1.0];
        let mut v = g;
        for _ in 0..128 {
            let lv = laplacian(&mesh, 3, &v);
            v = std::array::from_fn(|i| {
                let continuation = (4.0 / 5.0) * (v[i] + lv[i] / 4.0);
                assert!(continuation.is_finite());
                g[i].max(continuation)
            });
        }
        for i in [0, 2, 6, 8] {
            close(v[i], 1.0);
        }
        for i in [1, 3, 5, 7] {
            close(v[i], midpoint);
        }
        close(v[4], center);
        let lv = laplacian(&mesh, 3, &v);
        let continuation = (4.0 / 5.0) * (v[4] + lv[4] / 4.0);
        close(continuation, 4.0 * midpoint / 5.0);
        if center > p {
            assert!(continuation > p);
        } else {
            assert!(continuation < p);
        }
    }
}
