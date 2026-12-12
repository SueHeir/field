use field_core::{FvMesh, MeshHierarchy, StructuredMesh, UniformMeshConfig};

fn hierarchy(ny: usize) -> MeshHierarchy {
    let config = UniformMeshConfig {
        nx: 8,
        ny,
        nz: 4,
        ng: 1,
        bounds_lo: [-3.0, -1.0, 2.0],
        bounds_hi: [1.0, 5.0, 10.0],
        ..Default::default()
    };
    MeshHierarchy::from_base(&config, 2)
}

fn check_transfer(h: &MeshHierarchy, coarse: &[f64], exact: impl Fn([f64; 3]) -> f64) {
    let fine = h.finest();
    let mut actual = vec![-12345.0; fine.n_cells_total()];
    let mut expected = actual.clone();
    let [nx, ny, nz] = fine.dims();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let c = fine.idx(i, j, k);
                expected[c] = exact(fine.cell_centroid(c));
            }
        }
    }

    h.prolong_multilinear(0, coarse, &mut actual);
    for (c, value) in actual.into_iter().enumerate() {
        assert_eq!(
            value,
            expected[c],
            "fine center {:?}",
            fine.cell_centroid(c)
        );
    }
}

#[test]
fn translated_grid_reproduces_mixed_tensor_modes() {
    let h = hierarchy(6);
    let mesh = h.coarsest();
    let modes = |[x, y, z]: [f64; 3]| 2.0 * x * y - 3.0 * y * z + 5.0 * z * x + 7.0 * x * y * z;
    let coarse: Vec<_> = (0..mesh.n_cells_total())
        .map(|c| modes(mesh.cell_centroid(c)))
        .collect();
    check_transfer(&h, &coarse, modes);
}

#[test]
fn singleton_y_reproduces_xz_without_nan_contamination_or_fine_ghost_writes() {
    let h = hierarchy(1);
    let mesh = h.coarsest();
    let [nx, _, nz] = mesh.total_dims();
    let xz = |[x, _, z]: [f64; 3]| x * z;
    let mut coarse = vec![f64::NAN; mesh.n_cells_total()];
    for i in 0..nx {
        for k in 0..nz {
            let c = mesh.idx_raw(i, mesh.n_ghost(), k);
            coarse[c] = xz(mesh.cell_centroid(c));
        }
    }
    check_transfer(&h, &coarse, xz);
}
