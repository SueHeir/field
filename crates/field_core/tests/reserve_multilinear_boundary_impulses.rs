use field_core::{FvMesh, MeshHierarchy, StructuredMesh, UniformMeshConfig};

fn check_impulse(ghost: [usize; 3], expected: impl Fn(usize, usize, usize) -> f64) -> f64 {
    let config = UniformMeshConfig {
        nx: 6,
        ny: 6,
        nz: 6,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        ..Default::default()
    };
    let hierarchy = MeshHierarchy::from_base(&config, 2);
    let coarse = hierarchy.level(1);
    let fine = hierarchy.level(0);
    assert_eq!(coarse.dims(), [3; 3]);
    assert_eq!(coarse.n_ghost(), 1);

    let mut source = vec![0.0; coarse.n_cells_total()];
    source[coarse.idx_raw(ghost[0], ghost[1], ghost[2])] = 1.0;
    let mut result = vec![f64::NAN; fine.n_cells_total()];
    hierarchy.prolong_multilinear(0, &source, &mut result);

    let mut total = 0.0;
    for i in 0..6 {
        for j in 0..6 {
            for k in 0..6 {
                let value = result[fine.idx(i, j, k)];
                assert_eq!(
                    value,
                    expected(i, j, k),
                    "ghost {ghost:?}, fine ({i}, {j}, {k})"
                );
                total += value;
            }
        }
    }
    total
}

#[test]
fn corner_ghost_reaches_only_the_nearest_fine_corner() {
    let total = check_impulse([0, 0, 0], |i, j, k| {
        if [i, j, k] == [0, 0, 0] {
            1.0 / 64.0
        } else {
            0.0
        }
    });
    assert_eq!(total, 1.0 / 64.0);
}

#[test]
fn low_and_high_face_ghosts_produce_one_tangential_plane_each() {
    let weights = [0.0, 1.0, 3.0, 3.0, 1.0, 0.0];
    for (raw_x, plane) in [(0, 0), (4, 5)] {
        let total = check_impulse([raw_x, 2, 2], |i, j, k| {
            if i == plane {
                weights[j] * weights[k] / 64.0
            } else {
                0.0
            }
        });
        assert_eq!(total, 1.0, "ghost x={raw_x}");
    }
}
