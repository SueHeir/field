use std::collections::BTreeMap;

use field_core::{operators::face_divergence, StructuredMesh, UniformMesh, UniformMeshConfig};

fn mesh(ny: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: 3,
        ny,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0, ny as f64, 1.0],
        ..Default::default()
    })
}

fn arrow(mask: usize, bit: usize) -> i32 {
    if mask & (1 << bit) == 0 {
        -1
    } else {
        1
    }
}

fn is_ice(mesh: &UniformMesh, x: &[[i32; 4]], y: &[[i32; 3]]) -> bool {
    let div = face_divergence(mesh, |face| {
        let [nx, ny, _] = face.area_normal;
        let i = face.centroid[0] as usize;
        let j = face.centroid[1] as usize;
        if nx != 0.0 {
            f64::from(x[j][i]) * nx
        } else if ny != 0.0 {
            f64::from(y[j][i]) * ny
        } else {
            0.0
        }
    });
    let mut balanced = true;
    for j in 0..x.len() {
        for i in 0..3 {
            let value = div[mesh.idx(i, j, 0)];
            assert!(value.is_finite(), "cell ({i}, {j}): {value}");
            balanced &= value == 0.0;
        }
    }
    balanced
}

#[test]
fn domain_wall_refined_asm_census() {
    let mesh = mesh(3);
    let mut census = BTreeMap::new();
    let mut accepted = 0;
    for mask in 0..4096 {
        let x: [_; 3] =
            std::array::from_fn(|j| [1, arrow(mask, 2 * j), arrow(mask, 2 * j + 1), -1]);
        let y = [
            [-1; 3],
            std::array::from_fn(|i| arrow(mask, 6 + i)),
            std::array::from_fn(|i| arrow(mask, 9 + i)),
            [1; 3],
        ];
        if !is_ice(&mesh, &x, &y) {
            continue;
        }
        accepted += 1;
        let mut up = y[1].iter().enumerate().filter(|&(_, &a)| a == 1);
        let (k, _) = up.next().expect("missing upward arrow on first cut");
        assert!(up.next().is_none(), "mask {mask}: {:?}", y[1]);
        let r = x
            .iter()
            .flat_map(|row| row.windows(2))
            .filter(|pair| *pair == [-1, 1])
            .count();
        *census.entry((k, r)).or_insert(0) += 1;
    }
    assert_eq!(accepted, 7);
    assert_eq!(
        census,
        BTreeMap::from([((0, 0), 2), ((1, 0), 2), ((2, 0), 2), ((1, 1), 1)])
    );
}

#[test]
fn torus_winding_sector_census() {
    let mesh = mesh(2);
    let mut sectors = [[0; 4]; 3];
    let mut accepted = 0;
    for mask in 0..4096 {
        let x: [[i32; 4]; 2] =
            std::array::from_fn(|j| std::array::from_fn(|i| arrow(mask, 3 * j + i % 3)));
        let y: [[i32; 3]; 3] =
            std::array::from_fn(|j| std::array::from_fn(|i| arrow(mask, 6 + 3 * (j % 2) + i)));
        if !is_ice(&mesh, &x, &y) {
            continue;
        }
        accepted += 1;
        let x_sum = x[0][0] + x[1][0];
        for (a, b) in x[0].iter().zip(x[1]) {
            assert_eq!(a + b, x_sum, "mask {mask}");
        }
        let y_sum = y[0].iter().sum::<i32>();
        for cut in y {
            assert_eq!(cut.iter().sum::<i32>(), y_sum, "mask {mask}");
        }
        let row = [-2, 0, 2]
            .iter()
            .position(|&s| s == x_sum)
            .expect("unexpected X");
        let col = [-3, -1, 1, 3]
            .iter()
            .position(|&s| s == y_sum)
            .expect("unexpected Y");
        sectors[row][col] += 1;
    }
    assert_eq!(accepted, 44);
    assert_eq!(sectors, [[1, 3, 3, 1], [2, 12, 12, 2], [1, 3, 3, 1]]);
}
