use field_core::{CartesianMesh, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

fn fixture(nx: usize, ny: usize) -> (UniformMesh, Vec<usize>) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, 1.0],
        ..Default::default()
    });
    let cells = (0..nx * ny).map(|i| mesh.idx(i % nx, i / nx, 0)).collect();
    (mesh, cells)
}

fn label(cells: &[usize], cell: usize) -> usize {
    cells.iter().position(|&c| c == cell).expect("local cell")
}

fn relax(
    spins: &mut [i32],
    offsets: &[i32],
    neighbors: &[Vec<usize>],
    h: i32,
    order: impl Iterator<Item = usize> + Clone,
) -> (i32, i32) {
    let mut size = 0;
    let mut heat = 0;
    loop {
        let unstable = order.clone().find_map(|i| {
            let sum: i32 = neighbors[i].iter().map(|&j| spins[j]).sum();
            let field = h + offsets[i] + 4 * sum;
            (spins[i] * field < 0).then_some((i, field))
        });
        let Some((i, field)) = unstable else {
            return (size, heat);
        };
        heat -= 2 * spins[i] * field;
        spins[i] = -spins[i];
        size += 1;
    }
}

#[test]
fn nested_return_points_agree_for_both_flip_orders() {
    let (mesh, cells) = fixture(3, 3);
    let offsets = [-8, -10, -14, 2, -18, 0, 16, 18, 14];
    let mut neighbors = vec![Vec::new(); cells.len()];
    for (i, &cell) in cells.iter().enumerate() {
        for axis in 0..3 {
            for hi in [false, true] {
                for &other in mesh.axis_neighbors(cell, axis, hi) {
                    if mesh.is_local_cell(other) {
                        neighbors[i].push(label(&cells, other));
                    }
                }
            }
        }
    }

    let mut low = [-1; 9];
    let mut high = [-1; 9];
    let mut h = -41;
    let mut masks = Vec::new();
    for target in [9, -11, 5, -11, 9] {
        let delta = if target > h { 2 } else { -2 };
        while h != target {
            h += delta;
            relax(&mut low, &offsets, &neighbors, h, 0..9);
            relax(&mut high, &offsets, &neighbors, h, (0..9).rev());
            assert_eq!(low, high, "H={h}, heading to {target}");
        }
        let mask = low.iter().enumerate().fold(
            0,
            |mask, (i, &s)| {
                if s > 0 {
                    mask | (1 << i)
                } else {
                    mask
                }
            },
        );
        masks.push(mask);
    }
    assert_eq!(masks, [489, 448, 488, 448, 489]);
}

#[test]
fn face_bond_avalanches_and_heat_match_cycle_work() {
    let (mesh, cells) = fixture(4, 2);
    let offsets = [-6, 8, -4, 10, 2, -8, 4, -12];
    let mut neighbors = vec![Vec::new(); cells.len()];
    mesh.for_each_face(&mut |face| {
        if mesh.is_local_cell(face.owner) && mesh.is_local_cell(face.other) {
            let i = label(&cells, face.owner);
            let j = label(&cells, face.other);
            neighbors[i].push(j);
            neighbors[j].push(i);
        }
    });

    let mut spins = [-1; 8];
    let mut h = -41;
    let mut work = 0;
    let mut heat = 0;
    let mut events = Vec::new();
    for (target, delta) in [(41, 2), (-41, -2)] {
        while h != target {
            work -= spins.iter().sum::<i32>() * delta;
            h += delta;
            let (size, released) = relax(&mut spins, &offsets, &neighbors, h, 0..8);
            heat += released;
            if size > 0 {
                events.push((h, size));
            }
        }
    }
    assert_eq!(events, [(-1, 1), (5, 7), (3, 1), (-3, 7)]);
    assert_eq!(spins, [-1; 8]);
    assert_eq!(heat, 104);
    assert_eq!(work, 104);
}
