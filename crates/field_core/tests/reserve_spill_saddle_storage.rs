use field_core::{BoundarySide, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

type Terrain = [[u8; 7]; 5];
const HEIGHTS: Terrain = [
    [9; 7],
    [9, 1, 2, 5, 3, 1, 9],
    [3, 0, 1, 5, 2, 1, 6],
    [9, 2, 0, 5, 0, 2, 9],
    [9; 7],
];

fn slab() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: 7,
        ny: 5,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [28.0, 5.0, 1.0],
        x_edges: Some(vec![0., 1., 3., 6., 10., 15., 21., 28.]),
        ..Default::default()
    })
}

fn spill_levels(mesh: &UniformMesh, terrain: &Terrain) -> Vec<u8> {
    let n = mesh.n_cells_total();
    let mut height = vec![u8::MAX; n];
    for (y, row) in terrain.iter().enumerate() {
        for (x, &h) in row.iter().enumerate() {
            height[mesh.idx(x, y, 0)] = h;
        }
    }

    let mut neighbors = vec![Vec::new(); n];
    let mut spill = vec![u8::MAX; n];
    let mut queue = BinaryHeap::new();
    mesh.for_each_face(&mut |face| {
        let (a, b) = (face.owner, face.other);
        assert!(mesh.is_local_cell(a));
        if mesh.is_local_cell(b) {
            neighbors[a].push(b);
            neighbors[b].push(a);
        } else if let Some(patch) = face.patch {
            let side = BoundarySide::from_index(patch).expect("Cartesian boundary");
            if side.axis() < 2 && spill[a] == u8::MAX {
                spill[a] = height[a];
                queue.push(Reverse((height[a], a)));
            }
        }
    });

    while let Some(Reverse((level, a))) = queue.pop() {
        if level != spill[a] {
            continue;
        }
        for &b in &neighbors[a] {
            let candidate = level.max(height[b]);
            if candidate < spill[b] {
                spill[b] = candidate;
                queue.push(Reverse((candidate, b)));
            }
        }
    }
    spill
}

fn first_access() -> Terrain {
    let mut first = [[u8::MAX; 7]; 5];
    for level in 0..=9 {
        let mut seen = [[false; 7]; 5];
        let mut stack = Vec::new();
        for (y, row) in HEIGHTS.iter().enumerate() {
            for x in 0..row.len() {
                if x == 0 || x == 6 || y == 0 || y == 4 {
                    stack.push((x, y));
                }
            }
        }
        while let Some((x, y)) = stack.pop() {
            if seen[y][x] || HEIGHTS[y][x] > level {
                continue;
            }
            seen[y][x] = true;
            first[y][x] = first[y][x].min(level);
            if x > 0 {
                stack.push((x - 1, y));
            }
            if x < 6 {
                stack.push((x + 1, y));
            }
            if y > 0 {
                stack.push((x, y - 1));
            }
            if y < 4 {
                stack.push((x, y + 1));
            }
        }
    }
    first
}

#[test]
fn saddle_matches_boundary_reachability_at_integer_levels() {
    let mesh = slab();
    let spill = spill_levels(&mesh, &HEIGHTS);
    let expected = first_access();
    let mut inventory = 0.0;
    for (y, row) in HEIGHTS.iter().enumerate() {
        for (x, &h) in row.iter().enumerate() {
            let c = mesh.idx(x, y, 0);
            assert_eq!(spill[c], expected[y][x], "cell ({x}, {y})");
            inventory += f64::from(spill[c] - h) * mesh.cell_volume(c);
        }
    }
    assert_eq!(inventory, 146.0);
}

#[test]
fn raised_left_outlet_drains_both_basins_at_six() {
    let mut terrain = HEIGHTS;
    terrain[2][0] = 7;
    let mesh = slab();
    let spill = spill_levels(&mesh, &terrain);
    let mut layers = [0.0; 6];
    for (y, row) in terrain.iter().enumerate() {
        for (x, &h) in row.iter().enumerate() {
            let c = mesh.idx(x, y, 0);
            let expected = if x == 0 || x == 6 || y == 0 || y == 4 {
                h
            } else {
                6
            };
            assert_eq!(spill[c], expected, "cell ({x}, {y})");
            for level in h..spill[c] {
                layers[usize::from(level)] += mesh.cell_volume(c);
            }
        }
    }
    assert_eq!(layers, [10., 27., 43., 48., 48., 60.]);
    assert_eq!(layers.iter().sum::<f64>(), 236.0);
}
