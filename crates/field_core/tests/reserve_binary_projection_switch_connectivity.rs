use field_core::{CartesianMesh, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::{BTreeMap, BTreeSet};

fn fixture(nx: usize, ny: usize, nz: usize) -> (UniformMesh, BTreeMap<usize, usize>) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        ..Default::default()
    });
    let mut labels = BTreeMap::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let cell = mesh.idx(x, y, z);
                assert!(mesh.is_local_cell(cell));
                assert_eq!(labels.insert(cell, x + nx * (y + ny * z)), None);
            }
        }
    }
    (mesh, labels)
}

fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |a| (a + 1..n).map(move |b| (a, b)))
}

fn rectangles(nx: usize, ny: usize) -> Vec<(u64, u64)> {
    let bit = |x: usize, y: usize| 1u64 << (x + nx * y);
    let mut moves = Vec::new();
    for (x, u) in pairs(nx) {
        for (y, v) in pairs(ny) {
            moves.push((bit(x, y) | bit(u, v), bit(x, v) | bit(u, y)));
        }
    }
    moves
}

fn switch_graph(states: &BTreeSet<u64>, moves: &[(u64, u64)]) -> (Vec<usize>, usize) {
    let mut unseen = states.clone();
    let mut sizes = Vec::new();
    let mut edges = 0;
    while let Some(start) = unseen.pop_first() {
        let mut stack = vec![start];
        let mut size = 0;
        while let Some(mask) = stack.pop() {
            size += 1;
            for &(a, b) in moves {
                let occupied = mask & (a | b);
                if occupied != a && occupied != b {
                    continue;
                }
                let next = mask ^ (a | b);
                assert!(states.contains(&next));
                if mask < next {
                    edges += 1;
                }
                if unseen.remove(&next) {
                    stack.push(next);
                }
            }
        }
        sizes.push(size);
    }
    (sizes, edges)
}

#[test]
fn rectangle_switches_connect_each_ordered_projection() {
    let (mesh, labels) = fixture(4, 3, 1);
    let scan = |mut cell, axis, length: u32| {
        let mut line = 0u64;
        while mesh.is_local_cell(cell) {
            let bit = 1u64 << labels[&cell];
            assert_eq!(line & bit, 0);
            line |= bit;
            let &[next] = mesh.axis_neighbors(cell, axis, true) else {
                panic!("expected one forward neighbor");
            };
            cell = next;
        }
        assert_eq!(line.count_ones(), length);
        line
    };
    let lines: Vec<_> = (0..3)
        .map(|y| scan(mesh.idx(0, y, 0), 0, 4))
        .chain((0..4).map(|x| scan(mesh.idx(x, 0, 0), 1, 3)))
        .collect();
    let mut groups = BTreeMap::new();
    for mask in 0u64..4096 {
        let sums: Vec<_> = lines
            .iter()
            .map(|line| (mask & line).count_ones())
            .collect();
        groups
            .entry(sums)
            .or_insert_with(BTreeSet::new)
            .insert(mask);
    }
    let moves = rectangles(4, 3);
    let mut histogram = BTreeMap::new();
    let mut edges = 0;
    for (sums, group) in groups {
        let (sizes, count) = switch_graph(&group, &moves);
        assert_eq!(sizes, [group.len()], "projection {sums:?}");
        edges += count;
        *histogram.entry(group.len()).or_insert(0) += 1;
    }
    assert_eq!(edges, 4608);
    assert_eq!(
        histogram,
        BTreeMap::from([
            (1, 1066),
            (2, 324),
            (3, 192),
            (4, 12),
            (5, 144),
            (6, 22),
            (7, 24),
            (8, 36),
            (12, 30),
            (15, 6)
        ])
    );
}

fn face_lines(n: usize) -> [Vec<u64>; 3] {
    let (mesh, labels) = fixture(n, n, n);
    let mut adjacency = [
        vec![0u64; n * n * n],
        vec![0; n * n * n],
        vec![0; n * n * n],
    ];
    mesh.for_each_face(&mut |face| {
        if !mesh.is_local_cell(face.owner) || !mesh.is_local_cell(face.other) {
            return;
        }
        let mut axes = (0..3).filter(|&i| face.area_normal[i] != 0.0);
        let axis = axes.next().unwrap();
        assert_eq!(axes.next(), None);
        let a = labels[&face.owner];
        let b = labels[&face.other];
        adjacency[axis][a] |= 1 << b;
        adjacency[axis][b] |= 1 << a;
    });
    let lines = adjacency.map(|neighbors| {
        let mut components = Vec::new();
        let mut seen = 0u64;
        for start in 0..neighbors.len() {
            if seen & (1 << start) != 0 {
                continue;
            }
            let mut pending = 1u64 << start;
            let mut line = 0u64;
            while pending != 0 {
                let i = pending.trailing_zeros() as usize;
                line |= 1 << i;
                pending = (pending | neighbors[i]) & !line;
            }
            assert_eq!(line.count_ones() as usize, n);
            seen |= line;
            components.push(line);
        }
        assert_eq!(components.len(), n * n);
        components
    });
    for (xy, line) in lines[2].iter().enumerate() {
        assert_eq!(
            *line,
            (0..n).fold(0u64, |bits, z| bits | (1 << (xy + n * n * z)))
        );
    }
    lines
}

fn enumerate(
    columns: &[u64],
    conflicts: &[u64],
    used: u64,
    mask: u64,
    solutions: &mut BTreeSet<u64>,
) {
    let Some((&column, rest)) = columns.split_first() else {
        assert!(solutions.insert(mask));
        return;
    };
    let mut choices = column & !used;
    while choices != 0 {
        let i = choices.trailing_zeros() as usize;
        choices &= choices - 1;
        enumerate(
            rest,
            conflicts,
            used | conflicts[i],
            mask | (1 << i),
            solutions,
        );
    }
}

#[test]
fn parity_switch_components_of_unit_line_volumes() {
    for (n, expected) in [(3, vec![1; 12]), (4, vec![576])] {
        let lines = face_lines(n);
        let mut conflicts = vec![0u64; n * n * n];
        for &line in lines.iter().flatten() {
            for (i, blocked) in conflicts.iter_mut().enumerate() {
                if line & (1 << i) != 0 {
                    *blocked |= line;
                }
            }
        }
        let mut solutions = BTreeSet::new();
        enumerate(&lines[2], &conflicts, 0, 0, &mut solutions);
        for mask in &solutions {
            assert!(lines
                .iter()
                .flatten()
                .all(|line| (mask & line).count_ones() == 1));
        }
        let mut moves = Vec::new();
        for (a, b) in rectangles(n, n) {
            for (z, w) in pairs(n) {
                let (lo, hi) = (z * n * n, w * n * n);
                moves.push(((a << lo) | (b << hi), (b << lo) | (a << hi)));
            }
        }
        assert_eq!(switch_graph(&solutions, &moves).0, expected, "n={n}");
    }
}
