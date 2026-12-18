use field_core::{
    operators::face_divergence, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig,
};
use std::collections::{BTreeMap, BTreeSet};

type Edge = (usize, usize);
type Histogram = BTreeMap<usize, usize>;
const STATES: usize = 1 << 12;

struct Census {
    edges: Vec<Edge>,
    measured: Vec<Vec<i8>>,
    fibers: BTreeMap<Vec<i8>, Vec<usize>>,
}

fn census(nx: usize, ny: usize, nz: usize) -> Census {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, nz as f64],
        ..Default::default()
    });
    let mut cells = Vec::new();
    let mut vertex = vec![None; mesh.n_cells_total()];
    let mut expected = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let v = cells.len();
                let c = StructuredMesh::idx(&mesh, i, j, k);
                assert!(vertex[c].replace(v).is_none());
                cells.push(c);
                for (coord, stride) in [(i, 1), (j, nx), (k, nx * ny)] {
                    if coord > 0 {
                        expected.push((v - stride, v));
                    }
                }
            }
        }
    }
    let mut edges = Vec::new();
    let mut bits = BTreeMap::new();
    mesh.for_each_face(&mut |face| {
        if let (Some(a), Some(b)) = (vertex[face.owner], vertex[face.other]) {
            bits.insert((face.owner, face.other), 1usize << edges.len());
            edges.push((a, b));
        }
    });
    let mut actual: Vec<_> = edges.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual.len(), 12);
    assert_eq!(actual, expected);

    let mut measured = Vec::with_capacity(STATES);
    let mut fibers = BTreeMap::new();
    for mask in 0..STATES {
        let div = face_divergence(&mesh, |face| match bits.get(&(face.owner, face.other)) {
            Some(bit) if mask & bit != 0 => 1.0,
            Some(_) => -1.0,
            None => 0.0,
        });
        let mut incidence = vec![0i8; cells.len()];
        for (e, &(a, b)) in edges.iter().enumerate() {
            let sign = if mask & (1 << e) != 0 { 1 } else { -1 };
            incidence[a] += sign;
            incidence[b] -= sign;
        }
        let mut key = Vec::new();
        for (v, &c) in cells.iter().enumerate() {
            assert_eq!(div[c], f64::from(incidence[v]), "mask {mask}, vertex {v}");
            key.push(div[c] as i8);
        }
        fibers
            .entry(key.clone())
            .or_insert_with(Vec::new)
            .push(mask);
        measured.push(key);
    }
    Census {
        edges,
        measured,
        fibers,
    }
}

fn root(parent: &[usize], mut v: usize) -> usize {
    while parent[v] != v {
        v = parent[v];
    }
    v
}

#[test]
fn grid_fibers_and_forests() {
    let grid = census(3, 3, 1);
    let mut sizes = Histogram::new();
    for fiber in grid.fibers.values() {
        *sizes.entry(fiber.len()).or_default() += 1;
    }
    assert_eq!(
        sizes,
        Histogram::from([
            (1, 2398),
            (2, 506),
            (3, 144),
            (4, 24),
            (5, 24),
            (6, 4),
            (7, 2)
        ])
    );

    let mut forests = [0usize; 9];
    'subset: for mask in 0..STATES {
        let mut parent: [usize; 9] = std::array::from_fn(|i| i);
        for (e, &(a, b)) in grid.edges.iter().enumerate() {
            if mask & (1 << e) == 0 {
                continue;
            }
            let x = root(&parent, a);
            let y = root(&parent, b);
            if x == y {
                continue 'subset;
            }
            parent[x] = y;
        }
        forests[mask.count_ones() as usize] += 1;
    }
    assert_eq!(forests, [1, 12, 66, 220, 491, 760, 808, 552, 192]);
    assert_eq!(grid.fibers.len(), 3102);
    assert_eq!(forests.iter().sum::<usize>(), grid.fibers.len());
}

struct Cycle {
    mask: usize,
    forward: usize,
}

fn cube_cycles(path: &mut Vec<usize>, edges: &[Edge], cycles: &mut Vec<Cycle>) {
    let v = *path.last().unwrap();
    // Vertex bits are x, y, z. Start at the minimum vertex and keep one traversal.
    for axis in [1, 2, 4] {
        let next = v ^ axis;
        if next == path[0] && matches!(path.len(), 4 | 6) && path[1] < v {
            let mut cycle = Cycle {
                mask: 0,
                forward: 0,
            };
            for (&a, &b) in path.iter().zip(path.iter().cycle().skip(1)) {
                let e = edges
                    .iter()
                    .position(|&edge| edge == (a, b) || edge == (b, a))
                    .unwrap();
                cycle.mask |= 1 << e;
                if edges[e] == (a, b) {
                    cycle.forward |= 1 << e;
                }
            }
            cycles.push(cycle);
        } else if path.len() < 6 && next > path[0] && !path.contains(&next) {
            path.push(next);
            cube_cycles(path, edges, cycles);
            path.pop();
        }
    }
}

fn components(cube: &Census, cycles: &[Cycle]) -> (Histogram, usize) {
    let mut sizes = Histogram::new();
    let mut split = 0;
    for fiber in cube.fibers.values() {
        let mut unseen: BTreeSet<_> = fiber.iter().copied().collect();
        let mut count = 0;
        while let Some(start) = unseen.pop_first() {
            count += 1;
            let mut stack = vec![start];
            let mut size = 0;
            while let Some(state) = stack.pop() {
                size += 1;
                for cycle in cycles {
                    let on_cycle = state & cycle.mask;
                    if on_cycle == cycle.forward || on_cycle == (cycle.mask ^ cycle.forward) {
                        let reversed = state ^ cycle.mask;
                        assert_eq!(cube.measured[state], cube.measured[reversed]);
                        if unseen.remove(&reversed) {
                            stack.push(reversed);
                        }
                    }
                }
            }
            *sizes.entry(size).or_default() += 1;
        }
        if count > 1 {
            split += 1;
        }
    }
    (sizes, split)
}

#[test]
fn cube_directed_cycle_connectivity() {
    let cube = census(2, 2, 2);
    let mut cycles = Vec::new();
    for start in 0..8 {
        cube_cycles(&mut vec![start], &cube.edges, &mut cycles);
    }
    cycles.sort_by_key(|c| c.mask.count_ones());
    assert_eq!(
        cycles.iter().filter(|c| c.mask.count_ones() == 4).count(),
        6
    );
    assert_eq!(
        cycles.iter().filter(|c| c.mask.count_ones() == 6).count(),
        16
    );
    assert_eq!(
        components(&cube, &cycles[..6]),
        (
            Histogram::from([
                (1, 1894),
                (2, 468),
                (3, 144),
                (4, 102),
                (6, 32),
                (7, 24),
                (8, 6),
                (9, 2)
            ]),
            16
        )
    );
    assert_eq!(
        components(&cube, &cycles),
        (
            Histogram::from([
                (1, 1862),
                (2, 484),
                (3, 144),
                (4, 102),
                (6, 32),
                (7, 24),
                (8, 6),
                (9, 2)
            ]),
            0
        )
    );
}
