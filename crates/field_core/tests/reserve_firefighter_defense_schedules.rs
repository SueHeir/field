use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::BTreeMap;

type Schedules = BTreeMap<Vec<usize>, usize>;

fn adjacency([nx, ny, nz]: [usize; 3]) -> Vec<u16> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, nz as f64],
        ..Default::default()
    });
    let n = nx * ny * nz;
    assert_eq!(mesh.n_local_cells(), n);
    let coords = |v: usize| [v % nx, v / nx % ny, v / (nx * ny)];
    let mut labels = BTreeMap::new();
    for v in 0..n {
        let [i, j, k] = coords(v);
        let cell = mesh.idx(i, j, k);
        assert!(mesh.is_local_cell(cell));
        assert!(labels.insert(cell, v).is_none());
    }

    let mut edges = vec![0u16; n];
    mesh.for_each_face(&mut |face| {
        if !mesh.is_local_cell(face.other) {
            return;
        }
        let a = labels[&face.owner];
        let b = labels[&face.other];
        assert_eq!(edges[a] & (1 << b), 0, "duplicate edge {a}-{b}");
        edges[a] |= 1 << b;
        edges[b] |= 1 << a;
    });
    for (a, &neighbors) in edges.iter().enumerate() {
        for b in 0..n {
            let distance: usize = coords(a)
                .into_iter()
                .zip(coords(b))
                .map(|(x, y)| x.abs_diff(y))
                .sum();
            assert_eq!(neighbors & (1 << b) != 0, distance == 1, "edge {a}-{b}");
        }
    }
    edges
}

fn enumerate(edges: &[u16], start: usize) -> Schedules {
    fn visit(
        edges: &[u16],
        burning: u16,
        defended: u16,
        path: &mut Vec<usize>,
        out: &mut Schedules,
    ) {
        let occupied = burning | defended;
        let mut exposed = 0;
        for (v, &neighbors) in edges.iter().enumerate() {
            if burning & (1 << v) != 0 {
                exposed |= neighbors & !occupied;
            }
        }
        if exposed == 0 {
            let saved = edges.len() - burning.count_ones() as usize;
            assert!(out.insert(path.clone(), saved).is_none());
            return;
        }
        for v in 0..edges.len() {
            let choice = 1u16 << v;
            if occupied & choice == 0 {
                path.push(v);
                visit(
                    edges,
                    burning | (exposed & !choice),
                    defended | choice,
                    path,
                    out,
                );
                path.pop();
            }
        }
    }
    let mut out = Schedules::new();
    visit(edges, 1 << start, 0, &mut Vec::new(), &mut out);
    out
}

fn histogram(schedules: &Schedules) -> BTreeMap<(usize, usize), usize> {
    let mut counts = BTreeMap::new();
    for (path, &saved) in schedules {
        *counts.entry((saved, path.len())).or_default() += 1;
    }
    counts
}

#[test]
fn rectangle_from_origin() {
    let schedules = enumerate(&adjacency([3, 2, 1]), 0);
    assert_eq!(
        histogram(&schedules),
        BTreeMap::from([((2, 2), 5), ((3, 2), 3), ((3, 3), 3), ((4, 2), 1)])
    );
    // x-fast labels: (1,0,0) then (1,1,0).
    assert_eq!(schedules.get(&[1, 4][..]), Some(&4));
}

fn replay_cube(start: usize, order: &[usize], out: &mut Schedules) {
    let mut burning = [false; 8];
    burning[start] = true;
    for used in 0..=order.len() {
        let prefix = &order[..used];
        // Each bit of a cube label is one Cartesian coordinate.
        let exposed: [bool; 8] = std::array::from_fn(|v| {
            !burning[v]
                && !prefix.contains(&v)
                && (burning[v ^ 1] || burning[v ^ 2] || burning[v ^ 4])
        });
        if !exposed.contains(&true) {
            let saved = burning.iter().filter(|&&b| !b).count();
            assert_eq!(*out.entry(prefix.to_vec()).or_insert(saved), saved);
            return;
        }
        let choice = order[used];
        if burning[choice] {
            return;
        }
        for v in 0..8 {
            if v != choice && exposed[v] {
                burning[v] = true;
            }
        }
    }
    unreachable!("all initially unburned sites have been considered");
}

fn permutations(order: &mut [usize], fixed: usize, check: &mut impl FnMut(&[usize])) {
    if fixed == order.len() {
        check(order);
        return;
    }
    for i in fixed..order.len() {
        order.swap(fixed, i);
        permutations(order, fixed + 1, check);
        order.swap(fixed, i);
    }
}

#[test]
fn cube_from_every_corner() {
    let edges = adjacency([2, 2, 2]);
    for start in 0..8 {
        let schedules = enumerate(&edges, start);
        assert_eq!(
            histogram(&schedules),
            BTreeMap::from([((2, 2), 9), ((3, 3), 15)]),
            "corner {start}"
        );
        let mut order: Vec<_> = (0..8).filter(|&v| v != start).collect();
        let mut replayed = Schedules::new();
        let mut count = 0;
        permutations(&mut order, 0, &mut |p| {
            replay_cube(start, p, &mut replayed);
            count += 1;
        });
        assert_eq!(count, 5040);
        assert_eq!(schedules, replayed, "corner {start}");
    }
}
