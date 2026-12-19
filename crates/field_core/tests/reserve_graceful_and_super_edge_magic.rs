use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::BTreeSet;

fn owned_edges() -> [(usize, usize); 7] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 3,
        ny: 2,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0, 2.0, 1.0],
        ..Default::default()
    });
    let cells = (0..6)
        .map(|v| StructuredMesh::idx(&mesh, v % 3, v / 3, 0))
        .collect::<Vec<_>>();
    let vertex = |cell| cells.iter().position(|&id| id == cell);
    let mut edges = BTreeSet::new();
    mesh.for_each_face(&mut |face| {
        if let (Some(a), Some(b)) = (vertex(face.owner), vertex(face.other)) {
            edges.insert((a.min(b), a.max(b)));
        }
    });
    let edges = Vec::from_iter(edges);
    assert_eq!(
        edges,
        [(0, 1), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (4, 5)]
    );
    edges.try_into().unwrap()
}

fn assign(pool: &mut [i32], depth: usize, visit: &mut impl FnMut(&[i32])) {
    if depth == 6 {
        visit(&pool[..6]);
        return;
    }
    for i in depth..pool.len() {
        pool.swap(depth, i);
        assign(pool, depth + 1, visit);
        pool.swap(depth, i);
    }
}

#[test]
fn graceful_and_alpha_assignments() {
    let edges = owned_edges();
    let (mut total, mut graceful, mut alpha) = (0, 0, 0);
    assign(&mut [0, 1, 2, 3, 4, 5, 6, 7], 0, &mut |v| {
        total += 1;
        let mut differences = edges.map(|(a, b)| (v[a] - v[b]).abs());
        differences.sort_unstable();
        if differences != [1, 2, 3, 4, 5, 6, 7] {
            return;
        }
        graceful += 1;
        // With three columns, row-major index parity is checkerboard parity.
        let even = [v[0], v[2], v[4]];
        let odd = [v[1], v[3], v[5]];
        if even.iter().max() < odd.iter().min() || odd.iter().max() < even.iter().min() {
            alpha += 1;
        }
    });
    assert_eq!(total, 20_160);
    assert_eq!(graceful, 128);
    assert_eq!(alpha, 48);
}

#[test]
fn super_edge_magic_assignments() {
    let edges = owned_edges();
    let (mut total, mut magic) = (0, 0);
    assign(&mut [1, 2, 3, 4, 5, 6], 0, &mut |v| {
        total += 1;
        let sums = edges.map(|(a, b)| v[a] + v[b]);
        // The smallest endpoint sum must pair with the largest edge label.
        let k = sums.iter().min().unwrap() + 13;
        let mut labels = sums.map(|sum| k - sum);
        labels.sort_unstable();
        if labels != [7, 8, 9, 10, 11, 12, 13] {
            return;
        }
        assert_eq!(k, 17);
        let mut all = v.to_vec();
        all.extend(labels);
        all.sort_unstable();
        assert!(all.into_iter().eq(1..=13));
        magic += 1;
    });
    assert_eq!(total, 720);
    assert_eq!(magic, 12);
}
