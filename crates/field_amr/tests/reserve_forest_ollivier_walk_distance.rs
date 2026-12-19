use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;
use std::collections::VecDeque;

type Graph = [Vec<usize>; 9];

fn check_edges(expected: [i32; 4], cost: impl Fn(&Graph, usize, usize) -> i32) {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 1)],
    });
    let mut groups = [vec![], vec![], vec![]];
    for cell in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let group = match mesh.cell_centroid(cell)[0] {
            0.5 => 0,
            1.25 => 1,
            1.75 => 2,
            x => panic!("unexpected centroid x={x}"),
        };
        groups[group].push(cell);
    }
    assert_eq!(groups.each_ref().map(Vec::len), [1, 4, 4]);
    let mut index = vec![usize::MAX; mesh.n_cells_total()];
    for (i, cell) in groups.into_iter().flatten().enumerate() {
        index[cell] = i;
    }

    let mut graph: Graph = Default::default();
    let mut edges = [vec![], vec![], vec![], vec![]];
    mesh.for_each_face(&mut |face| {
        if !mesh.is_local_cell(face.owner) || !mesh.is_local_cell(face.other) {
            return;
        }
        let (a, b) = (index[face.owner], index[face.other]);
        let (u, v) = (a.min(b), a.max(b));
        assert_ne!(u, v);
        assert!(!graph[u].contains(&v), "duplicate edge {u}-{v}");
        graph[u].push(v);
        graph[v].push(u);
        let class = match (u, v) {
            (0, 1..=4) => 0,
            (1..=4, 1..=4) => 1,
            (1..=4, 5..=8) => 2,
            (5..=8, 5..=8) => 3,
            _ => panic!("unexpected edge {u}-{v}"),
        };
        edges[class].push((u, v));
    });
    assert_eq!(edges.each_ref().map(Vec::len), [4, 4, 4, 4]);
    for ((class, pairs), want) in ["CA", "AA", "AB", "BB"]
        .into_iter()
        .zip(edges)
        .zip(expected)
    {
        for (u, v) in pairs {
            assert_eq!(cost(&graph, u, v), want, "{class} edge {u}-{v}");
        }
    }
}

fn distances(graph: &Graph, start: usize) -> [i32; 9] {
    let mut hops = [-1; 9];
    hops[start] = 0;
    let mut queue = VecDeque::from([start]);
    while let Some(u) = queue.pop_front() {
        for &v in &graph[u] {
            if hops[v] == -1 {
                hops[v] = hops[u] + 1;
                queue.push_back(v);
            }
        }
    }
    assert!(!hops.contains(&-1));
    hops
}

#[test]
fn neighbor_walk_w1_in_twelfths() {
    check_edges([6, 9, 12, 12], |graph, u, v| {
        let copies = |vertex: usize| {
            let neighbors = &graph[vertex];
            assert_eq!(12 % neighbors.len(), 0);
            std::array::from_fn::<_, 12, _>(|i| neighbors[i % neighbors.len()])
        };
        let source = copies(u);
        let target = copies(v);
        let hops: [_; 9] = std::array::from_fn(|i| distances(graph, i));
        // A mask matches the first popcount(mask) source copies to the marked target copies.
        let mut best = vec![i32::MAX; 1 << 12];
        best[0] = 0;
        for mask in 1..best.len() {
            let from = source[mask.count_ones() as usize - 1];
            for (j, &to) in target.iter().enumerate() {
                let bit = 1 << j;
                if mask & bit != 0 {
                    best[mask] = best[mask].min(best[mask ^ bit] + hops[from][to]);
                }
            }
        }
        best[(1 << 12) - 1]
    });
}

fn maximize(graph: &Graph, delta: &[i32; 9], potential: &mut [i32; 9], i: usize) -> i32 {
    if i == graph.len() {
        return delta.iter().zip(potential.iter()).map(|(m, p)| m * p).sum();
    }
    let earlier = graph[i].iter().copied().filter(|&j| j < i);
    let low = earlier.clone().map(|j| potential[j] - 1).max().unwrap();
    let high = earlier.map(|j| potential[j] + 1).min().unwrap();
    (low..=high)
        .map(|p| {
            potential[i] = p;
            maximize(graph, delta, potential, i + 1)
        })
        .max()
        .unwrap()
}

#[test]
fn half_lazy_walk_w1_in_twenty_fourths() {
    check_edges([18, 15, 20, 16], |graph, u, v| {
        let mut delta = [0; 9];
        for (vertex, mass) in [(u, 12), (v, -12)] {
            delta[vertex] += mass;
            let degree = graph[vertex].len() as i32;
            assert_eq!(mass % degree, 0);
            for &neighbor in &graph[vertex] {
                delta[neighbor] += mass / degree;
            }
        }
        maximize(graph, &delta, &mut [0; 9], 1)
    });
}
