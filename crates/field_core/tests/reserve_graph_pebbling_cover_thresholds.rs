use field_core::operators::face_divergence;
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::BTreeMap;

struct Move<const N: usize> {
    source: usize,
    delta: [i32; N],
}

fn moves<const N: usize>(
    nx: usize,
    ny: usize,
    sites: [(usize, usize); N],
    omit: Option<(usize, usize)>,
    expected_edges: &[(usize, usize)],
) -> Vec<Move<N>> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, 1.0],
        ..Default::default()
    });
    let cells = sites.map(|(x, y)| StructuredMesh::idx(&mesh, x, y, 0));
    let mut vertex = vec![None; mesh.n_cells_total()];
    for (i, c) in cells.into_iter().enumerate() {
        assert!(mesh.is_local_cell(c));
        assert_eq!(mesh.cell_volume(c), 1.0);
        vertex[c] = Some(i);
    }
    let mut edges = Vec::new();
    mesh.for_each_face(&mut |f| {
        if let (Some(a), Some(b)) = (vertex[f.owner], vertex[f.other]) {
            edges.push((a.min(b), a.max(b)));
        }
    });
    if let Some(rung) = omit {
        let index = edges.iter().position(|&e| e == rung).expect("missing rung");
        edges.swap_remove(index);
    }
    edges.sort_unstable();
    assert_eq!(edges, expected_edges);

    let mut result = Vec::new();
    for (a, b) in edges {
        for (source, dest) in [(a, b), (b, a)] {
            let src = cells[source];
            let dst = cells[dest];
            let mut response = face_divergence(&mesh, |f| match (f.owner, f.other) {
                pair if pair == (src, dst) => -1.0,
                pair if pair == (dst, src) => 1.0,
                _ => 0.0,
            });
            response[src] -= 1.0;
            let mut expected = vec![0.0; mesh.n_cells_total()];
            expected[src] = -2.0;
            expected[dst] = 1.0;
            assert_eq!(response, expected, "{source} -> {dest}, including ghosts");
            result.push(Move {
                source,
                delta: cells.map(|c| response[c] as i32),
            });
        }
    }
    result
}

fn reachable<const N: usize>(
    state: [i32; N],
    moves: &[Move<N>],
    goal: fn(&[i32; N]) -> bool,
    memo: &mut BTreeMap<[i32; N], bool>,
) -> bool {
    if let Some(&answer) = memo.get(&state) {
        return answer;
    }
    let answer = goal(&state)
        || moves.iter().any(|m| {
            if state[m.source] < 2 {
                return false;
            }
            let next = std::array::from_fn(|i| state[i] + m.delta[i]);
            assert_eq!(next.iter().sum::<i32>(), state.iter().sum::<i32>() - 1);
            reachable(next, moves, goal, memo)
        });
    memo.insert(state, answer);
    answer
}

fn distributions<const N: usize>(
    mut state: [i32; N],
    i: usize,
    left: i32,
    visit: &mut impl FnMut([i32; N]),
) {
    if i == N - 1 {
        state[i] = left;
        visit(state);
        return;
    }
    for n in 0..=left {
        state[i] = n;
        distributions(state, i + 1, left - n, visit);
    }
}

fn census<const N: usize>(
    total: i32,
    moves: &[Move<N>],
    goal: fn(&[i32; N]) -> bool,
) -> (usize, Vec<[i32; N]>) {
    let mut memo = BTreeMap::new();
    let mut count = 0;
    let mut failures = Vec::new();
    distributions([0; N], 0, total, &mut |state| {
        count += 1;
        if !reachable(state, moves, goal, &mut memo) {
            failures.push(state);
        }
    });
    (count, failures)
}

#[test]
fn six_cycle_reaches_vertex_zero_at_eight() {
    let cycle = moves(
        3,
        2,
        [(0, 0), (0, 1), (1, 1), (2, 1), (2, 0), (1, 0)],
        Some((2, 5)),
        &[(0, 1), (0, 5), (1, 2), (2, 3), (3, 4), (4, 5)],
    );
    let hit = |s: &[i32; 6]| s[0] > 0;
    assert_eq!(census(8, &cycle, hit), (1287, vec![]));
    assert_eq!(
        census(7, &cycle, hit),
        (792, vec![[0, 0, 0, 7, 0, 0], [0, 0, 1, 5, 1, 0]])
    );
}

#[test]
fn four_site_path_requires_fifteen_for_cover() {
    let path = moves(
        4,
        1,
        [(0, 0), (1, 0), (2, 0), (3, 0)],
        None,
        &[(0, 1), (1, 2), (2, 3)],
    );
    let cover = |s: &[i32; 4]| s.iter().all(|&n| n >= 1);
    for endpoint in [0, 3] {
        let potential = |s: &[i32; 4]| {
            s.iter()
                .enumerate()
                .map(|(i, n)| *n * (1_i32 << i.abs_diff(endpoint)))
                .sum::<i32>()
        };
        let mut stack = [0; 4];
        stack[endpoint] = 14;
        assert_eq!(potential(&stack), 14);
        assert_eq!(potential(&[1; 4]), 15);
        // Linearity makes the change independent of the starting occupancy.
        for m in &path {
            assert!(potential(&m.delta) <= 0);
        }
    }
    assert_eq!(census(15, &path, cover), (816, vec![]));
    assert_eq!(
        census(14, &path, cover),
        (680, vec![[0, 0, 0, 14], [14, 0, 0, 0]])
    );
}
