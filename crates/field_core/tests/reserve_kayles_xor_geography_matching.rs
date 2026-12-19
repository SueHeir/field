use field_core::{CartesianMesh, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

const N: usize = 12;
const STATES: usize = 1 << N;
type Graph = [usize; N];

fn fixture(nx: usize, ny: usize, nz: usize) -> (UniformMesh, [usize; N]) {
    assert_eq!(nx * ny * nz, N);
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        ..Default::default()
    });
    let cells = std::array::from_fn(|v| mesh.idx(v % nx, v / nx % ny, v / (nx * ny)));
    (mesh, cells)
}

fn label(cells: &[usize; N], cell: usize) -> usize {
    cells.iter().position(|&c| c == cell).expect("owned cell")
}

fn vertices(mask: usize) -> impl Iterator<Item = usize> {
    (0..N).filter(move |&v| mask & (1 << v) != 0)
}

fn coordinate_graph(nx: usize, ny: usize) -> Graph {
    let xyz = |v: usize| [v % nx, v / nx % ny, v / (nx * ny)];
    std::array::from_fn(|v| {
        let mut neighbors = 0;
        for w in 0..N {
            let distance: usize = xyz(v)
                .into_iter()
                .zip(xyz(w))
                .map(|(a, b)| a.abs_diff(b))
                .sum();
            if distance == 1 {
                neighbors |= 1 << w;
            }
        }
        neighbors
    })
}

fn component_xor(mut remaining: usize, grid: &Graph, values: &[usize]) -> usize {
    let mut result = 0;
    while remaining != 0 {
        let mut frontier = 1 << remaining.trailing_zeros();
        let mut component = 0;
        while frontier != 0 {
            component |= frontier;
            remaining &= !frontier;
            frontier = vertices(frontier).fold(0, |next, v| next | grid[v]) & remaining;
        }
        result ^= values[component];
    }
    result
}

#[test]
fn face_kayles_matches_coordinate_component_xor() {
    let (mesh, cells) = fixture(4, 3, 1);
    let mut faces = [0; N];
    mesh.for_each_face(&mut |face| {
        if face.patch.is_none() {
            let a = label(&cells, face.owner);
            let b = label(&cells, face.other);
            faces[a] |= 1 << b;
            faces[b] |= 1 << a;
        }
    });

    let grid = coordinate_graph(4, 3);
    let mut grundy = vec![0usize; STATES];
    let mut coordinate_values = vec![0; STATES];
    let mut histogram = [0; 6];
    for s in 0..STATES {
        let mut reachable = 0usize;
        for v in vertices(s) {
            let child = s & !(faces[v] | (1 << v));
            reachable |= 1 << grundy[child];
        }
        let g = reachable.trailing_ones() as usize;
        grundy[s] = g;

        let options: Vec<_> = vertices(s)
            .map(|v| coordinate_values[s & !(1 << v) & !grid[v]])
            .collect();
        coordinate_values[s] = (0..=N).find(|n| !options.contains(n)).unwrap();
        assert_eq!(g, component_xor(s, &grid, &coordinate_values), "S={s:#05x}");
        assert!(g < histogram.len(), "S={s:#05x}, g={g}");
        histogram[g] += 1;
    }
    assert_eq!(histogram, [1202, 1236, 856, 638, 76, 88]);
}

fn winning(s: usize, v: usize, graph: &Graph, memo: &mut [[Option<bool>; N]]) -> bool {
    if let Some(win) = memo[s][v] {
        return win;
    }
    let rest = s & !(1 << v);
    let win = vertices(rest & graph[v]).any(|w| !winning(rest, w, graph, memo));
    memo[s][v] = Some(win);
    win
}

fn augment(
    v: usize,
    s: usize,
    grid: &Graph,
    seen: &mut usize,
    mate: &mut [Option<usize>; N],
) -> bool {
    for w in vertices(grid[v] & s) {
        if *seen & (1 << w) != 0 {
            continue;
        }
        *seen |= 1 << w;
        if let Some(previous) = mate[w] {
            if !augment(previous, s, grid, seen, mate) {
                continue;
            }
        }
        mate[w] = Some(v);
        return true;
    }
    false
}

fn matching_size(s: usize, grid: &Graph) -> usize {
    let mut mate = [None; N];
    let mut size = 0;
    for v in vertices(s) {
        let parity = (v % 3 + v / 3 % 2 + v / 6) % 2;
        if parity == 0 && augment(v, s, grid, &mut 0, &mut mate) {
            size += 1;
        }
    }
    size
}

#[test]
fn axis_geography_matches_coordinate_matching_drop() {
    let (mesh, cells) = fixture(3, 2, 2);
    let mut graph = [0; N];
    for (v, &cell) in cells.iter().enumerate() {
        for axis in 0..3 {
            for hi in [false, true] {
                for &other in mesh.axis_neighbors(cell, axis, hi) {
                    if mesh.is_local_cell(other) {
                        graph[v] |= 1 << label(&cells, other);
                    }
                }
            }
        }
    }

    let grid = coordinate_graph(3, 2);
    let sizes: Vec<_> = (0..STATES).map(|s| matching_size(s, &grid)).collect();
    let mut memo = vec![[None; N]; STATES];
    let mut wins = [0; N + 1];
    for s in 0..STATES {
        for v in vertices(s) {
            let win = winning(s, v, &graph, &mut memo);
            assert_eq!(win, sizes[s] > sizes[s & !(1 << v)], "S={s:#05x}, v={v}");
            wins[s.count_ones() as usize] += usize::from(win);
        }
    }
    assert_eq!(
        wins,
        [0, 0, 40, 256, 976, 1972, 3228, 2652, 2580, 840, 480, 60, 12]
    );
}
