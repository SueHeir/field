use field_core::{CartesianMesh, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

const SITES: usize = 12;
const FULL: usize = (1 << SITES) - 1;
type Graph = [usize; SITES];

fn fixture(nx: usize, ny: usize, nz: usize) -> (UniformMesh, [usize; SITES]) {
    assert_eq!(nx * ny * nz, SITES);
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        ..Default::default()
    });
    let cells = std::array::from_fn(|s| mesh.idx(s % nx, s / nx % ny, s / (nx * ny)));
    (mesh, cells)
}

fn site(cells: &[usize; SITES], cell: usize) -> usize {
    cells.iter().position(|&c| c == cell).expect("owned cell")
}

fn crosses(graph: &Graph, allowed: usize, start: usize, end: usize) -> bool {
    let mut seen = allowed & start;
    let mut pending = seen;
    while pending != 0 {
        let s = pending.trailing_zeros() as usize;
        pending &= pending - 1;
        let new = graph[s] & allowed & !seen;
        pending |= new;
        seen |= new;
    }
    seen & end != 0
}

#[test]
fn occupied_face_and_vacant_matching_crossings_are_exclusive_and_exhaustive() {
    let (mesh, cells) = fixture(4, 3, 1);
    let mut faces = [0; SITES];
    mesh.for_each_face(&mut |face| {
        if face.patch.is_none() {
            let a = site(&cells, face.owner);
            let b = site(&cells, face.other);
            faces[a] |= 1 << b;
            faces[b] |= 1 << a;
        }
    });

    let mut matching = [0; SITES];
    for (a, neighbors) in matching.iter_mut().enumerate() {
        for b in 0..SITES {
            let dx = (a % 4).abs_diff(b % 4);
            let dy = (a / 4).abs_diff(b / 4);
            if dx.max(dy) == 1 {
                *neighbors |= 1 << b;
            }
        }
    }

    let mut counts = [0; SITES + 1];
    for occupied in 0..=FULL {
        let horizontal = crosses(&faces, occupied, 0x111, 0x888);
        let vertical = crosses(&matching, FULL ^ occupied, 0x00f, 0xf00);
        assert_ne!(horizontal, vertical, "occupied={occupied:012b}");
        counts[occupied.count_ones() as usize] += usize::from(horizontal);
    }
    assert_eq!(counts, [0, 0, 0, 0, 3, 32, 134, 282, 317, 194, 66, 12, 1]);
}

fn simple_paths(graph: &Graph, s: usize, visited: usize, paths: &mut Vec<usize>) {
    let path = visited | (1 << s);
    if s % 3 == 2 {
        paths.push(path);
        return;
    }
    for next in 0..SITES {
        if graph[s] & !path & (1 << next) != 0 {
            simple_paths(graph, next, path, paths);
        }
    }
}

fn manhattan_crossing(occupied: usize) -> bool {
    let mut stack: Vec<_> = (0..SITES)
        .step_by(3)
        .filter(|&s| occupied & (1 << s) != 0)
        .collect();
    let mut unseen = occupied;
    while let Some(a) = stack.pop() {
        if a % 3 == 2 {
            return true;
        }
        unseen &= !(1 << a);
        for b in 0..SITES {
            let distance =
                (a % 3).abs_diff(b % 3) + (a / 3 % 2).abs_diff(b / 3 % 2) + (a / 6).abs_diff(b / 6);
            if distance == 1 && unseen & (1 << b) != 0 {
                unseen &= !(1 << b);
                stack.push(b);
            }
        }
    }
    false
}

#[test]
fn disjoint_axis_paths_equal_minimum_site_deletions() {
    let (mesh, cells) = fixture(3, 2, 2);
    let mut graph = [0; SITES];
    for (s, &cell) in cells.iter().enumerate() {
        for axis in 0..3 {
            for hi in [false, true] {
                for &other in mesh.axis_neighbors(cell, axis, hi) {
                    if mesh.is_local_cell(other) {
                        graph[s] |= 1 << site(&cells, other);
                    }
                }
            }
        }
    }
    let mut paths = Vec::new();
    for start in (0..SITES).step_by(3) {
        simple_paths(&graph, start, 0, &mut paths);
    }
    paths.sort_unstable();
    paths.dedup();

    let crossing: Vec<_> = (0..=FULL).map(manhattan_crossing).collect();
    let mut packing = vec![0; FULL + 1];
    let mut histogram = [0; 5];
    for occupied in 0..=FULL {
        for &path in &paths {
            if occupied & path == path {
                packing[occupied] = packing[occupied].max(1 + packing[occupied ^ path]);
            }
        }
        let mut cut = occupied.count_ones() as usize;
        let mut deleted = occupied;
        loop {
            if !crossing[occupied ^ deleted] {
                cut = cut.min(deleted.count_ones() as usize);
            }
            if deleted == 0 {
                break;
            }
            deleted = (deleted - 1) & occupied;
        }
        assert_eq!(packing[occupied], cut, "occupied={occupied:012b}");
        histogram[cut] += 1;
    }
    assert_eq!(histogram, [2031, 1624, 404, 36, 1]);
}
