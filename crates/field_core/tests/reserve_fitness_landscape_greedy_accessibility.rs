use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

fn open_graph(nx: usize, ny: usize, nz: usize) -> (Vec<Vec<usize>>, usize) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        ..Default::default()
    });
    let mut cells = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                cells.push(mesh.idx(i, j, k));
            }
        }
    }
    let site = |id| {
        cells
            .iter()
            .position(|&cell| cell == id)
            .expect("interior cell")
    };
    let mut neighbors = vec![Vec::new(); cells.len()];
    mesh.for_each_face(&mut |face| {
        if face.patch.is_none() {
            let a = site(face.owner);
            let b = site(face.other);
            neighbors[a].push(b);
            neighbors[b].push(a);
        }
    });
    (neighbors, site(mesh.idx(0, 0, 0)))
}

fn landscapes(n: usize, mut visit: impl FnMut(&[usize])) {
    fn permute(ranks: &mut [usize], fixed: usize, visit: &mut impl FnMut(&[usize])) {
        if fixed == ranks.len() {
            visit(ranks);
            return;
        }
        for i in fixed..ranks.len() {
            ranks.swap(fixed, i);
            permute(ranks, fixed + 1, visit);
            ranks.swap(fixed, i);
        }
    }
    let mut ranks: Vec<_> = (0..n).collect();
    permute(&mut ranks, 0, &mut visit);
}

#[test]
fn strict_local_maxima_on_2x2x2() {
    let (neighbors, _) = open_graph(2, 2, 2);
    let mut counts = [0usize; 9];
    landscapes(neighbors.len(), |rank| {
        let maxima = neighbors
            .iter()
            .enumerate()
            .filter(|&(cell, adjacent)| adjacent.iter().all(|&other| rank[cell] > rank[other]))
            .count();
        counts[maxima] += 1;
    });
    assert_eq!(counts, [0, 8640, 24480, 5760, 1440, 0, 0, 0, 0]);

    let permutations: usize = (1..=8).product();
    assert_eq!(counts.iter().sum::<usize>(), permutations);
    // Each cell wins its closed neighborhood in 1/(degree + 1) of the permutations.
    let expected: usize = neighbors
        .iter()
        .map(|adjacent| permutations / (adjacent.len() + 1))
        .sum();
    let observed: usize = counts.iter().enumerate().map(|(k, count)| k * count).sum();
    assert_eq!(expected, 2 * permutations);
    assert_eq!(observed, expected);
}

#[test]
fn greedy_ascent_from_corner_on_3x3x1() {
    let (neighbors, start) = open_graph(3, 3, 1);
    let mut successes = [0usize; 9];
    let mut total = 0;
    landscapes(neighbors.len(), |rank| {
        total += 1;
        let mut cell = start;
        let mut moves = 0;
        loop {
            let &best = neighbors[cell]
                .iter()
                .max_by_key(|&&other| rank[other])
                .expect("face neighbor");
            if rank[best] <= rank[cell] {
                break;
            }
            cell = best;
            moves += 1;
        }
        if rank[cell] == rank.len() - 1 {
            successes[moves] += 1;
        }
    });
    let fixed_max: usize = (1..=8).product();
    assert_eq!(total, 9 * fixed_max);
    assert_eq!(successes[0], fixed_max);
    assert_eq!(successes[1], 2 * fixed_max);
    assert_eq!(successes.iter().sum::<usize>(), 194192);
    assert_eq!(successes, [40320, 80640, 53760, 16128, 3200, 128, 16, 0, 0]);
}
