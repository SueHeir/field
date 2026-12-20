use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::{BTreeMap, BTreeSet};

type Edge = (usize, usize);

fn spanning_trees(n: usize, edges: &[Edge]) -> usize {
    (0..1usize << edges.len())
        .filter(|mask| mask.count_ones() as usize == n - 1)
        .filter(|&mask| {
            let mut reached = 1usize;
            loop {
                let before = reached;
                for (i, &(a, b)) in edges.iter().enumerate() {
                    let endpoints = (1 << a) | (1 << b);
                    if mask & (1 << i) != 0 && reached & endpoints != 0 {
                        reached |= endpoints;
                    }
                }
                if before == reached {
                    return reached.count_ones() as usize == n;
                }
            }
        })
        .count()
}

fn tours(
    outgoing: &mut [usize],
    previous: usize,
    current: usize,
    remaining: usize,
    reversals: usize,
    histogram: &mut BTreeMap<usize, usize>,
) {
    if remaining == 0 {
        assert_eq!(current, 0);
        // The closing arc reverses the fixed opening arc exactly for 1 -> 0.
        let cyclic = reversals + usize::from(previous == 1);
        *histogram.entry(cyclic).or_default() += 1;
        return;
    }
    let mut choices = outgoing[current];
    while choices != 0 {
        let next = choices.trailing_zeros() as usize;
        let arc = 1 << next;
        choices &= !arc;
        outgoing[current] &= !arc;
        tours(
            outgoing,
            current,
            next,
            remaining - 1,
            reversals + usize::from(next == previous),
            histogram,
        );
        outgoing[current] |= arc;
    }
}

fn check(
    [nx, ny, nz]: [usize; 3],
    expected_arcs: usize,
    expected_trees: usize,
    expected_total: usize,
    expected: BTreeMap<usize, usize>,
) {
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
    let mut labels = vec![None; mesh.n_cells_total()];
    let mut coordinates = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let v = i + nx * (j + ny * k);
                assert_eq!(labels[StructuredMesh::idx(&mesh, i, j, k)].replace(v), None);
                if i > 0 {
                    coordinates.push((v - 1, v));
                }
                if j > 0 {
                    coordinates.push((v - nx, v));
                }
                if k > 0 {
                    coordinates.push((v - nx * ny, v));
                }
            }
        }
    }
    let mut links = BTreeSet::new();
    mesh.for_each_face(&mut |face| {
        if let (Some(a), Some(b)) = (labels[face.owner], labels[face.other]) {
            assert!(links.insert((a.min(b), a.max(b))), "duplicate link {a}-{b}");
        }
    });
    assert_eq!(links, coordinates.iter().copied().collect());
    let trees = spanning_trees(n, &coordinates);
    assert_eq!(trees, expected_trees);

    let mut outgoing = vec![0usize; n];
    for (a, b) in links {
        outgoing[a] |= 1 << b;
        outgoing[b] |= 1 << a;
    }
    let degrees = outgoing.iter().map(|bits| bits.count_ones() as usize);
    let arcs = degrees.clone().sum::<usize>();
    assert_eq!(arcs, expected_arcs);
    let best = trees
        * degrees
            .map(|d| (1..d).product::<usize>())
            .product::<usize>();

    assert_ne!(outgoing[0] & (1 << 1), 0);
    outgoing[0] &= !(1 << 1);
    let mut histogram = BTreeMap::new();
    tours(&mut outgoing, 0, 1, arcs - 1, 0, &mut histogram);
    assert_eq!(histogram, expected);
    let total = histogram.values().sum::<usize>();
    assert_eq!(total, expected_total);
    assert_eq!(total, best);
}

#[test]
fn ladder_cyclic_reversals() {
    check(
        [3, 2, 1],
        14,
        15,
        60,
        BTreeMap::from([(0, 2), (2, 6), (3, 36), (4, 16)]),
    );
}

#[test]
fn cube_cyclic_reversals() {
    check(
        [2, 2, 2],
        24,
        384,
        98_304,
        BTreeMap::from([
            (1, 1152),
            (3, 18_688),
            (4, 4608),
            (5, 31_872),
            (6, 37_376),
            (7, 4608),
        ]),
    );
}
