use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::BTreeMap;

type Histogram = BTreeMap<[usize; 3], usize>;

fn adjacency(nx: usize, ny: usize, nz: usize) -> Vec<Vec<usize>> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, nz as f64],
        ..Default::default()
    });
    let mut labels = BTreeMap::new();
    let mut sites = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                assert!(labels.insert(mesh.idx(i, j, k), sites.len()).is_none());
                sites.push((i, j, k));
            }
        }
    }
    let mut graph = vec![Vec::new(); sites.len()];
    mesh.for_each_face(&mut |face| {
        let a = labels[&face.owner];
        if face.patch.is_some() {
            assert!(!labels.contains_key(&face.other));
            return;
        }
        let b = labels[&face.other];
        assert!(!graph[a].contains(&b), "duplicate edge {a}-{b}");
        graph[a].push(b);
        graph[b].push(a);
    });
    for (a, &(i, j, k)) in sites.iter().enumerate() {
        for (b, &(x, y, z)) in sites.iter().enumerate() {
            assert_eq!(
                graph[a].contains(&b),
                i.abs_diff(x) + j.abs_diff(y) + k.abs_diff(z) == 1,
                "edge {a}-{b}"
            );
        }
    }
    graph
}

// Visit senders in label order, emitting even identical masks once per matching.
fn matchings(
    graph: &[Vec<usize>],
    informed: usize,
    senders: usize,
    recipients: usize,
    emit: &mut impl FnMut(usize),
) {
    if senders == 0 {
        emit(recipients);
        return;
    }
    let sender = senders.trailing_zeros() as usize;
    let rest = senders & (senders - 1);
    matchings(graph, informed, rest, recipients, emit);
    for &target in &graph[sender] {
        let bit = 1 << target;
        if (informed | recipients) & bit == 0 {
            matchings(graph, informed, rest, recipients | bit, emit);
        }
    }
}

fn schedules(graph: &[Vec<usize>], source: usize) -> Histogram {
    fn advance(
        graph: &[Vec<usize>],
        informed: usize,
        round: usize,
        mut sizes: [usize; 3],
        counts: &mut Histogram,
    ) {
        matchings(graph, informed, informed, 0, &mut |new| {
            sizes[round] = new.count_ones() as usize;
            let next = informed | new;
            if next.count_ones() as usize == graph.len() {
                assert_eq!(round + 1, 3, "early completion");
                *counts.entry(sizes).or_default() += 1;
            } else if round < 2 {
                advance(graph, next, round + 1, sizes, counts);
            }
        });
    }
    let mut counts = Histogram::new();
    advance(graph, 1 << source, 0, [0; 3], &mut counts);
    counts
}

#[test]
fn rectangle_broadcast_histograms() {
    let graph = adjacency(3, 2, 1);
    for (source, neighbors) in graph.iter().enumerate() {
        let expected = match neighbors.len() {
            2 => BTreeMap::from([([1, 2, 2], 4), ([1, 1, 3], 2)]),
            3 => BTreeMap::from([([1, 2, 2], 16), ([1, 1, 3], 8)]),
            degree => panic!("unexpected degree {degree}"),
        };
        assert_eq!(schedules(&graph, source), expected, "source {source}");
    }
}

fn parent_choices(
    graph: &[Vec<usize>],
    times: &[usize; 8],
    child: usize,
    mut used: [usize; 4],
) -> usize {
    if child == times.len() {
        return 1;
    }
    let round = times[child];
    if round == 0 {
        return parent_choices(graph, times, child + 1, used);
    }
    let mut count = 0;
    for &parent in &graph[child] {
        let bit = 1 << parent;
        if times[parent] < round && used[round] & bit == 0 {
            used[round] |= bit;
            count += parent_choices(graph, times, child + 1, used);
            used[round] &= !bit;
        }
    }
    count
}

fn cube_by_reception_times(graph: &[Vec<usize>], source: usize) -> usize {
    let mut count = 0;
    for first in 0..8 {
        if first == source {
            continue;
        }
        for a in 0..8 {
            for b in a + 1..8 {
                if [a, b].contains(&source) || [a, b].contains(&first) {
                    continue;
                }
                let mut times = [3; 8];
                times[source] = 0;
                times[first] = 1;
                times[a] = 2;
                times[b] = 2;
                count += parent_choices(graph, &times, 0, [0; 4]);
            }
        }
    }
    count
}

#[test]
fn cube_broadcast_histograms_agree_with_reception_times() {
    let graph = adjacency(2, 2, 2);
    for source in 0..8 {
        let counts = schedules(&graph, source);
        assert_eq!(counts, BTreeMap::from([([1, 2, 4], 12)]), "source {source}");
        assert_eq!(
            counts[&[1, 2, 4]],
            cube_by_reception_times(&graph, source),
            "source {source}"
        );
    }
}
