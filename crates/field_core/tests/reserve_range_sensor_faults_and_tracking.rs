use field_core::{CartesianMesh, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::{BTreeMap, VecDeque};

type Point = [usize; 3];

fn fixture(nx: usize, ny: usize, nz: usize) -> (Vec<Point>, Vec<Vec<usize>>) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        ..Default::default()
    });
    let mut points = Vec::new();
    let mut cells = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let cell = mesh.idx(x, y, z);
                assert!(mesh.is_local_cell(cell) && !cells.contains(&cell));
                points.push([x, y, z]);
                cells.push(cell);
            }
        }
    }

    let mut hops = Vec::new();
    for &source in &cells {
        let mut distance = vec![usize::MAX; mesh.n_cells_total()];
        distance[source] = 0;
        let mut queue = VecDeque::from([source]);
        while let Some(cell) = queue.pop_front() {
            for axis in 0..3 {
                for hi in [false, true] {
                    for &next in mesh.axis_neighbors(cell, axis, hi) {
                        if mesh.is_local_cell(next) && distance[next] == usize::MAX {
                            distance[next] = distance[cell] + 1;
                            queue.push_back(next);
                        }
                    }
                }
            }
        }
        assert!(cells.iter().all(|&c| distance[c] != usize::MAX));
        hops.push(cells.iter().map(|&c| distance[c]).collect());
    }
    (points, hops)
}

fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |a| (a + 1..n).map(move |b| (a, b)))
}

#[test]
fn minimum_fault_tolerant_sensor_sets() {
    let (points, hops) = fixture(3, 3, 2);
    let n = points.len();
    let separators: Vec<usize> = pairs(n)
        .map(|(a, b)| {
            (0..n)
                .filter(|&s| hops[s][a] != hops[s][b])
                .fold(0, |mask, s| mask | (1 << s))
        })
        .collect();

    for (t, expected) in [(1, (3, 64)), (2, (4, 16)), (3, (7, 608))] {
        let optimum = (0..=n).find_map(|size| {
            let mut count = 0;
            for set in (0usize..1 << n).filter(|mask| mask.count_ones() as usize == size) {
                if !separators
                    .iter()
                    .all(|&mask| (set & mask).count_ones() as usize >= t)
                {
                    continue;
                }
                let signatures: Vec<Vec<usize>> = points
                    .iter()
                    .map(|target| {
                        points
                            .iter()
                            .enumerate()
                            .filter(|(s, _)| set & (1 << s) != 0)
                            .map(|(_, sensor)| (0..3).map(|i| target[i].abs_diff(sensor[i])).sum())
                            .collect()
                    })
                    .collect();
                for (a, b) in pairs(n) {
                    let differences = signatures[a]
                        .iter()
                        .zip(&signatures[b])
                        .filter(|(x, y)| x != y)
                        .count();
                    assert!(differences >= t, "t={t}, set={set:b}, targets={a},{b}");
                }
                count += 1;
            }
            (count > 0).then_some((size, count))
        });
        assert_eq!(optimum, Some(expected), "t={t}");
    }
}

#[test]
fn simultaneous_two_probe_tracking_fixed_point() {
    let (_, hops) = fixture(3, 2, 2);
    let n = hops.len();
    let partitions: Vec<Vec<usize>> = pairs(n)
        .map(|(a, b)| {
            let mut classes = BTreeMap::new();
            for target in 0..n {
                *classes
                    .entry((hops[a][target], hops[b][target]))
                    .or_insert(0usize) |= 1 << target;
            }
            classes.into_values().collect()
        })
        .collect();

    let mut successors = vec![0usize; 1 << n];
    for (class, next) in successors.iter_mut().enumerate() {
        for (cell, row) in hops.iter().enumerate() {
            if class & (1 << cell) != 0 {
                for (dest, &distance) in row.iter().enumerate() {
                    if distance <= 1 {
                        *next |= 1 << dest;
                    }
                }
            }
        }
    }

    let mut winning = vec![false; 1 << n];
    let mut rounds = Vec::new();
    loop {
        let newly: Vec<_> = (1..winning.len())
            .filter(|&belief| {
                !winning[belief]
                    && partitions.iter().any(|classes| {
                        classes.iter().all(|&response| {
                            let class = response & belief;
                            class == 0 || class.is_power_of_two() || winning[successors[class]]
                        })
                    })
            })
            .collect();
        rounds.push(newly.len());
        if newly.is_empty() {
            break;
        }
        for belief in newly {
            winning[belief] = true;
        }
    }
    assert_eq!(rounds, [3116, 132, 0]);
    assert_eq!(winning[1..].iter().filter(|&&win| !win).count(), 847);
}
