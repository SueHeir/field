use field_core::{Bounds3, PartitionDirectory, PartitionExtent};
use std::collections::BTreeSet;

type Point = [i32; 3];
const D: Point = [4, 3, 2];

fn bounds(lo: Point, hi: Point) -> Bounds3 {
    Bounds3::new(lo.map(f64::from), hi.map(f64::from))
}

fn voxels(lo: Point, hi: Point) -> impl Iterator<Item = Point> {
    (lo[0]..hi[0])
        .flat_map(move |x| (lo[1]..hi[1]).flat_map(move |y| (lo[2]..hi[2]).map(move |z| [x, y, z])))
}

fn boxes() -> impl Iterator<Item = (Point, Point)> {
    voxels([0; 3], D).flat_map(|lo| voxels(lo, D).map(move |last| (lo, last.map(|n| n + 1))))
}

fn label([x, y, z]: Point) -> i32 {
    (x + 2 * y + 3 * z) % 5
}

fn directory() -> PartitionDirectory {
    let extents = voxels([0; 3], D)
        .map(|p| PartitionExtent {
            role_rank: label(p),
            bounds: bounds(p, p.map(|n| n + 1)),
        })
        .collect();
    PartitionDirectory::new(5, bounds([0; 3], D), extents)
}

fn inclusion_exclusion(rank: i32) -> i32 {
    let cells: Vec<_> = voxels([0; 3], D).filter(|&p| label(p) == rank).collect();
    let mut total = 0;
    for subset in 1usize..(1 << cells.len()) {
        let mut min = D;
        let mut max = [0; 3];
        for (i, p) in cells.iter().enumerate() {
            if subset & (1 << i) != 0 {
                for axis in 0..3 {
                    min[axis] = min[axis].min(p[axis]);
                    max[axis] = max[axis].max(p[axis]);
                }
            }
        }
        let count: i32 = (0..3).map(|a| (min[a] + 1) * (D[a] - max[a])).product();
        total += if subset.count_ones() % 2 == 1 {
            count
        } else {
            -count
        };
    }
    total
}

#[test]
fn fragmented_overlaps_match_voxel_sets_and_inclusion_exclusion() {
    let directory = directory();
    let mut fanout = [0; 5];
    let mut incidence = [0; 5];
    for (lo, hi) in boxes() {
        let ranks = directory.overlapping_ranks(bounds(lo, hi));
        let expected: BTreeSet<_> = voxels(lo, hi).map(label).collect();
        assert_eq!(
            ranks,
            expected.into_iter().collect::<Vec<_>>(),
            "{lo:?}..{hi:?}"
        );
        fanout[ranks.len() - 1] += 1;
        for rank in ranks {
            incidence[rank as usize] += 1;
        }
    }
    assert_eq!(fanout.iter().sum::<i32>(), 180);
    assert_eq!(fanout, [24, 46, 28, 31, 51]);
    assert_eq!(incidence, [127, 109, 117, 117, 109]);
    assert_eq!(
        incidence,
        std::array::from_fn(|r| inclusion_exclusion(r as i32))
    );
}

fn prefix_dp(edges: &[usize]) -> (usize, usize) {
    let mut best = [usize::MAX; 32];
    let mut ways = [0; 32];
    best[0] = 0;
    ways[0] = 1;
    for prefix in 1usize..32 {
        let cut = edges
            .iter()
            .filter(|&&e| e & prefix != 0 && e & !prefix != 0)
            .count();
        for rank in 0..5 {
            let bit = 1 << rank;
            if prefix & bit == 0 {
                continue;
            }
            let prev = prefix ^ bit;
            let cost = best[prev] + cut;
            if cost < best[prefix] {
                best[prefix] = cost;
                ways[prefix] = ways[prev];
            } else if cost == best[prefix] {
                ways[prefix] += ways[prev];
            }
        }
    }
    (best[31], ways[31])
}

fn layout_cost(positions: &[usize; 5]) -> usize {
    boxes()
        .map(|(lo, hi)| {
            let mut left = 5;
            let mut right = 0;
            for p in voxels(lo, hi) {
                let pos = positions[label(p) as usize];
                left = left.min(pos);
                right = right.max(pos);
            }
            right - left
        })
        .sum()
}

fn enumerate(positions: &mut [usize; 5], rank: usize, costs: &mut Vec<usize>) {
    if rank == positions.len() {
        costs.push(layout_cost(positions));
        return;
    }
    for i in rank..positions.len() {
        positions.swap(rank, i);
        enumerate(positions, rank + 1, costs);
        positions.swap(rank, i);
    }
}

#[test]
fn prefix_cuts_match_exhaustive_voxel_layouts() {
    let directory = directory();
    let edges: Vec<_> = boxes()
        .map(|(lo, hi)| {
            directory
                .overlapping_ranks(bounds(lo, hi))
                .into_iter()
                .fold(0usize, |mask, rank| mask | (1 << rank))
        })
        .collect();
    assert_eq!(edges.len(), 180);
    let mut costs = Vec::new();
    enumerate(&mut [0, 1, 2, 3, 4], 0, &mut costs);
    assert_eq!(costs.len(), 120);
    let minimum = *costs.iter().min().unwrap();
    let exhaustive = (
        minimum,
        costs.iter().filter(|&&cost| cost == minimum).count(),
    );
    assert_eq!(exhaustive, (472, 2));
    assert_eq!(prefix_dp(&edges), exhaustive);
}
