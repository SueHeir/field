use field_core::{
    operators::face_divergence, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig,
};
use std::collections::BTreeMap;

fn grid(nx: usize, ny: usize, nz: usize) -> (UniformMesh, Vec<usize>) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, nz as f64],
        ..Default::default()
    });
    let mut cells = Vec::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                cells.push(StructuredMesh::idx(&mesh, x, y, z));
            }
        }
    }
    (mesh, cells)
}

fn divergence(
    mesh: &UniformMesh,
    cells: &[usize],
    mask: usize,
    flux: fn(f64, f64) -> f64,
) -> Vec<f64> {
    let mut u = vec![None; mesh.n_cells_total()];
    for (v, &cell) in cells.iter().enumerate() {
        u[cell] = Some(((mask >> v) & 1) as f64);
    }
    face_divergence(mesh, |f| match (u[f.owner], u[f.other]) {
        (Some(owner), Some(other)) => flux(owner, other),
        _ => 0.0,
    })
}

fn distance(a: usize, b: usize) -> usize {
    (a % 4).abs_diff(b % 4) + (a / 4).abs_diff(b / 4)
}

fn enumerate_sources(sources: &mut [usize; 4], round: usize, hist: &mut [[usize; 17]; 4]) {
    for s in 0..16 {
        if sources[..round]
            .iter()
            .enumerate()
            .any(|(i, &p)| distance(p, s) < round - i)
        {
            continue;
        }
        sources[round] = s;
        let covered = (0..16)
            .filter(|&v| {
                sources[..=round]
                    .iter()
                    .enumerate()
                    .any(|(i, &p)| distance(p, v) <= round - i)
            })
            .count();
        hist[round][covered] += 1;
        if round < 3 {
            enumerate_sources(sources, round + 1, hist);
        }
    }
}

#[test]
fn burning_schedules_match_manhattan_balls() {
    let (mesh, cells) = grid(4, 4, 1);
    let mut schedules = vec![0usize];
    let mut hist = [[0usize; 17]; 4];
    for bins in &mut hist {
        let mut next = Vec::new();
        for burnt in schedules {
            let div = divergence(&mesh, &cells, burnt, |owner, other| other - owner);
            let mut spread = burnt;
            for (v, &cell) in cells.iter().enumerate() {
                if div[cell] > 0.0 {
                    spread |= 1 << v;
                }
            }
            for v in 0..16 {
                if burnt & (1 << v) == 0 {
                    let after = spread | (1 << v);
                    bins[after.count_ones() as usize] += 1;
                    next.push(after);
                }
            }
        }
        schedules = next;
    }
    let mut expected = [[0; 17]; 4];
    enumerate_sources(&mut [0; 4], 0, &mut expected);
    assert_eq!(hist, expected);
    assert_eq!(
        hist.map(|bins| bins.iter().sum::<usize>()),
        [16, 240, 2688, 14400]
    );
    assert_eq!(
        hist.map(|bins| bins.iter().rposition(|&n| n != 0).unwrap()),
        [1, 6, 15, 16]
    );
    assert_eq!(hist[3][10..], [96, 208, 880, 1824, 2872, 4672, 3848]);
}

fn permutations(order: &mut [usize; 8], start: usize, visit: &mut impl FnMut(&[usize; 8])) {
    if start == order.len() {
        visit(order);
        return;
    }
    for i in start..order.len() {
        order.swap(start, i);
        permutations(order, start + 1, visit);
        order.swap(start, i);
    }
}

#[test]
fn cube_prefix_cuts_match_edge_lengths() {
    let (mesh, cells) = grid(2, 2, 2);
    let mut cuts = [0usize; 256];
    for (mask, cut) in cuts.iter_mut().enumerate() {
        let div = divergence(&mesh, &cells, mask, |owner, other| owner - other);
        let sum: f64 = cells
            .iter()
            .enumerate()
            .filter(|(v, _)| mask & (1 << v) != 0)
            .map(|(_, &cell)| div[cell])
            .sum();
        *cut = sum as usize;
        assert_eq!(sum, *cut as f64);
    }

    // Each bit is one binary coordinate; flip only from zero to one.
    let mut edges = Vec::new();
    for v in 0..8 {
        for axis in [1, 2, 4] {
            if v & axis == 0 {
                edges.push((v, v | axis));
            }
        }
    }
    assert_eq!(edges.len(), 12);
    let mut widths = [0usize; 13];
    let mut bandwidths = [0usize; 8];
    let mut minimum = usize::MAX;
    let mut minimizers = BTreeMap::new();
    permutations(&mut [0, 1, 2, 3, 4, 5, 6, 7], 0, &mut |order| {
        let mut pos = [0usize; 8];
        let (mut prefix, mut length, mut width) = (0usize, 0, 0);
        for (i, &v) in order.iter().enumerate() {
            pos[v] = i;
            prefix |= 1 << v;
            length += cuts[prefix];
            width = width.max(cuts[prefix]);
        }
        let gaps = edges.iter().map(|&(a, b)| pos[a].abs_diff(pos[b]));
        assert_eq!(length, gaps.clone().sum::<usize>(), "order {order:?}");
        let bandwidth = gaps.max().unwrap();
        widths[width] += 1;
        bandwidths[bandwidth] += 1;
        if length < minimum {
            minimum = length;
            minimizers.clear();
        }
        if length == minimum {
            *minimizers.entry((width, bandwidth)).or_insert(0usize) += 1;
        }
    });
    assert_eq!(widths.iter().sum::<usize>(), 40320);
    assert_eq!(
        widths,
        [0, 0, 0, 0, 0, 1536, 7968, 10368, 11232, 8064, 0, 0, 1152]
    );
    assert_eq!(bandwidths, [0, 0, 0, 0, 384, 5376, 17280, 17280]);
    assert_eq!(minimum, 28);
    assert_eq!(
        minimizers,
        BTreeMap::from([((5, 4), 96), ((5, 5), 480), ((5, 6), 576), ((5, 7), 384)])
    );
}
