use field_core::{CartesianMesh, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::{BTreeMap, VecDeque};

fn distances(mesh: &UniformMesh, cells: &[usize], start: usize) -> Vec<usize> {
    let mut d = vec![usize::MAX; cells.len()];
    d[start] = 0;
    let mut queue = VecDeque::from([start]);
    while let Some(x) = queue.pop_front() {
        for axis in 0..3 {
            for hi in [false, true] {
                for &cell in mesh.axis_neighbors(cells[x], axis, hi) {
                    if mesh.is_local_cell(cell) {
                        let y = cells.iter().position(|&c| c == cell).unwrap();
                        if d[y] == usize::MAX {
                            d[y] = d[x] + 1;
                            queue.push_back(y);
                        }
                    }
                }
            }
        }
    }
    assert!(!d.contains(&usize::MAX));
    d
}

fn members(mut mask: usize) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let site = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(site)
    })
}

fn hull(mut sites: usize, d: &[Vec<usize>]) -> usize {
    loop {
        let mut next = sites;
        for x in members(sites) {
            for y in members(sites) {
                for z in 0..d.len() {
                    if d[x][z] + d[z][y] == d[x][y] {
                        next |= 1 << z;
                    }
                }
            }
        }
        if next == sites {
            return sites;
        }
        sites = next;
    }
}

fn bounding_box(subset: usize, coords: &[[usize; 3]]) -> usize {
    let mut lo = [usize::MAX; 3];
    let mut hi = [0; 3];
    for i in members(subset) {
        for axis in 0..3 {
            lo[axis] = lo[axis].min(coords[i][axis]);
            hi[axis] = hi[axis].max(coords[i][axis]);
        }
    }
    let mut mask = 0;
    for (i, point) in coords.iter().enumerate() {
        if (0..3).all(|a| (lo[a]..=hi[a]).contains(&point[a])) {
            mask |= 1 << i;
        }
    }
    mask
}

fn restricted_growth(
    site: usize,
    used: usize,
    blocks: &mut [usize],
    hulls: &[usize],
    counts: &mut BTreeMap<u32, usize>,
) {
    if 1 << site == hulls.len() {
        if used == blocks.len() {
            let common = blocks
                .iter()
                .fold(hulls.len() - 1, |mask, &b| mask & hulls[b]);
            *counts.entry(common.count_ones()).or_default() += 1;
        }
        return;
    }
    for label in 0..(used + 1).min(blocks.len()) {
        blocks[label] |= 1 << site;
        restricted_growth(site + 1, used.max(label + 1), blocks, hulls, counts);
        blocks[label] &= !(1 << site);
    }
}

fn histogram([nx, ny, nz]: [usize; 3], k: usize) -> BTreeMap<u32, usize> {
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
    assert_eq!(mesh.n_local_cells(), n);
    let coords: Vec<_> = (0..n)
        .map(|i| [i % nx, i / nx % ny, i / (nx * ny)])
        .collect();
    let cells: Vec<_> = coords.iter().map(|&[x, y, z]| mesh.idx(x, y, z)).collect();
    assert!(cells.iter().all(|&c| mesh.is_local_cell(c)));
    let d: Vec<_> = (0..n).map(|i| distances(&mesh, &cells, i)).collect();
    let mut hulls = vec![0; 1 << n];
    for (subset, mask) in hulls.iter_mut().enumerate().skip(1) {
        *mask = hull(subset, &d);
        assert_eq!(*mask, bounding_box(subset, &coords), "subset {subset:b}");
    }
    let mut counts = BTreeMap::new();
    restricted_growth(0, 0, &mut vec![0; k], &hulls, &mut counts);
    counts
}

#[test]
fn square_bipartition_hull_intersections() {
    let counts = histogram([3, 3, 1], 2);
    assert_eq!(counts.values().sum::<usize>(), 255);
    assert_eq!(
        counts,
        BTreeMap::from([(0, 4), (1, 9), (2, 12), (3, 20), (4, 28), (6, 100), (9, 82)])
    );
}

#[test]
fn cube_tripartition_hull_intersections() {
    let counts = histogram([2, 2, 2], 3);
    assert_eq!(counts.values().sum::<usize>(), 966);
    assert_eq!(
        counts,
        BTreeMap::from([(0, 544), (1, 232), (2, 84), (4, 72), (8, 34)])
    );
}
