use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::BTreeMap;

type Point = [usize; 3];
type Links = BTreeMap<(Point, Point), u16>;

fn fixture(dims: Point) -> (Links, Vec<u16>) {
    let [nx, ny, nz] = dims;
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: dims.map(|n| n as f64),
        ..Default::default()
    });
    let mut owned = BTreeMap::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let cell = StructuredMesh::idx(&mesh, i, j, k);
                assert!(mesh.is_local_cell(cell));
                assert!(owned.insert(cell, [i, j, k]).is_none());
            }
        }
    }

    let mut links = Links::new();
    mesh.for_each_face(&mut |face| {
        if let (Some(&a), Some(&b)) = (owned.get(&face.owner), owned.get(&face.other)) {
            let edge = (a.min(b), a.max(b));
            let bit = 1 << links.len();
            assert!(links.insert(edge, bit).is_none(), "duplicate link {edge:?}");
        }
    });
    assert_eq!(links.len(), 12);

    let mut squares = Vec::new();
    for &p in owned.values() {
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            if p[a] + 1 < dims[a] && p[b] + 1 < dims[b] {
                squares.push(perimeter(&links, p, a, b, 1, 1));
            }
        }
    }
    (links, squares)
}

fn perimeter(links: &Links, origin: Point, a: usize, b: usize, width: usize, height: usize) -> u16 {
    let mut mask = 0;
    for (axis, length, cross, span) in [(a, width, b, height), (b, height, a, width)] {
        for offset in [0, span] {
            let mut p = origin;
            p[cross] += offset;
            for _ in 0..length {
                let mut next = p;
                next[axis] += 1;
                mask |= links[&(p, next)];
                p = next;
            }
        }
    }
    mask
}

// Set bits in an assignment denote negative links.
fn product(assignment: u16, path: u16) -> i64 {
    (-1_i64).pow((assignment & path).count_ones())
}

#[test]
fn planar_wilson_area_sums() {
    let (links, squares) = fixture([3, 3, 1]);
    assert_eq!(squares.len(), 4);
    let mut loops = Vec::new();
    for (w, h, expected) in [(1, 1, 32768), (2, 1, 16384), (1, 2, 16384), (2, 2, 4096)] {
        for x in 0..3 - w {
            for y in 0..3 - h {
                let path = perimeter(&links, [x, y, 0], 0, 1, w, h);
                loops.push((path, expected, 0_i64));
            }
        }
    }
    assert_eq!(loops.len(), 9);
    let mut partition = 0;
    let mut open = [0_i64; 12];
    for assignment in 0..4096 {
        let positives = squares
            .iter()
            .filter(|&&s| product(assignment, s) == 1)
            .count();
        let weight = 3_i64.pow(positives as u32);
        partition += weight;
        for (path, _, sum) in &mut loops {
            *sum += weight * product(assignment, *path);
        }
        for (i, sum) in open.iter_mut().enumerate() {
            *sum += weight * product(assignment, 1 << i);
        }
    }
    assert_eq!(partition, 65536);
    for (path, expected, sum) in loops {
        assert_eq!(sum, expected, "perimeter {path:012b}");
    }
    assert_eq!(open, [0; 12]);
}

#[test]
fn cube_bianchi_masks_and_vertex_flips() {
    let (links, squares) = fixture([2, 2, 2]);
    assert_eq!(squares.len(), 6);
    let mut stars = BTreeMap::new();
    for (&(a, b), &bit) in &links {
        for vertex in [a, b] {
            *stars.entry(vertex).or_insert(0_u16) |= bit;
        }
    }
    assert_eq!(stars.len(), 8);
    let mask = |assignment| {
        let mut negative = 0_usize;
        for (i, &square) in squares.iter().enumerate() {
            if product(assignment, square) == -1 {
                negative |= 1 << i;
            }
        }
        negative
    };
    let mut counts = [0; 64];
    for assignment in 0..4096 {
        let surface: i64 = squares.iter().map(|&s| product(assignment, s)).product();
        assert_eq!(surface, 1, "assignment {assignment:012b}");
        let original = mask(assignment);
        counts[original] += 1;
        for (&vertex, &star) in &stars {
            assert_eq!(
                mask(assignment ^ star),
                original,
                "vertex {vertex:?}, assignment {assignment:012b}"
            );
        }
    }
    for (bits, count) in counts.into_iter().enumerate() {
        let expected = if bits.count_ones() % 2 == 0 { 128 } else { 0 };
        assert_eq!(count, expected, "mask {bits:06b}");
    }
}
