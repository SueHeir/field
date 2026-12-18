use field_core::operators::face_divergence;
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::{BTreeMap, BTreeSet};

type Column = BTreeSet<usize>;
type Point = [usize; 3];

fn rank(columns: &[Column]) -> usize {
    let mut pivots = BTreeMap::<usize, Column>::new();
    for mut col in columns.iter().cloned() {
        while let Some(&row) = col.last() {
            if let Some(pivot) = pivots.get(&row) {
                col = &col ^ pivot;
            } else {
                pivots.insert(row, col);
                break;
            }
        }
    }
    pivots.len()
}

fn check_product(lower: &[Column], upper: &[Column]) {
    for (i, col) in upper.iter().enumerate() {
        let product = col.iter().fold(Column::new(), |sum, &j| &sum ^ &lower[j]);
        assert!(
            product.is_empty(),
            "nonzero boundary squared at column {i}: {product:?}"
        );
    }
}

fn step(mut p: Point, axis: usize) -> Point {
    p[axis] += 1;
    p
}

fn homology(remove: impl Fn(Point) -> bool) -> ([usize; 4], [usize; 3], [usize; 4]) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 5,
        ny: 5,
        nz: 5,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [5.0; 3],
        ..Default::default()
    });
    let mut owned = BTreeMap::new();
    let mut vertices = BTreeSet::new();
    for x in 0..5 {
        for y in 0..5 {
            for z in 0..5 {
                let p = [x, y, z];
                let cell = mesh.idx(x, y, z);
                assert!(mesh.is_local_cell(cell));
                assert!(owned.insert(cell, p).is_none());
                if !remove(p) {
                    vertices.insert(p);
                }
            }
        }
    }

    let mut edges = BTreeMap::new();
    let mut d1 = Vec::new();
    mesh.for_each_face(&mut |face| {
        let pair = (face.owner, face.other);
        let (Some(&a), Some(&b)) = (owned.get(&pair.0), owned.get(&pair.1)) else {
            return;
        };
        if !vertices.contains(&a) || !vertices.contains(&b) {
            return;
        }
        let base = a.min(b);
        let axis = (0..3)
            .find(|&i| step(base, i) == a.max(b))
            .expect("non-elementary link");
        assert!(edges.insert((base, axis), d1.len()).is_none());

        let div = face_divergence(
            &mesh,
            |f| if (f.owner, f.other) == pair { 1.0 } else { 0.0 },
        );
        let mut col = Column::new();
        for &cell in owned.keys() {
            let expected = if cell == face.owner {
                1.0
            } else if cell == face.other {
                -1.0
            } else {
                0.0
            };
            assert_eq!(div[cell], expected, "link {pair:?}, cell {cell}");
            if div[cell] != 0.0 {
                col.insert(cell);
            }
        }
        assert_eq!(col.len(), 2);
        d1.push(col);
    });

    let mut squares = BTreeMap::new();
    let mut d2 = Vec::new();
    for &p in &vertices {
        for normal in 0..3 {
            let i = (normal + 1) % 3;
            let j = (normal + 2) % 3;
            let u = step(p, i);
            let v = step(p, j);
            if [u, v, step(u, j)].iter().all(|q| vertices.contains(q)) {
                squares.insert((p, normal), d2.len());
                d2.push(Column::from([
                    edges[&(p, i)],
                    edges[&(v, i)],
                    edges[&(p, j)],
                    edges[&(u, j)],
                ]));
            }
        }
    }

    let mut d3 = Vec::new();
    for &p in &vertices {
        let full = (0..8).all(|mask: usize| {
            let corner = std::array::from_fn(|i| p[i] + ((mask >> i) & 1));
            vertices.contains(&corner)
        });
        if full {
            let mut col = Column::new();
            for normal in 0..3 {
                col.insert(squares[&(p, normal)]);
                col.insert(squares[&(step(p, normal), normal)]);
            }
            d3.push(col);
        }
    }

    check_product(&d1, &d2);
    check_product(&d2, &d3);
    let counts = [vertices.len(), d1.len(), d2.len(), d3.len()];
    let ranks = [rank(&d1), rank(&d2), rank(&d3)];
    let [r1, r2, r3] = ranks;
    let betti = [
        counts[0] - r1,
        counts[1] - r1 - r2,
        counts[2] - r2 - r3,
        counts[3] - r3,
    ];
    (counts, ranks, betti)
}

#[test]
fn missing_center_encloses_one_void() {
    assert_eq!(
        homology(|p| p == [2; 3]),
        ([124, 294, 228, 56], [123, 171, 56], [1, 0, 1, 0])
    );
}

#[test]
fn missing_coordinate_lines_leave_five_tunnels() {
    assert_eq!(
        homology(|p| p.iter().filter(|&&x| x == 2).count() >= 2),
        ([112, 240, 156, 32], [111, 124, 32], [1, 5, 0, 0])
    );
}
