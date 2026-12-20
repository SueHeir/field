use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;
use std::collections::BTreeSet;

const COARSE: usize = 8;

fn graph() -> ([f64; 9], Vec<(usize, usize)>) {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 1)],
    });
    assert_eq!(mesh.n_local_cells(), 9);
    let mut cells: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .collect();
    assert_eq!(cells.len(), 9);
    let coarse = cells
        .iter()
        .position(|&c| mesh.cell_centroid(c)[0] < 1.0)
        .unwrap();
    cells.swap(coarse, COARSE);
    let x = std::array::from_fn(|i| mesh.cell_centroid(cells[i])[0]);
    assert_eq!(x[COARSE].to_bits(), 0.5_f64.to_bits());
    let vertex = |cell| {
        cells
            .iter()
            .position(|&c| c == cell)
            .expect("owned endpoint")
    };
    let mut edges = BTreeSet::new();
    mesh.for_each_face(&mut |face| {
        if face.patch.is_none() {
            let a = vertex(face.owner);
            let b = vertex(face.other);
            assert_ne!(a, b);
            assert!(edges.insert((a.min(b), a.max(b))));
        }
    });
    assert_eq!(edges.len(), 16);
    (x, edges.into_iter().collect())
}

#[test]
fn interface_weight_matches_cube_plus_hub_tree_polynomial() {
    let (_, edges) = graph();
    for t in 1_i128..=4 {
        // Delete the coarse row and column, retaining interface weights on the diagonal.
        let mut a = [[0_i128; 8]; 8];
        for &(u, v) in &edges {
            if v == COARSE {
                a[u][u] += t;
            } else {
                a[u][u] += 1;
                a[v][v] += 1;
                a[u][v] -= 1;
                a[v][u] -= 1;
            }
        }
        // Fraction-free Bareiss elimination on the positive definite minor.
        let mut previous = 1;
        for k in 0..7 {
            let pivot = a[k][k];
            assert!(pivot > 0);
            for i in k + 1..8 {
                for j in k + 1..8 {
                    let numerator = pivot * a[i][j] - a[i][k] * a[k][j];
                    assert_eq!(numerator % previous, 0);
                    a[i][j] = numerator / previous;
                }
            }
            previous = pivot;
        }
        let expected = 1536 * t + 1472 * t.pow(2) + 456 * t.pow(3) + 45 * t.pow(4);
        assert_eq!(a[7][7], expected, "t={t}");
    }
}

#[test]
fn separating_two_forests_match_each_fine_plane() {
    let (x, edges) = graph();
    let mut counts = [0_usize; 8];
    'subset: for mask in 0_u32..1 << edges.len() {
        if mask.count_ones() != 7 {
            continue;
        }
        let mut labels = [0, 1, 2, 3, 4, 5, 6, 7, 8];
        for (bit, &(u, v)) in edges.iter().enumerate() {
            if mask & (1 << bit) == 0 {
                continue;
            }
            let (a, b) = (labels[u], labels[v]);
            if a == b {
                continue 'subset;
            }
            for label in &mut labels {
                if *label == b {
                    *label = a;
                }
            }
        }
        // Seven successful merges leave exactly two components.
        for (i, count) in counts.iter_mut().enumerate() {
            if labels[i] != labels[COARSE] {
                *count += 1;
            }
        }
    }
    let mut near = 0;
    for (i, count) in counts.iter().enumerate() {
        let expected = if x[i].to_bits() == 1.25_f64.to_bits() {
            near += 1;
            1507
        } else {
            assert_eq!(x[i].to_bits(), 1.75_f64.to_bits());
            2574
        };
        assert_eq!(*count, expected, "vertex {i}, x={}", x[i]);
    }
    assert_eq!(near, 4);
}
