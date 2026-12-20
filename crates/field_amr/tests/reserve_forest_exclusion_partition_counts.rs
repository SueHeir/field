//! Reference graph: the 1 × 2 × 3 fine cells form a cube graph with edge
//! weights 6, 3, 2 along x, y, z. The coarse vertex joins the four near-plane
//! vertices with weight 6 each. Vertex weights are 8 (coarse) and 1 (fine).
//! The fixed coefficients below count exclusions on that graph, independent
//! of mesh indexing and face orientation.

use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

struct Edge {
    endpoints: usize,
    normal: [f64; 3],
}

fn fixture() -> (ForestMesh, Vec<usize>, Vec<Edge>) {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [4.0, 4.0, 6.0],
        depth: vec![([1, 0, 0], 1)],
    });
    assert_eq!(mesh.n_local_cells(), 9);
    let owned: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .collect();
    assert_eq!(owned.len(), 9);
    let bit = |c| {
        1usize
            << owned
                .binary_search(&c)
                .expect("non-owned interior endpoint")
    };
    let mut edges = Vec::<Edge>::new();
    mesh.for_each_face(&mut |face| {
        if face.patch.is_some() {
            return;
        }
        assert_ne!(face.owner, face.other);
        let endpoints = bit(face.owner) | bit(face.other);
        assert!(
            !edges.iter().any(|e| e.endpoints == endpoints),
            "duplicate edge {endpoints:b}"
        );
        edges.push(Edge {
            endpoints,
            normal: face.area_normal,
        });
    });
    assert_eq!(edges.len(), 16);
    (mesh, owned, edges)
}

fn integer_weight(value: f64) -> u64 {
    assert!(
        value.is_finite() && value > 0.0 && value.fract() == 0.0 && value <= 8.0,
        "invalid weight {value}"
    );
    value as u64
}

#[test]
fn volume_weighted_independent_cell_sets() {
    let (mesh, owned, edges) = fixture();
    let weights: Vec<_> = owned
        .iter()
        .map(|&c| integer_weight(mesh.cell_volume(c) / 6.0))
        .collect();
    let mut counts = [0u64; 10];
    for cells in 0usize..(1 << owned.len()) {
        if edges.iter().any(|e| cells & e.endpoints == e.endpoints) {
            continue;
        }
        let mut product = 1;
        for (i, &weight) in weights.iter().enumerate() {
            if cells & (1 << i) != 0 {
                product *= weight;
            }
        }
        counts[cells.count_ones() as usize] += product;
    }
    assert_eq!(counts, [1, 16, 48, 24, 2, 0, 0, 0, 0, 0]);
}

#[test]
fn area_weighted_interior_face_matchings() {
    let (_, _, edges) = fixture();
    let areas: Vec<_> = edges
        .iter()
        .map(|e| integer_weight(e.normal.iter().map(|x| x * x).sum::<f64>().sqrt()))
        .collect();
    let mut counts = [0u64; 17];
    'subsets: for faces in 0usize..(1 << edges.len()) {
        let mut used = 0;
        let mut product = 1;
        for (i, edge) in edges.iter().enumerate() {
            if faces & (1 << i) == 0 {
                continue;
            }
            if used & edge.endpoints != 0 {
                continue 'subsets;
            }
            used |= edge.endpoints;
            product *= areas[i];
        }
        counts[faces.count_ones() as usize] += product;
    }
    assert_eq!(&counts[..5], &[1, 68, 1374, 9428, 17065]);
    assert_eq!(&counts[5..], &[0; 12]);
}
