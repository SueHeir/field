use field_amr::{ForestMesh, ForestSpec};
use field_core::{AdaptiveMesh, FvMesh};

const LEFT: [usize; 3] = [0, 0, 0];
const MIDDLE: [usize; 3] = [1, 0, 0];
const RIGHT: [usize; 3] = [2, 0, 0];

fn mesh(depth: Vec<([usize; 3], u8)>) -> ForestMesh {
    ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 1,
        ncz: 1,
        bounds_lo: [-1.0, 0.0, 0.0],
        bounds_hi: [2.0, 2.0, 0.5],
        depth,
    })
}

fn assert_same_mesh(actual: &ForestMesh, expected: &ForestMesh, face_count: usize) {
    assert_eq!(actual.leaves_per_level(), expected.leaves_per_level());
    assert_eq!(actual.n_local_cells(), expected.n_local_cells());
    assert_eq!(actual.n_cells_total(), expected.n_cells_total());
    for c in 0..expected.n_cells_total() {
        let leaf = |m: &ForestMesh| {
            (
                m.is_local_cell(c),
                m.cell_level(c),
                m.cell_centroid(c).map(f64::to_bits),
                m.cell_size_at(c).map(f64::to_bits),
                m.cell_volume(c).to_bits(),
            )
        };
        assert_eq!(leaf(actual), leaf(expected), "leaf {c}");
    }

    let faces = |m: &ForestMesh| {
        let mut ordered = Vec::new();
        m.for_each_face(&mut |f| {
            ordered.push((
                f.owner,
                f.other,
                f.patch,
                f.centroid.map(f64::to_bits),
                f.area_normal.map(f64::to_bits),
            ));
        });
        assert_eq!(ordered.len(), face_count);
        ordered
    };
    for (i, (a, b)) in faces(actual).into_iter().zip(faces(expected)).enumerate() {
        assert_eq!(a, b, "face {i}");
    }
}

#[test]
fn every_order_of_conflicting_depths_preserves_both_four_to_one_interfaces() {
    let canonical = mesh(vec![(MIDDLE, 2)]);
    assert_eq!(canonical.n_local_cells(), 64 + 2);
    // Of 5 × 3 × 3 base cells, the middle block and its four transverse ghosts split.
    assert_eq!(canonical.leaves_per_level(), [45 - 5, 0, 5 * 64]);

    for depths in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let actual = mesh(depths.map(|d| (MIDDLE, d)).to_vec());
        assert_same_mesh(&actual, &canonical, 3 * 3 * 16 + 6 * 16 + 2 * 5);
    }
}

#[test]
fn interleaved_requests_take_each_cells_own_maximum() {
    let canonical = mesh(vec![(LEFT, 1), (MIDDLE, 2)]);
    assert_eq!(canonical.n_local_cells(), 8 + 64 + 1);
    // The left block also mirrors into the low-x ghost.
    assert_eq!(canonical.leaves_per_level(), [45 - 5 - 6, 6 * 8, 5 * 64]);

    let requests = [
        (MIDDLE, 1),
        (LEFT, 0),
        (RIGHT, 0),
        (MIDDLE, 2),
        (LEFT, 1),
        (MIDDLE, 0),
        (LEFT, 1),
        (RIGHT, 0),
    ];
    for shift in 0..requests.len() {
        let mut order = requests;
        order.rotate_left(shift);
        let actual = mesh(order.to_vec());
        let internal = 3 * 3 * 16 + 3 * 4;
        let interfaces = 2 * 16;
        let boundary = 5 * 4 + 4 * 16 + 5;
        assert_same_mesh(&actual, &canonical, internal + interfaces + boundary);
    }
}
