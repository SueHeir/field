use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

type Point = [f64; 3];
type Bounds = (Point, Point);

fn fixture() -> ForestMesh {
    ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 2), ([2, 0, 0], 1)],
    })
}

fn selected(mesh: &ForestMesh, cell: usize) -> bool {
    if !mesh.is_local_cell(cell) {
        return false;
    }
    let [x, y, z] = mesh.cell_centroid(cell);
    if x < 1.0 {
        true
    } else if x < 2.0 {
        y < 0.5 && z < 0.75
    } else {
        y < 0.5 && z > 0.5
    }
}

fn translated_overlap(boxes: &[Bounds], shift: Point) -> f64 {
    let mut total = 0.0;
    for &(lo, hi) in boxes {
        for &(other_lo, other_hi) in boxes {
            let mut volume = 1.0;
            for d in 0..3 {
                let left = lo[d].max(other_lo[d] + shift[d]);
                let right = hi[d].min(other_hi[d] + shift[d]);
                volume *= (right - left).max(0.0);
            }
            total += volume;
        }
    }
    total
}

#[test]
fn face_variation_matches_one_sided_parent_overlap_loss() {
    let mesh = fixture();
    let mut variation = [0.0; 3];
    mesh.for_each_face(&mut |face| {
        if selected(&mesh, face.owner) != selected(&mesh, face.other) {
            for (sum, normal) in variation.iter_mut().zip(face.area_normal) {
                *sum += normal.abs();
            }
        }
    });

    let occupied = [
        ([0.0; 3], [1.0; 3]),
        ([1.0, 0.0, 0.0], [2.0, 0.5, 0.75]),
        ([2.0, 0.0, 0.5], [3.0, 0.5, 1.0]),
    ];
    let volume = translated_overlap(&occupied, [0.0; 3]);
    for (axis, area) in variation.into_iter().enumerate() {
        for h in [1.0 / 16.0, 1.0 / 8.0] {
            let mut shift = [0.0; 3];
            shift[axis] = h;
            let loss = volume - translated_overlap(&occupied, shift);
            assert_eq!(area, 2.0 * loss / h, "axis={axis}, h={h}");
        }
    }
}

fn voxel(x: i32, y: i32, z: i32) -> bool {
    matches!(
        (x, y, z),
        (0..=3, 0..=3, 0..=3) | (4..=7, 0..=1, 0..=2) | (8..=11, 0..=1, 2..=3)
    )
}

fn lag_count([dx, dy, dz]: [i32; 3]) -> u32 {
    let mut count = 0;
    for x in 0..12 {
        for y in 0..4 {
            for z in 0..4 {
                if voxel(x, y, z) && voxel(x - dx, y - dy, z - dz) {
                    count += 1;
                }
            }
        }
    }
    count
}

fn voxel_covariogram(shift: Point) -> f64 {
    let lag = shift.map(|s| 4.0 * s);
    let lower = lag.map(|s| s.floor() as i32);
    let fraction = lag.map(|s| s - s.floor());
    let mut count = 0.0;
    for corner in 0..8 {
        let mut weight = 1.0;
        let mut index = lower;
        for d in 0..3 {
            if corner & (1 << d) == 0 {
                weight *= 1.0 - fraction[d];
            } else {
                index[d] += 1;
                weight *= fraction[d];
            }
        }
        count += weight * f64::from(lag_count(index));
    }
    count / 64.0
}

#[test]
fn oblique_leaf_overlaps_match_interpolated_voxel_counts() {
    let mesh = fixture();
    let leaves: Vec<Bounds> = (0..mesh.n_cells_total())
        .filter(|&c| selected(&mesh, c))
        .map(|c| {
            let center = mesh.cell_centroid(c);
            let size = mesh.cell_size_at(c);
            let lo = std::array::from_fn(|d| center[d] - 0.5 * size[d]);
            let hi = std::array::from_fn(|d| center[d] + 0.5 * size[d]);
            (lo, hi)
        })
        .collect();

    for offset in [
        [1, -3, 2],
        [-7, 1, -3],
        [17, -5, 3],
        [-21, 3, -7],
        [33, -3, 5],
    ] {
        let shift = offset.map(|s| f64::from(s) / 16.0);
        let expected = voxel_covariogram(shift);
        assert!(expected > 0.0, "shift={shift:?}");
        assert_eq!(
            translated_overlap(&leaves, shift),
            expected,
            "shift={shift:?}"
        );
    }

    let disjoint = [49.0 / 16.0, -0.125, 0.0625];
    assert_eq!(voxel_covariogram(disjoint), 0.0);
    assert_eq!(translated_overlap(&leaves, disjoint), 0.0);
}
