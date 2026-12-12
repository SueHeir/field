use field_amr::{ForestMesh, ForestSpec};
use field_core::{verify::non_orthogonality, AdaptiveMesh, FvMesh};

fn check_jump(axis: usize) {
    let widths = [2.0_f64, 3.0, 5.0];
    let mut dims = [1; 3];
    dims[axis] = 2;
    let mut refined = [0; 3];
    refined[axis] = 1;
    let mut bounds_hi = widths;
    bounds_hi[axis] *= 2.0;
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: dims[0],
        ncy: dims[1],
        ncz: dims[2],
        bounds_lo: [0.0; 3],
        bounds_hi,
        depth: vec![(refined, 2)],
    });

    let mut actual = Vec::new();
    let mut aligned = 0;
    mesh.for_each_face(&mut |face| {
        let skew = non_orthogonality(&mesh, face);
        if mesh.cell_level(face.owner) == mesh.cell_level(face.other) {
            assert_eq!(skew, 0.0, "aligned face {}–{}", face.owner, face.other);
            aligned += 1;
        } else {
            assert!(mesh.is_local_cell(face.owner) && mesh.is_local_cell(face.other));
            assert_ne!(face.area_normal[axis], 0.0);
            actual.push(skew);
        }
    });
    assert_eq!(aligned, 3 * 3 * 16 + 5 * 16 + 5);
    assert_eq!(actual.len(), 16);

    let normal = 5.0 * widths[axis] / 8.0;
    let offsets = [-3.0, -1.0, 1.0, 3.0];
    let mut expected = Vec::new();
    for i in offsets {
        for j in offsets {
            let u = i * widths[(axis + 1) % 3] / 8.0;
            let v = j * widths[(axis + 2) % 3] / 8.0;
            expected.push(u.hypot(v) / normal);
        }
    }
    actual.sort_by(f64::total_cmp);
    expected.sort_by(f64::total_cmp);
    for (got, want) in actual.into_iter().zip(expected) {
        assert!(
            (got - want).abs() <= f64::EPSILON * want,
            "axis {axis}: {got} != {want}"
        );
    }
}

#[test]
fn skew_distribution_across_x_jump() {
    check_jump(0);
}

#[test]
fn skew_distribution_across_z_jump() {
    check_jump(2);
}
