use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

fn forest() -> ForestMesh {
    ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 2,
        ncz: 1,
        bounds_lo: [-2.0, -1.0, -1.5],
        bounds_hi: [2.0, 1.0, 1.5],
        depth: vec![([1, 0, 0], 2), ([0, 1, 0], 1)],
    })
}

#[test]
fn leaf_inertia_about_offset_point_matches_whole_box() {
    let mesh = forest();
    let mut inertia12 = [[0.0; 3]; 3];
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let v = mesh.cell_volume(c);
        let [x, y, z] = mesh.cell_centroid(c);
        let r = [x + 1.0, y + 2.0, z + 3.0];
        let h = mesh.cell_size_at(c);
        let second12 = |i: usize| 12.0 * r[i] * r[i] + h[i] * h[i];
        for (i, row) in inertia12.iter_mut().enumerate() {
            for (j, entry) in row.iter_mut().enumerate() {
                *entry += v * if i == j {
                    second12((i + 1) % 3) + second12((i + 2) % 3)
                } else {
                    -12.0 * r[i] * r[j]
                };
            }
        }
    }
    let whole_box = [
        [338.0, -48.0, -72.0],
        [-48.0, 290.0, -144.0],
        [-72.0, -144.0, 160.0],
    ];
    assert_eq!(inertia12, whole_box.map(|row| row.map(|m| 12.0 * m)));
}

#[test]
fn xy_pressure_patch_torque_matches_volume_integral() {
    let mesh = forest();
    let mut torque12 = 0.0;
    let mut midpoint12 = 0.0;
    mesh.for_each_face(&mut |face| {
        if face.patch.is_none() {
            return;
        }
        let [x, y, _] = face.centroid;
        let [ax, ay, _] = face.area_normal;
        let [hx, hy, _] = mesh.cell_size_at(face.owner);
        midpoint12 += 12.0 * (ax * x * y * y - ay * y * x * x);
        torque12 += ax * x * (12.0 * y * y + hy * hy) - ay * y * (12.0 * x * x + hx * hx);
    });
    assert_eq!(midpoint12, 12.0 * (-657.0 / 32.0));
    assert_eq!(torque12, 12.0 * -24.0);
}
