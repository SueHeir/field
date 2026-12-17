use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

fn weights() -> [f64; 8] {
    [1., 2., 4., 7., 3., 6., 4., 5.].map(|n| n / 32.0)
}

fn leaf_mass(mut local: [f64; 3], depth: i32) -> f64 {
    let w = weights();
    let mut p = 1.0;
    for _ in 0..depth {
        let mut octant = 0;
        for (axis, coord) in local.iter_mut().enumerate() {
            *coord *= 2.0;
            if *coord >= 1.0 {
                octant |= 1 << axis;
                *coord -= 1.0;
            }
        }
        p *= w[octant];
    }
    p
}

#[test]
fn restricted_density_powers_match_parent_moments() {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 1,
        ncz: 1,
        bounds_lo: [-2.0, 3.0, -1.0],
        bounds_hi: [1.0, 5.0, -0.5],
        depth: vec![([1, 0, 0], 3), ([2, 0, 0], 1)],
    });
    let masses = [2.0_f64, 3.0, 5.0];
    let depths = [0, 3, 1];
    assert_eq!(mesh.base_dims(), [5, 3, 3]);
    for q in 1..=3 {
        let mut field = vec![0.0; mesh.n_cells_total()];
        for (cell, value) in field.iter_mut().enumerate() {
            if mesh.is_local_cell(cell) {
                let [x, y, z] = mesh.cell_centroid(cell);
                let parent = (x + 2.0).floor() as usize;
                let local = [x + 2.0 - parent as f64, (y - 3.0) / 2.0, (z + 1.0) * 2.0];
                let p = leaf_mass(local, depths[parent]);
                *value = (masses[parent] * p / mesh.cell_volume(cell)).powi(q);
            }
        }
        let mut base = vec![f64::NAN; mesh.n_base_cells_total()];
        mesh.restrict_to_base(&field, &mut base);

        let factor = 8.0_f64.powi(q - 1) * weights().iter().map(|w| w.powi(q)).sum::<f64>();
        let mut expected = [0.0; 45];
        for i in 0..3 {
            expected[((i + 1) * 3 + 1) * 3 + 1] = masses[i].powi(q) * factor.powi(depths[i]);
        }
        for (index, (&actual, target)) in base.iter().zip(expected).enumerate() {
            assert_eq!(actual, target, "q={q}, base index={index}");
        }
    }
}

#[test]
fn directional_face_products_match_binary_carry_recursion() {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 1,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        depth: vec![([0, 0, 0], 3)],
    });
    let mut sums = [0.0; 3];
    let mut counts = [0; 3];
    mesh.for_each_face(&mut |face| {
        if !mesh.is_local_cell(face.owner) || !mesh.is_local_cell(face.other) {
            return;
        }
        let axis = face
            .area_normal
            .iter()
            .position(|&n| n != 0.0)
            .expect("nonzero face normal");
        counts[axis] += 1;
        sums[axis] += leaf_mass(mesh.cell_centroid(face.owner), 3)
            * leaf_mass(mesh.cell_centroid(face.other), 3);
    });
    assert_eq!(counts, [448; 3]);

    let w = weights();
    let a = w.iter().map(|x| x * x).sum::<f64>();
    for (axis, actual) in sums.into_iter().enumerate() {
        let bit = 1usize << axis;
        let b = (0..8)
            .filter(|&i| i & bit == 0)
            .map(|i| w[i] * w[i + bit])
            .sum::<f64>();
        let expected = (1..=3).fold(0.0, |s, d| a * s + b.powi(d));
        assert_eq!(actual, expected, "axis={axis}");
        assert!(
            !sums[..axis].contains(&actual),
            "duplicate sum on axis {axis}"
        );
    }
}
