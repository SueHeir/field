use field_amr::{ForestMesh, ForestSpec};
use field_core::{two_point_laplacian, FvMesh};

fn diffuse(mesh: &ForestMesh, mut u: Vec<f64>) -> Vec<f64> {
    mesh.for_each_face(&mut |face| {
        if !mesh.is_local_cell(face.other) {
            u[face.other] = u[face.owner];
        }
    });
    let mut y = two_point_laplacian(mesh, &u);
    for value in &mut y {
        *value /= 16.0;
        assert!(value.is_finite());
    }
    y
}

fn kernels<const N: usize>(depth: u8, q: [f64; N]) -> [[f64; N]; 3] {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: N,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [N as f64, 1.0, 1.0],
        depth: vec![([1, 0, 0], depth)],
    });
    let [_, ny, nz] = mesh.base_dims();
    let parent = |i: usize| ((i + 1) * ny + 1) * nz + 1;
    let mut base = vec![0.0; mesh.n_base_cells_total()];
    for (i, value) in q.into_iter().enumerate() {
        base[parent(i)] = value;
    }
    let mut projected = vec![0.0; mesh.n_cells_total()];
    mesh.prolong_from_base(&base, &mut projected);

    let initial = diffuse(&mesh, projected.clone());
    // Retain Ry and remove its injection from y to form Qy.
    let mut split = |mut y: Vec<f64>| {
        mesh.restrict_to_base(&y, &mut base);
        mesh.prolong_from_base(&base, &mut projected);
        for (v, mean) in y.iter_mut().zip(&projected) {
            *v -= mean;
        }
        (std::array::from_fn::<_, N, _>(|i| base[parent(i)]), y)
    };
    let (_, mut z) = split(initial);
    let mut result = [[0.0; N]; 3];
    for kernel in &mut result {
        (*kernel, z) = split(diffuse(&mesh, z));
    }
    result
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "actual {actual:e}, expected {expected:e}"
    );
}

#[test]
fn two_half_slabs_have_one_antisymmetric_mode() {
    // Unit area / center distance gives 4/3 from coarse to fine; halving
    // volume gives 8/3 in reverse, and the internal rate is 4. After Q,
    // only (a,-a) remains, initially a=(8/3)/32=1/12. D multiplies it
    // by -(8/3 + 2*4)/16=-2/3 and returns opposite end fluxes ±(4/3)a/16.
    let mut amplitude = 1.0 / 144.0;
    for [left, middle, right] in kernels(1, [1.0, 0.0, 0.0]) {
        check(left, amplitude);
        check(middle, 0.0);
        check(right, -amplitude);
        amplitude *= -2.0 / 3.0;
    }
}

#[test]
fn four_quarter_slabs_do_not_give_a_single_exponential() {
    // Center distance 5/8 gives coarse rate 8/5, reverse 32/5 for a
    // quarter slab, and internal rate 16. Thus QDPq=(3,-1,-1,-1)/10.
    // For slabs (a,b,c,d), D gives (b-a-2a/5, a-2b+c, b-2c+d, c-d).
    // Subtracting the mean -a/10 gives (-49,43,3,3)/100 on the first
    // step, then a=1067/1000. The coarse return is (8/5)a/16=a/10.
    let measured = kernels(2, [1.0, 0.0]);
    for ([left, right], m) in
        measured
            .into_iter()
            .zip([3.0 / 100.0, -49.0 / 1000.0, 1067.0 / 10000.0])
    {
        check(left, m);
        check(right, -m);
    }
    let [m0, m1, m2] = measured.map(|k| k[0]);
    check(m0 * m2 - m1 * m1, 1.0 / 1250.0);
}
