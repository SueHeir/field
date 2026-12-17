use field_amr::{ForestMesh, ForestSpec};
use field_core::{two_point_laplacian, FvMesh};

const C: usize = 0;
const A: usize = 1;
const B: usize = 2;

fn forest() -> (ForestMesh, [Vec<usize>; 3]) {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 1)],
    });
    let mut groups = [vec![], vec![], vec![]];
    for cell in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(cell) {
            let group = match mesh.cell_centroid(cell)[0] {
                0.5 => C,
                1.25 => A,
                1.75 => B,
                x => panic!("unexpected centroid x={x} for cell {cell}"),
            };
            groups[group].push(cell);
        }
    }
    assert_eq!(groups.each_ref().map(Vec::len), [1, 4, 4]);
    (mesh, groups)
}

// Each interface has total area 1. Dividing by projected spacing (3/4, 1/2)
// and departing slab volume (1, 1/2, 1/2) gives C->A 4/3, A->C 8/3, A<->B 4.
fn laplacian(mesh: &ForestMesh, groups: &[Vec<usize>; 3], values: [f64; 3]) -> Vec<f64> {
    let mut field = vec![f64::NAN; mesh.n_cells_total()];
    for (cells, value) in groups.iter().zip(values) {
        for &cell in cells {
            field[cell] = value;
        }
    }
    mesh.for_each_face(&mut |face| {
        if !mesh.is_local_cell(face.other) {
            field[face.other] = field[face.owner];
        }
    });
    let result = two_point_laplacian(mesh, &field);
    assert!(result.iter().all(|v| v.is_finite()));
    result
}

fn check(cell: usize, actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "cell {cell}: got {actual}, expected {expected}"
    );
}

#[test]
fn first_two_raw_moments_until_hitting_c() {
    let (mesh, groups) = forest();
    // For -Lu = r with u_C = 0, u_B - u_A = r_B/4 and u_A = 3(r_A + r_B)/8.
    // Apply first to r = 1, then to r = 2m.
    let m = [0.0, 3.0 / 4.0, 1.0];
    let q = [0.0, 21.0 / 16.0, 29.0 / 16.0];
    let lm = laplacian(&mesh, &groups, m);
    let lq = laplacian(&mesh, &groups, q);
    for group in [A, B] {
        for &cell in &groups[group] {
            check(cell, lm[cell], -1.0);
            check(cell, lq[cell], -2.0 * m[group]);
        }
    }
}

#[test]
fn hitting_b_laplace_transform_at_four() {
    let (mesh, groups) = forest();
    // At s = 4 the C equation gives f_A = 4f_C; the A equation gives
    // 32f_A = 8f_C + 12 with f_B = 1.
    let f = [1.0 / 10.0, 2.0 / 5.0, 1.0];
    let lf = laplacian(&mesh, &groups, f);
    for group in [C, A] {
        for &cell in &groups[group] {
            check(cell, lf[cell], 4.0 * f[group]);
        }
    }
}
