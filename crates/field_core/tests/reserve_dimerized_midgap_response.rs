use field_core::operators::face_divergence;
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

fn chain(nx: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, 2.0, 3.0],
        ..Default::default()
    })
}

fn apply_h<const N: usize>(mesh: &UniformMesh, a: f64, b: f64, sites: [f64; N]) -> [f64; N] {
    let mut u = vec![0.0; mesh.n_cells_total()];
    for (i, value) in sites.into_iter().enumerate() {
        u[mesh.idx(i, 0, 0)] = value;
    }
    let ku = face_divergence(mesh, |face| {
        let area = face.area_normal[0].abs();
        if area == 0.0 {
            return 0.0;
        }
        let j = face.centroid[0].round() as usize;
        let k = if j % 2 == 1 { a } else { b };
        area * k * (u[face.owner] - u[face.other])
    });
    std::array::from_fn(|i| {
        let value = ku[mesh.idx(i, 0, 0)] - (a + b) * sites[i];
        assert!(value.is_finite(), "nonfinite H response at site {i}");
        value
    })
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn seven_site_midgap_mode_reverses_with_termination() {
    let mesh = chain(7);
    let mode = [1.0, 0.0, -0.5, 0.0, 0.25, 0.0, -0.125];
    let mut reversed = mode;
    reversed.reverse();
    for residual in [
        apply_h(&mesh, 1.0, 2.0, mode),
        apply_h(&mesh, 2.0, 1.0, reversed),
    ] {
        for value in residual {
            check(value, 0.0);
        }
    }
    check(apply_h(&mesh, 2.0, 1.0, mode)[1].abs(), 1.5);
}

fn solve(mut h: [[f64; 6]; 6], mut rhs: [f64; 6]) -> [f64; 6] {
    for col in 0..6 {
        let pivot = (col..6)
            .max_by(|&i, &j| h[i][col].abs().total_cmp(&h[j][col].abs()))
            .unwrap();
        h.swap(col, pivot);
        rhs.swap(col, pivot);
        let diagonal = h[col][col];
        assert!(diagonal.is_finite() && diagonal != 0.0);
        let pivot_row = h[col];
        for row in col + 1..6 {
            let factor = h[row][col] / diagonal;
            for (entry, p) in h[row].iter_mut().zip(pivot_row) {
                *entry -= factor * p;
            }
            rhs[row] -= factor * rhs[col];
        }
    }
    let mut x = [0.0; 6];
    for i in (0..6).rev() {
        let tail: f64 = (i + 1..6).map(|j| h[i][j] * x[j]).sum();
        x[i] = (rhs[i] - tail) / h[i][i];
    }
    x
}

#[test]
fn six_site_end_response_changes_by_factor_of_32() {
    let mesh = chain(6);
    let response = |a, b| {
        let mut h = [[0.0; 6]; 6];
        for col in 0..6 {
            let mut basis = [0.0; 6];
            basis[col] = 1.0;
            for (row, value) in h.iter_mut().zip(apply_h(&mesh, a, b, basis)) {
                row[col] = value;
            }
        }
        solve(h, [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    };
    let weak_first = response(1.0, 2.0);
    let strong_first = response(2.0, 1.0);
    for (actual, expected) in [
        (weak_first, [0.0, 1.0, 0.0, -2.0, 0.0, 4.0]),
        (strong_first, [0.0, 0.5, 0.0, -0.25, 0.0, 0.125]),
    ] {
        for (value, target) in actual.into_iter().zip(expected) {
            check(value, target);
        }
    }
    check(weak_first[5] / strong_first[5], 32.0);
}
