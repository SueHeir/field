use field_core::{face_divergence, StructuredMesh, UniformMesh, UniformMeshConfig};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn solve(mut a: Vec<Vec<f64>>, mut rhs: Vec<f64>) -> Vec<f64> {
    let n = rhs.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap();
        a.swap(col, pivot);
        rhs.swap(col, pivot);
        let scale = a[col][col];
        assert!(scale.is_finite() && scale != 0.0, "invalid pivot at {col}");
        for x in &mut a[col][col..] {
            *x /= scale;
        }
        rhs[col] /= scale;
        let pivot_row = a[col].clone();
        for (i, row) in a.iter_mut().enumerate() {
            if i == col {
                continue;
            }
            let factor = row[col];
            for j in col..n {
                row[j] -= factor * pivot_row[j];
            }
            rhs[i] -= factor * rhs[col];
        }
    }
    rhs
}

fn stationary(k: usize, birth: impl Fn(usize) -> f64, death: impl Fn(usize) -> f64) -> Vec<f64> {
    let n = k + 1;
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: n,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [n as f64, 1.0, 1.0],
        ..Default::default()
    });
    let balance = |p: &[f64]| {
        face_divergence(&mesh, |face| {
            let nx = face.area_normal[0];
            let j = face.centroid[0] as usize;
            if nx == 0.0 || j == 0 || j > k {
                return 0.0;
            }
            let i = j - 1;
            (birth(i) * p[i] - death(j) * p[j]) * nx
        })
    };
    let mut a = vec![vec![0.0; n]; n];
    for col in 0..n {
        let mut basis = vec![0.0; n];
        basis[col] = 1.0;
        let div = balance(&basis);
        for (i, row) in a.iter_mut().enumerate() {
            row[col] = div[mesh.idx(i, 0, 0)];
        }
    }
    a[k].fill(1.0);
    let mut rhs = vec![0.0; n];
    rhs[k] = 1.0;
    let p = solve(a, rhs);
    close(p.iter().sum(), 1.0);
    let residual = balance(&p);
    for i in 0..n {
        close(residual[mesh.idx(i, 0, 0)], 0.0);
    }
    p
}

#[test]
fn mm2_5_waiting_given_admission() {
    let p = stationary(5, |_| 3.0, |i| 2.0 * i.min(2) as f64);
    for (i, weight) in [512, 768, 576, 432, 324, 243].into_iter().enumerate() {
        close(p[i], weight as f64 / 2855.0);
    }
    let admitted = p[..5].iter().sum::<f64>();
    let waiting = p[2..5].iter().sum::<f64>();
    close(waiting / admitted, 333.0 / 653.0);
}

#[test]
fn engset_attempt_blocking_is_below_time_congestion() {
    let attempts = |i: usize| (7 - i) as f64;
    let p = stationary(3, attempts, |i| 2.0 * i as f64);
    for (i, weight) in [8, 28, 42, 35].into_iter().enumerate() {
        close(p[i], weight as f64 / 113.0);
    }
    let total = p
        .iter()
        .enumerate()
        .map(|(i, prob)| attempts(i) * prob)
        .sum::<f64>();
    let blocking = attempts(3) * p[3] / total;
    close(blocking, 10.0 / 41.0);
    assert!(blocking < p[3]);
}
