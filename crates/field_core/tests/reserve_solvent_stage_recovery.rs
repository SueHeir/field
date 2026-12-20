use field_core::{face_divergence, StructuredMesh, UniformMesh, UniformMeshConfig};

#[track_caller]
fn check(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn stages(n: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: n,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [n as f64, 1.0, 1.0],
        ..Default::default()
    })
}

fn divergence<const N: usize>(mesh: &UniformMesh, flux: impl Fn(usize) -> f64) -> [f64; N] {
    let div = face_divergence(mesh, |face| {
        let area = face.area_normal[0];
        if area == 0.0 {
            return 0.0;
        }
        area * flux(face.centroid[0].round() as usize)
    });
    std::array::from_fn(|i| div[mesh.idx(i, 0, 0)])
}

fn solve<const N: usize>(residual: impl Fn([f64; N]) -> [f64; N]) -> [f64; N] {
    let offset = residual([0.0; N]);
    let mut rhs = offset.map(|r| -r);
    let mut a = [[0.0; N]; N];
    for j in 0..N {
        let mut basis = [0.0; N];
        basis[j] = 1.0;
        let column = residual(basis);
        for i in 0..N {
            a[i][j] = column[i] - offset[i];
        }
    }

    for k in 0..N {
        let pivot = a[k][k];
        assert!(pivot > 0.0, "invalid stage pivot {k}: {pivot}");
        for entry in &mut a[k] {
            *entry /= pivot;
        }
        rhs[k] /= pivot;
        let row = a[k];
        for i in 0..N {
            if i == k {
                continue;
            }
            let factor = a[i][k];
            for (entry, value) in a[i].iter_mut().zip(row) {
                *entry -= factor * value;
            }
            rhs[i] -= factor * rhs[k];
        }
    }
    for r in residual(rhs) {
        check(r, 0.0);
    }
    rhs
}

fn countercurrent<const N: usize>() {
    let mesh = stages(N);
    for e in [0.5_f64, 1.0, 2.0] {
        let x = solve::<N>(|x| {
            divergence(&mesh, |i| {
                let left = if i == 0 { 1.0 } else { x[i - 1] };
                let right = if i == N { 0.0 } else { x[i] };
                left - e * right
            })
        });
        let raffinate = 1.0 / (0..=N).map(|k| e.powi(k as i32)).sum::<f64>();
        check(x[N - 1], raffinate);
        check(e * x[0], 1.0 - raffinate);
    }
}

#[test]
fn countercurrent_recovery_matches_geometric_sum() {
    countercurrent::<3>();
    countercurrent::<6>();
}

#[test]
fn crosscurrent_recovery_matches_product_and_favors_equal_allocation() {
    let mesh = stages(4);
    let recovery = |e: [f64; 4]| {
        let x = solve::<4>(|x| {
            let div = divergence::<4>(&mesh, |i| if i == 0 { 1.0 } else { x[i - 1] });
            std::array::from_fn(|i| div[i] + e[i] * x[i])
        });
        let raffinate = e.iter().map(|v| 1.0 / (1.0 + v)).product::<f64>();
        let extracted = e.iter().zip(x).map(|(v, c)| v * c).sum::<f64>();
        check(x[3], raffinate);
        check(extracted, 1.0 - raffinate);
        extracted
    };
    let equal = recovery([1.0; 4]);
    let unequal = recovery([0.25, 0.75, 1.25, 1.75]);
    assert!(equal > unequal, "equal={equal}, unequal={unequal}");
}
