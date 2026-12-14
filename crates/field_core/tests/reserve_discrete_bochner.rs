use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

const H: [f64; 3] = [0.5, 1.0, 2.0];
type Site = [i32; 3];

fn gamma(mesh: &UniformMesh, u: &[f64], v: &[f64]) -> Vec<f64> {
    let uv: Vec<_> = u.iter().zip(v).map(|(x, y)| x * y).collect();
    let luv = two_point_laplacian(mesh, &uv);
    let lu = two_point_laplacian(mesh, u);
    let lv = two_point_laplacian(mesh, v);
    (0..u.len())
        .map(|c| (luv[c] - u[c] * lv[c] - v[c] * lu[c]) / 2.0)
        .collect()
}

fn check_gamma2(field: impl Fn([f64; 3], Site) -> f64, expected: impl Fn(Site) -> f64) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 7,
        ny: 7,
        nz: 7,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: H.map(|h| 7.0 * h),
        ..Default::default()
    });
    let mut interior = Vec::new();
    let u: Vec<_> = (0..mesh.n_cells_total())
        .map(|c| {
            let x = mesh.cell_centroid(c);
            let p: Site = std::array::from_fn(|d| (x[d] / H[d]).floor() as i32);
            if mesh.is_local_cell(c) && p.iter().all(|i| (2..=4).contains(i)) {
                interior.push((c, p));
            }
            field(x, p)
        })
        .collect();
    assert_eq!(interior.len(), 27);

    let lu = two_point_laplacian(&mesh, &u);
    let lg = two_point_laplacian(&mesh, &gamma(&mesh, &u, &u));
    let g = gamma(&mesh, &u, &lu);
    for (c, p) in interior {
        let actual = lg[c] / 2.0 - g[c];
        let want = expected(p);
        assert!(want.is_finite() && want > 0.0, "{p:?}: expected {want}");
        assert!(
            actual.is_finite() && actual > 0.0 && (actual - want).abs() <= 1e-10,
            "{p:?}: Gamma2 = {actual}, expected {want}"
        );
    }
}

#[test]
fn quadratic_matches_squared_hessian_norm() {
    check_gamma2(|[x, y, z], _| x * x + 2.0 * x * y - 3.0 * y * z, |_| 30.0);
}

fn pattern([i, j, k]: Site) -> f64 {
    (3 * i + 5 * j + 7 * k + i * j).rem_euclid(11) as f64
}

#[test]
fn lattice_matches_ordered_signed_second_differences() {
    let steps = [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)];
    check_gamma2(
        |_, p| pattern(p),
        |p| {
            let mut sum = 0.0;
            for (a, da) in steps {
                let mut pa = p;
                pa[a] += da;
                for (b, db) in steps {
                    let mut pb = p;
                    pb[b] += db;
                    let mut pab = pa;
                    pab[b] += db;
                    let diff = pattern(pab) - pattern(pa) - pattern(pb) + pattern(p);
                    sum += diff.powi(2) / (4.0 * H[a].powi(2) * H[b].powi(2));
                }
            }
            sum
        },
    );
}
