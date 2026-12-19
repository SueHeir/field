use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

type Complex = (f64, f64);
type Matrix = [[Complex; 2]; 2];

fn add(a: Complex, b: Complex) -> Complex {
    (a.0 + b.0, a.1 + b.1)
}

fn sub(a: Complex, b: Complex) -> Complex {
    (a.0 - b.0, a.1 - b.1)
}

fn mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn scale(a: Complex, s: f64) -> Complex {
    (a.0 * s, a.1 * s)
}

fn div(a: Complex, b: Complex) -> Complex {
    scale(mul(a, (b.0, -b.1)), 1.0 / (b.0 * b.0 + b.1 * b.1))
}

fn generator(k: f64) -> Matrix {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 2,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        ..Default::default()
    });
    let mut owned = [None; 2];
    let nearest: Vec<_> = (0..mesh.n_cells_total())
        .map(|cell| {
            let site = usize::from(mesh.cell_centroid(cell)[0] >= 1.0);
            if mesh.is_local_cell(cell) {
                assert!(owned[site].replace(cell).is_none());
            }
            site
        })
        .collect();
    let owned = owned.map(|cell| cell.expect("missing owned site"));
    let mut a = [[(0.0, 0.0); 2]; 2];
    for column in 0..2 {
        let basis: Vec<_> = nearest
            .iter()
            .map(|&site| f64::from(site == column))
            .collect();
        let lap = two_point_laplacian(&mesh, &basis);
        for (row, cell) in owned.into_iter().enumerate() {
            a[row][column].0 = k * lap[cell];
        }
    }
    a[0][0].1 = 3.0;
    a[1][1].1 = -3.0;
    a
}

fn close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error < 1e-12,
        "got {actual}, expected {expected}, error {error}"
    );
}

#[test]
fn sampled_resolvent_peak_moves_from_split_to_center() {
    for (k, peak) in [(1.0, 2), (3.0, 0)] {
        let a = generator(k);
        let samples = [0.0, 1.0, 7.0_f64.sqrt(), 3.0, 4.0].map(|nu| {
            let p = sub((0.0, nu), a[0][0]);
            let q = scale(a[0][1], -1.0);
            let r = scale(a[1][0], -1.0);
            let s = sub((0.0, nu), a[1][1]);
            let det = sub(mul(p, s), mul(q, r));
            let left = div(sub(s, q), det);
            let right = div(sub(p, r), det);
            let mean = 0.5 * (left.0 + right.0);
            close(
                mean,
                18.0 * k / ((9.0 - nu * nu).powi(2) + 4.0 * k * k * nu * nu),
            );
            mean
        });
        for (i, value) in samples.into_iter().enumerate() {
            if i != peak {
                assert!(samples[peak] > value, "k={k}, samples={samples:?}");
            }
        }
    }
}

#[test]
fn critical_taylor_mean_matches_repeated_pole_envelope() {
    let a = generator(3.0);
    for t in [0.125, 0.25, 0.5, 1.0] {
        let mut term = [(1.0, 0.0); 2];
        let mut sum = term;
        for n in 1..48 {
            term = a.map(|row| {
                let product = add(mul(row[0], term[0]), mul(row[1], term[1]));
                scale(product, t / f64::from(n))
            });
            sum = [0, 1].map(|i| add(sum[i], term[i]));
        }
        let mean = scale(add(sum[0], sum[1]), 0.5);
        close(mean.0, (1.0 + 3.0 * t) * (-3.0 * t).exp());
        close(mean.1, 0.0);
    }
}
