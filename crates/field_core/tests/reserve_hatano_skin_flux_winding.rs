use field_core::{
    face_divergence, two_point_laplacian, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig,
};
use std::{
    array::from_fn,
    f64::consts::{PI, TAU},
};

fn chain(n: usize) -> UniformMesh {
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

fn apply<const N: usize>(mesh: &UniformMesh, x: &[f64; N], left: f64, right: f64) -> [f64; N] {
    let mut u = vec![0.0; mesh.n_cells_total()];
    for (i, value) in [left].iter().chain(x).chain(&[right]).enumerate() {
        for j in 0..3 {
            for k in 0..3 {
                u[mesh.idx_raw(i, j, k)] = *value;
            }
        }
    }
    let lap = two_point_laplacian(mesh, &u);
    let div = face_divergence(mesh, |f| f.area_normal[0] * (u[f.owner] + u[f.other]) / 2.0);
    from_fn(|i| {
        let c = mesh.idx(i, 0, 0);
        let h = 2.5 * (lap[c] + 2.0 * u[c]) - 3.0 * div[c];
        assert!(h.is_finite(), "nonfinite H at site {i}");
        h
    })
}

fn basis<const N: usize>(i: usize) -> [f64; N] {
    let mut x = [0.0; N];
    x[i] = 1.0;
    x
}

fn dot(a: &[f64; 7], b: &[f64; 7]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn check(actual: f64, expected: f64, context: std::fmt::Arguments<'_>) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12,
        "{context}: got {actual}, expected {expected}"
    );
}

#[test]
fn open_chain_skin_modes_are_biorthogonal() {
    let mesh = chain(7);
    let columns: [[f64; 7]; 7] = from_fn(|i| apply(&mesh, &basis(i), 0.0, 0.0));
    let angle = |m: usize| PI * m as f64 / 8.0;
    let rights: [[f64; 7]; 7] = from_fn(|n| {
        from_fn(|i| 2.0_f64.powi(i as i32 - 6) * (angle(n + 1) * (i + 1) as f64).sin())
    });
    for m in 1..=7 {
        let lambda = 4.0 * angle(m).cos();
        let left = from_fn(|i| 2.0_f64.powi(-(i as i32)) * (angle(m) * (i + 1) as f64).sin());
        let right = &rights[m - 1];
        let hr = apply(&mesh, right, 0.0, 0.0);
        for (i, column) in columns.iter().enumerate() {
            check(
                hr[i],
                lambda * right[i],
                format_args!("right mode {m}, index {i}"),
            );
            check(
                dot(column, &left),
                lambda * left[i],
                format_args!("transpose mode {m}, index {i}"),
            );
        }
        for (n, r) in rights.iter().enumerate() {
            check(
                dot(&left, r),
                if m == n + 1 { 1.0 / 16.0 } else { 0.0 },
                format_args!("overlap {m}, {}", n + 1),
            );
        }
    }
}

type Complex = (f64, f64);

fn determinant(columns: &[[Complex; 5]; 5]) -> Complex {
    fn expand(
        columns: &[[Complex; 5]; 5],
        rows: &mut [usize; 5],
        col: usize,
        product: Complex,
    ) -> Complex {
        if col == 5 {
            return product;
        }
        let mut sum = (0.0, 0.0);
        for i in col..5 {
            rows.swap(col, i);
            let sign = if i == col { 1.0 } else { -1.0 };
            let (a, b) = product;
            let (c, d) = columns[col][rows[col]];
            let term = expand(
                columns,
                rows,
                col + 1,
                (sign * (a * c - b * d), sign * (a * d + b * c)),
            );
            sum.0 += term.0;
            sum.1 += term.1;
            rows.swap(col, i);
        }
        sum
    }
    expand(columns, &mut [0, 1, 2, 3, 4], 0, (1.0, 0.0))
}

#[test]
fn twisted_chain_determinant_winds_once_clockwise() {
    let mesh = chain(5);
    let mut previous: Option<Complex> = None;
    let mut winding = 0.0;
    for k in 0..=16 {
        let (s, c) = (TAU * k as f64 / 16.0).sin_cos();
        let columns = from_fn(|i| {
            let x = basis::<5>(i);
            let re = apply(&mesh, &x, c * x[4], c * x[0]);
            let im = apply(&mesh, &[0.0; 5], -s * x[4], s * x[0]);
            from_fn(|j| (re[j], im[j]))
        });
        let (re, im) = determinant(&columns);
        let error = (re - 1025.0 * c).hypot(im + 1023.0 * s);
        assert!(
            error.is_finite() && error <= 2e-10,
            "k={k}: det=({re},{im}), error={error}"
        );
        if let Some((a, b)) = previous {
            winding += (a * im - b * re).atan2(a * re + b * im);
        }
        previous = Some((re, im));
    }
    check(
        winding,
        -TAU,
        format_args!("accumulated determinant argument"),
    );
}
