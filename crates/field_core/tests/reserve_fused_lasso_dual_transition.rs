use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

const Y: [f64; 7] = [0.0, 1.0, 6.0, 6.0, -3.0, 2.0, 2.0];

fn close(actual: f64, expected: f64) {
    let error = (actual - expected).abs();
    assert!(
        error.is_finite() && error <= 1e-10,
        "{actual} != {expected}"
    );
}

fn dual_hessian() -> [[f64; 6]; 6] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 6,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [6.0, 1.0, 1.0],
        ..Default::default()
    });
    let cells = 0..mesh.n_cells_total();
    let mut owned: Vec<_> = cells.clone().filter(|&c| mesh.is_local_cell(c)).collect();
    owned.sort_by_key(|&c| mesh.cell_centroid(c)[0].floor() as usize);
    assert_eq!(owned.len(), 6);
    let mut h = [[0.0; 6]; 6];
    for j in 0..6 {
        // Depending only on x extends the basis through transverse ghosts.
        let basis: Vec<_> = cells
            .clone()
            .map(|c| f64::from(mesh.cell_centroid(c)[0].floor() == j as f64))
            .collect();
        let lap = two_point_laplacian(&mesh, &basis);
        for (row, &c) in h.iter_mut().zip(&owned) {
            row[j] = -lap[c];
        }
    }
    h
}

fn projected_dual(lambda: f64) -> ([f64; 7], [f64; 6]) {
    let h = dual_hessian();
    let mut p = [0.0; 6];
    for _ in 0..800 {
        p = std::array::from_fn(|i| {
            let hp = h[i].iter().zip(p).map(|(a, b)| a * b).sum::<f64>();
            let dy = Y[i + 1] - Y[i];
            (p[i] + (dy - hp) / 4.0).clamp(-lambda, lambda)
        });
    }
    let mut padded = [0.0; 8];
    padded[1..7].copy_from_slice(&p);
    let u = std::array::from_fn(|i| Y[i] + padded[i + 1] - padded[i]);
    (u, p)
}

fn objective(u: &[f64; 7], lambda: f64) -> f64 {
    let residual = u.iter().zip(Y).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    let variation = u.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f64>();
    0.5 * residual + lambda * variation
}

fn primal_oracle(lambda: f64) -> ([f64; 7], f64) {
    (0..3_usize.pow(6))
        .filter_map(|mut code| {
            let mut signs = [0.0; 8];
            for sign in &mut signs[1..7] {
                *sign = (code % 3) as f64 - 1.0;
                code /= 3;
            }
            let mut u = [0.0; 7];
            let mut start = 0;
            for end in 1..=7 {
                if end == 7 || signs[end] != 0.0 {
                    let sum = Y[start..end].iter().sum::<f64>();
                    let level = (sum + lambda * (signs[end] - signs[start])) / (end - start) as f64;
                    if start > 0 && signs[start] * (level - u[start - 1]) <= 0.0 {
                        return None;
                    }
                    u[start..end].fill(level);
                    start = end;
                }
            }
            Some((u, objective(&u, lambda)))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("at least the constant pattern is feasible")
}

#[test]
fn projected_dual_matches_exhaustive_primal_minimum() {
    let lambda = 1.5;
    let (expected, minimum) = primal_oracle(lambda);
    let (u, _) = projected_dual(lambda);
    for (value, target) in u.into_iter().zip(expected) {
        close(value, target);
    }
    close(objective(&u, lambda), minimum);
}

#[test]
fn centered_prefixes_locate_the_last_fusion() {
    let mean = Y.iter().sum::<f64>() / Y.len() as f64;
    let prefixes: [f64; 6] = std::array::from_fn(|i| Y[..=i].iter().map(|y| mean - y).sum());
    let threshold = prefixes.iter().map(|p| p.abs()).fold(0.0, f64::max);
    close(threshold, 5.0);
    for lambda in [5.0, 5.25] {
        let (u, p) = projected_dual(lambda);
        for value in u {
            close(value, mean);
        }
        for (value, prefix) in p.into_iter().zip(prefixes) {
            close(value, prefix);
        }
    }

    let lambda = 4.75;
    let left = (Y[..4].iter().sum::<f64>() - lambda) / 4.0;
    let right = (Y[4..].iter().sum::<f64>() + lambda) / 3.0;
    close(left, 33.0 / 16.0);
    close(right, 23.0 / 12.0);
    let (u, _) = projected_dual(lambda);
    for (i, value) in u.into_iter().enumerate() {
        close(value, if i < 4 { left } else { right });
    }
    assert!(u[3] > u[4]);
}
