use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn line(nx: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, 1.0, 1.0],
        ..Default::default()
    })
}

fn advance(mesh: &UniformMesh, u: &mut [f64], left: f64, right: f64) {
    let site = |c| mesh.cell_centroid(c)[0].floor() as isize;
    let field: Vec<_> = (0..mesh.n_cells_total())
        .map(|c| match site(c) {
            -1 => left,
            i if i == u.len() as isize => right,
            i => u[i as usize],
        })
        .collect();
    for (c, lap) in two_point_laplacian(mesh, &field).into_iter().enumerate() {
        if mesh.is_local_cell(c) {
            u[site(c) as usize] += 0.5 * lap;
        }
    }
}

fn binom(n: usize, k: usize) -> u32 {
    (1..=k).fold(1, |v, r| v * (n + 1 - r) as u32 / r as u32)
}

#[test]
fn delayed_shared_ghost_matches_seven_site_winding_counts() {
    let mesh = line(6);
    let mut u = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut hidden = 0.0;
    for n in 1..=20 {
        let next_hidden = 0.5 * (u[0] + u[5]);
        advance(&mesh, &mut u, hidden, hidden);
        hidden = next_hidden;
        for (i, &value) in u.iter().enumerate() {
            let paths: u32 = (0..=n)
                .filter(|&k| (2 * k) % 7 == (n + i) % 7)
                .map(|k| binom(n, k))
                .sum();
            assert_eq!(
                value,
                f64::from(paths) / f64::from(1u32 << n),
                "step {n}, site {i}"
            );
        }
        assert_eq!(u.iter().sum::<f64>() + hidden, 1.0, "step {n}");
    }
}

fn exterior(history: &[f64]) -> f64 {
    let n = history.len();
    (1..=n)
        .step_by(2)
        .map(|lag| {
            let k = lag / 2;
            let catalan = binom(2 * k, k) / (k + 1) as u32;
            f64::from(catalan) * history[n - lag] / f64::from(1u32 << lag)
        })
        .sum()
}

#[test]
fn separate_catalan_histories_match_infinite_line_kernel() {
    let mesh = line(5);
    let initial = [2.0, -1.0, 0.0, 3.0, -2.0];
    let mut u = initial;
    let mut left = Vec::new();
    let mut right = Vec::new();
    for n in 1..=20 {
        let ghosts = (exterior(&left), exterior(&right));
        left.push(u[0]);
        right.push(u[4]);
        advance(&mesh, &mut u, ghosts.0, ghosts.1);
        for (i, &value) in u.iter().enumerate() {
            let mut expected = 0.0;
            for (j, &weight) in initial.iter().enumerate() {
                let Some(twice_k) = (n + i).checked_sub(j) else {
                    continue;
                };
                if twice_k <= 2 * n && twice_k % 2 == 0 {
                    expected += weight * f64::from(binom(n, twice_k / 2));
                }
            }
            assert_eq!(value, expected / f64::from(1u32 << n), "step {n}, site {i}");
        }
    }
}
