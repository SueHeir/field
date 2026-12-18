use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn plane(size: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: size,
        ny: size,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [size as f64, size as f64, 1.0],
        ..Default::default()
    })
}

fn step<const N: usize>(mesh: &UniformMesh, counts: &mut [[f64; N]; N]) {
    let mut u = vec![0.0; mesh.n_cells_total()];
    let mut owned = Vec::with_capacity(N * N);
    for (c, value) in u.iter_mut().enumerate() {
        let [x, y, _] = mesh.cell_centroid(c);
        if (0.0..N as f64).contains(&x) && (0.0..N as f64).contains(&y) {
            let (i, j) = (x as usize, y as usize);
            // The owned layer and both z ghosts share the same plane value.
            *value = counts[i][j];
            if mesh.is_local_cell(c) {
                owned.push((c, i, j));
            }
        }
    }
    assert_eq!(owned.len(), N * N);
    let lap = two_point_laplacian(mesh, &u);
    for (c, i, j) in owned {
        counts[i][j] = 4.0 * u[c] + lap[c];
        assert!(counts[i][j].is_finite(), "nonfinite count at ({i},{j})");
    }
}

fn binom(n: i32, k: i32) -> i32 {
    (1..=k).fold(1, |v, r| v * (n - r + 1) / r)
}

fn free_walks(n: i32, x: i32, y: i32) -> i32 {
    let b = |d: i32| {
        if d.abs() > n || (n + d) % 2 != 0 {
            0
        } else {
            binom(n, (n + d) / 2)
        }
    };
    b(x + y) * b(x - y)
}

#[test]
fn diagonal_killing_matches_reflection() {
    let mesh = plane(23);
    let mut counts = [[0.0; 23]; 23];
    counts[10][13] = 1.0;
    for n in 1..=9 {
        step(&mesh, &mut counts);
        for (i, row) in counts.iter_mut().enumerate() {
            row[..=i].fill(0.0);
            for (j, &actual) in row.iter().enumerate().skip(i + 1) {
                let (x, y) = (i as i32, j as i32);
                let expected = free_walks(n, x - 10, y - 13) - free_walks(n, x - 13, y - 10);
                assert_eq!(actual, f64::from(expected), "n={n}, ({i},{j})");
            }
        }
    }
    assert_eq!(counts.iter().flatten().sum::<f64>(), 172_032.0);
}

#[test]
fn quadrant_returns_match_catalan_products() {
    let mesh = plane(13);
    let mut counts = [[0.0; 13]; 13];
    counts[0][0] = 1.0;
    let catalan = |k| binom(2 * k, k) / (k + 1);
    for n in 1..=12 {
        step(&mesh, &mut counts);
        let k = n / 2;
        let expected = if n % 2 == 0 {
            catalan(k) * catalan(k + 1)
        } else {
            0
        };
        assert_eq!(counts[0][0], f64::from(expected), "n={n}");
    }
    assert_eq!(counts[0][0], 56_628.0);
}
