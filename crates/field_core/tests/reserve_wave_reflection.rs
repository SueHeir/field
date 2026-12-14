use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn advance(
    mesh: &UniformMesh,
    prev: &[f64],
    now: &[f64],
    dt: f64,
    logical: impl Fn([f64; 3]) -> (usize, f64),
) -> Vec<f64> {
    let mut field = vec![0.0; mesh.n_cells_total()];
    let mut owned = Vec::new();
    for (c, value) in field.iter_mut().enumerate() {
        let (index, sign) = logical(mesh.cell_centroid(c));
        *value = sign * now[index];
        if mesh.is_local_cell(c) {
            owned.push((c, index));
        }
    }
    let lap = two_point_laplacian(mesh, &field);
    let mut next = vec![f64::NAN; now.len()];
    for (c, index) in owned {
        next[index] = 2.0 * now[index] - prev[index] + dt * dt * lap[c];
    }
    assert!(next.iter().all(|v| v.is_finite()));
    next
}

#[test]
fn odd_even_reflection_reverses_then_recovers_the_pulse() {
    fn g(j: i32) -> f64 {
        let value = match j.rem_euclid(14) {
            0 => 1.0,
            1 => -2.0,
            2 => 3.0,
            _ => 0.0,
        };
        if j.div_euclid(14).rem_euclid(2) == 0 {
            value
        } else {
            -value
        }
    }
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 7,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [7.0, 1.0, 1.0],
        ..Default::default()
    });
    let exact = |n: i32| (0..7).map(|i| g(i - n) - g(-1 - i - n)).collect::<Vec<_>>();
    let initial = exact(0);
    let mut prev = exact(-1);
    let mut now = initial.clone();
    for n in 1..=28 {
        let next = advance(&mesh, &prev, &now, 1.0, |[x, _, _]| {
            match x.floor() as i32 {
                -1 => (0, -1.0),
                7 => (6, 1.0),
                i => (i as usize, 1.0),
            }
        });
        assert_eq!(next, exact(n), "time {n}");
        if n == 14 {
            assert_eq!(next, initial.iter().map(|v| -v).collect::<Vec<_>>());
        }
        if n == 28 {
            assert_eq!(next, initial);
        }
        prev = now;
        now = next;
    }
}

#[test]
fn anisotropic_periodic_wave_conserves_pair_energy() {
    const DT: f64 = 0.5;
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 5,
        ny: 4,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [5.0, 8.0, 1.0],
        ..Default::default()
    });
    let mut prev = Vec::new();
    let mut now = Vec::new();
    for j in 0..4 {
        for i in 0..5 {
            now.push(((3 * i + 5 * j + i * j) % 7) as f64);
            prev.push(((2 * i + j * j) % 5) as f64);
        }
    }
    let energy = |a: &[f64], b: &[f64]| {
        let mut sum = 0.0;
        for j in 0..4 {
            for i in 0..5 {
                let c = 5 * j + i;
                sum += ((b[c] - a[c]) / DT).powi(2);
                for (neighbor, h) in [(5 * j + (i + 1) % 5, 1.0), (5 * ((j + 1) % 4) + i, 2.0)] {
                    sum += (a[neighbor] - a[c]) * (b[neighbor] - b[c]) / (h * h);
                }
            }
        }
        sum
    };
    let initial = energy(&prev, &now);
    assert!(initial.is_finite() && initial > 0.0);
    for step in 1..=8 {
        let next = advance(&mesh, &prev, &now, DT, |[x, y, _]| {
            let i = (x.floor() as i32).rem_euclid(5) as usize;
            let j = ((y / 2.0).floor() as i32).rem_euclid(4) as usize;
            (5 * j + i, 1.0)
        });
        let actual = energy(&now, &next);
        assert!(
            actual.is_finite() && (actual - initial).abs() <= 1e-12,
            "step {step}: energy {actual}, expected {initial}"
        );
        prev = now;
        now = next;
    }
}
