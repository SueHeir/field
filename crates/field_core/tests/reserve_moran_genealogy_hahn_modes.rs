use field_core::{operators::face_divergence, StructuredMesh, UniformMesh, UniformMeshConfig};

fn line() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: 9,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [9.0, 1.0, 1.0],
        ..Default::default()
    })
}

fn divergence(mesh: &UniformMesh, p: &[i64; 9], a: i64, b: i64) -> [f64; 9] {
    let div = face_divergence(mesh, |f| {
        let x = f.centroid[0];
        if f.area_normal[0] == 0.0 || !(1.0..=8.0).contains(&x) {
            return 0.0;
        }
        let j = x as usize;
        let right = j as i64;
        let left = right - 1;
        let up = (8 - left) * (left + a);
        let down = right * (8 - right + b);
        f.area_normal[0] * (up * p[j - 1] - down * p[j]) as f64
    });
    std::array::from_fn(|i| div[mesh.idx(i, 0, 0)])
}

fn step(mesh: &UniformMesh, p: &[i64; 9], a: i64, b: i64, t: u32) -> [i64; 9] {
    let div = divergence(mesh, p, a, b);
    let mass = 64_i64.pow(t);
    let next = std::array::from_fn(|i| {
        let value = (64 * p[i]) as f64 - div[i];
        assert!(
            value.is_finite() && (0.0..=mass as f64).contains(&value) && value.fract() == 0.0,
            "step {t}, state {i}: {value}"
        );
        value as i64
    });
    assert_eq!(next.iter().sum::<i64>(), mass, "step {t}");
    next
}

fn choose(n: usize, k: usize) -> i64 {
    (1..=k).fold(1, |c, r| c * (n + 1 - r) as i64 / r as i64)
}

#[test]
fn neutral_binomial_moments_follow_ancestral_coalescence() {
    let mesh = line();
    let mut p = [0; 9];
    p[3] = 1;
    let mut expected = [1_i64, 3, 3, 1, 0, 0, 0, 0, 0];
    for t in 1..=5 {
        p = step(&mesh, &p, 0, 0, t);
        for k in (1..=8).rev() {
            let r = k as i64;
            expected[k] = (64 - r * (r - 1)) * expected[k] + (r - 1) * (9 - r) * expected[k - 1];
        }
        expected[0] *= 64;
        let moments: [i64; 9] = std::array::from_fn(|k| (k..=8).map(|i| choose(i, k) * p[i]).sum());
        assert_eq!(moments, expected, "step {t}");
    }
    assert_eq!(
        expected,
        [
            1_073_741_824,
            3_221_225_472,
            4_403_292_912,
            3_576_481_504,
            1_843_724_640,
            597_348_480,
            113_414_400,
            10_627_200,
            302_400
        ]
    );
}

#[test]
fn mutation_preserves_beta_binomial_weights_and_scales_quadratic_hahn_mode() {
    let mesh = line();
    let stationary = std::array::from_fn(|i| (i + 1) as i64 * choose(10 - i, 2));
    assert_eq!(stationary.iter().sum::<i64>(), 495);
    assert_eq!(divergence(&mesh, &stationary, 2, 3), [0.0; 9]);

    let hahn = |p: &[i64; 9]| {
        p.iter()
            .enumerate()
            .map(|(i, weight)| {
                let i = i as i64;
                (i * i - 7 * i + 8) * weight
            })
            .sum::<i64>()
    };
    let mut p = [0; 9];
    p[6] = 1;
    assert_eq!(hahn(&p), 2);
    for t in 1..=4 {
        p = step(&mesh, &p, 2, 3, t);
        assert_eq!(hahn(&p), 2 * 52_i64.pow(t), "step {t}");
    }
    assert_eq!(hahn(&p), 14_623_232);
}
