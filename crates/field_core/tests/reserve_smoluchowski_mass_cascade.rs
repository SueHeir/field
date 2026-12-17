use field_core::{operators::face_divergence, StructuredMesh, UniformMesh, UniformMeshConfig};

const N: usize = 10;

fn mass_rates(currents: &[f64; N + 1]) -> [f64; N] {
    assert_eq!(currents[0], 0.0);
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: N,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [N as f64, 1.0, 1.0],
        ..Default::default()
    });
    let div = face_divergence(&mesh, |face| {
        if face.area_normal[0] == 0.0 {
            return 0.0;
        }
        face.area_normal[0] * currents[face.centroid[0] as usize]
    });
    std::array::from_fn(|i| -div[mesh.idx(i, 0, 0)])
}

#[test]
fn constant_kernel_matches_monodisperse_derivative_and_outflow() {
    for t in [0.5_f64, 2.0] {
        let ratio = t / (1.0 + t);
        let c = |i: usize| ratio.powi(i as i32 - 1) / (1.0 + t).powi(2);
        let currents = std::array::from_fn(|k| {
            (1..=k)
                .map(|i| {
                    // Sum c_j from j = k - i + 1 to infinity, not just through N.
                    let tail = c(k - i + 1) / (1.0 - ratio);
                    i as f64 * c(i) * 2.0 * tail
                })
                .sum()
        });
        let rates = mass_rates(&currents);
        for (i, &rate) in rates.iter().enumerate() {
            let k = (i + 1) as i32;
            let density = t.powi(k - 1) / (1.0 + t).powi(k + 1);
            let expected = k as f64 * density * ((k - 1) as f64 / t - (k + 1) as f64 / (1.0 + t));
            assert!(
                (rate - expected).abs() < 1e-14,
                "t={t}, k={k}: got {rate}, expected {expected}"
            );
        }
        let loss = -rates.iter().sum::<f64>();
        assert!(
            loss > 0.0 && (loss - currents[N]).abs() < 1e-14,
            "t={t}: loss={loss}, J_N={}",
            currents[N]
        );
    }
}

#[test]
fn product_kernel_matches_unordered_collisions_and_second_moment_growth() {
    let support = [(1_usize, 0.5), (2, 0.125), (4, 0.25), (5, 0.0625)];
    let currents = std::array::from_fn(|k| {
        let mut current = 0.0;
        for &(i, ci) in &support {
            if i <= k {
                for &(j, cj) in &support {
                    if j > k - i {
                        current += i as f64 * ci * (i * j) as f64 * cj;
                    }
                }
            }
        }
        current
    });
    let rates = mass_rates(&currents);

    let mut dc = [0.0; N + 1];
    for (a, &(i, ci)) in support.iter().enumerate() {
        for &(j, cj) in &support[a..] {
            let weight = if i == j { 0.5 } else { 1.0 };
            let events = weight * (i * j) as f64 * ci * cj;
            dc[i] -= events;
            dc[j] -= events;
            dc[i + j] += events;
        }
    }
    let mut dm2 = 0.0;
    for (i, &rate) in rates.iter().enumerate() {
        let k = i + 1;
        assert_eq!(rate, k as f64 * dc[k], "k={k}");
        dm2 += k as f64 * rate;
    }
    let m2: f64 = support.iter().map(|&(i, ci)| (i * i) as f64 * ci).sum();
    assert_eq!(currents[N], 0.0);
    assert_eq!(rates.iter().sum::<f64>(), 0.0);
    assert_eq!(dm2, m2 * m2);
}
