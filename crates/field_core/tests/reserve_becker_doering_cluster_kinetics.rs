use field_core::{operators::face_divergence, StructuredMesh, UniformMesh, UniformMeshConfig};

fn raw_rates(currents: [f64; 4]) -> [f64; 5] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 5,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [5.0, 1.0, 1.0],
        ..Default::default()
    });
    let div = face_divergence(&mesh, |face| {
        let x = face.centroid[0];
        if face.area_normal[0] == 0.0 || !(1.0..=4.0).contains(&x) {
            return 0.0;
        }
        face.area_normal[0] * currents[x as usize - 1]
    });
    std::array::from_fn(|i| -div[mesh.idx(i, 0, 0)])
}

#[test]
fn closed_chain_conserves_mass_and_reduces_cluster_count() {
    let c = [2.0, 3.0, 1.0, 4.0, 2.0];
    let currents = std::array::from_fn(|i| (i + 1) as f64 * c[0] * c[i] - c[i + 1]);
    let mut rates = raw_rates(currents);
    rates[0] -= currents.iter().sum::<f64>();

    assert!(rates.iter().all(|r| r.is_finite()));
    assert_eq!(rates, [-45.0, -10.0, 9.0, -28.0, 30.0]);
    let mass_rate: f64 = rates
        .iter()
        .enumerate()
        .map(|(i, r)| (i + 1) as f64 * r)
        .sum();
    assert_eq!(mass_rate, 0.0);
    assert_eq!(rates.iter().sum::<f64>(), -44.0);
}

fn check_rates(actual: [f64; 5], expected: [f64; 5]) {
    for (i, (a, e)) in actual.into_iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (a - e).abs() <= 1e-13,
            "n={}: got {a}, expected {e}",
            i + 1
        );
    }
}

#[test]
fn fixed_monomer_and_absorbing_sink_give_steady_throughput_and_local_response() {
    let rates = |c: [f64; 5]| raw_rates(std::array::from_fn(|i| 2.0 * c[i] - c[i + 1]));
    let mut c = [2.0, 28.0 / 15.0, 24.0 / 15.0, 16.0 / 15.0, 0.0];
    // Iterating c_(n+1) = 2 c_n - J gives c5 = 2^4 c1 - (1 + 2 + 4 + 8) J.
    let throughput = 2.0_f64.powi(4) * c[0] / (1.0 + 2.0 + 4.0 + 8.0);
    let steady = rates(c);
    check_rates(steady, [-throughput, 0.0, 0.0, 0.0, throughput]);

    c[2] += 0.25;
    let perturbed = rates(c);
    let change = std::array::from_fn(|i| perturbed[i] - steady[i]);
    check_rates(change, [0.0, 0.25, -0.75, 0.5, 0.0]);
}
