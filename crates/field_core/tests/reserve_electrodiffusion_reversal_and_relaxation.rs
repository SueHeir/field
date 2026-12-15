use field_core::operators::face_divergence;
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::LN_2;

fn chain(nx: usize) -> UniformMesh {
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

fn bernoulli(d: f64) -> f64 {
    if d == 0.0 {
        1.0
    } else {
        d / d.exp_m1()
    }
}

fn divergence<const N: usize>(
    mesh: &UniformMesh,
    v: [f64; N],
    c: [f64; N],
    permeability: f64,
) -> [f64; N] {
    let div = face_divergence(mesh, |face| {
        if face.area_normal[0] == 0.0
            || !mesh.is_local_cell(face.owner)
            || !mesh.is_local_cell(face.other)
        {
            return 0.0;
        }
        let i = mesh.cell_centroid(face.owner)[0] as usize;
        let j = mesh.cell_centroid(face.other)[0] as usize;
        let d = v[j] - v[i];
        permeability * (bernoulli(d) * c[i] - bernoulli(-d) * c[j])
    });
    std::array::from_fn(|i| div[mesh.idx(i, 0, 0)])
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn goldman_reversal_balances_opposing_species_fluxes() {
    let mesh = chain(2);
    let species = |d| {
        let v = [0.0, d];
        (
            divergence(&mesh, v, [4.0, 1.0], 2.0),
            divergence(&mesh, v, [1.0, 6.0], 1.0),
        )
    };

    let d = ((2.0_f64 * 4.0 + 1.0) / (2.0 * 1.0 + 6.0)).ln();
    let (first, second) = species(d);
    for (i, expected) in [46.0 * d, -46.0 * d].into_iter().enumerate() {
        check(first[i], expected);
        check(second[i], -expected);
        check(first[i] + second[i], 0.0);
    }

    for (voltage, sign) in [(0.0, 1.0), (LN_2, -1.0)] {
        let (a, b) = species(voltage);
        let total = a[0] + b[0];
        assert!(
            total.is_finite() && sign * total > 0.0,
            "left total {total} at d={voltage}"
        );
    }
}

#[test]
fn reflecting_chain_preserves_equilibrium_and_dissipates_free_energy() {
    let mesh = chain(5);
    let v = [0.0, LN_2, 2.0 * LN_2, 2.0 * LN_2, LN_2];
    for value in divergence(&mesh, v, v.map(|x| (-x).exp()), 1.0) {
        check(value, 0.0);
    }

    let c = [1.0, 3.0, 2.0, 1.0, 4.0];
    let r = divergence(&mesh, v, c, 1.0).map(|x| -x);
    check(r.iter().sum(), 0.0);

    let activity: [f64; 5] = std::array::from_fn(|i| c[i] * v[i].exp());
    let rate: f64 = r.iter().zip(activity).map(|(ri, a)| ri * a.ln()).sum();

    // Integrals of exp(V) along the four piecewise-linear unit intervals.
    let resistance = [1.0 / LN_2, 2.0 / LN_2, 4.0, 2.0 / LN_2];
    let expected = -activity
        .windows(2)
        .zip(resistance)
        .map(|(a, res)| (a[1] - a[0]) * (a[1].ln() - a[0].ln()) / res)
        .sum::<f64>();
    check(rate, expected);
    assert!(rate < 0.0, "free energy rate {rate}");
}
