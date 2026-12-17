use field_core::{
    verify::volume_integral, FvMesh, MeshHierarchy, StructuredMesh, UniformMesh, UniformMeshConfig,
};

const X: [f64; 5] = [0., 1., 4., 6., 8.];
const Y: [f64; 5] = [0., 2., 3., 4., 8.];

fn hierarchy() -> MeshHierarchy {
    let config = UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 4,
        ng: 1,
        bounds_lo: [0.; 3],
        bounds_hi: [8., 8., 4.],
        x_edges: Some(X.to_vec()),
        y_edges: Some(Y.to_vec()),
        z_edges: None,
    };
    MeshHierarchy::from_base(&config, 2)
}

fn cells(n: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    (0..n).flat_map(move |i| (0..n).flat_map(move |j| (0..n).map(move |k| (i, j, k))))
}

fn volume(i: usize, j: usize) -> f64 {
    (X[i + 1] - X[i]) * (Y[j + 1] - Y[j])
}

fn q_weight(i: usize, j: usize, k: usize) -> usize {
    1 + i + 2 * j + k
}

struct Density {
    fine: Vec<f64>,
    coarse: Vec<f64>,
    normalizer: f64,
}

fn density(h: &MeshHierarchy, weight: impl Fn(usize, usize, usize) -> usize) -> Density {
    let mesh = h.finest();
    let mut fine = vec![f64::NAN; mesh.n_cells_total()];
    let normalizer: f64 = cells(4)
        .map(|(i, j, k)| weight(i, j, k) as f64 * volume(i, j))
        .sum();
    for (i, j, k) in cells(4) {
        fine[mesh.idx(i, j, k)] = weight(i, j, k) as f64 / normalizer;
    }
    let mut coarse = vec![f64::NAN; h.coarsest().n_cells_total()];
    h.restrict(0, &fine, &mut coarse);
    Density {
        fine,
        coarse,
        normalizer,
    }
}

fn kl(mesh: &UniformMesh, p: &[f64], q: &[f64]) -> f64 {
    let mut integrand = vec![f64::NAN; mesh.n_cells_total()];
    for (c, value) in integrand.iter_mut().enumerate() {
        if mesh.is_local_cell(c) {
            *value = p[c] * (p[c] / q[c]).ln();
        }
    }
    volume_integral(mesh, &integrand)
}

fn check(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn restriction_loss_equals_mass_weighted_conditional_kl() {
    let h = hierarchy();
    let p = density(&h, |i, j, k| 2 + 3 * i + j + 2 * k);
    let q = density(&h, q_weight);
    let fine = kl(h.finest(), &p.fine, &q.fine);
    let coarse = kl(h.coarsest(), &p.coarse, &q.coarse);
    check(fine, 0.038691901613038905);
    check(coarse, 0.03185084108462824);
    assert!(fine > coarse);

    let mut parents = vec![Vec::new(); 8];
    for (i, j, k) in cells(4) {
        let parent = 4 * (i / 2) + 2 * (j / 2) + k / 2;
        let c = h.finest().idx(i, j, k);
        let v = volume(i, j);
        parents[parent].push((p.fine[c] * v, q.fine[c] * v));
    }
    let mut loss = 0.;
    for children in parents {
        let pm: f64 = children.iter().map(|&(a, _)| a).sum();
        let qm: f64 = children.iter().map(|&(_, b)| b).sum();
        let conditional: f64 = children
            .iter()
            .map(|&(a, b)| {
                let pc = a / pm;
                let qc = b / qm;
                pc * (pc / qc).ln()
            })
            .sum();
        loss += pm * conditional;
    }
    check(fine - coarse, loss);
}

#[test]
fn parent_constant_likelihood_ratio_preserves_nonzero_kl() {
    let h = hierarchy();
    let multiplier = |i: usize, j: usize, k: usize| 1 + i + 2 * j + 3 * k;
    let q = density(&h, q_weight);
    let p = density(&h, |i, j, k| {
        q_weight(i, j, k) * multiplier(i / 2, j / 2, k / 2)
    });
    for (i, j, k) in cells(2) {
        let c = h.coarsest().idx(i, j, k);
        check(
            p.coarse[c] / q.coarse[c],
            multiplier(i, j, k) as f64 * q.normalizer / p.normalizer,
        );
    }
    let fine = kl(h.finest(), &p.fine, &q.fine);
    let coarse = kl(h.coarsest(), &p.coarse, &q.coarse);
    check(fine, 0.07162852391529899);
    check(coarse, 0.07162852391529899);
    check(coarse, fine);
}
