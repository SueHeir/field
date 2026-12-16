use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

struct Region {
    mass: f64,
    mean: [f64; 2],
    stress: [f64; 3],
}

fn check<const N: usize>(actual: [f64; N], expected: [f64; N]) {
    for (a, e) in actual.into_iter().zip(expected) {
        assert!(
            a.is_finite() && (a - e).abs() <= 1e-13,
            "got {actual:?}, expected {expected:?}"
        );
    }
}

fn restrict(n: usize, depth: u8, state: fn(f64, f64) -> [f64; 3]) -> Vec<Region> {
    let mut parents = Vec::new();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                parents.push(([i, j, k], depth));
            }
        }
    }
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: n,
        ncy: n,
        ncz: n,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        depth: parents.clone(),
    });
    let mut fields: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.0; mesh.n_cells_total()]);
    let mut owned = 0;
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        owned += 1;
        let [x, y, _] = mesh.cell_centroid(c);
        let a = (y - if y < 0.5 { 0.25 } else { 0.75 }).signum();
        let [r, u, v] = state((x - 0.5).signum(), a);
        for (field, value) in
            fields
                .iter_mut()
                .zip([r, r * u, r * v, r * u * u, r * u * v, r * v * v])
        {
            field[c] = value;
        }
    }
    assert_eq!(owned, 64);
    let base = fields.map(|field| {
        let mut out = vec![0.0; mesh.n_base_cells_total()];
        mesh.restrict_to_base(&field, &mut out);
        out
    });
    assert_eq!(mesh.base_dims(), [n + 2; 3]);
    let volume = 1.0 / parents.len() as f64;
    parents
        .into_iter()
        .map(|([i, j, k], _)| {
            let b = ((i + 1) * (n + 2) + j + 1) * (n + 2) + k + 1;
            let [r, ru, rv, ruu, ruv, rvv] = base.each_ref().map(|field| field[b]);
            let (u, v) = (ru / r, rv / r);
            Region {
                mass: r * volume,
                mean: [u, v],
                stress: [ruu / r - u * u, ruv / r - u * v, rvv / r - v * v],
            }
        })
        .collect()
}

fn decompose(
    octants: &[Region],
    direct: &Region,
    expected_within: [f64; 3],
    expected_between: [f64; 3],
) {
    let mass: f64 = octants.iter().map(|o| o.mass).sum();
    check([direct.mass, mass], [2.0, 2.0]);
    let mean =
        std::array::from_fn(|i| octants.iter().map(|o| o.mass * o.mean[i]).sum::<f64>() / mass);
    check(mean, direct.mean);
    let mut within = [0.0; 3];
    let mut between = [0.0; 3];
    for o in octants {
        check(o.stress, expected_within);
        let du = o.mean[0] - mean[0];
        let dv = o.mean[1] - mean[1];
        for (i, product) in [du * du, du * dv, dv * dv].into_iter().enumerate() {
            within[i] += o.mass / mass * o.stress[i];
            between[i] += o.mass / mass * product;
        }
    }
    check(within, expected_within);
    check(between, expected_between);
    check(
        std::array::from_fn(|i| within[i] + between[i]),
        direct.stress,
    );
}

#[test]
fn unequal_octant_masses() {
    let state = |x: f64, a: f64| [2.0 + x, x + a, 2.0 * x - a];
    let direct = &restrict(1, 2, state)[0];
    check(direct.mean, [0.5, 1.0]);
    check(direct.stress, [1.75, 0.5, 4.0]);
    let octants = restrict(2, 1, state);
    for (i, o) in octants.iter().enumerate() {
        let x = if i < 4 { -1.0 } else { 1.0 };
        check([o.mass], [(2.0 + x) / 8.0]);
        check(o.mean, [x, 2.0 * x]);
    }
    decompose(&octants, direct, [1.0, -1.0, 1.0], [0.75, 1.5, 3.0]);
}

#[test]
fn density_velocity_correlation_within_octants() {
    let state = |x: f64, a: f64| [2.0 + x * a, a, x + a];
    let direct = &restrict(1, 2, state)[0];
    check(direct.mean, [0.0, 0.0]);
    check(direct.stress, [1.0, 1.5, 3.0]);
    let octants = restrict(2, 1, state);
    for (i, o) in octants.iter().enumerate() {
        let x = if i < 4 { -1.0 } else { 1.0 };
        check([o.mass], [0.25]);
        check(o.mean, [0.5 * x, 1.5 * x]);
    }
    decompose(&octants, direct, [0.75; 3], [0.25, 0.75, 2.25]);
}
