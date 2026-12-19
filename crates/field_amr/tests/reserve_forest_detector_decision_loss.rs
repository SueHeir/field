use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

type Observation = (f64, f64);

fn observations(background: [f64; 4]) -> (Vec<Observation>, [Observation; 2]) {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([0, 0, 0], 1), ([1, 0, 0], 2)],
    });
    let signal = [4.0, 1.0, 2.0, 1.0];
    let mut p = vec![0.0; mesh.n_cells_total()];
    let mut q = vec![0.0; mesh.n_cells_total()];
    let mut leaves = Vec::new();
    for i in (0..mesh.n_cells_total()).filter(|&i| mesh.is_local_cell(i)) {
        let slab = (2.0 * mesh.cell_centroid(i)[0]) as usize;
        let volume = mesh.cell_volume(i);
        p[i] = 2.0 * (signal[slab] / 8.0);
        q[i] = 2.0 * (background[slab] / 8.0);
        leaves.push((p[i] * volume, q[i] * volume));
    }

    let mut base_p = vec![0.0; mesh.n_base_cells_total()];
    let mut base_q = vec![0.0; mesh.n_base_cells_total()];
    mesh.restrict_to_base(&p, &mut base_p);
    mesh.restrict_to_base(&q, &mut base_q);
    let [_, ny, nz] = mesh.base_dims();
    let parents = [1, 2].map(|x| {
        let i = (x * ny + 1) * nz + 1;
        (base_p[i], base_q[i])
    });
    for masses in [leaves.as_slice(), parents.as_slice()] {
        assert_eq!(masses.iter().map(|m| m.0).sum::<f64>(), 1.0);
        assert_eq!(masses.iter().map(|m| m.1).sum::<f64>(), 1.0);
    }
    (leaves, parents)
}

#[test]
fn restriction_increases_minimum_detection_risk() {
    let (leaves, parents) = observations([1.0, 2.0, 1.0, 4.0]);
    let risks = |masses: &[Observation]| {
        [0.5, 1.0, 2.0].map(|cost| masses.iter().map(|&(p, q)| p.min(cost * q)).sum::<f64>())
    };
    assert_eq!(risks(&leaves), [3.0 / 8.0, 4.0 / 8.0, 6.0 / 8.0]);
    assert_eq!(risks(&parents), [4.0 / 8.0, 6.0 / 8.0, 8.0 / 8.0]);
}

#[test]
fn restriction_reduces_likelihood_ratio_roc_area_to_chance() {
    let (leaves, parents) = observations([1.0, 4.0, 1.0, 2.0]);
    let area = |masses: &[Observation]| {
        let mut total = 0.0;
        for &(pi, qi) in masses {
            for &(pj, qj) in masses {
                let lhs = pi * qj;
                let rhs = pj * qi;
                if lhs > rhs {
                    total += pi * qj;
                } else if lhs == rhs {
                    total += 0.5 * pi * qj;
                }
            }
        }
        total
    };
    assert_eq!(area(&leaves), 25.0 / 32.0);
    assert_eq!(area(&parents), 0.5);
}
