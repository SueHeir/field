use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

const TOL: f64 = 1e-13;
const LEFT: usize = 8;
const RIGHT: usize = 9;

// Bit 4*x + 2*y + z is set when that fine cell joins the left terminal.
fn check_cuts(sealed: impl Fn(usize, usize) -> bool, expected: f64, masks: &[usize]) {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 3,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [0.75, 1.0, 1.0],
        depth: vec![([1, 0, 0], 1)],
    });
    assert_eq!(mesh.n_local_cells(), 10);
    let mut centers = Vec::new();
    for x in [0.3125, 0.4375] {
        for y in [0.25, 0.75] {
            for z in [0.25, 0.75] {
                centers.push([x, y, z]);
            }
        }
    }
    centers.extend([[0.125, 0.5, 0.5], [0.625, 0.5, 0.5]]);
    let mut ids = vec![None; mesh.n_cells_total()];
    for (id, center) in centers.iter().enumerate() {
        let cell = (0..mesh.n_cells_total())
            .find(|&c| mesh.is_local_cell(c) && mesh.cell_centroid(c) == *center)
            .expect("missing owned centroid");
        ids[cell] = Some(id);
    }

    let mut edges = Vec::new();
    mesh.for_each_face(&mut |face| {
        if face.patch.is_some() {
            return;
        }
        let a = ids[face.owner].expect("owned endpoint");
        let b = ids[face.other].expect("owned endpoint");
        let area = face.area_normal.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(area.is_finite() && area > 0.0);
        if !sealed(a.max(b), a.min(b)) {
            edges.push((a, b, area));
        }
    });

    let mut costs = [0.0; 256];
    for (mask, cost) in costs.iter_mut().enumerate() {
        let left = mask | (1 << LEFT);
        for &(a, b, area) in &edges {
            if ((left >> a) ^ (left >> b)) & 1 != 0 {
                *cost += area;
            }
        }
        assert!(cost.is_finite());
    }
    let min = costs.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(
        (min - expected).abs() <= TOL,
        "minimum {min}, expected {expected}"
    );
    let winners: Vec<_> = (0..256)
        .filter(|&m| (costs[m] - min).abs() <= TOL)
        .collect();
    assert_eq!(winners, masks);
}

#[test]
fn open_faces_have_three_transverse_minimum_cuts() {
    // Each of four edge-disjoint straight x channels must lose at least one
    // 1/4 edge. Equality forbids any positive lateral cost, so each x layer
    // is uniform and the single transition lies on one of three planes.
    check_cuts(|_, _| false, 1.0, &[0, 0x0f, 0xff]);
}

#[test]
fn staggered_apertures_have_one_minimum_cut_between_y_halves() {
    // Four y faces each span 1/8 by 1/2, giving a cut of 4/16. For each z,
    // split the lower left feed into two 1/16 streams, one crossing y in
    // each x layer. Recombine at the upper right outlet. Each feed/outlet
    // carries 1/8 and each connecting x edge only 1/16, below capacity 1/4.
    // This routes 4/16 in total and only the four y edges are saturated.
    check_cuts(
        |terminal, fine| {
            let upper_y = fine & 2 != 0;
            (terminal == LEFT && upper_y) || (terminal == RIGHT && !upper_y)
        },
        0.25,
        &[0x33],
    );
}
