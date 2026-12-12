use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

fn fixture() -> ForestSpec {
    ForestSpec {
        ncx: 3,
        ncy: 4,
        ncz: 2,
        bounds_lo: [-1.0, 0.5, -0.25],
        bounds_hi: [2.0, 2.5, 2.75],
        depth: vec![
            ([0, 0, 0], 2),
            ([2, 3, 1], 2),
            ([0, 3, 1], 1),
            ([2, 0, 0], 1),
            ([0, 2, 0], 1),
            ([1, 3, 0], 2),
        ],
    }
}

fn wall_sums(spec: &ForestSpec, f: impl Fn(f64, f64) -> f64) -> [f64; 6] {
    let mut sums = [0.0; 6];
    ForestMesh::from_spec(spec).for_each_face(&mut |face| {
        let Some(patch) = face.patch else { return };
        let wall = patch as usize;
        let axis = wall / 2;
        let u = face.centroid[(axis + 1) % 3];
        let v = face.centroid[(axis + 2) % 3];
        sums[wall] += face.area_normal[axis].abs() * f(u, v);
    });
    sums
}

#[test]
fn bilinear_midpoints_integrate_each_wall_exactly() {
    let spec = fixture();
    let sums = wall_sums(&spec, |u, v| 2.0 + 3.0 * u - v + 5.0 * u * v);
    let width = |i: usize| spec.bounds_hi[i] - spec.bounds_lo[i];
    let moment = |i: usize| (spec.bounds_hi[i].powi(2) - spec.bounds_lo[i].powi(2)) / 2.0;
    for (wall, sum) in sums.into_iter().enumerate() {
        let (u, v) = [(1, 2), (2, 0), (0, 1)][wall / 2];
        let exact = 2.0 * width(u) * width(v) + 3.0 * moment(u) * width(v) - width(u) * moment(v)
            + 5.0 * moment(u) * moment(v);
        assert_eq!(sum, exact, "wall {wall}");
    }
}

#[test]
fn tangential_square_has_the_spec_predicted_midpoint_deficit() {
    let spec = fixture();
    let sums = wall_sums(&spec, |u, _| u * u);
    let n = [spec.ncx, spec.ncy, spec.ncz];
    let lo = spec.bounds_lo;
    let hi = spec.bounds_hi;
    for (wall, sum) in sums.into_iter().enumerate() {
        let axis = wall / 2;
        let (u, v) = [(1, 2), (2, 0), (0, 1)][axis];
        let du = (hi[u] - lo[u]) / n[u] as f64;
        let dv = (hi[v] - lo[v]) / n[v] as f64;
        let mut parent = [0; 3];
        parent[axis] = if wall % 2 == 0 { 0 } else { n[axis] - 1 };
        let mut expected = 0.0;
        for i in 0..n[u] {
            parent[u] = i;
            for j in 0..n[v] {
                parent[v] = j;
                let depth = spec
                    .depth
                    .iter()
                    .find(|(cell, _)| *cell == parent)
                    .map_or(0, |&(_, d)| d);
                let h = du / 2.0_f64.powi(i32::from(depth));
                expected += du * dv * h * h / 12.0;
            }
        }
        let exact = (hi[u].powi(3) - lo[u].powi(3)) * (hi[v] - lo[v]) / 3.0;
        let deficit = exact - sum;
        assert!(deficit > 0.0, "wall {wall}: deficit {deficit}");
        assert!(
            (deficit - expected).abs() <= 8.0 * f64::EPSILON * exact,
            "wall {wall}: deficit {deficit}, expected {expected}"
        );
    }
}
