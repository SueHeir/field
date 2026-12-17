use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use std::array::from_fn;

type Sites = [f64; 4];
const TOL: f64 = 1e-12;

fn h(mesh: &UniformMesh, u: Sites) -> Sites {
    let site = |c| (mesh.cell_centroid(c)[0].floor() as isize).rem_euclid(4) as usize;
    let periodic: Vec<_> = (0..mesh.n_cells_total()).map(|c| u[site(c)]).collect();
    let lap = two_point_laplacian(mesh, &periodic);
    let mut result = [f64::NAN; 4];
    for (c, value) in lap.into_iter().enumerate() {
        if mesh.is_local_cell(c) {
            result[site(c)] = -value;
        }
    }
    result
}

fn evolve(mesh: &UniformMesh, re: Sites, im: Sites) -> (Sites, Sites) {
    let hr = h(mesh, re);
    let hi = h(mesh, im);
    let h2r = h(mesh, hr);
    let h2i = h(mesh, hi);
    // The interpolant 1 - H/2 + i(H²/4 - H) takes values 1, -i, -1 at 0, 2, 4.
    (
        from_fn(|j| re[j] - hr[j] / 2.0 + hi[j] - h2i[j] / 4.0),
        from_fn(|j| im[j] - hi[j] / 2.0 - hr[j] + h2r[j] / 4.0),
    )
}

fn monitor(start: usize) -> ([f64; 128], Sites, Sites) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [4.0, 1.0, 1.0],
        ..Default::default()
    });
    let mut re = [0.0; 4];
    let mut im = [0.0; 4];
    re[start] = 1.0;
    let mut first = [0.0; 128];
    let mut detected = 0.0;
    for (k, probability) in first.iter_mut().enumerate() {
        (re, im) = evolve(&mesh, re, im);
        *probability = re[0] * re[0] + im[0] * im[0];
        detected += *probability;
        re[0] = 0.0;
        im[0] = 0.0;
        let surviving: f64 = re.iter().chain(&im).map(|x| x * x).sum();
        assert!(
            (detected + surviving - 1.0).abs() <= TOL,
            "step {}: detected {detected}, surviving {surviving}",
            k + 1
        );
    }
    (first, re, im)
}

#[test]
fn start_at_detector_returns_with_mean_step_three() {
    let (first, _, _) = monitor(0);
    assert!((first[0] - 0.25).abs() <= TOL);
    assert!((first[1] - 0.0625).abs() <= TOL);
    let total: f64 = first.iter().sum();
    let mean: f64 = first
        .iter()
        .enumerate()
        .map(|(k, p)| (k + 1) as f64 * p)
        .sum();
    assert!((total - 1.0).abs() <= TOL, "total {total}");
    assert!((mean - 3.0).abs() <= TOL, "mean {mean}");
}

#[test]
fn start_at_neighbor_leaves_antisymmetric_dark_mode() {
    let (first, re, im) = monitor(1);
    let total: f64 = first.iter().sum();
    assert!((total - 0.5).abs() <= TOL, "total {total}");
    for (j, expected) in [0.0, 0.5, 0.0, -0.5].into_iter().enumerate() {
        assert!((re[j] - expected).abs() <= TOL, "site {j}: real {}", re[j]);
        assert!(im[j].abs() <= TOL, "site {j}: imaginary {}", im[j]);
    }
}
