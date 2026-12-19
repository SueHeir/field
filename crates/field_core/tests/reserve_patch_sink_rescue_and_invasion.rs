use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

struct Line {
    mesh: UniformMesh,
    owned: [usize; 3],
    source: Vec<usize>,
}

impl Line {
    fn new(edges: [f64; 4]) -> Self {
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 3,
            ny: 1,
            nz: 1,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [edges[3], 1.0, 1.0],
            x_edges: Some(edges.to_vec()),
            ..Default::default()
        });
        let mut owned = [None; 3];
        let source = (0..mesh.n_cells_total())
            .map(|c| {
                let x = mesh.cell_centroid(c)[0];
                let i = edges[1..3].partition_point(|&edge| edge <= x);
                if mesh.is_local_cell(c) {
                    assert!(owned[i].replace(c).is_none());
                }
                i
            })
            .collect();
        Self {
            mesh,
            owned: owned.map(|c| c.expect("missing owned cell")),
            source,
        }
    }

    fn lap(&self, u: [f64; 3]) -> [f64; 3] {
        let padded: Vec<_> = self.source.iter().map(|&i| u[i]).collect();
        let lap = two_point_laplacian(&self.mesh, &padded);
        self.owned.map(|c| lap[c])
    }
}

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-11,
        "got {actual}, expected {expected}"
    );
}

fn positive(u: [f64; 3]) {
    assert!(u.iter().all(|x| x.is_finite() && *x > 0.0), "{u:?}");
}

#[test]
fn graded_central_patch_sustains_both_sinks() {
    let line = Line::new([0.0, 1.0, 3.0, 4.0]);
    let r = [-1.0, 11.0 / 3.0, -1.0];
    let mut u = [0.5; 3];
    for _ in 0..400 {
        let lu = line.lap(u);
        u = [0, 1, 2].map(|i| u[i] + (1.5 * lu[i] + u[i] * (r[i] - u[i])) / 8.0);
        positive(u);
    }
    for i in 0..3 {
        close(u[i], [1.0, 3.0, 1.0][i]);
        let reaction = u[i] * (r[i] - u[i]) * line.mesh.cell_volume(line.owned[i]);
        close(reaction, [-2.0, 4.0, -2.0][i]);
    }
}

#[test]
fn invasion_growth_changes_sign_at_resident_diffusivity() {
    let line = Line::new([0.0, 1.0, 2.0, 3.0]);
    let r = [0.5, 2.5, 0.5];
    let w = [1.0, 2.0, 1.0];
    let lw = line.lap(w);
    for i in 0..3 {
        close(0.5 * lw[i] + w[i] * (r[i] - w[i]), 0.0);
    }

    for (d, lambda) in [
        (0.25, 0.14038820320220757),
        (0.5, 0.0),
        (1.0, -0.08578643762690485),
    ] {
        let apply = |v: [f64; 3]| {
            let lv = line.lap(v);
            [0, 1, 2].map(|i| d * lv[i] + (r[i] - w[i]) * v[i])
        };
        let mut v = [1.0; 3];
        for _ in 0..250 {
            let av = apply(v);
            let next = [0, 1, 2].map(|i| 4.0 * v[i] + av[i]);
            v = next.map(|x| x / next[1]);
            positive(v);
        }
        let av = apply(v);
        for i in 0..3 {
            close(av[i], lambda * v[i]);
            if lambda == 0.0 {
                close(v[i], w[i] / 2.0);
            }
        }
    }
}
