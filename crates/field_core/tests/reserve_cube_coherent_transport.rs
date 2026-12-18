use field_core::operators::{face_divergence, two_point_laplacian};
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

fn bits(mesh: &UniformMesh, cell: usize) -> [usize; 3] {
    mesh.cell_centroid(cell).map(|v| v.floor() as usize)
}

fn cube() -> (UniformMesh, [usize; 8]) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 2,
        ny: 2,
        nz: 2,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0; 3],
        ..Default::default()
    });
    let mut sites = [None; 8];
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let [x, y, z] = bits(&mesh, c);
        assert!(x < 2 && y < 2 && z < 2);
        let site = x | (y << 1) | (z << 2);
        assert!(sites[site].is_none());
        sites[site] = Some(c);
    }
    (mesh, sites.map(|c| c.expect("missing cube site")))
}

fn apply_h(mesh: &UniformMesh, sites: &[usize; 8], u: &mut [f64]) -> Vec<f64> {
    mesh.for_each_face(&mut |f| {
        if !mesh.is_local_cell(f.other) {
            u[f.other] = u[f.owner];
        }
    });
    let mut h = two_point_laplacian(mesh, u);
    for &c in sites {
        h[c] += 3.0 * u[c];
    }
    h
}

#[test]
fn uniform_mixing_and_antipodal_transfer() {
    let (mesh, sites) = cube();
    let a = 1.0 / 8.0_f64.sqrt();
    let mixing = [(a, 0.0), (0.0, -a), (-a, 0.0), (0.0, a)];
    let transfer = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 1.0)];
    for (source, &start) in sites.iter().enumerate() {
        for (t, expected) in [(FRAC_PI_4, mixing), (FRAC_PI_2, transfer)] {
            let mut re = vec![0.0; mesh.n_cells_total()];
            let mut im = vec![0.0; mesh.n_cells_total()];
            re[start] = 1.0;
            let (mut term_re, mut term_im) = (re.clone(), im.clone());
            for k in 1..48 {
                let hr = apply_h(&mesh, &sites, &mut term_re);
                let hi = apply_h(&mesh, &sites, &mut term_im);
                let scale = t / f64::from(k);
                for &c in &sites {
                    term_re[c] = scale * hi[c];
                    term_im[c] = -scale * hr[c];
                    re[c] += term_re[c];
                    im[c] += term_im[c];
                }
            }
            for (target, &c) in sites.iter().enumerate() {
                let d = (source ^ target).count_ones() as usize;
                let (r, i) = expected[d];
                let error = (re[c] - r).hypot(im[c] - i);
                assert!(error < 1e-11, "{source} -> {target}, t={t}: error {error}");
            }
        }
    }
}

fn adjacency(mesh: &UniformMesh, sites: &[usize; 8], u: &[f64], signed: bool) -> Vec<f64> {
    let signs = |c| {
        let [x, y, _] = bits(mesh, c);
        let parity = [1.0, -1.0];
        if signed {
            [1.0, parity[x], parity[x ^ y]]
        } else {
            [1.0; 3]
        }
    };
    let mut out = face_divergence(mesh, |f| {
        if !mesh.is_local_cell(f.other) {
            return 0.0;
        }
        let axis = f
            .area_normal
            .iter()
            .position(|&n| n != 0.0)
            .expect("nonzero face normal");
        signs(f.owner)[axis] * (u[f.other] - u[f.owner])
    });
    for &c in sites {
        out[c] += signs(c).iter().sum::<f64>() * u[c];
    }
    out
}

#[test]
fn signed_two_step_paths_cancel_but_unsigned_paths_add() {
    let (mesh, sites) = cube();
    for (source, &start) in sites.iter().enumerate() {
        let mut basis = vec![0.0; mesh.n_cells_total()];
        basis[start] = 1.0;
        for signed in [true, false] {
            let once = adjacency(&mesh, &sites, &basis, signed);
            let twice = adjacency(&mesh, &sites, &once, signed);
            for (target, &c) in sites.iter().enumerate() {
                let expected = match (source ^ target).count_ones() {
                    0 => 3.0,
                    2 if !signed => 2.0,
                    _ => 0.0,
                };
                assert_eq!(twice[c], expected, "{source} -> {target}, signed={signed}");
            }
        }
    }
}
