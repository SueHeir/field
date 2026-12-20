use field_amr::{ForestMesh, ForestSpec};
use field_core::{AdaptiveMesh, FvMesh};
use std::f64::consts::{FRAC_PI_2, PI};

const R: f64 = 3.0 / 8.0;
const OFFSET: f64 = 1.0 / 16.0;
const X: f64 = 1.0 + OFFSET;
const TOL: f64 = 1e-12;

fn forest() -> ForestMesh {
    ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 1)],
    })
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= TOL,
        "actual {actual}, expected {expected}"
    );
}

#[test]
fn restricted_slices_match_cap_and_complement() {
    let mesh = forest();
    let mut fractions = vec![0.0; mesh.n_cells_total()];
    let mut wet_fine = 0;
    let primitive = |u: f64| PI * (R * R * u - u.powi(3) / 3.0);
    for (c, fraction) in fractions.iter_mut().enumerate() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let u = mesh.cell_centroid(c)[0] - X;
        let half = mesh.cell_size_at(c)[0] / 2.0;
        let lo = (u - half).clamp(-R, R);
        let hi = (u + half).clamp(-R, R);
        let fine = mesh.cell_level(c) == 1;
        let volume = (primitive(hi) - primitive(lo)) / if fine { 4.0 } else { 1.0 };
        *fraction = volume / mesh.cell_volume(c);
        if fine && *fraction > 0.0 {
            wet_fine += 1;
        }
    }
    assert_eq!(wet_fine, 4);

    let mut base = vec![0.0; mesh.n_base_cells_total()];
    mesh.restrict_to_base(&fractions, &mut base);
    let [_, ny, nz] = mesh.base_dims();
    let interior = |i: usize| base[(i * ny + 1) * nz + 1];
    let h = R - OFFSET;
    let cap = PI * h * h * (R - h / 3.0);
    close(interior(1), cap);
    close(interior(2), 4.0 * PI * R.powi(3) / 3.0 - cap);
}

#[test]
fn interface_quadrants_recover_disk_moments() {
    let mesh = forest();
    let a = (R * R - OFFSET * OFFSET).sqrt();
    let mut counts = [0; 4];
    let mut first = [0.0; 2];
    let mut polar = 0.0;
    mesh.for_each_coarse_fine_face(&mut |face| {
        let [x, y, z] = face.centroid;
        close(x, 1.0);
        let radius = (R * R - (x - X).powi(2)).sqrt();
        let [area, ay, az] = face.area_normal;
        close(ay, 0.0);
        close(az, 0.0);
        let half = area.sqrt() / 2.0;
        let signs = [y, z].map(|center| {
            let sign = (center - 0.5).signum();
            let inner = center - sign * half;
            let outer = center + sign * half;
            close(inner, 0.5);
            close(outer, 0.5 + sign * 0.5);
            assert!(sign * (inner - 0.5) <= TOL);
            assert!(sign * (outer - 0.5) + TOL >= radius);
            sign
        });
        let quadrant = match (y > 0.5, z > 0.5) {
            (true, true) => 0,
            (false, true) => 1,
            (false, false) => 2,
            (true, false) => 3,
        };
        counts[quadrant] += 1;
        let start = quadrant as f64 * FRAC_PI_2;
        let end = start + FRAC_PI_2;
        let angular = [end.sin() - start.sin(), start.cos() - end.cos()];
        for d in 0..2 {
            let moment = radius.powi(3) / 3.0 * angular[d];
            close(moment, signs[d] * a.powi(3) / 3.0);
            first[d] += moment;
        }
        polar += (end - start) * radius.powi(4) / 4.0;
    });
    assert_eq!(counts, [1; 4]);
    close(first[0], 0.0);
    close(first[1], 0.0);
    close(polar, PI * a.powi(4) / 2.0);
}
