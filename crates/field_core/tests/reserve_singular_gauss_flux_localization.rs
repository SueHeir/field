use field_core::{
    operators::face_divergence, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig,
};
use std::f64::consts::PI;

const N: [usize; 3] = [5, 4, 3];
const H: [f64; 3] = [0.5, 0.75, 1.25];

fn mesh() -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: N[0],
        ny: N[1],
        nz: N[2],
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: std::array::from_fn(|a| N[a] as f64 * H[a]),
        ..Default::default()
    })
}

fn check_cells(mesh: &UniformMesh, div: &[f64], charge: impl Fn([usize; 3]) -> f64) {
    for k in 0..N[2] {
        for j in 0..N[1] {
            for i in 0..N[0] {
                let c = StructuredMesh::idx(mesh, i, j, k);
                assert!(mesh.is_local_cell(c));
                let actual = mesh.cell_volume(c) * div[c];
                let expected = charge([i, j, k]);
                assert!(
                    (actual - expected).abs() <= 1e-12,
                    "cell ({i}, {j}, {k}): got {actual}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn point_flux_localizes_to_two_charged_cells() {
    let mesh = mesh();
    let points = [(2.0, [0.68, 1.2, 0.8]), (-1.0, [1.8, 1.78, 3.0])];
    let div = face_divergence(&mesh, |face| {
        let a = face.area_normal.iter().position(|&n| n != 0.0).unwrap();
        let b = (a + 1) % 3;
        let c = (a + 2) % 3;
        points
            .iter()
            .map(|&(q, source)| {
                let d = (face.centroid[a] - source[a]) * face.area_normal[a].signum();
                let corner = |s: f64, t: f64| {
                    let u = face.centroid[b] - source[b] + s * H[b];
                    let v = face.centroid[c] - source[c] + t * H[c];
                    (u * v / (d * (d * d + u * u + v * v).sqrt())).atan()
                };
                let omega =
                    corner(0.5, 0.5) - corner(-0.5, 0.5) - corner(0.5, -0.5) + corner(-0.5, -0.5);
                q * omega / (4.0 * PI)
            })
            .sum()
    });
    check_cells(&mesh, &div, |cell| match cell {
        [1, 1, 0] => 2.0,
        [3, 2, 2] => -1.0,
        _ => 0.0,
    });
}

#[test]
fn line_flux_localizes_to_one_column_with_an_exterior_line() {
    let mesh = mesh();
    let density = 1.6;
    let lines = [(density, [1.19, 1.95]), (-0.9, [2.82, 0.45])];
    let div = face_divergence(&mesh, |face| {
        let a = face.area_normal.iter().position(|&n| n != 0.0).unwrap();
        if a == 2 {
            return 0.0;
        }
        let b = 1 - a;
        lines
            .iter()
            .map(|&(lambda, source)| {
                let d = (face.centroid[a] - source[a]) * face.area_normal[a].signum();
                let t = face.centroid[b] - source[b];
                let angle = ((t + H[b] / 2.0) / d).atan() - ((t - H[b] / 2.0) / d).atan();
                lambda * H[2] * angle / (2.0 * PI)
            })
            .sum()
    });
    check_cells(&mesh, &div, |cell| match cell {
        [2, 2, _] => density * H[2],
        _ => 0.0,
    });
}
