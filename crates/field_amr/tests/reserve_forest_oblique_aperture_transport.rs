use field_amr::{ForestMesh, ForestSpec};
use field_core::{face_divergence, AdaptiveMesh, Face, FvMesh};

const A: f64 = 13.0 / 8.0;
const B: f64 = 15.0 / 8.0;

fn forest() -> ForestMesh {
    ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 2)],
    })
}

fn box_fraction(mesh: &ForestMesh, cell: usize, t: f64) -> f64 {
    let center = mesh.cell_centroid(cell);
    let size = mesh.cell_size_at(cell);
    let mut sum = 0.0;
    for mask in 0_u32..8 {
        let mut distance = t;
        for axis in 0..3 {
            let upper = mask & (1 << axis) != 0;
            distance -= center[axis] + if upper { 0.5 } else { -0.5 } * size[axis];
        }
        let sign = if mask.count_ones() % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        sum += sign * distance.max(0.0).powi(3);
    }
    sum / (6.0 * size.iter().product::<f64>())
}

fn face_sum(face: &Face, axis: usize, primitive: impl Fn(f64) -> f64) -> f64 {
    let half = face.area_normal[axis].abs().sqrt() / 2.0;
    let mut sum = 0.0;
    for u in [-1.0, 1.0] {
        for v in [-1.0, 1.0] {
            let mut corner = face.centroid;
            corner[(axis + 1) % 3] += u * half;
            corner[(axis + 2) % 3] += v * half;
            sum += u * v * primitive(corner.iter().sum());
        }
    }
    sum
}

fn partial_jump(mesh: &ForestMesh, face: &Face, integral: f64, duration: f64) -> bool {
    mesh.is_local_cell(face.other)
        && mesh.cell_level(face.owner) != mesh.cell_level(face.other)
        && integral > 0.0
        && integral < duration * face.area_normal[0].abs()
}

fn check(actual: f64, expected: f64, index: usize) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12,
        "cell {index}: got {actual}, expected {expected}"
    );
}

fn check_fractions(mesh: &ForestMesh, values: &[f64], t: f64, expected: [f64; 2]) {
    let mut counts = [0; 3];
    for (cell, &value) in values.iter().enumerate() {
        if mesh.is_local_cell(cell) {
            counts[mesh.cell_level(cell) as usize] += 1;
            check(value, box_fraction(mesh, cell, t), cell);
        }
    }
    assert_eq!(counts, [1, 0, 64]);
    let mut base = vec![0.0; mesh.n_base_cells_total()];
    mesh.restrict_to_base(values, &mut base);
    let [_, ny, nz] = mesh.base_dims();
    for (i, fraction) in expected.into_iter().enumerate() {
        let index = ((i + 1) * ny + 1) * nz + 1;
        check(base[index], fraction, index);
    }
}

#[test]
fn wet_face_divergence_recovers_oblique_volume() {
    let mesh = forest();
    let mut partial = false;
    let fractions = face_divergence(&mesh, |face| {
        let axis = face.area_normal.iter().position(|&n| n != 0.0).unwrap();
        let wet = face_sum(face, axis, |s| (A - s).max(0.0).powi(2) / 2.0);
        partial |= partial_jump(&mesh, face, wet, 1.0);
        let offset = face.centroid[axis] - [A, 0.0, 0.0][axis];
        face.area_normal[axis].signum() * offset * wet / 3.0
    });
    assert!(partial);
    check_fractions(&mesh, &fractions, A, [911.0 / 1536.0, 125.0 / 3072.0]);
}

#[test]
fn integrated_x_flux_translates_oblique_volume() {
    let mesh = forest();
    let mut partial = false;
    let mut fractions = face_divergence(&mesh, |face| {
        let nx = face.area_normal[0];
        if nx == 0.0 {
            return 0.0;
        }
        let swept = face_sum(face, 0, |s| {
            ((B - s).max(0.0).powi(3) - (A - s).max(0.0).powi(3)) / 6.0
        });
        partial |= partial_jump(&mesh, face, swept, B - A);
        nx.signum() * swept
    });
    assert!(partial);
    for (cell, value) in fractions.iter_mut().enumerate() {
        if mesh.is_local_cell(cell) {
            *value = box_fraction(&mesh, cell, A) - *value;
        }
    }
    check_fractions(&mesh, &fractions, B, [391.0 / 512.0, 343.0 / 3072.0]);
}
