use field_amr::{ForestMesh, ForestSpec};
use field_core::{face_divergence, face_divergence_pair, AdaptiveMesh, Face, FvMesh};
use std::f64::consts::PI;

fn owned(mesh: &ForestMesh) -> impl Iterator<Item = usize> + '_ {
    (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c))
}

fn forest() -> ForestMesh {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 2)],
    });
    let mut counts = [0; 3];
    for c in owned(&mesh) {
        counts[mesh.cell_level(c) as usize] += 1;
    }
    assert_eq!(counts, [1, 0, 64]);
    mesh
}

fn contains(mesh: &ForestMesh, c: usize, coordinates: &[f64]) -> bool {
    let center = mesh.cell_centroid(c);
    let size = mesh.cell_size_at(c);
    coordinates
        .iter()
        .enumerate()
        .all(|(i, &x)| center[i] - size[i] / 2.0 < x && x < center[i] + size[i] / 2.0)
}

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 2e-12,
        "got {actual:e}, expected {expected:e}"
    );
}

fn check_base(mesh: &ForestMesh, density: &[f64], expected: [f64; 2]) {
    let mut base = vec![0.0; mesh.n_base_cells_total()];
    mesh.restrict_to_base(density, &mut base);
    let [_, ny, nz] = mesh.base_dims();
    // Each interior base cell has unit volume, so density equals inventory.
    for (i, value) in expected.into_iter().enumerate() {
        close(base[((i + 1) * ny + 1) * nz + 1], value);
    }
}

fn square(face: &Face) -> (usize, f64, f64) {
    let axis = face.area_normal.iter().position(|&a| a != 0.0).unwrap();
    let area = face.area_normal[axis];
    (axis, area.signum(), area.abs().sqrt())
}

fn point_flux(face: &Face, source: [f64; 3]) -> f64 {
    let (axis, normal, side) = square(face);
    let offset = |i: usize| face.centroid[i] - source[i];
    let d = normal * offset(axis);
    let u = offset((axis + 1) % 3);
    let v = offset((axis + 2) % 3);
    let h = side / 2.0;
    let angle = |x: f64, y: f64| (x * y).atan2(d.abs() * (d * d + x * x + y * y).sqrt());
    let sum = angle(u - h, v - h) + angle(u + h, v + h) - angle(u - h, v + h) - angle(u + h, v - h);
    d.signum() * sum / (4.0 * PI)
}

#[test]
fn unit_charges_on_opposite_sides_of_refinement_jump() {
    let mesh = forest();
    let left = [31.0 / 32.0, 7.0 / 32.0, 11.0 / 32.0];
    let right = [33.0 / 32.0, 7.0 / 32.0, 11.0 / 32.0];
    let (a, b) = face_divergence_pair(&mesh, |face| {
        (point_flux(face, left), point_flux(face, right))
    });

    for (source, density, peak, base) in [(left, a, 1.0, [1.0, 0.0]), (right, b, 64.0, [0.0, 1.0])]
    {
        let mut hits = 0;
        for c in owned(&mesh) {
            let inside = contains(&mesh, c, &source);
            hits += usize::from(inside);
            close(
                mesh.cell_volume(c) * density[c],
                if inside { 1.0 } else { 0.0 },
            );
            close(density[c], if inside { peak } else { 0.0 });
        }
        assert_eq!(hits, 1);
        check_base(&mesh, &density, base);
    }
}

#[test]
fn unit_z_line_deposits_intersected_length() {
    let mesh = forest();
    let xy = [33.0 / 32.0, 7.0 / 32.0];
    let density = face_divergence(&mesh, |face| {
        let (axis, normal, dz) = square(face);
        if axis == 2 {
            return 0.0;
        }
        let d = normal * (face.centroid[axis] - xy[axis]);
        let v = face.centroid[1 - axis] - xy[1 - axis];
        let lo = v - dz / 2.0;
        let hi = v + dz / 2.0;
        d.signum() * dz * ((hi / d.abs()).atan() - (lo / d.abs()).atan()) / (2.0 * PI)
    });

    let mut hits = 0;
    let mut total = 0.0;
    for c in owned(&mesh) {
        let inventory = mesh.cell_volume(c) * density[c];
        total += inventory;
        if contains(&mesh, c, &xy) {
            hits += 1;
            close(inventory, mesh.cell_size_at(c)[2]);
            close(inventory, 0.25);
            close(density[c], 16.0);
        } else {
            close(inventory, 0.0);
            close(density[c], 0.0);
        }
    }
    assert_eq!(hits, 4);
    close(total, 1.0);
    check_base(&mesh, &density, [0.0, 1.0]);
}
