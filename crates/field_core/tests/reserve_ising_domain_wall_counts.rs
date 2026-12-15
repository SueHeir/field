use field_core::operators::two_point_laplacian;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

fn slab(nx: usize, ny: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, 1.0],
        ..Default::default()
    })
}

fn spins<const N: usize>(mask: usize) -> [f64; N] {
    std::array::from_fn(|i| if mask & (1 << i) == 0 { -1.0 } else { 1.0 })
}

fn broken_bonds(mesh: &UniformMesh, sample: impl Fn(i32, i32) -> f64) -> f64 {
    let field: Vec<_> = (0..mesh.n_cells_total())
        .map(|c| {
            let [x, y, _] = mesh.cell_centroid(c);
            sample(x.floor() as i32, y.floor() as i32)
        })
        .collect();
    let lap = two_point_laplacian(mesh, &field);
    -(0..field.len())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| field[c] * lap[c])
        .sum::<f64>()
        / 4.0
}

fn record(histogram: &mut [usize], m: f64) {
    assert!(
        m.is_finite() && m.fract() == 0.0 && m >= 0.0 && m < histogram.len() as f64,
        "invalid bond count: {m}"
    );
    histogram[m as usize] += 1;
}

// Reference counts use horizontal disagreements and Hamming distances between rows.
#[test]
fn open_square_with_one_reversed_bond() {
    let mesh = slab(3, 3);
    let mut open = [0; 13];
    let mut reversed = [0; 13];
    for mask in 0..(1 << 9) {
        let s = spins::<9>(mask);
        let m = broken_bonds(&mesh, |x, y| {
            s[(x.clamp(0, 2) + 3 * y.clamp(0, 2)) as usize]
        });
        record(&mut open, m);
        record(&mut reversed, m + s[1] * s[2]);
    }
    assert_eq!(open, [2, 0, 8, 32, 46, 96, 144, 96, 46, 32, 8, 0, 2]);
    assert_eq!(reversed, [0, 4, 8, 20, 64, 104, 112, 104, 64, 20, 8, 4, 0]);
}

#[test]
fn torus_with_periodic_and_antiperiodic_x_seams() {
    let mesh = slab(4, 3);
    let mut periodic = [0; 25];
    let mut twisted = [0; 25];
    for mask in 0..(1 << 12) {
        let s = spins::<12>(mask);
        let wrap = |x: i32, y: i32| s[(x.rem_euclid(4) + 4 * y.rem_euclid(3)) as usize];
        record(&mut periodic, broken_bonds(&mesh, wrap));
        let m = broken_bonds(&mesh, |x, y| {
            if (0..4).contains(&x) {
                wrap(x, y)
            } else {
                -wrap(x, y)
            }
        });
        record(&mut twisted, m);
    }
    assert_eq!(
        periodic,
        [
            2, 0, 0, 0, 24, 0, 60, 0, 330, 0, 912, 0, 1346, 0, 1068, 0, 276, 0, 72, 0, 6, 0, 0, 0,
            0
        ]
    );
    assert_eq!(
        twisted,
        [
            0, 0, 0, 8, 0, 48, 0, 144, 0, 536, 0, 1320, 0, 1248, 0, 576, 0, 216, 0, 0, 0, 0, 0, 0,
            0
        ]
    );
}
