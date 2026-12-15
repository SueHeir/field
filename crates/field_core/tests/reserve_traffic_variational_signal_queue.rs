use field_core::operators::face_divergence;
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

fn road(nx: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, 2.0, 3.0],
        ..Default::default()
    })
}

fn advance(
    mesh: &UniformMesh,
    rho: &mut [f64],
    capacity: f64,
    mut signal: impl FnMut(f64, f64) -> f64,
) {
    let div = face_divergence(mesh, |face| {
        let normal = face.area_normal[0];
        if normal == 0.0 {
            return 0.0;
        }
        let (left, right) = if normal > 0.0 {
            (face.owner, face.other)
        } else {
            (face.other, face.owner)
        };
        normal * signal(face.centroid[0], rho[left].min(capacity - rho[right]))
    });
    for (c, density) in rho.iter_mut().enumerate() {
        if mesh.is_local_cell(c) {
            *density -= div[c];
            assert!(density.is_finite(), "nonfinite density at cell {c}");
        }
    }
}

#[test]
fn periodic_road_matches_variational_prefix_differences() {
    let mesh = road(9);
    let mut rho = vec![0.0; mesh.n_cells_total()];
    let mut prefix = [0_i32; 10];
    for (i, value) in [4, 4, 1, 0, 2, 1, 0, 3, 0].into_iter().enumerate() {
        rho[mesh.idx(i, 0, 0)] = f64::from(value);
        prefix[i + 1] = prefix[i] + value;
    }
    let h = |i: i32| prefix[i.rem_euclid(9) as usize] + 15 * i.div_euclid(9);
    for t in 1..=18 {
        rho[mesh.idx_raw(0, 1, 1)] = rho[mesh.idx(8, 0, 0)];
        rho[mesh.idx_raw(10, 1, 1)] = rho[mesh.idx(0, 0, 0)];
        advance(&mesh, &mut rho, 4.0, |_, flow| flow);

        let g = |i: i32| (0..=t).map(|k| h(i - t + 2 * k) - 4 * k).max().unwrap();
        for i in 0..9 {
            let expected = f64::from(g(i + 1) - g(i));
            assert_eq!(rho[mesh.idx(i as usize, 0, 0)], expected, "t={t}, i={i}");
        }
    }
}

#[test]
fn signal_emits_one_car_and_one_vacancy_per_cycle() {
    let mesh = road(10);
    let mut rho = vec![0.0; mesh.n_cells_total()];
    rho[mesh.idx_raw(0, 1, 1)] = 1.0;
    rho[mesh.idx_raw(11, 1, 1)] = 0.0;
    let phases = [b"1101100100", b"1011010010", b"0110101001"];
    let mut counts = [0.0; 3];
    for t in 0..24 {
        if t >= 12 {
            for (i, &bit) in phases[t % 3].iter().enumerate() {
                assert_eq!(
                    rho[mesh.idx(i, 0, 0)],
                    f64::from(bit - b'0'),
                    "t={t}, i={i}"
                );
            }
        }
        advance(&mesh, &mut rho, 1.0, |x, flow| {
            if x == 5.0 && t % 3 != 0 {
                return 0.0;
            }
            if t >= 12 {
                match x {
                    0.0 => counts[0] += flow,
                    5.0 => counts[1] += flow,
                    10.0 => counts[2] += flow,
                    _ => {}
                }
            }
            flow
        });
        if t >= 12 && t % 3 == 2 {
            assert_eq!(
                counts, [1.0; 3],
                "entry, gate, exit for cycle ending at t={t}"
            );
            counts = [0.0; 3];
        }
    }
}
