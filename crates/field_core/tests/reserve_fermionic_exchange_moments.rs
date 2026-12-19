use field_core::mesh::StructuredMesh;
use field_core::operators::face_divergence;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

type Matrix = Vec<Vec<i64>>;

fn neighbors(nz: usize) -> Vec<Vec<usize>> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 2,
        ny: 2,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 2.0, nz as f64],
        ..Default::default()
    });
    let sites: Vec<_> = (0..4 * nz)
        .map(|s| StructuredMesh::idx(&mesh, s % 2, s / 2 % 2, s / 4))
        .collect();
    let mut edges = vec![vec![]; sites.len()];
    for (source, &cell) in sites.iter().enumerate() {
        let mut u = vec![0.0; mesh.n_cells_total()];
        u[cell] = 1.0;
        let response = face_divergence(&mesh, |f| {
            if mesh.is_local_cell(f.owner) && mesh.is_local_cell(f.other) {
                u[f.other] - u[f.owner]
            } else {
                0.0
            }
        });
        for (c, &value) in response.iter().enumerate() {
            assert_eq!(value.fract(), 0.0);
            if !mesh.is_local_cell(c) {
                assert_eq!(value, 0.0);
            }
        }
        for (target, &other) in sites.iter().enumerate() {
            if target != source && response[other] != 0.0 {
                assert_eq!(response[other], 1.0);
                edges[source].push(target);
            }
        }
    }
    edges
}

fn hopping(nz: usize, particles: u32) -> (Matrix, Matrix) {
    let edges = neighbors(nz);
    let states: Vec<_> = (0usize..1 << edges.len())
        .filter(|s| s.count_ones() == particles)
        .collect();
    let mut boson = vec![vec![0; states.len()]; states.len()];
    let mut fermion = boson.clone();
    for (i, &state) in states.iter().enumerate() {
        for (from, targets) in edges.iter().enumerate() {
            if state & (1 << from) == 0 {
                continue;
            }
            for &to in targets {
                if state & (1 << to) != 0 {
                    continue;
                }
                let next = state ^ (1 << from) ^ (1 << to);
                let j = states.binary_search(&next).unwrap();
                let between = (from.min(to) + 1..from.max(to))
                    .filter(|&k| state & (1 << k) != 0)
                    .count();
                boson[i][j] = 1;
                fermion[i][j] = if between % 2 == 0 { 1 } else { -1 };
            }
        }
    }
    (boson, fermion)
}

fn even_traces<const N: usize>(h: &Matrix) -> [i64; N] {
    let mut traces = [0; N];
    for start in 0..h.len() {
        let mut v = vec![0; h.len()];
        v[start] = 1;
        for trace in &mut traces {
            for _ in 0..2 {
                v = h
                    .iter()
                    .map(|row| row.iter().zip(&v).map(|(a, b)| a * b).sum())
                    .collect();
            }
            *trace += v[start];
        }
    }
    traces
}

#[test]
fn square_four_step_exchange_returns() {
    let sites = [(0i32, 0i32), (1, 0), (0, 1), (1, 1)];
    let mut identity = 0;
    let mut exchanged = 0;
    for (i, &a) in sites.iter().enumerate() {
        for &b in &sites[i + 1..] {
            let mut walks = vec![[a, b]];
            for _ in 0..4 {
                let mut next = Vec::new();
                for pair in walks {
                    for p in 0..2 {
                        let (x, y) = pair[p];
                        for &(u, v) in &sites {
                            if (u, v) != pair[1 - p] && (x - u).abs() + (y - v).abs() == 1 {
                                let mut moved = pair;
                                moved[p] = (u, v);
                                next.push(moved);
                            }
                        }
                    }
                }
                walks = next;
            }
            for pair in walks {
                if pair == [a, b] {
                    identity += 1;
                }
                if pair == [b, a] {
                    exchanged += 1;
                }
            }
        }
    }
    assert_eq!((identity, exchanged), (96, 32));
    let (boson, fermion) = hopping(1, 2);
    assert_eq!(even_traces::<2>(&boson)[1], identity + exchanged);
    assert_eq!(even_traces::<2>(&fermion)[1], identity - exchanged);
}

#[test]
fn cube_three_particle_even_moments() {
    let modes = [-3i64, -1, -1, -1, 1, 1, 1, 3];
    let mut spectral = [0; 4];
    for i in 0..modes.len() {
        for j in i + 1..modes.len() {
            for k in j + 1..modes.len() {
                let energy = modes[i] + modes[j] + modes[k];
                for (sum, power) in spectral.iter_mut().zip([2, 4, 6, 8]) {
                    *sum += energy.pow(power);
                }
            }
        }
    }
    assert_eq!(spectral, [360, 5400, 108360, 2475000]);
    let (boson, fermion) = hopping(2, 3);
    assert_eq!(even_traces::<4>(&fermion), spectral);
    assert_eq!(even_traces::<4>(&boson), [360, 6936, 223560, 8992248]);
}
