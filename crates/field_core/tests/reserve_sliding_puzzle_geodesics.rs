use field_core::operators::face_divergence;
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::{BTreeMap, VecDeque};

struct Slide<const N: usize> {
    source: usize,
    unit: [f64; N],
}

fn slides<const N: usize>([nx, ny, nz]: [usize; 3]) -> [Vec<Slide<N>>; N] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, nz as f64],
        ..Default::default()
    });
    assert_eq!(mesh.n_local_cells(), N);
    let cells: [usize; N] = std::array::from_fn(|i| {
        let c = mesh.idx(i % nx, i / nx % ny, i / (nx * ny));
        assert!(mesh.is_local_cell(c));
        assert_eq!(mesh.cell_volume(c), 1.0);
        c
    });
    let mut moves = std::array::from_fn(|_| Vec::new());
    mesh.for_each_face(&mut |face| {
        if !mesh.is_local_cell(face.owner) || !mesh.is_local_cell(face.other) {
            return;
        }
        let owner = cells.iter().position(|&c| c == face.owner).unwrap();
        let other = cells.iter().position(|&c| c == face.other).unwrap();
        for (blank, source, flux) in [(owner, other, 1.0), (other, owner, -1.0)] {
            let delta = face_divergence(&mesh, |f| {
                if (f.owner, f.other) == (face.owner, face.other) {
                    flux
                } else {
                    0.0
                }
            });
            moves[blank].push(Slide {
                source,
                unit: cells.map(|c| delta[c]),
            });
        }
    });
    moves
}

#[derive(Clone, Copy)]
struct Visit {
    distance: usize,
    paths: u64,
}

fn bfs<const N: usize>(dims: [usize; 3]) -> BTreeMap<[u8; N], Visit> {
    let moves = slides::<N>(dims);
    let start = std::array::from_fn(|i| i as u8);
    let mut visits = BTreeMap::from([(
        start,
        Visit {
            distance: 0,
            paths: 1,
        },
    )]);
    let mut queue = VecDeque::from([start]);
    while let Some(state) = queue.pop_front() {
        let Visit { distance, paths } = visits[&state];
        let blank = state.iter().position(|&v| v == 0).unwrap();
        for slide in &moves[blank] {
            let tile = f64::from(state[slide.source]);
            let next = std::array::from_fn(|i| {
                let value = f64::from(state[i]) + tile * slide.unit[i];
                assert_eq!(value, f64::from(value as u8));
                value as u8
            });
            let mut expected = state;
            expected.swap(blank, slide.source);
            assert_eq!(next, expected);
            let visit = visits.entry(next).or_insert_with(|| {
                queue.push_back(next);
                Visit {
                    distance: distance + 1,
                    paths: 0,
                }
            });
            if visit.distance == distance + 1 {
                visit.paths += paths;
            }
        }
    }
    visits
}

#[test]
fn rectangle_distance_layers_and_shortest_paths() {
    let visits = bfs::<6>([3, 2, 1]);
    let mut histogram = [0; 22];
    for visit in visits.values() {
        histogram[visit.distance] += 1;
    }
    assert_eq!(
        histogram,
        [1, 2, 3, 5, 6, 7, 10, 12, 12, 16, 23, 25, 28, 39, 44, 40, 29, 21, 18, 12, 6, 1]
    );
    let farthest = visits.values().max_by_key(|v| v.distance).unwrap();
    assert_eq!(farthest.paths, 4);
}

fn permutations(state: &mut [u8; 8], first: usize, check: &mut impl FnMut(&[u8; 8])) {
    if first == state.len() {
        check(state);
        return;
    }
    for i in first..state.len() {
        state.swap(first, i);
        permutations(state, first + 1, check);
        state.swap(first, i);
    }
}

#[test]
fn cube_reachability_and_farthest_layer() {
    let visits = bfs::<8>([2, 2, 2]);
    assert_eq!(visits.len(), 20_160);
    assert_eq!(visits.values().map(|v| v.distance).max(), Some(19));
    assert_eq!(visits.values().filter(|v| v.distance == 19).count(), 18);

    let mut checked = 0;
    permutations(&mut [0, 1, 2, 3, 4, 5, 6, 7], 0, &mut |state| {
        let inversions: usize = state
            .iter()
            .enumerate()
            .map(|(i, &v)| state[i + 1..].iter().filter(|&&w| w < v).count())
            .sum();
        let blank = state.iter().position(|&v| v == 0).unwrap();
        let coordinate_sum = blank % 2 + (blank / 2) % 2 + blank / 4;
        assert_eq!(
            visits.contains_key(state),
            inversions % 2 == coordinate_sum % 2,
            "{state:?}"
        );
        checked += 1;
    });
    assert_eq!(checked, 40_320);
}
