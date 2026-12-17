use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

fn open_neighbors(nx: usize, ny: usize) -> Vec<u16> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 1,
        bounds_hi: [nx as f64, ny as f64, 1.0],
        ..Default::default()
    });
    let cells: Vec<_> = (0..nx * ny).map(|s| mesh.idx(s % nx, s / nx, 0)).collect();
    let site = |id| {
        cells
            .iter()
            .position(|&cell| cell == id)
            .expect("interior cell")
    };
    let mut neighbors = vec![0; cells.len()];
    mesh.for_each_face(&mut |face| {
        if face.patch.is_none() {
            let a = site(face.owner);
            let b = site(face.other);
            neighbors[a] |= 1 << b;
            neighbors[b] |= 1 << a;
        }
    });
    neighbors
}

#[test]
fn hard_square_partition_on_4x3() {
    let neighbors = open_neighbors(4, 3);
    let mut counts = [0; 13];
    for mask in 0u16..(1 << neighbors.len()) {
        if neighbors
            .iter()
            .enumerate()
            .all(|(site, &adjacent)| mask & (1 << site) == 0 || mask & adjacent == 0)
        {
            counts[mask.count_ones() as usize] += 1;
        }
    }
    assert_eq!(counts, [1, 12, 49, 84, 61, 18, 2, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn adsorption_jamming_on_3x3() {
    fn visit(neighbors: &[u16], remaining: u16, accepted: u16, counts: &mut [usize; 10]) {
        if remaining == 0 {
            counts[accepted.count_ones() as usize] += 1;
            return;
        }
        for (site, &adjacent) in neighbors.iter().enumerate() {
            let bit = 1 << site;
            if remaining & bit == 0 {
                continue;
            }
            let next = if accepted & adjacent == 0 {
                accepted | bit
            } else {
                accepted
            };
            visit(neighbors, remaining ^ bit, next, counts);
        }
    }

    let neighbors = open_neighbors(3, 3);
    let mut counts = [0; 10];
    visit(&neighbors, (1 << neighbors.len()) - 1, 0, &mut counts);
    assert_eq!(counts, [0, 0, 0, 153_216, 75_264, 134_400, 0, 0, 0, 0]);
}
