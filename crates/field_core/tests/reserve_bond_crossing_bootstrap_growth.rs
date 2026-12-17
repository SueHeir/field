use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

fn interior_bonds(nx: usize) -> Vec<(usize, usize)> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 3,
        nz: 1,
        ng: 1,
        ..Default::default()
    });
    let mut cells = Vec::new();
    for i in 0..nx {
        for j in 0..3 {
            cells.push(mesh.idx(i, j, 0));
        }
    }
    let local = |id| cells.iter().position(|&c| c == id).expect("interior cell");
    let mut bonds = Vec::new();
    mesh.for_each_face(&mut |face| {
        if face.patch.is_none() {
            bonds.push((local(face.owner), local(face.other)));
        }
    });
    bonds
}

#[test]
fn left_to_right_crossings_by_occupied_bond_count() {
    let bonds = interior_bonds(3);
    assert_eq!(bonds.len(), 12);
    let left = 0b000_000_111;
    let right = 0b111_000_000;
    let mut counts = [0; 13];

    for occupied in 0u16..(1 << bonds.len()) {
        let mut reached = left;
        loop {
            let before = reached;
            for (bit, &(a, b)) in bonds.iter().enumerate() {
                let pair = (1 << a) | (1 << b);
                if occupied & (1 << bit) != 0 && reached & pair != 0 {
                    reached |= pair;
                }
            }
            if reached == before {
                break;
            }
        }
        if reached & right != 0 {
            counts[occupied.count_ones() as usize] += 1;
        }
    }
    assert_eq!(
        counts,
        [0, 0, 3, 34, 162, 422, 671, 690, 473, 218, 66, 12, 1]
    );
}

#[test]
fn two_neighbor_bootstrap_fills_by_initial_population() {
    let bonds = interior_bonds(4);
    assert_eq!(bonds.len(), 17);
    let mut neighbors = [0u16; 12];
    for (a, b) in bonds {
        neighbors[a] |= 1 << b;
        neighbors[b] |= 1 << a;
    }
    let full = (1u16 << neighbors.len()) - 1;
    let mut counts = [0; 13];

    for initial in 0..=full {
        let mut occupied = initial;
        loop {
            let mut next = occupied;
            for (cell, &adjacent) in neighbors.iter().enumerate() {
                if (occupied & adjacent).count_ones() >= 2 {
                    next |= 1 << cell;
                }
            }
            if next == occupied {
                break;
            }
            occupied = next;
        }
        if occupied == full {
            counts[initial.count_ones() as usize] += 1;
        }
    }
    assert_eq!(
        counts,
        [0, 0, 0, 0, 132, 448, 704, 704, 475, 218, 66, 12, 1]
    );
}
