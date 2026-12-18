use field_core::{
    halo_exchange_forward, FieldData, FvMesh, HaloPeriodicity, HaloTopology, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_mpi::SingleProcessComm;
use std::collections::BTreeMap;

#[derive(FieldData)]
struct Life {
    #[forward]
    alive: Vec<f64>,
}

fn torus(nx: usize, ny: usize) -> UniformMesh {
    UniformMesh::from_config_periodic(
        &UniformMeshConfig {
            nx,
            ny,
            nz: 1,
            ng: 1,
            ..Default::default()
        },
        HaloTopology::Full26,
        HaloPeriodicity::on([true, true, false]),
    )
}

fn step<const W: usize, const H: usize>(
    mesh: &UniformMesh,
    board: [[bool; W]; H],
) -> [[bool; W]; H] {
    let mut field = Life {
        alive: vec![f64::NAN; mesh.n_cells_total()],
    };
    for (y, row) in board.iter().enumerate() {
        for (x, &alive) in row.iter().enumerate() {
            field.alive[mesh.idx(x, y, 0)] = f64::from(alive);
        }
    }
    halo_exchange_forward(mesh.halo_plan(), &mut field, &SingleProcessComm::new());

    std::array::from_fn(|y| {
        std::array::from_fn(|x| {
            let mut count = 0;
            for j in y..=y + 2 {
                for i in x..=x + 2 {
                    if (i, j) == (x + 1, y + 1) {
                        continue;
                    }
                    let v = field.alive[mesh.idx_raw(i, j, 1)];
                    assert!(
                        v == 0.0 || v == 1.0,
                        "nonbinary neighbor at raw ({i},{j},1): {v}"
                    );
                    count += v as u8;
                }
            }
            count == 3 || (count == 2 && board[y][x])
        })
    })
}

#[test]
fn glider_translates_diagonally_every_four_steps() {
    let mesh = torus(11, 9);
    let translated = |t: usize| {
        let mut board = [[false; 11]; 9];
        for (x, y) in [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)] {
            board[(7 + y + t) % 9][(9 + x + t) % 11] = true;
        }
        board
    };
    let mut board = translated(0);
    for t in 1..=11 {
        for _ in 0..4 {
            board = step(&mesh, board);
        }
        assert_eq!(board, translated(t), "after {} steps", 4 * t);
    }
}

#[test]
fn exhaustive_four_by_three_preimage_spectrum() {
    let mesh = torus(4, 3);
    let mut predecessors = vec![0usize; 4096];
    for mask in 0..4096 {
        let board: [[bool; 4]; 3] =
            std::array::from_fn(|y| std::array::from_fn(|x| mask & (1 << (4 * y + x)) != 0));
        let output = step(&mesh, board)
            .into_iter()
            .flatten()
            .enumerate()
            .fold(0usize, |bits, (i, alive)| bits | (usize::from(alive) << i));
        predecessors[output] += 1;
    }
    assert_eq!(predecessors[0], 1251);
    let mut spectrum = BTreeMap::new();
    for n in predecessors {
        *spectrum.entry(n).or_insert(0) += 1;
    }
    assert_eq!(
        spectrum,
        BTreeMap::from([
            (0, 3756),
            (1, 40),
            (2, 18),
            (3, 132),
            (9, 72),
            (10, 24),
            (15, 30),
            (19, 4),
            (20, 12),
            (81, 1),
            (102, 4),
            (115, 2),
            (1251, 1),
        ])
    );
}
