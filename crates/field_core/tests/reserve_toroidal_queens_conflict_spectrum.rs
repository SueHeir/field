use field_core::{
    halo_exchange_forward, FieldData, FvMesh, HaloPeriodicity, HaloTopology, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_mpi::SingleProcessComm;
use std::collections::{BTreeMap, BTreeSet};

#[derive(FieldData)]
struct CellIds {
    #[forward]
    id: Vec<f64>,
}

fn diagonal_attacks(n: usize) -> Vec<BTreeSet<usize>> {
    let mesh = UniformMesh::from_config_periodic(
        &UniformMeshConfig {
            nx: n,
            ny: n,
            nz: 1,
            ng: 1,
            ..Default::default()
        },
        HaloTopology::Full26,
        HaloPeriodicity::on([true, true, false]),
    );
    let mut cells = CellIds {
        id: vec![f64::NAN; mesh.n_cells_total()],
    };
    for y in 0..n {
        for x in 0..n {
            cells.id[mesh.idx(x, y, 0)] = (y * n + x) as f64;
        }
    }
    halo_exchange_forward(mesh.halo_plan(), &mut cells, &SingleProcessComm::new());

    let mut successors = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            successors.push([x + 2, x].map(|i| {
                let j = y + 2;
                let id = cells.id[mesh.idx_raw(i, j, 1)];
                assert!(
                    (0.0..(n * n) as f64).contains(&id) && id.fract() == 0.0,
                    "invalid cell ID {id} at raw ({i}, {j}, 1)"
                );
                id as usize
            }));
        }
    }

    (0..n * n)
        .map(|start| {
            let mut attacked = BTreeSet::new();
            // `cell` changes inside the loop, so there is no single row to iterate over.
            #[allow(clippy::needless_range_loop)]
            for direction in 0..2 {
                let mut cell = start;
                for _ in 1..n {
                    cell = successors[cell][direction];
                    attacked.insert(cell);
                }
            }
            attacked
        })
        .collect()
}

fn enumerate<const N: usize>(mut visit: impl FnMut([usize; N], usize)) {
    fn permute<const N: usize>(
        columns: &mut [usize; N],
        row: usize,
        visit: &mut impl FnMut([usize; N]),
    ) {
        if row == N {
            visit(*columns);
            return;
        }
        for i in row..N {
            columns.swap(row, i);
            permute(columns, row + 1, visit);
            columns.swap(row, i);
        }
    }

    let attacks = diagonal_attacks(N);
    let mut columns = std::array::from_fn(|x| x);
    permute(&mut columns, 0, &mut |placement| {
        let queens: [usize; N] = std::array::from_fn(|y| y * N + placement[y]);
        let mut conflicts = 0;
        for (row, &queen) in queens.iter().enumerate() {
            for other in &queens[row + 1..] {
                if attacks[queen].contains(other) {
                    conflicts += 1;
                }
            }
        }
        visit(placement, conflicts);
    });
}

#[test]
fn six_queens_conflict_spectrum() {
    let mut histogram = BTreeMap::new();
    enumerate::<6>(|_, conflicts| *histogram.entry(conflicts).or_insert(0) += 1);
    assert_eq!(
        histogram,
        BTreeMap::from([(3, 180), (5, 360), (7, 108), (9, 24), (11, 36), (15, 12)])
    );
}

#[test]
fn seven_queens_solutions_are_exactly_the_affine_family() {
    let mut solutions = BTreeSet::new();
    enumerate::<7>(|placement, conflicts| {
        if conflicts == 0 {
            assert!(solutions.insert(placement));
        }
    });
    let expected: BTreeSet<[usize; 7]> = (2..=5)
        .flat_map(|a| (0..7).map(move |b| std::array::from_fn(|y| (a * y + b) % 7)))
        .collect();
    assert_eq!(solutions.len(), 28);
    assert_eq!(solutions, expected);
}
