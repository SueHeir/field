use field_core::{
    halo_exchange_forward, FieldData, FvMesh, HaloPeriodicity, HaloTopology, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_mpi::SingleProcessComm;

#[derive(FieldData)]
struct TritField {
    #[forward]
    values: Vec<f64>,
}

fn ring(nx: usize) -> UniformMesh {
    UniformMesh::from_config_periodic(
        &UniformMeshConfig {
            nx,
            ny: 1,
            nz: 1,
            ng: 1,
            ..Default::default()
        },
        HaloTopology::FaceOnly,
        HaloPeriodicity::on([true, false, false]),
    )
}

fn step<const N: usize>(mesh: &UniformMesh, state: &[i32; N]) -> [i32; N] {
    let mut field = TritField {
        values: vec![-9.0; mesh.n_cells_total()],
    };
    for (i, &value) in state.iter().enumerate() {
        field.values[mesh.idx(i, 0, 0)] = f64::from(value);
    }
    halo_exchange_forward(mesh.halo_plan(), &mut field, &SingleProcessComm::new());

    let read = |x| {
        let v = field.values[mesh.idx_raw(x, 1, 1)];
        match v {
            0.0 => 0_i32,
            1.0 => 1,
            2.0 => 2,
            _ => panic!("invalid trit at raw x={x}: {v}"),
        }
    };
    std::array::from_fn(|i| (read(i + 1) - read(i)).rem_euclid(3))
}

#[test]
fn impulse_follows_signed_binomials_until_extinction() {
    let mesh = ring(27);
    let mut state = [0; 27];
    state[25] = 1;
    let mut total = 0;
    for t in 0..27 {
        let mut signed_choose = 1_i64;
        for k in 0..27 {
            let i = (25 + k) % 27;
            let expected = if k <= t {
                signed_choose.rem_euclid(3)
            } else {
                0
            };
            assert_eq!(i64::from(state[i]), expected, "t={t}, site={i}");
            if k < t {
                signed_choose = -signed_choose * (t - k) as i64 / (k + 1) as i64;
            }
        }
        let count = state.iter().filter(|&&v| v != 0).count();
        assert!(count > 0, "early extinction at t={t}");
        total += count;
        state = step(&mesh, &state);
    }
    assert_eq!(total, 216);
    assert_eq!(state, [0; 27]);
}

type Matrix = [[i32; 12]; 12];

fn nullity(mut rows: Matrix) -> usize {
    let mut rank = 0;
    for col in 0..12 {
        let Some(pivot) = (rank..12).find(|&r| rows[r][col] != 0) else {
            continue;
        };
        rows.swap(rank, pivot);
        let basis = rows[rank];
        for row in &mut rows[rank + 1..] {
            // Both nonzero trits are their own inverses.
            let factor = row[col] * basis[col];
            for (entry, p) in row.iter_mut().zip(basis) {
                *entry = (*entry - factor * p).rem_euclid(3);
            }
        }
        rank += 1;
    }
    12 - rank
}

#[test]
fn twelve_site_fixed_spaces_and_first_impulse_repeat() {
    let mesh = ring(12);
    let mut columns: Matrix = std::array::from_fn(|j| std::array::from_fn(|i| i32::from(i == j)));
    let mut history = vec![columns[0]];
    // Degrees of gcd((1-x)^t - 1, (x-1)^3 (x+1)^3 (x^2+1)^3) over GF(3).
    let checkpoints = [
        (1, 0),
        (2, 1),
        (3, 0),
        (4, 1),
        (6, 3),
        (8, 3),
        (12, 3),
        (24, 9),
    ];
    for t in 1..=27 {
        for column in &mut columns {
            *column = step(&mesh, column);
        }
        if let Some(&(_, expected)) = checkpoints.iter().find(|&&(time, _)| time == t) {
            let difference: Matrix = std::array::from_fn(|i| {
                std::array::from_fn(|j| (columns[j][i] - i32::from(i == j)).rem_euclid(3))
            });
            assert_eq!(nullity(difference), expected, "t={t}");
        }
        let previous = history.iter().position(|state| *state == columns[0]);
        assert_eq!(previous, (t == 27).then_some(3), "t={t}");
        history.push(columns[0]);
    }
}
