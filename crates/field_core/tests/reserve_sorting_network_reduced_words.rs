use field_core::operators::face_divergence;
use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use std::collections::BTreeMap;

struct Board<const N: usize> {
    mesh: UniformMesh,
    cells: [usize; N],
}

impl<const N: usize> Board<N> {
    fn new(nx: usize, ny: usize, xy: [(usize, usize); N]) -> Self {
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx,
            ny,
            nz: 1,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [nx as f64, ny as f64, 1.0],
            ..Default::default()
        });
        assert_eq!(mesh.n_local_cells(), N);
        let mut cells = [None; N];
        for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
            let [x, y, _] = mesh.cell_centroid(c);
            let pos = (x.floor() as usize, y.floor() as usize);
            let label = xy.iter().position(|&p| p == pos).unwrap();
            assert!(cells[label].replace(c).is_none());
            assert_eq!(mesh.cell_volume(c), 1.0);
        }
        Self {
            mesh,
            cells: cells.map(Option::unwrap),
        }
    }

    fn compare(&self, state: [u8; N], (i, j): (usize, usize)) -> [u8; N] {
        assert!(i < j);
        let (a, b) = (self.cells[i], self.cells[j]);
        let mut hits = 0;
        let delta = face_divergence(&self.mesh, |f| {
            let (desired, current) = if (f.owner, f.other) == (a, b) {
                (state[i].min(state[j]), state[i])
            } else if (f.owner, f.other) == (b, a) {
                (state[i].max(state[j]), state[j])
            } else {
                return 0.0;
            };
            hits += 1;
            f64::from(desired) - f64::from(current)
        });
        assert_eq!(hits, 1);
        for (c, &d) in delta.iter().enumerate() {
            if c != a && c != b {
                assert_eq!(d, 0.0);
            }
        }
        let out: [u8; N] = std::array::from_fn(|k| {
            let value = f64::from(state[k]) + delta[self.cells[k]];
            assert_eq!(value, f64::from(value as u8));
            value as u8
        });
        assert_eq!(out.iter().sum::<u8>(), state.iter().sum::<u8>());
        let mut expected = state;
        if state[i] > state[j] {
            expected.swap(i, j);
        }
        assert_eq!(out, expected);
        out
    }
}

fn inversions(s: [u8; 6]) -> usize {
    (0..6)
        .map(|i| s[i + 1..].iter().filter(|&&v| v < s[i]).count())
        .sum()
}

fn paths(board: &Board<6>, s: [u8; 6], depth: usize, memo: &mut BTreeMap<[u8; 6], u64>) -> u64 {
    assert_eq!(depth + inversions(s), 15);
    if s == [1, 2, 3, 4, 5, 6] {
        assert_eq!(depth, 15);
        return 1;
    }
    if let Some(&count) = memo.get(&s) {
        return count;
    }
    let mut count = 0;
    for i in 0..5 {
        if s[i] > s[i + 1] {
            count += paths(board, board.compare(s, (i, i + 1)), depth + 1, memo);
        }
    }
    assert!(count > 0);
    memo.insert(s, count);
    count
}

#[test]
fn reverse_line_reduced_words() {
    let board = Board::<6>::new(6, 1, std::array::from_fn(|i| (i, 0)));
    let start = [6, 5, 4, 3, 2, 1];
    assert_eq!(inversions(start), 15);
    let mut memo = BTreeMap::new();
    let first: [u64; 5] =
        std::array::from_fn(|i| paths(&board, board.compare(start, (i, i + 1)), 1, &mut memo));
    assert_eq!(first, [48048, 64064, 68640, 64064, 48048]);
    let total = first.iter().sum::<u64>();
    assert_eq!(total, 292864);
    let hooks = (1u32..=5)
        .map(|i| u64::from(2 * i - 1).pow(6 - i))
        .product::<u64>();
    assert_eq!(total * hooks, (1..=15).product::<u64>());
}

const EDGES: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (0, 3)];

fn verify_permutations(board: &Board<4>, word: &[usize]) {
    let mut checked = 0;
    for code in 0usize..256 {
        let input: [u8; 4] = std::array::from_fn(|i| ((code >> (2 * i)) & 3) as u8);
        if !(0..4).all(|v| input.contains(&v)) {
            continue;
        }
        let output = word.iter().fold(input, |s, &e| board.compare(s, EDGES[e]));
        assert_eq!(output, [0, 1, 2, 3], "{word:?} on {input:?}");
        checked += 1;
    }
    assert_eq!(checked, 24);
}

#[test]
fn cyclic_square_sorting_words() {
    let board = Board::new(2, 2, [(0, 0), (1, 0), (1, 1), (0, 1)]);
    let inputs: [[u8; 4]; 16] =
        std::array::from_fn(|mask| std::array::from_fn(|i| ((mask >> i) & 1) as u8));
    let transitions = EDGES.map(|edge| {
        inputs.map(|s| {
            let out = board.compare(s, edge);
            inputs.iter().position(|&input| input == out).unwrap()
        })
    });
    let mut counts = [0; 7];
    for (len, count) in counts.iter_mut().enumerate() {
        for code in 0usize..4usize.pow(len as u32) {
            let word: Vec<_> = (0..len).map(|i| (code >> (2 * i)) & 3).collect();
            if (0..16).all(|mask| {
                let result = word.iter().fold(mask, |s, &e| transitions[e][s]);
                inputs[result].is_sorted()
            }) {
                *count += 1;
                if len == 5 {
                    verify_permutations(&board, &word);
                }
            }
        }
    }
    assert_eq!(counts, [0, 0, 0, 0, 0, 4, 110]);
}
