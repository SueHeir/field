use field_amr::{ForestMesh, ForestSpec};
use field_core::FvMesh;

const PRIME: i32 = 101;
type Edge = (usize, usize);

struct Framework {
    points: Vec<[i32; 3]>,
    bars: Vec<Edge>,
    spokes: Vec<Edge>,
}

fn framework(depth: u8, scale: i32) -> Framework {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], depth)],
    });
    let local: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&i| mesh.is_local_cell(i))
        .collect();
    assert_eq!(local.len(), mesh.n_local_cells());
    let points: Vec<_> = local
        .iter()
        .copied()
        .map(|i| {
            mesh.cell_centroid(i).map(|x| {
                let scaled = x * f64::from(scale);
                let integer = scaled as i32;
                assert_eq!(scaled, f64::from(integer));
                integer
            })
        })
        .collect();
    let mut bars = Vec::new();
    let mut spokes = Vec::new();
    mesh.for_each_face(&mut |face| {
        let (i, j) = (face.owner, face.other);
        if !mesh.is_local_cell(i) || !mesh.is_local_cell(j) {
            return;
        }
        let i = local.binary_search(&i).expect("local owner");
        let j = local.binary_search(&j).expect("local neighbor");
        match (points[i][0] > scale, points[j][0] > scale) {
            (true, true) => bars.push((i, j)),
            (false, true) => spokes.push((i, j)),
            (true, false) => spokes.push((j, i)),
            (false, false) => panic!("unexpected coarse-coarse face"),
        }
    });
    spokes.sort_unstable_by_key(|&(_, fine)| points[fine]);
    Framework {
        points,
        bars,
        spokes,
    }
}

impl Framework {
    fn constraints(&self, spokes: &[Edge]) -> Vec<Vec<i32>> {
        let mut rows = Vec::new();
        for &(i, j) in self.bars.iter().chain(spokes) {
            let delta = |axis: usize| self.points[i][axis] - self.points[j][axis];
            for (a, b) in [(1, 2), (2, 0), (0, 1)] {
                let mut row = vec![0; 3 * self.points.len()];
                row[3 * i + b] = delta(a);
                row[3 * i + a] = -delta(b);
                row[3 * j + b] = -delta(a);
                row[3 * j + a] = delta(b);
                rows.push(row);
            }
        }
        rows
    }
}

fn rank(mut rows: Vec<Vec<i32>>) -> usize {
    let mut n = 0;
    for col in 0..rows[0].len() {
        let Some(pivot) = (n..rows.len()).find(|&r| rows[r][col].rem_euclid(PRIME) != 0) else {
            continue;
        };
        rows.swap(n, pivot);
        let (top, below) = rows.split_at_mut(n + 1);
        let pivot = &top[n][col..];
        for row in below {
            let factor = row[col];
            if factor != 0 {
                for (x, &y) in row[col..].iter_mut().zip(pivot) {
                    *x = (pivot[0] * *x - factor * y).rem_euclid(PRIME);
                }
            }
        }
        n += 1;
    }
    n
}

#[test]
fn depth_one_spoke_prefixes_and_single_omissions() {
    let graph = framework(1, 4);
    assert_eq!(graph.points.len(), 9);
    assert_eq!(graph.bars.len(), 12);
    assert_eq!(graph.spokes.len(), 4);
    for (count, expected) in [18, 20, 21, 22, 22].into_iter().enumerate() {
        assert_eq!(
            rank(graph.constraints(&graph.spokes[..count])),
            expected,
            "{count} spokes"
        );
    }
    for omitted in 0..4 {
        let mut kept = graph.spokes.clone();
        kept.remove(omitted);
        assert_eq!(
            rank(graph.constraints(&kept)),
            22,
            "omitted spoke {omitted}"
        );
    }
}

#[test]
fn depth_two_kernel_has_seven_independent_redrawings() {
    let graph = framework(2, 8);
    assert_eq!(graph.points.len(), 65);
    assert_eq!(graph.bars.len(), 144);
    assert_eq!(graph.spokes.len(), 16);
    let rows = graph.constraints(&graph.spokes);
    let width = 3 * graph.points.len();
    let mut modes = Vec::new();
    for axis in 0..3 {
        let mut translation = vec![0; width];
        for cell in translation.as_chunks_mut::<3>().0 {
            cell[axis] = 1;
        }
        modes.push(translation);
    }
    modes.push(graph.points.iter().flatten().copied().collect());
    for cut in [10, 12, 14] {
        modes.push(
            graph
                .points
                .iter()
                .flat_map(|p| [i32::from(p[0] > cut), 0, 0])
                .collect(),
        );
    }
    for (m, mode) in modes.iter().enumerate() {
        assert_eq!(mode.len(), width);
        for (r, row) in rows.iter().enumerate() {
            let dot: i32 = row.iter().zip(mode).map(|(a, b)| a * b).sum();
            assert_eq!(dot.rem_euclid(PRIME), 0, "mode {m}, row {r}");
        }
    }
    assert_eq!(rank(modes), 7);
    let constraint_rank = rank(rows);
    assert_eq!(constraint_rank, 188);
    assert_eq!(width - constraint_rank, 7);
}
