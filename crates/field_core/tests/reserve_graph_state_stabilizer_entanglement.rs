use field_core::operators::face_divergence;
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::{BTreeMap, BTreeSet};

fn odd_masks([nx, ny, nz]: [usize; 3]) -> Vec<usize> {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [nx as f64, ny as f64, nz as f64],
        ..Default::default()
    });
    let cells: Vec<_> = (0..nx * ny * nz)
        .map(|i| {
            let c = mesh.idx(i % nx, i / nx % ny, i / (nx * ny));
            assert!(mesh.is_local_cell(c));
            assert_eq!(mesh.cell_volume(c), 1.0);
            c
        })
        .collect();

    (0..1usize << cells.len())
        .map(|s| {
            let mut u = vec![0.0; mesh.n_cells_total()];
            let mut degree = vec![0usize; u.len()];
            for (i, &c) in cells.iter().enumerate() {
                u[c] = ((s >> i) & 1) as f64;
            }
            let div = face_divergence(&mesh, |f| {
                if !mesh.is_local_cell(f.owner) || !mesh.is_local_cell(f.other) {
                    return 0.0;
                }
                degree[f.owner] += 1;
                degree[f.other] += 1;
                u[f.other] - u[f.owner]
            });
            let mut mask = 0;
            for (i, &c) in cells.iter().enumerate() {
                let count = div[c] + degree[c] as f64 * u[c];
                assert!((0.0..=degree[c] as f64).contains(&count));
                assert_eq!(count.fract(), 0.0, "subset {s:#b}, site {i}");
                mask |= (count as usize & 1) << i;
            }
            mask
        })
        .collect()
}

#[test]
fn rectangle_stabilizer_weights() {
    let odd = odd_masks([3, 2, 1]);
    let generators: Vec<_> = (0usize..6)
        .map(|v| {
            let mut z = 0usize;
            for w in 0usize..6 {
                if (v % 3).abs_diff(w % 3) + (v / 3).abs_diff(w / 3) == 1 {
                    z |= 1 << w;
                }
            }
            (1usize << v, z)
        })
        .collect();
    let mut weights = [0; 7];
    for (s, neighbors) in odd.into_iter().enumerate() {
        let (mut x, mut z) = (0, 0);
        for &(gx, gz) in &generators {
            if s & gx != 0 {
                x ^= gx;
                z ^= gz;
            }
        }
        let support = s | neighbors;
        assert_eq!(support, x | z, "subset {s:#08b}");
        weights[support.count_ones() as usize] += 1;
    }
    assert_eq!(weights, [1, 0, 0, 8, 21, 24, 10]);
}

fn cube_sign(state: usize) -> i64 {
    let mut sign = 1;
    for v in 0usize..8 {
        for w in v + 1..8 {
            let distance: usize = (0..3)
                .map(|axis| ((v >> axis) & 1).abs_diff((w >> axis) & 1))
                .sum();
            if distance == 1 && state & (1 << v) != 0 && state & (1 << w) != 0 {
                sign = -sign;
            }
        }
    }
    sign
}

fn assignments(mask: usize) -> Vec<usize> {
    (0..256).filter(|&s| s & !mask == 0).collect()
}

#[test]
fn cube_balanced_cut_ranks_and_purities() {
    let odd = odd_masks([2, 2, 2]);
    let signs: Vec<_> = (0..256).map(cube_sign).collect();
    let mut ranks = BTreeMap::new();
    for a in (0usize..256).filter(|a| a.count_ones() == 4) {
        let b = 255 ^ a;
        let rows = assignments(a);
        let cols = assignments(b);
        let images: BTreeSet<_> = rows.iter().map(|&s| odd[s] & b).collect();
        let rank = images.len();
        *ranks.entry(rank).or_insert(0) += 1;

        assert_eq!((rows.len(), cols.len()), (16, 16));
        let matrix: [[i64; 16]; 16] =
            std::array::from_fn(|i| std::array::from_fn(|j| signs[rows[i] | cols[j]]));
        let mut gram_squared = 0;
        for row in &matrix {
            for other in &matrix {
                let dot: i64 = row.iter().zip(other).map(|(x, y)| x * y).sum();
                gram_squared += dot * dot;
            }
        }
        assert_eq!(rank as i64 * gram_squared, 65_536, "cut {a:#010b}");
    }
    assert_eq!(ranks, BTreeMap::from([(4, 14), (16, 56)]));
}
