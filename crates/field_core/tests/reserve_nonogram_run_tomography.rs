use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::collections::BTreeMap;

type Lines = Vec<Vec<usize>>;

fn chains(n: usize) -> [Lines; 2] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: n,
        ny: n,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [n as f64, n as f64, 1.0],
        ..Default::default()
    });
    assert_eq!(mesh.n_local_cells(), n * n);
    let mut bit = vec![None; mesh.n_cells_total()];
    for y in 0..n {
        for x in 0..n {
            let cell = mesh.idx(x, y, 0);
            assert!(mesh.is_local_cell(cell));
            assert!(bit[cell].replace(y * n + x).is_none());
        }
    }

    let mut next = [BTreeMap::new(), BTreeMap::new()];
    mesh.for_each_face(&mut |face| {
        if face.patch.is_some() {
            return;
        }
        let (axis, low, high) = match face.area_normal {
            [1.0, 0.0, 0.0] => (0, face.owner, face.other),
            [-1.0, 0.0, 0.0] => (0, face.other, face.owner),
            [0.0, 1.0, 0.0] => (1, face.owner, face.other),
            [0.0, -1.0, 0.0] => (1, face.other, face.owner),
            normal => panic!("unexpected interior normal: {normal:?}"),
        };
        assert!(bit[low].is_some() && bit[high].is_some());
        assert!(next[axis].insert(low, high).is_none());
    });

    std::array::from_fn(|axis| {
        let mut lines = Vec::new();
        for line in 0..n {
            let expected = |i| {
                if axis == 0 {
                    mesh.idx(i, line, 0)
                } else {
                    mesh.idx(line, i, 0)
                }
            };
            let mut cell = expected(0);
            let mut positions = Vec::new();
            for i in 0..n {
                assert_eq!(cell, expected(i));
                positions.push(bit[cell].unwrap());
                if i + 1 < n {
                    cell = next[axis].remove(&cell).expect("missing interior edge");
                }
            }
            lines.push(positions);
        }
        assert!(next[axis].is_empty());
        lines
    })
}

fn runs(image: u32, positions: &[usize]) -> Vec<usize> {
    let mut clue = Vec::new();
    let mut length = 0;
    for &bit in positions {
        if image & (1 << bit) != 0 {
            length += 1;
        } else if length > 0 {
            clue.push(length);
            length = 0;
        }
    }
    if length > 0 {
        clue.push(length);
    }
    clue
}

#[test]
fn four_by_four_clue_multiplicities() {
    let [rows, columns] = chains(4);
    let mut counts = BTreeMap::new();
    for image in 0..(1u32 << 16) {
        let clues: Vec<_> = rows
            .iter()
            .chain(&columns)
            .map(|line| runs(image, line))
            .collect();
        *counts.entry(clues).or_insert(0usize) += 1;
    }
    let mut histogram = BTreeMap::new();
    for count in counts.into_values() {
        *histogram.entry(count).or_insert(0usize) += 1;
    }
    assert_eq!(
        histogram,
        BTreeMap::from([
            (1, 52362),
            (2, 5050),
            (3, 422),
            (4, 209),
            (5, 20),
            (6, 112),
            (8, 4),
            (9, 16),
            (24, 1)
        ])
    );
}

fn domain(clue: &[usize]) -> Vec<u32> {
    let masks: Vec<_> = (0..32)
        .filter(|&mask| runs(mask, &[0, 1, 2, 3, 4]) == clue)
        .collect();
    for i in 0..5 {
        assert!(masks.iter().any(|mask| mask & (1 << i) == 0));
        assert!(masks.iter().any(|mask| mask & (1 << i) != 0));
    }
    masks
}

#[test]
fn five_by_five_unique_without_fixed_line_bits() {
    let [rows, columns] = chains(5);
    let row_clues: [&[usize]; 5] = [&[1, 1], &[2], &[1], &[1, 1], &[2]];
    let column_clues: [&[usize]; 5] = [&[2], &[2], &[1, 1], &[1], &[2]];
    let row_domains = row_clues.map(domain);
    let column_domains = column_clues.map(domain);
    let mut candidates = vec![0u32];
    for (row, masks) in rows.iter().zip(row_domains) {
        let mut extended = Vec::new();
        for mask in masks {
            let mut placed = 0;
            for (x, &bit) in row.iter().enumerate() {
                placed |= ((mask >> x) & 1) << bit;
            }
            extended.extend(candidates.iter().map(|image| image | placed));
        }
        candidates = extended;
    }
    let mut solutions = Vec::new();
    for image in candidates {
        if columns.iter().zip(&column_domains).all(|(column, masks)| {
            let mut mask = 0;
            for (y, &bit) in column.iter().enumerate() {
                mask |= ((image >> bit) & 1) << y;
            }
            masks.contains(&mask)
        }) {
            solutions.push(std::array::from_fn::<_, 5, _>(|y| (image >> (5 * y)) & 31));
        }
    }
    assert_eq!(solutions, [[5, 3, 2, 20, 24]]);
}
