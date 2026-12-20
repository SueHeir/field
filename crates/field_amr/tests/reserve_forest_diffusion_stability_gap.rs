use field_amr::{ForestMesh, ForestSpec};
use field_core::{two_point_laplacian, FvMesh};

type Matrix = [[i128; 9]; 9];
const W: [i128; 9] = [8, 1, 1, 1, 1, 1, 1, 1, 1];

fn scaled_laplacian() -> Matrix {
    let mesh = ForestMesh::from_spec(&ForestSpec {
        ncx: 2,
        ncy: 1,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [2.0, 1.0, 1.0],
        depth: vec![([1, 0, 0], 1)],
    });
    assert_eq!(mesh.n_local_cells(), 9);
    let mut cells: Vec<_> = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .collect();
    cells.sort_by(|&a, &b| mesh.cell_centroid(a)[0].total_cmp(&mesh.cell_centroid(b)[0]));
    let cells: [usize; 9] = cells.try_into().unwrap();
    assert_eq!(
        cells.map(|c| mesh.cell_centroid(c)[0]),
        [0.5, 1.25, 1.25, 1.25, 1.25, 1.75, 1.75, 1.75, 1.75]
    );
    assert_eq!(
        cells.map(|c| 8.0 * mesh.cell_volume(c)),
        W.map(|w| w as f64)
    );

    let mut a = [[0; 9]; 9];
    for (j, &source) in cells.iter().enumerate() {
        let mut u = vec![0.0; mesh.n_cells_total()];
        u[source] = 1.0;
        mesh.for_each_face(&mut |f| {
            assert!(mesh.is_local_cell(f.owner));
            if !mesh.is_local_cell(f.other) {
                u[f.other] = u[f.owner];
            }
        });
        let lu = two_point_laplacian(&mesh, &u);
        for (i, &cell) in cells.iter().enumerate() {
            let x = 3.0 * lu[cell];
            assert!(
                x.is_finite() && (x - x.round()).abs() <= 1e-12,
                "A[{i},{j}] = {x}"
            );
            a[i][j] = x.round() as i128;
        }
    }
    a
}

fn shifted(mut a: Matrix, m: i128) -> Matrix {
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += m;
    }
    a
}

#[test]
fn positivity_holds_at_three_over_44_but_fails_at_three_over_40() {
    let a = scaled_laplacian();
    let mut zeros = Vec::new();
    for (i, row) in shifted(a, 44).iter().enumerate() {
        assert!(row.iter().all(|&x| x >= 0));
        assert_eq!(row.iter().sum::<i128>(), 44);
        if row[i] == 0 {
            zeros.push(i);
        }
    }
    assert_eq!(zeros, [1, 2, 3, 4]);

    // At dt = 3/m the update is B/m. A negative entry gives a negative
    // output for the nonnegative basis vector selecting that column.
    let mut negatives = Vec::new();
    for (i, row) in shifted(a, 40).iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            if x < 0 {
                negatives.push((i, j, x));
            }
        }
    }
    assert_eq!(negatives, [(1, 1, -4), (2, 2, -4), (3, 3, -4), (4, 4, -4)]);
}

fn energy_gap(a: Matrix, m: i128) -> Matrix {
    let b = shifted(a, m);
    let mut h = [[0; 9]; 9];
    for (i, row) in h.iter_mut().enumerate() {
        for (j, entry) in row.iter_mut().enumerate() {
            let gram: i128 = (0..9).map(|k| b[k][i] * W[k] * b[k][j]).sum();
            *entry = (if i == j { m * m * W[i] } else { 0 }) - gram;
        }
        assert_eq!(row.iter().sum::<i128>(), 0, "H({m}) row {i}");
    }
    h
}

fn fine_minor(h: &Matrix, n: usize) -> i128 {
    // Each permutation picks one unused column per row. Its sign accumulates
    // one inversion for each remaining smaller column skipped at a pick.
    fn expand(h: &Matrix, row: usize, mut columns: usize) -> i128 {
        if columns == 0 {
            return 1;
        }
        let available = columns;
        let mut sum = 0;
        let mut sign = 1;
        while columns != 0 {
            let col = columns.trailing_zeros() as usize;
            let bit = 1 << col;
            sum += sign * h[row][col] * expand(h, row + 1, available ^ bit);
            sign = -sign;
            columns ^= bit;
        }
        sum
    }
    expand(h, 1, ((1 << n) - 1) << 1)
}

#[test]
fn weighted_energy_contracts_at_three_over_40_but_not_three_over_38() {
    // Unlike entrywise positivity, energy contraction requires H to be
    // positive semidefinite: u^T H u is m² times the weighted energy loss.
    // H is symmetric and kills constants, so subtracting u[0] everywhere
    // preserves the form and pins the coarse coordinate to zero.
    let a = scaled_laplacian();
    let h = energy_gap(a, 40);
    for n in 1..=8 {
        assert!(fine_minor(&h, n) > 0, "Sylvester minor {n}");
    }
    assert!(fine_minor(&energy_gap(a, 38), 8) < 0);
}
