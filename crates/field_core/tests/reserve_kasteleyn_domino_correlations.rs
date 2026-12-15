use field_core::{two_point_laplacian, FvMesh, UniformMesh, UniformMeshConfig};

const BLACK: [usize; 8] = [0, 2, 5, 7, 8, 10, 13, 15];
const WHITE: [usize; 8] = [1, 3, 4, 6, 9, 11, 12, 14];
type Matrix = [[i64; 8]; 8];

fn kasteleyn(h: f64) -> Matrix {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [4.0, 4.0 * h, 1.0],
        ..Default::default()
    });
    let mut cells = [None; 16];
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let [x, y, _] = mesh.cell_centroid(c);
        let id = x as usize + 4 * ((y / h) as usize);
        assert!(cells[id].replace(c).is_none());
    }
    let cells = cells.map(|c| c.expect("missing owned square"));
    let mut matrix = [[0; 8]; 8];
    for (j, w) in WHITE.into_iter().enumerate() {
        let mut impulse = vec![0.0; mesh.n_cells_total()];
        impulse[cells[w]] = 1.0;
        let lap = two_point_laplacian(&mesh, &impulse);
        for (i, b) in BLACK.into_iter().enumerate() {
            let value = lap[cells[b]];
            assert!(
                value.is_finite() && value.fract() == 0.0 && value.abs() <= 4.0,
                "entry ({b}, {w}) = {value}"
            );
            let x = b % 4;
            let sign = if x == w % 4 && x % 2 == 1 { -1 } else { 1 };
            matrix[i][j] = sign * value as i64;
        }
    }
    matrix
}

fn determinant(matrix: &Matrix, rows: &[usize], cols: &[usize]) -> i64 {
    let Some((&row, rest)) = rows.split_first() else {
        return 1;
    };
    let mut sum = 0;
    for (position, &col) in cols.iter().enumerate() {
        let entry = matrix[row][col];
        if entry != 0 {
            let mut remaining = cols.to_vec();
            remaining.remove(position);
            let sign = if position % 2 == 0 { 1 } else { -1 };
            sum += sign * entry * determinant(matrix, rest, &remaining);
        }
    }
    sum
}

fn count(matrix: &Matrix, forced: &[(usize, usize)]) -> i64 {
    let rows: Vec<_> = (0..8)
        .filter(|&i| !forced.iter().any(|&(b, _)| b == BLACK[i]))
        .collect();
    let cols: Vec<_> = (0..8)
        .filter(|&j| !forced.iter().any(|&(_, w)| w == WHITE[j]))
        .collect();
    assert_eq!(
        (rows.len(), cols.len()),
        (8 - forced.len(), 8 - forced.len())
    );
    determinant(matrix, &rows, &cols).abs()
}

fn enumerate(free: u16, vertical: usize, histogram: &mut [i64; 9]) {
    if free == 0 {
        histogram[vertical] += 1;
        return;
    }
    let id = free.trailing_zeros();
    let rest = free & !(1 << id);
    if id % 4 < 3 && rest & (1 << (id + 1)) != 0 {
        enumerate(rest & !(1 << (id + 1)), vertical, histogram);
    }
    if id < 12 && rest & (1 << (id + 4)) != 0 {
        enumerate(rest & !(1 << (id + 4)), vertical + 1, histogram);
    }
}

#[test]
fn anisotropic_determinant_matches_weighted_tilings() {
    let mut histogram = [0; 9];
    enumerate(u16::MAX, 0, &mut histogram);
    assert_eq!(histogram, [1, 0, 9, 0, 16, 0, 9, 0, 1]);
    let weighted: i64 = histogram
        .iter()
        .enumerate()
        .map(|(v, n)| n * 4_i64.pow(v as u32))
        .sum();
    assert_eq!(weighted, 106_641);
    assert_eq!(count(&kasteleyn(0.5), &[]), weighted);
}

#[test]
fn horizontal_domino_minors_give_negative_covariance() {
    let matrix = kasteleyn(1.0);
    let a = (0, 1);
    let b = (5, 6);
    let total = count(&matrix, &[]);
    let na = count(&matrix, &[a]);
    let nb = count(&matrix, &[b]);
    let nab = count(&matrix, &[a, b]);
    assert_eq!((total, na, nb, nab), (36, 18, 6, 1));
    assert_eq!(18 * (nab * total - na * nb), -total * total);
}
