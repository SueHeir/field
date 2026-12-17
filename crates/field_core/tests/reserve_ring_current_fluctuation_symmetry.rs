use field_core::{operators, StructuredMesh, UniformMesh, UniformMeshConfig};

const A: [f64; 4] = [2., 3., 4., 5.];
const B: [f64; 4] = [1., 2., 1., 3.];

fn generator() -> [[f64; 4]; 4] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 2,
        ny: 2,
        nz: 1,
        ng: 1,
        bounds_lo: [0.; 3],
        bounds_hi: [2., 4., 3.],
        ..Default::default()
    });
    let cells = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(x, y)| mesh.idx(x, y, 0));
    let mut l = [[0.; 4]; 4];
    for col in 0..4 {
        let mut p = [0.; 4];
        p[col] = 1.;
        let div = operators::face_divergence(&mesh, |face| {
            for i in 0..4 {
                let j = (i + 1) % 4;
                let flux = 6. * (A[i] * p[i] - B[i] * p[j]);
                if (face.owner, face.other) == (cells[i], cells[j]) {
                    return flux;
                }
                if (face.owner, face.other) == (cells[j], cells[i]) {
                    return -flux;
                }
            }
            0.
        });
        for (row, cell) in cells.into_iter().enumerate() {
            l[row][col] = -div[cell];
        }
    }
    l
}

#[test]
fn stationary_population_and_directed_currents() {
    let l = generator();
    let mut m = l;
    m[3] = [1.; 4];
    let mut p = [0., 0., 0., 1.];
    for k in 0..4 {
        let pivot = (k..4)
            .max_by(|&i, &j| m[i][k].abs().total_cmp(&m[j][k].abs()))
            .unwrap();
        m.swap(k, pivot);
        p.swap(k, pivot);
        let d = m[k][k];
        assert_ne!(d, 0.);
        for x in &mut m[k] {
            *x /= d;
        }
        p[k] /= d;
        let row = m[k];
        for i in 0..4 {
            if i == k {
                continue;
            }
            let factor = m[i][k];
            for (x, y) in m[i].iter_mut().zip(row) {
                *x -= factor * y;
            }
            p[i] -= factor * p[k];
        }
    }
    for (i, weight) in [92., 70., 48., 78.].into_iter().enumerate() {
        assert!((p[i] - weight / 288.).abs() <= 1e-13, "p[{i}] = {}", p[i]);
        let residual: f64 = l[i].iter().zip(p).map(|(x, y)| x * y).sum();
        assert!(residual.abs() <= 1e-13, "row {i}: {residual}");
        let j = (i + 1) % 4;
        let current = A[i] * p[i] - B[i] * p[j];
        assert!(
            (current - 114. / 288.).abs() <= 1e-13,
            "{i}->{j}: {current}"
        );
    }
}

type Matrix = [[i128; 4]; 4];

fn determinant(m: Matrix) -> i128 {
    fn permutations(m: &Matrix, mut cols: [usize; 4], row: usize) -> i128 {
        if row == 4 {
            return 1;
        }
        let mut sum = 0;
        for k in row..4 {
            cols.swap(row, k);
            let sign = if k == row { 1 } else { -1 };
            sum += sign * m[row][cols[row]] * permutations(m, cols, row + 1);
            cols.swap(row, k);
        }
        sum
    }
    permutations(&m, [0, 1, 2, 3], 0)
}

#[test]
fn tilted_characteristic_determinant_has_exact_current_symmetry() {
    const SCALE: i128 = 40;
    let l = generator().map(|row| {
        row.map(|x| {
            assert_eq!(x.fract(), 0.);
            x as i128
        })
    });
    for s in [0, 1, 3] {
        let mut m = l.map(|row| row.map(|x| -SCALE * x));
        for (i, row) in m.iter_mut().enumerate() {
            row[i] += SCALE * s;
        }
        let base = determinant(m);
        for pair in [[(2, 1), (1, 40)], [(1, 2), (1, 10)]] {
            let dets = pair.map(|(num, den)| {
                let mut tilted = m;
                tilted[0][3] = m[0][3] * num / den;
                tilted[3][0] = m[3][0] * den / num;
                let det = determinant(tilted);
                let shift =
                    SCALE.pow(4) * (120 * (den - num) * num + 6 * (num - den) * den) / (num * den);
                assert_eq!(det - base, shift, "s={s}, z={num}/{den}");
                assert_ne!(det, base);
                det
            });
            assert_eq!(dets[0], dets[1], "s={s}, pair={pair:?}");
        }
    }
}
