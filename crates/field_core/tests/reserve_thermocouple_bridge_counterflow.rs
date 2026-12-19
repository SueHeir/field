use field_core::{face_divergence_pair, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

type Pair = [f64; 2];
type Matrix = [Pair; 2];

const A: Matrix = [[2., 2.], [2., 3.]];
const B: Matrix = [[1., -1.], [-1., 3.]];
const I: Matrix = [[1., 0.], [0., 1.]];

fn close(actual: f64, expected: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= 1e-12,
        "expected {expected}, got {actual}"
    );
}

fn check(actual: Pair, expected: Pair) {
    close(actual[0], expected[0]);
    close(actual[1], expected[1]);
}

fn difference(a: Pair, b: Pair) -> Pair {
    [a[0] - b[0], a[1] - b[1]]
}

fn dot(a: Pair, b: Pair) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn flux(m: Matrix, dw: Pair) -> Pair {
    m.map(|row| dot(row, dw))
}

fn eliminate(mut rows: Vec<Vec<f64>>) -> Vec<f64> {
    let n = rows.len();
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| rows[i][k].abs().total_cmp(&rows[j][k].abs()))
            .unwrap();
        rows.swap(k, p);
        let pivot = rows[k][k];
        assert!(pivot.is_finite() && pivot != 0.);
        for v in &mut rows[k][k..] {
            *v /= pivot;
        }
        let normalized = rows[k].clone();
        for (i, row) in rows.iter_mut().enumerate() {
            if i != k {
                let factor = row[k];
                for j in k..=n {
                    row[j] -= factor * normalized[j];
                }
            }
        }
    }
    rows.iter().map(|r| r[n]).collect()
}

struct Reading {
    response: Pair,
    middle: Vec<Pair>,
    dissipation: f64,
}

fn solve(ny: usize, drive: Pair) -> Reading {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 3,
        ny,
        nz: 1,
        ng: 1,
        bounds_lo: [0.; 3],
        bounds_hi: [3., ny as f64, 1.],
        ..Default::default()
    });
    let cell = |x, y| mesh.idx(x, y, 0);
    let mut links = vec![(cell(0, 0), cell(1, 0), A), (cell(1, 0), cell(2, 0), B)];
    if ny == 2 {
        links.extend([
            (cell(0, 1), cell(1, 1), B),
            (cell(1, 1), cell(2, 1), A),
            (cell(1, 0), cell(1, 1), I),
        ]);
    }

    // At reference T=1, w holds voltage and temperature perturbation.
    let divergence = |w: &[Pair]| {
        face_divergence_pair(&mesh, |f| {
            let (o, t) = (f.owner, f.other);
            for &(a, b, m) in &links {
                if (o, t) == (a, b) || (o, t) == (b, a) {
                    let [q, h] = flux(m, difference(w[o], w[t]));
                    return (q, h);
                }
            }
            (0., 0.)
        })
    };
    let n = 2 * ny;
    let mut system = vec![vec![0.; n + 1]; n];
    let mut w = vec![[0.; 2]; mesh.n_cells_total()];
    // Probe homogeneous contacts for each column; the driven residual gives -rhs.
    for j in 0..=n {
        if j < n {
            w[cell(1, j / 2)][j % 2] = 1.;
        } else {
            for y in 0..ny {
                w[cell(0, y)] = drive;
            }
        }
        let (q, h) = divergence(&w);
        let sign = if j < n { 1. } else { -1. };
        for y in 0..ny {
            let c = cell(1, y);
            system[2 * y][j] = sign * q[c];
            system[2 * y + 1][j] = sign * h[c];
            w[c] = [0.; 2];
        }
    }
    let solution = eliminate(system);
    let mut middle = Vec::new();
    for y in 0..ny {
        let value = [solution[2 * y], solution[2 * y + 1]];
        w[cell(1, y)] = value;
        middle.push(value);
    }
    let (q, h) = divergence(&w);
    for y in 0..ny {
        let c = cell(1, y);
        check([q[c], h[c]], [0.; 2]);
    }
    let total = |x| [&q, &h].map(|v| (0..ny).map(|y| v[cell(x, y)]).sum::<f64>());
    let response = total(0);
    check(total(2), response.map(|v| -v));
    let dissipation = links
        .iter()
        .map(|&(a, b, m)| {
            let dw = difference(w[a], w[b]);
            dot(dw, flux(m, dw))
        })
        .sum();
    Reading {
        response,
        middle,
        dissipation,
    }
}

#[test]
fn series_links_match_inverse_sum_of_resistances() {
    // Equal link currents give X = (A^-1 + B^-1) J.
    check(solve(1, [1., 0.]).response, [6. / 17., 2. / 17.]);
    check(solve(1, [0., 1.]).response, [2. / 17., 12. / 17.]);
    let open = solve(1, [-1. / 3., 1.]);
    check(open.response, [0., 2. / 3.]);
    check(open.middle[0], [1. / 3., 1. / 3.]);
}

#[test]
fn open_bridge_carries_internal_counterflow() {
    // Adding and subtracting the middle balances gives L+U=X and
    // D=L-U=(A+B+2I)^-1 (A-B) X. Thus 2J=(A+B)X-(A-B)D.
    let voltage = solve(2, [1., 0.]).response;
    let thermal = solve(2, [0., 1.]).response;
    check(voltage, [35. / 39., 12. / 39.]);
    check(thermal, [12. / 39., 81. / 39.]);
    let v = -thermal[0] / voltage[0];
    close(v, -12. / 35.);
    let open = solve(2, [v, 1.]);
    check(open.response, [0., 69. / 35.]);
    let lower = open.middle[0];
    let upper = open.middle[1];
    check([lower[0] + upper[0], lower[1] + upper[1]], [v, 1.]);
    check(flux(I, difference(lower, upper)), [4. / 7., -1. / 5.]);
    close(open.dissipation, 69. / 35.);
}
