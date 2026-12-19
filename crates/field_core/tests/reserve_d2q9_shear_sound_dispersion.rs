use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use std::f64::consts::FRAC_PI_2;

const N: usize = 8;
const W: [f64; 3] = [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0];
type Populations = [f64; 9];
type Moments = [f64; 3];

fn velocity(q: usize) -> (isize, isize) {
    ((q % 3) as isize - 1, (q / 3) as isize - 1)
}

fn equilibrium([rho, jx, jy]: Moments) -> Populations {
    std::array::from_fn(|q| {
        let (cx, cy) = velocity(q);
        W[q % 3] * W[q / 3] * (rho + 3.0 * (cx as f64 * jx + cy as f64 * jy))
    })
}

fn moments(f: Populations) -> Moments {
    let mut m = [0.0; 3];
    for (q, value) in f.into_iter().enumerate() {
        let (cx, cy) = velocity(q);
        m[0] += value;
        m[1] += cx as f64 * value;
        m[2] += cy as f64 * value;
    }
    m
}

fn step(mesh: &UniformMesh, state: &mut [Populations], post: &mut [Populations]) {
    for y in 0..N {
        for x in 0..N {
            let i = mesh.idx(x, y, 0);
            post[i] = equilibrium(moments(state[i]));
        }
    }

    for ry in 0..N + 2 {
        for rx in 0..N + 2 {
            if !(1..=N).contains(&rx) || !(1..=N).contains(&ry) {
                let src = mesh.idx((rx + N - 1) % N, (ry + N - 1) % N, 0);
                post[mesh.idx_raw(rx, ry, 1)] = post[src];
            }
        }
    }

    for y in 0..N {
        for x in 0..N {
            state[mesh.idx(x, y, 0)] = std::array::from_fn(|q| {
                let (cx, cy) = velocity(q);
                let rx = (x + 1).checked_add_signed(-cx).unwrap();
                let ry = (y + 1).checked_add_signed(-cy).unwrap();
                post[mesh.idx_raw(rx, ry, 1)][q]
            });
        }
    }
}

fn check_mode(
    initial: impl Fn(usize, usize) -> Moments,
    expected: impl Fn(usize, usize, usize) -> Moments,
) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: N,
        ny: N,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [N as f64, N as f64, 1.0],
        ..Default::default()
    });
    let mut state = vec![[0.0; 9]; mesh.n_cells_total()];
    let mut post = state.clone();
    for y in 0..N {
        for x in 0..N {
            state[mesh.idx(x, y, 0)] = equilibrium(initial(x, y));
        }
    }

    for n in 1..=6 {
        step(&mesh, &mut state, &mut post);
        for y in 0..N {
            for x in 0..N {
                let actual = moments(state[mesh.idx(x, y, 0)]);
                let target = expected(n, x, y);
                for (k, name) in ["rho", "jx", "jy"].into_iter().enumerate() {
                    let error = (actual[k] - target[k]).abs();
                    assert!(
                        error.is_finite() && error <= 1e-12,
                        "step {n}, ({x},{y}), {name}: got {}, expected {}",
                        actual[k],
                        target[k]
                    );
                }
            }
        }
    }
}

#[test]
fn periodic_shear_decay() {
    let shear = |y: usize| (FRAC_PI_2 * y as f64).cos();
    check_mode(
        |_, y| [0.0, shear(y), 0.0],
        |n, _, y| [0.0, (2.0_f64 / 3.0).powi(n as i32) * shear(y), 0.0],
    );
}

#[test]
fn periodic_sound_dispersion() {
    // Summing over cy leaves 2 rho/3 at cx=0 and rho/6 ± jx/2 at cx=±1.
    // At k=pi/2 the two pulls shift cosine to ±sine and sine to ∓cosine.
    // Their sum adds -J to the stationary density amplitude; their difference
    // gives the momentum amplitude. Thus R'=2R/3-J and J'=R/3.
    let amplitudes = [
        (2.0, 1.0, 3.0),
        (1.0, 2.0, 9.0),
        (-4.0, 1.0, 27.0),
        (-11.0, -4.0, 81.0),
        (-10.0, -11.0, 243.0),
        (13.0, -10.0, 729.0),
    ];
    check_mode(
        |x, _| [(FRAC_PI_2 * x as f64).cos(), 0.0, 0.0],
        |n, x, _| {
            let (r, j, denominator) = amplitudes[n - 1];
            let phase = FRAC_PI_2 * x as f64;
            [
                r / denominator * phase.cos(),
                j / denominator * phase.sin(),
                0.0,
            ]
        },
    );
}
