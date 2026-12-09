//! `bench_gmg_poisson` — verification of `field_gmg` through its public API,
//! driven as a non-CFD consumer would drive it: steady heat conduction and
//! Darcy pore pressure, `-k lap(phi) = s`, with the consumer's own
//! non-homogeneous Dirichlet / Neumann data lifted into the right-hand side.
//!
//! Usage: `bench_gmg_poisson [mms|mms2d|linear|darcy|symmetry|falsify|all]`
//! Every measurement is printed as one `RESULT key=value ...` line that
//! `sweep.py` parses and gates.

use field_gmg::{
    add_dirichlet_lift, add_neumann_lift, for_each_boundary_cell, is_singular, FaceField, FaceSide,
    GmgPcgConfig, GmgPcgSolver, MacGrid, PoissonBc, PARALLEL_CELL_THRESHOLD,
};
use std::f64::consts::PI;
use std::time::Instant;

const D: PoissonBc = PoissonBc::DirichletZero;
const N: PoissonBc = PoissonBc::NeumannZero;
const P: PoissonBc = PoissonBc::Periodic;

/// A manufactured solution: value, gradient and `-lap(phi)`.
#[derive(Clone, Copy)]
struct Mms {
    name: &'static str,
    bcs: [PoissonBc; 6],
    /// wavenumbers (a, b, c) of phi = sin(a x + 0.5) cos(b y + 0.2) exp(c z) + linear part
    a: f64,
    b: f64,
    c: f64,
    /// harmonic linear part `l0 + l . x`
    lin: [f64; 4],
}

impl Mms {
    fn phi(&self, p: [f64; 3]) -> f64 {
        (self.a * p[0] + 0.5).sin() * (self.b * p[1] + 0.2).cos() * (self.c * p[2]).exp()
            + self.lin[0]
            + self.lin[1] * p[0]
            + self.lin[2] * p[1]
            + self.lin[3] * p[2]
    }
    fn grad(&self, p: [f64; 3]) -> [f64; 3] {
        let sx = (self.a * p[0] + 0.5).sin();
        let cx = (self.a * p[0] + 0.5).cos();
        let sy = (self.b * p[1] + 0.2).sin();
        let cy = (self.b * p[1] + 0.2).cos();
        let ez = (self.c * p[2]).exp();
        [
            self.a * cx * cy * ez + self.lin[1],
            -self.b * sx * sy * ez + self.lin[2],
            self.c * sx * cy * ez + self.lin[3],
        ]
    }
    fn neg_lap(&self, p: [f64; 3]) -> f64 {
        let s = (self.a * p[0] + 0.5).sin() * (self.b * p[1] + 0.2).cos() * (self.c * p[2]).exp();
        (self.a * self.a + self.b * self.b - self.c * self.c) * s
    }
}

fn outward_normal(side: FaceSide) -> [f64; 3] {
    let mut n = [0.0; 3];
    n[side.axis()] = if side.is_max() { 1.0 } else { -1.0 };
    n
}

/// Build the right-hand side `f + lifts` for `mms` on `grid`.
fn assemble_rhs(grid: &MacGrid, mms: &Mms) -> Vec<f64> {
    let mut rhs = vec![0.0; grid.num_cells()];
    for k in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                rhs[grid.c_idx(i, j, k)] = mms.neg_lap(grid.cell_center(i, j, k));
            }
        }
    }
    for side in FaceSide::ALL {
        if grid.nz == 1 && side.axis() == 2 {
            continue;
        }
        match mms.bcs[side.index()] {
            PoissonBc::DirichletZero => add_dirichlet_lift(grid, side, |x| mms.phi(x), &mut rhs),
            PoissonBc::NeumannZero => {
                let n = outward_normal(side);
                add_neumann_lift(
                    grid,
                    side,
                    |x| {
                        let g = mms.grad(x);
                        g[0] * n[0] + g[1] * n[1] + g[2] * n[2]
                    },
                    &mut rhs,
                )
            }
            PoissonBc::Periodic => {}
        }
    }
    rhs
}

fn cell_errors(
    grid: &MacGrid,
    num: &[f64],
    exact: impl Fn([f64; 3]) -> f64,
    singular: bool,
) -> (f64, f64) {
    let n = grid.num_cells();
    let mut ex = vec![0.0; n];
    for k in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                ex[grid.c_idx(i, j, k)] = exact(grid.cell_center(i, j, k));
            }
        }
    }
    // A singular (pure Neumann / periodic) problem fixes phi only up to a constant:
    // compare with the means removed from both.
    let shift = if singular {
        num.iter().sum::<f64>() / n as f64 - ex.iter().sum::<f64>() / n as f64
    } else {
        0.0
    };
    let vol = grid.cell_volume();
    let (mut l2, mut linf) = (0.0_f64, 0.0_f64);
    for c in 0..n {
        let e = num[c] - shift - ex[c];
        l2 += e * e * vol;
        linf = linf.max(e.abs());
    }
    (l2.sqrt(), linf)
}

fn tight() -> GmgPcgConfig {
    GmgPcgConfig {
        rtol: 1e-12,
        atol: 1e-300,
        max_iters: 400,
        ..GmgPcgConfig::default()
    }
}

fn run_mms(mms: &Mms, grid: MacGrid, case: &str) {
    let rhs = assemble_rhs(&grid, mms);
    let t0 = Instant::now();
    let mut solver = GmgPcgSolver::new(&grid, mms.bcs, tight());
    let mut x = vec![0.0; grid.num_cells()];
    let st = solver.solve(&rhs, &mut x);
    let secs = t0.elapsed().as_secs_f64();
    let (l2, linf) = cell_errors(&grid, &x, |p| mms.phi(p), is_singular(&mms.bcs));
    let par: Vec<String> = (0..solver.num_levels())
        .map(|l| format!("{}", solver.level_is_parallel(l) as u8))
        .collect();
    println!(
        "RESULT case={case} bc={} n={} cells={} levels={} lvl_parallel={} iters={} converged={} rel_res={:.3e} l2={:.6e} linf={:.6e} secs={:.3}",
        mms.name,
        grid.nx,
        grid.num_cells(),
        solver.num_levels(),
        par.join(""),
        st.iterations,
        st.converged,
        st.final_residual / st.initial_residual.max(1e-300),
        l2,
        linf,
        secs
    );
}

fn mms_cases() -> Vec<Mms> {
    let base = Mms {
        name: "",
        bcs: [D; 6],
        a: 2.0,
        b: 1.5,
        c: 0.7,
        lin: [1.0, 0.5, -0.25, 2.0],
    };
    vec![
        Mms {
            name: "dirichlet",
            bcs: [D, D, D, D, D, D],
            ..base
        },
        Mms {
            name: "mixed",
            bcs: [D, D, N, N, N, N],
            ..base
        },
        Mms {
            name: "neumann",
            bcs: [N, N, N, N, N, N],
            ..base
        },
        // periodic in x: phi must be 1-periodic in x, so a = 2 pi and no x-linear part
        Mms {
            name: "periodic",
            bcs: [P, P, D, D, N, N],
            a: 2.0 * PI,
            lin: [1.0, 0.0, -0.25, 2.0],
            ..base
        },
    ]
}

fn case_mms() {
    for mms in mms_cases() {
        for n in [8, 16, 32, 64, 128] {
            run_mms(&mms, MacGrid::new(n, n, n, 1.0, 1.0, 1.0), "mms");
        }
    }
}

/// Falsification: the same Dirichlet ladder with the lift weight halved (`1/h^2`
/// instead of `2/h^2`, i.e. treating the wall as if it sat one full cell away).
/// The order gate must reject it; if it did not, the gate could not see a wrong
/// boundary closure.
fn case_falsify() {
    let mms = mms_cases()[0];
    for n in [8, 16, 32, 64] {
        let grid = MacGrid::new(n, n, n, 1.0, 1.0, 1.0);
        let mut rhs = vec![0.0; grid.num_cells()];
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    rhs[grid.c_idx(i, j, k)] = mms.neg_lap(grid.cell_center(i, j, k));
                }
            }
        }
        for side in FaceSide::ALL {
            add_dirichlet_lift(&grid, side, |x| 0.5 * mms.phi(x), &mut rhs);
        }
        let mut solver = GmgPcgSolver::new(&grid, mms.bcs, tight());
        let mut x = vec![0.0; grid.num_cells()];
        let st = solver.solve(&rhs, &mut x);
        let (l2, linf) = cell_errors(&grid, &x, |p| mms.phi(p), false);
        println!(
            "RESULT case=falsify bc=wrong_lift n={n} converged={} l2={l2:.6e} linf={linf:.6e}",
            st.converged
        );
    }
}

fn case_mms2d() {
    let mms = Mms {
        name: "mixed2d",
        bcs: [D, D, N, N, P, P],
        a: 2.0,
        b: 1.5,
        c: 0.0,
        lin: [1.0, 0.5, -0.25, 0.0],
    };
    for n in [16, 32, 64, 128, 256, 512] {
        run_mms(&mms, MacGrid::new_2d(n, n, 1.0, 1.0), "mms2d");
    }
}

/// A linear temperature field on an anisotropic box is reproduced exactly by the
/// two-point stencil and both lifts, so the error is solver tolerance + roundoff.
fn case_linear() {
    let mms = Mms {
        name: "linear",
        bcs: [D, D, N, N, N, D],
        a: 0.0,
        b: 0.0,
        c: 0.0,
        lin: [3.0, -1.2, 0.8, 2.5],
    };
    // a = b = c = 0 makes the sin/cos term the constant sin(0.5) cos(0.2): still harmonic.
    for (nx, ny, nz, lx, ly, lz) in [(32, 16, 8, 2.0, 1.0, 0.25), (64, 64, 64, 1.0, 3.0, 0.5)] {
        let grid = MacGrid::new(nx, ny, nz, lx, ly, lz);
        let rhs = assemble_rhs(&grid, &mms);
        let cfg = GmgPcgConfig {
            rtol: 1e-14,
            ..tight()
        };
        let mut solver = GmgPcgSolver::new(&grid, mms.bcs, cfg);
        let mut x = vec![0.0; grid.num_cells()];
        let st = solver.solve(&rhs, &mut x);
        let (l2, linf) = cell_errors(&grid, &x, |p| mms.phi(p), false);
        let scale = 3.0 + 1.2 * lx + 0.8 * ly + 2.5 * lz + 1.0;
        println!(
            "RESULT case=linear n={nx}x{ny}x{nz} cells={} iters={} converged={} l2={l2:.6e} linf={linf:.6e} rel_linf={:.6e}",
            grid.num_cells(),
            st.iterations,
            st.converged,
            linf / scale
        );
    }
}

/// Darcy pore pressure in a box: `-K lap p = s` with a Gaussian injection source,
/// a prescribed inflow flux on x_min, p = 0 on x_max, impermeable walls. The
/// consumer reconstructs the face Darcy flux `q = -K grad p` into a `FaceField`
/// and checks discrete mass conservation cell by cell and globally.
fn case_darcy() {
    let k_perm = 1.0e-3; // K = kappa / mu, consumer-chosen units
    let q_in = 2.0e-3; // inward flux per unit area on x_min
    let n = 64;
    let grid = MacGrid::new(n, n, n, 2.0, 1.0, 1.0);
    let bcs = [N, D, N, N, N, N];
    let src = |p: [f64; 3]| {
        let r2 = (p[0] - 0.7).powi(2) + (p[1] - 0.4).powi(2) + (p[2] - 0.6).powi(2);
        5.0e-2 * (-r2 / 0.02).exp()
    };
    // -lap p = s / K, lifts: x_min Neumann dp/dn = q_in / K (inward flux), x_max Dirichlet 0
    let mut rhs = vec![0.0; grid.num_cells()];
    let mut s_cell = vec![0.0; grid.num_cells()];
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let c = grid.c_idx(i, j, k);
                s_cell[c] = src(grid.cell_center(i, j, k));
                rhs[c] = s_cell[c] / k_perm;
            }
        }
    }
    add_neumann_lift(&grid, FaceSide::XMin, |_| q_in / k_perm, &mut rhs);
    add_dirichlet_lift(&grid, FaceSide::XMax, |_| 0.0, &mut rhs);
    let mut solver = GmgPcgSolver::new(&grid, bcs, tight());
    let mut p = vec![0.0; grid.num_cells()];
    let st = solver.solve(&rhs, &mut p);

    // Face Darcy flux q = -K grad p.
    let mut q = FaceField::zeros(&grid);
    for k in 0..n {
        for j in 0..n {
            for i in 1..n {
                q.u[grid.u_idx(i, j, k)] =
                    -k_perm * (p[grid.c_idx(i, j, k)] - p[grid.c_idx(i - 1, j, k)]) / grid.dx;
            }
        }
    }
    for k in 0..n {
        for j in 1..n {
            for i in 0..n {
                q.v[grid.v_idx(i, j, k)] =
                    -k_perm * (p[grid.c_idx(i, j, k)] - p[grid.c_idx(i, j - 1, k)]) / grid.dy;
            }
        }
    }
    for k in 1..n {
        for j in 0..n {
            for i in 0..n {
                q.w[grid.w_idx(i, j, k)] =
                    -k_perm * (p[grid.c_idx(i, j, k)] - p[grid.c_idx(i, j, k - 1)]) / grid.dz;
            }
        }
    }
    // boundary faces: x_min inflow (+x direction), x_max Dirichlet p_face = 0, walls 0
    for k in 0..n {
        for j in 0..n {
            q.u[grid.u_idx(0, j, k)] = q_in;
            let pc = p[grid.c_idx(n - 1, j, k)];
            q.u[grid.u_idx(n, j, k)] = -k_perm * (0.0 - pc) / (0.5 * grid.dx);
        }
    }
    let mut div = vec![0.0; grid.num_cells()];
    q.compute_divergence(&grid, &mut div);
    let smax = s_cell.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    let mut cell_imb = 0.0_f64;
    for c in 0..grid.num_cells() {
        cell_imb = cell_imb.max((div[c] - s_cell[c]).abs());
    }
    let area_x = grid.dy * grid.dz;
    let mut outflow = 0.0;
    for_each_boundary_cell(&grid, FaceSide::XMax, |c, _| {
        outflow += k_perm * p[c] / (0.5 * grid.dx) * area_x;
    });
    let inflow = q_in * grid.ly() * grid.lz();
    let injected: f64 = s_cell.iter().sum::<f64>() * grid.cell_volume();
    let global_rel = (outflow - inflow - injected).abs() / (inflow + injected);
    println!(
        "RESULT case=darcy n={n} cells={} levels={} lvl_parallel={} iters={} converged={} cell_imbalance_rel={:.3e} global_balance_rel={:.3e} inflow={inflow:.6e} injected={injected:.6e} outflow={outflow:.6e} p_max={:.6e}",
        grid.num_cells(),
        solver.num_levels(),
        (0..solver.num_levels()).map(|l| format!("{}", solver.level_is_parallel(l) as u8)).collect::<String>(),
        st.iterations,
        st.converged,
        cell_imb / smax,
        global_rel,
        p.iter().fold(f64::MIN, |a, &b| a.max(b)),
    );
}

fn pseudo_rand(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// PCG needs a symmetric preconditioner: measure `<x, M^-1 y>` against
/// `<y, M^-1 x>` and `<x, L y>` against `<y, L x>`.
fn case_symmetry() {
    let cases: Vec<(&str, MacGrid, [PoissonBc; 6])> = vec![
        (
            "neumann2d",
            MacGrid::new_2d(32, 32, 1.0, 1.0),
            [N, N, N, N, P, P],
        ),
        (
            "mixed3d",
            MacGrid::new(32, 32, 32, 1.0, 1.0, 1.0),
            [D, D, N, N, N, N],
        ),
        (
            "periodic3d",
            MacGrid::new(32, 16, 16, 2.0, 1.0, 1.0),
            [P, P, N, N, P, P],
        ),
        (
            "oddperiodic",
            MacGrid::new(15, 16, 16, 1.0, 1.0, 1.0),
            [P, P, D, N, N, N],
        ),
        (
            "parallel3d",
            MacGrid::new(64, 64, 32, 2.0, 2.0, 1.0),
            [N, D, N, N, N, N],
        ),
    ];
    for (name, grid, bcs) in cases {
        let mut solver = GmgPcgSolver::new(&grid, bcs, GmgPcgConfig::default());
        let n = grid.num_cells();
        let mut x = pseudo_rand(42, n);
        let mut y = pseudo_rand(99, n);
        if is_singular(&bcs) {
            for v in [&mut x, &mut y] {
                let m = v.iter().sum::<f64>() / n as f64;
                v.iter_mut().for_each(|a| *a -= m);
            }
        }
        let (mut mx, mut my) = (vec![0.0; n], vec![0.0; n]);
        solver.apply_preconditioner(&x, &mut mx);
        solver.apply_preconditioner(&y, &mut my);
        let (a, b) = (dot(&x, &my), dot(&y, &mx));
        let prec_rel = (a - b).abs() / a.abs();
        let pos = dot(&x, &mx) > 0.0 && dot(&y, &my) > 0.0;
        solver.apply_operator(&x, &mut mx);
        solver.apply_operator(&y, &mut my);
        let (c, d) = (dot(&x, &my), dot(&y, &mx));
        let op_rel = (c - d).abs() / c.abs();
        println!(
            "RESULT case=symmetry grid={name} cells={n} levels={} lvl_parallel={} prec_sym_rel={prec_rel:.3e} op_sym_rel={op_rel:.3e} prec_positive={pos} threshold={PARALLEL_CELL_THRESHOLD}",
            solver.num_levels(),
            (0..solver.num_levels()).map(|l| format!("{}", solver.level_is_parallel(l) as u8)).collect::<String>(),
        );
    }
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let all = which == "all";
    if all || which == "symmetry" {
        case_symmetry();
    }
    if all || which == "linear" {
        case_linear();
    }
    if all || which == "darcy" {
        case_darcy();
    }
    if all || which == "falsify" {
        case_falsify();
    }
    if all || which == "mms2d" {
        case_mms2d();
    }
    if all || which == "mms" {
        case_mms();
    }
    println!("DONE {which}");
}
