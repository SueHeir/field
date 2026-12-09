//! `bench_gmg_poisson` — verification of `field_gmg` through its public API,
//! driven as a non-CFD consumer would drive it: steady heat conduction and
//! Darcy pore pressure, `-k lap(phi) = s`, with the consumer's own
//! non-homogeneous Dirichlet / Neumann data lifted into the right-hand side.
//!
//! Usage: `bench_gmg_poisson [mms|mms2d|linear|darcy|symmetry|falsify|varsym|layered|varmms|all]`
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

// ---------------------------------------------------------------------------
// Variable-coefficient operator `sigma phi - div(beta grad phi) = f`: the
// operator of a conduction solver with k(x), of Darcy with K(x)/mu, and of an
// implicit conduction step (sigma = rho c_p / dt).
// ---------------------------------------------------------------------------

/// Smooth positive conductivity, contrast ~ e^(2*1.0) ~ 7 over the unit cube.
fn kfun(p: [f64; 3]) -> f64 {
    (0.6 * (2.0 * p[0] + 0.3).sin() + 0.3 * (3.0 * p[1]).cos() + 0.4 * p[2]).exp()
}
fn grad_k(p: [f64; 3]) -> [f64; 3] {
    let k = kfun(p);
    [
        k * 1.2 * (2.0 * p[0] + 0.3).cos(),
        -k * 0.9 * (3.0 * p[1]).sin(),
        k * 0.4,
    ]
}
/// Smooth non-negative diagonal (a heat capacity over a time step).
fn sigfun(p: [f64; 3], s0: f64) -> f64 {
    s0 * (1.0 + 0.5 * (PI * p[0]).sin() * (PI * p[1]).cos())
}

/// Fill `beta` with `k` evaluated at every face centre.
fn face_beta(grid: &MacGrid, k: impl Fn([f64; 3]) -> f64) -> FaceField {
    let mut beta = FaceField::zeros(grid);
    for kk in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..=grid.nx {
                beta.u[grid.u_idx(i, j, kk)] = k(grid.u_pos(i, j, kk));
            }
        }
    }
    for kk in 0..grid.nz {
        for j in 0..=grid.ny {
            for i in 0..grid.nx {
                beta.v[grid.v_idx(i, j, kk)] = k(grid.v_pos(i, j, kk));
            }
        }
    }
    for kk in 0..=grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                beta.w[grid.w_idx(i, j, kk)] = k(grid.w_pos(i, j, kk));
            }
        }
    }
    beta
}

/// MMS for `sigma phi - div(k grad phi)` with face-centre `k`, `n = 8 .. 128`.
/// `s0 = 0`: steady conduction with k(x), mixed Dirichlet/Neumann data.
/// `s0 > 0`: implicit-step operator on an all-Neumann box (non-singular only
/// because `sigma > 0`, which the solver must detect).
fn run_varmms(mms: &Mms, s0: f64, grid: MacGrid, case: &str) {
    let beta = face_beta(&grid, kfun);
    let mut sigma = vec![0.0; grid.num_cells()];
    let mut rhs = vec![0.0; grid.num_cells()];
    for k in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                let p = grid.cell_center(i, j, k);
                let c = grid.c_idx(i, j, k);
                let (gk, gp) = (grad_k(p), mms.grad(p));
                sigma[c] = sigfun(p, s0);
                rhs[c] = sigma[c] * mms.phi(p) + kfun(p) * mms.neg_lap(p)
                    - (gk[0] * gp[0] + gk[1] * gp[1] + gk[2] * gp[2]);
            }
        }
    }
    for side in FaceSide::ALL {
        if grid.nz == 1 && side.axis() == 2 {
            continue;
        }
        let nrm = outward_normal(side);
        match mms.bcs[side.index()] {
            // the lifts are linear in their data: pass beta_face * g
            PoissonBc::DirichletZero => {
                add_dirichlet_lift(&grid, side, |x| kfun(x) * mms.phi(x), &mut rhs)
            }
            PoissonBc::NeumannZero => add_neumann_lift(
                &grid,
                side,
                |x| {
                    let g = mms.grad(x);
                    kfun(x) * (g[0] * nrm[0] + g[1] * nrm[1] + g[2] * nrm[2])
                },
                &mut rhs,
            ),
            PoissonBc::Periodic => {}
        }
    }
    let t0 = Instant::now();
    let sig = if s0 > 0.0 {
        Some(sigma.as_slice())
    } else {
        None
    };
    let mut solver = GmgPcgSolver::with_coefficients(&grid, mms.bcs, tight(), &beta, sig);
    let mut x = vec![0.0; grid.num_cells()];
    let st = solver.solve(&rhs, &mut x);
    let secs = t0.elapsed().as_secs_f64();
    let singular = solver.is_singular();
    let (l2, linf) = cell_errors(&grid, &x, |p| mms.phi(p), singular);
    println!(
        "RESULT case={case} bc={} n={} cells={} levels={} singular={} iters={} converged={} rel_res={:.3e} l2={:.6e} linf={:.6e} secs={:.3}",
        mms.name,
        grid.nx,
        grid.num_cells(),
        solver.num_levels(),
        singular,
        st.iterations,
        st.converged,
        st.final_residual / st.initial_residual.max(1e-300),
        l2,
        linf,
        secs
    );
}

fn case_varmms() {
    let base = mms_cases()[1]; // mixed D/N, non-homogeneous data on all six faces
    let neu = Mms {
        name: "neumann_sigma",
        ..mms_cases()[2]
    };
    let mixed = Mms {
        name: "mixed_k",
        ..base
    };
    for n in [8, 16, 32, 64, 128] {
        run_varmms(&mixed, 0.0, MacGrid::new(n, n, n, 1.0, 1.0, 1.0), "varmms");
    }
    for n in [8, 16, 32, 64, 128] {
        run_varmms(&neu, 50.0, MacGrid::new(n, n, n, 1.0, 1.0, 1.0), "varmms");
    }
}

/// Series conduction through three layers with conductivity ratio up to 1e3,
/// interfaces on cell faces, face conductivity = distance-weighted harmonic mean
/// of the two cells (the consumer's choice, as a material-response tier makes
/// it). The exact solution is piecewise linear with flux
/// `q = (T_hot - T_cold) / sum(L_i / k_i)`; the two-point harmonic stencil
/// reproduces it exactly, so the error is solver tolerance + roundoff.
fn case_layered() {
    // (axis, grid) : layers normal to `axis`
    // (axis, grid, harmonic): the last entry is the falsification -- the same
    // problem with an arithmetic face mean, which is wrong at a jump and must
    // fail the exactness band.
    let setups: Vec<(usize, MacGrid, bool)> = vec![
        (0, MacGrid::new(48, 8, 8, 0.03, 0.01, 0.01), true),
        (2, MacGrid::new(16, 16, 96, 0.02, 0.02, 0.03), true),
        (0, MacGrid::new(96, 32, 32, 0.03, 0.01, 0.01), true),
        (0, MacGrid::new(48, 8, 8, 0.03, 0.01, 0.01), false),
    ];
    // thickness fraction and conductivity [W/m/K] of each layer, hot side first
    let layers = [(1.0 / 3.0, 0.05), (1.0 / 3.0, 50.0), (1.0 / 3.0, 0.5)];
    let (t_hot, t_cold) = (1500.0, 300.0);
    for (axis, grid, harmonic) in setups {
        let nax = [grid.nx, grid.ny, grid.nz][axis];
        let h = [grid.dx, grid.dy, grid.dz][axis];
        let len = h * nax as f64;
        // cell conductivity along the layered axis (layer boundaries on faces)
        let mut kc = vec![0.0; nax];
        let mut acc = 0;
        for (li, &(frac, k)) in layers.iter().enumerate() {
            let nl = if li + 1 == layers.len() {
                nax - acc
            } else {
                (frac * nax as f64).round() as usize
            };
            for c in kc.iter_mut().skip(acc).take(nl) {
                *c = k;
            }
            acc += nl;
        }
        // face conductivity: harmonic mean inside, the cell value on boundary faces
        let kface = |f: usize| -> f64 {
            if f == 0 {
                kc[0]
            } else if f == nax {
                kc[nax - 1]
            } else {
                if harmonic {
                    2.0 * kc[f - 1] * kc[f] / (kc[f - 1] + kc[f])
                } else {
                    0.5 * (kc[f - 1] + kc[f])
                }
            }
        };
        let mut beta = FaceField::zeros(&grid);
        for kk in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..=grid.nx {
                    beta.u[grid.u_idx(i, j, kk)] = if axis == 0 {
                        kface(i)
                    } else {
                        kc[[i.min(grid.nx - 1), j, kk][axis]]
                    };
                }
            }
        }
        for kk in 0..grid.nz {
            for j in 0..=grid.ny {
                for i in 0..grid.nx {
                    beta.v[grid.v_idx(i, j, kk)] = if axis == 1 {
                        kface(j)
                    } else {
                        kc[[i, j.min(grid.ny - 1), kk][axis]]
                    };
                }
            }
        }
        for kk in 0..=grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    beta.w[grid.w_idx(i, j, kk)] = if axis == 2 {
                        kface(kk)
                    } else {
                        kc[[i, j, kk.min(grid.nz - 1)][axis]]
                    };
                }
            }
        }
        let mut bcs = [N; 6];
        bcs[2 * axis] = D;
        bcs[2 * axis + 1] = D;
        let lo = [FaceSide::XMin, FaceSide::YMin, FaceSide::ZMin][axis];
        let hi = [FaceSide::XMax, FaceSide::YMax, FaceSide::ZMax][axis];
        let mut rhs = vec![0.0; grid.num_cells()];
        add_dirichlet_lift(&grid, lo, |_| kface(0) * t_hot, &mut rhs);
        add_dirichlet_lift(&grid, hi, |_| kface(nax) * t_cold, &mut rhs);
        let cfg = GmgPcgConfig {
            rtol: 1e-14,
            atol: 1e-300,
            max_iters: 600,
            ..GmgPcgConfig::default()
        };
        let t0 = Instant::now();
        let mut solver = GmgPcgSolver::with_coefficients(&grid, bcs, cfg, &beta, None);
        let mut x = vec![0.0; grid.num_cells()];
        let st = solver.solve(&rhs, &mut x);
        let secs = t0.elapsed().as_secs_f64();
        // exact: series resistance R = sum(L_i / k_i) (layer thickness from the cell counts)
        let mut r_tot = 0.0;
        for &k in &kc {
            r_tot += h / k;
        }
        let q = (t_hot - t_cold) / r_tot;
        // exact cell-centre temperature: integrate the resistance up to the centre
        let mut t_exact = vec![0.0; nax];
        let mut r = 0.0;
        for c in 0..nax {
            t_exact[c] = t_hot - q * (r + 0.5 * h / kc[c]);
            r += h / kc[c];
        }
        let mut max_err = 0.0_f64;
        for kk in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let c = [i, j, kk][axis];
                    max_err = max_err.max((x[grid.c_idx(i, j, kk)] - t_exact[c]).abs());
                }
            }
        }
        // consumer-side flux through every interior layered-axis face, vs q
        let mut max_flux_err = 0.0_f64;
        for kk in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let ijk = [i, j, kk];
                    if ijk[axis] + 1 >= nax {
                        continue;
                    }
                    let mut nb = ijk;
                    nb[axis] += 1;
                    let f = ijk[axis] + 1;
                    let flux = -kface(f)
                        * (x[grid.c_idx(nb[0], nb[1], nb[2])] - x[grid.c_idx(i, j, kk)])
                        / h;
                    max_flux_err = max_flux_err.max((flux - q).abs() / q);
                }
            }
        }
        let kmax = layers.iter().map(|l| l.1).fold(0.0, f64::max);
        let kmin = layers.iter().map(|l| l.1).fold(f64::MAX, f64::min);
        println!(
            "RESULT case={} axis={axis} n={}x{}x{} cells={} len={len:.4} contrast={:.0} levels={} iters={} converged={} rel_res={:.3e} q={q:.6e} rel_temp_err={:.3e} rel_flux_err={max_flux_err:.3e} secs={secs:.3}",
            if harmonic { "layered" } else { "layered_falsify" },
            grid.nx, grid.ny, grid.nz, grid.num_cells(), kmax / kmin,
            solver.num_levels(), st.iterations, st.converged,
            st.final_residual / st.initial_residual.max(1e-300),
            max_err / (t_hot - t_cold),
        );
    }
}

/// Symmetry of `L` and `M^-1` with a rough, log-uniform random `beta` in
/// `[1e-3, 1e3]` per face (contrast 1e6) and random `sigma` in `[0, 10]`, on
/// six grids (2-D, 3-D, periodic, odd periodic, and a Rayon-parallel fine level).
fn case_varsym() {
    let cases: Vec<(&str, MacGrid, [PoissonBc; 6], bool)> = vec![
        (
            "neumann2d",
            MacGrid::new_2d(32, 32, 1.0, 1.0),
            [N, N, N, N, P, P],
            false,
        ),
        (
            "neumann2d_sigma",
            MacGrid::new_2d(32, 32, 1.0, 1.0),
            [N, N, N, N, P, P],
            true,
        ),
        (
            "mixed3d",
            MacGrid::new(32, 32, 32, 1.0, 1.0, 1.0),
            [D, D, N, N, N, N],
            false,
        ),
        (
            "periodic3d_sigma",
            MacGrid::new(32, 16, 16, 2.0, 1.0, 1.0),
            [P, P, N, N, P, P],
            true,
        ),
        (
            "oddperiodic",
            MacGrid::new(15, 16, 16, 1.0, 1.0, 1.0),
            [P, P, D, N, N, N],
            false,
        ),
        (
            "parallel3d",
            MacGrid::new(64, 64, 32, 2.0, 2.0, 1.0),
            [N, D, N, N, N, N],
            true,
        ),
    ];
    for (name, grid, bcs, with_sigma) in cases {
        let mut beta = FaceField::zeros(&grid);
        let lr = |seed, n| -> Vec<f64> {
            pseudo_rand(seed, n)
                .into_iter()
                .map(|r| 10f64.powf(3.0 * r))
                .collect()
        };
        beta.u = lr(1, grid.num_u());
        beta.v = lr(2, grid.num_v());
        beta.w = lr(3, grid.num_w());
        let sigma: Vec<f64> = pseudo_rand(4, grid.num_cells())
            .into_iter()
            .map(|r| 5.0 * (r + 1.0))
            .collect();
        let sig = if with_sigma {
            Some(sigma.as_slice())
        } else {
            None
        };
        // max_iters raised: white-noise 1e6-contrast face coefficients are the
        // worst case for coefficient-blind coarsening; we measure, not gate, the count.
        let cfg = GmgPcgConfig {
            max_iters: 20_000,
            ..GmgPcgConfig::default()
        };
        let mut solver = GmgPcgSolver::with_coefficients(&grid, bcs, cfg, &beta, sig);
        let n = grid.num_cells();
        let mut x = pseudo_rand(42, n);
        let mut y = pseudo_rand(99, n);
        let singular = solver.is_singular();
        if singular {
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
        // and the solve converges on this rough operator
        let rhs = pseudo_rand(7, n);
        let mut sol = vec![0.0; n];
        let cfg_iters = {
            let st = solver.solve(&rhs, &mut sol);
            (st.iterations, st.converged)
        };
        println!(
            "RESULT case=varsym grid={name} cells={n} levels={} singular={singular} prec_sym_rel={prec_rel:.3e} op_sym_rel={op_rel:.3e} prec_positive={pos} iters={} converged={}",
            solver.num_levels(), cfg_iters.0, cfg_iters.1,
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
    if all || which == "varsym" {
        case_varsym();
    }
    if all || which == "layered" {
        case_layered();
    }
    if all || which == "varmms" {
        case_varmms();
    }
    println!("DONE {which}");
}
