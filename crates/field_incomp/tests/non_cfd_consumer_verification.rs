//! Non-CFD consumer verification of `field_incomp`'s generic mesh machinery.
//!
//! The FIELD rule asks that substrate additions serve a second, non-CFD
//! consumer. The two pieces of `field_incomp` that a heat-conduction /
//! porous-media material-response solver reuses unchanged are:
//!
//! 1. [`GmgPcgSolver`] as a cell-centred Poisson solver (steady conduction
//!    `-k lap T = q`, Darcy pressure `-(K/mu) lap p = s`);
//! 2. [`step_thermal`] with zero velocity as a conservative explicit
//!    finite-volume heat-conduction stepper with Dirichlet / adiabatic walls
//!    and an exact discrete energy balance.
//!
//! These tests drive both through the public API only, with no flow at all,
//! against closed-form manufactured / analytic solutions, and gate the
//! observed order of accuracy (`>= 1.9`, design order 2) and the discrete
//! energy balance (`< 1e-13` relative to the boundary heat flow).

use field_incomp::{
    step_thermal, DomainThermalBcs, GmgPcgConfig, GmgPcgSolver, MacGrid, PressureBcKind,
    ThermalBc, ThermalConfig, VelocityField,
};
use std::f64::consts::PI;

fn l2_err(grid: &MacGrid, num: &[f64], exact: impl Fn([f64; 3]) -> f64) -> f64 {
    let mut s = 0.0;
    for k in 0..grid.nz {
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                let e = num[grid.c_idx(i, j, k)] - exact(grid.cell_center(i, j, k));
                s += e * e * grid.cell_volume();
            }
        }
    }
    s.sqrt()
}

fn sci(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x:.3e}")).collect::<Vec<_>>().join(", ")
}

fn orders(errs: &[f64]) -> Vec<f64> {
    errs.windows(2).map(|w| (w[0] / w[1]).log2()).collect()
}

/// Steady conduction / Darcy pressure: `-lap u = f` on the unit cube.
/// `bc_z` selects homogeneous Dirichlet (`sin(pi z)`) or homogeneous Neumann
/// (`cos(pi z)`) on the z faces; x and y faces are homogeneous Dirichlet.
fn poisson_mms(n: usize, bc_z: PressureBcKind) -> (f64, usize) {
    let grid = MacGrid::new(n, n, n, 1.0, 1.0, 1.0);
    let d = PressureBcKind::DirichletZero;
    let bcs = [d, d, d, d, bc_z, bc_z];
    let zf = move |z: f64| match bc_z {
        PressureBcKind::NeumannZero => (PI * z).cos(),
        _ => (PI * z).sin(),
    };
    let exact = move |p: [f64; 3]| (PI * p[0]).sin() * (PI * p[1]).sin() * zf(p[2]);
    let mut rhs = vec![0.0; grid.num_cells()];
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                rhs[grid.c_idx(i, j, k)] = 3.0 * PI * PI * exact(grid.cell_center(i, j, k));
            }
        }
    }
    let cfg = GmgPcgConfig { rtol: 1e-12, ..GmgPcgConfig::default() };
    let mut solver = GmgPcgSolver::new(&grid, bcs, cfg);
    let mut x = vec![0.0; grid.num_cells()];
    let st = solver.solve(&rhs, &mut x);
    assert!(st.converged, "GMG-PCG did not converge at n={n}: {st:?}");
    (l2_err(&grid, &x, exact), st.iterations)
}

#[test]
fn gmg_pcg_poisson_mms_second_order_dirichlet_and_mixed() {
    for bc_z in [PressureBcKind::DirichletZero, PressureBcKind::NeumannZero] {
        let ns = [8, 16, 32];
        let res: Vec<(f64, usize)> = ns.iter().map(|&n| poisson_mms(n, bc_z)).collect();
        let errs: Vec<f64> = res.iter().map(|r| r.0).collect();
        let ords = orders(&errs);
        println!(
            "poisson MMS bc_z={bc_z:?}: n={ns:?} L2={} PCG iters={:?} order={ords:.3?}",
            sci(&errs),
            res.iter().map(|r| r.1).collect::<Vec<_>>()
        );
        assert!(
            ords.iter().all(|&p| p >= 1.9),
            "Poisson MMS order below 1.9 for bc_z={bc_z:?}: {ords:?}"
        );
        // GMG-PCG iteration count must stay bounded under refinement.
        assert!(res.iter().all(|r| r.1 <= 30), "PCG iterations not mesh-bounded: {res:?}");
    }
}

/// Transient pure conduction (`u = 0`): `dT/dt = a lap T` on the unit cube,
/// `T = 0` on all faces, `T(x,0) = sin(pi x) sin(pi y) sin(pi z)`, exact
/// `T = T0 exp(-3 a pi^2 t)`. `dt ~ h^2`, so forward-Euler time error is
/// `O(h^2)` and the expected global order is 2.
fn conduction_decay(n: usize) -> (f64, f64) {
    let grid = MacGrid::new(n, n, n, 1.0, 1.0, 1.0);
    let alpha = 1.0;
    let cfg = ThermalConfig {
        prandtl: 1.0,
        prandtl_turb: 1.0,
        bcs: DomainThermalBcs {
            x_min: ThermalBc::Dirichlet(0.0),
            x_max: ThermalBc::Dirichlet(0.0),
            y_min: ThermalBc::Dirichlet(0.0),
            y_max: ThermalBc::Dirichlet(0.0),
            z_min: ThermalBc::Dirichlet(0.0),
            z_max: ThermalBc::Dirichlet(0.0),
        },
    };
    let nu = alpha * cfg.prandtl; // step_thermal uses alpha = nu / Pr
    let vel = VelocityField::zeros(&grid);
    let nu_t = vec![0.0; grid.num_cells()];
    let shape = |p: [f64; 3]| (PI * p[0]).sin() * (PI * p[1]).sin() * (PI * p[2]).sin();
    let mut t = vec![0.0; grid.num_cells()];
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                t[grid.c_idx(i, j, k)] = shape(grid.cell_center(i, j, k));
            }
        }
    }
    let mut buf = vec![0.0; grid.num_cells()];
    let t_end = 0.02;
    let h = grid.dx;
    let n_steps = (t_end / (0.1 * h * h / alpha)).ceil() as usize;
    let dt = t_end / n_steps as f64;
    let mut worst_rel_balance: f64 = 0.0;
    for _ in 0..n_steps {
        let st = step_thermal(&grid, &vel, nu, &nu_t, &cfg, None, dt, &mut t, &mut buf);
        // Conservation residual relative to the boundary heat flow this step.
        let rel = st.conservation_error / st.boundary_flux.abs().max(1e-300);
        worst_rel_balance = worst_rel_balance.max(rel);
    }
    let decay = (-3.0 * alpha * PI * PI * t_end).exp();
    (l2_err(&grid, &t, |p| shape(p) * decay), worst_rel_balance)
}

#[test]
fn zero_velocity_thermal_step_is_second_order_conservative_conduction() {
    let ns = [8, 16, 32];
    let res: Vec<(f64, f64)> = ns.iter().map(|&n| conduction_decay(n)).collect();
    let errs: Vec<f64> = res.iter().map(|r| r.0).collect();
    let ords = orders(&errs);
    let bal: Vec<f64> = res.iter().map(|r| r.1).collect();
    println!("conduction decay: n={ns:?} L2={} order={ords:.3?} max rel energy residual={}", sci(&errs), sci(&bal));
    assert!(ords.iter().all(|&p| p >= 1.9), "conduction order below 1.9: {ords:?}");
    assert!(bal.iter().all(|&b| b < 1e-13), "discrete energy balance violated: {bal:?}");
}
