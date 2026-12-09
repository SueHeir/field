//! Validation benchmark driver for `field_incomp`:
//!
//! 1. `cavity100`  - 2-D Ghia et al. (1982) lid-driven cavity at Re = 100 (64x64)
//! 2. `cavity1000` - 2-D Ghia et al. (1982) lid-driven cavity at Re = 1000 (128x128)
//! 3. `sphere`     - 3-D Re = 100 stationary isothermal sphere drag & Nusselt (Pr = 0.71,
//!                   zero empirical closures, <1e-13 discrete thermal conservation)
//! 4. `channel`    - 3-D Re_tau = 180 turbulent channel flow with WALE LES
//!                   (compared against Moser, Kim & Mansour 1999 DNS)

use field_incomp::{
    DomainThermalBcs, DomainVelocityBcs, GmgPcgConfig, IbmMask, IncompConfig, IncompSolver,
    LesModel, MacGrid, SphereBody, ThermalConfig, TimeScheme,
};
use std::env;
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

// Ghia, Ghia & Shin (1982), J. Comput. Phys. 48(3), 387-411, Table I: u(0.5, y)
const GHIA_Y: [f64; 17] = [
    1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813,
    0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000,
];
const GHIA_U_100: [f64; 17] = [
    1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.21090,
    -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000,
];
const GHIA_U_1000: [f64; 17] = [
    1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080, -0.10648,
    -0.27805, -0.38289, -0.29730, -0.22220, -0.20196, -0.18109, 0.00000,
];

// Ghia, Ghia & Shin (1982), Table II: v(x, 0.5)
const GHIA_X: [f64; 17] = [
    1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 0.2344, 0.2266,
    0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000,
];
const GHIA_V_100: [f64; 17] = [
    0.00000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
    0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233, 0.00000,
];
const GHIA_V_1000: [f64; 17] = [
    0.00000, -0.21388, -0.27669, -0.33714, -0.39188, -0.51550, -0.42665, -0.31966, 0.02526,
    0.32235, 0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485, 0.00000,
];

/// Linearly interpolate `u(0.5, y)` from the staggered MAC `u` face at `i = nx / 2`.
fn sample_u_centerline(solver: &IncompSolver, y: f64) -> f64 {
    if y <= 0.0 {
        return 0.0;
    }
    if y >= 1.0 {
        return 1.0;
    }
    let g = &solver.grid;
    let i_mid = g.nx / 2;
    let fy = y / g.dy - 0.5;
    if fy <= 0.0 {
        // Between bottom wall (y=0, u=0) and j=0 (y=0.5*dy)
        let u0 = solver.vel.u[g.u_idx(i_mid, 0, 0)];
        return u0 * (y / (0.5 * g.dy));
    }
    if fy >= (g.ny - 1) as f64 {
        // Between j=ny-1 (y=1-0.5*dy) and top wall (y=1, u=1)
        let un = solver.vel.u[g.u_idx(i_mid, g.ny - 1, 0)];
        let t = (y - (1.0 - 0.5 * g.dy)) / (0.5 * g.dy);
        return un + t * (1.0 - un);
    }
    let j0 = fy.floor() as usize;
    let j1 = j0 + 1;
    let frac = fy - j0 as f64;
    let u0 = solver.vel.u[g.u_idx(i_mid, j0, 0)];
    let u1 = solver.vel.u[g.u_idx(i_mid, j1, 0)];
    u0 + frac * (u1 - u0)
}

/// Linearly interpolate `v(x, 0.5)` from the staggered MAC `v` face at `j = ny / 2`.
fn sample_v_centerline(solver: &IncompSolver, x: f64) -> f64 {
    if x <= 0.0 || x >= 1.0 {
        return 0.0;
    }
    let g = &solver.grid;
    let j_mid = g.ny / 2;
    let fx = x / g.dx - 0.5;
    if fx <= 0.0 {
        let v0 = solver.vel.v[g.v_idx(0, j_mid, 0)];
        return v0 * (x / (0.5 * g.dx));
    }
    if fx >= (g.nx - 1) as f64 {
        let vn = solver.vel.v[g.v_idx(g.nx - 1, j_mid, 0)];
        let t = (x - (1.0 - 0.5 * g.dx)) / (0.5 * g.dx);
        return vn * (1.0 - t);
    }
    let i0 = fx.floor() as usize;
    let i1 = i0 + 1;
    let frac = fx - i0 as f64;
    let v0 = solver.vel.v[g.v_idx(i0, j_mid, 0)];
    let v1 = solver.vel.v[g.v_idx(i1, j_mid, 0)];
    v0 + frac * (v1 - v0)
}

fn run_cavity(re: f64, n: usize, t_end: f64, out_dir: Option<&Path>, max_secs: f64) {
    let t0 = Instant::now();
    let grid = MacGrid::new_2d(n, n, 1.0, 1.0);
    let nu = 1.0 / re;
    let mut cfg = IncompConfig::laminar(nu, DomainVelocityBcs::lid_driven_cavity_2d(1.0));
    cfg.pressure = GmgPcgConfig {
        rtol: 1e-9,
        atol: 1e-12,
        ..Default::default()
    };
    let mut solver = IncompSolver::new(grid, cfg);

    let dt_max = (0.35 * grid.dx).min(0.08 * grid.dx * grid.dx / nu);
    let n_steps = (t_end / dt_max).ceil().max(1.0) as usize;
    let dt = t_end / n_steps as f64;
    let mut total_p_iters = 0usize;
    let mut max_div = 0.0_f64;

    for _ in 0..n_steps {
        if t0.elapsed().as_secs_f64() >= max_secs {
            eprintln!(
                "ERROR: cavity{} hit max_secs={:.1}s at step {}/{} (t={:.4}/{:.4})",
                re as usize, max_secs, solver.step_count, n_steps, solver.time, t_end
            );
            std::process::exit(1);
        }
        let stats = solver.step(dt);
        total_p_iters += stats.pressure.iterations;
        max_div = max_div.max(stats.max_divergence);
    }

    let (ref_u, ref_v) = if (re - 100.0).abs() < 1.0 {
        (&GHIA_U_100, &GHIA_V_100)
    } else {
        (&GHIA_U_1000, &GHIA_V_1000)
    };

    let mut u_se = 0.0;
    let mut u_max_err = 0.0_f64;
    let mut v_se = 0.0;
    let mut v_max_err = 0.0_f64;

    let mut u_num = [0.0; 17];
    let mut v_num = [0.0; 17];
    for idx in 0..17 {
        u_num[idx] = sample_u_centerline(&solver, GHIA_Y[idx]);
        let eu = (u_num[idx] - ref_u[idx]).abs();
        u_se += eu * eu;
        u_max_err = u_max_err.max(eu);

        v_num[idx] = sample_v_centerline(&solver, GHIA_X[idx]);
        let ev = (v_num[idx] - ref_v[idx]).abs();
        v_se += ev * ev;
        v_max_err = v_max_err.max(ev);
    }
    let u_rmse = (u_se / 17.0).sqrt();
    let v_rmse = (v_se / 17.0).sqrt();
    let mean_p_iters = total_p_iters as f64 / solver.step_count.max(1) as f64;
    let wall = t0.elapsed().as_secs_f64();

    if let Some(dir) = out_dir {
        let path = dir.join(format!("cavity_re{}.csv", re as usize));
        let mut w = BufWriter::new(File::create(path).expect("create cavity csv"));
        writeln!(w, "y,u_num,u_ghia,x,v_num,v_ghia").unwrap();
        for idx in 0..17 {
            writeln!(
                w,
                "{:.4},{:.6},{:.6},{:.4},{:.6},{:.6}",
                GHIA_Y[idx], u_num[idx], ref_u[idx], GHIA_X[idx], v_num[idx], ref_v[idx]
            )
            .unwrap();
        }
    }

    println!(
        "RESULT case=cavity{} re={} n={} steps={} time={:.3} u_rmse={:.6} u_max={:.6} v_rmse={:.6} v_max={:.6} max_div={:.3e} mean_pcg_iters={:.2} mg_levels={} wall_secs={:.2}",
        re as usize,
        re as usize,
        n,
        solver.step_count,
        solver.time,
        u_rmse,
        u_max_err,
        v_rmse,
        v_max_err,
        max_div,
        mean_p_iters,
        solver.pressure_solver.num_levels(),
        wall
    );
}

fn run_sphere(
    nx: usize,
    ny: usize,
    nz: usize,
    t_end: f64,
    out_dir: Option<&Path>,
    max_secs: f64,
) {
    let t0 = Instant::now();
    let diameter = 1.0;
    let u_inf = 1.0;
    let re = 100.0;
    let pr = 0.71;
    let nu = u_inf * diameter / re;
    let alpha = nu / pr;
    let t_inf = 0.0;
    let t_sphere = 1.0;

    // Uniform cubic cells: dx = dy = dz = 6.4 / ny (for 128x64x64 -> dx = 0.1 = D/10, L = 12.8 x 6.4 x 6.4)
    let ly = 6.4;
    let dx = ly / ny as f64;
    let lx = dx * nx as f64;
    let lz = dx * nz as f64;
    let grid = MacGrid::new(nx, ny, nz, lx, ly, lz);

    let mut cfg = IncompConfig::laminar(nu, DomainVelocityBcs::external_flow(u_inf));
    cfg.pressure = GmgPcgConfig {
        rtol: 1e-8,
        atol: 1e-11,
        ..Default::default()
    };
    cfg.thermal = Some(ThermalConfig {
        prandtl: pr,
        prandtl_turb: 0.85,
        bcs: DomainThermalBcs::external_flow(t_inf),
    });

    let mut solver = IncompSolver::new(grid, cfg);
    solver.vel.init_with(&grid, |_| [u_inf, 0.0, 0.0]);
    if let Some(t) = &mut solver.temp {
        t.fill(t_inf);
    }

    let center = [3.2, 0.5 * ly, 0.5 * lz];
    let sphere = SphereBody::stationary_isothermal(center, diameter, t_sphere);
    let mask = IbmMask::from_sphere(&grid, &sphere);
    // Initialize interior sphere temperature to T_s for clean startup
    if let Some(t) = &mut solver.temp {
        for (ti, &a) in t.data.iter_mut().zip(mask.alpha_c.iter()) {
            *ti = (1.0 - a) * t_inf + a * t_sphere;
        }
    }
    solver.set_ibm(mask);

    // Choose an exact integer step count so every step uses the same constant dt,
    // avoiding a tiny fractional final step whose 1/dt direct-forcing IBM scaling
    // would produce an unphysical spike in Cd and Nu at t = t_end.
    let dt_max = (0.35 * dx / u_inf).min(0.15 * dx * dx / alpha.max(nu));
    let n_steps = (t_end / dt_max).ceil().max(1.0) as usize;
    let dt = t_end / n_steps as f64;
    let area_ref = 0.25 * PI * diameter * diameter;
    let mut max_thermal_cons_err = 0.0_f64;
    let mut max_div = 0.0_f64;
    let mut total_p_iters = 0usize;
    let mut history: Vec<(f64, f64, f64, f64)> = Vec::new();

    // Average Cd and Nu over the final 25% of simulation time
    let t_avg_start = 0.75 * t_end;
    let mut cd_sum = 0.0;
    let mut nu_sum = 0.0;
    let mut avg_count = 0usize;

    for step in 1..=n_steps {
        if t0.elapsed().as_secs_f64() >= max_secs {
            eprintln!(
                "ERROR: sphere hit max_secs={:.1}s at step {}/{} (t={:.4}/{:.4})",
                max_secs, solver.step_count, n_steps, solver.time, t_end
            );
            std::process::exit(1);
        }
        let stats = solver.step(dt);
        total_p_iters += stats.pressure.iterations;
        max_div = max_div.max(stats.max_divergence);

        let cd = stats.ibm_force[0] / (0.5 * cfg.rho * u_inf * u_inf * area_ref);
        let tstats = stats.thermal.unwrap();
        let nusselt = tstats.ibm_heat_source / (PI * diameter * alpha * (t_sphere - t_inf));
        max_thermal_cons_err = max_thermal_cons_err.max(tstats.conservation_error);

        if step % 5 == 0 || step == n_steps {
            history.push((solver.time, cd, nusselt, tstats.conservation_error));
        }
        if solver.time >= t_avg_start - 1e-12 {
            cd_sum += cd;
            nu_sum += nusselt;
            avg_count += 1;
        }
    }

    if avg_count == 0 {
        eprintln!(
            "ERROR: sphere collected 0 averaging samples (t={:.4}, t_avg_start={:.4})",
            solver.time, t_avg_start
        );
        std::process::exit(1);
    }
    let cd_mean = cd_sum / avg_count as f64;
    let nu_mean = nu_sum / avg_count as f64;
    let mean_p_iters = total_p_iters as f64 / solver.step_count.max(1) as f64;
    let wall = t0.elapsed().as_secs_f64();

    if let Some(dir) = out_dir {
        let path = dir.join("sphere_history.csv");
        let mut w = BufWriter::new(File::create(path).expect("create sphere csv"));
        writeln!(w, "time,cd,nusselt,thermal_cons_err").unwrap();
        for (t, cd, nu_v, err) in &history {
            writeln!(w, "{t:.5},{cd:.6},{nu_v:.6},{err:.3e}").unwrap();
        }
    }

    println!(
        "RESULT case=sphere re=100 pr={:.2} nx={} ny={} nz={} d_over_dx={:.2} steps={} time={:.3} cd={:.5} nusselt={:.5} max_thermal_cons_err={:.3e} max_div={:.3e} mean_pcg_iters={:.2} lvl0_par={} lvl1_par={} lvl2_par={} wall_secs={:.2}",
        pr,
        nx,
        ny,
        nz,
        diameter / dx,
        solver.step_count,
        solver.time,
        cd_mean,
        nu_mean,
        max_thermal_cons_err,
        max_div,
        mean_p_iters,
        solver.pressure_solver.level_is_parallel(0),
        solver.pressure_solver.level_is_parallel(1),
        solver.pressure_solver.level_is_parallel(2),
        wall
    );
}

fn run_channel(
    nx: usize,
    ny: usize,
    nz: usize,
    les_name: &str,
    t_end: f64,
    out_dir: Option<&Path>,
    max_secs: f64,
) {
    let t0 = Instant::now();
    let re_tau = 180.0;
    let delta = 1.0;
    let u_tau = 1.0;
    let nu = u_tau * delta / re_tau;
    let lx = 2.0 * PI * delta;
    let ly = 2.0 * delta;
    let lz = PI * delta;
    let grid = MacGrid::new(nx, ny, nz, lx, ly, lz);

    let les = match les_name {
        "smagorinsky" => LesModel::SMAGORINSKY_CHANNEL,
        "none" => LesModel::None,
        _ => LesModel::WALE_DEFAULT,
    };

    let mut cfg = IncompConfig::laminar(nu, DomainVelocityBcs::channel());
    cfg.body_force = [u_tau * u_tau / delta, 0.0, 0.0];
    cfg.les = les;
    cfg.time_scheme = TimeScheme::AdamsBashforth2;
    cfg.pressure = GmgPcgConfig {
        rtol: 1e-7,
        atol: 1e-10,
        ..Default::default()
    };

    let mut solver = IncompSolver::new(grid, cfg);

    // Initialize with Reichardt mean turbulent profile + 3-D divergence-free streaks/rolls
    // to trigger immediate self-sustaining 3-D turbulence.
    let reichardt = |y: f64| -> f64 {
        let y_wall = y.min(ly - y).max(0.0);
        let yp = y_wall * re_tau;
        (1.0 / 0.41) * (1.0 + 0.41 * yp).ln()
            + 7.8 * (1.0 - (-yp / 11.0).exp() - (yp / 11.0) * (-0.33 * yp).exp())
    };
    let kx = 2.0 * PI / lx;
    let kz = 2.0 * PI / lz;

    solver.vel.init_with(&grid, |[x, y, z]| {
        let eta = y / delta; // 0..2
        let s = (0.5 * PI * eta).sin(); // 0 at walls, 1 at center
        let u_mean = reichardt(y);
        let u_pert = 2.5 * s * (2.0 * kz * z).sin() * (kx * x).cos()
            + 1.5 * s * s * (3.0 * kz * z + 0.7).cos() * (2.0 * kx * x).sin();
        let v_pert = 1.2 * (PI * eta).sin() * (2.0 * kz * z).cos() * (kx * x).sin()
            + 0.8 * (2.0 * PI * eta).sin() * (3.0 * kz * z).sin() * (2.0 * kx * x).cos();
        let w_pert = 1.2 * s * (PI * eta).cos() * (2.0 * kz * z).sin() * (kx * x).cos()
            + 0.8 * s * (3.0 * kz * z).cos() * (2.0 * kx * x).sin();
        [u_mean + u_pert, v_pert, w_pert]
    });

    let t_avg_start = 0.5 * t_end;
    let mut u_sum = vec![0.0; ny];
    let mut uu_sum = vec![0.0; ny];
    let mut vv_sum = vec![0.0; ny];
    let mut ww_sum = vec![0.0; ny];
    let mut uv_sum = vec![0.0; ny];
    let mut nut_sum = vec![0.0; ny];
    let mut n_samples = 0usize;
    let mut total_p_iters = 0usize;
    let mut max_div = 0.0_f64;

    while solver.time < t_end {
        if t0.elapsed().as_secs_f64() >= max_secs {
            eprintln!(
                "ERROR: channel hit max_secs={:.1}s at step {} (t={:.4}/{:.4}, samples={})",
                max_secs, solver.step_count, solver.time, t_end, n_samples
            );
            std::process::exit(1);
        }
        let dt = solver.suggest_dt(0.35, 0.25, 0.004);
        let stats = solver.step(dt);
        total_p_iters += stats.pressure.iterations;
        max_div = max_div.max(stats.max_divergence);

        if solver.time >= t_avg_start && solver.step_count % 5 == 0 {
            let plane_n = (nx * nz) as f64;
            for j in 0..ny {
                let mut su = 0.0;
                let mut sv = 0.0;
                let mut sw = 0.0;
                let mut snut = 0.0;
                for k in 0..nz {
                    for i in 0..nx {
                        let [uc, vc, wc] = solver.vel.cell_velocity(&grid, i, j, k);
                        su += uc;
                        sv += vc;
                        sw += wc;
                        snut += solver.nu_t.data[grid.c_idx(i, j, k)];
                    }
                }
                let um = su / plane_n;
                let vm = sv / plane_n;
                let wm = sw / plane_n;
                let mut suu = 0.0;
                let mut svv = 0.0;
                let mut sww = 0.0;
                let mut suv = 0.0;
                for k in 0..nz {
                    for i in 0..nx {
                        let [uc, vc, wc] = solver.vel.cell_velocity(&grid, i, j, k);
                        let du = uc - um;
                        let dv = vc - vm;
                        let dw = wc - wm;
                        suu += du * du;
                        svv += dv * dv;
                        sww += dw * dw;
                        suv += du * dv;
                    }
                }
                u_sum[j] += um;
                uu_sum[j] += suu / plane_n;
                vv_sum[j] += svv / plane_n;
                ww_sum[j] += sww / plane_n;
                uv_sum[j] += suv / plane_n;
                nut_sum[j] += snut / plane_n;
            }
            n_samples += 1;
        }
    }

    if n_samples == 0 {
        eprintln!(
            "ERROR: channel collected 0 averaging samples (t={:.4}, t_avg_start={:.4})",
            solver.time, t_avg_start
        );
        std::process::exit(1);
    }

    let inv_s = 1.0 / n_samples as f64;
    let half = ny / 2;
    let mut u_prof = vec![0.0; half];
    let mut urms_prof = vec![0.0; half];
    let mut vrms_prof = vec![0.0; half];
    let mut wrms_prof = vec![0.0; half];
    let mut uv_prof = vec![0.0; half];
    let mut nut_prof = vec![0.0; half];
    let mut yp_prof = vec![0.0; half];

    for j in 0..half {
        let jt = ny - 1 - j;
        let y = (j as f64 + 0.5) * grid.dy;
        yp_prof[j] = y * re_tau;
        u_prof[j] = 0.5 * (u_sum[j] + u_sum[jt]) * inv_s;
        urms_prof[j] = (0.5 * (uu_sum[j] + uu_sum[jt]) * inv_s).sqrt();
        vrms_prof[j] = (0.5 * (vv_sum[j] + vv_sum[jt]) * inv_s).sqrt();
        wrms_prof[j] = (0.5 * (ww_sum[j] + ww_sum[jt]) * inv_s).sqrt();
        // Top half has opposite sign of <u'v'>
        uv_prof[j] = 0.5 * (-uv_sum[j] + uv_sum[jt]) * inv_s;
        nut_prof[j] = 0.5 * (nut_sum[j] + nut_sum[jt]) * inv_s / nu;
    }

    let u_bulk = u_prof.iter().sum::<f64>() / half as f64;
    let u_center = u_prof[half - 1];
    let tau_w = nu * u_prof[0] / (0.5 * grid.dy);
    let u_tau_meas = tau_w.max(0.0).sqrt();
    let re_tau_meas = u_tau_meas * delta / nu;
    let max_urms = urms_prof.iter().fold(0.0_f64, |a, &b| a.max(b));
    let max_uv = uv_prof.iter().fold(0.0_f64, |a, &b| a.max(b));
    let wall_nut_ratio = nut_prof[0];
    let max_nut_ratio = nut_prof.iter().fold(0.0_f64, |a, &b| a.max(b));
    let mean_p_iters = total_p_iters as f64 / solver.step_count.max(1) as f64;
    let wall = t0.elapsed().as_secs_f64();

    if let Some(dir) = out_dir {
        let path = dir.join(format!("channel_{les_name}.csv"));
        let mut w = BufWriter::new(File::create(path).expect("create channel csv"));
        writeln!(w, "y_plus,u_plus,u_rms,v_rms,w_rms,neg_uv,nut_over_nu").unwrap();
        for j in 0..half {
            writeln!(
                w,
                "{:.4},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                yp_prof[j],
                u_prof[j],
                urms_prof[j],
                vrms_prof[j],
                wrms_prof[j],
                uv_prof[j],
                nut_prof[j]
            )
            .unwrap();
        }
    }

    println!(
        "RESULT case=channel les={} nx={} ny={} nz={} steps={} time={:.3} samples={} u_bulk={:.4} u_center={:.4} re_tau_meas={:.2} max_urms={:.4} max_neg_uv={:.4} wall_nut_ratio={:.5} max_nut_ratio={:.4} max_div={:.3e} mean_pcg_iters={:.2} wall_secs={:.2}",
        les_name,
        nx,
        ny,
        nz,
        solver.step_count,
        solver.time,
        n_samples,
        u_bulk,
        u_center,
        re_tau_meas,
        max_urms,
        max_uv,
        wall_nut_ratio,
        max_nut_ratio,
        max_div,
        mean_p_iters,
        wall
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut case = "all".to_string();
    let mut out_dir: Option<String> = None;
    let mut max_secs = 600.0_f64;
    let mut les = "wale".to_string();
    let mut sphere_nx = 96usize;
    let mut sphere_ny = 48usize;
    let mut sphere_nz = 48usize;
    let mut sphere_tend = 12.0_f64;
    let mut channel_tend = 4.0_f64;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--case" => {
                i += 1;
                case = args[i].clone();
            }
            "--out-dir" => {
                i += 1;
                out_dir = Some(args[i].clone());
            }
            "--max-secs" => {
                i += 1;
                max_secs = args[i].parse().expect("valid --max-secs");
            }
            "--les" => {
                i += 1;
                les = args[i].clone();
            }
            "--sphere-grid" => {
                i += 1;
                let parts: Vec<usize> = args[i]
                    .split('x')
                    .map(|s| s.parse().expect("valid N"))
                    .collect();
                assert_eq!(parts.len(), 3, "use --sphere-grid NxM xK");
                sphere_nx = parts[0];
                sphere_ny = parts[1];
                sphere_nz = parts[2];
            }
            "--sphere-tend" => {
                i += 1;
                sphere_tend = args[i].parse().expect("valid --sphere-tend");
            }
            "--channel-tend" => {
                i += 1;
                channel_tend = args[i].parse().expect("valid --channel-tend");
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(ref d) = out_dir {
        fs::create_dir_all(d).expect("create --out-dir");
    }
    let out_path = out_dir.as_deref().map(Path::new);

    match case.as_str() {
        "cavity100" => run_cavity(100.0, 64, 15.0, out_path, max_secs),
        "cavity1000" => run_cavity(1000.0, 128, 45.0, out_path, max_secs),
        "sphere" => run_sphere(sphere_nx, sphere_ny, sphere_nz, sphere_tend, out_path, max_secs),
        "channel" => run_channel(48, 48, 32, &les, channel_tend, out_path, max_secs),
        "all" => {
            run_cavity(100.0, 64, 15.0, out_path, max_secs);
            run_cavity(1000.0, 128, 45.0, out_path, max_secs);
            run_sphere(sphere_nx, sphere_ny, sphere_nz, sphere_tend, out_path, max_secs);
            run_channel(48, 48, 32, &les, channel_tend, out_path, max_secs);
        }
        other => {
            eprintln!("unknown --case: {other} (expected cavity100|cavity1000|sphere|channel|all)");
            std::process::exit(2);
        }
    }
}
