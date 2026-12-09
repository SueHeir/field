//! 3-D staggered-MAC incompressible Navier-Stokes projection solver with
//! symmetric 3-level GMG-PCG pressure solve, WALE/Smagorinsky LES, and
//! direct-forcing momentum & thermal IBM.

use crate::bc::{DomainVelocityBcs, VelocityBc};
use crate::grid::{MacGrid, ScalarField, VelocityField};
use crate::ibm::IbmMask;
use crate::les::{compute_eddy_viscosity, LesModel};
use crate::pressure::{GmgPcgConfig, GmgPcgSolver, PressureSolveStats, PARALLEL_CELL_THRESHOLD};
use crate::thermal::{step_thermal, ThermalConfig, ThermalStepStats};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Time-integration scheme for the momentum predictor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimeScheme {
    /// First-order explicit Forward Euler predictor + projection.
    ForwardEuler,
    /// Second-order Adams-Bashforth predictor (Euler on step 0) + projection.
    AdamsBashforth2,
}

impl Default for TimeScheme {
    fn default() -> Self {
        Self::AdamsBashforth2
    }
}

/// Configuration for [`IncompSolver`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct IncompConfig {
    /// Kinematic molecular viscosity `nu`.
    pub nu: f64,
    /// Fluid density `rho` (used for IBM force scaling; default `1.0`).
    pub rho: f64,
    /// Constant volumetric body force `[f_x, f_y, f_z]` (e.g. channel driving pressure gradient).
    pub body_force: [f64; 3],
    /// Velocity boundary conditions on the six domain faces.
    pub velocity_bcs: DomainVelocityBcs,
    /// Subgrid-scale LES model (`None`, `Smagorinsky`, or `Wale`).
    pub les: LesModel,
    /// Momentum time-integration scheme.
    pub time_scheme: TimeScheme,
    /// Pressure GMG-PCG solver configuration.
    pub pressure: GmgPcgConfig,
    /// Optional passive-scalar thermal solver configuration.
    pub thermal: Option<ThermalConfig>,
}

impl IncompConfig {
    /// Create a laminar configuration with molecular viscosity `nu` and boundary conditions `velocity_bcs`.
    pub fn laminar(nu: f64, velocity_bcs: DomainVelocityBcs) -> Self {
        Self {
            nu,
            rho: 1.0,
            body_force: [0.0, 0.0, 0.0],
            velocity_bcs,
            les: LesModel::None,
            time_scheme: TimeScheme::AdamsBashforth2,
            pressure: GmgPcgConfig::default(),
            thermal: None,
        }
    }
}

/// Per-step diagnostics returned by [`IncompSolver::step`].
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct StepStats {
    /// Step index (1-based after the first step).
    pub step: usize,
    /// Current simulation time after the step.
    pub time: f64,
    /// Time step size `dt` used.
    pub dt: f64,
    /// Pressure GMG-PCG solve statistics.
    pub pressure: PressureSolveStats,
    /// Maximum absolute discrete velocity divergence `max |div(u)|` after projection.
    pub max_divergence: f64,
    /// Hydrodynamic force `[F_x, F_y, F_z]` exerted by the fluid on the immersed body (zero if no IBM).
    pub ibm_force: [f64; 3],
    /// Maximum eddy viscosity `max(nu_t)` across the domain.
    pub max_nu_t: f64,
    /// Thermal step diagnostics if thermal transport is enabled.
    pub thermal: Option<ThermalStepStats>,
}

/// 3-D staggered-MAC incompressible Navier-Stokes solver.
pub struct IncompSolver {
    /// Underlying MAC grid geometry.
    pub grid: MacGrid,
    /// Solver configuration.
    pub config: IncompConfig,
    /// Current staggered velocity field `(u, v, w)`.
    pub vel: VelocityField,
    /// Current cell-centered pressure field `p`.
    pub pressure: ScalarField,
    /// Cell-centered SGS eddy viscosity `nu_t`.
    pub nu_t: ScalarField,
    /// Optional cell-centered temperature field `T`.
    pub temp: Option<ScalarField>,
    /// Optional direct-forcing immersed boundary mask.
    pub ibm: Option<IbmMask>,
    /// Symmetric 3-level GMG-PCG pressure Poisson solver.
    pub pressure_solver: GmgPcgSolver,
    /// Number of completed time steps.
    pub step_count: usize,
    /// Current simulation time.
    pub time: f64,

    // Pre-allocated scratch buffers (allocation-free stepping)
    rhs: VelocityField,
    rhs_prev: VelocityField,
    div_rhs: Vec<f64>,
    dp: Vec<f64>,
    thermal_rhs: Vec<f64>,
}

impl IncompSolver {
    /// Construct a new incompressible Navier-Stokes solver on `grid`.
    pub fn new(grid: MacGrid, config: IncompConfig) -> Self {
        config.velocity_bcs.validate();
        if let Some(tcfg) = config.thermal {
            tcfg.bcs.validate();
        }
        let pressure_bcs = config.velocity_bcs.pressure_bcs();
        let pressure_solver = GmgPcgSolver::new(&grid, pressure_bcs, config.pressure);
        let n = grid.num_cells();
        let temp = config.thermal.map(|_| ScalarField::zeros(&grid));
        let thermal_rhs = if config.thermal.is_some() {
            vec![0.0; n]
        } else {
            Vec::new()
        };

        Self {
            vel: VelocityField::zeros(&grid),
            pressure: ScalarField::zeros(&grid),
            nu_t: ScalarField::zeros(&grid),
            temp,
            ibm: None,
            pressure_solver,
            step_count: 0,
            time: 0.0,
            rhs: VelocityField::zeros(&grid),
            rhs_prev: VelocityField::zeros(&grid),
            div_rhs: vec![0.0; n],
            dp: vec![0.0; n],
            thermal_rhs,
            grid,
            config,
        }
    }

    /// Attach a direct-forcing momentum/thermal immersed boundary mask.
    pub fn set_ibm(&mut self, mask: IbmMask) {
        self.ibm = Some(mask);
    }

    /// Estimate a stable explicit time step based on advective CFL and viscous/thermal diffusion.
    pub fn suggest_dt(&self, cfl: f64, diff_factor: f64, max_dt: f64) -> f64 {
        let [mu, mv, mw] = self.vel.max_abs_components();
        let inv_dt_adv = mu / self.grid.dx
            + mv / self.grid.dy
            + if self.grid.nz > 1 {
                mw / self.grid.dz
            } else {
                0.0
            };
        let dt_adv = if inv_dt_adv > 1e-12 {
            cfl / inv_dt_adv
        } else {
            max_dt
        };

        let max_nut = self.nu_t.data.iter().fold(0.0_f64, |a, &x| a.max(x));
        let nu_eff_max = self.config.nu + max_nut;
        let mut diff_max = nu_eff_max;
        if let Some(tcfg) = self.config.thermal {
            let alpha_max = self.config.nu / tcfg.prandtl + max_nut / tcfg.prandtl_turb;
            diff_max = diff_max.max(alpha_max);
        }

        let inv_h2 = 1.0 / (self.grid.dx * self.grid.dx)
            + 1.0 / (self.grid.dy * self.grid.dy)
            + if self.grid.nz > 1 {
                1.0 / (self.grid.dz * self.grid.dz)
            } else {
                0.0
            };
        let scheme_factor = match self.config.time_scheme {
            TimeScheme::ForwardEuler => 2.0,
            TimeScheme::AdamsBashforth2 => 4.0,
        };
        let dt_diff = if diff_max > 0.0 {
            diff_factor / (scheme_factor * diff_max * inv_h2)
        } else {
            max_dt
        };

        dt_adv.min(dt_diff).min(max_dt)
    }

    /// Advance the coupled Navier-Stokes (and optional thermal) system by one step `dt`.
    pub fn step(&mut self, dt: f64) -> StepStats {
        let bcs = self.config.velocity_bcs;
        bcs.apply_normal_velocity(&self.grid, &mut self.vel);

        // 1. Update LES SGS eddy viscosity nu_t
        compute_eddy_viscosity(
            self.config.les,
            &self.grid,
            &self.vel,
            &bcs,
            &mut self.nu_t.data,
        );
        let max_nu_t = self.nu_t.data.iter().fold(0.0_f64, |a, &x| a.max(x));

        // 2. Compute momentum RHS (advection + variable-viscosity diffusion + body force)
        compute_momentum_rhs(
            &self.grid,
            &self.vel,
            &self.nu_t.data,
            self.config.nu,
            self.config.body_force,
            &bcs,
            &mut self.rhs,
        );

        // 3. Explicit predictor with incremental pressure gradient -grad(p^n)
        let use_ab2 =
            self.config.time_scheme == TimeScheme::AdamsBashforth2 && self.step_count > 0;
        let nx = self.grid.nx;
        let ny = self.grid.ny;
        let nz = self.grid.nz;
        let dx = self.grid.dx;
        let dy = self.grid.dy;
        let dz = self.grid.dz;

        // Predict u^*
        let u_i_start = if bcs.periodic_x() { 0 } else { 1 };
        for k in 0..nz {
            for j in 0..ny {
                for i in u_i_start..nx {
                    let ui = self.grid.u_idx(i, j, k);
                    let r_now = self.rhs.u[ui];
                    let r_eff = if use_ab2 {
                        1.5 * r_now - 0.5 * self.rhs_prev.u[ui]
                    } else {
                        r_now
                    };
                    let il = if i == 0 { nx - 1 } else { i - 1 };
                    let dp_dx = (self.pressure.data[self.grid.c_idx(i, j, k)]
                        - self.pressure.data[self.grid.c_idx(il, j, k)])
                        / dx;
                    self.vel.u[ui] += dt * (r_eff - dp_dx);
                }
            }
        }

        // Convective outflow predictor on XMax if Outflow
        if bcs.x_max == VelocityBc::Outflow {
            let mut u_sum = 0.0;
            for k in 0..nz {
                for j in 0..ny {
                    u_sum += self.vel.u[self.grid.u_idx(nx, j, k)];
                }
            }
            let u_conv = (u_sum / (ny * nz) as f64).max(0.0);
            for k in 0..nz {
                for j in 0..ny {
                    let u_out = self.vel.u[self.grid.u_idx(nx, j, k)];
                    let u_in = self.vel.u[self.grid.u_idx(nx - 1, j, k)];
                    self.vel.u[self.grid.u_idx(nx, j, k)] =
                        u_out - dt * u_conv * (u_out - u_in) / dx;
                }
            }
        }

        // Predict v^*
        let v_j_start = if bcs.periodic_y() { 0 } else { 1 };
        for k in 0..nz {
            for j in v_j_start..ny {
                for i in 0..nx {
                    let vi = self.grid.v_idx(i, j, k);
                    let r_now = self.rhs.v[vi];
                    let r_eff = if use_ab2 {
                        1.5 * r_now - 0.5 * self.rhs_prev.v[vi]
                    } else {
                        r_now
                    };
                    let jl = if j == 0 { ny - 1 } else { j - 1 };
                    let dp_dy = (self.pressure.data[self.grid.c_idx(i, j, k)]
                        - self.pressure.data[self.grid.c_idx(i, jl, k)])
                        / dy;
                    self.vel.v[vi] += dt * (r_eff - dp_dy);
                }
            }
        }

        // Predict w^* (active when nz > 1)
        if nz > 1 {
            let w_k_start = if bcs.periodic_z() { 0 } else { 1 };
            for k in w_k_start..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let wi = self.grid.w_idx(i, j, k);
                        let r_now = self.rhs.w[wi];
                        let r_eff = if use_ab2 {
                            1.5 * r_now - 0.5 * self.rhs_prev.w[wi]
                        } else {
                            r_now
                        };
                        let kl = if k == 0 { nz - 1 } else { k - 1 };
                        let dp_dz = (self.pressure.data[self.grid.c_idx(i, j, k)]
                            - self.pressure.data[self.grid.c_idx(i, j, kl)])
                            / dz;
                        self.vel.w[wi] += dt * (r_eff - dp_dz);
                    }
                }
            }
        }

        // Save RHS for AB2 next step
        self.rhs_prev.copy_from(&self.rhs);

        // 4. Direct-Forcing Momentum IBM on intermediate velocity u^*
        let ibm_force = if let Some(mask) = &self.ibm {
            mask.apply_momentum_forcing(&self.grid, &mut self.vel, dt, self.config.rho)
        } else {
            [0.0, 0.0, 0.0]
        };

        // Re-apply normal velocity BCs before divergence computation
        bcs.apply_normal_velocity(&self.grid, &mut self.vel);

        // 5. Solve pressure-correction Poisson equation: L dp = -(1/dt) div(u^*)
        let inv_dt = 1.0 / dt;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = self.grid.c_idx(i, j, k);
                    self.div_rhs[c] = -inv_dt * self.vel.cell_divergence(&self.grid, i, j, k);
                }
            }
        }
        self.dp.fill(0.0);
        let p_stats = self.pressure_solver.solve(&self.div_rhs, &mut self.dp);

        // 6. Project velocity u^{n+1} = u^* - dt * grad(dp) and update p^{n+1} = p^n + dp
        for (p, &d) in self.pressure.data.iter_mut().zip(self.dp.iter()) {
            *p += d;
        }
        for k in 0..nz {
            for j in 0..ny {
                for i in u_i_start..nx {
                    let il = if i == 0 { nx - 1 } else { i - 1 };
                    let dp_dx = (self.dp[self.grid.c_idx(i, j, k)]
                        - self.dp[self.grid.c_idx(il, j, k)])
                        / dx;
                    self.vel.u[self.grid.u_idx(i, j, k)] -= dt * dp_dx;
                }
                if bcs.x_max == VelocityBc::Outflow {
                    // Dirichlet dp = 0 on outflow face at distance dx/2 from cell nx - 1
                    let dp_last = self.dp[self.grid.c_idx(nx - 1, j, k)];
                    self.vel.u[self.grid.u_idx(nx, j, k)] += dt * 2.0 * dp_last / dx;
                }
            }
        }
        for k in 0..nz {
            for j in v_j_start..ny {
                for i in 0..nx {
                    let jl = if j == 0 { ny - 1 } else { j - 1 };
                    let dp_dy = (self.dp[self.grid.c_idx(i, j, k)]
                        - self.dp[self.grid.c_idx(i, jl, k)])
                        / dy;
                    self.vel.v[self.grid.v_idx(i, j, k)] -= dt * dp_dy;
                }
            }
        }
        if nz > 1 {
            let w_k_start = if bcs.periodic_z() { 0 } else { 1 };
            for k in w_k_start..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let kl = if k == 0 { nz - 1 } else { k - 1 };
                        let dp_dz = (self.dp[self.grid.c_idx(i, j, k)]
                            - self.dp[self.grid.c_idx(i, j, kl)])
                            / dz;
                        self.vel.w[self.grid.w_idx(i, j, k)] -= dt * dp_dz;
                    }
                }
            }
        }
        bcs.apply_normal_velocity(&self.grid, &mut self.vel);

        let max_divergence = self.vel.max_divergence(&self.grid);

        // 7. Advance passive-scalar thermal equation with direct-forcing thermal IBM
        let thermal_stats = if let (Some(tcfg), Some(temp_field)) =
            (&self.config.thermal, &mut self.temp)
        {
            Some(step_thermal(
                &self.grid,
                &self.vel,
                self.config.nu,
                &self.nu_t.data,
                tcfg,
                self.ibm.as_ref(),
                dt,
                &mut temp_field.data,
                &mut self.thermal_rhs,
            ))
        } else {
            None
        };

        self.step_count += 1;
        self.time += dt;

        StepStats {
            step: self.step_count,
            time: self.time,
            dt,
            pressure: p_stats,
            max_divergence,
            ibm_force,
            max_nu_t,
            thermal: thermal_stats,
        }
    }
}

/// Compute staggered MAC momentum RHS `R = -div(u u) + div(nu_eff (grad u + grad u^T)) + f_body`.
fn compute_momentum_rhs(
    grid: &MacGrid,
    vel: &VelocityField,
    nu_t: &[f64],
    nu: f64,
    body_force: [f64; 3],
    bcs: &DomainVelocityBcs,
    rhs: &mut VelocityField,
) {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let dx = grid.dx;
    let dy = grid.dy;
    let dz = grid.dz;
    let parallel = grid.num_cells() >= PARALLEL_CELL_THRESHOLD && nz > 1;

    // -------------------------------------------------------------------------
    // u-momentum RHS
    // -------------------------------------------------------------------------
    let u_slab = (nx + 1) * ny;
    let u_i_start = if bcs.periodic_x() { 0 } else { 1 };
    let u_k_work = |k: usize, rhs_u_k: &mut [f64]| {
        rhs_u_k.fill(0.0);
        for j in 0..ny {
            for i in u_i_start..nx {
                let il = if i == 0 { nx - 1 } else { i - 1 };
                let ir = i;

                let nu_l = nu + nu_t[grid.c_idx(il, j, k)];
                let nu_r = nu + nu_t[grid.c_idx(ir, j, k)];

                // X-flux: -d(uu)/dx + d(tau_xx)/dx
                let u_c = vel.u[grid.u_idx(i, j, k)];
                let u_l_face = vel.u[grid.u_idx(il, j, k)];
                let u_r_face = vel.u[grid.u_idx(ir + 1, j, k)];
                let u_cell_r = 0.5 * (u_c + u_r_face);
                let u_cell_l = 0.5 * (u_l_face + u_c);
                let adv_x = (u_cell_r * u_cell_r - u_cell_l * u_cell_l) / dx;

                let tau_xx_r = 2.0 * nu_r * (u_r_face - u_c) / dx;
                let tau_xx_l = 2.0 * nu_l * (u_c - u_l_face) / dx;
                let diff_x = (tau_xx_r - tau_xx_l) / dx;

                // Y-flux: -d(uv)/dy + d(tau_xy)/dy
                let v_n = 0.5 * (vel.v[grid.v_idx(il, j + 1, k)] + vel.v[grid.v_idx(ir, j + 1, k)]);
                let (u_n, tau_xy_n) = if j + 1 < ny || bcs.periodic_y() {
                    let jp = (j + 1) % ny;
                    let u_jp = vel.u[grid.u_idx(i, jp, k)];
                    let nu_e = 0.25
                        * (nu_l
                            + nu_r
                            + (nu + nu_t[grid.c_idx(il, jp, k)])
                            + (nu + nu_t[grid.c_idx(ir, jp, k)]));
                    let dudy = (u_jp - u_c) / dy;
                    let dvdx =
                        (vel.v[grid.v_idx(ir, j + 1, k)] - vel.v[grid.v_idx(il, j + 1, k)]) / dx;
                    (0.5 * (u_c + u_jp), nu_e * (dudy + dvdx))
                } else {
                    let u_g = DomainVelocityBcs::tangential_ghost(bcs.y_max, 0, u_c);
                    let u_face = 0.5 * (u_c + u_g);
                    let tau = match bcs.y_max {
                        VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                        VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                            let nu_e = 0.5 * (nu_l + nu_r);
                            let dudy = (uw[0] - u_c) / (0.5 * dy);
                            let dvdx =
                                (vel.v[grid.v_idx(ir, ny, k)] - vel.v[grid.v_idx(il, ny, k)]) / dx;
                            nu_e * (dudy + dvdx)
                        }
                        VelocityBc::Periodic => unreachable!(),
                    };
                    (u_face, tau)
                };

                let v_s = 0.5 * (vel.v[grid.v_idx(il, j, k)] + vel.v[grid.v_idx(ir, j, k)]);
                let (u_s, tau_xy_s) = if j > 0 || bcs.periodic_y() {
                    let jm = if j == 0 { ny - 1 } else { j - 1 };
                    let u_jm = vel.u[grid.u_idx(i, jm, k)];
                    let nu_e = 0.25
                        * (nu_l
                            + nu_r
                            + (nu + nu_t[grid.c_idx(il, jm, k)])
                            + (nu + nu_t[grid.c_idx(ir, jm, k)]));
                    let dudy = (u_c - u_jm) / dy;
                    let dvdx = (vel.v[grid.v_idx(ir, j, k)] - vel.v[grid.v_idx(il, j, k)]) / dx;
                    (0.5 * (u_jm + u_c), nu_e * (dudy + dvdx))
                } else {
                    let u_g = DomainVelocityBcs::tangential_ghost(bcs.y_min, 0, u_c);
                    let u_face = 0.5 * (u_g + u_c);
                    let tau = match bcs.y_min {
                        VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                        VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                            let nu_e = 0.5 * (nu_l + nu_r);
                            let dudy = (u_c - uw[0]) / (0.5 * dy);
                            let dvdx =
                                (vel.v[grid.v_idx(ir, 0, k)] - vel.v[grid.v_idx(il, 0, k)]) / dx;
                            nu_e * (dudy + dvdx)
                        }
                        VelocityBc::Periodic => unreachable!(),
                    };
                    (u_face, tau)
                };

                let adv_y = (u_n * v_n - u_s * v_s) / dy;
                let diff_y = (tau_xy_n - tau_xy_s) / dy;

                // Z-flux (active only when nz > 1)
                let (adv_z, diff_z) = if nz > 1 {
                    let w_t =
                        0.5 * (vel.w[grid.w_idx(il, j, k + 1)] + vel.w[grid.w_idx(ir, j, k + 1)]);
                    let (u_t, tau_xz_t) = if k + 1 < nz || bcs.periodic_z() {
                        let kp = (k + 1) % nz;
                        let u_kp = vel.u[grid.u_idx(i, j, kp)];
                        let nu_e = 0.25
                            * (nu_l
                                + nu_r
                                + (nu + nu_t[grid.c_idx(il, j, kp)])
                                + (nu + nu_t[grid.c_idx(ir, j, kp)]));
                        let dudz = (u_kp - u_c) / dz;
                        let dwdx =
                            (vel.w[grid.w_idx(ir, j, k + 1)] - vel.w[grid.w_idx(il, j, k + 1)])
                                / dx;
                        (0.5 * (u_c + u_kp), nu_e * (dudz + dwdx))
                    } else {
                        let u_g = DomainVelocityBcs::tangential_ghost(bcs.z_max, 0, u_c);
                        let u_face = 0.5 * (u_c + u_g);
                        let tau = match bcs.z_max {
                            VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                            VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                                let nu_e = 0.5 * (nu_l + nu_r);
                                let dudz = (uw[0] - u_c) / (0.5 * dz);
                                let dwdx = (vel.w[grid.w_idx(ir, j, nz)]
                                    - vel.w[grid.w_idx(il, j, nz)])
                                    / dx;
                                nu_e * (dudz + dwdx)
                            }
                            VelocityBc::Periodic => unreachable!(),
                        };
                        (u_face, tau)
                    };

                    let w_b = 0.5 * (vel.w[grid.w_idx(il, j, k)] + vel.w[grid.w_idx(ir, j, k)]);
                    let (u_b, tau_xz_b) = if k > 0 || bcs.periodic_z() {
                        let km = if k == 0 { nz - 1 } else { k - 1 };
                        let u_km = vel.u[grid.u_idx(i, j, km)];
                        let nu_e = 0.25
                            * (nu_l
                                + nu_r
                                + (nu + nu_t[grid.c_idx(il, j, km)])
                                + (nu + nu_t[grid.c_idx(ir, j, km)]));
                        let dudz = (u_c - u_km) / dz;
                        let dwdx =
                            (vel.w[grid.w_idx(ir, j, k)] - vel.w[grid.w_idx(il, j, k)]) / dx;
                        (0.5 * (u_km + u_c), nu_e * (dudz + dwdx))
                    } else {
                        let u_g = DomainVelocityBcs::tangential_ghost(bcs.z_min, 0, u_c);
                        let u_face = 0.5 * (u_g + u_c);
                        let tau = match bcs.z_min {
                            VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                            VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                                let nu_e = 0.5 * (nu_l + nu_r);
                                let dudz = (u_c - uw[0]) / (0.5 * dz);
                                let dwdx =
                                    (vel.w[grid.w_idx(ir, j, 0)] - vel.w[grid.w_idx(il, j, 0)])
                                        / dx;
                                nu_e * (dudz + dwdx)
                            }
                            VelocityBc::Periodic => unreachable!(),
                        };
                        (u_face, tau)
                    };

                    ((u_t * w_t - u_b * w_b) / dz, (tau_xz_t - tau_xz_b) / dz)
                } else {
                    (0.0, 0.0)
                };

                rhs_u_k[j * (nx + 1) + i] =
                    -(adv_x + adv_y + adv_z) + (diff_x + diff_y + diff_z) + body_force[0];
            }
        }
    };

    if parallel {
        rhs.u
            .par_chunks_mut(u_slab)
            .enumerate()
            .for_each(|(k, slice)| u_k_work(k, slice));
    } else {
        for (k, slice) in rhs.u.chunks_mut(u_slab).enumerate() {
            u_k_work(k, slice);
        }
    }

    // -------------------------------------------------------------------------
    // v-momentum RHS
    // -------------------------------------------------------------------------
    let v_slab = nx * (ny + 1);
    let v_j_start = if bcs.periodic_y() { 0 } else { 1 };
    let v_k_work = |k: usize, rhs_v_k: &mut [f64]| {
        rhs_v_k.fill(0.0);
        for j in v_j_start..ny {
            let jl = if j == 0 { ny - 1 } else { j - 1 };
            let jr = j;
            for i in 0..nx {
                let nu_s = nu + nu_t[grid.c_idx(i, jl, k)];
                let nu_n = nu + nu_t[grid.c_idx(i, jr, k)];

                // Y-flux: -d(vv)/dy + d(tau_yy)/dy
                let v_c = vel.v[grid.v_idx(i, j, k)];
                let v_s_face = vel.v[grid.v_idx(i, jl, k)];
                let v_n_face = vel.v[grid.v_idx(i, jr + 1, k)];
                let v_cell_n = 0.5 * (v_c + v_n_face);
                let v_cell_s = 0.5 * (v_s_face + v_c);
                let adv_y = (v_cell_n * v_cell_n - v_cell_s * v_cell_s) / dy;

                let tau_yy_n = 2.0 * nu_n * (v_n_face - v_c) / dy;
                let tau_yy_s = 2.0 * nu_s * (v_c - v_s_face) / dy;
                let diff_y = (tau_yy_n - tau_yy_s) / dy;

                // X-flux: -d(uv)/dx + d(tau_yx)/dx
                let u_e = 0.5 * (vel.u[grid.u_idx(i + 1, jl, k)] + vel.u[grid.u_idx(i + 1, jr, k)]);
                let (v_e, tau_yx_e) = if i + 1 < nx || bcs.periodic_x() {
                    let ip = (i + 1) % nx;
                    let v_ip = vel.v[grid.v_idx(ip, j, k)];
                    let nu_e = 0.25
                        * (nu_s
                            + nu_n
                            + (nu + nu_t[grid.c_idx(ip, jl, k)])
                            + (nu + nu_t[grid.c_idx(ip, jr, k)]));
                    let dvdx = (v_ip - v_c) / dx;
                    let dudy =
                        (vel.u[grid.u_idx(i + 1, jr, k)] - vel.u[grid.u_idx(i + 1, jl, k)]) / dy;
                    (0.5 * (v_c + v_ip), nu_e * (dvdx + dudy))
                } else {
                    let v_g = DomainVelocityBcs::tangential_ghost(bcs.x_max, 1, v_c);
                    let v_face = 0.5 * (v_c + v_g);
                    let tau = match bcs.x_max {
                        VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                        VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                            let nu_e = 0.5 * (nu_s + nu_n);
                            let dvdx = (uw[1] - v_c) / (0.5 * dx);
                            let dudy =
                                (vel.u[grid.u_idx(nx, jr, k)] - vel.u[grid.u_idx(nx, jl, k)]) / dy;
                            nu_e * (dvdx + dudy)
                        }
                        VelocityBc::Periodic => unreachable!(),
                    };
                    (v_face, tau)
                };

                let u_w = 0.5 * (vel.u[grid.u_idx(i, jl, k)] + vel.u[grid.u_idx(i, jr, k)]);
                let (v_w, tau_yx_w) = if i > 0 || bcs.periodic_x() {
                    let im = if i == 0 { nx - 1 } else { i - 1 };
                    let v_im = vel.v[grid.v_idx(im, j, k)];
                    let nu_e = 0.25
                        * (nu_s
                            + nu_n
                            + (nu + nu_t[grid.c_idx(im, jl, k)])
                            + (nu + nu_t[grid.c_idx(im, jr, k)]));
                    let dvdx = (v_c - v_im) / dx;
                    let dudy = (vel.u[grid.u_idx(i, jr, k)] - vel.u[grid.u_idx(i, jl, k)]) / dy;
                    (0.5 * (v_im + v_c), nu_e * (dvdx + dudy))
                } else {
                    let v_g = DomainVelocityBcs::tangential_ghost(bcs.x_min, 1, v_c);
                    let v_face = 0.5 * (v_g + v_c);
                    let tau = match bcs.x_min {
                        VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                        VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                            let nu_e = 0.5 * (nu_s + nu_n);
                            let dvdx = (v_c - uw[1]) / (0.5 * dx);
                            let dudy =
                                (vel.u[grid.u_idx(0, jr, k)] - vel.u[grid.u_idx(0, jl, k)]) / dy;
                            nu_e * (dvdx + dudy)
                        }
                        VelocityBc::Periodic => unreachable!(),
                    };
                    (v_face, tau)
                };

                let adv_x = (u_e * v_e - u_w * v_w) / dx;
                let diff_x = (tau_yx_e - tau_yx_w) / dx;

                // Z-flux (active only when nz > 1)
                let (adv_z, diff_z) = if nz > 1 {
                    let w_t =
                        0.5 * (vel.w[grid.w_idx(i, jl, k + 1)] + vel.w[grid.w_idx(i, jr, k + 1)]);
                    let (v_t, tau_yz_t) = if k + 1 < nz || bcs.periodic_z() {
                        let kp = (k + 1) % nz;
                        let v_kp = vel.v[grid.v_idx(i, j, kp)];
                        let nu_e = 0.25
                            * (nu_s
                                + nu_n
                                + (nu + nu_t[grid.c_idx(i, jl, kp)])
                                + (nu + nu_t[grid.c_idx(i, jr, kp)]));
                        let dvdz = (v_kp - v_c) / dz;
                        let dwdy =
                            (vel.w[grid.w_idx(i, jr, k + 1)] - vel.w[grid.w_idx(i, jl, k + 1)])
                                / dy;
                        (0.5 * (v_c + v_kp), nu_e * (dvdz + dwdy))
                    } else {
                        let v_g = DomainVelocityBcs::tangential_ghost(bcs.z_max, 1, v_c);
                        let v_face = 0.5 * (v_c + v_g);
                        let tau = match bcs.z_max {
                            VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                            VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                                let nu_e = 0.5 * (nu_s + nu_n);
                                let dvdz = (uw[1] - v_c) / (0.5 * dz);
                                let dwdy = (vel.w[grid.w_idx(i, jr, nz)]
                                    - vel.w[grid.w_idx(i, jl, nz)])
                                    / dy;
                                nu_e * (dvdz + dwdy)
                            }
                            VelocityBc::Periodic => unreachable!(),
                        };
                        (v_face, tau)
                    };

                    let w_b = 0.5 * (vel.w[grid.w_idx(i, jl, k)] + vel.w[grid.w_idx(i, jr, k)]);
                    let (v_b, tau_yz_b) = if k > 0 || bcs.periodic_z() {
                        let km = if k == 0 { nz - 1 } else { k - 1 };
                        let v_km = vel.v[grid.v_idx(i, j, km)];
                        let nu_e = 0.25
                            * (nu_s
                                + nu_n
                                + (nu + nu_t[grid.c_idx(i, jl, km)])
                                + (nu + nu_t[grid.c_idx(i, jr, km)]));
                        let dvdz = (v_c - v_km) / dz;
                        let dwdy =
                            (vel.w[grid.w_idx(i, jr, k)] - vel.w[grid.w_idx(i, jl, k)]) / dy;
                        (0.5 * (v_km + v_c), nu_e * (dvdz + dwdy))
                    } else {
                        let v_g = DomainVelocityBcs::tangential_ghost(bcs.z_min, 1, v_c);
                        let v_face = 0.5 * (v_g + v_c);
                        let tau = match bcs.z_min {
                            VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                            VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                                let nu_e = 0.5 * (nu_s + nu_n);
                                let dvdz = (v_c - uw[1]) / (0.5 * dz);
                                let dwdy =
                                    (vel.w[grid.w_idx(i, jr, 0)] - vel.w[grid.w_idx(i, jl, 0)])
                                        / dy;
                                nu_e * (dvdz + dwdy)
                            }
                            VelocityBc::Periodic => unreachable!(),
                        };
                        (v_face, tau)
                    };

                    ((v_t * w_t - v_b * w_b) / dz, (tau_yz_t - tau_yz_b) / dz)
                } else {
                    (0.0, 0.0)
                };

                rhs_v_k[j * nx + i] =
                    -(adv_x + adv_y + adv_z) + (diff_x + diff_y + diff_z) + body_force[1];
            }
        }
    };

    if parallel {
        rhs.v
            .par_chunks_mut(v_slab)
            .enumerate()
            .for_each(|(k, slice)| v_k_work(k, slice));
    } else {
        for (k, slice) in rhs.v.chunks_mut(v_slab).enumerate() {
            v_k_work(k, slice);
        }
    }

    // -------------------------------------------------------------------------
    // w-momentum RHS (active only when nz > 1)
    // -------------------------------------------------------------------------
    if nz <= 1 {
        rhs.w.fill(0.0);
        return;
    }

    let w_slab = nx * ny;
    let w_k_start = if bcs.periodic_z() { 0 } else { 1 };
    let w_k_work = |k: usize, rhs_w_k: &mut [f64]| {
        rhs_w_k.fill(0.0);
        if k < w_k_start || k >= nz {
            return;
        }
        let kl = if k == 0 { nz - 1 } else { k - 1 };
        let kr = k;
        for j in 0..ny {
            for i in 0..nx {
                let nu_b = nu + nu_t[grid.c_idx(i, j, kl)];
                let nu_t_c = nu + nu_t[grid.c_idx(i, j, kr)];

                // Z-flux: -d(ww)/dz + d(tau_zz)/dz
                let w_c = vel.w[grid.w_idx(i, j, k)];
                let w_b_face = vel.w[grid.w_idx(i, j, kl)];
                let w_t_face = vel.w[grid.w_idx(i, j, kr + 1)];
                let w_cell_t = 0.5 * (w_c + w_t_face);
                let w_cell_b = 0.5 * (w_b_face + w_c);
                let adv_z = (w_cell_t * w_cell_t - w_cell_b * w_cell_b) / dz;

                let tau_zz_t = 2.0 * nu_t_c * (w_t_face - w_c) / dz;
                let tau_zz_b = 2.0 * nu_b * (w_c - w_b_face) / dz;
                let diff_z = (tau_zz_t - tau_zz_b) / dz;

                // X-flux: -d(uw)/dx + d(tau_zx)/dx
                let u_e = 0.5 * (vel.u[grid.u_idx(i + 1, j, kl)] + vel.u[grid.u_idx(i + 1, j, kr)]);
                let (w_e, tau_zx_e) = if i + 1 < nx || bcs.periodic_x() {
                    let ip = (i + 1) % nx;
                    let w_ip = vel.w[grid.w_idx(ip, j, k)];
                    let nu_e = 0.25
                        * (nu_b
                            + nu_t_c
                            + (nu + nu_t[grid.c_idx(ip, j, kl)])
                            + (nu + nu_t[grid.c_idx(ip, j, kr)]));
                    let dwdx = (w_ip - w_c) / dx;
                    let dudz =
                        (vel.u[grid.u_idx(i + 1, j, kr)] - vel.u[grid.u_idx(i + 1, j, kl)]) / dz;
                    (0.5 * (w_c + w_ip), nu_e * (dwdx + dudz))
                } else {
                    let w_g = DomainVelocityBcs::tangential_ghost(bcs.x_max, 2, w_c);
                    let w_face = 0.5 * (w_c + w_g);
                    let tau = match bcs.x_max {
                        VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                        VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                            let nu_e = 0.5 * (nu_b + nu_t_c);
                            let dwdx = (uw[2] - w_c) / (0.5 * dx);
                            let dudz =
                                (vel.u[grid.u_idx(nx, j, kr)] - vel.u[grid.u_idx(nx, j, kl)]) / dz;
                            nu_e * (dwdx + dudz)
                        }
                        VelocityBc::Periodic => unreachable!(),
                    };
                    (w_face, tau)
                };

                let u_w = 0.5 * (vel.u[grid.u_idx(i, j, kl)] + vel.u[grid.u_idx(i, j, kr)]);
                let (w_w, tau_zx_w) = if i > 0 || bcs.periodic_x() {
                    let im = if i == 0 { nx - 1 } else { i - 1 };
                    let w_im = vel.w[grid.w_idx(im, j, k)];
                    let nu_e = 0.25
                        * (nu_b
                            + nu_t_c
                            + (nu + nu_t[grid.c_idx(im, j, kl)])
                            + (nu + nu_t[grid.c_idx(im, j, kr)]));
                    let dwdx = (w_c - w_im) / dx;
                    let dudz = (vel.u[grid.u_idx(i, j, kr)] - vel.u[grid.u_idx(i, j, kl)]) / dz;
                    (0.5 * (w_im + w_c), nu_e * (dwdx + dudz))
                } else {
                    let w_g = DomainVelocityBcs::tangential_ghost(bcs.x_min, 2, w_c);
                    let w_face = 0.5 * (w_g + w_c);
                    let tau = match bcs.x_min {
                        VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                        VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                            let nu_e = 0.5 * (nu_b + nu_t_c);
                            let dwdx = (w_c - uw[2]) / (0.5 * dx);
                            let dudz =
                                (vel.u[grid.u_idx(0, j, kr)] - vel.u[grid.u_idx(0, j, kl)]) / dz;
                            nu_e * (dwdx + dudz)
                        }
                        VelocityBc::Periodic => unreachable!(),
                    };
                    (w_face, tau)
                };

                let adv_x = (u_e * w_e - u_w * w_w) / dx;
                let diff_x = (tau_zx_e - tau_zx_w) / dx;

                // Y-flux: -d(vw)/dy + d(tau_zy)/dy
                let v_n = 0.5 * (vel.v[grid.v_idx(i, j + 1, kl)] + vel.v[grid.v_idx(i, j + 1, kr)]);
                let (w_n, tau_zy_n) = if j + 1 < ny || bcs.periodic_y() {
                    let jp = (j + 1) % ny;
                    let w_jp = vel.w[grid.w_idx(i, jp, k)];
                    let nu_e = 0.25
                        * (nu_b
                            + nu_t_c
                            + (nu + nu_t[grid.c_idx(i, jp, kl)])
                            + (nu + nu_t[grid.c_idx(i, jp, kr)]));
                    let dwdy = (w_jp - w_c) / dy;
                    let dvdz =
                        (vel.v[grid.v_idx(i, j + 1, kr)] - vel.v[grid.v_idx(i, j + 1, kl)]) / dz;
                    (0.5 * (w_c + w_jp), nu_e * (dwdy + dvdz))
                } else {
                    let w_g = DomainVelocityBcs::tangential_ghost(bcs.y_max, 2, w_c);
                    let w_face = 0.5 * (w_c + w_g);
                    let tau = match bcs.y_max {
                        VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                        VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                            let nu_e = 0.5 * (nu_b + nu_t_c);
                            let dwdy = (uw[2] - w_c) / (0.5 * dy);
                            let dvdz =
                                (vel.v[grid.v_idx(i, ny, kr)] - vel.v[grid.v_idx(i, ny, kl)]) / dz;
                            nu_e * (dwdy + dvdz)
                        }
                        VelocityBc::Periodic => unreachable!(),
                    };
                    (w_face, tau)
                };

                let v_s = 0.5 * (vel.v[grid.v_idx(i, j, kl)] + vel.v[grid.v_idx(i, j, kr)]);
                let (w_s, tau_zy_s) = if j > 0 || bcs.periodic_y() {
                    let jm = if j == 0 { ny - 1 } else { j - 1 };
                    let w_jm = vel.w[grid.w_idx(i, jm, k)];
                    let nu_e = 0.25
                        * (nu_b
                            + nu_t_c
                            + (nu + nu_t[grid.c_idx(i, jm, kl)])
                            + (nu + nu_t[grid.c_idx(i, jm, kr)]));
                    let dwdy = (w_c - w_jm) / dy;
                    let dvdz = (vel.v[grid.v_idx(i, j, kr)] - vel.v[grid.v_idx(i, j, kl)]) / dz;
                    (0.5 * (w_jm + w_c), nu_e * (dwdy + dvdz))
                } else {
                    let w_g = DomainVelocityBcs::tangential_ghost(bcs.y_min, 2, w_c);
                    let w_face = 0.5 * (w_g + w_c);
                    let tau = match bcs.y_min {
                        VelocityBc::FreeSlip | VelocityBc::Outflow => 0.0,
                        VelocityBc::NoSlip { u: uw } | VelocityBc::Inflow { u: uw } => {
                            let nu_e = 0.5 * (nu_b + nu_t_c);
                            let dwdy = (w_c - uw[2]) / (0.5 * dy);
                            let dvdz =
                                (vel.v[grid.v_idx(i, 0, kr)] - vel.v[grid.v_idx(i, 0, kl)]) / dz;
                            nu_e * (dwdy + dvdz)
                        }
                        VelocityBc::Periodic => unreachable!(),
                    };
                    (w_face, tau)
                };

                let adv_y = (v_n * w_n - v_s * w_s) / dy;
                let diff_y = (tau_zy_n - tau_zy_s) / dy;

                rhs_w_k[j * nx + i] =
                    -(adv_x + adv_y + adv_z) + (diff_x + diff_y + diff_z) + body_force[2];
            }
        }
    };

    if parallel {
        rhs.w
            .par_chunks_mut(w_slab)
            .enumerate()
            .for_each(|(k, slice)| w_k_work(k, slice));
    } else {
        for (k, slice) in rhs.w.chunks_mut(w_slab).enumerate() {
            w_k_work(k, slice);
        }
    }
}
