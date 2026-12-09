//! Conservative finite-volume thermal advection-diffusion with direct-forcing
//! thermal IBM and exact discrete thermal energy balance diagnostics.
//!
//! Governing equation:
//! `dT/dt + div(u * T) = div(alpha_eff * grad(T)) + q_ibm`
//! where `alpha_eff = nu / Pr + nu_t / Pr_t`.
//!
//! Because every interior face flux is added to one cell and subtracted from its
//! neighbor with identical arithmetic, the discrete volume-integrated energy
//! balance over the domain:
//! `(E^{n+1} - E^n) / dt - (Q_boundary + Q_ibm)`
//! vanishes to floating-point round-off (`< 1e-13`) at every step.

use crate::bc::{DomainThermalBcs, ThermalBc};
use crate::grid::{MacGrid, VelocityField};
use crate::ibm::IbmMask;
use serde::{Deserialize, Serialize};

/// Configuration for the passive-scalar thermal equation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ThermalConfig {
    /// Laminar Prandtl number `Pr = nu / alpha` (e.g. `0.71` for air).
    pub prandtl: f64,
    /// Turbulent Prandtl number `Pr_t` used when LES eddy viscosity `nu_t > 0` (default `0.85`).
    pub prandtl_turb: f64,
    /// Thermal boundary conditions on the six domain faces.
    pub bcs: DomainThermalBcs,
}

impl Default for ThermalConfig {
    fn default() -> Self {
        Self {
            prandtl: 0.71,
            prandtl_turb: 0.85,
            bcs: DomainThermalBcs::all_adiabatic(),
        }
    }
}

/// Per-step thermal conservation and heat-transfer diagnostics.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct ThermalStepStats {
    /// Domain thermal energy integral `E^n = sum_c T^n_c * V_c` before the step.
    pub energy_before: f64,
    /// Domain thermal energy integral `E^{n+1} = sum_c T^{n+1}_c * V_c` after the step.
    pub energy_after: f64,
    /// Net thermal flux entering through all six domain boundaries `Q_boundary`.
    pub boundary_flux: f64,
    /// Total thermal power injected by the immersed boundary `Q_ibm`.
    pub ibm_heat_source: f64,
    /// Discrete conservation residual `|(E^{n+1} - E^n)/dt - (Q_boundary + Q_ibm)|`.
    pub conservation_error: f64,
}

/// Kahan compensated summation helper to avoid O(sqrt(N) * eps) cancellation
/// when checking discrete energy conservation over large 3-D grids.
#[inline]
fn kahan_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let y = val - *comp;
    let t = *sum + y;
    *comp = (t - *sum) - y;
    *sum = t;
}

/// Advance the cell-centered temperature field `temp` by one explicit conservative
/// finite-volume step `dt`, applying direct-forcing thermal IBM if `ibm` is `Some`.
///
/// Uses `rhs_buf` (length `grid.num_cells()`) as scratch space to avoid per-step allocation.
#[allow(clippy::too_many_arguments)]
pub fn step_thermal(
    grid: &MacGrid,
    vel: &VelocityField,
    nu: f64,
    nu_t: &[f64],
    cfg: &ThermalConfig,
    ibm: Option<&IbmMask>,
    dt: f64,
    temp: &mut [f64],
    rhs_buf: &mut [f64],
) -> ThermalStepStats {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let dx = grid.dx;
    let dy = grid.dy;
    let dz = grid.dz;
    let vol = grid.cell_volume();
    let alpha_lam = nu / cfg.prandtl;
    let inv_prt = 1.0 / cfg.prandtl_turb;

    let mut e_before_sum = 0.0;
    let mut e_before_c = 0.0;
    for &t in temp.iter() {
        kahan_add(&mut e_before_sum, &mut e_before_c, t);
    }
    let energy_before = e_before_sum * vol;
    rhs_buf.fill(0.0);

    let mut q_bdy = 0.0;
    let mut q_bdy_c = 0.0;

    // -------------------------------------------------------------------------
    // X-face fluxes (area = dy * dz)
    // -------------------------------------------------------------------------
    let area_x = dy * dz;
    for k in 0..nz {
        for j in 0..ny {
            // Interior x-faces i = 1..nx
            for i in 1..nx {
                let cl = grid.c_idx(i - 1, j, k);
                let cr = grid.c_idx(i, j, k);
                let uf = vel.u[grid.u_idx(i, j, k)];
                let tf = 0.5 * (temp[cl] + temp[cr]);
                let alpha_f = alpha_lam + 0.5 * (nu_t[cl] + nu_t[cr]) * inv_prt;
                // Total flux from left to right (+x)
                let flux = (uf * tf - alpha_f * (temp[cr] - temp[cl]) / dx) * area_x;
                rhs_buf[cl] -= flux;
                rhs_buf[cr] += flux;
            }

            // Boundary x-faces: i = 0 (XMin) and i = nx (XMax)
            if cfg.bcs.x_min == ThermalBc::Periodic {
                let cl = grid.c_idx(nx - 1, j, k);
                let cr = grid.c_idx(0, j, k);
                let uf = vel.u[grid.u_idx(0, j, k)];
                let tf = 0.5 * (temp[cl] + temp[cr]);
                let alpha_f = alpha_lam + 0.5 * (nu_t[cl] + nu_t[cr]) * inv_prt;
                let flux = (uf * tf - alpha_f * (temp[cr] - temp[cl]) / dx) * area_x;
                rhs_buf[cl] -= flux;
                rhs_buf[cr] += flux;
            } else {
                // XMin (inward normal is +x, so +flux enters cell 0)
                let c0 = grid.c_idx(0, j, k);
                let u0 = vel.u[grid.u_idx(0, j, k)];
                let alpha0 = alpha_lam + nu_t[c0] * inv_prt;
                let flux_in = match cfg.bcs.x_min {
                    ThermalBc::Dirichlet(tb) => {
                        (u0 * tb - alpha0 * (temp[c0] - tb) / (0.5 * dx)) * area_x
                    }
                    ThermalBc::Adiabatic | ThermalBc::Outflow => (u0 * temp[c0]) * area_x,
                    ThermalBc::Periodic => unreachable!(),
                };
                rhs_buf[c0] += flux_in;
                kahan_add(&mut q_bdy, &mut q_bdy_c, flux_in);

                // XMax (outward normal is +x, so -flux_out enters cell nx-1)
                let cn = grid.c_idx(nx - 1, j, k);
                let un = vel.u[grid.u_idx(nx, j, k)];
                let alphan = alpha_lam + nu_t[cn] * inv_prt;
                let flux_out = match cfg.bcs.x_max {
                    ThermalBc::Dirichlet(tb) => {
                        (un * tb - alphan * (tb - temp[cn]) / (0.5 * dx)) * area_x
                    }
                    ThermalBc::Adiabatic | ThermalBc::Outflow => (un * temp[cn]) * area_x,
                    ThermalBc::Periodic => unreachable!(),
                };
                rhs_buf[cn] -= flux_out;
                kahan_add(&mut q_bdy, &mut q_bdy_c, -flux_out);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Y-face fluxes (area = dx * dz)
    // -------------------------------------------------------------------------
    let area_y = dx * dz;
    for k in 0..nz {
        for i in 0..nx {
            for j in 1..ny {
                let cl = grid.c_idx(i, j - 1, k);
                let cr = grid.c_idx(i, j, k);
                let vf = vel.v[grid.v_idx(i, j, k)];
                let tf = 0.5 * (temp[cl] + temp[cr]);
                let alpha_f = alpha_lam + 0.5 * (nu_t[cl] + nu_t[cr]) * inv_prt;
                let flux = (vf * tf - alpha_f * (temp[cr] - temp[cl]) / dy) * area_y;
                rhs_buf[cl] -= flux;
                rhs_buf[cr] += flux;
            }

            if cfg.bcs.y_min == ThermalBc::Periodic {
                let cl = grid.c_idx(i, ny - 1, k);
                let cr = grid.c_idx(i, 0, k);
                let vf = vel.v[grid.v_idx(i, 0, k)];
                let tf = 0.5 * (temp[cl] + temp[cr]);
                let alpha_f = alpha_lam + 0.5 * (nu_t[cl] + nu_t[cr]) * inv_prt;
                let flux = (vf * tf - alpha_f * (temp[cr] - temp[cl]) / dy) * area_y;
                rhs_buf[cl] -= flux;
                rhs_buf[cr] += flux;
            } else {
                let c0 = grid.c_idx(i, 0, k);
                let v0 = vel.v[grid.v_idx(i, 0, k)];
                let alpha0 = alpha_lam + nu_t[c0] * inv_prt;
                let flux_in = match cfg.bcs.y_min {
                    ThermalBc::Dirichlet(tb) => {
                        (v0 * tb - alpha0 * (temp[c0] - tb) / (0.5 * dy)) * area_y
                    }
                    ThermalBc::Adiabatic | ThermalBc::Outflow => (v0 * temp[c0]) * area_y,
                    ThermalBc::Periodic => unreachable!(),
                };
                rhs_buf[c0] += flux_in;
                kahan_add(&mut q_bdy, &mut q_bdy_c, flux_in);

                let cn = grid.c_idx(i, ny - 1, k);
                let vn = vel.v[grid.v_idx(i, ny, k)];
                let alphan = alpha_lam + nu_t[cn] * inv_prt;
                let flux_out = match cfg.bcs.y_max {
                    ThermalBc::Dirichlet(tb) => {
                        (vn * tb - alphan * (tb - temp[cn]) / (0.5 * dy)) * area_y
                    }
                    ThermalBc::Adiabatic | ThermalBc::Outflow => (vn * temp[cn]) * area_y,
                    ThermalBc::Periodic => unreachable!(),
                };
                rhs_buf[cn] -= flux_out;
                kahan_add(&mut q_bdy, &mut q_bdy_c, -flux_out);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Z-face fluxes (active only when nz > 1, area = dx * dy)
    // -------------------------------------------------------------------------
    if nz > 1 {
        let area_z = dx * dy;
        for j in 0..ny {
            for i in 0..nx {
                for k in 1..nz {
                    let cl = grid.c_idx(i, j, k - 1);
                    let cr = grid.c_idx(i, j, k);
                    let wf = vel.w[grid.w_idx(i, j, k)];
                    let tf = 0.5 * (temp[cl] + temp[cr]);
                    let alpha_f = alpha_lam + 0.5 * (nu_t[cl] + nu_t[cr]) * inv_prt;
                    let flux = (wf * tf - alpha_f * (temp[cr] - temp[cl]) / dz) * area_z;
                    rhs_buf[cl] -= flux;
                    rhs_buf[cr] += flux;
                }

                if cfg.bcs.z_min == ThermalBc::Periodic {
                    let cl = grid.c_idx(i, j, nz - 1);
                    let cr = grid.c_idx(i, j, 0);
                    let wf = vel.w[grid.w_idx(i, j, 0)];
                    let tf = 0.5 * (temp[cl] + temp[cr]);
                    let alpha_f = alpha_lam + 0.5 * (nu_t[cl] + nu_t[cr]) * inv_prt;
                    let flux = (wf * tf - alpha_f * (temp[cr] - temp[cl]) / dz) * area_z;
                    rhs_buf[cl] -= flux;
                    rhs_buf[cr] += flux;
                } else {
                    let c0 = grid.c_idx(i, j, 0);
                    let w0 = vel.w[grid.w_idx(i, j, 0)];
                    let alpha0 = alpha_lam + nu_t[c0] * inv_prt;
                    let flux_in = match cfg.bcs.z_min {
                        ThermalBc::Dirichlet(tb) => {
                            (w0 * tb - alpha0 * (temp[c0] - tb) / (0.5 * dz)) * area_z
                        }
                        ThermalBc::Adiabatic | ThermalBc::Outflow => (w0 * temp[c0]) * area_z,
                        ThermalBc::Periodic => unreachable!(),
                    };
                    rhs_buf[c0] += flux_in;
                    q_bdy += flux_in;

                    let cn = grid.c_idx(i, j, nz - 1);
                    let wn = vel.w[grid.w_idx(i, j, nz)];
                    let alphan = alpha_lam + nu_t[cn] * inv_prt;
                    let flux_out = match cfg.bcs.z_max {
                        ThermalBc::Dirichlet(tb) => {
                            (wn * tb - alphan * (tb - temp[cn]) / (0.5 * dz)) * area_z
                        }
                        ThermalBc::Adiabatic | ThermalBc::Outflow => (wn * temp[cn]) * area_z,
                        ThermalBc::Periodic => unreachable!(),
                    };
                    rhs_buf[cn] -= flux_out;
                    q_bdy -= flux_out;
                }
            }
        }
    }

    // Update temperature T^{n+1} = T^* + dt * q_ibm and measure exact cell-wise
    // energy change sum_c (T^{n+1}_c - T^n_c) * V_c with Kahan summation to avoid
    // catastrophic cancellation of O(E) sums over large 3-D grids.
    let dt_over_vol = dt / vol;
    let inv_dt = 1.0 / dt;
    let t_body = ibm.and_then(|m| m.body_temperature);
    let alpha_c = ibm.map(|m| m.alpha_c.as_slice());

    let mut de_sum = 0.0;
    let mut de_c = 0.0;
    let mut e_after_sum = 0.0;
    let mut e_after_c = 0.0;
    let mut q_ibm_sum = 0.0;
    let mut q_ibm_c = 0.0;

    for (idx, (t, &r)) in temp.iter_mut().zip(rhs_buf.iter()).enumerate() {
        let t_old = *t;
        let t_star = t_old + dt_over_vol * r;
        let t_new = if let (Some(tb), Some(ac)) = (t_body, alpha_c) {
            let a = ac[idx];
            if a > 0.0 {
                let q = a * (tb - t_star) * inv_dt;
                kahan_add(&mut q_ibm_sum, &mut q_ibm_c, q);
                t_star + dt * q
            } else {
                t_star
            }
        } else {
            t_star
        };
        *t = t_new;
        kahan_add(&mut de_sum, &mut de_c, t_new - t_old);
        kahan_add(&mut e_after_sum, &mut e_after_c, t_new);
    }

    let ibm_heat_source = q_ibm_sum * vol;
    let energy_after = e_after_sum * vol;
    let de_dt = de_sum * vol * inv_dt;
    let conservation_error = (de_dt - (q_bdy + ibm_heat_source)).abs();

    ThermalStepStats {
        energy_before,
        energy_after,
        boundary_flux: q_bdy,
        ibm_heat_source,
        conservation_error,
    }
}
