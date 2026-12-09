//! Subgrid-scale (SGS) eddy-viscosity models for Large-Eddy Simulation (LES):
//! classical Smagorinsky and Wall-Adapting Local Eddy-viscosity (WALE, Nicoud & Ducros 1999).

use crate::bc::DomainVelocityBcs;
use crate::grid::{MacGrid, VelocityField};
use crate::pressure::PARALLEL_CELL_THRESHOLD;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Subgrid-scale turbulence model selection.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum LesModel {
    /// Laminar / DNS mode (`nu_t = 0`).
    None,
    /// Classical Smagorinsky model: `nu_t = (C_s * Delta)^2 * |S|`.
    Smagorinsky {
        /// Smagorinsky constant `C_s` (typically `0.10` for channel flow, `0.17` for isotropic turbulence).
        cs: f64,
    },
    /// Wall-Adapting Local Eddy-viscosity (WALE) model (Nicoud & Ducros 1999):
    /// naturally produces `O(y^3)` near-wall scaling and vanishes in pure 2-D shear.
    Wale {
        /// WALE model constant `C_w` (standard value `0.325`).
        cw: f64,
    },
}

impl Default for LesModel {
    fn default() -> Self {
        Self::None
    }
}

impl LesModel {
    /// Standard WALE model with `C_w = 0.325` (Nicoud & Ducros 1999).
    pub const WALE_DEFAULT: Self = Self::Wale { cw: 0.325 };

    /// Standard Smagorinsky model with `C_s = 0.10` (wall-bounded channel flow).
    pub const SMAGORINSKY_CHANNEL: Self = Self::Smagorinsky { cs: 0.10 };

    /// Compute the local SGS eddy viscosity `nu_t` from the 3x3 velocity gradient
    /// tensor `g[i][j] = du_i / dx_j` and filter width `delta`.
    #[inline]
    pub fn eddy_viscosity_from_grad(&self, g: [[f64; 3]; 3], delta: f64) -> f64 {
        match *self {
            LesModel::None => 0.0,
            LesModel::Smagorinsky { cs } => {
                let mut s_sq = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        let sij = 0.5 * (g[i][j] + g[j][i]);
                        s_sq += sij * sij;
                    }
                }
                let s_mag = (2.0 * s_sq).sqrt();
                let l = cs * delta;
                l * l * s_mag
            }
            LesModel::Wale { cw } => {
                // Symmetric strain rate S_ij
                let mut s_sq = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        let sij = 0.5 * (g[i][j] + g[j][i]);
                        s_sq += sij * sij;
                    }
                }
                // Square of velocity gradient tensor: g2[i][j] = sum_k g[i][k] * g[k][j]
                let mut g2 = [[0.0; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        g2[i][j] = g[i][0] * g[0][j] + g[i][1] * g[1][j] + g[i][2] * g[2][j];
                    }
                }
                let trace_third = (g2[0][0] + g2[1][1] + g2[2][2]) / 3.0;
                // Traceless symmetric part S^d_ij
                let mut sd_sq = 0.0;
                for i in 0..3 {
                    for j in 0..3 {
                        let delta_ij = if i == j { 1.0 } else { 0.0 };
                        let sd_ij = 0.5 * (g2[i][j] + g2[j][i]) - delta_ij * trace_third;
                        sd_sq += sd_ij * sd_ij;
                    }
                }
                let denom = s_sq.powf(2.5) + sd_sq.powf(1.25);
                if denom <= 1e-30 {
                    0.0
                } else {
                    let l = cw * delta;
                    l * l * sd_sq.powf(1.5) / denom
                }
            }
        }
    }
}

/// Evaluate cell-centered velocity gradient tensor `g[i][j] = du_i / dx_j` on a staggered MAC grid.
#[inline]
pub fn cell_velocity_gradient(
    grid: &MacGrid,
    vel: &VelocityField,
    bcs: &DomainVelocityBcs,
    i: usize,
    j: usize,
    k: usize,
) -> [[f64; 3]; 3] {
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;

    // Diagonal components directly from staggered faces
    let dudx = (vel.u[grid.u_idx(i + 1, j, k)] - vel.u[grid.u_idx(i, j, k)]) / grid.dx;
    let dvdy = (vel.v[grid.v_idx(i, j + 1, k)] - vel.v[grid.v_idx(i, j, k)]) / grid.dy;
    let dwdz = if nz > 1 {
        (vel.w[grid.w_idx(i, j, k + 1)] - vel.w[grid.w_idx(i, j, k)]) / grid.dz
    } else {
        0.0
    };

    // Helper for cell-centered velocity at neighbor with BC reflection
    let uc_at = |ii: usize, jj: usize, kk: usize| {
        0.5 * (vel.u[grid.u_idx(ii, jj, kk)] + vel.u[grid.u_idx(ii + 1, jj, kk)])
    };
    let vc_at = |ii: usize, jj: usize, kk: usize| {
        0.5 * (vel.v[grid.v_idx(ii, jj, kk)] + vel.v[grid.v_idx(ii, jj + 1, kk)])
    };
    let wc_at = |ii: usize, jj: usize, kk: usize| {
        0.5 * (vel.w[grid.w_idx(ii, jj, kk)] + vel.w[grid.w_idx(ii, jj, kk + 1)])
    };

    let uc0 = uc_at(i, j, k);
    let vc0 = vc_at(i, j, k);
    let wc0 = wc_at(i, j, k);

    // du/dy, dw/dy
    let u_ym = if j > 0 {
        uc_at(i, j - 1, k)
    } else if bcs.periodic_y() {
        uc_at(i, ny - 1, k)
    } else {
        DomainVelocityBcs::tangential_ghost(bcs.y_min, 0, uc0)
    };
    let u_yp = if j + 1 < ny {
        uc_at(i, j + 1, k)
    } else if bcs.periodic_y() {
        uc_at(i, 0, k)
    } else {
        DomainVelocityBcs::tangential_ghost(bcs.y_max, 0, uc0)
    };
    let dudy = (u_yp - u_ym) / (2.0 * grid.dy);

    let w_ym = if j > 0 {
        wc_at(i, j - 1, k)
    } else if bcs.periodic_y() {
        wc_at(i, ny - 1, k)
    } else {
        DomainVelocityBcs::tangential_ghost(bcs.y_min, 2, wc0)
    };
    let w_yp = if j + 1 < ny {
        wc_at(i, j + 1, k)
    } else if bcs.periodic_y() {
        wc_at(i, 0, k)
    } else {
        DomainVelocityBcs::tangential_ghost(bcs.y_max, 2, wc0)
    };
    let dwdy = (w_yp - w_ym) / (2.0 * grid.dy);

    // dv/dx, dw/dx
    let v_xm = if i > 0 {
        vc_at(i - 1, j, k)
    } else if bcs.periodic_x() {
        vc_at(nx - 1, j, k)
    } else {
        DomainVelocityBcs::tangential_ghost(bcs.x_min, 1, vc0)
    };
    let v_xp = if i + 1 < nx {
        vc_at(i + 1, j, k)
    } else if bcs.periodic_x() {
        vc_at(0, j, k)
    } else {
        DomainVelocityBcs::tangential_ghost(bcs.x_max, 1, vc0)
    };
    let dvdx = (v_xp - v_xm) / (2.0 * grid.dx);

    let w_xm = if i > 0 {
        wc_at(i - 1, j, k)
    } else if bcs.periodic_x() {
        wc_at(nx - 1, j, k)
    } else {
        DomainVelocityBcs::tangential_ghost(bcs.x_min, 2, wc0)
    };
    let w_xp = if i + 1 < nx {
        wc_at(i + 1, j, k)
    } else if bcs.periodic_x() {
        wc_at(0, j, k)
    } else {
        DomainVelocityBcs::tangential_ghost(bcs.x_max, 2, wc0)
    };
    let dwdx = (w_xp - w_xm) / (2.0 * grid.dx);

    // du/dz, dv/dz
    let (dudz, dvdz) = if nz > 1 {
        let u_zm = if k > 0 {
            uc_at(i, j, k - 1)
        } else if bcs.periodic_z() {
            uc_at(i, j, nz - 1)
        } else {
            DomainVelocityBcs::tangential_ghost(bcs.z_min, 0, uc0)
        };
        let u_zp = if k + 1 < nz {
            uc_at(i, j, k + 1)
        } else if bcs.periodic_z() {
            uc_at(i, j, 0)
        } else {
            DomainVelocityBcs::tangential_ghost(bcs.z_max, 0, uc0)
        };
        let v_zm = if k > 0 {
            vc_at(i, j, k - 1)
        } else if bcs.periodic_z() {
            vc_at(i, j, nz - 1)
        } else {
            DomainVelocityBcs::tangential_ghost(bcs.z_min, 1, vc0)
        };
        let v_zp = if k + 1 < nz {
            vc_at(i, j, k + 1)
        } else if bcs.periodic_z() {
            vc_at(i, j, 0)
        } else {
            DomainVelocityBcs::tangential_ghost(bcs.z_max, 1, vc0)
        };
        (
            (u_zp - u_zm) / (2.0 * grid.dz),
            (v_zp - v_zm) / (2.0 * grid.dz),
        )
    } else {
        (0.0, 0.0)
    };

    [[dudx, dudy, dudz], [dvdx, dvdy, dvdz], [dwdx, dwdy, dwdz]]
}

/// Compute the cell-centered SGS eddy viscosity field `nu_t` for `model`.
///
/// Uses Rayon only when `grid.num_cells() >= PARALLEL_CELL_THRESHOLD` and `grid.nz > 1`.
pub fn compute_eddy_viscosity(
    model: LesModel,
    grid: &MacGrid,
    vel: &VelocityField,
    bcs: &DomainVelocityBcs,
    nu_t: &mut [f64],
) {
    debug_assert_eq!(nu_t.len(), grid.num_cells());
    if matches!(model, LesModel::None) {
        nu_t.fill(0.0);
        return;
    }

    let delta = grid.filter_width();
    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let slab = nx * ny;

    if grid.num_cells() >= PARALLEL_CELL_THRESHOLD && nz > 1 {
        nu_t.par_chunks_mut(slab).enumerate().for_each(|(k, out_k)| {
            for j in 0..ny {
                let row = j * nx;
                for i in 0..nx {
                    let g = cell_velocity_gradient(grid, vel, bcs, i, j, k);
                    out_k[row + i] = model.eddy_viscosity_from_grad(g, delta);
                }
            }
        });
    } else {
        for k in 0..nz {
            for j in 0..ny {
                let base = (k * ny + j) * nx;
                for i in 0..nx {
                    let g = cell_velocity_gradient(grid, vel, bcs, i, j, k);
                    nu_t[base + i] = model.eddy_viscosity_from_grad(g, delta);
                }
            }
        }
    }
}
