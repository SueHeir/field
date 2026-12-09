//! Direct-Forcing Momentum and Thermal Immersed Boundary Method (IBM).
//!
//! Uses sub-cell volume-fraction weighting (`alpha in [0, 1]`) on each staggered
//! velocity face (`u`, `v`, `w`) and on cell centers (`T`) with zero empirical
//! drag or heat-transfer closures:
//!
//! - Momentum direct forcing: `f_ibm = (alpha / dt) * (u_body - u^*)`,
//!   hydrodynamic force on the body `F_body = -rho * sum(f_ibm * V_face)`.
//! - Thermal direct forcing: `q_ibm = (alpha / dt) * (T_body - T^*)`,
//!   heat transfer rate from the body `Q_body = sum(q_ibm * V_cell)`.

use crate::grid::{MacGrid, VelocityField};
use serde::{Deserialize, Serialize};

/// Signed-distance geometry representation for an immersed solid body.
///
/// Convention: negative inside the solid (`sdf(p) < 0`), zero on the surface,
/// positive in the fluid (`sdf(p) > 0`).
pub trait SignedDistance: Sync {
    /// Signed distance from point `p = [x, y, z]` to the body surface.
    fn sdf(&self, p: [f64; 3]) -> f64;
}

/// Spherical immersed body with prescribed velocity and optional isothermal temperature.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SphereBody {
    /// Sphere center `[cx, cy, cz]`.
    pub center: [f64; 3],
    /// Sphere radius `R = D / 2`.
    pub radius: f64,
    /// Prescribed solid velocity `[u_b, v_b, w_b]`.
    pub velocity: [f64; 3],
    /// Optional prescribed isothermal temperature `T_s`.
    pub temperature: Option<f64>,
}

impl SphereBody {
    /// Create a stationary isothermal sphere at `center` with diameter `diameter`
    /// and surface temperature `temperature`.
    pub fn stationary_isothermal(center: [f64; 3], diameter: f64, temperature: f64) -> Self {
        Self {
            center,
            radius: 0.5 * diameter,
            velocity: [0.0, 0.0, 0.0],
            temperature: Some(temperature),
        }
    }

    /// Sphere diameter `2 * radius`.
    #[inline]
    pub fn diameter(&self) -> f64 {
        2.0 * self.radius
    }
}

impl SignedDistance for SphereBody {
    #[inline]
    fn sdf(&self, p: [f64; 3]) -> f64 {
        let dx = p[0] - self.center[0];
        let dy = p[1] - self.center[1];
        let dz = p[2] - self.center[2];
        (dx * dx + dy * dy + dz * dz).sqrt() - self.radius
    }
}

/// Precomputed staggered volume-fraction mask for a stationary or prescribed-velocity
/// immersed boundary on a [`MacGrid`].
#[derive(Clone, Debug)]
pub struct IbmMask {
    /// Solid volume fraction on `u` faces `(nx + 1) x ny x nz`.
    pub alpha_u: Vec<f64>,
    /// Solid volume fraction on `v` faces `nx x (ny + 1) x nz`.
    pub alpha_v: Vec<f64>,
    /// Solid volume fraction on `w` faces `nx x ny x (nz + 1)`.
    pub alpha_w: Vec<f64>,
    /// Solid volume fraction at cell centers `nx x ny x nz` (for thermal IBM).
    pub alpha_c: Vec<f64>,
    /// Prescribed solid velocity `[u_b, v_b, w_b]`.
    pub body_velocity: [f64; 3],
    /// Optional prescribed solid temperature `T_b`.
    pub body_temperature: Option<f64>,
    /// Total solid volume integrated on cell centers `sum(alpha_c * V_cell)`.
    pub solid_volume: f64,
}

impl IbmMask {
    /// Build a staggered volume-fraction mask from any [`SignedDistance`] geometry.
    ///
    /// Uses `sub_samples` sub-points per active axis (e.g. `4` -> 64 quadrature
    /// points per 3-D cell) inside the narrow interface band `|sdf| <= diag`, and
    /// exact `0.0` / `1.0` outside the band.
    pub fn from_sdf<G: SignedDistance>(
        grid: &MacGrid,
        geom: &G,
        body_velocity: [f64; 3],
        body_temperature: Option<f64>,
        sub_samples: usize,
    ) -> Self {
        let ns = sub_samples.max(1);
        let ns_z = if grid.nz > 1 { ns } else { 1 };
        let half_diag = 0.5
            * (grid.dx * grid.dx
                + grid.dy * grid.dy
                + if grid.nz > 1 { grid.dz * grid.dz } else { 0.0 })
            .sqrt();

        let sample_box = |center: [f64; 3]| -> f64 {
            let d0 = geom.sdf(center);
            if d0 > half_diag {
                return 0.0;
            }
            if d0 < -half_diag {
                return 1.0;
            }
            let mut inside = 0usize;
            let total = ns * ns * ns_z;
            for sk in 0..ns_z {
                let oz = if grid.nz > 1 {
                    ((sk as f64 + 0.5) / ns_z as f64 - 0.5) * grid.dz
                } else {
                    0.0
                };
                for sj in 0..ns {
                    let oy = ((sj as f64 + 0.5) / ns as f64 - 0.5) * grid.dy;
                    for si in 0..ns {
                        let ox = ((si as f64 + 0.5) / ns as f64 - 0.5) * grid.dx;
                        let p = [center[0] + ox, center[1] + oy, center[2] + oz];
                        if geom.sdf(p) <= 0.0 {
                            inside += 1;
                        }
                    }
                }
            }
            inside as f64 / total as f64
        };

        let mut alpha_u = vec![0.0; grid.num_u()];
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..=grid.nx {
                    alpha_u[grid.u_idx(i, j, k)] = sample_box(grid.u_pos(i, j, k));
                }
            }
        }

        let mut alpha_v = vec![0.0; grid.num_v()];
        for k in 0..grid.nz {
            for j in 0..=grid.ny {
                for i in 0..grid.nx {
                    alpha_v[grid.v_idx(i, j, k)] = sample_box(grid.v_pos(i, j, k));
                }
            }
        }

        let mut alpha_w = vec![0.0; grid.num_w()];
        for k in 0..=grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    alpha_w[grid.w_idx(i, j, k)] = sample_box(grid.w_pos(i, j, k));
                }
            }
        }

        let mut alpha_c = vec![0.0; grid.num_cells()];
        let mut vol_sum = 0.0;
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let a = sample_box(grid.cell_center(i, j, k));
                    alpha_c[grid.c_idx(i, j, k)] = a;
                    vol_sum += a;
                }
            }
        }

        Self {
            alpha_u,
            alpha_v,
            alpha_w,
            alpha_c,
            body_velocity,
            body_temperature,
            solid_volume: vol_sum * grid.cell_volume(),
        }
    }

    /// Build an [`IbmMask`] directly from a [`SphereBody`] using `4x4x4` sub-cell quadrature.
    pub fn from_sphere(grid: &MacGrid, sphere: &SphereBody) -> Self {
        Self::from_sdf(grid, sphere, sphere.velocity, sphere.temperature, 4)
    }

    /// Apply direct momentum forcing to intermediate velocity `vel` over time step `dt`.
    ///
    /// Returns the hydrodynamic force `[F_x, F_y, F_z]` exerted **by the fluid on the body**
    /// (for unit density `rho = 1.0`, i.e. `-sum(f_ibm * V_face)`).
    pub fn apply_momentum_forcing(
        &self,
        grid: &MacGrid,
        vel: &mut VelocityField,
        dt: f64,
        rho: f64,
    ) -> [f64; 3] {
        let cell_vol = grid.cell_volume();
        let inv_dt = 1.0 / dt;
        let ub = self.body_velocity;

        let mut fx = 0.0;
        for (u, &a) in vel.u.iter_mut().zip(self.alpha_u.iter()) {
            if a > 0.0 {
                let f = a * (ub[0] - *u) * inv_dt;
                *u += dt * f;
                fx -= f;
            }
        }

        let mut fy = 0.0;
        for (v, &a) in vel.v.iter_mut().zip(self.alpha_v.iter()) {
            if a > 0.0 {
                let f = a * (ub[1] - *v) * inv_dt;
                *v += dt * f;
                fy -= f;
            }
        }

        let mut fz = 0.0;
        for (w, &a) in vel.w.iter_mut().zip(self.alpha_w.iter()) {
            if a > 0.0 {
                let f = a * (ub[2] - *w) * inv_dt;
                *w += dt * f;
                fz -= f;
            }
        }

        let scale = rho * cell_vol;
        [fx * scale, fy * scale, fz * scale]
    }

    /// Apply direct thermal forcing to intermediate temperature `temp` over time step `dt`.
    ///
    /// Returns the total thermal power `Q_ibm = sum_c q_ibm_c * V_cell` injected
    /// by the immersed boundary into the fluid domain (in units of `T * volume / time`,
    /// i.e., `Q / (rho * c_p)`).
    pub fn apply_thermal_forcing(&self, grid: &MacGrid, temp: &mut [f64], dt: f64) -> f64 {
        let Some(t_body) = self.body_temperature else {
            return 0.0;
        };
        let cell_vol = grid.cell_volume();
        let inv_dt = 1.0 / dt;
        let mut q_sum = 0.0;
        for (t, &a) in temp.iter_mut().zip(self.alpha_c.iter()) {
            if a > 0.0 {
                let q = a * (t_body - *t) * inv_dt;
                *t += dt * q;
                q_sum += q;
            }
        }
        q_sum * cell_vol
    }
}
