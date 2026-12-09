//! Boundary conditions for staggered MAC velocity, pressure, and thermal fields.

use crate::grid::{MacGrid, VelocityField};
use serde::{Deserialize, Serialize};

/// The six boundary faces of a 3-D Cartesian domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FaceSide {
    /// Low-x face (`x = origin[0]`).
    XMin,
    /// High-x face (`x = origin[0] + lx`).
    XMax,
    /// Low-y face (`y = origin[1]`).
    YMin,
    /// High-y face (`y = origin[1] + ly`).
    YMax,
    /// Low-z face (`z = origin[2]`).
    ZMin,
    /// High-z face (`z = origin[2] + lz`).
    ZMax,
}

/// Velocity boundary condition on one domain face.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum VelocityBc {
    /// Periodic wrap to the opposite face of the same axis.
    Periodic,
    /// No-slip wall with prescribed velocity `[u, v, w]` (tangential components
    /// are enforced via ghost reflection; normal component is prescribed directly).
    NoSlip {
        /// Wall velocity `[u_w, v_w, w_w]`.
        u: [f64; 3],
    },
    /// Free-slip symmetry wall: zero normal velocity, zero normal gradient of
    /// tangential components.
    FreeSlip,
    /// Prescribed Dirichlet inflow velocity `[u_in, v_in, w_in]`.
    Inflow {
        /// Inflow velocity `[u_in, v_in, w_in]`.
        u: [f64; 3],
    },
    /// Outflow boundary: zero normal gradient of tangential velocity,
    /// homogeneous Dirichlet pressure (`p = 0`) fixing the pressure gauge.
    Outflow,
}

impl VelocityBc {
    /// Stationary no-slip wall (`u = [0, 0, 0]`).
    pub const WALL: Self = Self::NoSlip { u: [0.0, 0.0, 0.0] };

    /// Pressure boundary condition implied by this velocity BC.
    #[inline]
    pub fn pressure_bc(&self) -> PressureBcKind {
        match self {
            VelocityBc::Periodic => PressureBcKind::Periodic,
            VelocityBc::Outflow => PressureBcKind::DirichletZero,
            VelocityBc::NoSlip { .. } | VelocityBc::FreeSlip | VelocityBc::Inflow { .. } => {
                PressureBcKind::NeumannZero
            }
        }
    }
}

/// Pressure Poisson boundary condition on one domain face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PressureBcKind {
    /// Periodic wrap across the axis.
    Periodic,
    /// Homogeneous Neumann (`dp/dn = 0`).
    NeumannZero,
    /// Homogeneous Dirichlet (`p = 0` on the boundary face, distance `h/2` from
    /// the adjacent cell center).
    DirichletZero,
}

/// Velocity boundary conditions for all six domain faces.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainVelocityBcs {
    /// Low-x face BC.
    pub x_min: VelocityBc,
    /// High-x face BC.
    pub x_max: VelocityBc,
    /// Low-y face BC.
    pub y_min: VelocityBc,
    /// High-y face BC.
    pub y_max: VelocityBc,
    /// Low-z face BC.
    pub z_min: VelocityBc,
    /// High-z face BC.
    pub z_max: VelocityBc,
}

impl DomainVelocityBcs {
    /// All six faces stationary no-slip walls.
    pub fn all_walls() -> Self {
        Self {
            x_min: VelocityBc::WALL,
            x_max: VelocityBc::WALL,
            y_min: VelocityBc::WALL,
            y_max: VelocityBc::WALL,
            z_min: VelocityBc::WALL,
            z_max: VelocityBc::WALL,
        }
    }

    /// 2-D lid-driven cavity BCs: stationary walls on `x_min`, `x_max`, `y_min`,
    /// moving lid `u = [u_lid, 0, 0]` on `y_max`, periodic in `z`.
    pub fn lid_driven_cavity_2d(u_lid: f64) -> Self {
        Self {
            x_min: VelocityBc::WALL,
            x_max: VelocityBc::WALL,
            y_min: VelocityBc::WALL,
            y_max: VelocityBc::NoSlip { u: [u_lid, 0.0, 0.0] },
            z_min: VelocityBc::Periodic,
            z_max: VelocityBc::Periodic,
        }
    }

    /// Channel flow BCs: periodic in `x` and `z`, stationary no-slip walls on `y_min` and `y_max`.
    pub fn channel() -> Self {
        Self {
            x_min: VelocityBc::Periodic,
            x_max: VelocityBc::Periodic,
            y_min: VelocityBc::WALL,
            y_max: VelocityBc::WALL,
            z_min: VelocityBc::Periodic,
            z_max: VelocityBc::Periodic,
        }
    }

    /// External flow past an immersed body in a box: inflow on `x_min`, outflow
    /// on `x_max`, free-slip symmetry walls on `y_min`, `y_max`, `z_min`, `z_max`.
    pub fn external_flow(u_inf: f64) -> Self {
        Self {
            x_min: VelocityBc::Inflow { u: [u_inf, 0.0, 0.0] },
            x_max: VelocityBc::Outflow,
            y_min: VelocityBc::FreeSlip,
            y_max: VelocityBc::FreeSlip,
            z_min: VelocityBc::FreeSlip,
            z_max: VelocityBc::FreeSlip,
        }
    }

    /// Validate that periodic BCs are paired on opposite faces of each axis.
    pub fn validate(&self) {
        assert_eq!(
            self.x_min == VelocityBc::Periodic,
            self.x_max == VelocityBc::Periodic,
            "x_min and x_max must both be Periodic or both non-Periodic"
        );
        assert_eq!(
            self.y_min == VelocityBc::Periodic,
            self.y_max == VelocityBc::Periodic,
            "y_min and y_max must both be Periodic or both non-Periodic"
        );
        assert_eq!(
            self.z_min == VelocityBc::Periodic,
            self.z_max == VelocityBc::Periodic,
            "z_min and z_max must both be Periodic or both non-Periodic"
        );
    }

    /// Whether the x axis is periodic.
    #[inline]
    pub fn periodic_x(&self) -> bool {
        self.x_min == VelocityBc::Periodic
    }

    /// Whether the y axis is periodic.
    #[inline]
    pub fn periodic_y(&self) -> bool {
        self.y_min == VelocityBc::Periodic
    }

    /// Whether the z axis is periodic.
    #[inline]
    pub fn periodic_z(&self) -> bool {
        self.z_min == VelocityBc::Periodic
    }

    /// Derive the 6-face pressure BC array `[x_min, x_max, y_min, y_max, z_min, z_max]`.
    #[inline]
    pub fn pressure_bcs(&self) -> [PressureBcKind; 6] {
        [
            self.x_min.pressure_bc(),
            self.x_max.pressure_bc(),
            self.y_min.pressure_bc(),
            self.y_max.pressure_bc(),
            self.z_min.pressure_bc(),
            self.z_max.pressure_bc(),
        ]
    }

    /// Whether the pressure Poisson operator has a constant nullspace (no Dirichlet outflow face).
    #[inline]
    pub fn pressure_is_singular(&self) -> bool {
        !self
            .pressure_bcs()
            .iter()
            .any(|&b| b == PressureBcKind::DirichletZero)
    }

    /// Apply normal-component boundary conditions on all domain boundary faces
    /// of the staggered velocity field.
    pub fn apply_normal_velocity(&self, grid: &MacGrid, vel: &mut VelocityField) {
        // X faces
        if self.periodic_x() {
            for k in 0..grid.nz {
                for j in 0..grid.ny {
                    let u0 = vel.u[grid.u_idx(0, j, k)];
                    vel.u[grid.u_idx(grid.nx, j, k)] = u0;
                }
            }
        } else {
            for k in 0..grid.nz {
                for j in 0..grid.ny {
                    match self.x_min {
                        VelocityBc::NoSlip { u } | VelocityBc::Inflow { u } => {
                            vel.u[grid.u_idx(0, j, k)] = u[0];
                        }
                        VelocityBc::FreeSlip => {
                            vel.u[grid.u_idx(0, j, k)] = 0.0;
                        }
                        VelocityBc::Outflow => {
                            // Outflow normal velocity is evolved / projected; no overwrite.
                        }
                        VelocityBc::Periodic => unreachable!(),
                    }
                    match self.x_max {
                        VelocityBc::NoSlip { u } | VelocityBc::Inflow { u } => {
                            vel.u[grid.u_idx(grid.nx, j, k)] = u[0];
                        }
                        VelocityBc::FreeSlip => {
                            vel.u[grid.u_idx(grid.nx, j, k)] = 0.0;
                        }
                        VelocityBc::Outflow => {}
                        VelocityBc::Periodic => unreachable!(),
                    }
                }
            }
        }

        // Y faces
        if self.periodic_y() {
            for k in 0..grid.nz {
                for i in 0..grid.nx {
                    let v0 = vel.v[grid.v_idx(i, 0, k)];
                    vel.v[grid.v_idx(i, grid.ny, k)] = v0;
                }
            }
        } else {
            for k in 0..grid.nz {
                for i in 0..grid.nx {
                    match self.y_min {
                        VelocityBc::NoSlip { u } | VelocityBc::Inflow { u } => {
                            vel.v[grid.v_idx(i, 0, k)] = u[1];
                        }
                        VelocityBc::FreeSlip => {
                            vel.v[grid.v_idx(i, 0, k)] = 0.0;
                        }
                        VelocityBc::Outflow => {}
                        VelocityBc::Periodic => unreachable!(),
                    }
                    match self.y_max {
                        VelocityBc::NoSlip { u } | VelocityBc::Inflow { u } => {
                            vel.v[grid.v_idx(i, grid.ny, k)] = u[1];
                        }
                        VelocityBc::FreeSlip => {
                            vel.v[grid.v_idx(i, grid.ny, k)] = 0.0;
                        }
                        VelocityBc::Outflow => {}
                        VelocityBc::Periodic => unreachable!(),
                    }
                }
            }
        }

        // Z faces
        if self.periodic_z() {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let w0 = vel.w[grid.w_idx(i, j, 0)];
                    vel.w[grid.w_idx(i, j, grid.nz)] = w0;
                }
            }
        } else {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    match self.z_min {
                        VelocityBc::NoSlip { u } | VelocityBc::Inflow { u } => {
                            vel.w[grid.w_idx(i, j, 0)] = u[2];
                        }
                        VelocityBc::FreeSlip => {
                            vel.w[grid.w_idx(i, j, 0)] = 0.0;
                        }
                        VelocityBc::Outflow => {}
                        VelocityBc::Periodic => unreachable!(),
                    }
                    match self.z_max {
                        VelocityBc::NoSlip { u } | VelocityBc::Inflow { u } => {
                            vel.w[grid.w_idx(i, j, grid.nz)] = u[2];
                        }
                        VelocityBc::FreeSlip => {
                            vel.w[grid.w_idx(i, j, grid.nz)] = 0.0;
                        }
                        VelocityBc::Outflow => {}
                        VelocityBc::Periodic => unreachable!(),
                    }
                }
            }
        }
    }

    /// Ghost value for a tangential velocity component `comp` (`0=u, 1=v, 2=w`)
    /// outside a face with boundary condition `bc`, given the interior value `val_in`.
    #[inline]
    pub fn tangential_ghost(bc: VelocityBc, comp: usize, val_in: f64) -> f64 {
        match bc {
            VelocityBc::NoSlip { u } | VelocityBc::Inflow { u } => 2.0 * u[comp] - val_in,
            VelocityBc::FreeSlip | VelocityBc::Outflow => val_in,
            VelocityBc::Periodic => val_in,
        }
    }
}

/// Thermal boundary condition on one domain face.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ThermalBc {
    /// Periodic wrap to the opposite face of the same axis.
    Periodic,
    /// Fixed boundary temperature `T_b`.
    Dirichlet(f64),
    /// Zero normal conductive heat flux (`dT/dn = 0`).
    Adiabatic,
    /// Outflow boundary (`dT/dn = 0`, advective flux uses interior temperature).
    Outflow,
}

/// Thermal boundary conditions for all six domain faces.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomainThermalBcs {
    /// Low-x face thermal BC.
    pub x_min: ThermalBc,
    /// High-x face thermal BC.
    pub x_max: ThermalBc,
    /// Low-y face thermal BC.
    pub y_min: ThermalBc,
    /// High-y face thermal BC.
    pub y_max: ThermalBc,
    /// Low-z face thermal BC.
    pub z_min: ThermalBc,
    /// High-z face thermal BC.
    pub z_max: ThermalBc,
}

impl DomainThermalBcs {
    /// All six faces adiabatic.
    pub fn all_adiabatic() -> Self {
        Self {
            x_min: ThermalBc::Adiabatic,
            x_max: ThermalBc::Adiabatic,
            y_min: ThermalBc::Adiabatic,
            y_max: ThermalBc::Adiabatic,
            z_min: ThermalBc::Adiabatic,
            z_max: ThermalBc::Adiabatic,
        }
    }

    /// External flow thermal BCs: fixed freestream temperature `t_inf` on `x_min`,
    /// outflow on `x_max`, adiabatic on lateral boundaries.
    pub fn external_flow(t_inf: f64) -> Self {
        Self {
            x_min: ThermalBc::Dirichlet(t_inf),
            x_max: ThermalBc::Outflow,
            y_min: ThermalBc::Adiabatic,
            y_max: ThermalBc::Adiabatic,
            z_min: ThermalBc::Adiabatic,
            z_max: ThermalBc::Adiabatic,
        }
    }

    /// Validate that periodic thermal BCs are paired on opposite faces.
    pub fn validate(&self) {
        assert_eq!(
            self.x_min == ThermalBc::Periodic,
            self.x_max == ThermalBc::Periodic,
            "thermal x_min and x_max periodicity must match"
        );
        assert_eq!(
            self.y_min == ThermalBc::Periodic,
            self.y_max == ThermalBc::Periodic,
            "thermal y_min and y_max periodicity must match"
        );
        assert_eq!(
            self.z_min == ThermalBc::Periodic,
            self.z_max == ThermalBc::Periodic,
            "thermal z_min and z_max periodicity must match"
        );
    }
}
