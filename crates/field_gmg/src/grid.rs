//! Uniform 3-D Cartesian cell-centred grid with staggered (face-normal) storage.
//!
//! All fields use flat Structure-of-Arrays (SoA) `Vec<f64>` buffers with
//! allocation-free hot loops so future device backends can map them directly.
//!
//! - Cell-centred scalars (temperature, pore pressure, potential): `(nx, ny, nz)`
//! - `u` normal component on x-faces: `(nx + 1, ny, nz)`
//! - `v` normal component on y-faces: `(nx, ny + 1, nz)`
//! - `w` normal component on z-faces: `(nx, ny, nz + 1)`
//!
//! Two-dimensional problems are represented natively by setting `nz = 1` with
//! periodic z boundaries (`w = 0`).

use field_core::Bounds3;
use serde::{Deserialize, Serialize};

/// Uniform 3-D Cartesian staggered MAC grid.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MacGrid {
    /// Number of interior cells along x.
    pub nx: usize,
    /// Number of interior cells along y.
    pub ny: usize,
    /// Number of interior cells along z (`1` for 2-D problems).
    pub nz: usize,
    /// Cell spacing along x.
    pub dx: f64,
    /// Cell spacing along y.
    pub dy: f64,
    /// Cell spacing along z.
    pub dz: f64,
    /// Domain minimum corner `[x0, y0, z0]`.
    pub origin: [f64; 3],
}

impl MacGrid {
    /// Create a new MAC grid covering `[origin, origin + L]` with `nx x ny x nz` cells.
    ///
    /// # Panics
    /// Panics if any cell count is zero or any domain length is non-positive.
    pub fn new(nx: usize, ny: usize, nz: usize, lx: f64, ly: f64, lz: f64) -> Self {
        Self::with_origin(nx, ny, nz, lx, ly, lz, [0.0, 0.0, 0.0])
    }

    /// Create a new MAC grid with an explicit minimum corner `origin`.
    ///
    /// # Panics
    /// Panics if any cell count is zero or any domain length is non-positive.
    pub fn with_origin(
        nx: usize,
        ny: usize,
        nz: usize,
        lx: f64,
        ly: f64,
        lz: f64,
        origin: [f64; 3],
    ) -> Self {
        assert!(
            nx > 0 && ny > 0 && nz > 0,
            "grid dimensions must be positive"
        );
        assert!(
            lx > 0.0 && ly > 0.0 && lz > 0.0,
            "domain extents must be positive"
        );
        Self {
            nx,
            ny,
            nz,
            dx: lx / nx as f64,
            dy: ly / ny as f64,
            dz: lz / nz as f64,
            origin,
        }
    }

    /// Create a 2-D MAC grid (`nz = 1`, unit thickness `dz = 1.0`).
    pub fn new_2d(nx: usize, ny: usize, lx: f64, ly: f64) -> Self {
        Self::new(nx, ny, 1, lx, ly, 1.0)
    }

    /// Total number of interior cells `nx * ny * nz`.
    #[inline]
    pub fn num_cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Number of `u` faces `(nx + 1) * ny * nz`.
    #[inline]
    pub fn num_u(&self) -> usize {
        (self.nx + 1) * self.ny * self.nz
    }

    /// Number of `v` faces `nx * (ny + 1) * nz`.
    #[inline]
    pub fn num_v(&self) -> usize {
        self.nx * (self.ny + 1) * self.nz
    }

    /// Number of `w` faces `nx * ny * (nz + 1)`.
    #[inline]
    pub fn num_w(&self) -> usize {
        self.nx * self.ny * (self.nz + 1)
    }

    /// Domain length along x.
    #[inline]
    pub fn lx(&self) -> f64 {
        self.nx as f64 * self.dx
    }

    /// Domain length along y.
    #[inline]
    pub fn ly(&self) -> f64 {
        self.ny as f64 * self.dy
    }

    /// Domain length along z.
    #[inline]
    pub fn lz(&self) -> f64 {
        self.nz as f64 * self.dz
    }

    /// Volume of a single cell `dx * dy * dz`.
    #[inline]
    pub fn cell_volume(&self) -> f64 {
        self.dx * self.dy * self.dz
    }

    /// Bounding box in `field_core::Bounds3` format.
    #[inline]
    pub fn bounds(&self) -> Bounds3 {
        Bounds3 {
            lo: self.origin,
            hi: [
                self.origin[0] + self.lx(),
                self.origin[1] + self.ly(),
                self.origin[2] + self.lz(),
            ],
        }
    }

    /// Linear index of cell `(i, j, k)`.
    #[inline]
    pub fn c_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    /// Linear index of x-face `u(i, j, k)` where `i in 0..=nx`.
    #[inline]
    pub fn u_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * (self.nx + 1) + i
    }

    /// Linear index of y-face `v(i, j, k)` where `j in 0..=ny`.
    #[inline]
    pub fn v_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * (self.ny + 1) + j) * self.nx + i
    }

    /// Linear index of z-face `w(i, j, k)` where `k in 0..=nz`.
    #[inline]
    pub fn w_idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    /// Physical coordinates of cell center `(i, j, k)`.
    #[inline]
    pub fn cell_center(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [
            self.origin[0] + (i as f64 + 0.5) * self.dx,
            self.origin[1] + (j as f64 + 0.5) * self.dy,
            self.origin[2] + (k as f64 + 0.5) * self.dz,
        ]
    }

    /// Physical coordinates of x-face `u(i, j, k)`.
    #[inline]
    pub fn u_pos(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [
            self.origin[0] + i as f64 * self.dx,
            self.origin[1] + (j as f64 + 0.5) * self.dy,
            self.origin[2] + (k as f64 + 0.5) * self.dz,
        ]
    }

    /// Physical coordinates of y-face `v(i, j, k)`.
    #[inline]
    pub fn v_pos(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [
            self.origin[0] + (i as f64 + 0.5) * self.dx,
            self.origin[1] + j as f64 * self.dy,
            self.origin[2] + (k as f64 + 0.5) * self.dz,
        ]
    }

    /// Physical coordinates of z-face `w(i, j, k)`.
    #[inline]
    pub fn w_pos(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        [
            self.origin[0] + (i as f64 + 0.5) * self.dx,
            self.origin[1] + (j as f64 + 0.5) * self.dy,
            self.origin[2] + k as f64 * self.dz,
        ]
    }

    /// Minimum cell spacing across active axes (ignores `dz` when `nz == 1`).
    #[inline]
    pub fn min_spacing(&self) -> f64 {
        let mut h = self.dx.min(self.dy);
        if self.nz > 1 {
            h = h.min(self.dz);
        }
        h
    }

    /// LES filter width: `(dx * dy * dz)^(1/3)` in 3-D, `(dx * dy)^(1/2)` in 2-D.
    #[inline]
    pub fn filter_width(&self) -> f64 {
        if self.nz == 1 {
            (self.dx * self.dy).sqrt()
        } else {
            (self.dx * self.dy * self.dz).cbrt()
        }
    }
}

/// Face-normal vector field `(u, v, w)` (a velocity, a Darcy flux, a heat flux)
/// stored as three contiguous SoA buffers on the staggered faces.
#[derive(Clone, Debug)]
pub struct FaceField {
    /// x-normal component on `(nx + 1) x ny x nz` faces.
    pub u: Vec<f64>,
    /// y-normal component on `nx x (ny + 1) x nz` faces.
    pub v: Vec<f64>,
    /// z-normal component on `nx x ny x (nz + 1)` faces.
    pub w: Vec<f64>,
}

impl FaceField {
    /// Allocate a zero-initialized face field for `grid`.
    pub fn zeros(grid: &MacGrid) -> Self {
        Self {
            u: vec![0.0; grid.num_u()],
            v: vec![0.0; grid.num_v()],
            w: vec![0.0; grid.num_w()],
        }
    }

    /// Fill all three components with zero.
    pub fn clear(&mut self) {
        self.u.fill(0.0);
        self.v.fill(0.0);
        self.w.fill(0.0);
    }

    /// Copy values from `other` into `self` without allocating.
    pub fn copy_from(&mut self, other: &Self) {
        self.u.copy_from_slice(&other.u);
        self.v.copy_from_slice(&other.v);
        self.w.copy_from_slice(&other.w);
    }

    /// Initialize the face components from a closure `f(x, y, z) -> [u, v, w]`.
    pub fn init_with<F>(&mut self, grid: &MacGrid, mut f: F)
    where
        F: FnMut([f64; 3]) -> [f64; 3],
    {
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..=grid.nx {
                    let idx = grid.u_idx(i, j, k);
                    self.u[idx] = f(grid.u_pos(i, j, k))[0];
                }
            }
        }
        for k in 0..grid.nz {
            for j in 0..=grid.ny {
                for i in 0..grid.nx {
                    let idx = grid.v_idx(i, j, k);
                    self.v[idx] = f(grid.v_pos(i, j, k))[1];
                }
            }
        }
        for k in 0..=grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let idx = grid.w_idx(i, j, k);
                    self.w[idx] = f(grid.w_pos(i, j, k))[2];
                }
            }
        }
    }

    /// Maximum component-wise absolute value `(max|u|, max|v|, max|w|)`.
    pub fn max_abs_components(&self) -> [f64; 3] {
        let mu = self.u.iter().fold(0.0_f64, |a, &x| a.max(x.abs()));
        let mv = self.v.iter().fold(0.0_f64, |a, &x| a.max(x.abs()));
        let mw = self.w.iter().fold(0.0_f64, |a, &x| a.max(x.abs()));
        [mu, mv, mw]
    }

    /// Cell-centred vector `[u_c, v_c, w_c]` obtained by averaging opposing faces.
    #[inline]
    pub fn cell_vector(&self, grid: &MacGrid, i: usize, j: usize, k: usize) -> [f64; 3] {
        let uc = 0.5 * (self.u[grid.u_idx(i, j, k)] + self.u[grid.u_idx(i + 1, j, k)]);
        let vc = 0.5 * (self.v[grid.v_idx(i, j, k)] + self.v[grid.v_idx(i, j + 1, k)]);
        let wc = 0.5 * (self.w[grid.w_idx(i, j, k)] + self.w[grid.w_idx(i, j, k + 1)]);
        [uc, vc, wc]
    }

    /// Discrete divergence `div(u)` at cell `(i, j, k)`.
    #[inline]
    pub fn cell_divergence(&self, grid: &MacGrid, i: usize, j: usize, k: usize) -> f64 {
        let du = (self.u[grid.u_idx(i + 1, j, k)] - self.u[grid.u_idx(i, j, k)]) / grid.dx;
        let dv = (self.v[grid.v_idx(i, j + 1, k)] - self.v[grid.v_idx(i, j, k)]) / grid.dy;
        let dw = if grid.nz > 1 {
            (self.w[grid.w_idx(i, j, k + 1)] - self.w[grid.w_idx(i, j, k)]) / grid.dz
        } else {
            0.0
        };
        du + dv + dw
    }

    /// Compute the discrete divergence into `out` (length `grid.num_cells()`) and
    /// return the maximum absolute divergence `max |div(u)|`.
    pub fn compute_divergence(&self, grid: &MacGrid, out: &mut [f64]) -> f64 {
        debug_assert_eq!(out.len(), grid.num_cells());
        let mut max_div = 0.0_f64;
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let d = self.cell_divergence(grid, i, j, k);
                    out[grid.c_idx(i, j, k)] = d;
                    max_div = max_div.max(d.abs());
                }
            }
        }
        max_div
    }

    /// Maximum absolute discrete divergence across all cells.
    pub fn max_divergence(&self, grid: &MacGrid) -> f64 {
        let mut max_div = 0.0_f64;
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    max_div = max_div.max(self.cell_divergence(grid, i, j, k).abs());
                }
            }
        }
        max_div
    }
}

/// Cell-centered scalar field (temperature, pore pressure, potential, ...).
#[derive(Clone, Debug)]
pub struct ScalarField {
    /// Contiguous cell values indexed by [`MacGrid::c_idx`].
    pub data: Vec<f64>,
}

impl ScalarField {
    /// Allocate a scalar field filled with `value`.
    pub fn filled(grid: &MacGrid, value: f64) -> Self {
        Self {
            data: vec![value; grid.num_cells()],
        }
    }

    /// Allocate a zero-initialized scalar field.
    pub fn zeros(grid: &MacGrid) -> Self {
        Self::filled(grid, 0.0)
    }

    /// Fill all entries with `value`.
    pub fn fill(&mut self, value: f64) {
        self.data.fill(value);
    }

    /// Volume integral `sum_c data[c] * V_c`.
    pub fn integral(&self, grid: &MacGrid) -> f64 {
        let sum: f64 = self.data.iter().sum();
        sum * grid.cell_volume()
    }
}
