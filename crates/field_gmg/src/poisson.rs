//! Symmetric 3-level Geometric Multigrid Preconditioned Conjugate Gradient
//! (GMG-PCG) solver for the cell-centred Poisson equation `-lap(phi) = f`
//! (steady conduction, Darcy pore pressure, electrostatic potential, a
//! projection pressure) on a uniform Cartesian [`MacGrid`], and for its
//! variable-coefficient / implicit-step form
//! `sigma phi - div(beta grad phi) = f` with a positive face coefficient `beta`
//! and a non-negative cell diagonal `sigma`
//! ([`GmgPcgSolver::with_coefficients`]).
//!
//! ## Symmetry guarantee for PCG
//!
//! Preconditioned Conjugate Gradient requires a symmetric positive (semi-)definite
//! preconditioner `M^{-1}`. This solver constructs `M^{-1}` as a strictly symmetric
//! up-to-3-level V-cycle:
//!
//! - **Pre-smoothing:** `nu` sweeps of Red-then-Black Gauss-Seidel (or damped
//!   Jacobi on levels where a periodic axis has odd cell count > 1).
//! - **Restriction / Prolongation:** cell-centered 2:1 volume-average restriction
//!   `R = (1/2^d) P^T` paired with piecewise-constant injection `P`, so
//!   `P L_c^{-1} R` is algebraically symmetric whenever `L_c^{-1}` is symmetric.
//! - **Coarsest solve:** `coarse_sweeps` forward (Red->Black) sweeps followed by
//!   `coarse_sweeps` reverse (Black->Red) sweeps.
//! - **Post-smoothing:** `nu` sweeps of Black-then-Red Gauss-Seidel (exact
//!   transpose of pre-smoothing).
//!
//! ## Coarse-level Rayon barrier avoidance
//!
//! Rayon fork-join barriers dominate wall time on small multigrid levels. Any
//! level with fewer than [`PARALLEL_CELL_THRESHOLD`] (`65_536`) cells executes
//! purely serially without dispatching to Rayon.

use crate::bc::PoissonBc;
use crate::grid::MacGrid;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Cell-count threshold below which multigrid levels and vector kernels run
/// serially to avoid Rayon fork-join barrier overhead on coarse grids.
pub const PARALLEL_CELL_THRESHOLD: usize = 65_536;

/// Configuration for the symmetric 3-level GMG-PCG Poisson solver.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct GmgPcgConfig {
    /// Maximum number of multigrid levels (default `3`, clamped to `>= 1`).
    pub max_levels: usize,
    /// Number of pre- and post-smoothing sweeps per V-cycle level (default `2`).
    pub smooth_sweeps: usize,
    /// Number of symmetric forward+backward sweep pairs on the coarsest level (default `16`).
    pub coarse_sweeps: usize,
    /// Relative residual tolerance `||r||_2 / ||b||_2` (default `1e-10`).
    pub rtol: f64,
    /// Absolute residual tolerance `||r||_2` (default `1e-13`).
    pub atol: f64,
    /// Maximum PCG iterations (default `200`).
    pub max_iters: usize,
    /// Cell-count threshold for Rayon parallelization (default [`PARALLEL_CELL_THRESHOLD`]).
    pub parallel_threshold: usize,
}

impl Default for GmgPcgConfig {
    fn default() -> Self {
        Self {
            max_levels: 3,
            smooth_sweeps: 2,
            coarse_sweeps: 16,
            rtol: 1e-10,
            atol: 1e-13,
            max_iters: 200,
            parallel_threshold: PARALLEL_CELL_THRESHOLD,
        }
    }
}

/// Convergence diagnostics returned by [`GmgPcgSolver::solve`].
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SolveStats {
    /// Number of PCG iterations performed.
    pub iterations: usize,
    /// Initial Euclidean residual norm `||r_0||_2`.
    pub initial_residual: f64,
    /// Final Euclidean residual norm `||r_k||_2`.
    pub final_residual: f64,
    /// Whether the requested `rtol` or `atol` was reached within `max_iters`.
    pub converged: bool,
}

/// Per-level operator coefficients of `sigma phi - div(beta grad phi)`, stored
/// as *face weights* `w = beta_face / h^2` (so the constant-coefficient
/// Laplacian is `w = 1 / h^2` on every face) plus a cell-wise non-negative
/// diagonal `sigma`.
#[derive(Clone, Debug)]
struct Coefs {
    /// x-face weights, `(nx + 1) * ny * nz`, indexed like [`MacGrid::u_idx`].
    wx: Vec<f64>,
    /// y-face weights, `nx * (ny + 1) * nz`, indexed like [`MacGrid::v_idx`].
    wy: Vec<f64>,
    /// z-face weights, `nx * ny * (nz + 1)`, indexed like [`MacGrid::w_idx`].
    wz: Vec<f64>,
    /// Cell diagonal shift `sigma >= 0`, `nx * ny * nz`.
    sigma: Vec<f64>,
}

impl Coefs {
    /// Constant unit-`beta`, zero-`sigma` coefficients for spacing `(dx, dy, dz)`.
    fn laplacian(nx: usize, ny: usize, nz: usize, dx: f64, dy: f64, dz: f64) -> Self {
        let inv_dz2 = if nz > 1 { 1.0 / (dz * dz) } else { 0.0 };
        Self {
            wx: vec![1.0 / (dx * dx); (nx + 1) * ny * nz],
            wy: vec![1.0 / (dy * dy); nx * (ny + 1) * nz],
            wz: vec![inv_dz2; nx * ny * (nz + 1)],
            sigma: vec![0.0; nx * ny * nz],
        }
    }
}

#[derive(Clone, Debug)]
struct MgLevel {
    nx: usize,
    ny: usize,
    nz: usize,
    dx: f64,
    dy: f64,
    dz: f64,
    coefs: Coefs,
    bcs: [PoissonBc; 6],
    /// Whether Red-Black Gauss-Seidel is valid and symmetric at this level.
    use_rbgs: bool,
    /// Coarsening factor from this level to the next coarser level (1 or 2 per axis).
    coarsen_factor: [usize; 3],
    /// Pre-allocated solution buffer for V-cycle.
    x: Vec<f64>,
    /// Pre-allocated RHS buffer for V-cycle.
    b: Vec<f64>,
    /// Pre-allocated residual / Jacobi scratch buffer.
    r: Vec<f64>,
}

impl MgLevel {
    fn new(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f64,
        dy: f64,
        dz: f64,
        bcs: [PoissonBc; 6],
    ) -> Self {
        let n = nx * ny * nz;
        let odd_periodic_x = bcs[0] == PoissonBc::Periodic && nx > 1 && !nx.is_multiple_of(2);
        let odd_periodic_y = bcs[2] == PoissonBc::Periodic && ny > 1 && !ny.is_multiple_of(2);
        let odd_periodic_z = bcs[4] == PoissonBc::Periodic && nz > 1 && !nz.is_multiple_of(2);
        let use_rbgs = !(odd_periodic_x || odd_periodic_y || odd_periodic_z);
        Self {
            nx,
            ny,
            nz,
            dx,
            dy,
            dz,
            coefs: Coefs::laplacian(nx, ny, nz, dx, dy, dz),
            bcs,
            use_rbgs,
            coarsen_factor: [1, 1, 1],
            x: vec![0.0; n],
            b: vec![0.0; n],
            r: vec![0.0; n],
        }
    }

    #[inline]
    fn num_cells(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[inline]
    fn stencil(&self, x: &[f64], i: usize, j: usize, k: usize) -> (f64, f64) {
        stencil_raw(self.nx, self.ny, self.nz, &self.coefs, self.bcs, x, i, j, k)
    }

    /// Compute `out = L x`.
    fn apply_l(&self, x: &[f64], out: &mut [f64], parallel_threshold: usize) {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let slab = nx * ny;
        if self.num_cells() >= parallel_threshold && nz > 1 {
            out.par_chunks_mut(slab).enumerate().for_each(|(k, out_k)| {
                for j in 0..ny {
                    let row = j * nx;
                    for i in 0..nx {
                        let (diag, nb) = self.stencil(x, i, j, k);
                        out_k[row + i] = diag * x[k * slab + row + i] - nb;
                    }
                }
            });
        } else {
            for k in 0..nz {
                for j in 0..ny {
                    let base = (k * ny + j) * nx;
                    for i in 0..nx {
                        let (diag, nb) = self.stencil(x, i, j, k);
                        out[base + i] = diag * x[base + i] - nb;
                    }
                }
            }
        }
    }

    /// Compute residual `self.r = self.b - L self.x`.
    fn compute_residual(&mut self, parallel_threshold: usize) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let slab = nx * ny;
        let bcs = self.bcs;
        let coefs = &self.coefs;
        let x = &self.x;
        let b = &self.b;
        let r = &mut self.r;

        if nx * ny * nz >= parallel_threshold && nz > 1 {
            r.par_chunks_mut(slab).enumerate().for_each(|(k, r_k)| {
                for j in 0..ny {
                    let row = j * nx;
                    for i in 0..nx {
                        let (diag, nb) = stencil_raw(nx, ny, nz, coefs, bcs, x, i, j, k);
                        let c = k * slab + row + i;
                        r_k[row + i] = b[c] - (diag * x[c] - nb);
                    }
                }
            });
        } else {
            for k in 0..nz {
                for j in 0..ny {
                    let base = (k * ny + j) * nx;
                    for i in 0..nx {
                        let (diag, nb) = stencil_raw(nx, ny, nz, coefs, bcs, x, i, j, k);
                        let c = base + i;
                        r[c] = b[c] - (diag * x[c] - nb);
                    }
                }
            }
        }
    }

    /// Single color sweep of Red-Black Gauss-Seidel (`color` is `0` for Red, `1` for Black).
    fn rbgs_color(&mut self, color: usize, parallel_threshold: usize) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let slab = nx * ny;
        let bcs = self.bcs;

        if nx * ny * nz >= parallel_threshold && nz > 1 {
            // Cells of `color` read only neighbours of `1 - color`, so the new
            // values are computed into `r` in parallel and copied back: safe Rust,
            // and bitwise identical to the serial sweep.
            let coefs = &self.coefs;
            let x_ref: &[f64] = &self.x;
            let b_ref: &[f64] = &self.b;
            let r_mut: &mut [f64] = &mut self.r;
            r_mut.par_chunks_mut(slab).enumerate().for_each(|(k, r_k)| {
                for j in 0..ny {
                    let row = j * nx;
                    let mut i = (color + j + k) & 1;
                    while i < nx {
                        let (diag, nb) = stencil_raw(nx, ny, nz, coefs, bcs, x_ref, i, j, k);
                        if diag > 0.0 {
                            r_k[row + i] = (b_ref[k * slab + row + i] + nb) / diag;
                        } else {
                            r_k[row + i] = x_ref[k * slab + row + i];
                        }
                        i += 2;
                    }
                }
            });
            let r_ref: &[f64] = &self.r;
            self.x
                .par_chunks_mut(slab)
                .enumerate()
                .for_each(|(k, x_k)| {
                    for j in 0..ny {
                        let row = j * nx;
                        let mut i = (color + j + k) & 1;
                        while i < nx {
                            x_k[row + i] = r_ref[k * slab + row + i];
                            i += 2;
                        }
                    }
                });
        } else {
            for k in 0..nz {
                for j in 0..ny {
                    let base = (k * ny + j) * nx;
                    let mut i = (color + j + k) & 1;
                    while i < nx {
                        let (diag, nb) =
                            stencil_raw(nx, ny, nz, &self.coefs, bcs, &self.x, i, j, k);
                        if diag > 0.0 {
                            self.x[base + i] = (self.b[base + i] + nb) / diag;
                        }
                        i += 2;
                    }
                }
            }
        }
    }

    /// Damped Jacobi sweep (fallback when a periodic axis has odd size > 1).
    fn jacobi_sweep(&mut self, omega: f64, parallel_threshold: usize) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let slab = nx * ny;
        let bcs = self.bcs;
        let coefs = &self.coefs;
        let x_ref = &self.x;
        let b_ref = &self.b;

        if nx * ny * nz >= parallel_threshold && nz > 1 {
            self.r
                .par_chunks_mut(slab)
                .enumerate()
                .for_each(|(k, r_k)| {
                    for j in 0..ny {
                        let row = j * nx;
                        for i in 0..nx {
                            let c = k * slab + row + i;
                            let (diag, nb) = stencil_raw(nx, ny, nz, coefs, bcs, x_ref, i, j, k);
                            if diag > 0.0 {
                                r_k[row + i] =
                                    (1.0 - omega) * x_ref[c] + omega * (b_ref[c] + nb) / diag;
                            } else {
                                r_k[row + i] = x_ref[c];
                            }
                        }
                    }
                });
        } else {
            for k in 0..nz {
                for j in 0..ny {
                    let base = (k * ny + j) * nx;
                    for i in 0..nx {
                        let c = base + i;
                        let (diag, nb) = stencil_raw(nx, ny, nz, coefs, bcs, x_ref, i, j, k);
                        if diag > 0.0 {
                            self.r[c] = (1.0 - omega) * x_ref[c] + omega * (b_ref[c] + nb) / diag;
                        } else {
                            self.r[c] = x_ref[c];
                        }
                    }
                }
            }
        }
        self.x.copy_from_slice(&self.r);
    }

    fn smooth_forward(&mut self, sweeps: usize, parallel_threshold: usize) {
        if self.use_rbgs {
            for _ in 0..sweeps {
                self.rbgs_color(0, parallel_threshold);
                self.rbgs_color(1, parallel_threshold);
            }
        } else {
            for _ in 0..sweeps {
                self.jacobi_sweep(2.0 / 3.0, parallel_threshold);
            }
        }
    }

    fn smooth_backward(&mut self, sweeps: usize, parallel_threshold: usize) {
        if self.use_rbgs {
            for _ in 0..sweeps {
                self.rbgs_color(1, parallel_threshold);
                self.rbgs_color(0, parallel_threshold);
            }
        } else {
            for _ in 0..sweeps {
                self.jacobi_sweep(2.0 / 3.0, parallel_threshold);
            }
        }
    }
}

/// Re-discretise the fine level's coefficients on the next coarser level.
///
/// A coarse face coincides with `f_t1 * f_t2` fine faces (the tangential
/// block); its `beta` is their arithmetic mean, and its weight is that `beta`
/// over the coarse spacing squared, i.e. `mean(w_fine) / f_n^2` where `f_n` is
/// the coarsening factor normal to the face. `sigma` is volume-averaged, which
/// is exactly the Galerkin product `R diag(sigma) P` for this `R`, `P` pair.
/// Every coarse operator is again a symmetric two-point-flux operator, so the
/// V-cycle stays symmetric for any positive `beta`.
fn coarsen_coefs(fine: &MgLevel, coarse: &mut MgLevel) {
    let [fx, fy, fz] = fine.coarsen_factor;
    let (fnx, fny) = (fine.nx, fine.ny);
    let (cnx, cny, cnz) = (coarse.nx, coarse.ny, coarse.nz);
    let f = &fine.coefs;
    let c = &mut coarse.coefs;

    // x faces: coarse (I, J, K) <- fine (fx*I, J*fy+dj, K*fz+dk)
    let sx = 1.0 / ((fy * fz) as f64 * (fx * fx) as f64);
    for ck in 0..cnz {
        for cj in 0..cny {
            for ci in 0..=cnx {
                let mut sum = 0.0;
                for dk in 0..fz {
                    for dj in 0..fy {
                        let (fi, fj, fk) = (ci * fx, cj * fy + dj, ck * fz + dk);
                        sum += f.wx[(fk * fny + fj) * (fnx + 1) + fi];
                    }
                }
                c.wx[(ck * cny + cj) * (cnx + 1) + ci] = sum * sx;
            }
        }
    }
    // y faces: coarse (I, J, K) <- fine (I*fx+di, fy*J, K*fz+dk)
    let sy = 1.0 / ((fx * fz) as f64 * (fy * fy) as f64);
    for ck in 0..cnz {
        for cj in 0..=cny {
            for ci in 0..cnx {
                let mut sum = 0.0;
                for dk in 0..fz {
                    for di in 0..fx {
                        let (fi, fj, fk) = (ci * fx + di, cj * fy, ck * fz + dk);
                        sum += f.wy[(fk * (fny + 1) + fj) * fnx + fi];
                    }
                }
                c.wy[(ck * (cny + 1) + cj) * cnx + ci] = sum * sy;
            }
        }
    }
    // z faces: coarse (I, J, K) <- fine (I*fx+di, J*fy+dj, fz*K)
    let sz = 1.0 / ((fx * fy) as f64 * (fz * fz) as f64);
    for ck in 0..=cnz {
        for cj in 0..cny {
            for ci in 0..cnx {
                let mut sum = 0.0;
                for dj in 0..fy {
                    for di in 0..fx {
                        let (fi, fj, fk) = (ci * fx + di, cj * fy + dj, ck * fz);
                        sum += f.wz[(fk * fny + fj) * fnx + fi];
                    }
                }
                c.wz[(ck * cny + cj) * cnx + ci] = sum * sz;
            }
        }
    }
    // sigma: volume average
    let inv = 1.0 / (fx * fy * fz) as f64;
    for ck in 0..cnz {
        for cj in 0..cny {
            for ci in 0..cnx {
                let mut sum = 0.0;
                for dk in 0..fz {
                    for dj in 0..fy {
                        for di in 0..fx {
                            let (fi, fj, fk) = (ci * fx + di, cj * fy + dj, ck * fz + dk);
                            sum += f.sigma[(fk * fny + fj) * fnx + fi];
                        }
                    }
                }
                c.sigma[(ck * cny + cj) * cnx + ci] = sum * inv;
            }
        }
    }
}

/// Two-point-flux stencil of `sigma phi - div(beta grad phi)`:
/// `(L x)_c = diag * x_c - nb`.
///
/// On a periodic axis the wrap-around face is face index `0` for both cells it
/// couples (face index `n` is ignored), so the operator stays symmetric.
#[inline]
#[allow(clippy::too_many_arguments)]
fn stencil_raw(
    nx: usize,
    ny: usize,
    nz: usize,
    coefs: &Coefs,
    bcs: [PoissonBc; 6],
    x: &[f64],
    i: usize,
    j: usize,
    k: usize,
) -> (f64, f64) {
    let idx = |ii: usize, jj: usize, kk: usize| (kk * ny + jj) * nx + ii;
    let xf = |ii: usize, jj: usize, kk: usize| (kk * ny + jj) * (nx + 1) + ii;
    let yf = |ii: usize, jj: usize, kk: usize| (kk * (ny + 1) + jj) * nx + ii;
    let zf = |ii: usize, jj: usize, kk: usize| (kk * ny + jj) * nx + ii;
    let (wx, wy, wz) = (&coefs.wx, &coefs.wy, &coefs.wz);
    let mut diag = coefs.sigma[idx(i, j, k)];
    let mut nb = 0.0;

    if i > 0 {
        let w = wx[xf(i, j, k)];
        diag += w;
        nb += w * x[idx(i - 1, j, k)];
    } else {
        match bcs[0] {
            PoissonBc::Periodic if nx > 1 => {
                let w = wx[xf(0, j, k)];
                diag += w;
                nb += w * x[idx(nx - 1, j, k)];
            }
            PoissonBc::DirichletZero => diag += 2.0 * wx[xf(0, j, k)],
            PoissonBc::NeumannZero | PoissonBc::Periodic => {}
        }
    }

    if i + 1 < nx {
        let w = wx[xf(i + 1, j, k)];
        diag += w;
        nb += w * x[idx(i + 1, j, k)];
    } else {
        match bcs[1] {
            PoissonBc::Periodic if nx > 1 => {
                let w = wx[xf(0, j, k)];
                diag += w;
                nb += w * x[idx(0, j, k)];
            }
            PoissonBc::DirichletZero => diag += 2.0 * wx[xf(nx, j, k)],
            PoissonBc::NeumannZero | PoissonBc::Periodic => {}
        }
    }

    if j > 0 {
        let w = wy[yf(i, j, k)];
        diag += w;
        nb += w * x[idx(i, j - 1, k)];
    } else {
        match bcs[2] {
            PoissonBc::Periodic if ny > 1 => {
                let w = wy[yf(i, 0, k)];
                diag += w;
                nb += w * x[idx(i, ny - 1, k)];
            }
            PoissonBc::DirichletZero => diag += 2.0 * wy[yf(i, 0, k)],
            PoissonBc::NeumannZero | PoissonBc::Periodic => {}
        }
    }

    if j + 1 < ny {
        let w = wy[yf(i, j + 1, k)];
        diag += w;
        nb += w * x[idx(i, j + 1, k)];
    } else {
        match bcs[3] {
            PoissonBc::Periodic if ny > 1 => {
                let w = wy[yf(i, 0, k)];
                diag += w;
                nb += w * x[idx(i, 0, k)];
            }
            PoissonBc::DirichletZero => diag += 2.0 * wy[yf(i, ny, k)],
            PoissonBc::NeumannZero | PoissonBc::Periodic => {}
        }
    }

    if nz > 1 {
        if k > 0 {
            let w = wz[zf(i, j, k)];
            diag += w;
            nb += w * x[idx(i, j, k - 1)];
        } else {
            match bcs[4] {
                PoissonBc::Periodic => {
                    let w = wz[zf(i, j, 0)];
                    diag += w;
                    nb += w * x[idx(i, j, nz - 1)];
                }
                PoissonBc::DirichletZero => diag += 2.0 * wz[zf(i, j, 0)],
                PoissonBc::NeumannZero => {}
            }
        }
        if k + 1 < nz {
            let w = wz[zf(i, j, k + 1)];
            diag += w;
            nb += w * x[idx(i, j, k + 1)];
        } else {
            match bcs[5] {
                PoissonBc::Periodic => {
                    let w = wz[zf(i, j, 0)];
                    diag += w;
                    nb += w * x[idx(i, j, 0)];
                }
                PoissonBc::DirichletZero => diag += 2.0 * wz[zf(i, j, nz)],
                PoissonBc::NeumannZero => {}
            }
        }
    }

    (diag, nb)
}

/// Symmetric 3-level GMG-PCG Poisson solver with pre-allocated buffers.
#[derive(Clone, Debug)]
pub struct GmgPcgSolver {
    config: GmgPcgConfig,
    levels: Vec<MgLevel>,
    singular: bool,
    // PCG scratch buffers (fine level)
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
}

impl GmgPcgSolver {
    /// Build a symmetric GMG-PCG solver hierarchy for `grid` and operator boundary types `bcs`
    /// (order `[XMin, XMax, YMin, YMax, ZMin, ZMax]`).
    pub fn new(grid: &MacGrid, bcs: [PoissonBc; 6], config: GmgPcgConfig) -> Self {
        let max_levels = config.max_levels.max(1);
        let mut levels = Vec::with_capacity(max_levels);
        levels.push(MgLevel::new(
            grid.nx, grid.ny, grid.nz, grid.dx, grid.dy, grid.dz, bcs,
        ));

        while levels.len() < max_levels {
            let prev = levels.last().unwrap();
            let fx = if prev.nx >= 4 && prev.nx % 2 == 0 {
                2
            } else {
                1
            };
            let fy = if prev.ny >= 4 && prev.ny % 2 == 0 {
                2
            } else {
                1
            };
            let fz = if prev.nz >= 4 && prev.nz % 2 == 0 {
                2
            } else {
                1
            };
            if fx == 1 && fy == 1 && fz == 1 {
                break;
            }
            let cnx = prev.nx / fx;
            let cny = prev.ny / fy;
            let cnz = prev.nz / fz;
            let cdx = prev.dx * fx as f64;
            let cdy = prev.dy * fy as f64;
            let cdz = prev.dz * fz as f64;
            levels.last_mut().unwrap().coarsen_factor = [fx, fy, fz];
            levels.push(MgLevel::new(cnx, cny, cnz, cdx, cdy, cdz, bcs));
        }

        let singular = crate::bc::is_singular(&bcs);
        let n = grid.num_cells();

        Self {
            config,
            levels,
            singular,
            r: vec![0.0; n],
            z: vec![0.0; n],
            p: vec![0.0; n],
            ap: vec![0.0; n],
        }
    }

    /// Build the solver for the variable-coefficient operator
    /// `L phi = sigma phi - div(beta grad phi)` (cell-centred, two-point flux).
    ///
    /// - `beta` is the **face** coefficient (a conductivity, a Darcy mobility
    ///   `K / mu`, a permittivity), one positive value per staggered face, laid
    ///   out exactly like a [`FaceField`](crate::FaceField) on `grid`. How a
    ///   cell-wise property becomes a face value is the consumer's choice; the
    ///   distance-weighted harmonic mean of the two cells is the one that keeps
    ///   the flux continuous across a material jump. On a domain-boundary face
    ///   the value is the boundary conductance used by the Dirichlet closure.
    ///   On a periodic axis the face at index `0` is the wrap-around face and
    ///   the face at index `n` is ignored.
    /// - `sigma` (optional) is a non-negative per-cell diagonal, e.g.
    ///   `rho c_p / (theta dt)` for an implicit conduction step. Any positive
    ///   entry makes the operator non-singular even without a Dirichlet face.
    ///
    /// Boundary data: both lifts are linear in their data, so the same calls
    /// work with scaled data. Pass [`add_dirichlet_lift`](crate::add_dirichlet_lift)
    /// `beta_face * g_D`, and [`add_neumann_lift`](crate::add_neumann_lift)
    /// `beta_face * dphi/dn` (outward), which for conduction is the inward heat
    /// flux per unit area `q_in`.
    ///
    /// # Panics
    /// If a buffer has the wrong length, or any `beta` is not finite and `> 0`,
    /// or any `sigma` is not finite and `>= 0`.
    pub fn with_coefficients(
        grid: &MacGrid,
        bcs: [PoissonBc; 6],
        config: GmgPcgConfig,
        beta: &crate::FaceField,
        sigma: Option<&[f64]>,
    ) -> Self {
        let mut s = Self::new(grid, bcs, config);
        s.set_coefficients(beta, sigma);
        s
    }

    /// Replace the operator coefficients in place (no reallocation), e.g. after
    /// re-freezing temperature-dependent properties in a Picard loop. Same
    /// contract as [`Self::with_coefficients`].
    pub fn set_coefficients(&mut self, beta: &crate::FaceField, sigma: Option<&[f64]>) {
        let l0 = &mut self.levels[0];
        let (nx, ny, nz) = (l0.nx, l0.ny, l0.nz);
        assert_eq!(beta.u.len(), (nx + 1) * ny * nz, "beta.u length");
        assert_eq!(beta.v.len(), nx * (ny + 1) * nz, "beta.v length");
        assert_eq!(beta.w.len(), nx * ny * (nz + 1), "beta.w length");
        let ok = |v: &f64| v.is_finite() && *v > 0.0;
        assert!(
            beta.u.iter().all(ok) && beta.v.iter().all(ok) && beta.w.iter().all(ok),
            "beta must be finite and > 0 on every face"
        );
        let (ix, iy) = (1.0 / (l0.dx * l0.dx), 1.0 / (l0.dy * l0.dy));
        let iz = if nz > 1 { 1.0 / (l0.dz * l0.dz) } else { 0.0 };
        for (w, b) in l0.coefs.wx.iter_mut().zip(&beta.u) {
            *w = b * ix;
        }
        for (w, b) in l0.coefs.wy.iter_mut().zip(&beta.v) {
            *w = b * iy;
        }
        for (w, b) in l0.coefs.wz.iter_mut().zip(&beta.w) {
            *w = b * iz;
        }
        let mut any_sigma = false;
        match sigma {
            Some(sg) => {
                assert_eq!(sg.len(), nx * ny * nz, "sigma length");
                assert!(
                    sg.iter().all(|v| v.is_finite() && *v >= 0.0),
                    "sigma must be finite and >= 0"
                );
                any_sigma = sg.iter().any(|v| *v > 0.0);
                l0.coefs.sigma.copy_from_slice(sg);
            }
            None => l0.coefs.sigma.fill(0.0),
        }
        for lvl in 1..self.levels.len() {
            let (left, right) = self.levels.split_at_mut(lvl);
            coarsen_coefs(&left[lvl - 1], &mut right[0]);
        }
        self.singular = crate::bc::is_singular(&self.levels[0].bcs) && !any_sigma;
    }

    /// Whether the operator has a constant null space (no Dirichlet face and no
    /// positive `sigma`); [`Self::solve`] then returns the zero-mean solution.
    pub fn is_singular(&self) -> bool {
        self.singular
    }

    /// Number of active geometric multigrid levels (`1..=config.max_levels`).
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Cell count on level `lvl` (`0` is finest).
    pub fn level_num_cells(&self, lvl: usize) -> usize {
        self.levels[lvl].num_cells()
    }

    /// Whether level `lvl` runs in parallel with Rayon (`num_cells >= parallel_threshold`).
    pub fn level_is_parallel(&self, lvl: usize) -> bool {
        let l = &self.levels[lvl];
        l.num_cells() >= self.config.parallel_threshold && l.nz > 1
    }

    /// Apply the fine-level discrete negative Laplacian `out = L x`.
    pub fn apply_operator(&self, x: &[f64], out: &mut [f64]) {
        self.levels[0].apply_l(x, out, self.config.parallel_threshold);
    }

    /// Apply one symmetric V-cycle preconditioner sweep `out = M^{-1} rhs`.
    pub fn apply_preconditioner(&mut self, rhs: &[f64], out: &mut [f64]) {
        self.levels[0].b.copy_from_slice(rhs);
        self.levels[0].x.fill(0.0);
        self.vcycle(0);
        out.copy_from_slice(&self.levels[0].x);
        if self.singular {
            subtract_mean(out);
        }
    }

    fn vcycle(&mut self, lvl: usize) {
        let n_levels = self.levels.len();
        let thresh = self.config.parallel_threshold;

        if lvl + 1 == n_levels {
            // Symmetric coarsest-level solve: forward then backward sweeps
            let cs = self.config.coarse_sweeps;
            self.levels[lvl].smooth_forward(cs, thresh);
            self.levels[lvl].smooth_backward(cs, thresh);
            return;
        }

        // Pre-smooth (forward)
        self.levels[lvl].smooth_forward(self.config.smooth_sweeps, thresh);

        // Residual on fine level
        self.levels[lvl].compute_residual(thresh);

        // Restrict fine residual -> coarse RHS
        {
            let (left, right) = self.levels.split_at_mut(lvl + 1);
            let fine = &left[lvl];
            let coarse = &mut right[0];
            restrict_avg(fine, coarse, thresh);
            coarse.x.fill(0.0);
        }

        // Recurse
        self.vcycle(lvl + 1);

        // Prolong coarse correction -> fine solution
        {
            let (left, right) = self.levels.split_at_mut(lvl + 1);
            let fine = &mut left[lvl];
            let coarse = &right[0];
            prolong_add(coarse, fine, thresh);
        }

        // Post-smooth (backward, exact transpose of pre-smooth)
        self.levels[lvl].smooth_backward(self.config.smooth_sweeps, thresh);
    }

    /// Solve `L x = rhs` in-place starting from initial guess `x`.
    ///
    /// For singular (all-Neumann / all-Periodic) systems, the constant nullspace
    /// is projected out of `rhs` and `x` so PCG converges cleanly.
    pub fn solve(&mut self, rhs: &[f64], x: &mut [f64]) -> SolveStats {
        let n = self.levels[0].num_cells();
        debug_assert_eq!(rhs.len(), n);
        debug_assert_eq!(x.len(), n);

        // Project RHS onto range(L) if singular
        let rhs_mean = if self.singular {
            rhs.iter().sum::<f64>() / n as f64
        } else {
            0.0
        };

        // Compute initial residual r = (rhs - rhs_mean) - L x
        self.levels[0].apply_l(x, &mut self.ap, self.config.parallel_threshold);
        let mut rhs_norm2 = 0.0;
        let mut r_norm2 = 0.0;
        for ((r, &b), &ap) in self.r.iter_mut().zip(rhs).zip(&self.ap) {
            let bi = b - rhs_mean;
            let ri = bi - ap;
            *r = ri;
            rhs_norm2 += bi * bi;
            r_norm2 += ri * ri;
        }

        let initial_residual = r_norm2.sqrt();
        let rhs_norm = rhs_norm2.sqrt();
        let tol = self.config.atol.max(self.config.rtol * rhs_norm);

        if initial_residual <= tol {
            if self.singular {
                subtract_mean(x);
            }
            return SolveStats {
                iterations: 0,
                initial_residual,
                final_residual: initial_residual,
                converged: true,
            };
        }

        // z = M^{-1} r
        self.levels[0].b.copy_from_slice(&self.r);
        self.levels[0].x.fill(0.0);
        self.vcycle(0);
        self.z.copy_from_slice(&self.levels[0].x);
        if self.singular {
            subtract_mean(&mut self.z);
        }

        self.p.copy_from_slice(&self.z);
        let mut rz = dot(&self.r, &self.z);

        let mut final_residual = initial_residual;
        let mut converged = false;
        let mut iters = 0;

        for iter in 1..=self.config.max_iters {
            iters = iter;
            self.levels[0].apply_l(&self.p, &mut self.ap, self.config.parallel_threshold);
            let pap = dot(&self.p, &self.ap);
            if pap <= 1e-300 {
                break;
            }
            let alpha = rz / pap;

            let mut r2 = 0.0;
            for (((xi, r), &p), &ap) in x
                .iter_mut()
                .zip(self.r.iter_mut())
                .zip(&self.p)
                .zip(&self.ap)
            {
                *xi += alpha * p;
                let ri = *r - alpha * ap;
                *r = ri;
                r2 += ri * ri;
            }
            final_residual = r2.sqrt();

            if final_residual <= tol {
                converged = true;
                break;
            }

            // Precondition new residual
            self.levels[0].b.copy_from_slice(&self.r);
            self.levels[0].x.fill(0.0);
            self.vcycle(0);
            self.z.copy_from_slice(&self.levels[0].x);
            if self.singular {
                subtract_mean(&mut self.z);
            }

            let rz_new = dot(&self.r, &self.z);
            if rz.abs() <= 1e-300 {
                break;
            }
            let beta = rz_new / rz;
            rz = rz_new;

            for i in 0..n {
                self.p[i] = self.z[i] + beta * self.p[i];
            }
        }

        if self.singular {
            subtract_mean(x);
        }

        SolveStats {
            iterations: iters,
            initial_residual,
            final_residual,
            converged,
        }
    }
}

/// Cell-centered 2:1 volume-average restriction `coarse.b = (1 / (fx*fy*fz)) sum(fine.r)`.
fn restrict_avg(fine: &MgLevel, coarse: &mut MgLevel, parallel_threshold: usize) {
    let [fx, fy, fz] = fine.coarsen_factor;
    let inv_count = 1.0 / (fx * fy * fz) as f64;
    let cnx = coarse.nx;
    let cny = coarse.ny;
    let cnz = coarse.nz;
    let cslab = cnx * cny;
    let fnx = fine.nx;
    let fny = fine.ny;
    let fr = &fine.r;

    if coarse.num_cells() >= parallel_threshold && cnz > 1 {
        coarse
            .b
            .par_chunks_mut(cslab)
            .enumerate()
            .for_each(|(ck, cb_k)| {
                for cj in 0..cny {
                    let row = cj * cnx;
                    for ci in 0..cnx {
                        let mut sum = 0.0;
                        for dk in 0..fz {
                            let fk = ck * fz + dk;
                            for dj in 0..fy {
                                let fj = cj * fy + dj;
                                let fbase = (fk * fny + fj) * fnx + ci * fx;
                                for di in 0..fx {
                                    sum += fr[fbase + di];
                                }
                            }
                        }
                        cb_k[row + ci] = sum * inv_count;
                    }
                }
            });
    } else {
        for ck in 0..cnz {
            for cj in 0..cny {
                let cbase = (ck * cny + cj) * cnx;
                for ci in 0..cnx {
                    let mut sum = 0.0;
                    for dk in 0..fz {
                        let fk = ck * fz + dk;
                        for dj in 0..fy {
                            let fj = cj * fy + dj;
                            let fbase = (fk * fny + fj) * fnx + ci * fx;
                            for di in 0..fx {
                                sum += fr[fbase + di];
                            }
                        }
                    }
                    coarse.b[cbase + ci] = sum * inv_count;
                }
            }
        }
    }
}

/// Piecewise-constant prolongation `fine.x += P coarse.x` (exact transpose of `restrict_avg` up to constant `fx*fy*fz`).
fn prolong_add(coarse: &MgLevel, fine: &mut MgLevel, parallel_threshold: usize) {
    let [fx, fy, fz] = fine.coarsen_factor;
    let cnx = coarse.nx;
    let cny = coarse.ny;
    let fnx = fine.nx;
    let fny = fine.ny;
    let fnz = fine.nz;
    let fslab = fnx * fny;
    let cx = &coarse.x;

    if fine.num_cells() >= parallel_threshold && fnz > 1 {
        fine.x
            .par_chunks_mut(fslab)
            .enumerate()
            .for_each(|(fk, fx_k)| {
                let ck = fk / fz;
                for fj in 0..fny {
                    let cj = fj / fy;
                    let cbase = (ck * cny + cj) * cnx;
                    let frow = fj * fnx;
                    for fi in 0..fnx {
                        fx_k[frow + fi] += cx[cbase + fi / fx];
                    }
                }
            });
    } else {
        for fk in 0..fnz {
            let ck = fk / fz;
            for fj in 0..fny {
                let cj = fj / fy;
                let cbase = (ck * cny + cj) * cnx;
                let fbase = (fk * fny + fj) * fnx;
                for fi in 0..fnx {
                    fine.x[fbase + fi] += cx[cbase + fi / fx];
                }
            }
        }
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn subtract_mean(v: &mut [f64]) {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    for x in v.iter_mut() {
        *x -= mean;
    }
}
