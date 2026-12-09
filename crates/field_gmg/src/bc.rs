//! Boundary conditions for the cell-centred Poisson operator, and the helpers
//! that move non-homogeneous boundary data into the right-hand side.
//!
//! The operator assembled by [`crate::GmgPcgSolver`] only knows the *type* of
//! each domain face ([`PoissonBc`]); it is always the homogeneous operator. A
//! non-homogeneous problem
//!
//! ```text
//! -lap(phi) = f            in the box
//!       phi = g_D          on Dirichlet faces
//!  dphi/dn  = g_N          on Neumann faces (n = outward normal)
//! ```
//!
//! is solved by lifting the data into the right-hand side with
//! [`add_dirichlet_lift`] and [`add_neumann_lift`] and then calling
//! `solve(rhs, x)` on the homogeneous operator. The lift is the standard
//! ghost-cell closure of the two-point stencil: a Dirichlet face at distance
//! `h/2` from the cell centre uses `phi_ghost = 2 g_D - phi_0` (second order),
//! a Neumann face uses `phi_ghost = phi_0 + h g_N`.

use crate::grid::MacGrid;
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

impl FaceSide {
    /// All six sides in the order used by `[PoissonBc; 6]` arrays.
    pub const ALL: [FaceSide; 6] = [
        FaceSide::XMin,
        FaceSide::XMax,
        FaceSide::YMin,
        FaceSide::YMax,
        FaceSide::ZMin,
        FaceSide::ZMax,
    ];

    /// Index of this side in a `[PoissonBc; 6]` array.
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    /// Axis normal to this side (`0 = x`, `1 = y`, `2 = z`).
    #[inline]
    pub fn axis(self) -> usize {
        self.index() / 2
    }

    /// Whether this is the high side of its axis (outward normal `+e_axis`).
    #[inline]
    pub fn is_max(self) -> bool {
        self.index() % 2 == 1
    }
}

/// Type of the homogeneous Poisson operator on one domain face.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoissonBc {
    /// Periodic wrap across the axis (set both sides of the axis).
    Periodic,
    /// Neumann face: zero normal gradient in the operator; non-zero data is
    /// lifted with [`add_neumann_lift`]. An adiabatic wall, an impermeable wall.
    NeumannZero,
    /// Dirichlet face at distance `h/2` from the adjacent cell centre: zero in
    /// the operator; non-zero data is lifted with [`add_dirichlet_lift`].
    DirichletZero,
}

/// Whether the operator built from `bcs` has the constant nullspace (no
/// Dirichlet face, and no positive `sigma` for a solver built with
/// [`crate::GmgPcgSolver::with_coefficients`]), in which case the right-hand side must have zero mean for a
/// solution to exist and the solver projects the mean out.
#[inline]
pub fn is_singular(bcs: &[PoissonBc; 6]) -> bool {
    !bcs.contains(&PoissonBc::DirichletZero)
}

/// Spacing normal to `side`.
#[inline]
fn normal_spacing(grid: &MacGrid, side: FaceSide) -> f64 {
    match side.axis() {
        0 => grid.dx,
        1 => grid.dy,
        _ => grid.dz,
    }
}

/// Visit every cell adjacent to boundary `side`, passing the cell index and
/// the centre of the boundary face it touches.
pub fn for_each_boundary_cell<F>(grid: &MacGrid, side: FaceSide, mut f: F)
where
    F: FnMut(usize, [f64; 3]),
{
    let (nx, ny, nz) = (grid.nx, grid.ny, grid.nz);
    let axis = side.axis();
    let n_axis = [nx, ny, nz][axis];
    let fixed = if side.is_max() { n_axis - 1 } else { 0 };
    let h = normal_spacing(grid, side);
    let offset = if side.is_max() { 0.5 * h } else { -0.5 * h };
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let ijk = [i, j, k];
                if ijk[axis] != fixed {
                    continue;
                }
                let mut pos = grid.cell_center(i, j, k);
                pos[axis] += offset;
                f(grid.c_idx(i, j, k), pos);
            }
        }
    }
}

/// Add the Dirichlet lift `2 g_D(x_f) / h^2` to `rhs` on every cell adjacent to
/// `side`, so that solving the homogeneous operator with this `rhs` imposes
/// `phi = g_D` on that face. `side` must be [`PoissonBc::DirichletZero`] in the
/// operator.
pub fn add_dirichlet_lift<G>(grid: &MacGrid, side: FaceSide, g: G, rhs: &mut [f64])
where
    G: Fn([f64; 3]) -> f64,
{
    let h = normal_spacing(grid, side);
    let w = 2.0 / (h * h);
    for_each_boundary_cell(grid, side, |c, xf| rhs[c] += w * g(xf));
}

/// Add the Neumann lift `g_N(x_f) / h` to `rhs` on every cell adjacent to
/// `side`, where `g_N = dphi/dn` is the *outward* normal derivative. `side`
/// must be [`PoissonBc::NeumannZero`] in the operator. For a conduction or
/// Darcy problem `-k lap(phi) = s`, an inward boundary flux `q_in` (per unit
/// area) is `g_N = q_in / k`.
pub fn add_neumann_lift<G>(grid: &MacGrid, side: FaceSide, g: G, rhs: &mut [f64])
where
    G: Fn([f64; 3]) -> f64,
{
    let h = normal_spacing(grid, side);
    let w = 1.0 / h;
    for_each_boundary_cell(grid, side, |c, xf| rhs[c] += w * g(xf));
}
