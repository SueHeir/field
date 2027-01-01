//! The V-cycle: a geometric-multigrid solver written entirely *above* FIELD's
//! substrate seams.
//!
//! Everything grid-shaped comes from `field_core`:
//! [`MeshHierarchy`] supplies the levels, the
//! restriction and both prolongations (`prolong`, the piecewise-constant
//! conservative transfer under test, and `prolong_multilinear`, the
//! solver-grade one), each level's [`HaloPlan`](field_core::HaloPlan) supplies
//! the ghost exchange the smoother rides on, and
//! `matrixfree_laplacian::FvNegativeLaplacian` supplies `A`. This module adds
//! only the cycle and the two relaxation schemes.
//!
//! # Why both smoothers here are *exactly* rank invariant
//!
//! This is the property the rank gate checks, and it is a design constraint, not
//! an accident:
//!
//! - **Damped Jacobi** reads only the previous iterate, so each cell's update is
//!   the same arithmetic on the same values under any decomposition, provided the
//!   ghost band holds the owners' values. One halo exchange per sweep.
//! - **Red-black Gauss-Seidel** updates one colour from the *other* colour only
//!   (a 7-point stencil couples a cell to the opposite colour exclusively), so
//!   within a colour the update order does not matter. With a halo exchange
//!   **between** the two colour sweeps, every cell -- owned or ghost -- holds the
//!   same value a serial run would have, so RBGS is bitwise rank invariant too.
//!   Two halo exchanges per sweep. The colouring is by **global** index parity,
//!   which is what makes it decomposition independent; a local-parity colouring
//!   would flip colours at a rank seam and silently become a different operator.
//!
//! **Lexicographic Gauss-Seidel is deliberately absent.** Distributed
//! lexicographic GS is not the serial operator at all -- it degenerates to
//! block-Jacobi-over-GS, whose iterate history depends on the partition by
//! construction -- so it cannot be gated the way this benchmark gates, and
//! Briggs/Henson/McCormick's `GS` row (0.14 for V(1,1), full weighting + linear,
//! Table 4.2 p. 67) is therefore not a band anything here is measured against.
//! That is recorded as a weakness in the README rather than worked around.

use field_core::{
    halo_exchange_forward, CellVector, FvMesh, MeshHierarchy, StructuredMesh, Vector,
};
use grass_mpi::CommBackend;
use matrixfree_laplacian::{Boundary, FvNegativeLaplacian};

/// Briggs/Henson/McCormick, *A Multigrid Tutorial* 2nd ed., Chapter 2, **p. 21**:
/// requiring `lambda_{n/2}(R_omega) = -lambda_n(R_omega)`, "Solving this equation
/// for omega leads to the optimal value omega = 2/3." The same page (continuing
/// onto p. 22) gives the resulting smoothing factor: with omega = 2/3,
/// "|lambda_k| < 1/3 for all n/2 <= k <= n - 1 ... This damping factor for the
/// oscillatory modes ... is called the smoothing factor of the scheme." So both
/// the weight 2/3 and the smoothing factor 1/3 are read off p. 21; neither is
/// tuned here, and neither came from memory.
///
/// # This is the *one-dimensional* optimum, and the book has a second number
///
/// The derivation above is Chapter 2's, on the **one-dimensional** model problem.
/// Briggs' own Chapter 4 **Exercise 8(c), p. 70** redoes it in two dimensions for
/// the same weighted Jacobi scheme and lands somewhere else: *"Show that the
/// optimal smoothing factor is obtained with omega = 4/5 and that its value is
/// mu = |G(+-pi, +-pi)| = 0.6."* The text **never states which omega the Jacobi
/// rows of Table 4.2 were run at** -- the only omega it names anywhere near that
/// experiment is the 2/3 of the one-dimensional illustration on p. 61.
///
/// So the weight is the one genuinely under-determined input to this benchmark's
/// band. It is not resolved by assumption: `--omega` runs the Jacobi arms at
/// either value and the sweep reports both, so the band's sensitivity to the
/// ambiguity is **measured**. See `README.md`, "The Jacobi weight is the one
/// number the text does not pin down".
pub const JACOBI_OMEGA: f64 = 2.0 / 3.0;

/// Briggs/Henson/McCormick, Chapter 4 **Exercise 8(c), p. 70**: for the
/// *two-dimensional* weighted Jacobi scheme, "the optimal smoothing factor is
/// obtained with omega = 4/5 and ... its value is mu = |G(+-pi, +-pi)| = 0.6".
/// Model problem (4.8) is two-dimensional, so this is the other candidate for
/// what Table 4.2's Jacobi rows used. Transcribed, not recalled.
pub const JACOBI_OMEGA_2D: f64 = 4.0 / 5.0;

/// Which coarse-to-fine transfer the cycle uses. The *point* of the benchmark is
/// that this choice is what decides whether the textbook band is reachable.
///
/// Briggs/Henson/McCormick's Table 4.2 (p. 67) has interpolation columns for
/// **linear** and **cubic** and none for piecewise-constant: linear is the
/// lowest-order interpolation the book tabulates at all. What the same table does
/// show is what happens when the *restriction* is degraded to piecewise-constant
/// injection -- red-black Gauss-Seidel diverges at all three schedules and
/// weighted Jacobi diverges at (1,0) ("The dashes indicate divergent schemes") --
/// so the text's own evidence is that a cycle's fate is decided by the quality of
/// its transfer pair rather than by its smoother.
///
/// [`Prolongation::Injection`] is exactly what `MeshHierarchy::prolong` is, and is
/// therefore predicted, before any run, to miss the band;
/// [`Prolongation::Bilinear`] is the control that separates "the cycle is wrong"
/// from "the substrate's prolongation is the limit". Which of those two it is
/// changes what a consumer should do, so the benchmark measures both rather than
/// arguing from an order-counting rule it cannot cite a page for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prolongation {
    /// `MeshHierarchy::prolong`: every fine child copies its coarse parent.
    /// The substrate operator, and the thing under test.
    Injection,
    /// Cell-centred multilinear interpolation (3/4, 1/4 per refined axis):
    /// `MeshHierarchy::prolong_multilinear`, the substrate's solver-grade
    /// operator. It began life here, in the example, as the control this
    /// benchmark compared `prolong` against, and was promoted into `field_core`
    /// once the comparison showed `prolong` diverging. Needs the coarse
    /// correction's ghost band: a rank seam supplies it by halo exchange, a
    /// physical Dirichlet face by the mirror `u_ghost = -u_interior` (the error
    /// is zero on the boundary).
    Bilinear,
}

impl Prolongation {
    /// The name used in JSON and on the command line.
    pub fn tag(self) -> &'static str {
        match self {
            Prolongation::Injection => "injection",
            Prolongation::Bilinear => "bilinear",
        }
    }

    /// Parse a command-line tag.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "injection" => Some(Prolongation::Injection),
            "bilinear" => Some(Prolongation::Bilinear),
            _ => None,
        }
    }
}

/// Relaxation scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Smoother {
    /// Damped (weighted) Jacobi at [`JACOBI_OMEGA`].
    DampedJacobi,
    /// Red-black Gauss-Seidel, globally coloured, with a halo exchange between
    /// colours.
    RedBlackGaussSeidel,
}

impl Smoother {
    /// The name used in JSON and on the command line.
    pub fn tag(self) -> &'static str {
        match self {
            Smoother::DampedJacobi => "jacobi",
            Smoother::RedBlackGaussSeidel => "rbgs",
        }
    }

    /// Parse a command-line tag.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "jacobi" => Some(Smoother::DampedJacobi),
            "rbgs" => Some(Smoother::RedBlackGaussSeidel),
            _ => None,
        }
    }
}

/// Per-cell data a relaxation sweep needs, precomputed once per level.
struct Cells {
    /// Flat mesh index of each interior cell.
    idx: Vec<usize>,
    /// Raw (ghost-inclusive) index triple of each interior cell.
    raw: Vec<[usize; 3]>,
    /// Local interior index triple of each interior cell.
    loc: Vec<[usize; 3]>,
    /// `A_CC` for each interior cell.
    diag: Vec<f64>,
    /// Position in `idx` of the red cells (global parity 0) and the black ones.
    red: Vec<usize>,
    black: Vec<usize>,
}

/// One level of the solve: the operator, the precomputed cell lists, and the
/// scratch vectors the cycle needs on that level.
struct Level<'h> {
    op: FvNegativeLaplacian<'h>,
    cells: Cells,
    /// Current iterate, held as a [`CellVector`] so the per-sweep halo exchange
    /// is in place -- `CellVector::from_mesh` rescans the mesh, so allocating one
    /// per sweep would dominate the cost of the sweep itself.
    u: CellVector,
    /// Right-hand side.
    f: Vec<f64>,
    /// Scratch: residual on the way down, coarse-grid correction on the way up.
    scratch: Vec<f64>,
    /// Scratch for the Jacobi simultaneous update.
    jacobi: Vec<f64>,
    /// This level's global cell counts and this rank's cell offset into them --
    /// what locates a *physical* (as opposed to rank) boundary on this level.
    global: [usize; 3],
    offset: [usize; 3],
}

/// A V-cycle solver bound to one [`MeshHierarchy`].
pub struct VCycle<'h> {
    hierarchy: &'h MeshHierarchy,
    levels: Vec<Level<'h>>,
    smoother: Smoother,
    /// Coarse-to-fine transfer.
    pub prolongation: Prolongation,
    /// `(nu1, nu2)`: pre- and post-correction sweeps per level.
    pub schedule: (usize, usize),
    /// Relaxation sweeps used as the coarsest-level solve.
    pub coarse_sweeps: usize,
    /// Weight for damped Jacobi. [`JACOBI_OMEGA`] (Briggs p. 21, the 1-D
    /// optimum) by default; [`JACOBI_OMEGA_2D`] (his Exercise 8(c) p. 70, the 2-D
    /// optimum) is the other value the text supports. Ignored by RBGS.
    pub jacobi_omega: f64,
}

impl<'h> VCycle<'h> {
    /// Build the solver. `global` is the **finest** level's global cell count and
    /// `offset` this rank's finest-level cell offset; both halve with each level,
    /// which is exactly how the per-level Dirichlet boundary is located.
    pub fn new(
        hierarchy: &'h MeshHierarchy,
        global: [usize; 3],
        offset: [usize; 3],
        smoother: Smoother,
        prolongation: Prolongation,
        schedule: (usize, usize),
        coarse_sweeps: usize,
    ) -> Self {
        let n = hierarchy.n_levels();
        let mut levels = Vec::with_capacity(n);
        for l in 0..n {
            let mesh = hierarchy.level(l);
            let s = 1usize << l;
            let g = [
                (global[0] / s).max(1),
                (global[1] / s).max(1),
                (global[2] / s).max(1),
            ];
            let o = [offset[0] / s, offset[1] / s, offset[2] / s];
            let op = FvNegativeLaplacian::new(mesh, g, o, Boundary::HomogeneousDirichlet);
            let cells = build_cells(mesh, &op, o);
            let nt = mesh.n_cells_total();
            levels.push(Level {
                op,
                cells,
                u: CellVector::from_mesh(mesh),
                f: vec![0.0; nt],
                scratch: vec![0.0; nt],
                jacobi: vec![0.0; nt],
                global: g,
                offset: o,
            });
        }
        Self {
            hierarchy,
            levels,
            smoother,
            prolongation,
            schedule,
            coarse_sweeps,
            jacobi_omega: JACOBI_OMEGA,
        }
    }

    /// The finest-level iterate.
    pub fn solution(&self) -> &[f64] {
        self.levels[0].u.as_slice()
    }

    /// Mutable finest-level iterate (to set the initial guess).
    pub fn solution_mut(&mut self) -> &mut [f64] {
        self.levels[0].u.as_mut_slice()
    }

    /// Mutable finest-level right-hand side.
    pub fn rhs_mut(&mut self) -> &mut [f64] {
        &mut self.levels[0].f
    }

    /// Local (owned-cell) squared 2-norm of the finest-level residual
    /// `f - A u`. Exchange-then-evaluate, so a cross-rank stencil is correct.
    /// Reduce across ranks and take the root for the global norm.
    pub fn residual_sq_local(&mut self, comm: &dyn CommBackend) -> f64 {
        self.exchange(0, comm);
        let lv = &mut self.levels[0];
        let u = lv.u.as_slice();
        let mut acc = 0.0;
        for (n, &c) in lv.cells.idx.iter().enumerate() {
            let r = lv.f[c] - lv.op.row(u, lv.cells.raw[n], lv.cells.loc[n], u[c]);
            acc += r * r;
        }
        acc
    }

    /// Run one V-cycle on the finest level.
    pub fn cycle(&mut self, comm: &dyn CommBackend) {
        self.descend(0, comm);
    }

    fn descend(&mut self, l: usize, comm: &dyn CommBackend) {
        if l + 1 == self.levels.len() {
            // Coarsest level: a fixed number of relaxation sweeps stands in for an
            // exact solve. Fixed rather than residual-triggered on purpose -- a
            // data-dependent sweep count would make the cycle's arithmetic depend
            // on a global reduction, and the rank-invariance gate would then be
            // measuring the reduction, not the cycle.
            self.smooth(l, self.coarse_sweeps, comm);
            return;
        }
        let (nu1, nu2) = self.schedule;
        self.smooth(l, nu1, comm);

        // r = f - A u on this level, restricted onto the coarse right-hand side.
        self.exchange(l, comm);
        {
            let lv = &mut self.levels[l];
            lv.scratch.fill(0.0);
            let u = lv.u.as_slice();
            for (n, &c) in lv.cells.idx.iter().enumerate() {
                lv.scratch[c] = lv.f[c] - lv.op.row(u, lv.cells.raw[n], lv.cells.loc[n], u[c]);
            }
        }
        {
            let (fine, coarse) = self.levels.split_at_mut(l + 1);
            self.hierarchy
                .restrict(l, &fine[l].scratch, &mut coarse[0].f);
            // Zero initial coarse correction: the coarse problem is for the error.
            coarse[0].u.fill(0.0);
        }

        self.descend(l + 1, comm);

        // Prolong the coarse correction and add it on owned fine cells only (the
        // fine ghost band is refilled by the next exchange, not by transfer).
        if self.prolongation == Prolongation::Bilinear {
            // Multilinear interpolation reads coarse *neighbours*, so the coarse
            // correction's ghost band has to be right first: owners across a rank
            // seam, and the Dirichlet mirror on a physical face.
            self.exchange(l + 1, comm);
            self.fill_dirichlet_ghosts(l + 1);
        }
        {
            let (fine, coarse) = self.levels.split_at_mut(l + 1);
            fine[l].scratch.fill(0.0);
            match self.prolongation {
                Prolongation::Injection => {
                    self.hierarchy
                        .prolong(l, coarse[0].u.as_slice(), &mut fine[l].scratch);
                }
                Prolongation::Bilinear => {
                    self.hierarchy.prolong_multilinear(
                        l,
                        coarse[0].u.as_slice(),
                        &mut fine[l].scratch,
                    );
                }
            }
            let lv = &mut fine[l];
            let u = lv.u.as_mut_slice();
            for &c in &lv.cells.idx {
                u[c] += lv.scratch[c];
            }
        }

        self.smooth(l, nu2, comm);
    }

    /// Forward halo exchange of level `l`'s iterate (`owner -> ghost`).
    fn exchange(&mut self, l: usize, comm: &dyn CommBackend) {
        let mesh = self.hierarchy.level(l);
        let plan = mesh.halo_plan();
        if plan.links.is_empty() && plan.local_copies.is_empty() {
            return;
        }
        halo_exchange_forward(plan, &mut self.levels[l].u, comm);
    }

    /// Reflect the interior across every **physical** domain face of level `l`,
    /// `u_ghost = -u_interior`, which is the homogeneous Dirichlet condition the
    /// *error* satisfies (zero on the boundary) written on a cell-centred grid.
    /// Rank-seam ghosts are left alone -- they already hold the owner's value from
    /// the halo exchange, which must run first.
    ///
    /// The three axes are mirrored **in order**, each over the full raw index
    /// range of the other two. That is what fills the edge and corner ghosts: a
    /// cell outside the domain in both x and y is reached by the y pass reading
    /// the x-ghost the x pass (or the exchange) just wrote. Multilinear
    /// prolongation does read such a cell -- the fine corner cell's "far"
    /// neighbour is diagonal -- so leaving them unfilled is not an option, and
    /// leaving them to the *face-only* halo plan is not either, which is why this
    /// ladder is built with [`HaloTopology::Full26`](field_core::HaloTopology::Full26).
    fn fill_dirichlet_ghosts(&mut self, l: usize) {
        let mesh = self.hierarchy.level(l);
        let dims = mesh.dims();
        let total = mesh.total_dims();
        let ng = mesh.n_ghost();
        let (global, offset) = (self.levels[l].global, self.levels[l].offset);
        let u = self.levels[l].u.as_mut_slice();
        for axis in 0..3 {
            if global[axis] <= 1 {
                continue;
            }
            for lo in [true, false] {
                let at_face = if lo {
                    offset[axis] == 0
                } else {
                    offset[axis] + dims[axis] == global[axis]
                };
                if !at_face {
                    continue;
                }
                let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
                for g in 1..=ng {
                    let (inner_raw, ghost_raw) = if lo {
                        (ng + g - 1, ng - g)
                    } else {
                        (dims[axis] + ng - g, dims[axis] + ng + g - 1)
                    };
                    for p in 0..total[a] {
                        for q in 0..total[b] {
                            let mut interior = [0usize; 3];
                            interior[axis] = inner_raw;
                            interior[a] = p;
                            interior[b] = q;
                            let mut ghost = interior;
                            ghost[axis] = ghost_raw;
                            let vi = u[mesh.idx_raw(interior[0], interior[1], interior[2])];
                            u[mesh.idx_raw(ghost[0], ghost[1], ghost[2])] = -vi;
                        }
                    }
                }
            }
        }
    }

    fn smooth(&mut self, l: usize, sweeps: usize, comm: &dyn CommBackend) {
        for _ in 0..sweeps {
            match self.smoother {
                Smoother::DampedJacobi => self.jacobi_sweep(l, comm),
                Smoother::RedBlackGaussSeidel => self.rbgs_sweep(l, comm),
            }
        }
    }

    fn jacobi_sweep(&mut self, l: usize, comm: &dyn CommBackend) {
        self.exchange(l, comm);
        let omega = self.jacobi_omega;
        let lv = &mut self.levels[l];
        {
            let u = lv.u.as_slice();
            for (n, &c) in lv.cells.idx.iter().enumerate() {
                let au = lv.op.row(u, lv.cells.raw[n], lv.cells.loc[n], u[c]);
                lv.jacobi[c] = u[c] + omega * (lv.f[c] - au) / lv.cells.diag[n];
            }
        }
        let u = lv.u.as_mut_slice();
        for &c in &lv.cells.idx {
            u[c] = lv.jacobi[c];
        }
    }

    fn rbgs_sweep(&mut self, l: usize, comm: &dyn CommBackend) {
        for colour in 0..2 {
            self.exchange(l, comm);
            let lv = &mut self.levels[l];
            // Move the colour list out so `u` can be written through while it is
            // iterated, then put it back -- allocation-free, unlike cloning it.
            let list = std::mem::take(if colour == 0 {
                &mut lv.cells.red
            } else {
                &mut lv.cells.black
            });
            for &n in &list {
                let c = lv.cells.idx[n];
                let au = {
                    let u = lv.u.as_slice();
                    lv.op.row(u, lv.cells.raw[n], lv.cells.loc[n], u[c])
                };
                let d = (lv.f[c] - au) / lv.cells.diag[n];
                let u = lv.u.as_mut_slice();
                u[c] += d;
            }
            if colour == 0 {
                lv.cells.red = list;
            } else {
                lv.cells.black = list;
            }
        }
    }
}

fn build_cells(
    mesh: &field_core::UniformMesh,
    op: &FvNegativeLaplacian<'_>,
    offset: [usize; 3],
) -> Cells {
    let dims = mesh.dims();
    let ng = mesh.n_ghost();
    let mut cells = Cells {
        idx: Vec::new(),
        raw: Vec::new(),
        loc: Vec::new(),
        diag: Vec::new(),
        red: Vec::new(),
        black: Vec::new(),
    };
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let n = cells.idx.len();
                cells.idx.push(mesh.idx(i, j, k));
                cells.raw.push([i + ng, j + ng, k + ng]);
                cells.loc.push([i, j, k]);
                cells.diag.push(op.diagonal(i, j, k));
                // GLOBAL parity, so the colouring is the same set of cells under
                // any decomposition.
                let parity = (offset[0] + i + offset[1] + j + offset[2] + k) % 2;
                if parity == 0 {
                    cells.red.push(n);
                } else {
                    cells.black.push(n);
                }
            }
        }
    }
    cells
}
