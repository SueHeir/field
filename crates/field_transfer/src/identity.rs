//! AMR transfer identities: the four algebraic facts a restrict/prolong pair
//! must satisfy, and the geometric leaf→parent recovery that lets them be
//! checked on a mesh that keeps its own parent map private.
//!
//! # Why these four, and not a convergence study
//!
//! A grid-transfer operator pair is wrong in ways a convergence study cannot
//! see. A restriction that averages instead of volume-weighting still converges;
//! it just quietly loses mass at every refinement jump. A prolongation whose
//! child ordering is transposed still converges on a symmetric test field. The
//! four identities below are **exact algebra**, independent of any solution, and
//! each one fails loudly for a different defect:
//!
//! | identity | what it pins | the defect it catches |
//! |---|---|---|
//! | `Σ V_c (R u)_c == Σ V_f u_f` | restriction conserves the cell integral | an unweighted average across unequal children |
//! | `Σ V_f (P x)_f == Σ V_c x_c` | prolongation conserves it the other way | a prolongation that scales by child count |
//! | `R(P(x)) == x` | the pair is a left inverse on the coarse space | a transposed or off-by-one child ordering |
//! | `⟨P x, y⟩_V == ⟨x, R y⟩_V` | `R` is the **volume-weighted adjoint** of `P` | mismatched weights between the two directions, which is what breaks multigrid convergence even when both directions conserve |
//!
//! The first two and the last are relative quantities, so the pass band is a
//! round-off allowance (`1e-13` is the band
//! `examples/bench_halo_partition/sweep.py` uses); the third is an absolute
//! difference and should be at round-off of the coarse values themselves.
//!
//! # Generic over *which* AMR
//!
//! [`TransferIdentityCheck`] takes the two operators as closures and the two
//! levels as cell counts plus volume and membership predicates. Nothing here
//! names a mesh type, so the same check runs on:
//!
//! - `field_amr::ForestMesh`, across a real 2:1 refinement jump
//!   (`restrict_to_base` / `prolong_from_base`);
//! - [`field_core::MeshHierarchy`], the uniform multigrid ladder, including a
//!   geometrically stretched axis where a coarse cell's children have *unequal*
//!   volumes — the case that separates volume weighting from averaging;
//! - any future conduction or material-response solver that adds its own
//!   level-to-level transfer, which is the second consumer this module is placed
//!   here for (`dev_field_fem`'s element-level restriction and `dev_field_lbm`'s
//!   grid-refinement rescaling are the others).
//!
//! # Distributed meshes: the residuals are reductions, not local sums
//!
//! Every quantity in the table above is a sum over the *whole* level. On a mesh
//! partitioned across ranks each rank can only form its own partial sum, and a
//! ratio of partial sums is the residual of a smaller, different problem — the
//! subdomain that formed it. So [`TransferIdentityCheck::run`] takes an
//! [`IdentityReduction`] and all-reduces both integrals, both inner products and
//! the `R(P(x))` maximum **before** any ratio or comparison, and the unreduced
//! path has to be asked for by name ([`TransferIdentityCheck::run_serial`],
//! [`SerialReduction`]).
//!
//! This is not a hypothetical. A restriction that forgets a child in a region
//! rank 0 does not own is *exactly* conservative on rank 0: the rank-local check
//! returns `0.0` for all four identities and reports PASS, while the global
//! operator loses a few percent of the integral.
//! `examples/bench_halo_partition`'s `amrmpi` mode constructs precisely that
//! case and measures both numbers at 1, 2 and 4 ranks, and
//! `two_rank_reduction_rejects_what_rank_zero_calls_exact` in this module's
//! tests reproduces it with no launcher at all.
//!
//! # The membership predicates, and why there are four of them
//!
//! A ghost cell is a *copy* of a cell another rank or another block owns.
//! Counting it in a conservation integral double-counts; counting it in the
//! inner product of the adjointness test does **not**, as long as both sides
//! count the same cells, because the identity is bilinear and holds term by
//! term. And `R(P(x)) == x` is meaningful on exactly those coarse cells that
//! have at least one child, which on a block-adaptive forest is neither "all"
//! nor "the local ones". Those are three genuinely different sets, so they are
//! three separate predicates rather than one `is_local_cell` call that is
//! subtly wrong for two of the three uses.

use field_core::FvMesh;
use grass_mpi::CommBackend;

// ─────────────────── rank-local partials → global quantities ──────────────────

/// How a [`TransferIdentityCheck`] turns its **rank-local partial sums** into
/// the global quantities the four identities are actually statements about.
///
/// # Why the check cannot just add up what one rank sees
///
/// Each identity is a statement about a *whole* transfer operator. On a
/// distributed mesh every rank holds a piece of that operator, so every sum
/// inside [`TransferIdentityCheck::run`] is a **partial** sum, and a residual
/// formed from partial sums is the residual of a different, smaller problem —
/// the subdomain of whichever rank formed it. That residual is routinely zero
/// while the global one is not: a coarse-level average that forgets a child in a
/// region rank 0 does not own is exactly conservative on rank 0 and loses mass
/// globally. Reducing the **numerators and denominators before the ratio** is
/// therefore not an optimisation; it is the difference between a gate and a
/// rank-0 spot check. `examples/bench_halo_partition`'s `amrmpi` mode measures
/// that difference: at 2 and 4 ranks the rank-local residuals of a deliberately
/// leaky restriction are `0.0` on rank 0 and the reduced ones are `3e-2`.
///
/// Four reductions are needed, and they are the four below: `Σ V u` on each
/// level and the two inner products of the adjointness pairing
/// ([`sum_f64`](Self::sum_f64)), `max |R(P(x)) − x|` over cells
/// ([`max_f64`](Self::max_f64)), and "did *any* rank reject this"
/// ([`any`](Self::any)) — without which a rejection on rank 3 is invisible to
/// the rank that prints the verdict.
///
/// # Implementors
///
/// [`SerialReduction`] (identity, and only valid on one rank) and
/// [`CommReduction`] (a `grass_mpi` all-reduce). A tier with its own
/// communicator abstraction can implement the trait over that instead; nothing
/// here names MPI.
pub trait IdentityReduction {
    /// Global sum of a rank-local partial sum.
    fn sum_f64(&self, local: f64) -> f64;
    /// Global maximum of a rank-local maximum.
    fn max_f64(&self, local: f64) -> f64;
    /// Whether `local` is true on **any** rank.
    fn any(&self, local: bool) -> bool;
    /// How many ranks this reduction spans. Recorded in
    /// [`TransferIdentities::ranks`] so a residual carries the size of the
    /// communicator it was formed over.
    fn n_ranks(&self) -> usize;
}

/// The identity reduction: every "global" quantity is this rank's own partial.
///
/// **Correct on one rank and wrong on more than one**, which is why it is a
/// named type that a call site has to spell out rather than the default
/// behaviour of [`TransferIdentityCheck::run`]. Use it when the mesh genuinely
/// is not distributed (a serial unit test, a single-rank example), or
/// deliberately — as `amrmpi` does — to *measure* what the unreduced check would
/// have reported.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SerialReduction;

impl IdentityReduction for SerialReduction {
    fn sum_f64(&self, local: f64) -> f64 {
        local
    }
    fn max_f64(&self, local: f64) -> f64 {
        local
    }
    fn any(&self, local: bool) -> bool {
        local
    }
    fn n_ranks(&self) -> usize {
        1
    }
}

/// An [`IdentityReduction`] over a `grass_mpi` communicator: the correct choice
/// for any mesh that is partitioned across ranks.
///
/// Every rank must call [`TransferIdentityCheck::run`] with one of these, since
/// the all-reduces inside it are collective. Every rank then gets the **same**
/// four residuals bit for bit (an all-reduce broadcasts one result), so the
/// verdict cannot depend on which rank printed it — `amrmpi` gates exactly that,
/// as `comm_worst_spread`.
///
/// `max_f64` is expressed as `−min(−x)` because [`CommBackend`] exposes a
/// min-reduction and not a max one; that is an exact identity on finite values
/// and on infinities.
pub struct CommReduction<'c> {
    comm: &'c dyn CommBackend,
}

impl<'c> CommReduction<'c> {
    /// Reduce over `comm`.
    #[must_use]
    pub fn new(comm: &'c dyn CommBackend) -> Self {
        Self { comm }
    }

    /// The communicator being reduced over.
    #[must_use]
    pub fn comm(&self) -> &'c dyn CommBackend {
        self.comm
    }
}

impl IdentityReduction for CommReduction<'_> {
    fn sum_f64(&self, local: f64) -> f64 {
        self.comm.all_reduce_sum_f64(local)
    }
    fn max_f64(&self, local: f64) -> f64 {
        -self.comm.all_reduce_min_f64(-local)
    }
    fn any(&self, local: bool) -> bool {
        self.comm.all_reduce_sum_f64(f64::from(local)) > 0.0
    }
    fn n_ranks(&self) -> usize {
        usize::try_from(self.comm.size()).unwrap_or(0)
    }
}

// ───────────────────────── the four identities ─────────────────────────

/// Result of [`TransferIdentityCheck::run`]: the four identity residuals.
///
/// Every field is a *residual*, so zero is perfect and the pass band is a
/// round-off allowance. Nothing here is normalised by a fitted constant.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TransferIdentities {
    /// `|Σ V_c (R u)_c − Σ V_f u_f| / |Σ V_f u_f|` — restriction conserves the
    /// cell integral across the refinement jump.
    pub restrict_integral_rel: f64,
    /// `|Σ V_f (P x)_f − Σ V_c x_c| / |Σ V_c x_c|` — prolongation conserves it.
    pub prolong_integral_rel: f64,
    /// `max |R(P(x)) − x|` over the recoverable coarse cells — absolute, because
    /// an individual coarse value has no natural scale to divide by.
    pub rpx_max_abs: f64,
    /// `|⟨P x, y⟩_V − ⟨x, R y⟩_V| / max(|lhs|, |rhs|)` — `R` is the
    /// volume-weighted adjoint of `P`.
    pub adjoint_rel: f64,
    /// How many ranks the four residuals were reduced over —
    /// [`IdentityReduction::n_ranks`] of the reduction that produced them.
    ///
    /// Recorded so a residual carries the size of the communicator it is a
    /// statement about: `ranks == 1` on a result from [`SerialReduction`] is the
    /// *only* case in which an unreduced residual is the global one.
    pub ranks: usize,
}

impl TransferIdentities {
    /// The worst of the four residuals.
    #[must_use]
    pub fn worst(&self) -> f64 {
        self.restrict_integral_rel
            .max(self.prolong_integral_rel)
            .max(self.rpx_max_abs)
            .max(self.adjoint_rel)
    }

    /// Whether all four residuals are within `tol`.
    ///
    /// `tol` is a round-off allowance on an exact algebraic identity, not a
    /// fitted accuracy band: `1e-13` is the value FIELD's own gate uses. Passing
    /// a loose `tol` to make a non-conservative operator pass defeats the whole
    /// point — record the measured residual instead and say the operator is not
    /// conservative, which is what FIELD does for
    /// [`MeshHierarchy`](field_core::MeshHierarchy) on a stretched grid.
    #[must_use]
    pub fn passes(&self, tol: f64) -> bool {
        self.worst() <= tol
    }
}

/// One level of a transfer pair: how many cells, how big they are, and which of
/// them count in which sum.
///
/// Construct with [`Level::new`] (every cell counts everywhere) and narrow with
/// [`Level::with_integral_filter`] / [`Level::with_inner_product_filter`].
pub struct Level<'a> {
    /// Number of cells on this level, ghosts included — the length of the
    /// vectors the operators read and write.
    pub n: usize,
    /// Cell volume by index. For a coarse level built by summing children this
    /// must be the *summed child volume*, so both sides of an identity use the
    /// volumes the operator itself used.
    pub volume: &'a dyn Fn(usize) -> f64,
    /// Cells included in the conservation integrals. Exclude ghosts: a ghost is
    /// a copy, so counting it inflates `Σ V u`.
    pub in_integral: &'a dyn Fn(usize) -> bool,
    /// Cells included in the adjointness inner product. May legitimately be
    /// *every* cell — the identity is bilinear and holds term by term, so it
    /// survives ghosts as long as both levels include the matching ones.
    pub in_inner_product: &'a dyn Fn(usize) -> bool,
}

impl<'a> Level<'a> {
    /// A level with `n` cells, the given volumes, and every cell counted in
    /// both sums.
    #[must_use]
    pub fn new(n: usize, volume: &'a dyn Fn(usize) -> f64) -> Self {
        Self {
            n,
            volume,
            in_integral: &|_| true,
            in_inner_product: &|_| true,
        }
    }

    /// Restrict the conservation integral to the cells this predicate accepts
    /// (typically `is_local_cell`).
    #[must_use]
    pub fn with_integral_filter(mut self, f: &'a dyn Fn(usize) -> bool) -> Self {
        self.in_integral = f;
        self
    }

    /// Restrict the adjointness inner product to the cells this predicate
    /// accepts.
    #[must_use]
    pub fn with_inner_product_filter(mut self, f: &'a dyn Fn(usize) -> bool) -> Self {
        self.in_inner_product = f;
        self
    }
}

/// The four AMR transfer identities, run against a restrict/prolong pair.
///
/// `restrict(fine, coarse_out)` and `prolong(coarse, fine_out)` are the
/// operators under test; everything else describes the two levels. See the
/// module docs for what each identity catches.
pub struct TransferIdentityCheck<'a> {
    /// The fine level.
    pub fine: Level<'a>,
    /// The coarse level.
    pub coarse: Level<'a>,
    /// `restrict(fine, coarse_out)`.
    pub restrict: &'a dyn Fn(&[f64], &mut [f64]),
    /// `prolong(coarse, fine_out)`.
    pub prolong: &'a dyn Fn(&[f64], &mut [f64]),
    /// Coarse cells on which `R(P(x)) == x` is meaningful — the ones with at
    /// least one child. Defaults to every cell, which is right for a uniform
    /// ladder and wrong for a partially refined forest, where an unpopulated
    /// parent restricts to nothing at all.
    pub coarse_recoverable: &'a dyn Fn(usize) -> bool,
}

impl<'a> TransferIdentityCheck<'a> {
    /// Assemble a check from two levels and the two operators.
    #[must_use]
    pub fn new(
        fine: Level<'a>,
        coarse: Level<'a>,
        restrict: &'a dyn Fn(&[f64], &mut [f64]),
        prolong: &'a dyn Fn(&[f64], &mut [f64]),
    ) -> Self {
        Self {
            fine,
            coarse,
            restrict,
            prolong,
            coarse_recoverable: &|_| true,
        }
    }

    /// Narrow the coarse cells on which `R(P(x)) == x` is required.
    #[must_use]
    pub fn with_recoverable_filter(mut self, f: &'a dyn Fn(usize) -> bool) -> Self {
        self.coarse_recoverable = f;
        self
    }

    /// Run all four identities, reducing every partial sum through `reduce`.
    ///
    /// `reduce` is what makes the result a statement about the *whole* operator
    /// rather than about this rank's subdomain: pass
    /// [`CommReduction::new(comm)`](CommReduction::new) on a distributed mesh and
    /// [`SerialReduction`] only when there genuinely is one rank. See
    /// [`IdentityReduction`] for why reducing before the ratio is not optional,
    /// and [`run_serial`](Self::run_serial) for the unreduced shorthand.
    ///
    /// `fine_u` is the fine-level field for the restriction integral, `coarse_x`
    /// the coarse-level field for the prolongation integral and for
    /// `R(P(x)) == x`, and `fine_y` the second fine-level field of the
    /// adjointness pairing. All three should be non-symmetric and `O(1)`; a
    /// constant field passes identity 1 for the wrong reason (an unweighted
    /// average is exact on a constant). Each is **this rank's** slice of the two
    /// levels, ghosts included, exactly as the operators under test see them.
    ///
    /// # Collective
    ///
    /// With a [`CommReduction`] this function is **collective**: it performs six
    /// all-reduces in a fixed order, so every rank of the communicator must call
    /// it, with the same levels and the same fields' local slices. In exchange
    /// every rank receives the identical four residuals, so the verdict cannot
    /// depend on which rank formed it.
    ///
    /// # Panics
    ///
    /// Panics if `fine_u` or `fine_y` is not `fine.n` long, if `coarse_x` is not
    /// `coarse.n` long, or if either conservation integral has a zero reference
    /// value (the relative residual would be meaningless — pick a field whose
    /// integral is not zero).
    #[must_use]
    pub fn run<R: IdentityReduction + ?Sized>(
        &self,
        reduce: &R,
        fine_u: &[f64],
        coarse_x: &[f64],
        fine_y: &[f64],
    ) -> TransferIdentities {
        assert_eq!(fine_u.len(), self.fine.n, "fine_u must have fine.n entries");
        assert_eq!(fine_y.len(), self.fine.n, "fine_y must have fine.n entries");
        assert_eq!(
            coarse_x.len(),
            self.coarse.n,
            "coarse_x must have coarse.n entries"
        );

        let fine_integral = |v: &[f64]| -> f64 {
            (0..self.fine.n)
                .filter(|&c| (self.fine.in_integral)(c))
                .map(|c| v[c] * (self.fine.volume)(c))
                .sum()
        };
        let coarse_integral = |v: &[f64]| -> f64 {
            (0..self.coarse.n)
                .filter(|&c| (self.coarse.in_integral)(c))
                .map(|c| v[c] * (self.coarse.volume)(c))
                .sum()
        };

        // Every sum below is this rank's partial; `reduce` makes it global
        // *before* any ratio is formed. The reduction calls are therefore
        // collective and happen in a fixed order on every rank, with no
        // data-dependent branching between them.

        // (1) restriction conserves the cell integral.
        let mut ru = vec![0.0f64; self.coarse.n];
        (self.restrict)(fine_u, &mut ru);
        let int_fine = reduce.sum_f64(fine_integral(fine_u));
        let int_ru = reduce.sum_f64(coarse_integral(&ru));
        assert!(
            int_fine != 0.0,
            "fine_u has a zero cell integral: the relative residual is meaningless"
        );
        let restrict_integral_rel = (int_ru - int_fine).abs() / int_fine.abs();

        // (2) prolongation conserves it in the other direction.
        let mut px = vec![0.0f64; self.fine.n];
        (self.prolong)(coarse_x, &mut px);
        let int_x = reduce.sum_f64(coarse_integral(coarse_x));
        let int_px = reduce.sum_f64(fine_integral(&px));
        assert!(
            int_x != 0.0,
            "coarse_x has a zero cell integral: the relative residual is meaningless"
        );
        let prolong_integral_rel = (int_px - int_x).abs() / int_x.abs();

        // (3) R(P(x)) == x on the recoverable coarse cells. A max, not a sum —
        // but still a global one, or a coarse cell that only rank 3 owns is
        // outside the identity entirely.
        let mut rpx = vec![0.0f64; self.coarse.n];
        (self.restrict)(&px, &mut rpx);
        let rpx_local = (0..self.coarse.n)
            .filter(|&c| (self.coarse_recoverable)(c))
            .map(|c| (rpx[c] - coarse_x[c]).abs())
            .fold(0.0f64, f64::max);
        let rpx_max_abs = reduce.max_f64(rpx_local);

        // (4) ⟨P x, y⟩_V == ⟨x, R y⟩_V. Both inner products are reduced before
        // the difference and before the scale: a rank whose operator is not
        // adjoint contributes to the numerator from wherever it lives.
        let mut ry = vec![0.0f64; self.coarse.n];
        (self.restrict)(fine_y, &mut ry);
        let lhs_local: f64 = (0..self.fine.n)
            .filter(|&c| (self.fine.in_inner_product)(c))
            .map(|c| px[c] * fine_y[c] * (self.fine.volume)(c))
            .sum();
        let rhs_local: f64 = (0..self.coarse.n)
            .filter(|&c| (self.coarse.in_inner_product)(c))
            .map(|c| coarse_x[c] * ry[c] * (self.coarse.volume)(c))
            .sum();
        let lhs = reduce.sum_f64(lhs_local);
        let rhs = reduce.sum_f64(rhs_local);
        let scale = lhs.abs().max(rhs.abs());
        let adjoint_rel = if scale == 0.0 {
            0.0
        } else {
            (lhs - rhs).abs() / scale
        };

        TransferIdentities {
            restrict_integral_rel,
            prolong_integral_rel,
            rpx_max_abs,
            adjoint_rel,
            ranks: reduce.n_ranks(),
        }
    }

    /// [`run`](Self::run) with [`SerialReduction`] — i.e. **no reduction at
    /// all**.
    ///
    /// Correct when the two levels are not distributed. On a partitioned mesh
    /// this reports the identities of *this rank's subdomain*, which is a
    /// different and much weaker statement; the name is deliberately explicit so
    /// that choice is visible at the call site. `examples/bench_halo_partition`
    /// uses it in two places and for two different reasons: the serial `amr`
    /// mode, where there is one rank, and the `amrmpi` mode, where it is run
    /// *alongside* the reduced check to measure the gap.
    ///
    /// # Panics
    ///
    /// As [`run`](Self::run).
    #[must_use]
    pub fn run_serial(
        &self,
        fine_u: &[f64],
        coarse_x: &[f64],
        fine_y: &[f64],
    ) -> TransferIdentities {
        self.run(&SerialReduction, fine_u, coarse_x, fine_y)
    }
}

// ───────────────────── geometric leaf → parent recovery ─────────────────────

/// A uniform parent (coarse) grid, ghost layers included, described by geometry
/// alone.
///
/// This is how a leaf's parent is found when the adaptive mesh keeps its own
/// leaf→parent map private: the parent grid is uniform, so `floor((centre −
/// origin) / spacing)` is the parent index. A leaf centre sits at an offset of
/// 0.25, 0.5 or 0.75 parent cells inside its parent — never near a parent edge —
/// so the floor is unambiguous and not a tie-break on a floating-point boundary.
#[derive(Clone, Copy, Debug)]
pub struct ParentGrid {
    /// Parent cell counts per axis, **ghost layers included**.
    pub dims: [usize; 3],
    /// Lower corner of parent cell `(0, 0, 0)` — the ghost corner, not the
    /// domain corner.
    pub origin: [f64; 3],
    /// Parent cell size per axis.
    pub spacing: [f64; 3],
}

impl ParentGrid {
    /// Build from the *interior* parent grid plus a uniform ghost band.
    ///
    /// `interior_dims` and `bounds_lo`/`bounds_hi` describe the domain; `ng` is
    /// the parent grid's ghost layers per side (1 for `field_amr::ForestMesh`).
    ///
    /// # Panics
    ///
    /// Panics if any `interior_dims[a]` is zero.
    #[must_use]
    pub fn with_ghost_layers(
        interior_dims: [usize; 3],
        bounds_lo: [f64; 3],
        bounds_hi: [f64; 3],
        ng: usize,
    ) -> Self {
        let mut dims = [0usize; 3];
        let mut origin = [0.0f64; 3];
        let mut spacing = [0.0f64; 3];
        for a in 0..3 {
            assert!(interior_dims[a] > 0, "interior_dims[{a}] must be non-zero");
            #[allow(clippy::cast_precision_loss)]
            let h = (bounds_hi[a] - bounds_lo[a]) / interior_dims[a] as f64;
            spacing[a] = h;
            dims[a] = interior_dims[a] + 2 * ng;
            #[allow(clippy::cast_precision_loss)]
            {
                origin[a] = bounds_lo[a] - (ng as f64) * h;
            }
        }
        Self {
            dims,
            origin,
            spacing,
        }
    }

    /// Number of parent cells, ghosts included.
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Row-major flat index of a parent cell.
    #[must_use]
    pub fn index(&self, idx: [usize; 3]) -> usize {
        (idx[0] * self.dims[1] + idx[1]) * self.dims[2] + idx[2]
    }

    /// Parent cell containing `point`, or `None` if it falls outside the grid.
    #[must_use]
    pub fn locate(&self, point: [f64; 3]) -> Option<[usize; 3]> {
        let mut idx = [0usize; 3];
        for a in 0..3 {
            let f = (point[a] - self.origin[a]) / self.spacing[a];
            if f < 0.0 {
                return None;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i = f.floor() as usize;
            if i >= self.dims[a] {
                return None;
            }
            idx[a] = i;
        }
        Some(idx)
    }
}

/// A recovered leaf→parent map, plus the parent volumes it implies.
#[derive(Clone, Debug)]
pub struct LeafParentMap {
    /// Parent flat index of each leaf cell.
    pub parent: Vec<usize>,
    /// Parent volume, summed from the leaves assigned to it. Zero for an
    /// unpopulated parent cell.
    pub parent_volume: Vec<f64>,
}

impl LeafParentMap {
    /// Parent cells with at least one leaf — the set on which a restriction is
    /// defined and on which `R(P(x)) == x` is meaningful.
    #[must_use]
    pub fn is_populated(&self, parent: usize) -> bool {
        self.parent_volume[parent] > 0.0
    }

    /// Total volume of the populated parent cells.
    #[must_use]
    pub fn total_volume(&self) -> f64 {
        self.parent_volume.iter().sum()
    }

    /// Volume of the parent cells this predicate accepts.
    ///
    /// The distributed counterpart of [`total_volume`](Self::total_volume):
    /// a rank's parent grid carries a ghost ring that its neighbour also carries,
    /// so summing [`total_volume`](Self::total_volume) across ranks double-counts
    /// the overlap. Summed with `keep` = "interior parent cell" and all-reduced,
    /// this is the one number that says the ranks' blocks tile the global domain
    /// — which no rank-local check can see.
    #[must_use]
    pub fn volume_where(&self, keep: impl Fn(usize) -> bool) -> f64 {
        self.parent_volume
            .iter()
            .enumerate()
            .filter(|&(p, _)| keep(p))
            .map(|(_, v)| *v)
            .sum()
    }
}

/// Recover each leaf's parent geometrically, by locating its centroid in
/// `grid`, and sum the parent volumes from the leaves.
///
/// Use this when the adaptive mesh does not expose its own leaf→parent map.
/// **Always follow it with [`verify_leaf_parent_map`]**: the recovery is an
/// inversion of the operator's internal mapping, and the only thing that makes
/// it trustworthy is checking that it agrees with the operator.
///
/// # Panics
///
/// Panics if any leaf centroid falls outside `grid` — a leaf the parent grid
/// cannot address means `grid` does not describe this mesh, which would
/// otherwise show up as a mysteriously non-conservative restriction.
pub fn recover_leaf_parents<M: FvMesh + ?Sized>(mesh: &M, grid: &ParentGrid) -> LeafParentMap {
    let n_leaf = mesh.n_cells_total();
    let mut parent = Vec::with_capacity(n_leaf);
    let mut parent_volume = vec![0.0f64; grid.n_cells()];
    for c in 0..n_leaf {
        let cc = mesh.cell_centroid(c);
        let idx = grid.locate(cc).unwrap_or_else(|| {
            panic!(
                "leaf {c} centroid {cc:?} falls outside the parent grid \
                 (dims {:?}, origin {:?}, spacing {:?})",
                grid.dims, grid.origin, grid.spacing
            )
        });
        let p = grid.index(idx);
        parent.push(p);
        parent_volume[p] += mesh.cell_volume(c);
    }
    LeafParentMap {
        parent,
        parent_volume,
    }
}

/// Why a recovered leaf→parent map was rejected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LeafParentMapError {
    /// Restricting the constant `1` did not return `1` on a populated parent
    /// cell: the recovered map put a leaf in a different parent than the
    /// operator does.
    RestrictOfOneIsNotOne {
        /// The offending parent cell.
        parent: usize,
        /// What the operator returned there.
        got: f64,
    },
    /// The summed leaf volumes do not equal the parent grid's own volume: some
    /// leaves are missing, double-counted, or sized wrongly.
    VolumesDoNotTile {
        /// Volume summed from the leaves.
        from_leaves: f64,
        /// Volume of the parent grid's bounding box.
        from_grid: f64,
    },
    /// This rank's own map passed, but another rank's did not — reported only by
    /// [`verify_leaf_parent_map_reduced`]. Without it, a recovery that fails on
    /// one rank is invisible to the rank that prints the verdict, which is the
    /// same hole [`IdentityReduction`] closes for the four identities.
    RejectedOnAnotherRank,
}

impl core::fmt::Display for LeafParentMapError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::RestrictOfOneIsNotOne { parent, got } => write!(
                f,
                "restrict(1) != 1 at parent cell {parent}: got {got} — the recovered \
                 leaf -> parent map disagrees with the operator's own mapping"
            ),
            Self::VolumesDoNotTile {
                from_leaves,
                from_grid,
            } => write!(
                f,
                "leaf volumes do not tile the parent grid: {from_leaves} from the leaves \
                 vs {from_grid} from the grid"
            ),
            Self::RejectedOnAnotherRank => write!(
                f,
                "the leaf -> parent recovery was rejected on another rank: this rank's \
                 own map is self-consistent, which says nothing about the global one"
            ),
        }
    }
}

/// Check a recovered [`LeafParentMap`] against the operator it will be used
/// with, before trusting any identity computed through it.
///
/// Two self-checks, and they catch different things:
///
/// 1. **`restrict(1) == 1`** on every populated parent cell. A volume-weighted
///    restriction of the constant one *is* one; it cannot be unless every leaf
///    the operator assigns to a parent is a leaf this map also assigns there,
///    with the same volume. This is the check that the geometric inversion
///    matches the operator's private map.
/// 2. **Volume tiling**: the leaf volumes sum to the parent grid's bounding-box
///    volume. This catches a leaf that is missing from the sweep or counted
///    twice, which `restrict(1) == 1` alone would not.
///
/// `restrict` is the operator under test, `ones_tol` the absolute band on
/// identity 1 and `tiling_rel_tol` the relative band on identity 2 (`1e-14` and
/// `1e-12` are the values FIELD's own gate uses).
///
/// # Errors
///
/// Returns the first failing check as a [`LeafParentMapError`].
pub fn verify_leaf_parent_map<R>(
    map: &LeafParentMap,
    grid: &ParentGrid,
    restrict: R,
    ones_tol: f64,
    tiling_rel_tol: f64,
) -> Result<(), LeafParentMapError>
where
    R: Fn(&[f64], &mut [f64]),
{
    let ones = vec![1.0f64; map.parent.len()];
    let mut acc = vec![0.0f64; map.parent_volume.len()];
    restrict(&ones, &mut acc);
    for (parent, got) in acc.iter().enumerate() {
        if map.is_populated(parent) && (got - 1.0).abs() > ones_tol {
            return Err(LeafParentMapError::RestrictOfOneIsNotOne {
                parent,
                got: *got,
            });
        }
    }

    let from_leaves = map.total_volume();
    #[allow(clippy::cast_precision_loss)]
    let from_grid = (grid.dims[0] as f64 * grid.spacing[0])
        * (grid.dims[1] as f64 * grid.spacing[1])
        * (grid.dims[2] as f64 * grid.spacing[2]);
    if (from_leaves - from_grid).abs() / from_grid > tiling_rel_tol {
        return Err(LeafParentMapError::VolumesDoNotTile {
            from_leaves,
            from_grid,
        });
    }
    Ok(())
}

/// [`verify_leaf_parent_map`] with the verdict agreed across ranks.
///
/// The two local self-checks are already correct per rank — a rank's parent grid
/// and its leaves are its own, and both checks are statements about that block.
/// What is *not* correct per rank is the **verdict**: `Ok(())` on rank 0 means
/// "rank 0's block is consistent", and a gate that only looks at rank 0 therefore
/// passes a recovery that is broken on rank 3. This wrapper runs the same two
/// checks and then all-reduces the outcome, so every rank returns `Err` when any
/// rank does — [`LeafParentMapError::RejectedOnAnotherRank`] on the ranks whose
/// own block was fine.
///
/// It does **not** check that the ranks' blocks tile the global domain; that is a
/// different fact, and [`LeafParentMap::volume_where`] plus one
/// [`IdentityReduction::sum_f64`] is how to check it (see `amrmpi`).
///
/// # Errors
///
/// This rank's own failing check if it has one, otherwise
/// [`LeafParentMapError::RejectedOnAnotherRank`] if any other rank failed.
///
/// # Collective
///
/// Performs one reduction, so every rank must call it.
pub fn verify_leaf_parent_map_reduced<R, Red>(
    map: &LeafParentMap,
    grid: &ParentGrid,
    restrict: R,
    ones_tol: f64,
    tiling_rel_tol: f64,
    reduce: &Red,
) -> Result<(), LeafParentMapError>
where
    R: Fn(&[f64], &mut [f64]),
    Red: IdentityReduction + ?Sized,
{
    let local = verify_leaf_parent_map(map, grid, restrict, ones_tol, tiling_rel_tol);
    let any_failed = reduce.any(local.is_err());
    match local {
        Err(e) => Err(e),
        Ok(()) if any_failed => Err(LeafParentMapError::RejectedOnAnotherRank),
        Ok(()) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2:1 ladder in one dimension: `nc` coarse cells, two children each, all
    /// cells the same size. Restriction is the volume-weighted (here: plain)
    /// average, prolongation the injection — the pair that satisfies all four
    /// identities exactly.
    fn ladder(nc: usize) -> (usize, usize) {
        (2 * nc, nc)
    }

    fn good_restrict(nc: usize) -> impl Fn(&[f64], &mut [f64]) {
        move |fine: &[f64], coarse: &mut [f64]| {
            for c in 0..nc {
                coarse[c] = 0.5 * (fine[2 * c] + fine[2 * c + 1]);
            }
        }
    }

    fn good_prolong(nc: usize) -> impl Fn(&[f64], &mut [f64]) {
        move |coarse: &[f64], fine: &mut [f64]| {
            for c in 0..nc {
                fine[2 * c] = coarse[c];
                fine[2 * c + 1] = coarse[c];
            }
        }
    }

    fn fields(nf: usize, nc: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        #[allow(clippy::cast_precision_loss)]
        let u: Vec<f64> = (0..nf).map(|i| 1.3 + (i as f64) * 0.07).collect();
        #[allow(clippy::cast_precision_loss)]
        let x: Vec<f64> = (0..nc).map(|i| 0.9 - (i as f64) * 0.011).collect();
        #[allow(clippy::cast_precision_loss)]
        let y: Vec<f64> = (0..nf).map(|i| 0.4 + (i as f64 * 0.3).sin()).collect();
        (u, x, y)
    }

    #[test]
    fn a_correct_pair_satisfies_all_four_identities_to_roundoff() {
        let nc = 7;
        let (nf, _) = ladder(nc);
        let r = good_restrict(nc);
        let p = good_prolong(nc);
        let fv = |_: usize| 0.5f64;
        let cv = |_: usize| 1.0f64;
        let check = TransferIdentityCheck::new(
            Level::new(nf, &fv),
            Level::new(nc, &cv),
            &r,
            &p,
        );
        let (u, x, y) = fields(nf, nc);
        let id = check.run_serial(&u, &x, &y);
        assert!(id.passes(1e-13), "{id:?}");
    }

    #[test]
    fn an_unweighted_average_over_unequal_children_fails_conservation() {
        // Children of unequal size (a stretched axis): averaging instead of
        // volume-weighting still gives restrict(1) == 1 and R(P(x)) == x, so
        // identity 1 is the only one that catches it. That is exactly why all
        // four are run.
        let nc = 5;
        let (nf, _) = ladder(nc);
        let fine_vol = |c: usize| if c.is_multiple_of(2) { 0.3f64 } else { 0.7f64 };
        let coarse_vol = |_: usize| 1.0f64;
        let r = good_restrict(nc); // plain average: wrong for unequal children
        let p = good_prolong(nc);
        let check = TransferIdentityCheck::new(
            Level::new(nf, &fine_vol),
            Level::new(nc, &coarse_vol),
            &r,
            &p,
        );
        let (u, x, y) = fields(nf, nc);
        let id = check.run_serial(&u, &x, &y);
        assert!(
            id.restrict_integral_rel > 1e-3,
            "the unweighted average must break conservation: {id:?}"
        );
        assert!(id.rpx_max_abs < 1e-13, "R(P(x)) is still exact: {id:?}");
        assert!(!id.passes(1e-13));
    }

    #[test]
    fn a_transposed_child_ordering_fails_rpx_and_adjointness() {
        let nc = 6;
        let (nf, _) = ladder(nc);
        let fv = |_: usize| 0.5f64;
        let cv = |_: usize| 1.0f64;
        let r = good_restrict(nc);
        // Prolongation that shifts the child block by one coarse cell: still
        // conservative in total (it is a permutation of equal-volume cells) but
        // no longer a right inverse of R, and no longer R's adjoint.
        let p = move |coarse: &[f64], fine: &mut [f64]| {
            for c in 0..nc {
                let s = (c + 1) % nc;
                fine[2 * c] = coarse[s];
                fine[2 * c + 1] = coarse[s];
            }
        };
        let check =
            TransferIdentityCheck::new(Level::new(nf, &fv), Level::new(nc, &cv), &r, &p);
        let (u, x, y) = fields(nf, nc);
        let id = check.run_serial(&u, &x, &y);
        assert!(id.prolong_integral_rel < 1e-13, "still conservative: {id:?}");
        assert!(id.rpx_max_abs > 1e-6, "R(P(x)) must break: {id:?}");
        assert!(id.adjoint_rel > 1e-6, "adjointness must break: {id:?}");
    }

    #[test]
    fn a_non_adjoint_pair_is_caught_only_by_identity_four() {
        // Restriction weighted 0.75/0.25 while prolongation injects equally:
        // both directions still conserve (the weights sum to one both ways) and
        // R(P(x)) == x, but R is not P's adjoint. This is the multigrid-killing
        // defect, and identity 4 is the only one that sees it.
        let nc = 8;
        let (nf, _) = ladder(nc);
        let fv = |_: usize| 0.5f64;
        let cv = |_: usize| 1.0f64;
        let r = move |fine: &[f64], coarse: &mut [f64]| {
            for c in 0..nc {
                coarse[c] = 0.75 * fine[2 * c] + 0.25 * fine[2 * c + 1];
            }
        };
        let p = good_prolong(nc);
        let check =
            TransferIdentityCheck::new(Level::new(nf, &fv), Level::new(nc, &cv), &r, &p);
        let (u, x, y) = fields(nf, nc);
        let id = check.run_serial(&u, &x, &y);
        assert!(id.rpx_max_abs < 1e-13, "R(P(x)) still exact: {id:?}");
        assert!(id.prolong_integral_rel < 1e-13, "P still conserves: {id:?}");
        assert!(id.adjoint_rel > 1e-6, "adjointness must break: {id:?}");
    }

    #[test]
    fn integral_filters_exclude_ghosts_from_the_conservation_sums() {
        // The last coarse cell (and its two children) is a ghost: excluded from
        // the integral, included in nothing else. The identity must still hold.
        let nc = 5;
        let (nf, _) = ladder(nc);
        let fv = |_: usize| 0.5f64;
        let cv = |_: usize| 1.0f64;
        let fine_local = |c: usize| c < 2 * (nc - 1);
        let coarse_local = |c: usize| c < nc - 1;
        let r = good_restrict(nc);
        let p = good_prolong(nc);
        let check = TransferIdentityCheck::new(
            Level::new(nf, &fv).with_integral_filter(&fine_local),
            Level::new(nc, &cv).with_integral_filter(&coarse_local),
            &r,
            &p,
        );
        let (u, x, y) = fields(nf, nc);
        let id = check.run_serial(&u, &x, &y);
        assert!(id.passes(1e-13), "{id:?}");
    }

    // ── leaf -> parent recovery ──

    /// A 2x2x2-refined block mesh over a 2x2x2 interior parent grid with one
    /// ghost layer: enough geometry to test the recovery without field_amr.
    struct TinyLeafMesh {
        centroids: Vec<[f64; 3]>,
        volumes: Vec<f64>,
        /// Immutable once built, so taken once in `tiny_mesh` and never bumped.
        geom_rev: field_core::GeometryRevisionCounter,
    }

    impl field_core::FvMesh for TinyLeafMesh {
        fn n_local_cells(&self) -> usize {
            self.centroids.len()
        }
        fn n_cells_total(&self) -> usize {
            self.centroids.len()
        }
        fn is_local_cell(&self, _c: usize) -> bool {
            true
        }
        fn cell_volume(&self, c: usize) -> f64 {
            self.volumes[c]
        }
        fn cell_centroid(&self, c: usize) -> [f64; 3] {
            self.centroids[c]
        }
        fn for_each_face(&self, _f: &mut dyn FnMut(&field_core::Face)) {}
        fn halo_plan(&self) -> &field_core::HaloPlan {
            unimplemented!("TinyLeafMesh is geometry only")
        }
        fn geometry_revision(&self) -> field_core::GeometryRevision {
            self.geom_rev.get()
        }
    }

    /// Every parent cell of a `pd`-sized ghost-inclusive grid split into 2^3
    /// children, in parent-major order.
    fn tiny_mesh(grid: &ParentGrid) -> TinyLeafMesh {
        let mut centroids = Vec::new();
        let mut volumes = Vec::new();
        let h = [
            grid.spacing[0] * 0.5,
            grid.spacing[1] * 0.5,
            grid.spacing[2] * 0.5,
        ];
        for i in 0..grid.dims[0] {
            for j in 0..grid.dims[1] {
                for k in 0..grid.dims[2] {
                    for ci in 0..2 {
                        for cj in 0..2 {
                            for ck in 0..2 {
                                #[allow(clippy::cast_precision_loss)]
                                let c = [
                                    grid.origin[0]
                                        + (i as f64) * grid.spacing[0]
                                        + (ci as f64 + 0.5) * h[0],
                                    grid.origin[1]
                                        + (j as f64) * grid.spacing[1]
                                        + (cj as f64 + 0.5) * h[1],
                                    grid.origin[2]
                                        + (k as f64) * grid.spacing[2]
                                        + (ck as f64 + 0.5) * h[2],
                                ];
                                centroids.push(c);
                                volumes.push(h[0] * h[1] * h[2]);
                            }
                        }
                    }
                }
            }
        }
        TinyLeafMesh {
            centroids,
            volumes,
            geom_rev: field_core::GeometryRevisionCounter::new(),
        }
    }

    #[test]
    fn recovery_finds_the_parent_of_every_leaf_and_the_volumes_tile() {
        let grid = ParentGrid::with_ghost_layers([2, 2, 2], [0.0; 3], [1.0, 2.0, 3.0], 1);
        assert_eq!(grid.dims, [4, 4, 4]);
        let mesh = tiny_mesh(&grid);
        let map = recover_leaf_parents(&mesh, &grid);
        assert_eq!(map.parent.len(), grid.n_cells() * 8);
        // Every leaf of parent p must map to p: the mesh was built in
        // parent-major order, so leaf 8p..8p+8 belong to parent p.
        for p in 0..grid.n_cells() {
            for l in 0..8 {
                assert_eq!(map.parent[8 * p + l], p, "leaf {} of parent {p}", l);
            }
            assert!(map.is_populated(p));
        }
        // The matching volume-weighted restriction, written through the map.
        let r = |fine: &[f64], coarse: &mut [f64]| {
            for c in coarse.iter_mut() {
                *c = 0.0;
            }
            for (l, &p) in map.parent.iter().enumerate() {
                coarse[p] += fine[l] * mesh.volumes[l] / map.parent_volume[p];
            }
        };
        verify_leaf_parent_map(&map, &grid, r, 1e-14, 1e-12).expect("map agrees with operator");
    }

    #[test]
    fn a_map_that_disagrees_with_the_operator_is_rejected() {
        let grid = ParentGrid::with_ghost_layers([2, 2, 2], [0.0; 3], [1.0, 1.0, 1.0], 1);
        let mesh = tiny_mesh(&grid);
        let map = recover_leaf_parents(&mesh, &grid);
        // An operator that drops one child per parent: restrict(1) = 7/8.
        let r = |fine: &[f64], coarse: &mut [f64]| {
            for c in coarse.iter_mut() {
                *c = 0.0;
            }
            for (l, &p) in map.parent.iter().enumerate() {
                if l % 8 == 0 {
                    continue;
                }
                coarse[p] += fine[l] * mesh.volumes[l] / map.parent_volume[p];
            }
        };
        let err = verify_leaf_parent_map(&map, &grid, r, 1e-14, 1e-12)
            .expect_err("a dropped child must be caught");
        match err {
            LeafParentMapError::RestrictOfOneIsNotOne { got, .. } => {
                assert!((got - 0.875).abs() < 1e-12, "got {got}");
            }
            other => panic!("wrong error: {other}"),
        }
    }

    #[test]
    #[should_panic(expected = "falls outside the parent grid")]
    fn a_leaf_outside_the_parent_grid_is_a_hard_failure() {
        let grid = ParentGrid::with_ghost_layers([2, 2, 2], [0.0; 3], [1.0, 1.0, 1.0], 1);
        let mesh = TinyLeafMesh {
            centroids: vec![[100.0, 0.0, 0.0]],
            volumes: vec![1.0],
            geom_rev: field_core::GeometryRevisionCounter::new(),
        };
        let _ = recover_leaf_parents(&mesh, &grid);
    }

    // ── the reduction, and the hole it closes ──

    /// A two-rank all-reduce emulated in one process.
    ///
    /// `Record` is handed to the check on the *peer* rank and captures the
    /// sequence of partial values it reduces; `Replay` is then handed to the
    /// check on rank 0 and combines each of rank 0's partials with the peer's
    /// value at the same position in the sequence. The reduction calls inside
    /// `run` happen in a fixed order with no data-dependent branching between
    /// them, so position is a sound join key — and position is exactly the
    /// information a real all-reduce carries. This buys the hole below a test
    /// with no MPI launcher; `examples/bench_halo_partition`'s `amrmpi` mode is
    /// the same measurement on real ranks.
    #[derive(Default)]
    struct Tape {
        sums: Vec<f64>,
        maxes: Vec<f64>,
        anys: Vec<bool>,
    }

    struct Record<'t>(core::cell::RefCell<&'t mut Tape>);

    impl IdentityReduction for Record<'_> {
        fn sum_f64(&self, local: f64) -> f64 {
            self.0.borrow_mut().sums.push(local);
            local
        }
        fn max_f64(&self, local: f64) -> f64 {
            self.0.borrow_mut().maxes.push(local);
            local
        }
        fn any(&self, local: bool) -> bool {
            self.0.borrow_mut().anys.push(local);
            local
        }
        fn n_ranks(&self) -> usize {
            1
        }
    }

    struct Replay<'t> {
        peer: &'t Tape,
        i_sum: core::cell::Cell<usize>,
        i_max: core::cell::Cell<usize>,
        i_any: core::cell::Cell<usize>,
    }

    impl<'t> Replay<'t> {
        fn new(peer: &'t Tape) -> Self {
            Self {
                peer,
                i_sum: core::cell::Cell::new(0),
                i_max: core::cell::Cell::new(0),
                i_any: core::cell::Cell::new(0),
            }
        }
    }

    impl IdentityReduction for Replay<'_> {
        fn sum_f64(&self, local: f64) -> f64 {
            let i = self.i_sum.get();
            self.i_sum.set(i + 1);
            local + self.peer.sums[i]
        }
        fn max_f64(&self, local: f64) -> f64 {
            let i = self.i_max.get();
            self.i_max.set(i + 1);
            local.max(self.peer.maxes[i])
        }
        fn any(&self, local: bool) -> bool {
            let i = self.i_any.get();
            self.i_any.set(i + 1);
            local || self.peer.anys[i]
        }
        fn n_ranks(&self) -> usize {
            2
        }
    }

    /// A restriction that loses a fixed fraction of every coarse value: a
    /// coarse-level average that forgot one child. `leak = 0.0` is the correct
    /// operator.
    fn leaky_restrict(nc: usize, leak: f64) -> impl Fn(&[f64], &mut [f64]) {
        move |fine: &[f64], coarse: &mut [f64]| {
            for c in 0..nc {
                coarse[c] = (1.0 - leak) * 0.5 * (fine[2 * c] + fine[2 * c + 1]);
            }
        }
    }

    #[test]
    fn serial_reduction_is_bit_identical_to_a_one_rank_all_reduce() {
        // The committed 1-rank numbers in examples/bench_halo_partition/README.md
        // must not move when a call site is routed through a communicator, so the
        // two paths have to agree *exactly*, not to a tolerance.
        let nc = 7;
        let (nf, _) = ladder(nc);
        let r = good_restrict(nc);
        let p = good_prolong(nc);
        let fv = |_: usize| 0.5f64;
        let cv = |_: usize| 1.0f64;
        let check =
            TransferIdentityCheck::new(Level::new(nf, &fv), Level::new(nc, &cv), &r, &p);
        let (u, x, y) = fields(nf, nc);
        let serial = check.run_serial(&u, &x, &y);
        let comm = grass_mpi::SingleProcessComm::new();
        let reduced = check.run(&CommReduction::new(&comm), &u, &x, &y);
        assert_eq!(serial.restrict_integral_rel, reduced.restrict_integral_rel);
        assert_eq!(serial.prolong_integral_rel, reduced.prolong_integral_rel);
        assert_eq!(serial.rpx_max_abs, reduced.rpx_max_abs);
        assert_eq!(serial.adjoint_rel, reduced.adjoint_rel);
        assert_eq!(serial.ranks, 1);
        assert_eq!(reduced.ranks, 1);
    }

    #[test]
    fn two_rank_reduction_rejects_what_rank_zero_calls_exact() {
        // Rank 0's half of a ladder uses the correct operator; rank 1's half
        // loses 1/16 of every coarse value. Rank 0's unreduced residuals are at
        // round-off — it would print PASS — while the reduced ones are percent
        // level. This is the whole defect this module's reduction closes.
        let nc = 6;
        let (nf, _) = ladder(nc);
        let fv = |_: usize| 0.5f64;
        let cv = |_: usize| 1.0f64;
        let p = good_prolong(nc);
        let (u, x, y) = fields(nf, nc);

        // rank 1: the leaky block. Record its partial sums.
        let r1 = leaky_restrict(nc, 0.0625);
        let check1 =
            TransferIdentityCheck::new(Level::new(nf, &fv), Level::new(nc, &cv), &r1, &p);
        let mut tape = Tape::default();
        let local1 = check1.run(&Record(core::cell::RefCell::new(&mut tape)), &u, &x, &y);
        assert!(
            local1.restrict_integral_rel > 1e-3,
            "rank 1 is the broken block: {local1:?}"
        );

        // rank 0: the sound block, both unreduced and reduced against rank 1.
        let r0 = good_restrict(nc);
        let check0 =
            TransferIdentityCheck::new(Level::new(nf, &fv), Level::new(nc, &cv), &r0, &p);
        let rank0_only = check0.run_serial(&u, &x, &y);
        assert!(
            rank0_only.passes(1e-13),
            "the false PASS is the premise of this test: {rank0_only:?}"
        );

        let global = check0.run(&Replay::new(&tape), &u, &x, &y);
        assert_eq!(global.ranks, 2);
        assert!(
            global.restrict_integral_rel > 1e-3,
            "the reduced restriction integral must see rank 1's loss: {global:?}"
        );
        assert!(
            global.adjoint_rel > 1e-3,
            "the reduced inner products must see it too: {global:?}"
        );
        assert!(
            global.rpx_max_abs > 1e-3,
            "the reduced R(P(x)) maximum must see it too: {global:?}"
        );
        assert!(!global.passes(1e-13), "{global:?}");
    }

    #[test]
    fn a_sound_operator_passes_on_both_ranks_and_reduced() {
        // The negative control for the test above: with no leak anywhere, the
        // reduction must not manufacture a failure out of two correct halves.
        let nc = 6;
        let (nf, _) = ladder(nc);
        let fv = |_: usize| 0.5f64;
        let cv = |_: usize| 1.0f64;
        let r = good_restrict(nc);
        let p = good_prolong(nc);
        let (u, x, y) = fields(nf, nc);
        let check = TransferIdentityCheck::new(Level::new(nf, &fv), Level::new(nc, &cv), &r, &p);
        let mut tape = Tape::default();
        let peer = check.run(&Record(core::cell::RefCell::new(&mut tape)), &u, &x, &y);
        assert!(peer.passes(1e-13), "{peer:?}");
        let global = check.run(&Replay::new(&tape), &u, &x, &y);
        assert_eq!(global.ranks, 2);
        assert!(global.passes(1e-13), "{global:?}");
    }

    /// An [`IdentityReduction`] that reports "some other rank said yes" — the
    /// minimum needed to test the collective verdict.
    struct PeerFailed;

    impl IdentityReduction for PeerFailed {
        fn sum_f64(&self, local: f64) -> f64 {
            local
        }
        fn max_f64(&self, local: f64) -> f64 {
            local
        }
        fn any(&self, _local: bool) -> bool {
            true
        }
        fn n_ranks(&self) -> usize {
            2
        }
    }

    #[test]
    fn a_recovery_rejected_on_another_rank_is_rejected_here_too() {
        let grid = ParentGrid::with_ghost_layers([2, 2, 2], [0.0; 3], [1.0, 1.0, 1.0], 1);
        let mesh = tiny_mesh(&grid);
        let map = recover_leaf_parents(&mesh, &grid);
        let r = |fine: &[f64], coarse: &mut [f64]| {
            for c in coarse.iter_mut() {
                *c = 0.0;
            }
            for (l, &p) in map.parent.iter().enumerate() {
                coarse[p] += fine[l] * mesh.volumes[l] / map.parent_volume[p];
            }
        };
        // This rank's own block is sound: the serial check accepts it.
        verify_leaf_parent_map(&map, &grid, r, 1e-14, 1e-12).expect("local map is sound");
        // Reduced over a communicator where someone else rejected it, the verdict
        // flips — which is the point: `Ok` on rank 0 is not a global statement.
        let err = verify_leaf_parent_map_reduced(&map, &grid, r, 1e-14, 1e-12, &PeerFailed)
            .expect_err("a peer rejection must propagate");
        assert_eq!(err, LeafParentMapError::RejectedOnAnotherRank);
        // And with nobody failing, it still accepts.
        verify_leaf_parent_map_reduced(&map, &grid, r, 1e-14, 1e-12, &SerialReduction)
            .expect("no rank failed");
    }

    #[test]
    fn volume_where_excludes_the_ghost_ring_the_neighbour_also_carries() {
        // Interior-only parent volume is what sums across ranks to the global
        // domain volume; total_volume() counts the ghost ring, which the
        // neighbouring rank counts too.
        let grid = ParentGrid::with_ghost_layers([2, 2, 2], [0.0; 3], [1.0, 1.0, 1.0], 1);
        let mesh = tiny_mesh(&grid);
        let map = recover_leaf_parents(&mesh, &grid);
        let interior = |p: usize| {
            let k = p % grid.dims[2];
            let j = (p / grid.dims[2]) % grid.dims[1];
            let i = p / (grid.dims[1] * grid.dims[2]);
            i >= 1 && i + 1 < grid.dims[0] && j >= 1 && j + 1 < grid.dims[1] && k >= 1
                && k + 1 < grid.dims[2]
        };
        let vol = map.volume_where(interior);
        assert!((vol - 1.0).abs() < 1e-14, "interior parent volume {vol}");
        assert!(
            map.total_volume() > vol * 7.0,
            "the ghost ring is most of a 4x4x4 block"
        );
    }
}
