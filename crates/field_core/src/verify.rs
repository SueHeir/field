//! Mesh verification harness: the machinery that lets a mesh-substrate gate be
//! **bitwise, or against a closed form**, rather than approximate.
//!
//! Three groups of things live here, which the module grew in that order:
//!
//! 1. the **halo** harness, which makes a ghost comparison exact (everything
//!    from [`CellOracle`] to [`tally_ghosts`]);
//! 2. the **volume** harness, which makes a cell-integral or inner-product
//!    check exact: [`volume_integral`], [`volume_dot`] and
//!    [`interior_max_abs`] over interior cells only, and
//!    [`analytic_multilinear`] + [`analytic_multilinear_box_integral`], the one
//!    manufactured field whose exact cell average over an axis-aligned box is
//!    its centroid value and which therefore gives a cell-centred tier a
//!    *closed-form* reference instead of a self-consistent one;
//! 3. the **mesh-quality** diagnostics, which say whether a stencil the tier
//!    above is about to build is even admissible on the mesh it was handed:
//!    [`ghost_centroid_deviation`], [`interior_spacing_deviation`] and
//!    [`non_orthogonality`].
//!
//! # The trick the halo half packages
//!
//! Comparing a received ghost against an owner's value to a tolerance proves
//! almost nothing: a transposed index list, a mirrored one, or a one-cell-stale
//! band all land inside any tolerance a smooth field admits. The way to get an
//! exact comparison is to make every expected value a pure function of a cell's
//! **global integer index**, never of its local floating-point centroid. Two
//! ranks that hold the same global cell — one as owner, one as ghost — then
//! evaluate the identical expression on identical inputs, so `==` on `f64` is
//! meaningful and not a floating-point accident.
//!
//! That needs four pieces, and they are what this module is:
//!
//! - [`CellOracle`] — a cell centre from a global index, computed term-for-term
//!   as [`UniformMesh`](crate::UniformMesh) computes it for an interior cell it
//!   owns, including a stretched (explicit-edge) axis.
//! - [`analytic_scalar`] / [`analytic_vec3`] — deliberately non-symmetric test
//!   fields, so a transposed, mirrored or sign-flipped index list cannot pass by
//!   coincidence.
//! - [`POISON`] and [`prefill_interior_and_poison`] — fill the interior from the
//!   *production* geometry and poison every ghost, so "the plan never wrote this
//!   ghost" and "the plan wrote the wrong value here" are distinguishable
//!   outcomes rather than one blurred failure.
//! - [`HaloGeometry`] + [`tally_ghosts`] — classify each ghost by **how many
//!   axes it lies outside the interior on** (1 = face, 2 = edge, 3 = corner) and
//!   count the classes separately, so a face-only plan's missing diagonals are a
//!   *measurement* rather than an assumption, and so a ghost with no owner
//!   anywhere in the global domain becomes a negative control (nothing may write
//!   it).
//!
//! # The trick the volume half packages
//!
//! Three statements a cell-centred tier wants to gate are all statements in the
//! **volume-weighted** inner product `⟨a, b⟩ = Σ_c a_c b_c V_c`, and in no
//! other: conservation of a cell integral across a grid transfer, adjointness
//! of a restriction/prolongation pair, and a discrete `L²` norm. Written out at
//! each call site, that sum acquires the same two defects every time — it
//! includes the ghost band (so a ghost, which is a copy of a cell another rank
//! owns, is counted twice and the "conserved" total is wrong by a
//! surface-to-volume fraction), and it divides by a scale taken over cells the
//! quantity was never defined on. [`volume_integral`] / [`volume_dot`] /
//! [`interior_max_abs`] are those sums with the [`FvMesh::is_local_cell`] mask
//! written once.
//!
//! What they still cannot supply is a *reference*. Conservation and adjointness
//! relate an operator to itself and to its partner, so a pair that is wrong in
//! matching ways passes both. [`analytic_multilinear`] closes that: its exact
//! cell average over an axis-aligned box is its value at the box centroid, so
//! on a cell-centred mesh the exact answer is available pointwise, at round-off,
//! with no mesh refinement and no convergence slope to fit.
//!
//! # The question the mesh-quality half answers
//!
//! The other two halves ask whether a computed answer is right. This one asks
//! something prior: whether the *stencil* a tier is about to build can be right
//! on this mesh at all. [`non_orthogonality`] is the per-face fraction of the
//! centroid-to-centroid vector that a **two-point** flux stencil ignores — `0`
//! on any axis-aligned box mesh (bit-exactly when its face areas are dyadic, to
//! round-off otherwise; see there), `√2/3` at a 2:1 refinement face, and the
//! measured cause of [`crate::operators::two_point_laplacian`]'s loss of order
//! on an adaptive mesh. What makes it the same *kind* of object as the two
//! deviation reductions beside it is that all three are dimensionless or
//! absolute numbers that do **not** shrink under refinement, so one band covers
//! every resolution and the natural place to evaluate them is once, at mesh
//! build, rather than per timestep.
//!
//! # Why the substrate, and who else needs it
//!
//! Nothing here knows any physics; the inputs are a mesh, a global index, a
//! `&[f64]` and two closures. It is the diagnostic half of
//! [`halo`](crate::halo) and [`hierarchy`](crate::hierarchy), and the tiers that
//! ride the same substrate have each been short of it:
//!
//! - **`dev_field_lbm`**, whose D3Q27 stream reads all 26 neighbours and
//!   therefore needs the edge/corner columns of [`GhostTally`] specifically, not
//!   just the face ones.
//! - **`dev_field_fem`**, which needs both halves. Its element stencils read a
//!   diagonal ghost for a mixed derivative, and its `VALIDATION.md` records
//!   multi-rank agreement as checksums to 14 digits, which the halo harness
//!   turns into an exact gate. It then needs exactly [`volume_dot`] for its `L²`
//!   norms and mass-matrix checks — `Q1` nodal interpolation is exact for
//!   multilinears, so [`analytic_multilinear`] gates its projection and
//!   interpolation at round-off instead of at second order — and
//!   [`MeshHierarchy::child_volume_spread`](crate::MeshHierarchy::child_volume_spread)
//!   to know the ladder's grading before it chooses a smoother, since a graded
//!   ladder is what makes a point smoother's convergence anisotropic.
//! - **`dev_soil_mpm`**, which runs the same
//!   [`UniformMesh`](crate::UniformMesh) halo for its background grid and today
//!   has **no halo gate at all**.
//! - **`dev_field_efvm`**, the CFD tier, via `examples/bench_halo_partition`.
//! - A downstream conduction solver, whose enthalpy accounting is the same interior-only
//!   `Σ_c V_c T_c` that `examples/bench_conduction_transient` gates, written out
//!   by hand in both places until now.
//!
//! # Status: diagnostic, not a hot path
//!
//! Everything here is `O(cells)` with allocations, virtual calls and (in the
//! halo half) `sin`/`cos`. It is meant for a gate, a `#[test]`, or a `--verify`
//! start-up check, not for a timestep. The volume reductions are cheap enough
//! for a per-step diagnostic, but they are written for one obvious summation
//! order rather than for accuracy or speed: a solver that needs a compensated or
//! parallel-reduction sum should not route it through here. It is a plain module rather than a `#[cfg(test)]` one on purpose:
//! an integration test in another crate (which is a separate compilation unit)
//! cannot see a `#[cfg(test)]` item, and the tiers above are exactly the
//! consumers that need it from *their* tests.

use crate::mesh::{Face, FvMesh, StructuredMesh, Vec3};
use crate::operators::{dot3, norm3, sub3};
use crate::uniform::UniformMeshConfig;

/// Value written into every ghost cell before an exchange.
///
/// Any ghost still holding it afterwards was not written by the halo plan, which
/// is what separates "never filled" from "filled wrongly". The magnitude is far
/// outside any physical field's range so a surviving poison also shows up in a
/// min/max reduction, and it is not a `NaN`: a `NaN` would make every later
/// arithmetic comparison vacuously false and hide a second defect.
pub const POISON: f64 = -1.234_567_890_123_45e30;

// ───────────────────────── the global oracle ─────────────────────────

/// Cell centres from **global** integer indices, matching
/// [`UniformMesh`](crate::UniformMesh)'s own interior arithmetic bit for bit.
///
/// Build it from the same [`UniformMeshConfig`] the mesh was built from. Each
/// axis term takes the midpoint of the two global edges the mesh slices for an
/// interior cell, so a stretched axis (explicit `x_edges` / `y_edges` /
/// `z_edges`) is exact too. The one exception is a **non-graded x** axis, which
/// reproduces the closed-form expression `lo + i*dx + 0.5*dx` the mesh itself
/// still uses there — the two are algebraically equal but not bitwise equal, and
/// this oracle's whole value is that it matches the mesh bit for bit.
///
/// What it is *for*: an owner's [`cell_centroid`](crate::FvMesh::cell_centroid)
/// must equal `centre(global_index_of_that_cell)` exactly, so filling the
/// interior from the production geometry and comparing ghosts against the oracle
/// pins both the halo index lists *and* the owner's geometry in one check.
#[derive(Clone, Debug)]
pub struct CellOracle {
    origin: Vec3,
    dx: f64,
    /// `Some` only when the config graded x; `None` keeps the closed-form x term.
    x_edges: Option<Vec<f64>>,
    y_edges: Vec<f64>,
    z_edges: Vec<f64>,
}

impl CellOracle {
    /// Build the oracle for a global grid.
    ///
    /// # Panics
    ///
    /// Panics if any explicit `cfg.x_edges` / `cfg.y_edges` / `cfg.z_edges` is
    /// not a usable mesh — wrong length, non-finite, or not strictly increasing
    /// — which is the same contract the mesh builder enforces, there as a
    /// returned [`crate::EdgeArrayError`]. An oracle built on an edge array the
    /// mesh would refuse could only agree with a mesh that does not exist.
    #[must_use]
    pub fn new(cfg: &UniformMeshConfig) -> Self {
        // `axis_edges` is the one validated source of the edges, shared with the
        // mesh builder, so the oracle's arrays are bitwise the mesh's by
        // construction rather than by a restated expression.
        #[allow(clippy::cast_precision_loss)]
        let dx = (cfg.bounds_hi[0] - cfg.bounds_lo[0]) / cfg.nx as f64;
        Self {
            origin: cfg.bounds_lo,
            dx,
            x_edges: cfg.x_edges.as_ref().map(|_| cfg.axis_edges(0)),
            y_edges: cfg.axis_edges(1),
            z_edges: cfg.axis_edges(2),
        }
    }

    /// Cell centre of global cell index `g`.
    ///
    /// # Panics
    ///
    /// Panics if `g[0]`/`g[1]`/`g[2]` is outside the global grid — an
    /// out-of-range global index is a bug in the caller's partition arithmetic,
    /// not a value to extrapolate.
    #[must_use]
    pub fn centre(&self, g: [usize; 3]) -> Vec3 {
        let x = match &self.x_edges {
            Some(e) => 0.5 * (e[g[0]] + e[g[0] + 1]),
            None => {
                #[allow(clippy::cast_precision_loss)]
                let gx = g[0] as f64;
                self.origin[0] + gx * self.dx + 0.5 * self.dx
            }
        };
        [
            x,
            0.5 * (self.y_edges[g[1]] + self.y_edges[g[1] + 1]),
            0.5 * (self.z_edges[g[2]] + self.z_edges[g[2] + 1]),
        ]
    }

    /// Global cell width on axis `axis` (0 = x, 1 = y, 2 = z) at global index
    /// `i`.
    ///
    /// A rank's **ghost-band** spacing is sliced from the same global edge array
    /// wherever the ghost has an owner, so comparing
    /// [`spacing`](StructuredMesh::spacing) against this *is* gateable at exactly
    /// zero there — on a graded axis as much as a uniform one. The two bands
    /// where it is not: a ghost outside the physical domain on a non-periodic
    /// axis (linearly continued off the global end spacing, a modelling choice),
    /// and a ghost on a *periodic* axis, where the index this takes is the
    /// owner's and the ghost's own width is bitwise equal to it but its centre is
    /// one period away. `examples/bench_stretched_ghost_geometry` gates all
    /// three cases against an independently derived closed form.
    ///
    /// # Panics
    ///
    /// Panics if `axis > 2`, or if `i` is outside the global grid on that axis.
    #[must_use]
    pub fn spacing(&self, axis: usize, i: usize) -> f64 {
        match axis {
            0 => match &self.x_edges {
                Some(e) => e[i + 1] - e[i],
                None => self.dx,
            },
            1 => self.y_edges[i + 1] - self.y_edges[i],
            2 => self.z_edges[i + 1] - self.z_edges[i],
            _ => panic!("axis {axis} is not 0, 1 or 2"),
        }
    }
}

// ───────────────────────── non-symmetric test fields ─────────────────────────

/// A deliberately non-symmetric analytic scalar field.
///
/// It has no symmetry under an axis swap, a reflection or a sign flip, so a
/// transposed or mirrored halo index list cannot pass a comparison against it by
/// coincidence. (A field like `x² + y² + z²` would let a wholesale x↔y transpose
/// through unnoticed, which is the failure mode worth catching.)
///
/// Smooth and `O(1)` on the unit cube, so it is also usable as initial data for
/// an advection or relaxation step without introducing its own stiffness.
#[must_use]
pub fn analytic_scalar(c: Vec3) -> f64 {
    let (x, y, z) = (c[0], c[1], c[2]);
    0.370_1 + 1.7 * x - 2.3 * y + 0.9 * z + 4.1 * x * y - 1.3 * y * z * z
        + 2.9 * x * x * x
        + (0.7 * x + 1.1 * y + 1.9 * z).sin()
        + 0.37 * (2.3 * x - 0.9 * y).cos()
}

/// The 3-vector companion to [`analytic_scalar`]: three *independent*
/// non-symmetric components.
///
/// Three different functions, not one function evaluated three times, so a halo
/// packer that strides the wrong way through a multi-component column — writing
/// component 0 into all three slots, or shifting components by one — is caught.
#[must_use]
pub fn analytic_vec3(c: Vec3) -> [f64; 3] {
    [
        analytic_scalar(c),
        2.0 * analytic_scalar(c) - 0.5 * c[0],
        (1.0 + c[1]).ln() - analytic_scalar(c),
    ]
}

// ───────────────── the multilinear closed-form test field ─────────────────

/// A **multilinear** manufactured field: every term is at most first degree in
/// each coordinate.
///
/// That single property is what buys a *closed form* instead of a
/// self-consistency check. The mean of a product of separable coordinates over
/// an axis-aligned box is the product of the coordinate means, so the exact cell
/// average of this field over any axis-aligned box is its value **at the box
/// centroid**:
///
/// ```text
/// (1 / V_box) ∫_box f dV = f(centroid of box)
/// ```
///
/// A cell-centred mesh tier therefore gets an independent reference for free:
/// sampling at [`FvMesh::cell_centroid`] *is* the exact cell average, so
///
/// - restricting exact fine cell averages must reproduce the exact **coarse**
///   cell averages cell by cell — strictly stronger than conservation of the
///   aggregate integral, which an operator can satisfy while redistributing
///   error *inside* a coarse cell;
/// - a projection or an interpolation that is exact for multilinears (`Q1` FEM
///   nodal interpolation, trilinear reconstruction, injection+averaging) can be
///   gated at round-off rather than at its formal order, which is a far sharper
///   test than a convergence slope.
///
/// Asymmetric in all three coordinates, with every cross term present, so no
/// identity can be satisfied by a symmetry cancellation and a transposed index
/// list cannot pass by coincidence.
///
/// # Choosing between this and [`analytic_scalar`]
///
/// [`analytic_scalar`] carries `sin`/`cos` terms, which is right when the check
/// is an identity that holds for *any* field (a halo comparison, adjointness,
/// conservation) — a field whose cell average is nothing nice is the case a
/// solver's residual actually is. The transcendental terms also destroy the
/// closed form, which is why this is a separate function and not a tweak to
/// that one. Use this when the reference itself has to be exact.
#[must_use]
pub fn analytic_multilinear(c: Vec3) -> f64 {
    let (x, y, z) = (c[0], c[1], c[2]);
    0.531 + 1.9 * x - 2.7 * y + 1.1 * z + 3.3 * x * y - 0.7 * y * z + 2.1 * x * z + 1.45 * x * y * z
}

/// `∫ f dV` of [`analytic_multilinear`] over the axis-aligned box `lo..hi`, in
/// closed form: `volume × f(box centroid)`, by the same separability argument.
///
/// Independent of any mesh, which is what makes it a reference rather than a
/// second opinion. Comparing it against [`volume_integral`] over a mesh that
/// tiles the same box pins the edge arrays and — on a
/// [`MeshHierarchy`](crate::MeshHierarchy) — their decimation, with no transfer
/// operator involved at all: geometry only.
///
/// A degenerate box (`hi[a] == lo[a]`) gives `0.0` and an inverted one gives a
/// signed result; neither is special-cased, because the mesh that would produce
/// one is already broken in a way a tolerance should not hide.
#[must_use]
pub fn analytic_multilinear_box_integral(lo: Vec3, hi: Vec3) -> f64 {
    let v: f64 = (0..3).map(|a| hi[a] - lo[a]).product();
    v * analytic_multilinear([
        0.5 * (lo[0] + hi[0]),
        0.5 * (lo[1] + hi[1]),
        0.5 * (lo[2] + hi[2]),
    ])
}

// ──────────── volume-weighted reductions over the interior only ────────────

/// The discrete cell integral `∫ a dV = Σ_c a_c V_c`, over this rank's
/// **interior** cells only.
///
/// Interior-only is the whole point and is not a tolerance question: a ghost is
/// a *copy* of a cell another rank owns, so including it double-counts that
/// cell's contribution and the conservation check it feeds becomes wrong by a
/// surface-to-volume fraction — small enough to look like discretisation error
/// and large enough to swamp the round-off band such a check is actually gated
/// at. The mask is [`FvMesh::is_local_cell`] rather than an index test, as the
/// trait requires: owned cells are interleaved with ghost layers in the flat
/// layout, so `c < n_local_cells()` is not the same set.
///
/// `field` must be sized to [`FvMesh::n_cells_total`] — the ghost-inclusive
/// length every [`FieldData`](crate::FieldData) column is resized to. Passing a
/// shorter interior-only slice is a bug (the indices would be misaligned, not
/// merely short), so it panics instead of truncating.
///
/// `O(cells)` with a virtual call per cell: a gate, a `#[test]` or a
/// per-timestep diagnostic, not an inner loop.
///
/// # Panics
///
/// If `field.len() != mesh.n_cells_total()`.
#[must_use]
pub fn volume_integral<M: FvMesh + ?Sized>(mesh: &M, field: &[f64]) -> f64 {
    assert_eq!(
        field.len(),
        mesh.n_cells_total(),
        "volume_integral: field slice must be ghost-inclusive"
    );
    (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| field[c] * mesh.cell_volume(c))
        .sum()
}

/// The volume-weighted inner product `⟨a, b⟩ = Σ_c a_c b_c V_c`, over this
/// rank's **interior** cells only.
///
/// This is the inner product cell-centred finite-volume and finite-element work
/// is done in: it is the discrete `L²(Ω)` product, so `volume_dot(m, e, e).sqrt()`
/// is an unnormalised `L²` error norm, `volume_dot` against a basis function is
/// a lumped mass-matrix entry, and adjointness of a transfer pair
/// (`⟨P x, y⟩_fine = ⟨x, R y⟩_coarse`) is a statement in *this* product and in no
/// other. Symmetric by construction, and reduces to [`volume_integral`] when
/// either argument is identically `1`.
///
/// Same interior-only rule and the same ghost-inclusive length requirement as
/// [`volume_integral`], for the same reason.
///
/// # Panics
///
/// If either slice's length differs from `mesh.n_cells_total()`.
#[must_use]
pub fn volume_dot<M: FvMesh + ?Sized>(mesh: &M, a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(
        a.len(),
        mesh.n_cells_total(),
        "volume_dot: first slice must be ghost-inclusive"
    );
    assert_eq!(
        b.len(),
        mesh.n_cells_total(),
        "volume_dot: second slice must be ghost-inclusive"
    );
    (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| a[c] * b[c] * mesh.cell_volume(c))
        .sum()
}

// An infinite scale would turn a finite relative error into zero; f64::max drops NaN.
fn finite_max(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a.max(b)
    } else {
        f64::NAN
    }
}

/// `max_c |a_c|` over this rank's **interior** cells only — the scale a
/// relative error is divided by.
///
/// It belongs beside the two integrals rather than in the caller because it must
/// use the *same* interior mask: a scale taken over a poisoned or extrapolated
/// ghost band is not the scale of the quantity being gated, and
/// [`POISON`]-sized denominators turn a failing relative error into a passing
/// one. Not volume-weighted — an `L∞` scale is a max, not a mean.
///
/// Returns NaN for any nonfinite interior value and zero for an empty interior.
///
/// # Panics
///
/// If `field.len() != mesh.n_cells_total()`.
#[must_use]
pub fn interior_max_abs<M: FvMesh + ?Sized>(mesh: &M, field: &[f64]) -> f64 {
    assert_eq!(
        field.len(),
        mesh.n_cells_total(),
        "interior_max_abs: field slice must be ghost-inclusive"
    );
    (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| field[c].abs())
        .fold(0.0, finite_max)
}

// ───────────────────────── ghost classification ─────────────────────────

/// How many axes a cell lies outside the local interior on.
///
/// This is the distinction a face-only halo plan turns on: it writes the
/// [`Face`](GhostClass::Face) ghosts and never the [`Edge`](GhostClass::Edge) or
/// [`Corner`](GhostClass::Corner) ones, so a consumer reading a diagonal gets
/// stale data with no error. Counting the classes separately is what turns that
/// from a comment in `halo.rs` into a number in a gate.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum GhostClass {
    /// Inside the interior on every axis: not a ghost.
    Interior,
    /// Outside on exactly one axis — reachable by a face-only plan.
    Face,
    /// Outside on exactly two axes — one of the 12 edge bands.
    Edge,
    /// Outside on all three axes — one of the 8 corner blocks.
    Corner,
}

impl GhostClass {
    /// Number of axes the cell is outside the interior on: 0, 1, 2 or 3.
    #[must_use]
    pub fn axes_outside(self) -> usize {
        match self {
            GhostClass::Interior => 0,
            GhostClass::Face => 1,
            GhostClass::Edge => 2,
            GhostClass::Corner => 3,
        }
    }

    /// Classify from a count of axes outside the interior.
    ///
    /// # Panics
    ///
    /// Panics if `n > 3`.
    #[must_use]
    pub fn from_axes_outside(n: usize) -> Self {
        match n {
            0 => GhostClass::Interior,
            1 => GhostClass::Face,
            2 => GhostClass::Edge,
            3 => GhostClass::Corner,
            _ => panic!("a 3D cell cannot be outside the interior on {n} axes"),
        }
    }

    /// Whether a face-only halo plan can write this class.
    #[must_use]
    pub fn reachable_by_face_only(self) -> bool {
        matches!(self, GhostClass::Interior | GhostClass::Face)
    }
}

/// Index arithmetic tying one rank's **raw** (ghost-inclusive) cell indices to
/// **global** cell indices, and classifying its ghosts.
///
/// Built from the mesh plus the partition `offset` from
/// [`extent_offset`](crate::uniform::extent_offset) and the global grid
/// dimensions. Holding the three together in one place is the point: every
/// mis-addressed halo check so far has come from a caller recomputing one of
/// them inconsistently with the other two.
#[derive(Clone, Copy, Debug)]
pub struct HaloGeometry {
    /// Ghost layers per side.
    pub ng: usize,
    /// Local interior extent.
    pub dims: [usize; 3],
    /// Ghost-inclusive local extent, `dims[d] + 2*ng`.
    pub total: [usize; 3],
    /// Global cell index of this rank's first interior cell.
    pub offset: [usize; 3],
    /// Global grid dimensions.
    pub global: [usize; 3],
    /// Which axes the halo wraps periodically, as
    /// [`HaloPeriodicity`](crate::HaloPeriodicity) reports them.
    ///
    /// On a wrapped axis a ghost that sits outside the global domain **does**
    /// have an owner — the cell one period away — so
    /// [`global_of`](HaloGeometry::global_of) returns it instead of `None` and it
    /// counts in the class totals rather than in
    /// [`GhostTallyCounts::outside_writes`]. Default all-`false`
    /// ([`from_mesh`](HaloGeometry::from_mesh)); set it with
    /// [`with_periodicity`](HaloGeometry::with_periodicity).
    pub periodic: [bool; 3],
}

impl HaloGeometry {
    /// Build from a mesh and its place in the global grid.
    ///
    /// # Panics
    ///
    /// Panics if `offset[d] + mesh.dims()[d] > global[d]` — the rank claims
    /// cells the global grid does not have, which means `offset`, `global` and
    /// the mesh were not built from one decomposition.
    pub fn from_mesh<M: StructuredMesh>(
        mesh: &M,
        offset: [usize; 3],
        global: [usize; 3],
    ) -> Self {
        let dims = mesh.dims();
        for d in 0..3 {
            assert!(
                offset[d] + dims[d] <= global[d],
                "rank interior [{}, {}) on axis {d} does not fit in a global {} cells",
                offset[d],
                offset[d] + dims[d],
                global[d]
            );
        }
        Self {
            ng: mesh.n_ghost(),
            dims,
            total: mesh.total_dims(),
            offset,
            global,
            periodic: [false; 3],
        }
    }

    /// Declare which axes the halo wraps periodically.
    ///
    /// Pass `mesh.halo_periodicity().axes`. This is what makes the negative
    /// control stay honest on a periodic run: without it every ghost outside the
    /// global domain on a wrapped axis would be counted as "no owner anywhere",
    /// and a plan that correctly filled it would be reported as writing outside
    /// itself.
    #[must_use]
    pub fn with_periodicity(mut self, periodic: [bool; 3]) -> Self {
        self.periodic = periodic;
        self
    }

    /// Global cell index of a raw local index — the index of the cell that
    /// **owns** it — or `None` when the cell lies outside the global domain on a
    /// non-periodic axis.
    ///
    /// `None` is the negative-control case: no rank owns that cell, so a correct
    /// halo plan must never write it. It is not an error.
    ///
    /// On an axis declared periodic by
    /// [`with_periodicity`](Self::with_periodicity) the index is taken **modulo**
    /// the global extent instead, because the owner of a ghost one cell past the
    /// high end of a periodic axis is the cell at the low end. The returned index
    /// is therefore the owner's, not the ghost's own position — which is exactly
    /// what a bitwise "ghost == owner" comparison needs, and is why a ghost on a
    /// wrapped axis keeps an *extrapolated* geometry (the periodic image) while
    /// carrying the owner's *values*.
    #[must_use]
    pub fn global_of(&self, raw: [usize; 3]) -> Option<[usize; 3]> {
        let mut g = [0usize; 3];
        for a in 0..3 {
            let n = i64::try_from(self.global[a]).ok()?;
            let i = i64::try_from(raw[a]).ok()? - i64::try_from(self.ng).ok()?
                + i64::try_from(self.offset[a]).ok()?;
            let i = if (i < 0 || i >= n) && self.periodic[a] {
                i.rem_euclid(n)
            } else {
                i
            };
            if i < 0 || i >= n {
                return None;
            }
            #[allow(clippy::cast_sign_loss)]
            {
                g[a] = i as usize;
            }
        }
        Some(g)
    }

    /// Classify a raw local index by how many axes it lies outside the interior
    /// on.
    #[must_use]
    pub fn ghost_class(&self, raw: [usize; 3]) -> GhostClass {
        GhostClass::from_axes_outside(
            (0..3)
                .filter(|&a| raw[a] < self.ng || raw[a] >= self.ng + self.dims[a])
                .count(),
        )
    }

    /// Visit every **ghost** cell of the mesh once, with its raw index, its flat
    /// cell index, its global index (`None` outside the global domain) and its
    /// class.
    ///
    /// Interior cells are skipped. The visit order is raw lexicographic
    /// (`i`, then `j`, then `k`), which is deterministic and therefore safe to
    /// accumulate a floating-point reduction in.
    pub fn for_each_ghost<M: StructuredMesh>(
        &self,
        mesh: &M,
        f: &mut dyn FnMut([usize; 3], usize, Option<[usize; 3]>, GhostClass),
    ) {
        for ir in 0..self.total[0] {
            for jr in 0..self.total[1] {
                for kr in 0..self.total[2] {
                    let raw = [ir, jr, kr];
                    let c = mesh.idx_raw(ir, jr, kr);
                    if mesh.is_local_cell(c) {
                        continue;
                    }
                    f(raw, c, self.global_of(raw), self.ghost_class(raw));
                }
            }
        }
    }
}

// ───────────────────────── prefill ─────────────────────────

/// Walk every cell once, handing the caller the mesh's **production** centroid
/// for an interior cell and nothing for a ghost.
///
/// `fill(cell, Some(centroid))` — a local cell, at the mesh's own
/// [`cell_centroid`](crate::FvMesh::cell_centroid). That is the *production*
/// value, not an oracle one, which is what makes a later comparison of ghosts
/// against [`CellOracle`] also pin the owner's interior geometry.
///
/// `fill(cell, None)` — a ghost. Write [`POISON`] into **every** column the
/// exchange moves, so a ghost that comes back unwritten is distinguishable from
/// one written wrongly, in every component.
///
/// One closure rather than two so the caller can hold a registry column borrowed
/// mutably across the whole pass.
pub fn prefill_interior_and_poison<M, F>(mesh: &M, mut fill: F)
where
    M: StructuredMesh,
    F: FnMut(usize, Option<Vec3>),
{
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            fill(c, Some(mesh.cell_centroid(c)));
        } else {
            fill(c, None);
        }
    }
}

// ───────────────────────── the tally ─────────────────────────

/// One ghost cell's verdict, as the consumer sees it.
///
/// A filled ghost must have a finite error to count as exact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GhostComparison {
    /// The ghost holds a value other than [`POISON`] — the plan wrote it.
    pub filled: bool,
    /// Every column of the ghost is **bitwise** equal to the owner's value.
    pub exact: bool,
    /// Largest absolute column difference, ignored for unfilled ghosts.
    pub abs_err: f64,
}

impl GhostComparison {
    /// The verdict for a ghost the plan never touched.
    #[must_use]
    pub fn unfilled() -> Self {
        Self {
            filled: false,
            exact: false,
            abs_err: 0.0,
        }
    }
}

/// Per-class ghost counts after a forward exchange.
///
/// The three classes are counted separately because they fail separately: a
/// face-only plan is *correct* with `edge_filled == corner_filled == 0`, and a
/// corner-complete one is correct with `edge_exact == edge_ghosts`. One merged
/// "ghosts OK" number cannot express either statement.
///
/// Only ghosts that have an owner somewhere in the global domain are counted in
/// the class totals; the ones that do not land in [`outside_writes`].
///
/// [`outside_writes`]: GhostTallyCounts::outside_writes
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GhostTallyCounts {
    /// Ghosts outside the interior on exactly one axis, with an owner.
    pub face_ghosts: usize,
    /// Of those, bitwise equal to the owner's value.
    pub face_exact: usize,
    /// Of those, never written by the plan (still [`POISON`]).
    pub face_unfilled: usize,
    /// Ghosts outside on exactly two axes, with an owner.
    pub edge_ghosts: usize,
    /// Of those, written by the plan at all.
    pub edge_filled: usize,
    /// Of those, bitwise equal to the owner's value.
    pub edge_exact: usize,
    /// Ghosts outside on all three axes, with an owner.
    pub corner_ghosts: usize,
    /// Of those, written by the plan at all.
    pub corner_filled: usize,
    /// Of those, bitwise equal to the owner's value.
    pub corner_exact: usize,
    /// Ghosts with **no owner anywhere in the global domain** that were
    /// nevertheless written — the negative control. Must be 0 for any plan.
    pub outside_writes: usize,
}

/// [`GhostTallyCounts`] and worst errors, with nonfinite observations reported as NaN.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GhostTally {
    /// The counts.
    pub counts: GhostTallyCounts,
    /// Largest `abs_err` over every *filled* face ghost. Zero when they are all
    /// bitwise exact, which is the expected result.
    pub face_max_abs_err: f64,
    /// Largest `abs_err` over every filled edge or corner ghost.
    pub diagonal_max_abs_err: f64,
}

impl GhostTally {
    /// Whether every ghost with an owner that the plan *claims* to cover came
    /// back bitwise exact, and nothing outside the global domain was written.
    ///
    /// `diagonals` selects the claim being checked: `true` for a
    /// corner-complete plan (edges and corners must be exact too), `false` for a
    /// face-only one (edges and corners must be **unfilled**, which is the
    /// documented limitation being measured rather than assumed).
    ///
    /// **This does not check that the plan is non-vacuous.** A serial mesh, or a
    /// rank with no owned ghost at all, has `face_ghosts == 0` and passes
    /// trivially — correctly, since there is nothing to get wrong. A *gate* must
    /// additionally require `counts.face_ghosts > 0` on the multi-rank rungs, or
    /// it will go green on a run that exchanged nothing; that requirement
    /// belongs to the caller, which is the only place that knows whether a
    /// decomposition should have produced ghosts (a pencil decomposition
    /// legitimately has no diagonal neighbour).
    #[must_use]
    pub fn passes(&self, diagonals: bool) -> bool {
        let c = &self.counts;
        let faces_ok = c.face_exact == c.face_ghosts && c.face_unfilled == 0;
        let diag_ok = if diagonals {
            c.edge_exact == c.edge_ghosts && c.corner_exact == c.corner_ghosts
        } else {
            c.edge_filled == 0 && c.corner_filled == 0
        };
        faces_ok
            && diag_ok
            && c.outside_writes == 0
            && self.face_max_abs_err.is_finite()
            && self.diagonal_max_abs_err.is_finite()
    }
}

/// Classify and count every ghost after a forward exchange.
///
/// `compare(cell, global)` is the consumer's per-ghost verdict (see
/// [`GhostComparison`]) for a ghost that *has* an owner; `was_written(cell)`
/// answers "did the plan touch this cell" for a ghost that has **no** owner,
/// which is the negative control and must be `false` everywhere.
///
/// Keeping the comparison in the caller is what makes this generic: the harness
/// owns the enumeration, the classification and the arithmetic of counting,
/// while the consumer owns which columns exist and what "equal" means for them.
pub fn tally_ghosts<M, C, W>(
    mesh: &M,
    geom: &HaloGeometry,
    compare: C,
    was_written: W,
) -> GhostTally
where
    M: StructuredMesh,
    C: Fn(usize, [usize; 3]) -> GhostComparison,
    W: Fn(usize) -> bool,
{
    let mut t = GhostTally::default();
    geom.for_each_ghost(mesh, &mut |_raw, c, g, class| {
        let Some(g) = g else {
            if was_written(c) {
                t.counts.outside_writes += 1;
            }
            return;
        };
        let v = compare(c, g);
        let exact = v.filled && v.exact && v.abs_err.is_finite();
        match class {
            GhostClass::Interior => {}
            GhostClass::Face => {
                t.counts.face_ghosts += 1;
                if exact {
                    t.counts.face_exact += 1;
                }
                if v.filled {
                    t.face_max_abs_err = finite_max(t.face_max_abs_err, v.abs_err);
                } else {
                    t.counts.face_unfilled += 1;
                }
            }
            GhostClass::Edge => {
                t.counts.edge_ghosts += 1;
                if v.filled {
                    t.counts.edge_filled += 1;
                    t.diagonal_max_abs_err = finite_max(t.diagonal_max_abs_err, v.abs_err);
                }
                if exact {
                    t.counts.edge_exact += 1;
                }
            }
            GhostClass::Corner => {
                t.counts.corner_ghosts += 1;
                if v.filled {
                    t.counts.corner_filled += 1;
                    t.diagonal_max_abs_err = finite_max(t.diagonal_max_abs_err, v.abs_err);
                }
                if exact {
                    t.counts.corner_exact += 1;
                }
            }
        }
    });
    t
}

// ───────────────────────── geometry deviation ─────────────────────────

/// Largest absolute deviation between a **ghost** cell's own centroid and the
/// global [`CellOracle`]'s centre for the same global cell.
///
/// On a **non-periodic** axis this is gateable at exactly 0, stretched grid
/// included: a ghost with an owner has its edges sliced from the same global
/// array the owner slices, so the two ranks evaluate one expression on one pair
/// of f64s. (It was a *measurement* before the ghost band was sliced rather than
/// extrapolated off the local end spacing, which cost up to 4.04e-02 on a
/// 1.12-stretched 20-cell axis.)
///
/// On a **periodic** axis it is deliberately non-zero and must not be gated:
/// [`HaloGeometry::global_of`] returns the *owner's* index, and a periodic
/// ghost's own centroid is the image one period away. Subtract the period per
/// wrapped axis before comparing, which is what
/// `examples/bench_stretched_ghost_geometry` does.
pub fn ghost_centroid_deviation<M: StructuredMesh>(
    mesh: &M,
    geom: &HaloGeometry,
    oracle: &CellOracle,
) -> f64 {
    let mut dev = 0.0f64;
    geom.for_each_ghost(mesh, &mut |_raw, c, g, _class| {
        if let Some(g) = g {
            let got = mesh.cell_centroid(c);
            let want = oracle.centre(g);
            for a in 0..3 {
                dev = finite_max(dev, (got[a] - want[a]).abs());
            }
        }
    });
    dev
}

/// Largest absolute deviation between the mesh's **interior** cell spacing and
/// the global one, over **all three** axes.
///
/// Unlike [`ghost_centroid_deviation`] this *should* be exactly 0 on every grid,
/// stretched included: an interior cell's edges are sliced from the global edge
/// array, not extrapolated. A non-zero value means the partition offset and the
/// mesh disagree.
///
/// It looped `1..3` -- y and z only -- from the day it was written until
/// 2026-12-05, because x was uniform-only and `spacing(0, i)` could not vary.
/// Once [`UniformMeshConfig::x_edges`](crate::UniformMeshConfig::x_edges) made x
/// gradable, that left a *graded* x axis unchecked by every caller of this
/// function, which is the one axis a wall-normal-in-x problem grades on. The
/// loop is `0..3` now. Nothing a caller already measured moved: on a non-graded
/// x axis the mesh stores `dx = (hi-lo)/nx` in every entry of its `dx_arr` and
/// [`CellOracle::spacing`] returns that same expression, so the x term is
/// bitwise 0 and the max over three axes equals the max over two.
pub fn interior_spacing_deviation<M: StructuredMesh>(
    mesh: &M,
    geom: &HaloGeometry,
    oracle: &CellOracle,
) -> f64 {
    let mut dev = 0.0f64;
    for axis in 0..3 {
        for i in 0..geom.dims[axis] {
            let want = oracle.spacing(axis, geom.offset[axis] + i);
            dev = finite_max(dev, (mesh.spacing(axis, i) - want).abs());
        }
    }
    dev
}

// ───────────────────────── stencil non-orthogonality ─────────────────────────

/// Per-face **non-orthogonality**: `|Δx − n̂(n̂·Δx)| / |n̂·Δx|`, where
/// `Δx = x_other − x_owner` is the centroid-to-centroid vector.
///
/// This is the fraction of `Δx` that a **two-point** face stencil ignores. Every
/// two-point flux — [`crate::operators::two_point_laplacian`], a two-point
/// Fourier heat flux, a gradient reconstructed from one face difference —
/// approximates `∂u/∂n` by `(u_o − u_c)/(n̂·Δx)`, which is only the normal
/// derivative if `Δx` is parallel to `n̂`. When it is not,
///
/// ```text
/// (u_o − u_c)/(n̂·Δx) = ∂_n u + (∇_t u · Δx_t)/(n̂·Δx) + O(h)
/// ```
///
/// and the value returned here is exactly the `|Δx_t| / (n̂·Δx)` multiplying the
/// transverse gradient. It is **dimensionless** and **`h`-independent**, so one
/// band covers every resolution: a mesh family whose non-orthogonality does not
/// shrink under refinement has an `h`-independent gradient error, and a two-point
/// scheme on it is first order at best — or, after division by `V/A ~ h`,
/// *divergent* in the Laplacian.
///
/// Known values:
///
/// | mesh | value |
/// |---|---|
/// | an axis-aligned box mesh whose face areas are powers of two | `0`, **bit-exactly** |
/// | any other axis-aligned box mesh, uniform or stretched, interior or ghost face | `0` to round-off: `≤ 2.1e-16` measured, against a pre-registered band of `1e-15` |
/// | a 2:1 refinement face on a Cartesian base grid | `√2/3 = 0.471404520791032` |
///
/// The round-off floor on the second row is **not** skewness and does not shrink
/// under refinement, so do not read it as one. Its cause is the single
/// floating-point step in the expression: `|A n̂| = sqrt(A·A)` is bit-exactly `A`
/// only when `A` is a power of two, so otherwise the unit normal is off by an ulp
/// and a relative-`O(ε)` sliver of the **normal** component leaks into the
/// transverse residual. Gate this quantity against a small absolute band
/// (`1e-15` is what `examples/bench_mesh_operators` pre-registered and
/// `2.098e-16` is the worst it measured over eighteen cases), not against `== 0`,
/// unless you know your areas are dyadic.
///
/// The `√2/3` is the fine leaf's centre being offset by `dc/4` transversely on
/// **two** axes against a normal separation of `3dc/4`:
/// `|(0, dc/4, dc/4)| / (3dc/4) = √2/3`. `examples/bench_mesh_operators` measures
/// it at `0.4714045207910` on every rung of its AMR ladder and attributes that
/// bench's `−0.94` Laplacian order to it — which is why this is a *measurement*
/// in the substrate rather than an assertion in a bench.
///
/// # Why this is in `verify` and not in `operators`
///
/// It computes no physics and assembles no residual: it is a **mesh-quality
/// diagnostic**, the same kind of thing as [`ghost_centroid_deviation`] and
/// [`interior_spacing_deviation`] beside it, and belongs in a start-up check, a
/// `#[test]`, or a per-rung report rather than in a timestep. Named consumers
/// besides `examples/bench_mesh_operators`:
///
/// - **`dev_field_fem`** element quality: the same ratio on an element's faces is
///   the skewness measure its conditioning degrades with, and it already reports
///   mesh quality per element.
/// - **`dev_field_lbm`**, whose streaming step is a two-point exchange along a
///   lattice link and is only valid on an orthogonal stencil at all — a non-zero
///   value here means a link does not land on a neighbour centre.
/// - **any AMR solver deciding whether it needs a non-orthogonal correction.**
///   That decision is `max_f non_orthogonality(f) > tol`, evaluated once at mesh
///   build, and it is the number to report when the answer is "yes".
/// - Downstream conduction solvers, which ride
///   [`crate::operators::two_point_laplacian`] and therefore inherits exactly
///   this error term.
///
/// # Panics / degenerate faces
///
/// Returns `f64::INFINITY` when `n̂·Δx` is zero — two centroids lying *in* the
/// face plane, which is a degenerate or mis-ordered face rather than a quality
/// issue, and loud is the right answer. `NaN` if the stored `area_normal` has zero
/// length.
///
/// # Example
///
/// ```
/// use field_core::verify::non_orthogonality;
/// use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
///
/// // Dyadic cell widths: the unit normal is bit-exact, so the answer is too.
/// let dyadic = UniformMesh::from_config(&UniformMeshConfig {
///     nx: 4, ny: 4, nz: 4, ng: 1,
///     bounds_lo: [0.0; 3], bounds_hi: [1.0; 3],
///     ..Default::default()
/// });
/// let mut worst = 0.0f64;
/// dyadic.for_each_face(&mut |f| {
///     let skew = non_orthogonality(&dyadic, f);
///     assert!(skew.is_finite());
///     worst = worst.max(skew);
/// });
/// assert_eq!(worst, 0.0, "an orthogonal dyadic mesh is exactly orthogonal");
///
/// // A stretched mesh is still orthogonal, but now only to round-off.
/// let stretched = UniformMesh::from_config(&UniformMeshConfig {
///     nx: 3, ny: 5, nz: 5, ng: 1,
///     bounds_lo: [0.0; 3], bounds_hi: [1.0; 3],
///     y_edges: Some(UniformMeshConfig::geometric_edges(5, 0.0, 1.0, 1.3)),
///     ..Default::default()
/// });
/// let mut worst = 0.0f64;
/// stretched.for_each_face(&mut |f| {
///     let skew = non_orthogonality(&stretched, f);
///     assert!(skew.is_finite());
///     worst = worst.max(skew);
/// });
/// assert!(worst <= 1e-15, "{worst:e} is round-off, not skewness");
/// ```
// The explicit `0..3` axis loop reads as the geometry it is and indexes the
// stored normal alongside the centroid difference; a zip chain would obscure the
// arithmetic, and the arithmetic here is load-bearing (this expression is gated
// bit-for-bit against a hand-computed `√2/3` in `examples/bench_mesh_operators`).
#[allow(clippy::needless_range_loop)]
#[must_use]
pub fn non_orthogonality(mesh: &dyn FvMesh, f: &Face) -> f64 {
    let dx = sub3(mesh.cell_centroid(f.other), mesh.cell_centroid(f.owner));
    let a = norm3(f.area_normal);
    let dn = dot3(f.area_normal, dx) / a;
    let mut t = 0.0f64;
    for d in 0..3 {
        let nd = f.area_normal[d] / a;
        let td = dx[d] - nd * dn;
        t += td * td;
    }
    t.sqrt() / dn.abs()
}

/// The label a record gives the machine it was made on.
///
/// `MAC_RUN_HOST` if it is set and not empty, else `<os>-<arch>`, for example
/// `linux-x86_64` or `macos-arm64`. The machine's own network name is never
/// read, so it cannot end up in a committed record.
pub fn host_label() -> String {
    host_label_from(
        std::env::var("MAC_RUN_HOST").ok().as_deref(),
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

fn host_label_from(given: Option<&str>, os: &str, arch: &str) -> String {
    match given.map(str::trim).filter(|s| !s.is_empty()) {
        Some(label) => label.to_string(),
        // Apple's own name for the architecture, as `uname -m` prints it.
        None if os == "macos" && arch == "aarch64" => "macos-arm64".to_string(),
        None => format!("{os}-{arch}"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn host_label_prefers_the_given_label_and_is_otherwise_the_platform() {
        use super::host_label_from;
        assert_eq!(host_label_from(Some("node-a"), "linux", "x86_64"), "node-a");
        assert_eq!(host_label_from(None, "linux", "x86_64"), "linux-x86_64");
        assert_eq!(
            host_label_from(Some(" "), "linux", "aarch64"),
            "linux-aarch64"
        );
        assert_eq!(host_label_from(None, "macos", "aarch64"), "macos-arm64");
    }

    use super::*;
    use crate::uniform::{extent_offset, UniformMesh, UniformMeshConfig};

    fn cfg(n: [usize; 3], ng: usize) -> UniformMeshConfig {
        UniformMeshConfig {
            nx: n[0],
            ny: n[1],
            nz: n[2],
            ng,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [1.0, 2.0, 3.0],
            ..Default::default()
        }
    }

    const NONFINITE: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

    #[test]
    fn nonfinite_interior_invalidates_scale_but_ghosts_do_not() {
        let mesh = UniformMesh::from_config(&cfg([3, 2, 2], 1));
        for bad in NONFINITE {
            let mut field = vec![bad; mesh.n_cells_total()];
            prefill_interior_and_poison(&mesh, |c, centre| {
                if centre.is_some() {
                    field[c] = -3.0;
                }
            });
            assert_eq!(interior_max_abs(&mesh, &field), 3.0);
            field[mesh.idx_raw(1, 1, 1)] = bad;
            assert!(interior_max_abs(&mesh, &field).is_nan());
        }
    }

    #[test]
    fn nonfinite_filled_errors_defeat_exact_claims() {
        let mesh = UniformMesh::from_config(&cfg([2; 3], 1));
        let geom = HaloGeometry::from_mesh(&mesh, [1; 3], [4; 3]);
        for bad in NONFINITE {
            for raw in [[0, 1, 1], [0, 0, 1], [0, 0, 0]] {
                let target = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let tally = tally_ghosts(
                    &mesh,
                    &geom,
                    |c, _| GhostComparison {
                        filled: true,
                        exact: true,
                        abs_err: if c == target { bad } else { 0.0 },
                    },
                    |_| false,
                );
                assert!(!tally.passes(true));
                let counts = tally.counts;
                assert_eq!(
                    counts.face_exact + counts.edge_exact + counts.corner_exact + 1,
                    counts.face_ghosts + counts.edge_ghosts + counts.corner_ghosts
                );
                let face = geom.ghost_class(raw) == GhostClass::Face;
                assert_eq!(tally.face_max_abs_err.is_finite(), !face);
                assert_eq!(tally.diagonal_max_abs_err.is_finite(), face);
            }
        }
    }

    #[test]
    fn nonfinite_unfilled_diagonals_do_not_affect_face_only_claims() {
        let mesh = UniformMesh::from_config(&cfg([2; 3], 1));
        let geom = HaloGeometry::from_mesh(&mesh, [1; 3], [4; 3]);
        for bad in NONFINITE {
            let tally = tally_ghosts(
                &mesh,
                &geom,
                |_, g| {
                    let face = g.iter().filter(|&&i| i == 0 || i == 3).count() == 1;
                    GhostComparison {
                        filled: face,
                        exact: face,
                        abs_err: if face { 0.0 } else { bad },
                    }
                },
                |_| false,
            );
            assert_eq!(tally.diagonal_max_abs_err, 0.0);
            assert!(tally.passes(false));
            assert!(!GhostTally {
                face_max_abs_err: bad,
                ..tally
            }
            .passes(false));
        }
    }

    #[test]
    fn nonfinite_geometry_deviations_survive_later_finite_axes() {
        let config = cfg([4; 3], 1);
        let mesh = UniformMesh::from_config_decomposed(&config, [2, 1, 1], [0; 3]);
        let geom = HaloGeometry::from_mesh(&mesh, [0; 3], [4; 3]);
        for bad in NONFINITE {
            let mut oracle = CellOracle::new(&config);
            oracle.dx = bad;
            assert!(!ghost_centroid_deviation(&mesh, &geom, &oracle).is_finite());
            assert!(!interior_spacing_deviation(&mesh, &geom, &oracle).is_finite());
        }
    }

    #[test]
    fn analytic_field_has_no_symmetry_a_transpose_could_hide_behind() {
        let c = [0.31, 0.57, 0.83];
        assert_ne!(analytic_scalar(c), analytic_scalar([c[1], c[0], c[2]]));
        assert_ne!(analytic_scalar(c), analytic_scalar([c[0], c[2], c[1]]));
        assert_ne!(analytic_scalar(c), analytic_scalar([-c[0], c[1], c[2]]));
        assert_ne!(analytic_scalar(c), -analytic_scalar([-c[0], -c[1], -c[2]]));
        // The three vector components are independent functions, so a packer
        // that replicated component 0 would be caught.
        let v = analytic_vec3(c);
        assert_ne!(v[0], v[1]);
        assert_ne!(v[0], v[2]);
        assert_ne!(v[1], v[2]);
    }

    #[test]
    fn oracle_centre_is_bitwise_equal_to_the_owner_centroid() {
        // Uniform and stretched, serial and decomposed: the oracle must agree
        // with the production geometry *exactly* on every interior cell, or the
        // whole bitwise halo gate rests on nothing.
        for stretch in [false, true] {
            let mut c = cfg([8, 6, 6], 2);
            if stretch {
                let n = c.ny;
                let mut e = Vec::with_capacity(n + 1);
                let mut x = c.bounds_lo[1];
                let mut w = 1.0f64;
                let mut tot = 0.0;
                let ws: Vec<f64> = (0..n)
                    .map(|_| {
                        let v = w;
                        w *= 1.17;
                        tot += v;
                        v
                    })
                    .collect();
                e.push(x);
                for wi in &ws {
                    x += (c.bounds_hi[1] - c.bounds_lo[1]) * wi / tot;
                    e.push(x);
                }
                let last = e.len() - 1;
                e[last] = c.bounds_hi[1];
                c.y_edges = Some(e);
            }
            let oracle = CellOracle::new(&c);
            let global = [c.nx, c.ny, c.nz];
            for (decomp, pos) in [
                ([1, 1, 1], [0, 0, 0]),
                ([2, 1, 1], [1, 0, 0]),
                ([1, 2, 1], [0, 1, 0]),
                ([1, 1, 3], [0, 0, 2]),
            ] {
                let (extent, offset) = extent_offset(global, decomp, pos);
                let mesh = UniformMesh::from_config_decomposed(&c, decomp, pos);
                assert_eq!(mesh.dims(), extent);
                let ng = mesh.n_ghost();
                for i in 0..extent[0] {
                    for j in 0..extent[1] {
                        for k in 0..extent[2] {
                            let cell = mesh.idx_raw(i + ng, j + ng, k + ng);
                            let got = mesh.cell_centroid(cell);
                            let want = oracle.centre([
                                offset[0] + i,
                                offset[1] + j,
                                offset[2] + k,
                            ]);
                            assert_eq!(
                                got, want,
                                "stretch={stretch} decomp={decomp:?} pos={pos:?} \
                                 cell=({i},{j},{k}): {got:?} != {want:?}"
                            );
                        }
                    }
                }
                let geom = HaloGeometry::from_mesh(&mesh, offset, global);
                assert_eq!(
                    interior_spacing_deviation(&mesh, &geom, &oracle),
                    0.0,
                    "interior spacing must be sliced from the global edges"
                );
            }
        }
    }

    #[test]
    fn interior_spacing_deviation_checks_a_graded_x_axis() {
        // `interior_spacing_deviation` looped `1..3` until 2026-12-05, so a
        // *graded x* axis -- the one a wall-normal-in-x problem grades on -- was
        // not checked by any caller. Two halves here: the gate (it is exactly 0
        // on a correct graded-x mesh, serial and with the cut inside x), and the
        // falsification (it is non-zero when the x spacing disagrees, which is
        // what the `1..3` loop could not see).
        let mut c = cfg([16, 6, 4], 2);
        c.x_edges = Some(UniformMeshConfig::geometric_edges(16, 0.0, 1.0, 1.12));
        let global = [c.nx, c.ny, c.nz];
        let oracle = CellOracle::new(&c);

        // The x grading has to be real, or both halves below are vacuous.
        let e = c.x_edges.as_ref().unwrap();
        assert!(
            (e[1] - e[0]) < 0.5 * (e[16] - e[15]),
            "the fixture's x axis must actually be graded"
        );

        for (decomp, pos) in [
            ([1, 1, 1], [0, 0, 0]),
            ([2, 1, 1], [1, 0, 0]),
            ([4, 1, 1], [2, 0, 0]),
            ([2, 2, 1], [1, 1, 0]),
        ] {
            let (_extent, offset) = extent_offset(global, decomp, pos);
            let mesh = UniformMesh::from_config_decomposed(&c, decomp, pos);
            let geom = HaloGeometry::from_mesh(&mesh, offset, global);
            assert_eq!(
                interior_spacing_deviation(&mesh, &geom, &oracle),
                0.0,
                "graded-x interior spacing must be sliced from the global x \
                 edges: decomp={decomp:?} pos={pos:?}"
            );
        }

        // Falsification: an oracle graded on x with a *different* ratio, y and z
        // untouched. The deviation must now be non-zero and must come from x.
        let mut wrong = c.clone();
        wrong.x_edges = Some(UniformMeshConfig::geometric_edges(16, 0.0, 1.0, 1.30));
        let wrong_oracle = CellOracle::new(&wrong);
        let mesh = UniformMesh::from_config(&c);
        let geom = HaloGeometry::from_mesh(&mesh, [0, 0, 0], global);
        let dev = interior_spacing_deviation(&mesh, &geom, &wrong_oracle);
        assert!(
            dev > 1e-3,
            "a wrong x grading must be caught, but the deviation was {dev:e} -- \
             this test is no longer checking the x axis"
        );
        // And the y/z terms alone are still 0, so `dev` is the x axis talking.
        let mut yz_only = 0.0f64;
        for axis in 1..3 {
            for i in 0..geom.dims[axis] {
                let want = wrong_oracle.spacing(axis, geom.offset[axis] + i);
                yz_only = finite_max(yz_only, (mesh.spacing(axis, i) - want).abs());
            }
        }
        assert_eq!(
            yz_only, 0.0,
            "the y/z terms must be clean, or the falsification is not about x"
        );
    }

    #[test]
    fn ghost_classes_count_the_axes_a_cell_is_outside_on() {
        let c = cfg([4, 4, 4], 1);
        let mesh = UniformMesh::from_config(&c);
        let global = [c.nx, c.ny, c.nz];
        let geom = HaloGeometry::from_mesh(&mesh, [0, 0, 0], global);
        // One ghost layer on a 4^3 interior: 6*16 faces, 12*4 edges, 8 corners.
        let mut n = [0usize; 4];
        geom.for_each_ghost(&mesh, &mut |_raw, _c, _g, class| {
            n[class.axes_outside()] += 1;
        });
        assert_eq!(n[0], 0, "an interior cell is not a ghost");
        assert_eq!(n[1], 6 * 16);
        assert_eq!(n[2], 12 * 4);
        assert_eq!(n[3], 8);
        assert!(GhostClass::Face.reachable_by_face_only());
        assert!(!GhostClass::Edge.reachable_by_face_only());
        assert!(!GhostClass::Corner.reachable_by_face_only());
    }

    #[test]
    fn serial_ghosts_all_lie_outside_the_global_domain() {
        // A serial mesh's halo plan is empty, so every ghost is a
        // negative-control cell: `global_of` must be None for all of them.
        let c = cfg([3, 3, 3], 2);
        let mesh = UniformMesh::from_config(&c);
        let geom = HaloGeometry::from_mesh(&mesh, [0, 0, 0], [c.nx, c.ny, c.nz]);
        let mut owned = 0;
        geom.for_each_ghost(&mesh, &mut |_raw, _c, g, _class| {
            if g.is_some() {
                owned += 1;
            }
        });
        assert_eq!(owned, 0);
    }

    #[test]
    fn tally_counts_an_untouched_face_only_plan_as_unfilled_not_exact() {
        let c = cfg([4, 4, 4], 1);
        let mesh = UniformMesh::from_config(&c);
        // Pretend this rank is the middle of a 3x3x3 grid of 4-cell blocks, so
        // every ghost has an owner and none is a negative control.
        let geom = HaloGeometry::from_mesh(&mesh, [4, 4, 4], [12, 12, 12]);
        let t = tally_ghosts(
            &mesh,
            &geom,
            |_c, _g| GhostComparison::unfilled(),
            |_c| false,
        );
        assert_eq!(t.counts.face_ghosts, 6 * 16);
        assert_eq!(t.counts.face_unfilled, 6 * 16);
        assert_eq!(t.counts.face_exact, 0);
        assert_eq!(t.counts.edge_filled, 0);
        assert_eq!(t.counts.outside_writes, 0);
        assert!(!t.passes(false), "unfilled faces must fail a face-only claim");
        // Now the same geometry with every ghost exact: both claims pass.
        let t = tally_ghosts(
            &mesh,
            &geom,
            |_c, _g| GhostComparison {
                filled: true,
                exact: true,
                abs_err: 0.0,
            },
            |_c| false,
        );
        assert!(t.passes(true));
        assert!(!t.passes(false), "a face-only claim forbids filled diagonals");
    }

    #[test]
    fn prefill_splits_interior_from_ghost_exactly_as_the_mesh_does() {
        let c = cfg([3, 2, 2], 1);
        let mesh = UniformMesh::from_config(&c);
        let n_total = mesh.n_cells_total();
        let mut vals = vec![0.0f64; n_total];
        let mut n_int = 0;
        prefill_interior_and_poison(&mesh, |cell, cc| match cc {
            Some(cc) => {
                vals[cell] = analytic_scalar(cc);
                n_int += 1;
            }
            None => vals[cell] = POISON,
        });
        assert_eq!(n_int, 3 * 2 * 2);
        assert_eq!(vals.iter().filter(|v| **v == POISON).count(), n_total - n_int);
        assert!(!POISON.is_nan(), "POISON must compare, not poison comparisons");
    }

    // ───────────────── the volume harness ─────────────────

    /// The band every closed-form check below is gated at, and the same `1e-13`
    /// `examples/bench_hierarchy_restrict` fixed as its `ROUNDOFF`: the largest
    /// sum here is 8192 cells, `sqrt(N)·eps ≈ 2e-14`, so this is ~450 eps —
    /// loose enough to absorb a summation-order / FMA difference between x86_64
    /// and aarch64 and still nine orders below any defect it separates from.
    const ROUNDOFF: f64 = 1.0e-13;

    /// `32 x 32 x 8` on `[0,1.3] x [0,0.75] x [0,0.45]`, the ladder base
    /// `hierarchy.rs` and `bench_hierarchy_restrict` both use, in four flavours
    /// of y/z edge array.
    fn volume_cases() -> Vec<(&'static str, UniformMeshConfig)> {
        let base = UniformMeshConfig {
            nx: 32,
            ny: 32,
            nz: 8,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.3, 0.75, 0.45],
            ..Default::default()
        };
        // Deliberately irregular rather than graded: a geometric ladder has a
        // constant ratio between neighbours, so an implementation that got the
        // *ordering* of the edge array wrong could still land near the right
        // integral. This one cannot be reproduced by any smooth rule, and its
        // widest and narrowest cells differ by 14x.
        let mut lumpy = Vec::with_capacity(33);
        let weights: Vec<f64> = (0..32)
            .map(|i| 1.0 + 13.0 * ((i * 7) % 11) as f64 / 10.0)
            .collect();
        let tot: f64 = weights.iter().sum();
        let mut x = 0.0f64;
        lumpy.push(0.0);
        for w in &weights {
            x += 0.75 * w / tot;
            lumpy.push(x);
        }
        let last = lumpy.len() - 1;
        lumpy[last] = 0.75;

        vec![
            ("uniform", base.clone()),
            ("stretched_y1.12", base.clone().geometric_y_edges(1.12)),
            (
                "stretched_yz",
                base.clone().geometric_y_edges(1.12).geometric_z_edges(1.20),
            ),
            (
                "unequal_children",
                UniformMeshConfig {
                    y_edges: Some(lumpy),
                    ..base.clone()
                }
                .geometric_z_edges(1.20),
            ),
        ]
    }

    #[test]
    fn the_multilinear_field_integrates_to_its_closed_form_on_every_edge_array() {
        // The claim: because `analytic_multilinear`'s exact cell average over an
        // axis-aligned box is its centroid value, sampling it at
        // `cell_centroid` and summing `Σ v_c f_c` is the exact domain integral
        // in real arithmetic -- on *any* edge array, graded or lumpy, not only
        // on a uniform one. So this is a closed-form check on the mesh geometry
        // (the edge arrays and the volumes built from them) that involves no
        // operator and no refinement study at all.
        let want = analytic_multilinear_box_integral([0.0; 3], [1.3, 0.75, 0.45]);
        assert!(
            want.abs() > 0.1,
            "a near-zero reference would make `rel` meaningless"
        );
        for (name, cfg) in volume_cases() {
            let mesh = UniformMesh::from_config(&cfg);
            let f: Vec<f64> = (0..mesh.n_cells_total())
                .map(|c| analytic_multilinear(mesh.cell_centroid(c)))
                .collect();
            let got = volume_integral(&mesh, &f);
            let rel = (got - want).abs() / want.abs();
            println!("VOLINT case={name} got={got:e} want={want:e} rel={rel:e}");
            assert!(
                rel < ROUNDOFF,
                "case {name}: integral off by {rel:e} relative"
            );
        }
    }

    #[test]
    fn a_field_that_is_not_multilinear_misses_the_closed_form_visibly() {
        // The negative control the check above needs: if the centroid rule held
        // for any smooth field, the test would be measuring nothing about
        // multilinearity. `analytic_scalar` has `x^3` and `sin` terms, so its
        // centroid sample is only second-order accurate and must miss by far
        // more than `ROUNDOFF` on the same mesh.
        let (_, cfg) = volume_cases().remove(0);
        let mesh = UniformMesh::from_config(&cfg);
        let f: Vec<f64> = (0..mesh.n_cells_total())
            .map(|c| analytic_scalar(mesh.cell_centroid(c)))
            .collect();
        let quad = volume_integral(&mesh, &f);
        // Reference: the same integral by refined midpoint quadrature, 8x per
        // axis, which is 64x more accurate than the cell-centred sample.
        let mut fine_cfg = cfg.clone();
        fine_cfg.nx *= 8;
        fine_cfg.ny *= 8;
        fine_cfg.nz *= 8;
        let fine = UniformMesh::from_config(&fine_cfg);
        let ff: Vec<f64> = (0..fine.n_cells_total())
            .map(|c| analytic_scalar(fine.cell_centroid(c)))
            .collect();
        let want = volume_integral(&fine, &ff);
        let rel = (quad - want).abs() / want.abs();
        println!("VOLINT nonmultilinear rel={rel:e}");
        assert!(
            rel > 1.0e-6,
            "a non-multilinear field should miss the centroid rule visibly; \
             got {rel:e}, so the closed-form test above proves less than claimed"
        );
    }

    #[test]
    fn volume_dot_is_symmetric_and_agrees_with_a_hand_summed_reference() {
        for (name, cfg) in volume_cases() {
            let mesh = UniformMesh::from_config(&cfg);
            let n = mesh.n_cells_total();
            let a: Vec<f64> = (0..n)
                .map(|c| analytic_scalar(mesh.cell_centroid(c)))
                .collect();
            let b: Vec<f64> = (0..n)
                .map(|c| analytic_multilinear(mesh.cell_centroid(c)))
                .collect();

            // Symmetry, bitwise: `a_c b_c` and `b_c a_c` are the same product in
            // IEEE arithmetic and the mask and traversal order are the same, so
            // this is `==` and not a tolerance.
            assert_eq!(
                volume_dot(&mesh, &a, &b),
                volume_dot(&mesh, &b, &a),
                "case {name}: volume_dot is not symmetric"
            );

            // The hand-summed reference: the same sum written out the way a
            // caller would have written it before this helper existed, with an
            // independent accumulator and the multiplication grouped the other
            // way. Gated relatively rather than bitwise because the grouping
            // differs.
            let mut acc = 0.0f64;
            for c in 0..n {
                if mesh.is_local_cell(c) {
                    acc += mesh.cell_volume(c) * (a[c] * b[c]);
                }
            }
            let got = volume_dot(&mesh, &a, &b);
            let rel = (got - acc).abs() / acc.abs();
            println!("VOLDOT case={name} got={got:e} hand={acc:e} rel={rel:e}");
            assert!(
                rel < ROUNDOFF,
                "case {name}: volume_dot off by {rel:e} from the hand sum"
            );

            // And `⟨a, 1⟩` is the integral of `a`, which is the relationship the
            // two helpers are documented to have.
            let ones = vec![1.0f64; n];
            assert_eq!(
                volume_dot(&mesh, &a, &ones),
                volume_integral(&mesh, &a),
                "case {name}: volume_dot against 1 must be volume_integral"
            );
        }
    }

    #[test]
    fn a_poisoned_ghost_cannot_change_an_interior_only_reduction() {
        // The interior-only mask, proven rather than asserted: fill the ghost
        // band with `POISON`, which is 1e30 and so would dominate every one of
        // these reductions by thirty orders of magnitude if a single ghost cell
        // leaked in. Run decomposed as well as serial, because a decomposed mesh
        // is where ghosts actually have owners and where `is_local_cell` is not
        // the same set as `c < n_local_cells()`.
        for (name, cfg) in volume_cases() {
            for (decomp, pos) in [([1, 1, 1], [0, 0, 0]), ([2, 2, 1], [1, 0, 0])] {
                let mesh = UniformMesh::from_config_decomposed(&cfg, decomp, pos);
                let n = mesh.n_cells_total();
                let mut clean = vec![0.0f64; n];
                let mut poisoned = vec![0.0f64; n];
                let mut n_ghost = 0usize;
                prefill_interior_and_poison(&mesh, |c, cc| match cc {
                    Some(cc) => {
                        let v = analytic_multilinear(cc);
                        clean[c] = v;
                        poisoned[c] = v;
                    }
                    None => {
                        // `clean` gets a finite, *wrong* value in the ghost band
                        // and `poisoned` gets POISON: if either reduction read a
                        // ghost the two would differ, and the POISON arm says so
                        // unmissably instead of by a last-digit wobble.
                        clean[c] = 7.0;
                        poisoned[c] = POISON;
                        n_ghost += 1;
                    }
                });
                assert!(
                    n_ghost > 0,
                    "case {name} {decomp:?}: no ghosts, nothing proven"
                );

                for (lbl, got, want) in [
                    (
                        "volume_integral",
                        volume_integral(&mesh, &poisoned),
                        volume_integral(&mesh, &clean),
                    ),
                    (
                        "volume_dot",
                        volume_dot(&mesh, &poisoned, &poisoned),
                        volume_dot(&mesh, &clean, &clean),
                    ),
                    (
                        "interior_max_abs",
                        interior_max_abs(&mesh, &poisoned),
                        interior_max_abs(&mesh, &clean),
                    ),
                ] {
                    assert_eq!(
                        got, want,
                        "case {name} decomp={decomp:?}: {lbl} changed when the \
                         ghost band was poisoned -- it is reading ghosts"
                    );
                    assert!(
                        got.abs() < 1.0e3,
                        "case {name} decomp={decomp:?}: {lbl} returned {got:e}, \
                         which is POISON-sized"
                    );
                }
            }
        }
    }

    #[test]
    fn the_closed_form_box_integral_is_the_mesh_free_half_of_the_reference() {
        // Two properties of `analytic_multilinear_box_integral` on its own, so a
        // failure of the mesh check above cannot be blamed on the reference:
        // additivity under splitting a box (which is what makes it a volume
        // integral at all), and zero on a degenerate box.
        let (lo, hi) = ([0.1, -0.3, 0.2], [1.4, 0.45, 0.65]);
        let whole = analytic_multilinear_box_integral(lo, hi);
        let mid = 0.5 * (lo[1] + hi[1]);
        let left = analytic_multilinear_box_integral(lo, [hi[0], mid, hi[2]]);
        let right = analytic_multilinear_box_integral([lo[0], mid, lo[2]], hi);
        let rel = (left + right - whole).abs() / whole.abs();
        assert!(
            rel < ROUNDOFF,
            "box integral is not additive under a split: {rel:e}"
        );
        assert_eq!(
            analytic_multilinear_box_integral(lo, [lo[0], hi[1], hi[2]]),
            0.0
        );
        // And the field itself is asymmetric in all three coordinates, so no
        // index transposition can pass a check against it by coincidence.
        let c = [0.31, 0.57, 0.83];
        assert_ne!(
            analytic_multilinear(c),
            analytic_multilinear([c[1], c[0], c[2]])
        );
        assert_ne!(
            analytic_multilinear(c),
            analytic_multilinear([c[0], c[2], c[1]])
        );
        assert_ne!(
            analytic_multilinear(c),
            analytic_multilinear([c[2], c[1], c[0]])
        );
    }

    #[test]
    #[should_panic(expected = "must be ghost-inclusive")]
    fn an_interior_only_slice_is_rejected_rather_than_misindexed() {
        let mesh = UniformMesh::from_config(&cfg([4, 4, 4], 1));
        let short = vec![1.0f64; mesh.n_local_cells()];
        let _ = volume_integral(&mesh, &short);
    }

    #[test]
    #[should_panic(expected = "does not fit in a global")]
    fn a_rank_claiming_cells_the_global_grid_lacks_is_a_hard_failure() {
        let c = cfg([4, 4, 4], 1);
        let mesh = UniformMesh::from_config(&c);
        let _ = HaloGeometry::from_mesh(&mesh, [2, 0, 0], [4, 4, 4]);
    }
}
