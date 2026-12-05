//! Halo-exchange verification harness: the machinery that lets a halo gate be
//! **bitwise** rather than approximate.
//!
//! # The trick this module packages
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
//! # Why the substrate, and who else needs it
//!
//! Nothing here knows any physics; the inputs are a mesh, a global index and two
//! closures. It is the diagnostic half of [`halo`](crate::halo), and the tiers
//! that ride the same halo have each been short of it:
//!
//! - **`dev_field_lbm`**, whose D3Q27 stream reads all 26 neighbours and
//!   therefore needs the edge/corner columns of [`GhostTally`] specifically, not
//!   just the face ones.
//! - **`dev_field_fem`**, whose element stencils read a diagonal ghost for a
//!   mixed derivative; its `VALIDATION.md` records multi-rank agreement as
//!   checksums to 14 digits, which this harness turns into an exact gate.
//! - **`dev_soil_mpm`**, which runs the same
//!   [`UniformMesh`](crate::UniformMesh) halo for its background grid and today
//!   has **no halo gate at all**.
//! - **`dev_field_efvm`**, the CFD tier, via `examples/bench_halo_partition`.
//!
//! # Status: diagnostic, not a hot path
//!
//! Everything here is `O(cells)` with allocations and `sin`/`cos` calls. It is
//! meant for a gate, a `#[test]`, or a `--verify` start-up check, not for a
//! timestep. It is a plain module rather than a `#[cfg(test)]` one on purpose:
//! an integration test in another crate (which is a separate compilation unit)
//! cannot see a `#[cfg(test)]` item, and the tiers above are exactly the
//! consumers that need it from *their* tests.

use crate::mesh::{StructuredMesh, Vec3};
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
    /// Panics if `cfg.x_edges` / `cfg.y_edges` / `cfg.z_edges` is `Some` with a
    /// length other than `nx + 1` / `ny + 1` / `nz + 1` — the same contract the
    /// mesh builder asserts.
    #[must_use]
    pub fn new(cfg: &UniformMeshConfig) -> Self {
        let edges = |n: usize, lo: f64, hi: f64, user: &Option<Vec<f64>>| -> Vec<f64> {
            if let Some(e) = user {
                assert_eq!(e.len(), n + 1, "edges must have length n+1 = {}", n + 1);
                e.clone()
            } else {
                #[allow(clippy::cast_precision_loss)]
                (0..=n)
                    .map(|i| lo + (i as f64) * (hi - lo) / (n as f64))
                    .collect()
            }
        };
        #[allow(clippy::cast_precision_loss)]
        let dx = (cfg.bounds_hi[0] - cfg.bounds_lo[0]) / cfg.nx as f64;
        Self {
            origin: cfg.bounds_lo,
            dx,
            x_edges: cfg
                .x_edges
                .as_ref()
                .map(|_| edges(cfg.nx, cfg.bounds_lo[0], cfg.bounds_hi[0], &cfg.x_edges)),
            y_edges: edges(cfg.ny, cfg.bounds_lo[1], cfg.bounds_hi[1], &cfg.y_edges),
            z_edges: edges(cfg.nz, cfg.bounds_lo[2], cfg.bounds_hi[2], &cfg.z_edges),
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
/// `exact` is the gate; `filled` separates "the plan never wrote here" from
/// "the plan wrote the wrong value"; `abs_err` is only for the report, so a
/// failure is diagnosable without a re-run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GhostComparison {
    /// The ghost holds a value other than [`POISON`] — the plan wrote it.
    pub filled: bool,
    /// Every column of the ghost is **bitwise** equal to the owner's value.
    pub exact: bool,
    /// Largest absolute difference across the columns compared. Reported, not
    /// gated; meaningless when `filled` is false.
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
/// [`outside_writes`]: GhostTally::outside_writes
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

/// [`GhostTallyCounts`] plus the reported (not gated) worst error.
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
        faces_ok && diag_ok && c.outside_writes == 0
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
        match class {
            GhostClass::Interior => {}
            GhostClass::Face => {
                t.counts.face_ghosts += 1;
                if v.exact {
                    t.counts.face_exact += 1;
                }
                if v.filled {
                    t.face_max_abs_err = t.face_max_abs_err.max(v.abs_err);
                } else {
                    t.counts.face_unfilled += 1;
                }
            }
            GhostClass::Edge => {
                t.counts.edge_ghosts += 1;
                if v.filled {
                    t.counts.edge_filled += 1;
                    t.diagonal_max_abs_err = t.diagonal_max_abs_err.max(v.abs_err);
                }
                if v.exact {
                    t.counts.edge_exact += 1;
                }
            }
            GhostClass::Corner => {
                t.counts.corner_ghosts += 1;
                if v.filled {
                    t.counts.corner_filled += 1;
                    t.diagonal_max_abs_err = t.diagonal_max_abs_err.max(v.abs_err);
                }
                if v.exact {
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
                dev = dev.max((got[a] - want[a]).abs());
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
/// It skipped x until 2026-12-05, because x could not be graded, so
/// `spacing(0, i)` did not depend on `i` and the comparison was vacuous. Now
/// that `x_edges` exists the x axis is the one most worth covering: it is the
/// newest code path. On a non-graded x axis both sides are the same scalar
/// `(hi - lo) / nx`, so every previously recorded value of this function is
/// unchanged, exactly.
pub fn interior_spacing_deviation<M: StructuredMesh>(
    mesh: &M,
    geom: &HaloGeometry,
    oracle: &CellOracle,
) -> f64 {
    let mut dev = 0.0f64;
    for axis in 0..3 {
        for i in 0..geom.dims[axis] {
            let want = oracle.spacing(axis, geom.offset[axis] + i);
            dev = dev.max((mesh.spacing(axis, i) - want).abs());
        }
    }
    dev
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::FvMesh;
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

    #[test]
    #[should_panic(expected = "does not fit in a global")]
    fn a_rank_claiming_cells_the_global_grid_lacks_is_a_hard_failure() {
        let c = cfg([4, 4, 4], 1);
        let mesh = UniformMesh::from_config(&c);
        let _ = HaloGeometry::from_mesh(&mesh, [2, 0, 0], [4, 4, 4]);
    }
}
