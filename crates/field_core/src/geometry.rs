//! Geometry revisions and geometry-derived array caches.
//!
//! # The problem this solves
//!
//! Every FV consumer eventually wants an array that is a *pure function of the
//! mesh geometry* — directional cell sizes `h_i = V_c / S_{c,i}`, per-element
//! Jacobians, per-face stencil coefficients, wall distances. Those are expensive
//! (a full face sweep) and they almost never change: a static mesh computes the
//! same numbers on every one of a million timesteps.
//!
//! Before this module there was no way to *safely* keep one. [`FvMesh`] exposed
//! geometry only as per-cell queries, with no way to ask "has the geometry moved
//! since I last looked?", so a cache could only be invalidated by a convention
//! outside the type system — and a convention that is wrong once gives a silently
//! wrong answer on an adapting mesh. The measured consequence in CFD was that
//! `directional_cell_sizes` was recomputed every single step, about a third of one
//! RK3 step's face work, purely because no consumer could hold it.
//!
//! # The contract
//!
//! [`FvMesh::geometry_revision`] returns a [`GeometryRevision`]: an opaque,
//! monotonically increasing token that **changes whenever anything a derived
//! geometry array could depend on changes** — cell edges, volumes, face areas,
//! the face list, the ghost band, the halo plan, or the refinement state. A
//! consumer that recomputes whenever the token moves can never read a stale
//! array.
//!
//! Four properties make that usable:
//!
//! 1. **Process-unique, not per-mesh.** Tokens come from one process-wide
//!    dispenser ([`GeometryRevisionCounter::new`]), so *constructing* a mesh also
//!    takes a fresh token. Two meshes built from identical configs therefore have
//!    *different* revisions, and a cache carried across a mesh rebuild
//!    invalidates rather than silently matching. That is deliberate: "the
//!    geometry happens to be numerically equal" is not the same claim as "this is
//!    the same geometry", and only the second one makes a cached pointer valid.
//! 2. **Conservative, never optimistic.** A mutating operation must bump even if
//!    it turns out to have changed nothing. A spurious invalidation costs one
//!    recompute; a missed one is a wrong answer.
//! 3. **Safe by default.** [`FvMesh::geometry_revision`]'s default returns
//!    [`GeometryRevision::UNTRACKED`], which this module treats as *always
//!    stale*. A mesh that has not opted in is therefore never cached: slow,
//!    never wrong. A default that returned a fixed token would instead make
//!    every mesh that forgot to override it look permanently unchanged.
//! 4. **Opaque and process-local.** The numeric value depends on allocation
//!    order and is *not* reproducible across ranks or runs. Never put a
//!    revision in a digest, a checkpoint, an output file, or anything compared
//!    between ranks. It is a cache key and nothing else.
//!
//! # GPU-awareness
//!
//! [`CachedGeometry`] stores **structure-of-arrays columns in one contiguous
//! allocation**, column-major, reachable as a single `&[T]` through
//! [`GeometryColumns::as_flat`]. That shape is the point: a future device path
//! uploads that one buffer once per *revision* — not once per step, and not as a
//! per-cell map of small objects that would need marshalling. `T: Copy` keeps the
//! column plain-old-data, so the upload is a `memcpy`.
//!
//! The warm path ([`CachedGeometry::columns_with`]) compares a `u64` and two
//! `usize`s and returns a borrowed slice. It **does not allocate**: the backing
//! `Vec` is only ever `resize`d on a cold miss, and even then only grows.
//!
//! # Example
//!
//! ```
//! use field_core::{AxisCellSizes, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
//!
//! let mut cfg = UniformMeshConfig::default();
//! cfg.nx = 4; cfg.ny = 4; cfg.nz = 4; cfg.ng = 1;
//! let mesh = UniformMesh::from_config(&cfg);
//!
//! let mut h = AxisCellSizes::new();
//! let cold: Vec<f64> = h.refresh(&mesh).column(0).to_vec();   // one face sweep
//! let warm: Vec<f64> = h.refresh(&mesh).column(0).to_vec();   // three integer compares
//! assert_eq!(cold, warm);
//! assert_eq!(h.recomputes(), 1);
//! assert_eq!(h.hits(), 1);
//! // h_x on a 4^3 unit cube is 0.25 in every interior cell.
//! assert!((cold[mesh.idx(1, 1, 1)] - 0.25).abs() < 1e-15);
//! ```

use std::sync::atomic::{AtomicU64, Ordering};

use crate::mesh::FvMesh;

/// The process-wide revision dispenser.
///
/// One counter for the whole process, so every token ever handed out is distinct
/// and later tokens compare greater. `Relaxed` is sufficient: the only thing
/// required of the value is that two calls never return the same number, which
/// `fetch_add` guarantees without any ordering on surrounding memory. A mesh
/// mutation is already synchronised by `&mut self`.
static NEXT_REVISION: AtomicU64 = AtomicU64::new(1);

/// An opaque token identifying one *generation* of a mesh's geometry.
///
/// Monotonic within a process: a token taken later always compares greater.
/// Equality is the only operation a cache needs; `Ord` is provided so a
/// diagnostic can say "this cache is older than that one".
///
/// See the [module docs](self) for why the value must never be serialised,
/// digested, or compared across ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GeometryRevision(u64);

impl GeometryRevision {
    /// The sentinel for a mesh that does **not** track its geometry revision.
    ///
    /// This is [`FvMesh::geometry_revision`]'s default, and what an adapter
    /// around a foreign mesh library should return. A mesh that reports it stays
    /// correct: [`CachedGeometry`] treats an untracked revision as "always
    /// stale" and recomputes on every call. Slow, never wrong.
    pub const UNTRACKED: GeometryRevision = GeometryRevision(0);

    /// Take the next revision from the process-wide dispenser.
    ///
    /// Prefer [`GeometryRevisionCounter`], which is the shape a mesh should
    /// store. This is public for meshes that keep the token inside a larger
    /// state word of their own.
    pub fn next() -> GeometryRevision {
        let v = NEXT_REVISION.fetch_add(1, Ordering::Relaxed);
        debug_assert_ne!(v, 0, "the dispenser starts at 1; 0 is the UNTRACKED sentinel");
        GeometryRevision(v)
    }

    /// Whether this revision came from the dispenser (as opposed to
    /// [`UNTRACKED`](GeometryRevision::UNTRACKED)).
    #[inline]
    pub const fn is_tracked(self) -> bool {
        self.0 != 0
    }

    /// The raw counter value, for diagnostics only. Not reproducible.
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// The geometry revision a mesh stores, and the one call that moves it.
///
/// A mesh implementation holds one of these and returns
/// [`get`](GeometryRevisionCounter::get) from
/// [`FvMesh::geometry_revision`]. **Every** `&mut self` operation that can
/// change edges, volumes, face areas, the face list, the ghost band, the halo
/// plan or the refinement state must call [`bump`](GeometryRevisionCounter::bump).
///
/// `new()` already takes a fresh token, so a mesh that is only ever *constructed*
/// (FIELD's [`crate::UniformMesh`] and `field_amr`'s block-AMR mesh are both
/// immutable after construction) needs no bump at all and is still correct: a
/// rebuilt mesh is a new generation.
///
/// Cloning shares the token, which is correct — a clone's geometry *is* the
/// original's geometry, and mutating either one takes a fresh token for that one.
#[derive(Debug, Clone)]
pub struct GeometryRevisionCounter {
    rev: GeometryRevision,
}

impl GeometryRevisionCounter {
    /// A counter holding a fresh process-unique revision.
    pub fn new() -> Self {
        Self { rev: GeometryRevision::next() }
    }

    /// The current revision.
    #[inline]
    pub const fn get(&self) -> GeometryRevision {
        self.rev
    }

    /// Move to a fresh process-unique revision, invalidating every cache keyed
    /// on the old one. Call this from every geometry-mutating operation,
    /// unconditionally — see property 2 in the [module docs](self).
    #[inline]
    pub fn bump(&mut self) {
        self.rev = GeometryRevision::next();
    }
}

impl Default for GeometryRevisionCounter {
    fn default() -> Self {
        Self::new()
    }
}

/// An immutable view of a cached structure-of-arrays block: `n_cols` columns of
/// `n_rows` elements each, column-major in one contiguous allocation.
#[derive(Debug, Clone, Copy)]
pub struct GeometryColumns<'a, T> {
    data: &'a [T],
    n_rows: usize,
    n_cols: usize,
}

impl<'a, T> GeometryColumns<'a, T> {
    /// Elements per column (normally the mesh's cell count).
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Number of columns.
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Column `j` as a contiguous slice. Panics if `j >= n_cols()`.
    #[inline]
    pub fn column(&self, j: usize) -> &'a [T] {
        assert!(j < self.n_cols, "column {j} out of range (n_cols = {})", self.n_cols);
        &self.data[j * self.n_rows..(j + 1) * self.n_rows]
    }

    /// The whole block as one slice, column-major — the buffer a device path
    /// uploads once per revision.
    #[inline]
    pub const fn as_flat(&self) -> &'a [T] {
        self.data
    }
}

/// The mutable counterpart handed to a fill closure on a cold miss.
///
/// Columns are handed out one at a time (rather than as a `&mut [&mut [T]]`)
/// precisely so no intermediate collection has to be allocated.
#[derive(Debug)]
pub struct GeometryColumnsMut<'a, T> {
    data: &'a mut [T],
    n_rows: usize,
    n_cols: usize,
}

impl<'a, T> GeometryColumnsMut<'a, T> {
    /// Elements per column.
    #[inline]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Number of columns.
    #[inline]
    pub const fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Column `j`, mutably. Panics if `j >= n_cols()`.
    #[inline]
    pub fn column_mut(&mut self, j: usize) -> &mut [T] {
        assert!(j < self.n_cols, "column {j} out of range (n_cols = {})", self.n_cols);
        &mut self.data[j * self.n_rows..(j + 1) * self.n_rows]
    }

    /// The whole block, mutably, column-major. For a fill that writes all
    /// columns in one pass.
    #[inline]
    pub fn as_flat_mut(&mut self) -> &mut [T] {
        self.data
    }
}

/// A geometry-derived SoA block that recomputes only when the mesh's
/// [`GeometryRevision`] moves.
///
/// The type parameter is the column element; `Copy + Default` keeps the block
/// plain-old-data (uploadable as-is) and lets the backing store be grown with
/// `resize`.
///
/// See the [module docs](self) for the GPU-shape and no-allocation guarantees.
#[derive(Debug)]
pub struct CachedGeometry<T> {
    /// The revision `data` was computed at. [`GeometryRevision::UNTRACKED`]
    /// doubles as "never filled", which is correct: an untracked revision never
    /// counts as a hit.
    rev: GeometryRevision,
    n_rows: usize,
    n_cols: usize,
    data: Vec<T>,
    recomputes: u64,
    hits: u64,
}

impl<T: Copy + Default> CachedGeometry<T> {
    /// An empty cache for `n_cols` columns. Allocates nothing until first use.
    pub const fn new(n_cols: usize) -> Self {
        Self {
            rev: GeometryRevision::UNTRACKED,
            n_rows: 0,
            n_cols,
            data: Vec::new(),
            recomputes: 0,
            hits: 0,
        }
    }

    /// Pre-pay the one allocation, so even the first `columns_with` is
    /// allocation-free. Optional.
    pub fn reserve(&mut self, n_rows: usize) {
        self.data.reserve(n_rows * self.n_cols);
    }

    /// The cached block for `mesh`, recomputing via `fill` only if the mesh's
    /// geometry revision (or the row count) has moved.
    ///
    /// `fill` receives the mesh and a zero-initialised
    /// [`GeometryColumnsMut`] and must write every element it wants defined.
    ///
    /// The warm path is a `u64` and two `usize` comparisons and a slice reborrow;
    /// it performs no allocation and does not call `fill`. The cold path
    /// `resize`s the backing store (growing only) and calls `fill` once.
    ///
    /// A mesh whose revision is [`GeometryRevision::UNTRACKED`] never hits.
    #[inline]
    pub fn columns_with<M, F>(
        &mut self,
        mesh: &M,
        n_rows: usize,
        fill: F,
    ) -> GeometryColumns<'_, T>
    where
        M: FvMesh + ?Sized,
        F: FnOnce(&M, GeometryColumnsMut<'_, T>),
    {
        let rev = mesh.geometry_revision();
        if rev.is_tracked() && rev == self.rev && n_rows == self.n_rows {
            self.hits += 1;
            // Sliced, not `&self.data`: the backing store is never shrunk (see
            // `refill`), so after a refill onto a smaller mesh it is longer
            // than the live block and `as_flat()` would hand a device upload
            // trailing garbage from the previous, larger generation.
            return GeometryColumns {
                data: &self.data[..self.n_rows * self.n_cols],
                n_rows: self.n_rows,
                n_cols: self.n_cols,
            };
        }
        self.refill(mesh, rev, n_rows, fill)
    }

    /// Same, sized to `mesh.n_cells_total()` — the usual case for a per-cell
    /// derived array.
    #[inline]
    pub fn cells_with<M, F>(&mut self, mesh: &M, fill: F) -> GeometryColumns<'_, T>
    where
        M: FvMesh + ?Sized,
        F: FnOnce(&M, GeometryColumnsMut<'_, T>),
    {
        self.columns_with(mesh, mesh.n_cells_total(), fill)
    }

    /// The cold path, kept out of line so the warm path stays a few compares.
    #[inline(never)]
    fn refill<M, F>(
        &mut self,
        mesh: &M,
        rev: GeometryRevision,
        n_rows: usize,
        fill: F,
    ) -> GeometryColumns<'_, T>
    where
        M: FvMesh + ?Sized,
        F: FnOnce(&M, GeometryColumnsMut<'_, T>),
    {
        let want = n_rows * self.n_cols;
        // `resize` keeps the allocation when it is already big enough, so a
        // shrinking mesh never reallocates and a growing one reallocates once.
        if self.data.len() < want {
            self.data.resize(want, T::default());
        }
        for slot in &mut self.data[..want] {
            *slot = T::default();
        }
        self.n_rows = n_rows;
        // Publish the revision only *after* `fill` returns, so a panic inside
        // `fill` leaves the cache invalid rather than half-filled-and-trusted.
        self.rev = GeometryRevision::UNTRACKED;
        fill(
            mesh,
            GeometryColumnsMut {
                data: &mut self.data[..want],
                n_rows,
                n_cols: self.n_cols,
            },
        );
        self.rev = rev;
        self.recomputes += 1;
        GeometryColumns { data: &self.data[..want], n_rows, n_cols: self.n_cols }
    }

    /// Borrow the cached block **without** recomputing, or `None` if it is stale
    /// (or was never filled, or the mesh is untracked).
    ///
    /// This is the read path for code that must not silently pay a face sweep —
    /// and the one a test uses to prove a stale cache is never handed out.
    #[inline]
    pub fn try_columns<M: FvMesh + ?Sized>(&self, mesh: &M) -> Option<GeometryColumns<'_, T>> {
        let rev = mesh.geometry_revision();
        if rev.is_tracked() && rev == self.rev {
            Some(GeometryColumns {
                data: &self.data[..self.n_rows * self.n_cols],
                n_rows: self.n_rows,
                n_cols: self.n_cols,
            })
        } else {
            None
        }
    }

    /// Whether the cached block is valid for `mesh` right now.
    #[inline]
    pub fn is_valid_for<M: FvMesh + ?Sized>(&self, mesh: &M) -> bool {
        let rev = mesh.geometry_revision();
        rev.is_tracked() && rev == self.rev
    }

    /// Drop validity without freeing the allocation. For a consumer that knows
    /// something the revision cannot express (a changed *parameter* of the
    /// derived quantity, not of the geometry).
    #[inline]
    pub fn invalidate(&mut self) {
        self.rev = GeometryRevision::UNTRACKED;
    }

    /// The revision the cached block was computed at, if any.
    #[inline]
    pub fn revision(&self) -> Option<GeometryRevision> {
        self.rev.is_tracked().then_some(self.rev)
    }

    /// How many times `fill` has run. The number a benchmark reports and a test
    /// asserts on.
    #[inline]
    pub const fn recomputes(&self) -> u64 {
        self.recomputes
    }

    /// How many times the warm path was taken.
    #[inline]
    pub const fn hits(&self) -> u64 {
        self.hits
    }
}

/// Per-cell **directional cell sizes** `h_{c,i} = V_c / S_{c,i}`, cached against
/// the mesh's geometry revision.
///
/// `S_{c,i}` is half the sum, over cell `c`'s faces, of `|n_i|` — the magnitude
/// of the `i`-component of the area-weighted face normal. On an axis-aligned
/// cell that is exactly the projected face area, so `h_{c,i}` is exactly the cell
/// width along axis `i`, on a uniform grid *and* on a stretched or 2:1-refined
/// one. It is the anisotropic length scale a directional stability limit, a
/// graded-element Jacobian and a conduction stencil coefficient all want.
///
/// **Where this is only a length scale, not an identity:** on a cut or skewed
/// cell the faces are not axis-aligned and `V/S_i` is no longer the cell width.
/// The value is still a sensible directional scale, but do not read it as a
/// width there.
///
/// Three columns (`h_x`, `h_y`, `h_z`) of `n_cells_total()`, SoA — not a
/// per-cell `[f64; 3]` — so a device path uploads three contiguous columns.
#[derive(Debug)]
pub struct AxisCellSizes {
    cache: CachedGeometry<f64>,
}

impl AxisCellSizes {
    /// A new, empty cache.
    pub const fn new() -> Self {
        Self { cache: CachedGeometry::new(3) }
    }

    /// `h_x`, `h_y`, `h_z` for every cell, recomputing only if the mesh's
    /// geometry revision has moved.
    pub fn refresh<M: FvMesh + ?Sized>(&mut self, mesh: &M) -> GeometryColumns<'_, f64> {
        self.cache.cells_with(mesh, |mesh, mut cols| {
            let n = cols.n_rows();
            let flat = cols.as_flat_mut();
            // Pass 1: accumulate |n_i| over every face into both of its cells.
            // Indexed directly into the column-major block so the per-axis
            // bounds check is not re-paid once per face per axis.
            mesh.for_each_face(&mut |face| {
                for axis in 0..3 {
                    let a = face.area_normal[axis].abs();
                    if a == 0.0 {
                        continue;
                    }
                    let base = axis * n;
                    if face.owner < n {
                        flat[base + face.owner] += a;
                    }
                    if face.other < n {
                        flat[base + face.other] += a;
                    }
                }
            });
            // Pass 2: h_i = V / (S_i), S_i = half the accumulated |n_i|.
            // One `cell_volume` call per cell, not one per face.
            //
            // A cell with no face on an axis gets `INFINITY`: that is the
            // honest answer for a cell the mesh never gave an extent on that
            // axis (a boundary ghost outside the emitted face list), and it is
            // the neutral element for the `max` a stability limit takes over
            // `1/h_i`. A zero would silently become an infinite wave speed.
            for c in 0..n {
                let v = mesh.cell_volume(c);
                for axis in 0..3 {
                    let s = 0.5 * flat[axis * n + c];
                    flat[axis * n + c] = if s > 0.0 { v / s } else { f64::INFINITY };
                }
            }
        })
    }

    /// How many times the face sweep has run.
    #[inline]
    pub const fn recomputes(&self) -> u64 {
        self.cache.recomputes()
    }

    /// How many times the cache answered without a face sweep.
    #[inline]
    pub const fn hits(&self) -> u64 {
        self.cache.hits()
    }

    /// Borrow without recomputing; `None` when stale.
    #[inline]
    pub fn try_sizes<M: FvMesh + ?Sized>(&self, mesh: &M) -> Option<GeometryColumns<'_, f64>> {
        self.cache.try_columns(mesh)
    }
}

impl Default for AxisCellSizes {
    fn default() -> Self {
        Self::new()
    }
}
