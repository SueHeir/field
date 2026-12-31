//! [`UniformMesh`] — structured Cartesian grid with ghost layers and pencil MPI
//! decomposition. The physics-free descendant of toy-cfd's `cfd_grid::UniformGrid`.
//!
//! Two things changed in the move to a substrate:
//!
//! 1. **No physics.** `UniformGrid::ghost_exchange` hardcoded `ConsVar` and five
//!    `f64`s per cell. Here the grid only produces a [`HaloPlan`] (index lists);
//!    the generic [`crate::halo`] routines move whatever fields are registered.
//! 2. **It implements the trait family.** `UniformMesh: FvMesh + StructuredMesh`,
//!    so generic FVM physics runs on it, and structured-stencil physics can take
//!    the `(i,j,k)` fast path.
//!
//! **All three axes** support per-index spacing arrays for stretching
//! (`x_edges` / `y_edges` / `z_edges`); an axis with no explicit edge array is
//! uniform. Indices are ghost-offset: interior cell `(0,0,0)` is at flat index
//! `idx(0,0,0) = (ng, ng, ng)` raw.
//!
//! x was uniform-only until 2026-12-05, which made a wall-normal-in-x problem
//! inexpressible: a plume impinging normal to a surface grades in x, and every
//! such case had to be set up transposed. `StructuredMesh::spacing(0, i)` is now
//! per-index like the other two axes. A non-graded x axis keeps the historical
//! closed-form arithmetic `lo + (g + 1/2)·dx` *bitwise*, so no existing result
//! moved — see `build_local_arrays` and `dx_uniform` below.
//!
//! The geometry is **partition-invariant**, stretched or not: a rank's ghost-band
//! cell edges are sliced out of the same global edge array its owner slices, so a
//! ghost's [`FvMesh::cell_volume`] and [`FvMesh::cell_centroid`] are bitwise equal
//! to the owner's and nothing a solver derives from ghost geometry depends on the
//! decomposition. Only the band outside the physical domain, which has no owner,
//! is extrapolated — and then from the *global* end spacing.
//!
//! An explicit edge array is **validated at construction** (2026-12-05): length
//! `n + 1`, finite, strictly increasing edges and cell centres on all three axes.
//! A typed [`EdgeArrayError`] identifies the axis and offending edge or cell.
//! Before that only the length was checked, anywhere, so a decreasing array, a
//! repeated edge or a `NaN` built a mesh with non-positive or `NaN` cell widths
//! and every volume, face area and divergence taken from it was wrong with
//! nothing raised — a silent wrong answer, which is the one failure mode a
//! substrate must not have. It was pre-existing for y/z and became reachable on
//! x with the grading above. See [`UniformMeshConfig::validate_axis_edges`].
//!
//! The halo plan is face-only by default and corner-complete on request
//! ([`UniformMesh::try_from_config_decomposed_with`], or
//! [`crate::UniformMeshPlugin::with_halo_topology`] through the plugin stack); it
//! **refuses** to be built, rather than silently mis-packing, when `ng` exceeds a
//! rank's local interior extent on an axis it has a neighbour across. See
//! [`crate::halo`] for both.

use crate::geometry::{GeometryRevision, GeometryRevisionCounter};
use crate::halo::{HaloLink, HaloLocalCopy, HaloPeriodicity, HaloPlan, HaloPlanError, HaloTopology};
use crate::mesh::{BoundarySide, CartesianMesh, Face, FvMesh, StructuredMesh, Vec3};
use std::fmt;

/// Configuration for building a [`UniformMesh`] (the substrate-level grid knobs;
/// a physics crate wraps this in its own TOML section). Deserializable so a
/// `[grid]` config section maps straight onto it.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct UniformMeshConfig {
    /// Interior cell count along x.
    pub nx: usize,
    /// Interior cell count along y.
    pub ny: usize,
    /// Interior cell count along z.
    pub nz: usize,
    /// Number of ghost-cell layers on each side (at least one).
    pub ng: usize,
    /// Lower corner of the domain bounding box.
    pub bounds_lo: Vec3,
    /// Upper corner of the domain bounding box.
    pub bounds_hi: Vec3,
    /// Optional explicit x cell edges (length `nx+1`) for stretching.
    ///
    /// x is the axis a wall-normal problem grades on when the wall faces the
    /// flow — a plume impinging normal to a surface, a 1-D through-thickness
    /// conduction stack. It is the newest of the three (2026-12-05); before it
    /// existed such a case had to be transposed onto y or z.
    pub x_edges: Option<Vec<f64>>,
    /// Optional explicit y cell edges (length `ny+1`) for stretching.
    pub y_edges: Option<Vec<f64>>,
    /// Optional explicit z cell edges (length `nz+1`) for stretching.
    pub z_edges: Option<Vec<f64>>,
}

impl Default for UniformMeshConfig {
    fn default() -> Self {
        Self {
            nx: 1,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0; 3],
            x_edges: None,
            y_edges: None,
            z_edges: None,
        }
    }
}

/// Where a geometry feature ended up after being snapped onto a mesh line, and
/// how far it had to move to get there. Produced by
/// [`UniformMeshConfig::snap_to_face`] / [`UniformMeshConfig::snap_to_interior_face`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FaceSnap {
    /// Index of the face in that axis's edge array (`0 ..= n`, so `n + 1`
    /// possible values for `n` cells).
    pub index: usize,
    /// The face coordinate the feature was moved to. This is exactly an element
    /// of the edge array, so a solver comparing a cell centroid against it
    /// splits the mesh at a face with no half-cell ambiguity.
    pub coord: f64,
    /// `coord - requested`, in units of the cell that contained the requested
    /// coordinate — the residual geometric error the snap could not remove.
    /// `0.0` when the feature already sat on a face.
    ///
    /// **Report this.** It is the one number that says how much the mesh moved
    /// the geometry, it changes between resolutions (a feature can be exactly on
    /// a face at one `n` and half a cell off at the next), and a convergence
    /// study that does not state it can read an order from a moving geometry.
    pub offset_cells: f64,
}

impl UniformMeshConfig {
    /// Geometrically stretched cell edges over `[lo, hi]`: `n + 1` edges whose
    /// widths form a geometric sequence of common ratio `ratio`, renormalised so
    /// the total extent is exactly `hi - lo` and the far edge is pinned exactly
    /// to `hi` so the domain length carries no accumulated drift.
    ///
    /// `ratio > 1` clusters cells at `lo` (the usual wall-normal boundary-layer
    /// grading); `ratio < 1` clusters them at `hi`; `ratio == 1.0` degenerates to
    /// the uniform spacing the mesh builds when no edge array is given, computed
    /// by the same `lo + i·(hi - lo)/n` expression so it is *bitwise* the
    /// uniform axis rather than merely close to it.
    ///
    /// This is the one construction every wall-resolved consumer needs and every
    /// one of them had hand-rolled: it was duplicated in two `field_core` test
    /// modules, in `examples/bench_halo_partition`, and (as the algebraically
    /// identical `height·(e^{a j/n} − 1)/(e^a − 1)` form, with `ratio = e^{a/n}`)
    /// in `dev_field_efvm`'s Blasius plate. `dev_field_fem` needs exactly this to
    /// grade elements towards a wall for its element Jacobians, and
    /// `dev_field_lbm`'s wall-resolved cases need it too; neither can build one
    /// today without restating it.
    ///
    /// # Panics
    ///
    /// Panics if `n == 0` (a zero-cell axis has no edges to stretch — see
    /// [`DecompositionError::ZeroCellAxis`]) or if `ratio` is not finite and
    /// positive.
    ///
    /// ```
    /// use field_core::UniformMeshConfig;
    /// let e = UniformMeshConfig::geometric_edges(4, 0.0, 1.0, 2.0);
    /// assert_eq!(e.len(), 5);
    /// assert_eq!(e[0], 0.0);
    /// assert_eq!(e[4], 1.0); // far edge pinned exactly
    /// // Widths double: 1/15, 2/15, 4/15, 8/15.
    /// assert!((e[1] - 1.0 / 15.0).abs() < 1e-15);
    /// // ratio 1.0 is bitwise the uniform axis.
    /// assert_eq!(UniformMeshConfig::geometric_edges(4, 0.0, 1.0, 1.0), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    /// ```
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn geometric_edges(n: usize, lo: f64, hi: f64, ratio: f64) -> Vec<f64> {
        assert!(n >= 1, "geometric_edges: n must be >= 1, got {n}");
        assert!(
            ratio.is_finite() && ratio > 0.0,
            "geometric_edges: ratio must be finite and > 0, got {ratio}"
        );
        if ratio == 1.0 {
            return (0..=n).map(|i| lo + (i as f64) * (hi - lo) / (n as f64)).collect();
        }
        let mut w = Vec::with_capacity(n);
        let mut s = 1.0f64;
        let mut tot = 0.0f64;
        for _ in 0..n {
            w.push(s);
            tot += s;
            s *= ratio;
        }
        let mut e = Vec::with_capacity(n + 1);
        let mut x = lo;
        e.push(x);
        for wi in &w {
            x += (hi - lo) * wi / tot;
            e.push(x);
        }
        // Pin the far edge exactly so the domain length carries no drift.
        let last = e.len() - 1;
        e[last] = hi;
        e
    }

    /// `self` with [`x_edges`](Self::x_edges) set to a geometric grading of
    /// common ratio `ratio` over this config's own `nx` and x bounds — the
    /// per-axis form of [`geometric_edges`](Self::geometric_edges), so a caller
    /// cannot pass an `n` or a bound that disagrees with the mesh it is building.
    ///
    /// This is the wall-normal-in-x grading: `ratio > 1` clusters cells at
    /// `bounds_lo[0]`, which is where the impingement surface of a normal plume
    /// sits.
    ///
    /// # Panics
    ///
    /// Same conditions as [`geometric_edges`](Self::geometric_edges).
    ///
    /// ```
    /// use field_core::UniformMeshConfig;
    /// let cfg = UniformMeshConfig { nx: 32, bounds_hi: [0.05, 1.0, 1.0], ..Default::default() }
    ///     .geometric_x_edges(1.12);
    /// let e = cfg.x_edges.as_ref().unwrap();
    /// assert_eq!(e.len(), 33);
    /// assert_eq!(e[32], 0.05);
    /// ```
    #[must_use]
    pub fn geometric_x_edges(mut self, ratio: f64) -> Self {
        self.x_edges =
            Some(Self::geometric_edges(self.nx, self.bounds_lo[0], self.bounds_hi[0], ratio));
        self
    }

    /// `self` with [`y_edges`](Self::y_edges) set to a geometric grading of
    /// common ratio `ratio` over this config's own `ny` and y bounds — the
    /// per-axis form of [`geometric_edges`](Self::geometric_edges), so a caller
    /// cannot pass an `n` or a bound that disagrees with the mesh it is building.
    ///
    /// # Panics
    ///
    /// Same conditions as [`geometric_edges`](Self::geometric_edges).
    ///
    /// ```
    /// use field_core::UniformMeshConfig;
    /// let cfg = UniformMeshConfig { ny: 32, bounds_hi: [1.0, 0.05, 1.0], ..Default::default() }
    ///     .geometric_y_edges(1.12);
    /// let e = cfg.y_edges.as_ref().unwrap();
    /// assert_eq!(e.len(), 33);
    /// assert_eq!(e[32], 0.05);
    /// ```
    #[must_use]
    pub fn geometric_y_edges(mut self, ratio: f64) -> Self {
        self.y_edges =
            Some(Self::geometric_edges(self.ny, self.bounds_lo[1], self.bounds_hi[1], ratio));
        self
    }

    /// `self` with [`z_edges`](Self::z_edges) set to a geometric grading of
    /// common ratio `ratio` over this config's own `nz` and z bounds. The z
    /// companion of [`geometric_y_edges`](Self::geometric_y_edges).
    ///
    /// # Panics
    ///
    /// Same conditions as [`geometric_edges`](Self::geometric_edges).
    #[must_use]
    pub fn geometric_z_edges(mut self, ratio: f64) -> Self {
        self.z_edges =
            Some(Self::geometric_edges(self.nz, self.bounds_lo[2], self.bounds_hi[2], ratio));
        self
    }

    /// The explicit edge array for `axis` (`0 = x`, `1 = y`, `2 = z`), if the
    /// config carries one. `None` means that axis is the uniform split of the
    /// bounding box; `None` for `axis > 2`.
    #[must_use]
    pub fn explicit_axis_edges(&self, axis: usize) -> Option<&Vec<f64>> {
        match axis {
            0 => self.x_edges.as_ref(),
            1 => self.y_edges.as_ref(),
            2 => self.z_edges.as_ref(),
            _ => None,
        }
    }

    /// Check that `axis`'s explicit edge array, if it has one, describes a real
    /// mesh: the right length, with finite, strictly increasing edges and cell centres.
    ///
    /// WHY THIS EXISTS. Until 2026-12-05 the only thing checked anywhere about
    /// an explicit `x_edges` / `y_edges` / `z_edges` was its *length*. A
    /// decreasing array, a repeated edge, or a `NaN` therefore built a mesh with
    /// zero, negative or `NaN` cell widths and no error was raised anywhere:
    /// every [`FvMesh::cell_volume`] and [`FvMesh::face_area`] derived from it
    /// came out zero, negative or `NaN`, a divergence summed to garbage, and the
    /// run finished and wrote results. That is the worst failure mode a
    /// substrate has — a silent wrong answer — and it is *input* validation,
    /// which is exactly the layer that owns the edge arrays.
    ///
    /// It is reachable from user TOML (`[grid] y_edges = [...]`) and from any
    /// caller that computes a grading itself rather than through
    /// [`geometric_edges`](Self::geometric_edges) — a table of measured layer
    /// thicknesses, which is how a through-thickness material stack gets its
    /// mesh, or a `linspace` written with its arguments the wrong way round.
    ///
    /// Two named second consumers divide by the quantities this guards:
    /// `dev_field_fem`'s graded-element Jacobians divide by cell volume (a zero
    /// width is a singular element matrix; an inverted one is a negative
    /// Jacobian its assembly cannot detect), and a conduction solver's
    /// through-thickness conduction mesh is graded by construction, from
    /// hand-entered layer thicknesses.
    ///
    /// Checks run in a fixed order so the error is deterministic: length first,
    /// then finiteness over the whole array (a `NaN` must be caught here because
    /// every comparison against it is false, so a monotonicity test alone steps
    /// straight over it), then strict increase of edges, then centre validation.
    ///
    /// An axis with **no** explicit array is always `Ok`: the uniform split of
    /// the bounding box is not this function's business. The mesh builder checks the
    /// bounds, and that the end edges match them.
    ///
    /// # Errors
    ///
    /// [`EdgeArrayError`] identifies the axis and the offending edge or cell.
    ///
    /// ```
    /// use field_core::{EdgeArrayError, UniformMeshConfig};
    /// let cfg = UniformMeshConfig {
    ///     ny: 3,
    ///     y_edges: Some(vec![0.0, 0.5, 0.4, 1.0]),
    ///     ..Default::default()
    /// };
    /// assert_eq!(
    ///     cfg.validate_axis_edges(1),
    ///     Err(EdgeArrayError::NotIncreasing { axis: 1, index: 1, lo: 0.5, hi: 0.4 }),
    /// );
    /// assert_eq!(cfg.validate_axis_edges(0), Ok(())); // x is uniform: nothing to check
    /// ```
    pub fn validate_axis_edges(&self, axis: usize) -> Result<(), EdgeArrayError> {
        let Some(e) = self.explicit_axis_edges(axis) else {
            return Ok(());
        };
        let cells = [self.nx, self.ny, self.nz][axis];
        if e.len() != cells + 1 {
            return Err(EdgeArrayError::WrongLength {
                axis,
                cells,
                got: e.len(),
            });
        }
        // Finiteness over the whole array first: `NaN` compares false against
        // everything, so the `hi <= lo` test below would *not* fire on a pair
        // containing one and the array would pass as monotone.
        for (index, &value) in e.iter().enumerate() {
            if !value.is_finite() {
                return Err(EdgeArrayError::NonFinite { axis, index, value });
            }
        }
        for index in 0..e.len() - 1 {
            let (lo, hi) = (e[index], e[index + 1]);
            if hi <= lo {
                return Err(EdgeArrayError::NotIncreasing {
                    axis,
                    index,
                    lo,
                    hi,
                });
            }
        }
        let mut previous = f64::NEG_INFINITY;
        for (index, pair) in e.windows(2).enumerate() {
            let value = cell_centre(pair[0], pair[1]);
            if !value.is_finite() || value <= previous {
                return Err(EdgeArrayError::InvalidCentre { axis, index, value });
            }
            previous = value;
        }
        Ok(())
    }

    /// Check global mesh inputs before deriving local geometry or ownership.
    ///
    /// Not checked: a box without explicit edges whose cells have no usable width in `f64`,
    /// such as `-1.7e308..1.7e308`, or 100 cells in `1e16..1e16 + 2`.
    pub(crate) fn validate_mesh_inputs(&self) -> Result<(), DecompositionError> {
        if self.ng == 0 {
            return Err(DecompositionError::ZeroGhostLayers);
        }
        self.validate_edges()?;
        for axis in 0..3 {
            let (lo, hi) = (self.bounds_lo[axis], self.bounds_hi[axis]);
            if !lo.is_finite() || !hi.is_finite() {
                return Err(DecompositionError::NonFiniteBounds { axis, lo, hi });
            }
            if hi <= lo {
                return Err(DecompositionError::InvalidBounds { axis, lo, hi });
            }
            // An axis without cells has no end cell; the mesh builder names it.
            if let Some(edges) = self.explicit_axis_edges(axis).filter(|e| e.len() > 1) {
                let last = edges.len() - 1;
                let scale = (hi - lo).min(f64::MAX).max(lo.abs()).max(hi.abs());
                for (index, bound, cell) in [
                    (0, lo, edges[1] - edges[0]),
                    (last, hi, edges[last] - edges[last - 1]),
                ] {
                    // Edges summed cell by cell carry the round-off of every sum, and the
                    // end cell bounds what may slip through. No cell count here: coarser
                    // levels keep the ends but have fewer cells.
                    let tolerance = (1e-12 * scale)
                        .min(1e-3 * cell)
                        .max(4.0 * f64::EPSILON * scale)
                        .max(f64::from_bits(4));
                    let edge = edges[index];
                    if (edge - bound).abs() > tolerance {
                        return Err(DecompositionError::EdgeBoundsMismatch {
                            axis, index, edge, bound,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// [`validate_axis_edges`](Self::validate_axis_edges) on all three axes, x
    /// then y then z — the whole-config check the mesh builder runs before it
    /// touches any geometry.
    ///
    /// # Errors
    ///
    /// The first [`EdgeArrayError`] found, in axis order.
    pub fn validate_edges(&self) -> Result<(), EdgeArrayError> {
        for axis in 0..3 {
            self.validate_axis_edges(axis)?;
        }
        Ok(())
    }

    /// Cell edges along `axis` (`0 = x`, `1 = y`, `2 = z`) exactly as the mesh
    /// will build them: the explicit [`x_edges`](Self::x_edges) /
    /// [`y_edges`](Self::y_edges) / [`z_edges`](Self::z_edges) when given,
    /// otherwise the uniform split of the bounding box. `n + 1` entries.
    ///
    /// # Errors
    ///
    /// [`EdgeArrayError`] when an explicit edge array is not a usable mesh — see
    /// [`validate_axis_edges`](Self::validate_axis_edges). A zero-cell axis has
    /// no edges at all and yields [`EdgeArrayError::WrongLength`] with
    /// `cells: 0`.
    ///
    /// # Panics
    ///
    /// Panics if `axis > 2`.
    #[allow(clippy::cast_precision_loss)]
    pub fn try_axis_edges(&self, axis: usize) -> Result<Vec<f64>, EdgeArrayError> {
        assert!(axis < 3, "axis must be 0, 1 or 2, got {axis}");
        let n = [self.nx, self.ny, self.nz][axis];
        if n == 0 {
            return Err(EdgeArrayError::WrongLength {
                axis,
                cells: 0,
                got: self.explicit_axis_edges(axis).map_or(0, Vec::len),
            });
        }
        self.validate_axis_edges(axis)?;
        if let Some(e) = self.explicit_axis_edges(axis) {
            return Ok(e.clone());
        }
        let (lo, hi) = (self.bounds_lo[axis], self.bounds_hi[axis]);
        Ok((0..=n)
            .map(|i| lo + (i as f64) * (hi - lo) / (n as f64))
            .collect())
    }

    /// Cell edges along `axis` exactly as the mesh will build them — the
    /// panicking form of [`try_axis_edges`](Self::try_axis_edges), kept because
    /// almost every caller is a test or a setup routine for which a bad edge
    /// array is unrecoverable anyway.
    ///
    /// # Panics
    ///
    /// Panics if `axis > 2`, if that axis has zero cells, or if an explicit edge
    /// array is not a usable mesh — the same [`EdgeArrayError`] conditions the
    /// mesh builder *returns*, printed.
    #[must_use]
    pub fn axis_edges(&self, axis: usize) -> Vec<f64> {
        self.try_axis_edges(axis)
            .unwrap_or_else(|e| panic!("UniformMeshConfig::axis_edges: {e}"))
    }

    /// Snap `coord` onto the nearest cell face on `axis`, reporting where it
    /// landed and how far it moved ([`FaceSnap`]).
    ///
    /// This is the "a geometry feature must land on a mesh line" guard, written
    /// once. A cell-centred scheme can only place a feature it treats as a
    /// discontinuity — a plate leading edge, a step, a material interface, the
    /// start of a Dirichlet patch — on a cell *face*: whichever cell's centroid
    /// first falls past the requested coordinate is the first cell on the far
    /// side, so the effective feature position is the face below that centroid.
    /// A nominal coordinate that is not a face therefore sits up to half a cell
    /// from where the solver actually puts it, with no error raised anywhere.
    ///
    /// MEASURED, and why this exists: in `dev_field_efvm`'s Blasius flat plate
    /// the leading edge is the origin of every `sqrt(Re_x)` scaling, so an
    /// unsnapped `x_le` carries a relative error `dx/(2x)` in `x` — ±1.8 % at the
    /// first station on one rung of its grid ladder and exactly 0 on two others,
    /// which is a *resolution-dependent* geometry shift and was enough to drive
    /// the observed convergence order of `delta*` negative. `dev_field_fem` needs
    /// the same guard to put an element boundary on a material interface, and
    /// `dev_field_lbm` to place a wall on a lattice link.
    ///
    /// Works on a stretched axis as well as a uniform one: the search is over the
    /// actual edge array, and `offset_cells` is normalised by the width of the
    /// cell that contained `coord`, so it is comparable across resolutions.
    /// A `coord` outside the domain clamps to the nearer end face.
    ///
    /// # Panics
    ///
    /// Panics under the same conditions as [`axis_edges`](Self::axis_edges).
    ///
    /// ```
    /// use field_core::UniformMeshConfig;
    /// // 10 cells over [0, 1]: dx = 0.1. A feature at 0.34 belongs on x = 0.3.
    /// let cfg = UniformMeshConfig { nx: 10, ..Default::default() };
    /// let s = cfg.snap_to_face(0, 0.34);
    /// assert_eq!(s.index, 3);
    /// assert!((s.coord - 0.3).abs() < 1e-15);
    /// assert!((s.offset_cells - -0.4).abs() < 1e-12); // moved 0.4 of a cell down
    /// // Already on a face: no movement at all.
    /// assert_eq!(cfg.snap_to_face(0, 0.5).offset_cells, 0.0);
    /// ```
    #[must_use]
    pub fn snap_to_face(&self, axis: usize, coord: f64) -> FaceSnap {
        let edges = self.axis_edges(axis);
        snap_in_edges(&edges, coord, 0, edges.len() - 1)
    }

    /// [`snap_to_face`](Self::snap_to_face) restricted to the *interior* faces of
    /// `axis`, i.e. `1 ..= n - 1`: the feature is guaranteed to have at least one
    /// cell on each side of it.
    ///
    /// Use this when the scheme needs cells on both sides — an upstream symmetry
    /// run-in before a plate, a cell to one-side-difference across an interface.
    /// Snapping to face `0` or `n` would leave the feature coincident with a
    /// domain boundary, where the ghost band and not the interior supplies the
    /// other side.
    ///
    /// # Panics
    ///
    /// Panics under the conditions of [`axis_edges`](Self::axis_edges), and
    /// additionally if the axis has fewer than 2 cells (there is no interior
    /// face to snap to).
    #[must_use]
    pub fn snap_to_interior_face(&self, axis: usize, coord: f64) -> FaceSnap {
        let edges = self.axis_edges(axis);
        let n = edges.len() - 1;
        assert!(n >= 2, "axis {axis} has {n} cell(s); no interior face exists");
        snap_in_edges(&edges, coord, 1, n - 1)
    }
}

fn cell_centre(lo: f64, hi: f64) -> f64 {
    0.5 * (lo + hi)
}

#[allow(clippy::cast_precision_loss)]
fn periodic_image_edge(edges: &[f64], g: i64) -> f64 {
    let n = (edges.len() - 1) as i64;
    let period = edges[edges.len() - 1] - edges[0];
    edges[g.rem_euclid(n) as usize] + (g.div_euclid(n) as f64) * period
}

fn validate_periodic_ghosts(axis: usize, edges: &[f64], ng: usize) -> Result<(), DecompositionError> {
    let n = edges.len() - 1;
    for high in [false, true] {
        let mut inner = if high { edges[n] } else { edges[0] };
        let mut previous = if high {
            cell_centre(edges[n - 1], inner)
        } else {
            cell_centre(inner, edges[1])
        };
        for layer in 1..=ng as i64 {
            let g = if high { n as i64 + layer } else { -layer };
            let outer = periodic_image_edge(edges, g);
            let centre = cell_centre(inner, outer);
            let (width, gap) = if high {
                (outer - inner, centre - previous)
            } else {
                (inner - outer, previous - centre)
            };
            if !width.is_finite() || width <= 0.0 || !gap.is_finite() || gap <= 0.0 {
                return Err(DecompositionError::InvalidPeriodicGhost {
                    axis,
                    index: if high { g - 1 } else { g },
                });
            }
            inner = outer;
            previous = centre;
        }
    }
    Ok(())
}

/// Structured Cartesian grid resource.
///
/// # Declared face order
///
/// [`FvMesh::for_each_face`] on this mesh emits faces **axis-major and
/// plane-ascending**: every x face (planes `0 ..= ni` in order), then every y
/// face, then every z face. No two faces in one plane touch the same cell, so
/// the consequence is a *declared per-cell accumulation order*: whatever the
/// decomposition, every cell receives its six face contributions as
///
/// ```text
///   x-lo, x-hi, y-lo, y-hi, z-lo, z-hi
/// ```
///
/// and a cell's low face is always emitted before its high face on the same
/// axis, **whether that face is owned by this cell or by its neighbour**. That
/// last clause is the whole point. The previous cell-major loop emitted, per
/// interior cell, its three positive faces plus its low faces only at `i == 0`
/// / `j == 0` / `k == 0`, so a cell one in from a *subdomain* edge got
/// `(x-lo, y-lo, z-lo, x-hi, y-hi, z-hi)` — its low contributions arriving
/// early, from the neighbour cell's loop iteration — while the same cell sitting
/// *on* a subdomain edge got `(y-lo, z-lo, x-hi, x-lo, y-hi, z-hi)`, because
/// there the low face was emitted by the cell itself, after its own high face.
/// Floating-point addition is not associative, so the identical physics summed
/// those six numbers into a different last bit depending on where the partition
/// happened to fall.
///
/// # Why this is substrate machinery
///
/// Three mesh tiers already gate on the property this gives them:
///
/// - A downstream conduction solver's explicit path records bitwise rank-invariance in its
///   `VERIFICATION.md` as *fortunate* rather than guaranteed — it is this
///   ordering, and before this it held only because its residual happened not to
///   expose the subdomain-edge permutation.
/// - **`dev_field_efvm`**'s MPI rank-count-invariance and conserved-totals gates
///   need it for every flux accumulation.
/// - **`dev_field_lbm`**'s refined-channel streaming accumulates the same way.
///
/// It is also what makes [`crate::invariance::partition_digest`] a usable gate
/// for an FV solver at all: a digest can only be partition-invariant if the
/// update is, and the face loop is where an FV update's order comes from.
///
/// # Face geometry is partition-independent, too
///
/// An order is not enough on its own: a face whose *centroid* depends on which
/// rank emitted it defeats any accumulation of a position-dependent flux (an
/// MMS forcing term, an analytic boundary state, a body force). So the face
/// centroid is read off the **low-side** cell wherever that cell has an owner
/// somewhere in the global domain. A cross-rank face then carries bitwise the
/// centroid the serial run's `+axis` face of the same cell carries, because a
/// ghost's [`FvMesh::cell_centroid`] is already bitwise its owner's (see this
/// module's header). The exception is a face on the *global* low end of an axis
/// — a physical-boundary face, or the periodic wrap face — which exactly one
/// rank can ever see, whose low side is the extrapolated or wrapped band rather
/// than a cell with an owner, and which therefore keeps the historical
/// owner-relative arithmetic so that no recorded serial number moves.
///
/// # Cost
///
/// The loop now makes three passes over the mesh (one per axis) where the
/// cell-major loop made one. Within a plane the order is free — no two faces in
/// one plane touch the same cell — so x and y faces are emitted `k`-innermost,
/// the unit-stride axis of the flat layout; a z-face plane cannot be, and
/// addresses its cells with stride `nk_total`. **No timing was measured and
/// none is claimed.** For a memory-bound flux loop this is plausibly more
/// traffic than the single cell-major pass and plausibly less than the old
/// loop's `+axis` `other` index, which jumped a whole `nj_total * nk_total`
/// stride on every x face. Measuring it is a FOLLOWUP, not a claim made here.
///
/// Gated by `crates/field_core/tests/face_accumulation_order.rs`.
pub struct UniformMesh {
    /// Interior cell counts (local to this rank).
    ni: usize,
    nj: usize,
    nk: usize,
    /// Ghost layers per side.
    ng: usize,
    /// Per-raw-index spacings (length `*_total`), one array per axis. Ghost
    /// entries are sliced from the global edge array wherever the ghost has an
    /// owner, and extrapolated from the global end spacing only outside the
    /// physical domain.
    ///
    /// x used to be a scalar `dx`. It is an array now so a wall-normal-in-x
    /// problem is expressible at all; on a non-graded x axis every entry is that
    /// same scalar, *bitwise*, so nothing a solver derives from it moved.
    dx_arr: Vec<f64>,
    dy_arr: Vec<f64>,
    dz_arr: Vec<f64>,
    /// Per-raw-index cell-center coords (length `*_total`), one array per axis.
    x_arr: Vec<f64>,
    y_arr: Vec<f64>,
    z_arr: Vec<f64>,
    /// `Some(dx)` when x carries **no** explicit `x_edges`, i.e. the axis is
    /// uniform; `None` when it is graded.
    ///
    /// Used by [`StructuredMesh::locate`] only, and only to keep the uniform-x
    /// interpolation weight the closed-form `(x - x0)/dx - 1/2` it has always
    /// been. Bracketing `x_arr` instead would give the same cell and a weight
    /// that differs in the last bits, which is a change to every
    /// `field_transfer` deposit/interpolate result on a uniform mesh for no
    /// gain. A graded axis has no closed form and does bracket the array.
    dx_uniform: Option<f64>,
    /// Global domain lower bound.
    origin: Vec3,
    /// Local sub-domain cell offset for this rank.
    offset: [usize; 3],
    /// Total cells per axis including ghosts.
    ni_total: usize,
    nj_total: usize,
    nk_total: usize,
    /// Neighbor rank per `[axis][lo=0/hi=1]`; `-1` = physical boundary.
    neighbor: [[i32; 2]; 3],
    /// Process-grid shape this partition belongs to.
    decomp: [i32; 3],
    /// This rank's position in the process grid.
    pos: [i32; 3],
    /// Which neighbour directions `halo` covers.
    topology: HaloTopology,
    /// Which axes `halo` wraps periodically.
    periodicity: HaloPeriodicity,
    /// Precomputed static halo pattern.
    halo: HaloPlan,
    /// Precomputed per-cell axis neighbours (flat, `6·n_cells_total`), indexed
    /// `6·c + (axis·2 + hi)` — the [`CartesianMesh`] stencil for MUSCL/gradients.
    /// Each local cell's six entries are the raw flat indices of the adjacent
    /// cells (interior cell or BC-filled boundary ghost). Non-local cells are
    /// never queried (the trait method returns an empty slice for them).
    axis_nbr: Vec<usize>,
    /// This mesh's geometry generation, for [`FvMesh::geometry_revision`].
    ///
    /// `UniformMesh` is **immutable after construction** — it has no `&mut self`
    /// method at all — so this is set once and never bumped. Every construction
    /// takes a fresh process-unique token, which is what makes the two paths
    /// that *replace* a mesh (`plugin::decompose_mesh` assigning a freshly
    /// decomposed mesh over the serial one, and any caller rebuilding from a
    /// changed config) invalidate every derived-geometry cache, including when
    /// the new mesh is numerically identical to the old one.
    geom_rev: GeometryRevisionCounter,
}

impl UniformMesh {
    /// Build a single-process mesh (no decomposition), with a face-only halo
    /// plan. A serial mesh has no links at all, so the topology only matters once
    /// [`crate::plugin::UniformMeshPlugin`] re-partitions it.
    pub fn from_config(cfg: &UniformMeshConfig) -> Self {
        Self::from_config_decomposed(cfg, [1, 1, 1], [0, 0, 0])
    }

    /// Build a single-process mesh whose halo plan covers `topology` once it is
    /// decomposed. See [`HaloTopology`].
    pub fn from_config_with(cfg: &UniformMeshConfig, topology: HaloTopology) -> Self {
        Self::try_from_config_decomposed_with(cfg, [1, 1, 1], [0, 0, 0], topology)
            .unwrap_or_else(|e| panic!("UniformMesh::from_config_with: {e}"))
    }

    /// Build a single-process mesh with both halo opt-ins.
    ///
    /// Unlike [`from_config_with`](Self::from_config_with), the periodicity is
    /// **not** latent on a single-process mesh: a periodic axis on a `[1,1,1]`
    /// process grid wraps onto this rank itself, so the plan carries
    /// [`HaloPlan::local_copies`] and a serial periodic run fills its ghosts
    /// correctly with no communicator at all.
    ///
    /// # Panics
    ///
    /// Panics with the [`DecompositionError`] message when `ng` exceeds a global
    /// extent on a periodic axis (the self-wrap would pack from the opposite
    /// ghost band), or on a zero-cell axis.
    pub fn from_config_periodic(
        cfg: &UniformMeshConfig,
        topology: HaloTopology,
        periodicity: HaloPeriodicity,
    ) -> Self {
        Self::try_from_config_decomposed_periodic(cfg, [1, 1, 1], [0, 0, 0], topology, periodicity)
            .unwrap_or_else(|e| panic!("UniformMesh::from_config_periodic: {e}"))
    }

    /// Build this rank's local partition for the given process-grid layout.
    ///
    /// # Panics
    ///
    /// Panics with the [`DecompositionError`] message when the partition cannot
    /// be built — `ng` wider than the local interior on an axis with a
    /// neighbour, or a zero-cell axis. Use
    /// [`try_from_config_decomposed`](Self::try_from_config_decomposed)
    /// to handle that collectively instead of aborting one rank.
    pub fn from_config_decomposed(
        cfg: &UniformMeshConfig,
        decomp: [i32; 3],
        pos: [i32; 3],
    ) -> Self {
        Self::try_from_config_decomposed(cfg, decomp, pos)
            .unwrap_or_else(|e| panic!("UniformMesh::from_config_decomposed: {e}"))
    }

    /// Build this rank's local partition, returning a [`DecompositionError`]
    /// instead of panicking when the requested ghost band is wider than this
    /// rank's interior on an axis it has a neighbour across
    /// ([`DecompositionError::HaloPlan`]), when an axis has no cells at all
    /// ([`DecompositionError::ZeroCellAxis`]), or when an explicit
    /// `x_edges` / `y_edges` / `z_edges` is not a usable mesh
    /// ([`DecompositionError::EdgeArray`]). Bounds must be finite and increasing,
    /// explicit end edges must match them to the round-off of a running sum, and `ng`
    /// must be positive.
    ///
    /// Under MPI this is the entry point to prefer: the refusal is a *local*
    /// property (remainder partitions give ranks different extents), so a caller
    /// should reduce the per-rank result across the communicator and fail the run
    /// collectively rather than let one rank abort.
    pub fn try_from_config_decomposed(
        cfg: &UniformMeshConfig,
        decomp: [i32; 3],
        pos: [i32; 3],
    ) -> Result<Self, DecompositionError> {
        Self::try_from_config_decomposed_with(cfg, decomp, pos, HaloTopology::FaceOnly)
    }

    /// Build this rank's local partition with an explicit halo
    /// [`HaloTopology`] — [`HaloTopology::Full26`] for physics that reads a
    /// diagonal (edge or corner) ghost, which the face-only default never
    /// writes. Fallible for the same reason as
    /// [`try_from_config_decomposed`](Self::try_from_config_decomposed).
    pub fn try_from_config_decomposed_with(
        cfg: &UniformMeshConfig,
        decomp: [i32; 3],
        pos: [i32; 3],
        topology: HaloTopology,
    ) -> Result<Self, DecompositionError> {
        Self::try_from_config_decomposed_periodic(
            cfg,
            decomp,
            pos,
            topology,
            HaloPeriodicity::NONE,
        )
    }

    /// Build this rank's local partition with both halo opt-ins: an explicit
    /// [`HaloTopology`] and an explicit [`HaloPeriodicity`].
    ///
    /// On an axis marked periodic the process-grid neighbour lookup **wraps**, so
    /// the ranks at the two ends of that axis become neighbours, every ghost cell
    /// on the axis has an owner, and the faces on it stop being physical
    /// boundaries ([`FvMesh::for_each_face`] emits no `patch` there, so no boundary
    /// condition is applied on top of the halo). When the axis is not split
    /// (`decomp[axis] == 1`) the wrapped owner is *this* rank and the block lands
    /// in [`HaloPlan::local_copies`] instead of in a message — which is what makes
    /// a single-rank or pencil-decomposed periodic run work.
    ///
    /// The ghost **geometry** on a wrapped axis is the *image* band, not the
    /// owner's coordinate, which is what a periodic ghost must be: the cell at
    /// `x = -dx/2` is the image of the cell at `x = L - dx/2`, one period to the
    /// left. Explicit axes require finite positive image widths and centre gaps.
    ///
    /// Fallible for the same reasons as
    /// [`try_from_config_decomposed`](Self::try_from_config_decomposed), plus
    /// one the wrap adds: a periodic axis has a neighbour across it even when the
    /// process grid does not split it, so `ng` wider than that axis's local
    /// interior is refused there too (it would self-wrap out of the interior
    /// block into the opposite ghost band).
    pub fn try_from_config_decomposed_periodic(
        cfg: &UniformMeshConfig,
        decomp: [i32; 3],
        pos: [i32; 3],
        topology: HaloTopology,
        periodicity: HaloPeriodicity,
    ) -> Result<Self, DecompositionError> {
        // Checked on the global config, so every rank refuses the same input alike.
        cfg.validate_mesh_inputs()?;
        let global_n = [cfg.nx, cfg.ny, cfg.nz];
        let lo = cfg.bounds_lo;
        let hi = cfg.bounds_hi;

        // One copy of the base/remainder split, shared with every caller that
        // has to address the global field (see [`extent_offset`]).
        let (local_n, offset) = extent_offset(global_n, decomp, pos);

        // A zero-cell axis — `nx/ny/nz = 0` in the config, or a `decomp` finer
        // than the cell count, which hands the trailing positions nothing — has
        // no cell edges, so the edge array below degenerates to one entry and
        // `build_local_arrays` indexes `[1]` and `[n_global - 1]` off it. That
        // used to be an index panic inside the substrate; name it instead.
        for axis in 0..3 {
            if global_n[axis] == 0 || local_n[axis] == 0 {
                return Err(DecompositionError::ZeroCellAxis {
                    axis,
                    global: global_n,
                    decomp,
                    pos,
                });
            }
        }

        for axis in 0..3 {
            if periodicity.axis(axis) {
                if let Some(edges) = cfg.explicit_axis_edges(axis) {
                    validate_periodic_ghosts(axis, edges, cfg.ng)?;
                }
            }
        }

        let dx = (hi[0] - lo[0]) / global_n[0] as f64;

        let ng = cfg.ng;
        let np = decomp;

        let build_global_edges =
            |n: usize, emin: f64, emax: f64, user: &Option<Vec<f64>>| -> Vec<f64> {
                if let Some(e) = user {
                    // `cfg.validate_mesh_inputs()` above already refused any other
                    // length with `DecompositionError::EdgeArray`; this only
                    // keeps the contract readable at the point of use.
                    debug_assert_eq!(e.len(), n + 1, "edges must have length n+1 = {}", n + 1);
                    e.clone()
                } else {
                    (0..=n)
                        .map(|i| emin + (i as f64) * (emax - emin) / (n as f64))
                        .collect()
                }
            };
        let x_edges_global = build_global_edges(cfg.nx, lo[0], hi[0], &cfg.x_edges);
        let y_edges_global = build_global_edges(cfg.ny, lo[1], hi[1], &cfg.y_edges);
        let z_edges_global = build_global_edges(cfg.nz, lo[2], hi[2], &cfg.z_edges);

        // Per-raw-index spacings and cell centres for one stretchable axis, ghost
        // band included.
        //
        // **Every edge comes out of the global edge array.** The local block
        // `[offset, offset + local_n]` is a slice of it, and so is the ghost band
        // either side as long as the ghost's global edge index is still inside
        // `[0, n_global]` — which is exactly the case where the ghost cell has an
        // owner on another rank. Doing it that way is what makes the mesh
        // partition-invariant: a ghost's `cell_volume` / `cell_centroid` are then
        // computed from the same two f64s, by the same expression, as its owner's,
        // so they agree *bitwise*, and any quantity a solver derives from ghost
        // geometry is independent of how the domain was cut.
        //
        // The previous version instead extrapolated the whole band off the local
        // end spacing (`interior_edges[0] - k·d_left`). On a uniform axis that is
        // the same number; on a stretched one it is not, and a ghost centroid came
        // out wrong by up to 4.04e-02 on a 1.12-stretched 20-cell axis — ~0.8 of a
        // nominal 0.05 cell, growing with `ng`.
        //
        // Only the band *outside* the physical domain has no global edge to slice,
        // and it splits in two by whether the axis wraps.
        //
        // **A periodic axis has one.** The cell one layer past the high end *is*
        // the cell at the low end, displaced by one period, so its edges are the
        // global ones taken modulo `n_global` plus `floor(g/n_global)` periods.
        // That is the law this builder used to approximate by extrapolating
        // linearly off the *first* spacing `d_first` on the low side and the
        // *last* spacing `d_last` on the high side. On a uniform axis those
        // coincide; on a graded one they do not, and the error is the whole
        // difference between the two end cells — on a 1.12-stretched 20-cell axis
        // the first cell is 8.6x narrower than the last (r^19), so a wrapped ghost's
        // `cell_volume` was wrong by that factor and its centre by about half the
        // last cell.
        //
        // **A non-periodic axis has none.** There — the physical boundary, where
        // no cell exists outside and the ghost band is a modelling device for a
        // boundary condition, not an image of anything — the edge stays
        // extrapolated linearly from the global end spacing. That is still a
        // global quantity, so two ranks that can both see such a cell agree on it;
        // and since only the rank holding the boundary has such ghosts, this
        // reproduces the old numbers bit for bit. It is a *choice*, not an
        // identity, and `examples/bench_stretched_ghost_geometry` says so.
        let build_local_arrays = |global_edges: &[f64],
                                  local_n: usize,
                                  offset: usize,
                                  ng: usize,
                                  periodic: bool|
         -> (Vec<f64>, Vec<f64>) {
            let n_global = global_edges.len() - 1;
            let n_g = n_global as i64;
            let d_first = global_edges[1] - global_edges[0];
            let d_last = global_edges[n_global] - global_edges[n_global - 1];
            #[allow(clippy::cast_precision_loss)]
            let edge_at = |g: i64| -> f64 {
                if (0..=n_g).contains(&g) {
                    // Inside the global edge array: slice it, so the two ranks
                    // that can both see this edge get the identical f64.
                    global_edges[g as usize]
                } else if periodic {
                    periodic_image_edge(global_edges, g)
                } else if g < 0 {
                    global_edges[0] + (g as f64) * d_first
                } else {
                    global_edges[n_global] + ((g - n_g) as f64) * d_last
                }
            };
            let n_total = local_n + 2 * ng;
            let g_lo = offset as i64 - ng as i64;
            let mut d_arr = Vec::with_capacity(n_total);
            let mut c_arr = Vec::with_capacity(n_total);
            for j in 0..n_total {
                let e_lo = edge_at(g_lo + j as i64);
                let e_hi = edge_at(g_lo + j as i64 + 1);
                d_arr.push(e_hi - e_lo);
                c_arr.push(cell_centre(e_lo, e_hi));
            }
            (d_arr, c_arr)
        };
        // x, when it is *not* graded, keeps the closed form it has always used —
        // `lo + g·dx + 0.5·dx` on the global index `g` — rather than the edge
        // midpoint `0.5·(e_g + e_{g+1})`. The two are algebraically equal and
        // *not* bitwise equal in general (`fl(g·d) + fl(d/2)` versus
        // `0.5·(fl(g·d) + fl((g+1)·d))`), and every result FIELD and
        // `dev_field_efvm` have ever recorded is pinned to the first. A graded x
        // axis has no closed form, so it goes through the same global-edge slice
        // y and z use — which is what makes the ghost band partition-invariant.
        let (dx_arr, x_arr) = if cfg.x_edges.is_some() {
            build_local_arrays(&x_edges_global, local_n[0], offset[0], ng, periodicity.axis(0))
        } else {
            let n_total = local_n[0] + 2 * ng;
            let g_lo = offset[0] as i64 - ng as i64;
            let mut d_arr = vec![dx; n_total];
            d_arr.shrink_to_fit();
            let c_arr = (0..n_total)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss)]
                    let g = (g_lo + i as i64) as f64;
                    lo[0] + g * dx + 0.5 * dx
                })
                .collect();
            (d_arr, c_arr)
        };
        let (dy_arr, y_arr) =
            build_local_arrays(&y_edges_global, local_n[1], offset[1], ng, periodicity.axis(1));
        let (dz_arr, z_arr) =
            build_local_arrays(&z_edges_global, local_n[2], offset[2], ng, periodicity.axis(2));

        let rank_of =
            |px: i32, py: i32, pz: i32| -> i32 { px * (np[1] * np[2]) + py * np[2] + pz };
        // Face neighbours. `-1` means "physical boundary on that side", which is
        // what `for_each_face` tags a BC face from — so a periodic axis must
        // *not* be -1 there even when the process grid does not split it: the
        // wrapped owner is this rank, the face is interior to the period, and a
        // boundary condition applied on top of the halo would be wrong.
        let mut neighbor = [[-1i32; 2]; 3];
        for axis in 0..3usize {
            for (side, step) in [(0usize, -1i32), (1usize, 1i32)] {
                let q = pos[axis] + step;
                let q = if q >= 0 && q < np[axis] {
                    q
                } else if periodicity.axis(axis) {
                    q.rem_euclid(np[axis])
                } else {
                    continue;
                };
                let mut p = pos;
                p[axis] = q;
                neighbor[axis][side] = rank_of(p[0], p[1], p[2]);
            }
        }

        let mut mesh = UniformMesh {
            ni: local_n[0],
            nj: local_n[1],
            nk: local_n[2],
            ng,
            dx_arr,
            dy_arr,
            dz_arr,
            x_arr,
            y_arr,
            z_arr,
            dx_uniform: if cfg.x_edges.is_some() { None } else { Some(dx) },
            origin: lo,
            offset,
            ni_total: local_n[0] + 2 * ng,
            nj_total: local_n[1] + 2 * ng,
            nk_total: local_n[2] + 2 * ng,
            neighbor,
            decomp,
            pos,
            topology,
            periodicity,
            halo: HaloPlan::empty(),
            axis_nbr: Vec::new(),
            geom_rev: GeometryRevisionCounter::new(),
        };
        mesh.halo = mesh.try_build_halo_plan()?;
        mesh.axis_nbr = mesh.build_axis_nbr();
        Ok(mesh)
    }

    /// Which neighbour directions this mesh's halo plan covers.
    pub fn halo_topology(&self) -> HaloTopology {
        self.topology
    }

    /// Which axes this mesh's halo plan wraps periodically.
    pub fn halo_periodicity(&self) -> HaloPeriodicity {
        self.periodicity
    }

    /// This rank's process-grid shape and position (`[1,1,1]`, `[0,0,0]` serial).
    pub fn process_grid(&self) -> ([i32; 3], [i32; 3]) {
        (self.decomp, self.pos)
    }

    /// Raw flat index from raw (ghost-inclusive) per-axis indices.
    #[inline]
    fn raw_idx(&self, ir: usize, jr: usize, kr: usize) -> usize {
        ir * self.nj_total * self.nk_total + jr * self.nk_total + kr
    }

    /// Decompose a flat index back into raw per-axis indices.
    #[inline]
    fn raw_ijk(&self, c: usize) -> (usize, usize, usize) {
        let kr = c % self.nk_total;
        let jr = (c / self.nk_total) % self.nj_total;
        let ir = c / (self.nj_total * self.nk_total);
        (ir, jr, kr)
    }

    /// Translate slab packing into explicit per-neighbor index lists, one link
    /// per neighbour direction this mesh's [`HaloTopology`] covers.
    ///
    /// For a direction `off ∈ {-1,0,1}³`, the send block is the product over axes
    /// of: the first `ng` interior layers (`off = -1`), the last `ng` interior
    /// layers (`off = +1`), or the whole interior extent (`off = 0`); the recv
    /// block is the same product with the ghost band substituted on the non-zero
    /// axes. Those blocks are disjoint across directions — a face link never
    /// touches an edge or corner ghost — so adding the 20 diagonal links neither
    /// double-writes a forward ghost nor double-counts a reverse contribution.
    ///
    /// **The producer contract** ([`HaloPlan`]): both ends enumerate the shared
    /// block with the same axis nesting (the direction's first non-zero axis
    /// outermost, then the other two in cyclic order) and ascending global index
    /// on every axis, so `send_cells[k]` on this rank is `recv_cells[k]` on the
    /// neighbour's mirrored link. On an `off = 0` axis the two ranks share a
    /// process-grid position and therefore an extent, so the block shapes match.
    /// With no periodic axis the six face links come out in exactly the order and
    /// index order they had when the plan was face-only by construction; a
    /// periodic plan re-sorts the links (see below) and does not promise that
    /// order.
    ///
    /// # The periodic wrap
    ///
    /// With a [`HaloPeriodicity`] axis the neighbour lookup wraps, which adds two
    /// cases the non-periodic plan never had:
    ///
    /// - **The wrapped owner is this rank** (every non-zero axis of `off` is
    ///   unsplit). Then there is no message: the ghost band on the `off` side is
    ///   filled from this rank's own interior layers on the `-off` side, as a
    ///   [`HaloLocalCopy`].
    /// - **Two or more links to the same peer.** `decomp[axis] == 2` makes a
    ///   rank's low and high neighbours on that axis the *same* rank; a 2x2 grid
    ///   with [`HaloTopology::Full26`] can put four of a rank's links on one peer.
    ///   The exchange matches untagged buffers by post order, so the links are
    ///   sorted by [`link_order_key`] — the unordered direction pair, then the
    ///   bitmask of axes the link wrapped on. Both are equal at the two ends of a
    ///   link and the pair together is injective over the links to one peer, so
    ///   "the `k`-th link from `a` to `b` pairs with the `k`-th from `b` to `a`"
    ///   holds. See [`link_order_key`] for the proof sketch.
    ///
    /// Returns [`HaloPlanError::GhostBandWiderThanInterior`] when `ng` exceeds
    /// this rank's interior extent on an axis it has a neighbour across: the send
    /// indices for that axis would run past the interior block into the opposite
    /// ghost band, so the rank would send ghost cells as owned data with matching
    /// buffer sizes and no error anywhere. A periodic axis has a neighbour across
    /// it even when the process grid does not split it, so the refusal covers the
    /// self-wrap too.
    fn try_build_halo_plan(&self) -> Result<HaloPlan, HaloPlanError> {
        let ng = self.ng;
        let n = [self.ni, self.nj, self.nk];

        for (axis, &extent) in n.iter().enumerate() {
            if ng <= extent {
                continue;
            }
            // Only a direction we actually exchange on can mis-pack; an axis with
            // no neighbour contributes no link, so a thin serial axis is fine.
            // `self.neighbor` already carries the periodic wrap, including a
            // self-wrap, so a thin *periodic* axis is caught here too.
            let nb = self.neighbor[axis].iter().copied().find(|&r| r >= 0);
            if let Some(neighbor) = nb {
                return Err(HaloPlanError::GhostBandWiderThanInterior {
                    axis,
                    ng,
                    extent,
                    neighbor,
                });
            }
        }

        let me = self.pos[0] * (self.decomp[1] * self.decomp[2])
            + self.pos[1] * self.decomp[2]
            + self.pos[2];

        // Per-axis block of one direction: (send start, recv start, length) in
        // raw indices. `off = 0` on an axis spans the whole interior.
        let block = |off: [i32; 3]| -> [(usize, usize, usize); 3] {
            let mut blk = [(0usize, 0usize, 0usize); 3];
            for a in 0..3 {
                blk[a] = match off[a] {
                    -1 => (ng, 0, ng),
                    1 => (n[a], ng + n[a], ng),
                    _ => (ng, ng, n[a]),
                };
            }
            blk
        };
        // Enumerate one direction's send and recv index lists. Nests the first
        // non-zero axis outermost, then cyclically — which for a face direction
        // is the traversal the face-only plan always used, and which is the same
        // nesting the peer's `-off` link uses (same first non-zero position).
        let enumerate = |off: [i32; 3]| -> (Vec<usize>, Vec<usize>) {
            let blk = block(off);
            let p0 = off.iter().position(|&d| d != 0).expect("a link direction is non-zero");
            let (p1, p2) = ((p0 + 1) % 3, (p0 + 2) % 3);
            let count = blk[0].2 * blk[1].2 * blk[2].2;
            let mut send = Vec::with_capacity(count);
            let mut recv = Vec::with_capacity(count);
            for t0 in 0..blk[p0].2 {
                for t1 in 0..blk[p1].2 {
                    for t2 in 0..blk[p2].2 {
                        let mut t = [0usize; 3];
                        t[p0] = t0;
                        t[p1] = t1;
                        t[p2] = t2;
                        send.push(self.raw_idx(blk[0].0 + t[0], blk[1].0 + t[1], blk[2].0 + t[2]));
                        recv.push(self.raw_idx(blk[0].1 + t[0], blk[1].1 + t[1], blk[2].1 + t[2]));
                    }
                }
            }
            (send, recv)
        };

        let mut keyed: Vec<(u32, HaloLink)> = Vec::new();
        let mut local_copies = Vec::new();
        for off in link_offsets(self.topology) {
            let Some((rank, wrapped)) = self.neighbor_rank_wrapped(off) else {
                continue;
            };
            if rank == me {
                // Self-wrap: this rank owns the block. The ghost band on the
                // `off` side is filled from the interior layers on the `-off`
                // side — the send block of the mirrored direction, which is what
                // the peer would have sent if it had been another rank.
                let neg = [-off[0], -off[1], -off[2]];
                let (src, _) = enumerate(neg);
                let (_, dst) = enumerate(off);
                debug_assert_eq!(src.len(), dst.len());
                local_copies.push(HaloLocalCopy { src_cells: src, dst_cells: dst });
                continue;
            }
            let (send, recv) = enumerate(off);
            keyed.push((
                link_order_key(off, wrapped),
                HaloLink { rank, send_cells: send, recv_cells: recv },
            ));
        }
        // Stable sort by the both-ends-equal key, so every channel is enumerated
        // in the same relative order on both of its ends.
        //
        // Only needed when an axis wraps: without the wrap, distinct directions
        // land on distinct process-grid positions and therefore distinct ranks,
        // so every channel holds exactly one link and any order is already
        // consistent. Skipping the sort there keeps the non-periodic plan's link
        // order *exactly* what it has always been — the six face links first, in
        // `link_offsets` order — which two unit tests and the bench's recorded
        // link listing pin.
        if self.periodicity.any() {
            keyed.sort_by_key(|&(k, _)| k);
        }
        let links = keyed.into_iter().map(|(_, l)| l).collect();

        Ok(HaloPlan::new_periodic(links, local_copies, self.topology, self.periodicity))
    }

    /// Rank at process-grid position `pos + off`, wrapping on the axes this mesh
    /// marks periodic, together with the bitmask of axes the lookup actually
    /// wrapped on. `None` when the position leaves the grid on a non-periodic
    /// axis (a physical domain boundary in that direction).
    ///
    /// The returned rank may be this rank's own — a periodic axis the process
    /// grid does not split wraps onto itself. The caller turns that into a
    /// [`HaloLocalCopy`] rather than a message.
    fn neighbor_rank_wrapped(&self, off: [i32; 3]) -> Option<(i32, u32)> {
        let mut p = [0i32; 3];
        let mut wrapped = 0u32;
        for a in 0..3 {
            let q = self.pos[a] + off[a];
            if q >= 0 && q < self.decomp[a] {
                p[a] = q;
            } else if self.periodicity.axis(a) {
                p[a] = q.rem_euclid(self.decomp[a]);
                wrapped |= 1 << a;
            } else {
                return None;
            }
        }
        Some((
            p[0] * (self.decomp[1] * self.decomp[2]) + p[1] * self.decomp[2] + p[2],
            wrapped,
        ))
    }

    /// Precompute the six axis neighbours of every cell as raw flat indices, in
    /// the [`CartesianMesh::axis_neighbors`] direction order (`axis·2 + hi`). Only
    /// the entries of *local* cells are ever read; on a uniform grid every local
    /// cell has one neighbour on each side (an interior cell, or a boundary ghost
    /// the BC fills), so the table is exact and never empty for a local cell.
    /// Ghost-cell rows are filled with the cell's own index as a harmless
    /// placeholder — `axis_neighbors` returns an empty slice for non-local cells,
    /// so those rows are never sliced.
    fn build_axis_nbr(&self) -> Vec<usize> {
        let total = self.ni_total * self.nj_total * self.nk_total;
        // Flat strides: x is outermost, z innermost (see `raw_idx`).
        let stride = [self.nj_total * self.nk_total, self.nk_total, 1usize];
        let extent = [self.ni_total, self.nj_total, self.nk_total];
        let mut nbr = vec![0usize; total * 6];
        for c in 0..total {
            let ijk = {
                let (ir, jr, kr) = self.raw_ijk(c);
                [ir, jr, kr]
            };
            for axis in 0..3 {
                for hi in [false, true] {
                    let dir = axis * 2 + hi as usize;
                    let idx = self.raw_ijk_step(c, ijk, axis, hi, stride[axis], extent[axis]);
                    nbr[c * 6 + dir] = idx;
                }
            }
        }
        nbr
    }

    /// Raw flat index of the neighbour of `c` (per-axis indices `ijk`) one cell
    /// along `axis` toward the high side if `hi`. Returns `c` itself when the step
    /// would leave the padded grid — only happens on the outermost ghost ring,
    /// which is never queried.
    #[inline]
    fn raw_ijk_step(
        &self,
        c: usize,
        ijk: [usize; 3],
        axis: usize,
        hi: bool,
        stride: usize,
        extent: usize,
    ) -> usize {
        if hi {
            if ijk[axis] + 1 < extent {
                c + stride
            } else {
                c
            }
        } else if ijk[axis] >= 1 {
            c - stride
        } else {
            c
        }
    }
}

impl FvMesh for UniformMesh {
    fn n_local_cells(&self) -> usize {
        self.ni * self.nj * self.nk
    }

    fn n_cells_total(&self) -> usize {
        self.ni_total * self.nj_total * self.nk_total
    }

    fn is_local_cell(&self, c: usize) -> bool {
        let (ir, jr, kr) = self.raw_ijk(c);
        let ng = self.ng;
        ir >= ng
            && ir < ng + self.ni
            && jr >= ng
            && jr < ng + self.nj
            && kr >= ng
            && kr < ng + self.nk
    }

    fn cell_volume(&self, c: usize) -> f64 {
        let (ir, jr, kr) = self.raw_ijk(c);
        self.dx_arr[ir] * self.dy_arr[jr] * self.dz_arr[kr]
    }

    fn cell_centroid(&self, c: usize) -> Vec3 {
        let (ir, jr, kr) = self.raw_ijk(c);
        [self.x_arr[ir], self.y_arr[jr], self.z_arr[kr]]
    }

    /// Visit every face of this rank's subdomain exactly once, in the
    /// **declared per-cell accumulation order** described in the type-level
    /// documentation: axis-major (all x faces, then all y, then all z), and
    /// within an axis plane-ascending. Therefore every cell — interior, on a
    /// subdomain edge, or on a physical boundary — receives its six
    /// contributions in the order
    ///
    /// ```text
    ///   x-lo, x-hi, y-lo, y-hi, z-lo, z-hi
    /// ```
    ///
    /// on **every** decomposition, so an FV accumulation `acc[owner] += F;
    /// acc[other] -= F;` is bitwise rank-invariant rather than accidentally so.
    /// See [`UniformMesh`]'s "Declared face order" section for why that is a
    /// substrate property and not a nicety, and
    /// `crates/field_core/tests/face_accumulation_order.rs` for the gate.
    ///
    /// Face geometry is partition-independent too: the face centroid is taken
    /// from the **low-side** cell wherever that cell has an owner somewhere in
    /// the global domain, which is exactly the rule that makes a cross-rank
    /// face's centroid bitwise the serial run's. The one exception is the face
    /// on the *global* low end of an axis (a physical-boundary face, or the
    /// periodic wrap face): no other rank can ever see it, its low side is the
    /// extrapolated or wrapped band rather than a cell with an owner, and it
    /// keeps the historical owner-relative arithmetic so no recorded serial
    /// number moves.
    fn for_each_face(&self, f: &mut dyn FnMut(&Face)) {
        let ng = self.ng;

        // ── x faces: planes p = 0 ..= ni, ascending ────────────────────────
        //
        // Plane `p` separates interior cells `p-1` (low side) and `p` (high
        // side); raw index of interior cell `i` is `i + ng`. For `p >= 1` the
        // low side is a local interior cell, so it is the `owner` and the
        // normal points `+x` — including at `p == ni`, where the high side is
        // the ghost layer (an MPI halo cell, or the BC ghost of an `XHi`
        // physical-boundary face). At `p == 0` the low side is the ghost band,
        // which cannot own a face, so the high-side cell owns it and the normal
        // points `-x`.
        //
        // This is the same face *set*, one emission each, that the old
        // cell-major loop produced; only the order and the `p == 0` centroid
        // changed. `(ni + 1) * nj * nk` x faces, as before.
        for p in 0..=self.ni {
            let hi_face = p > 0;
            let (owner_r, other_r) = if hi_face { (p + ng - 1, p + ng) } else { (ng, ng - 1) };
            // Signed normal component and the plane's x coordinate. For a high
            // face both come from the owner, which is the low-side cell — the
            // historical arithmetic, bit for bit. For `p == 0` the plane is read
            // off the low-side ghost *when that ghost has an owner* (this rank
            // is not on the global low end), which is what makes a cross-rank
            // face bitwise the serial `+x` face of the same cell.
            let sign = if hi_face { 1.0 } else { -1.0 };
            let xf = if hi_face {
                self.x_arr[owner_r] + 0.5 * self.dx_arr[owner_r]
            } else if self.offset[0] > 0 {
                self.x_arr[ng - 1] + 0.5 * self.dx_arr[ng - 1]
            } else {
                self.x_arr[ng] - 0.5 * self.dx_arr[ng]
            };
            let patch = if hi_face {
                if p == self.ni && self.neighbor[0][1] < 0 {
                    Some(BoundarySide::XHi as u32)
                } else {
                    None
                }
            } else if self.neighbor[0][0] < 0 {
                Some(BoundarySide::XLo as u32)
            } else {
                None
            };
            for j in 0..self.nj {
                let dy = self.dy_arr[j + ng];
                let yc = self.y_arr[j + ng];
                for k in 0..self.nk {
                    let area = dy * self.dz_arr[k + ng];
                    let owner = self.raw_idx(owner_r, j + ng, k + ng);
                    let other = self.raw_idx(other_r, j + ng, k + ng);
                    f(&Face {
                        owner,
                        other,
                        area_normal: [sign * area, 0.0, 0.0],
                        centroid: [xf, yc, self.z_arr[k + ng]],
                        patch,
                    });
                }
            }
        }

        // ── y faces: planes p = 0 ..= nj, ascending ────────────────────────
        for p in 0..=self.nj {
            let hi_face = p > 0;
            let (owner_r, other_r) = if hi_face { (p + ng - 1, p + ng) } else { (ng, ng - 1) };
            let sign = if hi_face { 1.0 } else { -1.0 };
            let yf = if hi_face {
                self.y_arr[owner_r] + 0.5 * self.dy_arr[owner_r]
            } else if self.offset[1] > 0 {
                self.y_arr[ng - 1] + 0.5 * self.dy_arr[ng - 1]
            } else {
                self.y_arr[ng] - 0.5 * self.dy_arr[ng]
            };
            let patch = if hi_face {
                if p == self.nj && self.neighbor[1][1] < 0 {
                    Some(BoundarySide::YHi as u32)
                } else {
                    None
                }
            } else if self.neighbor[1][0] < 0 {
                Some(BoundarySide::YLo as u32)
            } else {
                None
            };
            // `k` innermost, so consecutive faces address consecutive cells:
            // `k` is the unit-stride axis of the flat layout. The order *within*
            // a plane is free — no two faces in one plane touch the same cell —
            // so it is chosen for locality alone.
            for i in 0..self.ni {
                let dx = self.dx_arr[i + ng];
                let xc = self.x_arr[i + ng];
                for k in 0..self.nk {
                    let area = dx * self.dz_arr[k + ng];
                    let owner = self.raw_idx(i + ng, owner_r, k + ng);
                    let other = self.raw_idx(i + ng, other_r, k + ng);
                    f(&Face {
                        owner,
                        other,
                        area_normal: [0.0, sign * area, 0.0],
                        centroid: [xc, yf, self.z_arr[k + ng]],
                        patch,
                    });
                }
            }
        }

        // ── z faces: planes p = 0 ..= nk, ascending ────────────────────────
        for p in 0..=self.nk {
            let hi_face = p > 0;
            let (owner_r, other_r) = if hi_face { (p + ng - 1, p + ng) } else { (ng, ng - 1) };
            let sign = if hi_face { 1.0 } else { -1.0 };
            let zf = if hi_face {
                self.z_arr[owner_r] + 0.5 * self.dz_arr[owner_r]
            } else if self.offset[2] > 0 {
                self.z_arr[ng - 1] + 0.5 * self.dz_arr[ng - 1]
            } else {
                self.z_arr[ng] - 0.5 * self.dz_arr[ng]
            };
            let patch = if hi_face {
                if p == self.nk && self.neighbor[2][1] < 0 {
                    Some(BoundarySide::ZHi as u32)
                } else {
                    None
                }
            } else if self.neighbor[2][0] < 0 {
                Some(BoundarySide::ZLo as u32)
            } else {
                None
            };
            for i in 0..self.ni {
                let dx = self.dx_arr[i + ng];
                let xc = self.x_arr[i + ng];
                for j in 0..self.nj {
                    let area = dx * self.dy_arr[j + ng];
                    let owner = self.raw_idx(i + ng, j + ng, owner_r);
                    let other = self.raw_idx(i + ng, j + ng, other_r);
                    f(&Face {
                        owner,
                        other,
                        area_normal: [0.0, 0.0, sign * area],
                        centroid: [xc, self.y_arr[j + ng], zf],
                        patch,
                    });
                }
            }
        }
    }

    fn halo_plan(&self) -> &HaloPlan {
        &self.halo
    }

    fn geometry_revision(&self) -> GeometryRevision {
        self.geom_rev.get()
    }
}

impl StructuredMesh for UniformMesh {
    fn dims(&self) -> [usize; 3] {
        [self.ni, self.nj, self.nk]
    }

    fn n_ghost(&self) -> usize {
        self.ng
    }

    fn total_dims(&self) -> [usize; 3] {
        [self.ni_total, self.nj_total, self.nk_total]
    }

    fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        self.raw_idx(i + self.ng, j + self.ng, k + self.ng)
    }

    fn idx_raw(&self, ir: usize, jr: usize, kr: usize) -> usize {
        self.raw_idx(ir, jr, kr)
    }

    fn spacing(&self, axis: usize, n: usize) -> f64 {
        match axis {
            0 => self.dx_arr[n + self.ng],
            1 => self.dy_arr[n + self.ng],
            2 => self.dz_arr[n + self.ng],
            _ => panic!("axis must be 0, 1, or 2"),
        }
    }

    fn locate(&self, point: Vec3) -> Option<([usize; 3], [f64; 3])> {
        // Uniform x keeps the closed-form weight (see `dx_uniform`): raw cell ir
        // covers interior i = ir-ng, center at origin + (offset + i + 0.5)*dx.
        // A graded x axis brackets `x_arr`, exactly as y and z do.
        let (i_lo, tx) = if let Some(dx) = self.dx_uniform {
            let pf = (point[0] - self.origin[0]) / dx - 0.5 - self.offset[0] as f64
                + self.ng as f64;
            let lo_i = pf.floor();
            if lo_i < 0.0 || lo_i >= (self.ni_total as f64) - 1.0 {
                return None;
            }
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            (lo_i as usize, (pf - lo_i).clamp(0.0, 1.0))
        } else {
            bracket_centers(point[0], &self.x_arr)?
        };

        // Stretched y / z: bracket against the raw cell-center arrays.
        let (j_lo, ty) = bracket_centers(point[1], &self.y_arr)?;
        let (k_lo, tz) = bracket_centers(point[2], &self.z_arr)?;
        Some(([i_lo, j_lo, k_lo], [tx, ty, tz]))
    }
}

impl CartesianMesh for UniformMesh {
    fn axis_neighbors(&self, c: usize, axis: usize, hi: bool) -> &[usize] {
        // Only local cells carry a reconstruction stencil (mirrors ForestMesh);
        // a boundary-adjacent local cell's outward neighbour is the BC-filled
        // ghost, exactly what the MUSCL slope pass wants.
        if !self.is_local_cell(c) {
            return &[];
        }
        let dir = axis * 2 + hi as usize;
        &self.axis_nbr[c * 6 + dir..c * 6 + dir + 1]
    }
}

/// Sort key that puts a rank's halo links to one peer in an order **both ends of
/// each link agree on**, which is what the exchange needs: it posts untagged
/// `Isend`/`Irecv` pairs, and MPI matches those by post order, so two links to
/// the same peer would otherwise deliver each other's data.
///
/// The key is `(canonical direction pair, bitmask of axes this link wrapped on)`.
/// Two facts make it work, and both are needed:
///
/// 1. **It is equal at the two ends of a link.** A link this rank makes in
///    direction `off` is the same link the peer makes in direction `-off`. The
///    direction code canonicalises `off` and `-off` to the same value by flipping
///    the sign so the first non-zero component is `+1`. The wrap mask is equal
///    too: if `pos[a] + off[a]` left the grid on axis `a`, the peer's coordinate
///    there is the wrapped one, and stepping back by `-off[a]` leaves the grid
///    again — and if it did *not* leave the grid, the peer's step back lands on
///    `pos[a]`, inside it. So this rank wrapped on `a` iff the peer did.
/// 2. **It is injective over the links to one peer.** Two links to one peer with
///    the same direction code are `off` and `-off`. For every axis with
///    `off[a] != 0`, at least one of the two must wrap (otherwise
///    `pos[a] + off[a]` and `pos[a] - off[a]` are both in the grid and differ, so
///    the two targets are different ranks). Both wrap on `a` only when
///    `decomp[a] == 1` — and if *every* non-zero axis of `off` has
///    `decomp[a] == 1`, the target is this rank itself and the block is a
///    [`HaloLocalCopy`], not a link. So any genuine pair of links to one peer has
///    an axis where exactly one of them wrapped, and their masks differ.
///
/// With no periodic axis the mask is always 0, so the key degenerates to the
/// direction code, every peer has exactly one link, and the sort is a harmless
/// permutation of [`link_offsets`] order.
fn link_order_key(off: [i32; 3], wrapped: u32) -> u32 {
    let first = off.iter().position(|&d| d != 0).expect("a link direction is non-zero");
    let sign = if off[first] < 0 { -1 } else { 1 };
    #[allow(clippy::cast_sign_loss)]
    let code = (0..3).fold(0u32, |acc, a| acc * 3 + (sign * off[a] + 1) as u32);
    code * 8 + wrapped
}

/// Neighbour directions a plan of this topology links, in a fixed order: the six
/// axis faces first (`-x, +x, -y, +y, -z, +z` — the order the face-only plan has
/// always emitted), then, for [`HaloTopology::Full26`], the 12 edge and 8 corner
/// directions in lexicographic order. Every rank derives its list from the same
/// function, and a direction and its negation are a matched pair, so the two ends
/// of a link always agree on which block they are exchanging.
fn link_offsets(topology: HaloTopology) -> Vec<[i32; 3]> {
    let mut offs = Vec::with_capacity(if topology.covers_diagonals() { 26 } else { 6 });
    for axis in 0..3usize {
        for side in [-1i32, 1] {
            let mut o = [0i32; 3];
            o[axis] = side;
            offs.push(o);
        }
    }
    if topology.covers_diagonals() {
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    if [dx, dy, dz].iter().filter(|&&d| d != 0).count() >= 2 {
                        offs.push([dx, dy, dz]);
                    }
                }
            }
        }
    }
    offs
}

/// Bracket `p` against a raw cell-center array: find `lo` with
/// `arr[lo] <= p < arr[lo+1]` and the fraction within. `None` if outside.
fn bracket_centers(p: f64, arr: &[f64]) -> Option<(usize, f64)> {
    if arr.len() < 2 || p < arr[0] || p > arr[arr.len() - 1] {
        return None;
    }
    let mut lo = arr.len() - 2;
    for j in 0..arr.len() - 1 {
        if arr[j] <= p && p < arr[j + 1] {
            lo = j;
            break;
        }
    }
    let denom = arr[lo + 1] - arr[lo];
    let t = if denom.abs() < 1e-30 { 0.0 } else { ((p - arr[lo]) / denom).clamp(0.0, 1.0) };
    Some((lo, t))
}

/// Nearest face to `coord` among `edges[min_index ..= max_index]`, with the
/// displacement expressed in cells. Shared by
/// [`UniformMeshConfig::snap_to_face`] and
/// [`UniformMeshConfig::snap_to_interior_face`]; `edges` must be monotone
/// increasing with at least two entries.
fn snap_in_edges(edges: &[f64], coord: f64, min_index: usize, max_index: usize) -> FaceSnap {
    let n = edges.len() - 1;
    debug_assert!(min_index <= max_index && max_index <= n);
    let mut index = min_index;
    let mut best = (edges[min_index] - coord).abs();
    for (i, &e) in edges.iter().enumerate().take(max_index + 1).skip(min_index + 1) {
        let d = (e - coord).abs();
        if d < best {
            best = d;
            index = i;
        }
    }
    // Normalise by the width of the cell that *contained* `coord` (the end cell
    // if it was outside), so `offset_cells` is a fraction of a local cell and
    // stays comparable across resolutions and across stretched axes.
    let mut host = n - 1;
    for (c, &e_hi) in edges.iter().enumerate().skip(1) {
        if coord < e_hi {
            host = c - 1;
            break;
        }
    }
    let w = edges[host + 1] - edges[host];
    let delta = edges[index] - coord;
    FaceSnap {
        index,
        coord: edges[index],
        offset_cells: if w > 0.0 { delta / w } else { 0.0 },
    }
}

/// An explicit cell-edge array (`x_edges` / `y_edges` / `z_edges`) that does not
/// describe a mesh, and why.
///
/// Every variant names the **axis** and, where there is one, the **index** and
/// the edge or centre value(s) at fault, because the array came from a config file or a
/// generator loop and "edges 1 and 2 of y are 0.5 and 0.4" is the only form of
/// the message a user can act on.
///
/// Returned by [`UniformMeshConfig::validate_axis_edges`] /
/// [`UniformMeshConfig::validate_edges`] and, wrapped as
/// [`DecompositionError::EdgeArray`], by every fallible [`UniformMesh`]
/// constructor. Before it existed only the length was checked, anywhere.
///
/// `NotIncreasing` and `NonFinite` both carry `f64`s, so this type is
/// [`PartialEq`] but deliberately **not** [`Eq`]: a `NonFinite { value: NaN }`
/// does not equal itself, which is exactly what IEEE-754 says and why
/// [`UniformMesh`]'s own tests match on the variant rather than comparing it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EdgeArrayError {
    /// The array is not `n + 1` long for an axis of `n` cells, so it does not
    /// even describe that many cells. `cells: 0` means the axis has no cells and
    /// therefore no edges at all (see [`DecompositionError::ZeroCellAxis`]).
    WrongLength {
        /// Axis (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Interior cell count on that axis, from the config.
        cells: usize,
        /// Length of the array that was supplied.
        got: usize,
    },
    /// An edge is `NaN` or infinite. Checked over the whole array *before*
    /// monotonicity, because every comparison against `NaN` is false and a
    /// pairwise monotonicity test therefore steps straight over one.
    NonFinite {
        /// Axis (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Index of the offending edge in the `n + 1`-long array.
        index: usize,
        /// The value found there.
        value: f64,
    },
    /// Two consecutive edges are not strictly increasing: `edges[index + 1] <=
    /// edges[index]`. Equal edges are a **zero-width** cell and are refused for
    /// the same reason a decreasing pair is — a zero cell volume is a division
    /// by zero in every consumer that normalises by it, and a zero face area
    /// silently drops a flux.
    NotIncreasing {
        /// Axis (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Index of the lower edge of the offending pair.
        index: usize,
        /// `edges[index]`.
        lo: f64,
        /// `edges[index + 1]`.
        hi: f64,
    },
    /// The cell centre is non-finite or not greater than its predecessor.
    InvalidCentre {
        /// Axis (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Global cell index.
        index: usize,
        /// Computed cell centre.
        value: f64,
    },
}

impl fmt::Display for EdgeArrayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = |axis: usize| ["x", "y", "z"].get(axis).copied().unwrap_or("?");
        match *self {
            EdgeArrayError::WrongLength { axis, cells, got } => write!(
                f,
                "{}_edges has length {got}, but axis {axis} ({}) has {cells} cells and so needs \
                 exactly {} edges",
                name(axis),
                name(axis),
                cells + 1
            ),
            EdgeArrayError::NonFinite { axis, index, value } => write!(
                f,
                "{}_edges[{index}] is {value}, not a finite coordinate: axis {axis} ({}) would \
                 have non-finite cell widths, volumes and face areas",
                name(axis),
                name(axis)
            ),
            EdgeArrayError::NotIncreasing {
                axis,
                index,
                lo,
                hi,
            } => write!(
                f,
                "{}_edges must be strictly increasing, but [{index}] = {lo} and [{}] = {hi} on \
                 axis {axis} ({}): that cell has width {} and so a non-positive volume and face \
                 area",
                name(axis),
                index + 1,
                name(axis),
                hi - lo
            ),
            EdgeArrayError::InvalidCentre { axis, index, value } => write!(
                f,
                "{}_edges gives centre {value} for cell {index} on axis {axis}; \
                 cell centres must be finite and strictly increasing",
                name(axis)
            ),
        }
    }
}

impl std::error::Error for EdgeArrayError {}

/// Error returned by the fallible mesh decomposition entry points.
///
/// Not [`Eq`] since [`EdgeArray`](Self::EdgeArray) carries edge coordinates and
/// one of them may be `NaN` — see [`EdgeArrayError`].
#[derive(Debug, Clone, PartialEq)]
pub enum DecompositionError {
    /// MPI reported a non-positive rank count.
    InvalidRankCount(i32),
    /// More ranks were requested than can be assigned without zero-cell ranks.
    TooManyRanks {
        /// Requested communicator size.
        size: i32,
        /// Global cell counts used to constrain the process grid.
        global: [usize; 3],
    },
    /// An axis ends up with **zero** interior cells on this rank, either because
    /// the config itself asks for zero cells on it, or because the process grid
    /// splits it into more parts than it has cells.
    ///
    /// A zero-cell axis has no cell edges, so everything downstream of it is
    /// degenerate: the edge array is a single value (or, for a zero-cell *global*
    /// axis built from the bounding box, a single `NaN`), the spacing the ghost
    /// band is extrapolated from does not exist, and the mesh's volumes and
    /// centroids are meaningless. Before this variant existed,
    /// [`UniformMesh::try_from_config_decomposed_with`] walked into that case and
    /// **panicked** with an index underflow deep inside its local-array builder —
    /// a backtrace into substrate internals instead of a named error naming the
    /// axis. [`factor_decomposition`] never produces such a grid
    /// ([`TooManyRanks`](Self::TooManyRanks)), but a caller is free to pass a
    /// hand-written `decomp` straight to the mesh builder, and `nx`/`ny`/`nz`
    /// come from user TOML where `0` is just another integer.
    ZeroCellAxis {
        /// Axis (0 = x, 1 = y, 2 = z) that has no cells.
        axis: usize,
        /// Global interior cell counts from the config.
        global: [usize; 3],
        /// Process-grid shape that was requested.
        decomp: [i32; 3],
        /// This rank's position in that process grid.
        pos: [i32; 3],
    },
    /// An explicit `x_edges` / `y_edges` / `z_edges` does not describe a mesh —
    /// see [`EdgeArrayError`]. Wrapped rather than flattened so the config stays
    /// the single owner of that refusal and its fields, and so a caller that
    /// only wants to vet a config can call
    /// [`UniformMeshConfig::validate_edges`] without going near a process grid.
    ///
    /// This is a *global* property of the config, unlike
    /// [`HaloPlan`](Self::HaloPlan) and [`ZeroCellAxis`](Self::ZeroCellAxis):
    /// every rank refuses the same config identically, so under MPI there is
    /// nothing to reduce.
    EdgeArray(EdgeArrayError),
    /// At least one ghost layer is required for boundary indexing.
    ZeroGhostLayers,
    /// A domain endpoint is not finite.
    NonFiniteBounds {
        /// Axis (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Lower domain bound.
        lo: f64,
        /// Upper domain bound.
        hi: f64,
    },
    /// The upper domain bound must exceed the lower bound.
    InvalidBounds {
        /// Axis (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Lower domain bound.
        lo: f64,
        /// Upper domain bound.
        hi: f64,
    },
    /// An explicit endpoint disagrees with its domain bound beyond round-off.
    EdgeBoundsMismatch {
        /// Axis (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Endpoint index in the explicit array.
        index: usize,
        /// Supplied edge coordinate.
        edge: f64,
        /// Corresponding domain bound.
        bound: f64,
    },
    /// A periodic ghost has a non-positive or non-finite width or centre gap.
    InvalidPeriodicGhost {
        /// Axis (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Signed global cell index outside the physical domain.
        index: i64,
    },
    /// The partition is addressable, but it cannot carry a halo plan — see
    /// [`HaloPlanError`]. Wrapped rather than flattened so the halo module stays
    /// the single owner of that refusal and its fields.
    HaloPlan(HaloPlanError),
}

impl fmt::Display for DecompositionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecompositionError::InvalidRankCount(size) => {
                write!(f, "rank count must be >= 1, got {size}")
            }
            DecompositionError::TooManyRanks { size, global } => write!(
                f,
                "cannot decompose {size} ranks over grid {global:?}: too many ranks for the cell count"
            ),
            DecompositionError::ZeroCellAxis { axis, global, decomp, pos } => write!(
                f,
                "zero-cell axis {axis}: global cells {global:?} over process grid {decomp:?} \
                 at position {pos:?} leaves this rank no interior cells on that axis, so it \
                 has no cell edges and no spacing"
            ),
            // Forward verbatim: `from_config_decomposed`'s panic message, and
            // every caller that already prints this, must not change wording.
            DecompositionError::EdgeArray(e) => write!(f, "{e}"),
            DecompositionError::ZeroGhostLayers => write!(f, "mesh requires ng >= 1, got 0"),
            DecompositionError::NonFiniteBounds { axis, lo, hi } => write!(
                f, "non-finite bounds on axis {axis}: {lo}..{hi}"
            ),
            DecompositionError::InvalidBounds { axis, lo, hi } => write!(
                f, "bounds on axis {axis} must be strictly increasing, got {lo}..{hi}"
            ),
            DecompositionError::EdgeBoundsMismatch { axis, index, edge, bound } => write!(
                f,
                "edge {index} on axis {axis} is {edge}, but the domain bound is {bound}: \
                 set the end edge to the bound"
            ),
            DecompositionError::InvalidPeriodicGhost { axis, index } => write!(
                f,
                "periodic ghost cell {index} on axis {axis} needs a finite positive width and centre gap"
            ),
            DecompositionError::HaloPlan(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for DecompositionError {}

impl From<HaloPlanError> for DecompositionError {
    fn from(e: HaloPlanError) -> Self {
        DecompositionError::HaloPlan(e)
    }
}

impl From<EdgeArrayError> for DecompositionError {
    fn from(e: EdgeArrayError) -> Self {
        DecompositionError::EdgeArray(e)
    }
}

/// Factor `size` MPI ranks into a balanced 3D process grid `[npx, npy, npz]`,
/// MPI_Dims_create-style: distribute the prime factors of `size` to whichever axis
/// currently has the most cells per rank, never splitting an axis finer than its
/// global cell count. The product of the result always equals `size` on success.
///
/// Returns [`DecompositionError::TooManyRanks`] if `size` cannot be placed
/// without giving some rank zero cells.
pub fn factor_decomposition(
    size: i32,
    global: [usize; 3],
) -> Result<[i32; 3], DecompositionError> {
    if size < 1 {
        return Err(DecompositionError::InvalidRankCount(size));
    }
    let mut decomp = [1i32; 3];
    if size == 1 {
        return Ok(decomp);
    }

    // Prime factorization of `size`, largest factor first (greedy balances better).
    let mut factors = Vec::new();
    let mut n = size;
    let mut f = 2;
    while f * f <= n {
        while n % f == 0 {
            factors.push(f);
            n /= f;
        }
        f += 1;
    }
    if n > 1 {
        factors.push(n);
    }
    factors.sort_unstable_by(|a, b| b.cmp(a));

    for fac in factors {
        let mut best: Option<usize> = None;
        let mut best_load = -1.0f64;
        for d in 0..3 {
            let next = decomp[d] as usize * fac as usize;
            if next <= global[d].max(1) {
                let load = global[d] as f64 / decomp[d] as f64;
                if load > best_load {
                    best_load = load;
                    best = Some(d);
                }
            }
        }
        let d = best.ok_or(DecompositionError::TooManyRanks { size, global })?;
        decomp[d] *= fac;
    }
    Ok(decomp)
}

/// This rank's local interior extent and global cell offset under the base /
/// remainder split `UniformMesh` partitions with.
///
/// Returns `(extent, offset)`: `extent[d]` interior cells on axis `d`, starting
/// at global cell `offset[d]`. The split gives the first `global[d] % decomp[d]`
/// positions one extra cell, so ranks do **not** all hold the same extent — which
/// is why a halo-plan refusal is a per-rank property and why a gather must carry
/// its own offset header.
///
/// This is the arithmetic
/// [`UniformMesh::try_from_config_decomposed_with`](UniformMesh::try_from_config_decomposed_with)
/// itself uses, exposed because every caller that has to address the *global*
/// field — a gather, a partition-invariance digest, an analytic oracle evaluated
/// on global indices, a per-rank IO window — needs it and would otherwise restate
/// it. A restatement that drifts produces a silently mis-addressed gather, not an
/// error, so there is exactly one copy and it is this one.
///
/// ```
/// use field_core::uniform::extent_offset;
/// // 7 cells over 3 ranks on x: extents 3,2,2 at offsets 0,3,5.
/// assert_eq!(extent_offset([7, 1, 1], [3, 1, 1], [0, 0, 0]).0[0], 3);
/// assert_eq!(extent_offset([7, 1, 1], [3, 1, 1], [1, 0, 0]), ([2, 1, 1], [3, 0, 0]));
/// assert_eq!(extent_offset([7, 1, 1], [3, 1, 1], [2, 0, 0]), ([2, 1, 1], [5, 0, 0]));
/// ```
///
/// # Panics
///
/// Panics if any `decomp[d] < 1`, or if `pos[d]` is negative or outside
/// `0..decomp[d]` — a process grid that cannot address the rank.
#[must_use]
pub fn extent_offset(
    global: [usize; 3],
    decomp: [i32; 3],
    pos: [i32; 3],
) -> ([usize; 3], [usize; 3]) {
    let mut extent = [0usize; 3];
    let mut offset = [0usize; 3];
    for d in 0..3 {
        assert!(decomp[d] >= 1, "decomp[{d}] = {} must be >= 1", decomp[d]);
        assert!(
            pos[d] >= 0 && pos[d] < decomp[d],
            "pos[{d}] = {} outside 0..{}",
            pos[d],
            decomp[d]
        );
        #[allow(clippy::cast_sign_loss)]
        let np = decomp[d] as usize;
        #[allow(clippy::cast_sign_loss)]
        let p = pos[d] as usize;
        let base = global[d] / np;
        let remainder = global[d] % np;
        if p < remainder {
            extent[d] = base + 1;
            offset[d] = p * (base + 1);
        } else {
            extent[d] = base;
            offset[d] = remainder * (base + 1) + (p - remainder) * base;
        }
    }
    (extent, offset)
}

/// This rank's `[px, py, pz]` position in the process grid, inverting the rank
/// ordering `rank = px*(npy*npz) + py*npz + pz` that [`UniformMesh`] uses for
/// neighbor lookup.
pub fn rank_position(rank: i32, decomp: [i32; 3]) -> [i32; 3] {
    let ny = decomp[1];
    let nz = decomp[2];
    [rank / (ny * nz), (rank / nz) % ny, rank % nz]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> UniformMeshConfig {
        UniformMeshConfig {
            nx: 10,
            ny: 10,
            nz: 10,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0; 3],
            ..Default::default()
        }
    }

    // ── geometric edge grading (the one copy of the stretch construction) ──

    #[test]
    fn geometric_edges_at_ratio_one_is_bitwise_the_uniform_axis() {
        // The degenerate case has to be *exactly* uniform, not nearly uniform:
        // a consumer that grades with a configurable ratio and sweeps it down to
        // 1.0 must land on the same mesh the no-edge-array path builds, or its
        // "uniform" control row is a different grid from the uniform run.
        for n in [1usize, 2, 3, 7, 10, 64] {
            let got = UniformMeshConfig::geometric_edges(n, -0.25, 1.75, 1.0);
            #[allow(clippy::cast_precision_loss)]
            let want: Vec<f64> =
                (0..=n).map(|i| -0.25 + (i as f64) * (1.75 - -0.25) / (n as f64)).collect();
            assert_eq!(got, want, "n = {n}: ratio 1.0 must be bitwise uniform");
        }
        // And bitwise equal to what the mesh itself builds with no edge array.
        let graded = UniformMeshConfig { ny: 10, ..cfg() }.geometric_y_edges(1.0);
        let m_graded = UniformMesh::from_config(&graded);
        let m_plain = UniformMesh::from_config(&cfg());
        for c in 0..m_plain.n_cells_total() {
            assert_eq!(m_graded.cell_centroid(c), m_plain.cell_centroid(c), "cell {c}");
            assert_eq!(m_graded.cell_volume(c), m_plain.cell_volume(c), "cell {c}");
        }
    }

    #[test]
    fn geometric_edges_span_the_requested_extent_exactly() {
        // Both ends exact — the near edge because it is pushed first, the far
        // edge because it is pinned. Everything downstream (bounds checks, a
        // consumer comparing a wall coordinate against `bounds_hi`) relies on
        // the total extent carrying no accumulated drift, which the naive
        // cumulative sum does not give at ratio != 1.
        for &(n, lo, hi) in &[(1usize, 0.0, 1.0), (8, 0.0, 0.05), (33, -2.0, 7.5), (64, 1.0, 1.1)]
        {
            for &ratio in &[0.5, 0.88, 1.0, 1.12, 1.5, 3.0] {
                let e = UniformMeshConfig::geometric_edges(n, lo, hi, ratio);
                assert_eq!(e.len(), n + 1, "n = {n} must give n+1 edges");
                assert_eq!(e[0], lo, "n = {n} ratio = {ratio}: near edge");
                assert_eq!(e[n], hi, "n = {n} ratio = {ratio}: far edge");
            }
        }
    }

    #[test]
    fn geometric_edges_are_strictly_monotone_with_the_requested_ratio() {
        // Monotone is the invariant `UniformMesh` depends on: a non-monotone edge
        // array gives a negative cell volume, which nothing checks.
        for &ratio in &[0.5, 0.88, 1.0, 1.12, 1.5, 3.0] {
            let n = 40usize;
            let e = UniformMeshConfig::geometric_edges(n, 0.0, 2.0, ratio);
            for j in 0..n {
                assert!(
                    e[j + 1] > e[j],
                    "ratio = {ratio} edge {j}: {} -> {} is not increasing",
                    e[j],
                    e[j + 1]
                );
            }
            // And the widths really are in the requested ratio (up to the far
            // edge, which is pinned and therefore absorbs the round-off).
            for j in 0..n - 2 {
                let (a, b) = (e[j + 1] - e[j], e[j + 2] - e[j + 1]);
                assert!(
                    (b / a - ratio).abs() < 1e-12,
                    "ratio = {ratio} cells {j},{}: width ratio {} != {ratio}",
                    j + 1,
                    b / a
                );
            }
        }
    }

    #[test]
    fn the_per_axis_graders_use_the_configs_own_counts_and_bounds() {
        let base = UniformMeshConfig {
            ny: 24,
            nz: 12,
            bounds_lo: [0.0, -1.0, 2.0],
            bounds_hi: [1.0, 0.5, 9.0],
            ..cfg()
        };
        let c = base.clone().geometric_y_edges(1.1).geometric_z_edges(0.9);
        let y = c.y_edges.as_ref().expect("y_edges set");
        let z = c.z_edges.as_ref().expect("z_edges set");
        assert_eq!(y.len(), 25);
        assert_eq!(z.len(), 13);
        assert_eq!((y[0], y[24]), (-1.0, 0.5));
        assert_eq!((z[0], z[12]), (2.0, 9.0));
        assert_eq!(*y, UniformMeshConfig::geometric_edges(24, -1.0, 0.5, 1.1));
        assert_eq!(*z, UniformMeshConfig::geometric_edges(12, 2.0, 9.0, 0.9));
        // And the mesh accepts them (the n+1 length assertion is the thing a
        // hand-rolled call gets wrong).
        let _ = UniformMesh::from_config(&c);
    }

    // ── face snapping: "a geometry feature must land on a mesh line" ──

    #[test]
    fn snapping_puts_a_feature_on_the_nearest_face_and_reports_the_offset() {
        // 10 uniform cells over [0, 1]: dx = 0.1.
        let c = UniformMeshConfig { nx: 10, ..cfg() };
        // Already a face: no movement, and the index is that face.
        for (i, want) in [(0usize, 0.0), (5, 0.5), (10, 1.0)] {
            let s = c.snap_to_face(0, want);
            assert_eq!(s.index, i, "coord {want}");
            assert_eq!(s.offset_cells, 0.0, "coord {want} should not move");
            assert!((s.coord - want).abs() < 1e-15);
        }
        // Below the midpoint snaps down, above snaps up, and the offset is the
        // signed movement in cells.
        let down = c.snap_to_face(0, 0.34);
        assert_eq!(down.index, 3);
        assert!((down.offset_cells - -0.4).abs() < 1e-12, "{}", down.offset_cells);
        let up = c.snap_to_face(0, 0.36);
        assert_eq!(up.index, 4);
        assert!((up.offset_cells - 0.4).abs() < 1e-12, "{}", up.offset_cells);
        // Never further than half a cell, for any coordinate in the domain.
        for k in 0..=1000 {
            #[allow(clippy::cast_precision_loss)]
            let x = (k as f64) / 1000.0;
            let s = c.snap_to_face(0, x);
            assert!(
                s.offset_cells.abs() <= 0.5 + 1e-12,
                "x = {x} moved {} cells",
                s.offset_cells
            );
            assert!(s.index <= 10);
        }
        // Outside the domain clamps to the nearer end face.
        assert_eq!(c.snap_to_face(0, -3.0).index, 0);
        assert_eq!(c.snap_to_face(0, 4.0).index, 10);
    }

    #[test]
    fn snapping_follows_a_stretched_axis_and_the_interior_form_keeps_a_cell_each_side() {
        let c = UniformMeshConfig { ny: 16, ..cfg() }.geometric_y_edges(1.2);
        let e = c.y_edges.clone().expect("graded");
        // Snapping to an edge value returns that edge exactly, cell widths and
        // all — this is the property the caller needs, since it then compares a
        // cell centroid against `coord`.
        for (j, &want) in e.iter().enumerate() {
            let s = c.snap_to_face(1, want);
            assert_eq!(s.index, j, "edge {j} = {want}");
            assert_eq!(s.coord, want);
            assert_eq!(s.offset_cells, 0.0);
        }
        // A coordinate just inside a wide far cell still snaps to that cell's
        // nearer face, and the offset is a fraction of the *local* (wide) cell.
        let mid = 0.5 * (e[14] + e[15]);
        let s = c.snap_to_face(1, mid);
        assert!(s.index == 14 || s.index == 15);
        assert!(s.offset_cells.abs() <= 0.5 + 1e-12, "{}", s.offset_cells);
        // The interior form never lands on a domain boundary face.
        assert_eq!(c.snap_to_interior_face(1, -5.0).index, 1);
        assert_eq!(c.snap_to_interior_face(1, 5.0).index, 15);
        // It agrees with the unrestricted form everywhere the latter is interior.
        let open = c.snap_to_face(1, mid);
        assert_eq!(c.snap_to_interior_face(1, mid), open);
    }

    // ── zero-cell axes: a named error, not an index panic ──

    #[test]
    fn a_zero_cell_config_axis_is_a_named_error_not_a_panic() {
        // `nx/ny/nz` come from user TOML, where 0 is just another integer. The
        // edge array for a zero-cell axis has a single entry, which the
        // local-array builder indexes `[1]` and `[n_global - 1]` off.
        for axis in 0..3usize {
            let mut c = cfg();
            match axis {
                0 => c.nx = 0,
                1 => c.ny = 0,
                _ => c.nz = 0,
            }
            let got = UniformMesh::try_from_config_decomposed_with(
                &c,
                [1, 1, 1],
                [0, 0, 0],
                HaloTopology::FaceOnly,
            );
            assert_eq!(
                got.err(),
                Some(DecompositionError::ZeroCellAxis {
                    axis,
                    global: [c.nx, c.ny, c.nz],
                    decomp: [1, 1, 1],
                    pos: [0, 0, 0],
                }),
                "axis {axis} with zero cells must be refused, not panic"
            );
        }
    }

    #[test]
    fn a_decomp_finer_than_the_cell_count_is_a_named_error_not_a_panic() {
        // 3 cells on y over 5 ranks: positions 0,1,2 own one cell each and
        // positions 3,4 own none. `factor_decomposition` never builds this grid
        // (it returns `TooManyRanks`), but nothing stops a caller handing a
        // hand-written `decomp` straight to the mesh builder, and that path used
        // to reach the degenerate local arrays.
        let c = UniformMeshConfig { nx: 8, ny: 3, nz: 8, ng: 1, ..cfg() };
        for p in 0..3 {
            assert!(
                UniformMesh::try_from_config_decomposed(&c, [1, 5, 1], [0, p, 0]).is_ok(),
                "position {p} owns a cell and must still build"
            );
        }
        for p in 3..5 {
            assert_eq!(
                UniformMesh::try_from_config_decomposed(&c, [1, 5, 1], [0, p, 0]).err(),
                Some(DecompositionError::ZeroCellAxis {
                    axis: 1,
                    global: [8, 3, 8],
                    decomp: [1, 5, 1],
                    pos: [0, p, 0],
                }),
                "position {p} owns no cells"
            );
        }
        let mut c0 = UniformMeshConfig { nx: 8, ny: 8, nz: 3, ng: 0, ..cfg() };
        assert_eq!(
            UniformMesh::try_from_config_decomposed(&c0, [1, 1, 5], [0, 0, 4]).err(),
            Some(DecompositionError::ZeroGhostLayers)
        );
        c0.ng = 1;
        assert_eq!(
            UniformMesh::try_from_config_decomposed(&c0, [1, 1, 5], [0, 0, 4]).err(),
            Some(DecompositionError::ZeroCellAxis {
                axis: 2,
                global: [8, 8, 3],
                decomp: [1, 1, 5],
                pos: [0, 0, 4],
            })
        );
        // The error prints the axis and the grid, not a backtrace.
        let msg = DecompositionError::ZeroCellAxis {
            axis: 1,
            global: [8, 3, 8],
            decomp: [1, 5, 1],
            pos: [0, 4, 0],
        }
        .to_string();
        assert!(msg.contains("zero-cell axis 1"), "{msg}");
        assert!(msg.contains("[1, 5, 1]"), "{msg}");
    }

    #[test]
    fn cell_counts() {
        let m = UniformMesh::from_config(&cfg());
        assert_eq!(m.n_cells_total(), 14 * 14 * 14);
        assert_eq!(m.n_local_cells(), 1000);
    }

    #[test]
    fn idx_and_centroid() {
        let m = UniformMesh::from_config(&cfg());
        assert_eq!(m.idx(0, 0, 0), 422); // (2)*196 + (2)*14 + 2
        let cc = m.cell_centroid(m.idx(0, 0, 0));
        assert!((cc[0] - 0.05).abs() < 1e-12);
        assert!((cc[1] - 0.05).abs() < 1e-12);
        assert!((cc[2] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn idx_raw_addresses_ghosts_and_matches_interior() {
        let m = UniformMesh::from_config(&cfg()); // ng = 2
        assert_eq!(m.idx(3, 4, 5), m.idx_raw(3 + 2, 4 + 2, 5 + 2));
        // a raw index inside the ghost band is not a local cell.
        assert!(!m.is_local_cell(m.idx_raw(1, 2, 2)));
    }

    #[test]
    fn local_cell_predicate_counts_interior() {
        let m = UniformMesh::from_config(&cfg());
        assert!(m.is_local_cell(m.idx(0, 0, 0)));
        assert!(!m.is_local_cell(m.idx_raw(0, 0, 0))); // a corner ghost
        let local = (0..m.n_cells_total()).filter(|&c| m.is_local_cell(c)).count();
        assert_eq!(local, m.n_local_cells());
    }

    #[test]
    fn axis_neighbors_step_one_cell_each_direction() {
        let m = UniformMesh::from_config(&cfg()); // 10³, ng=2
        // Interior cell (3,4,5): each axis neighbour is exactly the adjacent
        // interior cell, matching the structured index step.
        let c = m.idx(3, 4, 5);
        assert_eq!(m.axis_neighbors(c, 0, true), &[m.idx(4, 4, 5)]);
        assert_eq!(m.axis_neighbors(c, 0, false), &[m.idx(2, 4, 5)]);
        assert_eq!(m.axis_neighbors(c, 1, true), &[m.idx(3, 5, 5)]);
        assert_eq!(m.axis_neighbors(c, 1, false), &[m.idx(3, 3, 5)]);
        assert_eq!(m.axis_neighbors(c, 2, true), &[m.idx(3, 4, 6)]);
        assert_eq!(m.axis_neighbors(c, 2, false), &[m.idx(3, 4, 4)]);
    }

    #[test]
    fn axis_neighbors_boundary_cell_returns_ghost_and_ghosts_return_empty() {
        let m = UniformMesh::from_config(&cfg()); // ng = 2
        // The low-x boundary interior cell's outward (-x) neighbour is the raw
        // ghost just outside the domain (index one step below in raw x), which a
        // BC fills — a single valid index, never empty.
        let edge = m.idx(0, 4, 5);
        let lo = m.axis_neighbors(edge, 0, false);
        assert_eq!(lo.len(), 1);
        assert!(!m.is_local_cell(lo[0]), "outward neighbour of a boundary cell is a ghost");
        assert_eq!(lo[0], m.idx_raw(1, 4 + 2, 5 + 2));
        // Non-local (ghost) cells carry no reconstruction stencil.
        assert!(m.axis_neighbors(m.idx_raw(0, 0, 0), 0, true).is_empty());
    }

    #[test]
    fn locate_brackets_a_point() {
        let m = UniformMesh::from_config(&cfg()); // 10³, ng=2, [0,1]³, dx=0.1
        // 0.1 sits halfway between raw cell 2 (center 0.05) and 3 (center 0.15).
        let (lo, t) = m.locate([0.1, 0.1, 0.1]).unwrap();
        assert_eq!(lo, [2, 2, 2]);
        assert!((0..3).all(|a| (t[a] - 0.5).abs() < 1e-12));
        // The 8 bracketing cells are addressable and include the interior cell.
        assert_eq!(m.idx_raw(lo[0], lo[1], lo[2]), m.idx(0, 0, 0));
        // Outside the domain → None.
        assert!(m.locate([5.0, 0.5, 0.5]).is_none());
    }

    #[test]
    fn uniform_cell_volume() {
        let m = UniformMesh::from_config(&cfg());
        let v = m.cell_volume(m.idx(3, 4, 5));
        assert!((v - 0.1 * 0.1 * 0.1).abs() < 1e-15);
    }

    #[test]
    fn serial_has_no_halo() {
        let m = UniformMesh::from_config(&cfg());
        assert!(m.halo_plan().is_serial());
    }

    #[test]
    fn decomposition_factors_balance_and_multiply() {
        assert_eq!(factor_decomposition(1, [10, 10, 10]).unwrap(), [1, 1, 1]);
        assert_eq!(factor_decomposition(8, [16, 16, 16]).unwrap(), [2, 2, 2]);
        // z is a single cell → all splitting goes to x and y.
        assert_eq!(factor_decomposition(4, [16, 16, 1]).unwrap(), [2, 2, 1]);
        assert_eq!(factor_decomposition(7, [14, 1, 1]).unwrap(), [7, 1, 1]);
        for &(size, g) in &[(6i32, [12usize, 12, 12]), (12, [24, 24, 24]), (5, [10, 5, 5])] {
            let d = factor_decomposition(size, g).unwrap();
            assert_eq!(d[0] * d[1] * d[2], size, "product must equal rank count");
            for axis in 0..3 {
                assert!(d[axis] as usize <= g[axis], "never finer than the cell count");
            }
        }
    }

    #[test]
    fn decomposition_rejects_over_subscribed_ranks_without_panicking() {
        let err = factor_decomposition(9, [2, 2, 2]).unwrap_err();
        assert_eq!(err, DecompositionError::TooManyRanks { size: 9, global: [2, 2, 2] });
        assert_eq!(
            err.to_string(),
            "cannot decompose 9 ranks over grid [2, 2, 2]: too many ranks for the cell count"
        );
    }

    #[test]
    fn rank_position_inverts_neighbor_ordering() {
        let decomp = [2, 2, 2];
        // rank = px*(ny*nz) + py*nz + pz = 1*4 + 0*2 + 1 = 5
        assert_eq!(rank_position(5, decomp), [1, 0, 1]);
        // every rank maps to a distinct, in-range position.
        let n = decomp[0] * decomp[1] * decomp[2];
        let mut seen = std::collections::HashSet::new();
        for r in 0..n {
            let p = rank_position(r, decomp);
            assert!((0..3).all(|a| p[a] >= 0 && p[a] < decomp[a]));
            assert!(seen.insert(p), "positions must be unique");
        }
    }

    #[test]
    fn decomposed_halo_links_match_interface_size() {
        // Split x into 2; rank 0 has one +x neighbor, so exactly one link.
        let m = UniformMesh::from_config_decomposed(&cfg(), [2, 1, 1], [0, 0, 0]);
        let plan = m.halo_plan();
        assert_eq!(plan.links.len(), 1);
        let link = &plan.links[0];
        // ng layers * nj * nk interior cells on the shared face.
        assert_eq!(link.send_cells.len(), 2 * 10 * 10);
        assert_eq!(link.send_cells.len(), link.recv_cells.len());
    }

    #[test]
    fn every_interior_cell_owns_faces() {
        let m = UniformMesh::from_config(&cfg());
        let mut count = 0usize;
        let mut boundary = 0usize;
        m.for_each_face(&mut |face| {
            count += 1;
            if face.patch.is_some() {
                boundary += 1;
            }
        });
        // 10^3 cells * 3 positive faces + 3*10^2 low-boundary faces.
        assert_eq!(count, 1000 * 3 + 3 * 100);
        // 6 sides * 100 faces are physical boundaries (serial: all sides physical).
        assert_eq!(boundary, 6 * 100);
    }
    // ── halo plan: topology and the ghost-width refusal ──

    /// The mirrored link of `off` on the neighbour at `pos + off`: the same two
    /// ranks, seen from the other side.
    fn mirrored(
        cfg: &UniformMeshConfig,
        decomp: [i32; 3],
        pos: [i32; 3],
        off: [i32; 3],
        topology: HaloTopology,
    ) -> (UniformMesh, UniformMesh) {
        let other = [pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]];
        (
            UniformMesh::try_from_config_decomposed_with(cfg, decomp, pos, topology).unwrap(),
            UniformMesh::try_from_config_decomposed_with(cfg, decomp, other, topology).unwrap(),
        )
    }

    #[test]
    fn face_only_is_the_default_and_builds_six_links_in_the_interior() {
        // Middle rank of a 3x3x3 process grid: a neighbour in every direction.
        let c = UniformMeshConfig { nx: 9, ny: 9, nz: 9, ..cfg() };
        let m = UniformMesh::from_config_decomposed(&c, [3, 3, 3], [1, 1, 1]);
        assert_eq!(m.halo_topology(), HaloTopology::FaceOnly);
        assert_eq!(m.halo_plan().links.len(), 6);
        assert!(!m.halo_plan().covers_diagonals());
    }

    #[test]
    fn full26_builds_twenty_six_links_and_the_first_six_are_the_face_only_plan() {
        let c = UniformMeshConfig { nx: 9, ny: 9, nz: 9, ..cfg() };
        let face = UniformMesh::from_config_decomposed(&c, [3, 3, 3], [1, 1, 1]);
        // A serial mesh records the topology even though it has no links.
        assert_eq!(
            UniformMesh::from_config_with(&c, HaloTopology::Full26).halo_topology(),
            HaloTopology::Full26
        );
        let full = UniformMesh::try_from_config_decomposed_with(
            &c,
            [3, 3, 3],
            [1, 1, 1],
            HaloTopology::Full26,
        )
        .unwrap();
        assert_eq!(full.halo_topology(), HaloTopology::Full26);
        assert_eq!(full.halo_plan().links.len(), 26);
        assert!(full.halo_plan().covers_diagonals());
        // Opting in must not disturb the face links: same ranks, same index
        // lists, same order as the face-only plan.
        for (a, b) in face.halo_plan().links.iter().zip(full.halo_plan().links.iter()) {
            assert_eq!(a.rank, b.rank);
            assert_eq!(a.send_cells, b.send_cells);
            assert_eq!(a.recv_cells, b.recv_cells);
        }
    }

    #[test]
    fn full26_link_blocks_have_the_right_shapes_and_cover_every_owned_ghost() {
        // 2x2x2 process grid over 8x8x8 with ng = 2: each rank owns 4^3 and has
        // 7 neighbours (3 faces, 3 edges, 1 corner).
        let c = UniformMeshConfig { nx: 8, ny: 8, nz: 8, ng: 2, ..cfg() };
        let m = UniformMesh::try_from_config_decomposed_with(
            &c,
            [2, 2, 2],
            [0, 0, 0],
            HaloTopology::Full26,
        )
        .unwrap();
        let plan = m.halo_plan();
        assert_eq!(plan.links.len(), 7);
        let mut sizes: Vec<usize> = plan.links.iter().map(|l| l.send_cells.len()).collect();
        sizes.sort_unstable();
        // face 2*4*4 = 32 (x3), edge 2*2*4 = 16 (x3), corner 2*2*2 = 8.
        assert_eq!(sizes, vec![8, 16, 16, 16, 32, 32, 32]);
        // Every recv index is a distinct ghost cell, and together the links cover
        // exactly the ghosts that have an owner in this process grid — the hi-side
        // octant of the ghost band, 6^3 - 4^3 cells of it.
        let mut recv: Vec<usize> = plan.links.iter().flat_map(|l| l.recv_cells.clone()).collect();
        let n_recv = recv.len();
        recv.sort_unstable();
        recv.dedup();
        assert_eq!(recv.len(), n_recv, "a ghost must be written by exactly one link");
        assert_eq!(n_recv, 6 * 6 * 6 - 4 * 4 * 4);
        assert!(recv.iter().all(|&c| !m.is_local_cell(c)), "links must only fill ghosts");
        // and every send index is an interior cell.
        for l in &plan.links {
            assert_eq!(l.send_cells.len(), l.recv_cells.len());
            assert!(l.send_cells.iter().all(|&c| m.is_local_cell(c)));
        }
    }

    #[test]
    fn mirrored_links_agree_cell_for_cell_in_every_direction() {
        // The producer contract: for each of the 26 directions, this rank's
        // send list must be the neighbour's recv list for the mirrored
        // direction, element for element. Checked by global index, which is the
        // only thing both ranks agree on.
        let c = UniformMeshConfig { nx: 11, ny: 7, nz: 9, ng: 2, ..cfg() };
        let decomp = [3, 3, 3];
        let pos = [1, 1, 1];
        for dx in -1i32..=1 {
            for dy in -1i32..=1 {
                for dz in -1i32..=1 {
                    let off = [dx, dy, dz];
                    if off == [0, 0, 0] {
                        continue;
                    }
                    let (me, nb) = mirrored(&c, decomp, pos, off, HaloTopology::Full26);
                    let my_rank = pos[0] * 9 + pos[1] * 3 + pos[2];
                    let nb_rank = (pos[0] + dx) * 9 + (pos[1] + dy) * 3 + (pos[2] + dz);
                    let mine = me
                        .halo_plan()
                        .links
                        .iter()
                        .find(|l| l.rank == nb_rank)
                        .expect("a link to the neighbour in this direction");
                    let theirs = nb
                        .halo_plan()
                        .links
                        .iter()
                        .find(|l| l.rank == my_rank)
                        .expect("the mirrored link back");
                    assert_eq!(mine.send_cells.len(), theirs.recv_cells.len(), "{off:?}");
                    // Compare by cell centroid: the same global cell, addressed as
                    // an interior cell here and as a ghost there.
                    for (k, (&sc, &rc)) in
                        mine.send_cells.iter().zip(theirs.recv_cells.iter()).enumerate()
                    {
                        let a = me.cell_centroid(sc);
                        let b = nb.cell_centroid(rc);
                        for ax in 0..3 {
                            assert!(
                                (a[ax] - b[ax]).abs() < 1e-12,
                                "direction {off:?} element {k} axis {ax}: {a:?} vs {b:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_ghost_band_wider_than_the_interior_is_refused_not_mis_packed() {
        // 9 cells over 4 ranks on z: extents 3, 2, 2, 2. At ng = 3 the three thin
        // ranks cannot pack 3 interior layers, and the old plan silently packed
        // send indices that landed in the opposite ghost band.
        let c = UniformMeshConfig { nx: 9, ny: 9, nz: 9, ng: 3, ..cfg() };
        assert!(
            UniformMesh::try_from_config_decomposed(&c, [1, 1, 4], [0, 0, 0]).is_ok(),
            "a rank that owns exactly ng cells is still legal"
        );
        for p in 1..4 {
            match UniformMesh::try_from_config_decomposed(&c, [1, 1, 4], [0, 0, p]) {
                Ok(_) => panic!("ng = 3 on a 2-cell rank must be refused"),
                Err(e) => assert_eq!(
                    e,
                    DecompositionError::HaloPlan(HaloPlanError::GhostBandWiderThanInterior {
                        axis: 2,
                        ng: 3,
                        extent: 2,
                        // rank = pz for this process grid; the lo-side neighbour
                        // is reported first.
                        neighbor: p - 1,
                    })
                ),
            }
        }
        // Serial: no neighbour on any axis, so no link can mis-pack and a ghost
        // band wider than the interior is accepted.
        let thin = UniformMeshConfig { nx: 2, ny: 2, nz: 2, ng: 3, ..cfg() };
        assert!(UniformMesh::try_from_config_decomposed(&thin, [1, 1, 1], [0, 0, 0]).is_ok());
        // And an axis that is thin but unsplit is fine even when another is split.
        let c2 = UniformMeshConfig { nx: 12, ny: 2, nz: 2, ng: 2, ..cfg() };
        assert!(UniformMesh::try_from_config_decomposed(&c2, [2, 1, 1], [0, 0, 0]).is_ok());
    }

    #[test]
    fn the_refusal_also_applies_to_the_diagonal_plan() {
        let c = UniformMeshConfig { nx: 9, ny: 9, nz: 9, ng: 3, ..cfg() };
        assert!(UniformMesh::try_from_config_decomposed_with(
            &c,
            [1, 1, 4],
            [0, 0, 1],
            HaloTopology::Full26
        )
        .is_err());
    }

    /// Global integer index of raw cell `cell` on a mesh whose interior starts at
    /// global `offset` — the only address two ranks agree on, and an *exact*
    /// comparison, unlike a centroid.
    fn global_ijk(m: &UniformMesh, offset: [usize; 3], cell: usize) -> [i64; 3] {
        let t = m.total_dims();
        let ng = m.n_ghost() as i64;
        let kr = (cell % t[2]) as i64;
        let jr = ((cell / t[2]) % t[1]) as i64;
        let ir = (cell / (t[1] * t[2])) as i64;
        [ir - ng + offset[0] as i64, jr - ng + offset[1] as i64, kr - ng + offset[2] as i64]
    }

    #[test]
    fn the_full26_direction_list_is_six_faces_twelve_edges_eight_corners_matched_in_pairs() {
        let offs = link_offsets(HaloTopology::Full26);
        assert_eq!(offs.len(), 26);
        let mut uniq = offs.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(uniq.len(), 26, "each direction must be emitted exactly once");
        let by_class = |n: usize| {
            offs.iter().filter(|o| o.iter().filter(|&&d| d != 0).count() == n).count()
        };
        assert_eq!(by_class(0), 0, "the zero direction is not a link");
        assert_eq!(by_class(1), 6, "six axis faces");
        assert_eq!(by_class(2), 12, "twelve edges");
        assert_eq!(by_class(3), 8, "eight corners");
        // The producer contract rests on every direction being matched by its
        // negation: that is what guarantees the neighbour builds the mirrored
        // block for the same pair of ranks.
        for o in &offs {
            assert!(offs.contains(&[-o[0], -o[1], -o[2]]), "{o:?} has no mirrored direction");
        }
        // The face-only list is the first six entries of the full one, in order.
        let face = link_offsets(HaloTopology::FaceOnly);
        assert_eq!(face.len(), 6);
        assert_eq!(&face[..], &offs[..6]);
    }

    #[test]
    fn full26_emits_one_link_per_direction_with_the_right_rank_and_block_volume() {
        // Interior rank of a 3x3x3 process grid, with a *different* local extent
        // on each axis, so a face block cannot be mistaken for an edge block by
        // coincidence of shape.
        let c = UniformMeshConfig { nx: 12, ny: 9, nz: 15, ng: 2, ..cfg() };
        let decomp = [3, 3, 3];
        let pos = [1, 1, 1];
        let m =
            UniformMesh::try_from_config_decomposed_with(&c, decomp, pos, HaloTopology::Full26)
                .unwrap();
        let n = m.dims();
        let ng = m.n_ghost();
        assert_eq!(n, [4, 3, 5], "the three axes must have distinct extents");
        let plan = m.halo_plan();
        assert_eq!(plan.links.len(), 26);
        // An interior rank has every direction, so link k is direction k.
        for (off, l) in link_offsets(HaloTopology::Full26).iter().zip(plan.links.iter()) {
            let expect_rank = (pos[0] + off[0]) * (decomp[1] * decomp[2])
                + (pos[1] + off[1]) * decomp[2]
                + (pos[2] + off[2]);
            assert_eq!(l.rank, expect_rank, "direction {off:?} links the wrong rank");
            // Block volume: ng layers on each non-zero axis, the whole interior
            // extent on each zero axis.
            let vol: usize = (0..3).map(|a| if off[a] == 0 { n[a] } else { ng }).product();
            assert_eq!(l.send_cells.len(), vol, "send volume for direction {off:?}");
            assert_eq!(l.recv_cells.len(), vol, "recv volume for direction {off:?}");
        }
        // Distinct ranks matter: `halo_exchange_forward_all` does one blocking
        // `sendrecv_f64` per link, so two links to the same rank would be two
        // unordered messages on the same pair.
        let mut ranks: Vec<i32> = plan.links.iter().map(|l| l.rank).collect();
        ranks.sort_unstable();
        ranks.dedup();
        assert_eq!(ranks.len(), 26, "26 links must go to 26 distinct ranks");
        assert!(!ranks.contains(&m_rank(pos, decomp)), "no rank links itself");
    }

    /// `rank = px*(npy*npz) + py*npz + pz`, the ordering `UniformMesh` uses.
    fn m_rank(pos: [i32; 3], decomp: [i32; 3]) -> i32 {
        pos[0] * (decomp[1] * decomp[2]) + pos[1] * decomp[2] + pos[2]
    }

    #[test]
    fn full26_links_partition_the_remotely_owned_ghost_region_at_every_process_position() {
        // All 27 positions of a 3x3x3 process grid: interior, face, edge and
        // corner ranks, over a grid divisible by nothing so extents differ.
        let c = UniformMeshConfig { nx: 11, ny: 8, nz: 10, ng: 2, ..cfg() };
        let decomp = [3, 3, 3];
        let global = [c.nx, c.ny, c.nz];
        // The expectation below assumes the ghost band reaches the *immediate*
        // neighbour and no further, which holds exactly when ng <= the thinnest
        // interior extent anywhere in the process grid. `UniformMesh` cannot
        // express a two-hop halo, so a config that needed one is not a case this
        // test is entitled to make claims about.
        for p in 0..3 {
            let (e, _) = extent_offset(global, decomp, [p, p, p]);
            assert!(e.iter().all(|&x| x >= c.ng), "ng must not outrun any extent: {e:?}");
        }
        for px in 0..3 {
            for py in 0..3 {
                for pz in 0..3 {
                    let pos = [px, py, pz];
                    let m = UniformMesh::try_from_config_decomposed_with(
                        &c,
                        decomp,
                        pos,
                        HaloTopology::Full26,
                    )
                    .unwrap();
                    let (extent, offset) = extent_offset(global, decomp, pos);
                    let ng = m.n_ghost();
                    let t = m.total_dims();
                    // Independent expectation, built from the global index and
                    // not from the plan: a ghost cell has a remote owner exactly
                    // when its global index is inside the global domain.
                    let mut expect: Vec<usize> = Vec::new();
                    for ir in 0..t[0] {
                        for jr in 0..t[1] {
                            for kr in 0..t[2] {
                                let raw = [ir, jr, kr];
                                let mut in_domain = true;
                                let mut local = true;
                                for a in 0..3 {
                                    let g = raw[a] as i64 - ng as i64 + offset[a] as i64;
                                    if g < 0 || g >= global[a] as i64 {
                                        in_domain = false;
                                    }
                                    if raw[a] < ng || raw[a] >= ng + extent[a] {
                                        local = false;
                                    }
                                }
                                if in_domain && !local {
                                    expect.push(m.idx_raw(ir, jr, kr));
                                }
                            }
                        }
                    }
                    expect.sort_unstable();
                    let plan = m.halo_plan();
                    let mut got: Vec<usize> =
                        plan.links.iter().flat_map(|l| l.recv_cells.clone()).collect();
                    let n_got = got.len();
                    got.sort_unstable();
                    let mut uniq = got.clone();
                    uniq.dedup();
                    assert_eq!(
                        uniq.len(),
                        n_got,
                        "pos {pos:?}: a ghost cell is written by more than one link, so a \
                         forward exchange double-writes it and a reverse exchange \
                         double-counts it"
                    );
                    assert_eq!(
                        got, expect,
                        "pos {pos:?}: the links must fill exactly the ghosts with a remote owner"
                    );
                    for l in &plan.links {
                        assert_eq!(l.send_cells.len(), l.recv_cells.len(), "pos {pos:?}");
                        assert!(
                            l.send_cells.iter().all(|&x| m.is_local_cell(x)),
                            "pos {pos:?}: a send index is not an interior cell"
                        );
                        assert!(
                            l.recv_cells.iter().all(|&x| !m.is_local_cell(x)),
                            "pos {pos:?}: a recv index is not a ghost cell"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mirrored_links_agree_on_the_global_cell_index_in_both_directions() {
        // Strengthens `mirrored_links_agree_cell_for_cell_in_every_direction`,
        // which compares centroids to 1e-12: here the comparison is on the
        // integer global index, so it is exact. That is what the positional f64
        // buffer in `halo_exchange_forward_all` actually requires — a
        // permuted-but-same-length ordering passes the size assert and delivers
        // wrong-neighbour values. The *reverse* pairing is checked too, since
        // `halo_exchange_reverse_all` swaps the send/recv roles.
        let c = UniformMeshConfig { nx: 11, ny: 7, nz: 9, ng: 2, ..cfg() };
        let decomp = [3, 3, 3];
        let pos = [1, 1, 1];
        let global = [c.nx, c.ny, c.nz];
        let (_, my_off) = extent_offset(global, decomp, pos);
        for off in link_offsets(HaloTopology::Full26) {
            let other = [pos[0] + off[0], pos[1] + off[1], pos[2] + off[2]];
            let (_, nb_off) = extent_offset(global, decomp, other);
            let (me, nb) = mirrored(&c, decomp, pos, off, HaloTopology::Full26);
            let mine = me
                .halo_plan()
                .links
                .iter()
                .find(|l| l.rank == m_rank(other, decomp))
                .expect("a link to the neighbour in this direction");
            let theirs = nb
                .halo_plan()
                .links
                .iter()
                .find(|l| l.rank == m_rank(pos, decomp))
                .expect("the mirrored link back");
            assert_eq!(mine.send_cells.len(), theirs.recv_cells.len(), "{off:?}");
            assert_eq!(mine.recv_cells.len(), theirs.send_cells.len(), "{off:?}");
            for (k, (&sc, &rc)) in mine.send_cells.iter().zip(theirs.recv_cells.iter()).enumerate()
            {
                assert_eq!(
                    global_ijk(&me, my_off, sc),
                    global_ijk(&nb, nb_off, rc),
                    "forward direction {off:?}, element {k}"
                );
            }
            for (k, (&rc, &sc)) in mine.recv_cells.iter().zip(theirs.send_cells.iter()).enumerate()
            {
                assert_eq!(
                    global_ijk(&me, my_off, rc),
                    global_ijk(&nb, nb_off, sc),
                    "reverse direction {off:?}, element {k}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "halo plan refused")]
    fn the_infallible_entry_point_panics_rather_than_corrupting() {
        let c = UniformMeshConfig { nx: 9, ny: 9, nz: 9, ng: 3, ..cfg() };
        let _ = UniformMesh::from_config_decomposed(&c, [1, 1, 4], [0, 0, 1]);
    }

    // ── stretched-mesh ghost geometry ──

    /// Which process-grid position along one axis owns global cell `g` — the
    /// inverse of the pencil split in `try_from_config_decomposed_with`.
    fn owner_pos_on_axis(global_n: usize, nproc: usize, g: usize) -> i32 {
        let base = global_n / nproc;
        let remainder = global_n % nproc;
        let split = remainder * (base + 1);
        if g < split {
            (g / (base + 1)) as i32
        } else {
            (remainder + (g - split) / base) as i32
        }
    }

    #[test]
    fn a_stretched_ghost_centroid_is_bitwise_what_its_owner_computes() {
        // The partition-invariance contract on a *stretched* grid. y is 20 cells
        // over [0,1] stretched by 1.12 (nominal cell 0.05) and z is 8 cells
        // stretched by 0.88, so both stretchable axes are exercised, in both
        // directions. Every ghost cell that lies inside the global domain has an
        // owner on some rank; its own `cell_centroid` and `cell_volume` must be
        // bitwise what that owner computes, because the two must be slices of the
        // same global edge array and not an extrapolation off a local spacing.
        //
        // Before the edges were sliced, this failed by up to 4.04e-02 in y — about
        // 0.8 of a nominal cell, and growing with `ng`.
        const NX: usize = 8;
        const NY: usize = 20;
        const NZ: usize = 8;
        let c = UniformMeshConfig {
            nx: NX,
            ny: NY,
            nz: NZ,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0; 3],
            y_edges: Some(UniformMeshConfig::geometric_edges(NY, 0.0, 1.0, 1.12)),
            z_edges: Some(UniformMeshConfig::geometric_edges(NZ, 0.0, 1.0, 0.88)),
            ..Default::default()
        };
        let global_n = [NX, NY, NZ];

        // Decompositions that put a cut inside the stretched axes, including ones
        // with a remainder so ranks get different extents.
        for &decomp in &[[1i32, 4, 1], [1, 5, 2], [2, 2, 4], [1, 3, 3]] {
            let nranks = (decomp[0] * decomp[1] * decomp[2]) as usize;
            let meshes: Vec<UniformMesh> = (0..nranks)
                .map(|r| {
                    UniformMesh::try_from_config_decomposed_with(
                        &c,
                        decomp,
                        rank_position(r as i32, decomp),
                        HaloTopology::Full26,
                    )
                    .expect("every rank in these grids can carry the plan")
                })
                .collect();
            let rank_of = |p: [i32; 3]| -> usize {
                (p[0] * (decomp[1] * decomp[2]) + p[1] * decomp[2] + p[2]) as usize
            };

            let mut checked = 0usize;
            let mut ghosts = 0usize;
            let mut max_dev = 0.0f64;
            for m in &meshes {
                for ir in 0..m.ni_total {
                    for jr in 0..m.nj_total {
                        for kr in 0..m.nk_total {
                            let raw = [ir, jr, kr];
                            let mut g = [0isize; 3];
                            let mut inside = true;
                            for a in 0..3 {
                                g[a] = m.offset[a] as isize + raw[a] as isize - m.ng as isize;
                                if g[a] < 0 || g[a] >= global_n[a] as isize {
                                    inside = false;
                                }
                            }
                            // A cell outside the global domain has no owner to
                            // agree with: that band is extrapolated by design.
                            if !inside {
                                continue;
                            }
                            let gi = [g[0] as usize, g[1] as usize, g[2] as usize];
                            let opos = [
                                owner_pos_on_axis(NX, decomp[0] as usize, gi[0]),
                                owner_pos_on_axis(NY, decomp[1] as usize, gi[1]),
                                owner_pos_on_axis(NZ, decomp[2] as usize, gi[2]),
                            ];
                            let owner = &meshes[rank_of(opos)];
                            let oc = owner.raw_idx(
                                gi[0] - owner.offset[0] + owner.ng,
                                gi[1] - owner.offset[1] + owner.ng,
                                gi[2] - owner.offset[2] + owner.ng,
                            );
                            assert!(
                                owner.is_local_cell(oc),
                                "owner lookup for global {gi:?} did not land on an interior cell"
                            );
                            let c_here = m.cell_centroid(m.raw_idx(ir, jr, kr));
                            let c_owner = owner.cell_centroid(oc);
                            for a in 0..3 {
                                max_dev = max_dev.max((c_here[a] - c_owner[a]).abs());
                            }
                            checked += 1;
                            if !m.is_local_cell(m.raw_idx(ir, jr, kr)) {
                                ghosts += 1;
                                assert_eq!(
                                    c_here, c_owner,
                                    "decomp {decomp:?}: ghost centroid for global cell {gi:?} \
                                     is not bitwise its owner's (max deviation so far {max_dev:e})"
                                );
                                assert_eq!(
                                    m.cell_volume(m.raw_idx(ir, jr, kr)),
                                    owner.cell_volume(oc),
                                    "decomp {decomp:?}: ghost volume for global cell {gi:?} \
                                     is not bitwise its owner's"
                                );
                            }
                        }
                    }
                }
            }
            assert_eq!(
                max_dev, 0.0,
                "decomp {decomp:?}: stretched geometry is not partition-invariant \
                 (max centroid deviation {max_dev:e} over {checked} cells)"
            );
            assert!(
                ghosts > 0,
                "decomp {decomp:?} produced no owned ghosts, so it checks nothing"
            );
        }
    }

    #[test]
    fn the_out_of_domain_ghost_band_extrapolates_from_the_global_end_spacing() {
        // The one band that cannot be sliced. It must still be (a) monotone and
        // (b) built from the *global* first/last spacing, so the rank holding the
        // physical boundary is the only one that ever extrapolates and the numbers
        // it gets do not depend on how wide its own slab happens to be.
        const NY: usize = 20;
        let edges = UniformMeshConfig::geometric_edges(NY, 0.0, 1.0, 1.12);
        let c = UniformMeshConfig {
            nx: 8,
            ny: NY,
            nz: 4,
            ng: 3,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0; 3],
            y_edges: Some(edges.clone()),
            ..Default::default()
        };
        let d_first = edges[1] - edges[0];
        let d_last = edges[NY] - edges[NY - 1];
        for &decomp in &[[1i32, 1, 1], [1, 4, 1], [1, 5, 1]] {
            let lo_rank =
                UniformMesh::try_from_config_decomposed(&c, decomp, [0, 0, 0]).unwrap();
            let hi_rank =
                UniformMesh::try_from_config_decomposed(&c, decomp, [0, decomp[1] - 1, 0])
                    .unwrap();
            for k in 0..c.ng {
                // Low side: global edge index -(ng-k) .. -(ng-k)+1.
                let g = -((c.ng - k) as f64);
                let want = 0.5 * ((edges[0] + g * d_first) + (edges[0] + (g + 1.0) * d_first));
                let got = lo_rank.cell_centroid(lo_rank.raw_idx(lo_rank.ng, k, lo_rank.ng))[1];
                assert_eq!(got, want, "low ghost {k} under decomp {decomp:?}");
                // High side.
                let g = (k + 1) as f64;
                let want =
                    0.5 * ((edges[NY] + (g - 1.0) * d_last) + (edges[NY] + g * d_last));
                let jr = hi_rank.nj_total - c.ng + k;
                let got = hi_rank.cell_centroid(hi_rank.raw_idx(hi_rank.ng, jr, hi_rank.ng))[1];
                assert_eq!(got, want, "high ghost {k} under decomp {decomp:?}");
            }
            // Monotone through the whole band, ghosts included.
            for m in [&lo_rank, &hi_rank] {
                for jr in 1..m.nj_total {
                    assert!(
                        m.y_arr[jr] > m.y_arr[jr - 1],
                        "y centres must increase monotonically through the ghost band"
                    );
                    assert!(m.dy_arr[jr] > 0.0, "every spacing must be positive");
                }
            }
        }
    }

    #[test]
    fn a_uniform_ghost_band_is_exact_and_a_serial_mesh_is_bit_for_bit_unchanged() {
        // What slicing costs on the *uniform* grids every existing result uses.
        //
        // Two claims, both bitwise:
        //  1. A serial mesh is untouched. With one rank the local block is the
        //     whole global array, so the old local end spacing *is* the global one
        //     and the extrapolation outside the domain is the same arithmetic.
        //  2. On a decomposed uniform grid the sliced band is exactly the global
        //     edge array, where the old rule was off by ~1 ulp of the domain
        //     (`examples/bench_halo_partition` recorded 2.220e-16) because
        //     `e[o] - k·(e[o+1] - e[o])` is not bitwise `e[o-k]` when the spacing
        //     is not a binary fraction. So the uniform band gets *more* exact, not
        //     different-but-equally-good.
        let c = UniformMeshConfig { nx: 12, ny: 12, nz: 12, ng: 2, ..cfg() };
        let n = 12usize;
        // Exactly how `build_global_edges` generates a uniform axis.
        let global: Vec<f64> = (0..=n)
            .map(|i| c.bounds_lo[1] + (i as f64) * (c.bounds_hi[1] - c.bounds_lo[1]) / n as f64)
            .collect();
        let d_first = global[1] - global[0];
        let d_last = global[n] - global[n - 1];

        let serial = UniformMesh::from_config(&c);
        for jr in 0..serial.nj_total {
            let g = jr as i64 - serial.ng as i64;
            let edge = |g: i64| -> f64 {
                if g < 0 {
                    global[0] + (g as f64) * d_first
                } else if g > n as i64 {
                    global[n] + ((g - n as i64) as f64) * d_last
                } else {
                    global[g as usize]
                }
            };
            // The old rule, with one rank, reduces to exactly this.
            assert_eq!(
                serial.cell_centroid(serial.raw_idx(serial.ng, jr, serial.ng))[1],
                0.5 * (edge(g) + edge(g + 1)),
                "a serial mesh must be bit-for-bit unchanged at raw j = {jr}"
            );
        }

        let mut old_dev = 0.0f64;
        let mut new_dev = 0.0f64;
        for &decomp in &[[1i32, 3, 1], [1, 4, 1], [1, 5, 1]] {
            for p in 0..decomp[1] {
                let m = UniformMesh::try_from_config_decomposed(&c, decomp, [0, p, 0]).unwrap();
                let (o, local_n, ng) = (m.offset[1], m.nj, m.ng);
                let d_left = global[o + 1] - global[o];
                let d_right = global[o + local_n] - global[o + local_n - 1];
                let old_edge = |j: usize| -> f64 {
                    if j < ng {
                        global[o] - ((ng - j) as f64) * d_left
                    } else if j <= ng + local_n {
                        global[o + (j - ng)]
                    } else {
                        global[o + local_n] + ((j - ng - local_n) as f64) * d_right
                    }
                };
                for jr in 0..m.nj_total {
                    let g = o as isize + jr as isize - ng as isize;
                    if g < 0 || g >= n as isize {
                        continue; // no owner, extrapolated by design
                    }
                    let want = 0.5 * (global[g as usize] + global[g as usize + 1]);
                    new_dev = new_dev
                        .max((m.cell_centroid(m.raw_idx(ng, jr, ng))[1] - want).abs());
                    old_dev =
                        old_dev.max((0.5 * (old_edge(jr) + old_edge(jr + 1)) - want).abs());
                }
            }
        }
        assert_eq!(
            new_dev, 0.0,
            "a sliced uniform band must reproduce the global edges exactly"
        );
        assert!(
            old_dev > 0.0 && old_dev < 1.0e-15,
            "the old uniform band was expected to be last-bit wrong, not exact and \
             not materially wrong; got {old_dev:e}"
        );
    }

    #[test]
    fn the_extrapolated_ghost_band_is_what_slicing_replaced() {
        // The recorded defect, measured in place so the before/after numbers stay
        // reproducible without an MPI run. Grid, bounds and stretch are
        // `examples/bench_halo_partition`'s stretched case — 26x15x9 over
        // [1.3, 0.75, 0.45] with y on geometric edges of ratio 1.12, so the
        // nominal y cell is 0.75/15 = 0.05 — at ng = 3, the widest band that
        // bench's rank ladder can carry.
        //
        // OLD rule (extrapolate off the *local* end spacing, what this file did):
        //     e_ghost[j] = e_int[0] - (ng - j)·(e_int[1] - e_int[0])     j < ng
        //     e_ghost[j] = e_int[m] + (j - ng - m)·(e_int[m] - e_int[m-1])  j > ng+m
        // NEW rule (slice the global edge array, what it does now).
        //
        // The old rule's deviation is reported in the assert message; the new
        // rule's must be exactly zero.
        const NY: usize = 15;
        let edges = UniformMeshConfig::geometric_edges(NY, 0.0, 0.75, 1.12);
        let c = UniformMeshConfig {
            nx: 26,
            ny: NY,
            nz: 9,
            ng: 3,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.3, 0.75, 0.45],
            y_edges: Some(edges.clone()),
            ..Default::default()
        };
        let ng = c.ng;

        let mut old_dev = 0.0f64;
        let mut new_dev = 0.0f64;
        // The y-splitting shapes of the bench ladder: auto 2/3/4/6/8 all split y,
        // plus its forced y-pencil, yz and cube entries.
        for &decomp in &[
            [1i32, 2, 1],
            [1, 3, 1],
            [1, 4, 1],
            [1, 3, 2],
            [2, 2, 2],
            [1, 5, 1],
        ] {
            for p in 0..decomp[1] {
                let m = UniformMesh::try_from_config_decomposed(&c, decomp, [0, p, 0]).unwrap();
                let (o, local_n) = (m.offset[1], m.nj);
                // Reconstruct the old rule's full edge array for this rank.
                let n_edge = local_n + 2 * ng + 1;
                let d_left = edges[o + 1] - edges[o];
                let d_right = edges[o + local_n] - edges[o + local_n - 1];
                let old_edge = |j: usize| -> f64 {
                    if j < ng {
                        edges[o] - ((ng - j) as f64) * d_left
                    } else if j <= ng + local_n {
                        edges[o + (j - ng)]
                    } else {
                        edges[o + local_n] + ((j - ng - local_n) as f64) * d_right
                    }
                };
                for j in 0..n_edge - 1 {
                    // Only cells that lie inside the global domain have an owner
                    // to be wrong about, and only ghosts are at issue.
                    if (ng..ng + local_n).contains(&j) {
                        continue;
                    }
                    let g = o as isize + j as isize - ng as isize;
                    if g < 0 || g >= NY as isize {
                        continue;
                    }
                    let g = g as usize;
                    let want = 0.5 * (edges[g] + edges[g + 1]);
                    old_dev = old_dev.max((0.5 * (old_edge(j) + old_edge(j + 1)) - want).abs());
                    let got = m.cell_centroid(m.raw_idx(m.ng, j, m.ng))[1];
                    new_dev = new_dev.max((got - want).abs());
                }
            }
        }
        println!(
            "GHOST_GEOM extrapolated_max_dev={old_dev:e} sliced_max_dev={new_dev:e} \
             (nominal y cell 0.05, so {:.2} of a cell)",
            old_dev / 0.05
        );
        assert!(
            old_dev > 1.0e-2,
            "the old extrapolation rule should be visibly wrong here; got {old_dev:e}"
        );
        assert_eq!(
            new_dev, 0.0,
            "sliced ghost edges must reproduce the global array exactly \
             (old rule's max deviation on this grid: {old_dev:e}, \
              i.e. {:.2} of the nominal 0.05 y cell)",
            old_dev / 0.05
        );
    }

    /// The periodic half of the same defect, measured in place.
    ///
    /// A wrapped ghost is the *image* of its owner one period away, so on a graded
    /// axis its width must be **bitwise** the owner's width, not a linear
    /// continuation off the opposite end's spacing. The old rule continued off
    /// `d_first` on the low side and `d_last` on the high side; on a 1.12-stretched
    /// 20-cell axis those differ by a factor of 1.12^19 = 8.6, so a wrapped ghost's
    /// `cell_volume` was wrong by about that much and its centre by about half the
    /// last cell. Differential: the old rule is reimplemented here so the before
    /// column is reproducible from `cargo test` alone.
    #[test]
    fn a_wrapped_ghost_on_a_graded_axis_is_the_image_of_its_owner_not_an_extrapolation() {
        const NY: usize = 20;
        const RATIO: f64 = 1.12;
        // A deliberately non-zero lower bound: with `lo = 0` several of the
        // floating-point identities below hold for a trivial reason.
        let (y_lo, y_hi) = (0.3, 1.3);
        let edges = UniformMeshConfig::geometric_edges(NY, y_lo, y_hi, RATIO);
        let c = UniformMeshConfig {
            nx: 8,
            ny: NY,
            nz: 4,
            ng: 3,
            bounds_lo: [0.0, y_lo, 0.0],
            bounds_hi: [1.0, y_hi, 1.0],
            // This test grades y only; x and z take the default (ungraded),
            // so every number it asserts is unchanged.
            y_edges: Some(edges.clone()),
            ..Default::default()
        };
        let period = edges[NY] - edges[0];
        let d_first = edges[1] - edges[0];
        let d_last = edges[NY] - edges[NY - 1];
        // The image law: an edge index inside the global array is *that* edge, and
        // one outside is its residue displaced by whole periods. The in-range case
        // comes first for the same reason the builder puts it first — `e[n]` is
        // pinned exactly to `hi`, while `e[0] + period` need not be.
        let image_edge = |g: i64| -> f64 {
            let n = NY as i64;
            if (0..=n).contains(&g) {
                edges[g as usize]
            } else {
                edges[g.rem_euclid(n) as usize] + (g.div_euclid(n) as f64) * period
            }
        };
        let old_edge = |g: i64| -> f64 {
            if g < 0 {
                edges[0] + (g as f64) * d_first
            } else if g > NY as i64 {
                edges[NY] + ((g - NY as i64) as f64) * d_last
            } else {
                edges[g as usize]
            }
        };

        let mut old_centre_dev = 0.0f64;
        let mut old_width_ratio_max = 1.0f64;
        let mut n_wrapped = 0usize;
        for &decomp in &[[1i32, 1, 1], [1, 2, 1], [1, 4, 1], [1, 5, 1]] {
            for pp in 0..decomp[1] {
                let m = UniformMesh::try_from_config_decomposed_periodic(
                    &c,
                    decomp,
                    [0, pp, 0],
                    HaloTopology::FaceOnly,
                    HaloPeriodicity::only(1),
                )
                .unwrap();
                for jr in 0..m.nj_total {
                    let g = m.offset[1] as i64 + jr as i64 - m.ng as i64;
                    if (0..NY as i64).contains(&g) {
                        continue; // owned or in-domain ghost: the sliced case, already gated
                    }
                    n_wrapped += 1;
                    // Width is the owner's own width to round-off. Not bitwise:
                    // the two edges are each displaced by `period` before being
                    // differenced, and `(a+P) - (b+P)` is not `a - b` in IEEE-754.
                    // Round-off here, against a factor-8.6 error before the fix.
                    let owner = g.rem_euclid(NY as i64) as usize;
                    let owner_w = edges[owner + 1] - edges[owner];
                    assert!(
                        (m.dy_arr[jr] - owner_w).abs() <= 8.0 * f64::EPSILON * period,
                        "wrapped ghost raw j={jr} (global {g}) must have its owner's width \
                         to round-off: got {} want {owner_w:e}, under decomp {decomp:?} pos {pp}",
                        m.dy_arr[jr]
                    );
                    // Centre is bitwise the analytic image.
                    let want = 0.5 * (image_edge(g) + image_edge(g + 1));
                    assert_eq!(
                        m.y_arr[jr], want,
                        "wrapped ghost raw j={jr} (global {g}) must sit on the periodic image, \
                         under decomp {decomp:?} pos {pp}"
                    );
                    // And what the old rule gave instead.
                    let old_centre = 0.5 * (old_edge(g) + old_edge(g + 1));
                    let old_width = old_edge(g + 1) - old_edge(g);
                    old_centre_dev = old_centre_dev.max((old_centre - want).abs());
                    let r = old_width / m.dy_arr[jr];
                    old_width_ratio_max = old_width_ratio_max.max(r.max(1.0 / r));
                }
                // Monotone through the whole band, ghosts included.
                for jr in 1..m.nj_total {
                    assert!(m.y_arr[jr] > m.y_arr[jr - 1], "wrapped y centres must increase");
                    assert!(m.dy_arr[jr] > 0.0, "every wrapped spacing must be positive");
                }
            }
        }
        assert!(n_wrapped > 0, "no wrapped ghost was examined; the test proves nothing");
        println!(
            "WRAP_GEOM wrapped_ghosts={n_wrapped} \
             extrapolated_centre_max_dev={old_centre_dev:e} \
             extrapolated_width_worst_ratio={old_width_ratio_max:e} image_dev=0e0"
        );
        assert!(
            old_centre_dev > 1.0e-2,
            "the old extrapolation should be visibly wrong on a wrapped graded axis; \
             got {old_centre_dev:e}"
        );
        assert!(
            old_width_ratio_max > 4.0,
            "the old rule's wrapped-ghost width should be wrong by a large factor; \
             got {old_width_ratio_max:e}"
        );
    }

    /// A *uniform* periodic axis changes only in the last bits. This pins "not
    /// materially different" so the fix cannot be mistaken for a behaviour change
    /// on the uniform grids every existing periodic result uses, and it pins the
    /// width to the owner's to round-off there too.
    #[test]
    fn a_wrapped_ghost_on_a_uniform_axis_keeps_its_owners_width_to_round_off() {
        let c = UniformMeshConfig { nx: 6, ny: 13, nz: 4, ng: 2, ..cfg() };
        let n = c.ny;
        let edges: Vec<f64> = (0..=n)
            .map(|i| c.bounds_lo[1] + (i as f64) * (c.bounds_hi[1] - c.bounds_lo[1]) / n as f64)
            .collect();
        let d_first = edges[1] - edges[0];
        let d_last = edges[n] - edges[n - 1];
        // The pre-fix rule, in full: a linear continuation off the *near* end's
        // spacing on each side, with no wrap.
        let old_edge = |g: i64| -> f64 {
            if g < 0 {
                edges[0] + (g as f64) * d_first
            } else if g > n as i64 {
                edges[n] + ((g - n as i64) as f64) * d_last
            } else {
                edges[g as usize]
            }
        };
        let mut old_dev = 0.0f64;
        let mut seen = 0usize;
        for &decomp in &[[1i32, 1, 1], [1, 3, 1], [1, 4, 1]] {
            for pp in 0..decomp[1] {
                let m = UniformMesh::try_from_config_decomposed_periodic(
                    &c,
                    decomp,
                    [0, pp, 0],
                    HaloTopology::FaceOnly,
                    HaloPeriodicity::only(1),
                )
                .unwrap();
                for jr in 0..m.nj_total {
                    let g = m.offset[1] as i64 + jr as i64 - m.ng as i64;
                    if (0..n as i64).contains(&g) {
                        continue;
                    }
                    seen += 1;
                    let owner = g.rem_euclid(n as i64) as usize;
                    let owner_w = edges[owner + 1] - edges[owner];
                    assert!(
                        (m.dy_arr[jr] - owner_w).abs()
                            <= 8.0 * f64::EPSILON * (edges[n] - edges[0]),
                        "a wrapped ghost on a uniform axis must also carry its owner's \
                         width to round-off (raw j={jr}, decomp {decomp:?}, pos {pp}): \
                         got {} want {owner_w:e}",
                        m.dy_arr[jr]
                    );
                    let old_centre = 0.5 * (old_edge(g) + old_edge(g + 1));
                    old_dev = old_dev.max((old_centre - m.y_arr[jr]).abs());
                }
            }
        }
        assert!(seen > 0, "no wrapped ghost was examined");
        println!("WRAP_GEOM_UNIFORM wrapped_ghosts={seen} old_vs_new_max_dev={old_dev:e}");
        assert!(
            old_dev < 1.0e-15,
            "on a uniform axis the two rules must agree to round-off, not differ \
             materially; got {old_dev:e}"
        );
    }

    /// The non-periodic out-of-domain band is a *choice*, and it is unchanged.
    /// Gating it here is what keeps the periodic fix from quietly moving the
    /// boundary-condition ghost geometry every existing result depends on.
    #[test]
    fn the_non_periodic_out_of_domain_band_is_untouched_by_the_wrap_fix() {
        const NY: usize = 20;
        let edges = UniformMeshConfig::geometric_edges(NY, 0.0, 1.0, 1.12);
        let c = UniformMeshConfig {
            nx: 8,
            ny: NY,
            nz: 4,
            ng: 3,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0; 3],
            // Grades y only; x and z take the default (ungraded).
            y_edges: Some(edges.clone()),
            ..Default::default()
        };
        let d_first = edges[1] - edges[0];
        let d_last = edges[NY] - edges[NY - 1];
        let lin = |g: i64| -> f64 {
            if g < 0 {
                edges[0] + (g as f64) * d_first
            } else if g > NY as i64 {
                edges[NY] + ((g - NY as i64) as f64) * d_last
            } else {
                edges[g as usize]
            }
        };
        // Periodic on z only: the y axis must behave exactly as it did before.
        for periodicity in [HaloPeriodicity::NONE, HaloPeriodicity::only(2)] {
            for &decomp in &[[1i32, 1, 1], [1, 4, 1]] {
                for pp in 0..decomp[1] {
                    let m = UniformMesh::try_from_config_decomposed_periodic(
                        &c,
                        decomp,
                        [0, pp, 0],
                        HaloTopology::FaceOnly,
                        periodicity,
                    )
                    .unwrap();
                    for jr in 0..m.nj_total {
                        let g = m.offset[1] as i64 + jr as i64 - m.ng as i64;
                        assert_eq!(
                            m.y_arr[jr],
                            0.5 * (lin(g) + lin(g + 1)),
                            "the non-periodic y band must be bit-for-bit unchanged \
                             (raw j={jr}, decomp {decomp:?}, pos {pp})"
                        );
                    }
                }
            }
        }
    }

    // ───────────────── x grading (added 2026-12-05) ─────────────────
    //
    // x was uniform-only; a wall-normal-in-x problem could not be expressed and
    // a bug confined to the x index arithmetic in the geometry or the ghost band
    // was invisible. These are the y/z tests transposed onto x, plus the one
    // check that matters most for the change: *nothing moved* when x is not
    // graded.

    #[test]
    fn a_non_graded_x_axis_is_bitwise_what_it_was_before_x_edges_existed() {
        // The historical closed form, copied from the pre-change source:
        //     origin[0] + (offset[0] + (ir - ng)) as f64 * dx + 0.5 * dx
        // and   cell_volume = dx * dy_arr[jr] * dz_arr[kr]
        // Every result FIELD and dev_field_efvm have recorded is pinned to these
        // exact expressions, so the test is `==`, not a tolerance.
        for &(nx, ny, nz, ng) in &[(10usize, 10usize, 10usize, 2usize), (11, 7, 9, 3), (26, 15, 9, 1)]
        {
            let c = UniformMeshConfig {
                nx,
                ny,
                nz,
                ng,
                bounds_lo: [0.0, 0.0, 0.0],
                bounds_hi: [1.3, 0.75, 0.45],
                y_edges: Some(UniformMeshConfig::geometric_edges(ny, 0.0, 0.75, 1.12)),
                ..Default::default()
            };
            for &decomp in &[[1i32, 1, 1], [2, 1, 1], [4, 1, 1], [2, 2, 1]] {
                if decomp[0] as usize > nx || decomp[1] as usize > ny {
                    continue;
                }
                for px in 0..decomp[0] {
                    for py in 0..decomp[1] {
                        let pos = [px, py, 0];
                        let Ok(m) = UniformMesh::try_from_config_decomposed(&c, decomp, pos) else {
                            continue;
                        };
                        let dx = (c.bounds_hi[0] - c.bounds_lo[0]) / nx as f64;
                        let (_, off) = extent_offset([nx, ny, nz], decomp, pos);
                        let [it, jt, kt] = m.total_dims();
                        for ir in 0..it {
                            let i_int = ir as i64 - ng as i64;
                            let want_x =
                                c.bounds_lo[0] + (off[0] as i64 + i_int) as f64 * dx + 0.5 * dx;
                            for (jr, kr) in [(0usize, 0usize), (jt / 2, kt / 2), (jt - 1, kt - 1)] {
                                let cell = m.idx_raw(ir, jr, kr);
                                assert_eq!(
                                    m.cell_centroid(cell)[0], want_x,
                                    "x centroid moved at ir={ir} on {decomp:?}/{pos:?}"
                                );
                                assert_eq!(
                                    m.cell_volume(cell),
                                    dx * m.dy_arr[jr] * m.dz_arr[kr],
                                    "cell volume moved at ({ir},{jr},{kr}) on {decomp:?}/{pos:?}"
                                );
                            }
                        }
                        for i in 0..m.dims()[0] {
                            assert_eq!(m.spacing(0, i), dx, "spacing(0, {i}) moved");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_graded_x_axis_reproduces_the_closed_form_grading_law() {
        // Geometric grading: widths w_i = w_0 · r^i, normalised to the extent, so
        // w_i / w_{i-1} = r exactly for every interior pair, and Σ w_i = hi - lo.
        const NX: usize = 24;
        const R: f64 = 1.15;
        let c = UniformMeshConfig { nx: NX, bounds_hi: [0.05, 1.0, 1.0], ..cfg() }
            .geometric_x_edges(R);
        let m = UniformMesh::from_config(&c);
        let mut total = 0.0;
        for i in 0..NX {
            total += m.spacing(0, i);
        }
        assert!((total - 0.05).abs() < 1e-15, "x widths sum to {total}, not 0.05");
        for i in 1..NX - 1 {
            let r = m.spacing(0, i) / m.spacing(0, i - 1);
            assert!((r - R).abs() < 1e-12, "width ratio at i={i} is {r}, not {R}");
        }
        // The first width is the closed form w_0 = L·(r - 1)/(r^n - 1).
        let w0 = 0.05 * (R - 1.0) / (R.powi(NX as i32) - 1.0);
        assert!((m.spacing(0, 0) - w0).abs() < 1e-16, "{} vs {w0}", m.spacing(0, 0));
    }

    #[test]
    fn a_graded_x_cells_volume_and_centroid_come_from_the_edge_array() {
        const NX: usize = 16;
        let c = UniformMeshConfig {
            nx: NX,
            ny: 5,
            nz: 3,
            bounds_hi: [0.02, 0.4, 0.3],
            ..cfg()
        }
        .geometric_x_edges(1.2)
        .geometric_y_edges(1.1);
        let e = c.axis_edges(0);
        let m = UniformMesh::from_config(&c);
        // Per-cell volume equals the product of the three edge-array widths, and
        // the centroid is the edge midpoint.
        for i in 0..NX {
            for j in 0..5 {
                for k in 0..3 {
                    let cell = m.idx(i, j, k);
                    let want_v = (e[i + 1] - e[i]) * m.spacing(1, j) * m.spacing(2, k);
                    assert!(
                        (m.cell_volume(cell) - want_v).abs() <= 1e-18 + 1e-14 * want_v.abs(),
                        "volume at ({i},{j},{k})"
                    );
                    assert!(
                        (m.cell_centroid(cell)[0] - 0.5 * (e[i] + e[i + 1])).abs() < 1e-17,
                        "x centroid at i={i}"
                    );
                }
            }
        }
        // Σ V over the interior is the box volume.
        let mut sum = 0.0;
        for i in 0..NX {
            for j in 0..5 {
                for k in 0..3 {
                    sum += m.cell_volume(m.idx(i, j, k));
                }
            }
        }
        let want = 0.02 * 0.4 * 0.3;
        assert!((sum / want - 1.0).abs() < 1e-14, "Σ V = {sum}, box = {want}");
    }

    #[test]
    fn a_graded_x_mesh_closes_the_two_face_identities_cell_by_cell() {
        // Face-area closure, the thing `cell_volume` alone cannot catch. A cell's
        // six faces must satisfy two identities exactly, and both of them mix the
        // x *area* with the x *centroid* — so a graded-x bug in either one (wrong
        // `dx_arr[ir]` in the area, wrong `x_arr[ir]` in the face centroid) breaks
        // them while leaving every volume right:
        //
        //   (1) Σ_faces n_a = 0            (the area vectors of a closed cell sum
        //                                   to zero: ∮ n dA = 0)
        //   (2) Σ_faces x_a · n_a = V      (the divergence theorem applied to the
        //                                   field f = x_a e_a, whose divergence is
        //                                   1, so ∮ x_a n_a dA = ∫ div f dV = V)
        //
        // `for_each_face` emits each interior face once, with the lower cell as
        // `owner`, so the accumulation adds to `owner` and subtracts from `other`
        // — which is also the exact pattern an FVM flux loop uses. Running the
        // grading on x *and* y at once means identity (2) on the y axis reads the
        // graded x width as its area, so an x bug is visible on a non-x axis too.
        const NX: usize = 16;
        const NY: usize = 5;
        const NZ: usize = 3;
        let c = UniformMeshConfig { nx: NX, ny: NY, nz: NZ, bounds_hi: [0.02, 0.4, 0.3], ..cfg() }
            .geometric_x_edges(1.2)
            .geometric_y_edges(1.1);
        let m = UniformMesh::from_config(&c);

        let n_tot = m.n_cells_total();
        let mut area = vec![[0.0f64; 3]; n_tot];
        let mut moment = vec![[0.0f64; 3]; n_tot];
        let mut faces = 0usize;
        m.for_each_face(&mut |f| {
            faces += 1;
            for a in 0..3 {
                area[f.owner][a] += f.area_normal[a];
                area[f.other][a] -= f.area_normal[a];
                moment[f.owner][a] += f.centroid[a] * f.area_normal[a];
                moment[f.other][a] -= f.centroid[a] * f.area_normal[a];
            }
        });
        // Non-vacuity: 3·n interior-normal faces plus one low face per boundary
        // cell on each axis.
        let want_faces = 3 * NX * NY * NZ + NY * NZ + NX * NZ + NX * NY;
        assert_eq!(faces, want_faces, "for_each_face emitted {faces}, not {want_faces}");

        // Band, stated before running: identity (1) within 2e-16 of the largest
        // single face area in the cell (it is a difference of two products that
        // are equal in exact arithmetic and computed from the same two factors,
        // so it is normally bitwise zero); identity (2) within 1e-13 relative to
        // the cell volume.
        for i in 0..NX {
            for j in 0..NY {
                for k in 0..NZ {
                    let cell = m.idx(i, j, k);
                    let v = m.cell_volume(cell);
                    let (dx, dy, dz) = (m.spacing(0, i), m.spacing(1, j), m.spacing(2, k));
                    let biggest = (dy * dz).max(dx * dz).max(dx * dy);
                    for a in 0..3 {
                        assert!(
                            area[cell][a].abs() <= 2e-16 * biggest,
                            "Sum n_{a} at ({i},{j},{k}) is {:e}, not 0 (largest face {biggest:e})",
                            area[cell][a]
                        );
                        assert!(
                            (moment[cell][a] - v).abs() <= 1e-13 * v,
                            "Sum x_{a} n_{a} at ({i},{j},{k}) is {:e}, not V = {v:e}",
                            moment[cell][a]
                        );
                    }
                }
            }
        }

        // The whole-domain boundary areas, which only close if the graded x
        // widths sum to the extent: each y-normal boundary plane has area
        // Lx·Lz = Σ_i dx_i · Lz, and each x-normal plane has Ly·Lz.
        let mut by_side = [0.0f64; 6];
        m.for_each_face(&mut |f| {
            if let Some(p) = f.patch {
                by_side[p as usize] += f.area_normal.iter().map(|a| a.abs()).sum::<f64>();
            }
        });
        let (lx, ly, lz) = (0.02, 0.4, 0.3);
        for (side, want) in [
            (BoundarySide::XLo, ly * lz),
            (BoundarySide::XHi, ly * lz),
            (BoundarySide::YLo, lx * lz),
            (BoundarySide::YHi, lx * lz),
            (BoundarySide::ZLo, lx * ly),
            (BoundarySide::ZHi, lx * ly),
        ] {
            let got = by_side[side as usize];
            assert!(
                (got / want - 1.0).abs() < 1e-14,
                "{side:?} total area {got:e}, box face {want:e}"
            );
        }
    }

    #[test]
    fn an_x_graded_ghost_band_is_bitwise_the_owners_geometry() {
        // The y/z partition-invariance property, transposed onto x. A ghost whose
        // global edge index is inside [0, nx] must be sliced out of the same
        // global edge array its owner slices, so the two agree *bitwise*.
        const NX: usize = 24;
        let c = UniformMeshConfig { nx: NX, ny: 6, nz: 4, ng: 3, bounds_hi: [0.05, 0.4, 0.3], ..cfg() }
            .geometric_x_edges(1.12);
        for &decomp in &[[2i32, 1, 1], [3, 1, 1], [4, 1, 1], [6, 1, 1], [2, 2, 1]] {
            let serial = UniformMesh::from_config(&c);
            for px in 0..decomp[0] {
                for py in 0..decomp[1] {
                    let pos = [px, py, 0];
                    let m = UniformMesh::try_from_config_decomposed(&c, decomp, pos)
                        .expect("buildable");
                    let (_, off) = extent_offset([NX, 6, 4], decomp, pos);
                    let [it, _, _] = m.total_dims();
                    for ir in 0..it {
                        let g = off[0] as i64 + ir as i64 - c.ng as i64;
                        if g < 0 || g >= NX as i64 {
                            continue; // outside the domain: extrapolated, no owner
                        }
                        #[allow(clippy::cast_sign_loss)]
                        let gi = g as usize;
                        let ghost = m.cell_centroid(m.idx_raw(ir, 0, 0))[0];
                        let owner = serial.cell_centroid(serial.idx(gi, 0, 0))[0];
                        assert_eq!(
                            ghost, owner,
                            "x centroid of global cell {gi} differs on {decomp:?}/{pos:?}"
                        );
                        assert_eq!(
                            m.dx_arr[ir],
                            serial.spacing(0, gi),
                            "x spacing of global cell {gi} differs on {decomp:?}/{pos:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn locate_brackets_a_graded_x_axis() {
        const NX: usize = 12;
        let c = UniformMeshConfig { nx: NX, ny: 4, nz: 4, bounds_hi: [0.05, 1.0, 1.0], ..cfg() }
            .geometric_x_edges(1.3);
        let m = UniformMesh::from_config(&c);
        // The centre of raw cell ir must bracket as (ir, t = 0).
        let [it, _, _] = m.total_dims();
        for ir in 0..it - 1 {
            let p = m.cell_centroid(m.idx_raw(ir, 2 + c.ng, 2 + c.ng));
            let (idx, t) = m.locate(p).expect("an interior centre must bracket");
            assert_eq!(idx[0], ir, "cell centre of ir={ir} bracketed into {}", idx[0]);
            assert!(t[0] < 1e-12, "weight at a cell centre should be 0, got {}", t[0]);
        }
        // Halfway between two centres gives t ~ 0.5.
        let a = m.cell_centroid(m.idx(3, 2, 2))[0];
        let b = m.cell_centroid(m.idx(4, 2, 2))[0];
        let p = [0.5 * (a + b), m.cell_centroid(m.idx(3, 2, 2))[1], m.cell_centroid(m.idx(3, 2, 2))[2]];
        let (idx, t) = m.locate(p).expect("brackets");
        assert_eq!(idx[0], 3 + c.ng);
        assert!((t[0] - 0.5).abs() < 1e-12, "{}", t[0]);
    }

    fn rejected_input(c: UniformMeshConfig) -> DecompositionError {
        UniformMesh::try_from_config_decomposed(&c, [1; 3], [0; 3])
            .err()
            .expect("accepted invalid mesh input")
    }

    #[test]
    fn mesh_input_reversed_bounds() {
        let mut c = UniformMeshConfig::default();
        c.bounds_lo[0] = 1.0;
        c.bounds_hi[0] = 0.0;
        let err = rejected_input(c);
        assert!(matches!(err, DecompositionError::InvalidBounds { axis: 0, .. }));
        assert!(err.to_string().contains("axis 0"));
    }

    #[test]
    fn mesh_input_nan_bounds() {
        let mut c = UniformMeshConfig::default();
        c.bounds_hi[1] = f64::NAN;
        let err = rejected_input(c);
        assert!(matches!(err, DecompositionError::NonFiniteBounds { axis: 1, .. }));
        assert!(err.to_string().contains("axis 1"));
    }

    #[test]
    fn mesh_input_zero_ghosts() {
        let c = UniformMeshConfig { ng: 0, ..Default::default() };
        let err = rejected_input(c);
        assert!(matches!(err, DecompositionError::ZeroGhostLayers));
        assert!(err.to_string().contains("ng"));
    }

    #[test]
    fn mesh_input_mismatched_edges() {
        let c = UniformMeshConfig { x_edges: Some(vec![0.0, 2.0]), ..Default::default() };
        let err = rejected_input(c);
        assert!(matches!(err, DecompositionError::EdgeBoundsMismatch { axis: 0, index: 1, .. }));
        let message = err.to_string();
        assert!(message.contains("axis 0") && message.contains("set the end edge to the bound"));
    }

    #[test]
    fn mesh_input_zero_cells_with_one_edge_names_the_empty_axis() {
        for axis in 0..3 {
            let err = rejected_input(config_with_axis_edges(axis, 0, vec![0.0]));
            assert!(
                matches!(err, DecompositionError::ZeroCellAxis { axis: a, .. } if a == axis),
                "axis {axis}: {err}"
            );
        }
    }

    #[test]
    fn mesh_input_equal_bounds_and_small_box_lower_edge() {
        let mut c = UniformMeshConfig::default();
        c.bounds_hi[2] = 0.0;
        assert!(matches!(rejected_input(c.clone()), DecompositionError::InvalidBounds { axis: 2, .. }));
        c.bounds_hi[2] = 1e-9;
        c.z_edges = Some(vec![1e-18, 1e-9]);
        assert!(matches!(
            rejected_input(c),
            DecompositionError::EdgeBoundsMismatch { axis: 2, index: 0, .. }
        ));
    }

    /// Edges as a caller computes them, `lo + i * dx`.
    fn computed_edges(n: usize, lo: f64, length: f64) -> Vec<f64> {
        let dx = length / n as f64;
        (0..=n).map(|i| lo + i as f64 * dx).collect()
    }

    fn with_edges(axis: usize, lo: f64, hi: f64, edges: Vec<f64>) -> UniformMeshConfig {
        let mut c = config_with_axis_edges(axis, edges.len() - 1, edges);
        c.bounds_lo[axis] = lo;
        c.bounds_hi[axis] = hi;
        c
    }

    fn build(c: &UniformMeshConfig) -> Result<UniformMesh, DecompositionError> {
        UniformMesh::try_from_config_decomposed(c, [1; 3], [0; 3])
    }

    #[test]
    fn computed_edges_of_a_shifted_box_are_accepted() {
        // Boxes whose last edge is further off than round-off of the box length.
        let mut off = 0;
        for shift in [0.0, 0.1, -0.3, 1.0, 1e3, -1e3, 1e6, -1e6, 1e9] {
            for length in [1e-3, 0.1, 1.0 / 3.0, 1.0, 7.3, 1e4] {
                for n in [1, 3, 7, 10, 49] {
                    // Where the cells are still many representable steps wide.
                    if length / n as f64 <= 64.0 * f64::EPSILON * f64::abs(shift) {
                        continue;
                    }
                    let half = 0.5 * length;
                    for (lo, hi) in [(shift, shift + length), (shift - half, shift + half)] {
                        let edges = computed_edges(n, lo, length);
                        off += usize::from((edges[n] - hi).abs() > 4.0 * f64::EPSILON * length);
                        for axis in 0..3 {
                            let built = build(&with_edges(axis, lo, hi, edges.clone()));
                            assert_eq!(built.err(), None, "{lo}..{hi}, {n} cells");
                        }
                    }
                }
            }
        }
        assert!(off > 20, "only {off} boxes test the round-off of the coordinates");
    }

    #[test]
    fn a_wrong_end_edge_is_refused_wherever_round_off_can_tell() {
        let mut checked = 0;
        for shift in [0.0, 0.1, -0.3, 1.0, 1e3, -1e3, 1e5, -1e5] {
            for len in [0.1, 1.0, 7.3, 1e4] {
                let (lo, hi) = (shift, shift + len);
                let error = 1e-9 * len;
                // Not far enough above the round-off that running sums are allowed.
                if error <= 2e-12 * f64::max(f64::abs(lo), f64::abs(hi)) {
                    continue;
                }
                checked += 1;
                for (index, sign) in [(0, -1.0), (0, 1.0), (10, -1.0), (10, 1.0)] {
                    let mut edges = computed_edges(10, lo, len);
                    edges[index] += sign * error;
                    let err = build(&with_edges(1, lo, hi, edges)).err();
                    assert!(
                        matches!(err, Some(DecompositionError::EdgeBoundsMismatch { axis: 1, index: i, .. }) if i == index),
                        "shift {shift}, length {len}, edge {index}: {err:?}"
                    );
                }
            }
        }
        assert!(checked > 16, "only {checked} boxes checked");
    }

    /// Boxes from 1 um to 150 m, at and away from the origin.
    const SUM_BOXES: [(f64, f64); 10] = [
        (0.0, 1.0),
        (0.0, 1e-6),
        (-0.05, 0.15),
        (0.1, 0.4),
        (-3.7e-3, 1.21e-2),
        (0.0, 152.4),
        (999.95, 1000.05),
        (-1000.0, -999.0),
        (1e6, 1e6 + 5.0),
        (-1e6, -1e6 + 5.0),
    ];

    /// Edges as a caller sums them, cell by cell, with widths in the ratio `ratio`.
    fn summed_edges(n: usize, lo: f64, hi: f64, ratio: f64) -> Vec<f64> {
        let widths: Vec<f64> = (0..n).map(|i| ratio.powi(i as i32)).collect();
        let total: f64 = widths.iter().sum();
        let mut edges = vec![lo];
        for w in widths {
            edges.push(edges[edges.len() - 1] + w / total * (hi - lo));
        }
        edges
    }

    #[test]
    fn running_sums_are_accepted() {
        let (mut accepted, mut beyond_four_eps) = (0, 0);
        for (lo, hi) in SUM_BOXES {
            let scale = f64::max(hi - lo, f64::max(lo.abs(), hi.abs()));
            for n in [10, 37, 100, 500, 1000, 5000] {
                for ratio in [1.0, 1.001, 1.02, 1.12, 1.0 / 1.001, 1.0 / 1.02, 1.0 / 1.12] {
                    let edges = summed_edges(n, lo, hi, ratio);
                    let error = (edges[n] - hi).abs();
                    let end_cell = edges[n] - edges[n - 1];
                    for axis in 0..3 {
                        let c = with_edges(axis, lo, hi, edges.clone());
                        if c.validate_edges().is_err() {
                            continue; // Cells too thin to be told apart: no mesh.
                        }
                        let result = c.validate_mesh_inputs();
                        // Only a very thin last cell is refused: the sum misses the bound
                        // by more than a thousandth of that cell.
                        if error > 1e-3 * end_cell && error > 4.0 * f64::EPSILON * scale {
                            assert!(result.is_err(), "{lo}..{hi}, {n} cells, ratio {ratio}");
                            assert!(ratio < 1.0, "{lo}..{hi}, {n} cells, ratio {ratio}");
                            continue;
                        }
                        assert_eq!(result, Ok(()), "{lo}..{hi}, {n} cells, ratio {ratio}");
                        if n <= 100 {
                            assert_eq!(build(&c).err(), None);
                        }
                        accepted += 1;
                        beyond_four_eps += usize::from(error > 4.0 * f64::EPSILON * scale);
                    }
                }
            }
        }
        println!("{accepted} accepted, {beyond_four_eps} of them beyond four eps");
        assert!(beyond_four_eps > 100, "only {beyond_four_eps} sums need the wider tolerance");
    }

    #[test]
    fn coarser_levels_accept_what_the_finest_accepts() {
        let mut accepted = 0;
        for (lo, hi) in SUM_BOXES {
            let scale = f64::max(hi - lo, f64::max(lo.abs(), hi.abs()));
            for n in [64, 1024] {
                for ratio in [1.0, 1.01, 1.0 / 1.01] {
                    // End edges up to and beyond what the finest level accepts.
                    for off in [0.0, 1e-15, 1e-14, 1e-13, 9e-13, -9e-13, 2e-12] {
                        for axis in 0..3 {
                            let mut edges = summed_edges(n, lo, hi, ratio);
                            edges[n] = hi + off * scale;
                            let c = with_edges(axis, lo, hi, edges);
                            if c.validate_mesh_inputs().is_err() {
                                continue;
                            }
                            // Panics if a level is refused; the last one has one cell.
                            let levels = n.ilog2() as usize + 1;
                            crate::hierarchy::MeshHierarchy::from_base(&c, levels);
                            accepted += usize::from(off != 0.0);
                        }
                    }
                }
            }
        }
        assert!(accepted > 300, "only {accepted} meshes had an end edge off the bound");
    }

    #[test]
    fn an_end_edge_off_by_one_percent_of_its_cell_is_refused() {
        for (lo, hi) in SUM_BOXES {
            for n in [1, 10, 100, 5000] {
                for ratio in [1.0, 1.002, 1.0 / 1.002] {
                    for (index, sign) in [(0, -1.0), (0, 1.0), (n, -1.0), (n, 1.0)] {
                        let mut edges = summed_edges(n, lo, hi, ratio);
                        edges[n] = hi;
                        let neighbour = if index == 0 { 1 } else { n - 1 };
                        edges[index] += sign * 0.01 * (edges[index] - edges[neighbour]).abs();
                        let err = with_edges(2, lo, hi, edges).validate_mesh_inputs().err();
                        assert!(
                            matches!(err, Some(DecompositionError::EdgeBoundsMismatch { axis: 2, index: i, .. }) if i == index),
                            "{lo}..{hi}, {n} cells, ratio {ratio}, edge {index}: {err:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_smallest_boxes_keep_a_few_representable_steps() {
        let step = f64::from_bits(1);
        let (lo, hi) = (0.0, 1000.0 * step);
        for off in [0.0, 1.0, 2.0] {
            let c = with_edges(2, lo, hi, vec![0.0, 500.0 * step, hi + off * step]);
            assert_eq!(c.validate_mesh_inputs(), Ok(()), "{off} steps off");
        }
        let c = with_edges(2, lo, hi, vec![0.0, 500.0 * step, hi + 10.0 * step]);
        assert!(matches!(
            c.validate_mesh_inputs(),
            Err(DecompositionError::EdgeBoundsMismatch { axis: 2, index: 2, .. })
        ));
    }

    #[test]
    fn a_ratio_one_x_grading_matches_the_uniform_axis_to_round_off() {
        // `geometric_edges(.., 1.0)` is bitwise the uniform *edge* array, so the
        // graded path and the closed-form path can only differ by the one
        // rounding step between `0.5·(e_i + e_{i+1})` and `i·dx + 0.5·dx`.
        const NX: usize = 13;
        let base = UniformMeshConfig { nx: NX, bounds_hi: [1.3, 1.0, 1.0], ..cfg() };
        let graded = base.clone().geometric_x_edges(1.0);
        let mu = UniformMesh::from_config(&base);
        let mg = UniformMesh::from_config(&graded);
        //
        // Band, stated before running: centroids within 1e-15 absolute on an
        // O(1) coordinate, spacings within 4e-15 *relative*. The spacing band is
        // the looser of the two on purpose — `geometric_edges` pins the far edge
        // exactly to `hi`, so the last cell absorbs the accumulated rounding of
        // the normalised width sum, and `e[i+1] - e[i]` is then a few ULP off
        // `(hi - lo)/n` there. Measured here: 2.22e-16 and 1.39e-15.
        for i in 0..NX {
            let (a, b) = (mu.cell_centroid(mu.idx(i, 0, 0))[0], mg.cell_centroid(mg.idx(i, 0, 0))[0]);
            assert!((a - b).abs() < 1e-15, "centroid i={i}: {a} vs {b}");
            let (su, sg) = (mu.spacing(0, i), mg.spacing(0, i));
            assert!((su - sg).abs() < 4e-15 * su, "spacing i={i}: {su} vs {sg}");
        }
    }

    #[test]
    fn the_x_grader_uses_the_configs_own_count_and_bounds() {
        let base = UniformMeshConfig { nx: 18, bounds_lo: [-0.3, 0.0, 0.0], bounds_hi: [0.9, 1.0, 1.0], ..cfg() };
        let c = base.geometric_x_edges(1.07);
        let x = c.x_edges.as_ref().expect("x_edges set");
        assert_eq!(x.len(), 19);
        assert_eq!((x[0], x[18]), (-0.3, 0.9));
        assert_eq!(*x, UniformMeshConfig::geometric_edges(18, -0.3, 0.9, 1.07));
        assert_eq!(c.axis_edges(0), *x);
        let _ = UniformMesh::from_config(&c);
    }

    // ── edge-array validation: the silent-wrong-answer guard ──────────────
    //
    // Before 2026-12-05 the only property checked about an explicit edge array,
    // anywhere in the substrate, was its length. A decreasing array, a repeated
    // edge or a `NaN` built a mesh with non-positive or `NaN` cell widths, and
    // every volume, face area and divergence derived from it was wrong with
    // nothing raised. These tests pin the refusal, and the one below them pins
    // that nothing a *valid* config builds moved.

    /// The three ways a bad array reaches the mesh, on every axis, through every
    /// fallible constructor. `axis` is named, the index is the one the user
    /// typed, and both edge values come back in the error.
    #[test]
    fn a_decreasing_edge_array_is_refused_on_every_axis() {
        for axis in 0..3 {
            // 4 cells, 5 edges, with edges 2 and 3 swapped: strictly increasing
            // everywhere except the pair (2, 3), which goes 0.75 -> 0.5.
            let bad = vec![0.0, 0.25, 0.75, 0.5, 1.0];
            let c = config_with_axis_edges(axis, 4, bad);

            assert_eq!(
                c.validate_axis_edges(axis),
                Err(EdgeArrayError::NotIncreasing {
                    axis,
                    index: 2,
                    lo: 0.75,
                    hi: 0.5
                }),
                "axis {axis}"
            );
            assert_eq!(
                c.validate_edges(),
                c.validate_axis_edges(axis),
                "axis {axis}"
            );

            let want = DecompositionError::EdgeArray(EdgeArrayError::NotIncreasing {
                axis,
                index: 2,
                lo: 0.75,
                hi: 0.5,
            });
            assert_eq!(
                UniformMesh::try_from_config_decomposed(&c, [1, 1, 1], [0, 0, 0]).err(),
                Some(want.clone()),
                "axis {axis}"
            );
            // And through the other two fallible entry points, so no constructor
            // is a hole in the guard.
            assert_eq!(
                UniformMesh::try_from_config_decomposed_with(
                    &c,
                    [1, 1, 1],
                    [0, 0, 0],
                    HaloTopology::Full26
                )
                .err(),
                Some(want.clone()),
                "axis {axis}"
            );
            assert_eq!(
                UniformMesh::try_from_config_decomposed_periodic(
                    &c,
                    [1, 1, 1],
                    [0, 0, 0],
                    HaloTopology::FaceOnly,
                    HaloPeriodicity::ALL,
                )
                .err(),
                Some(want),
                "axis {axis}"
            );

            // The message names the axis, the index and both values — it is the
            // only thing a user editing a TOML table has to go on.
            let msg = c.validate_axis_edges(axis).unwrap_err().to_string();
            let name = ["x", "y", "z"][axis];
            for needle in [&format!("{name}_edges"), "[2]", "0.75", "[3]", "0.5"] {
                assert!(
                    msg.contains(needle),
                    "axis {axis}: {msg:?} lacks {needle:?}"
                );
            }
        }
    }

    /// A duplicated edge is a **zero-width** cell: zero volume, zero face area,
    /// and a division by zero in anything that normalises by either. Refused for
    /// the same reason as an inverted pair, and reported as the same variant.
    #[test]
    fn a_duplicated_edge_is_refused_on_every_axis() {
        for axis in 0..3 {
            let bad = vec![0.0, 0.25, 0.5, 0.5, 1.0];
            let c = config_with_axis_edges(axis, 4, bad);

            assert_eq!(
                c.validate_axis_edges(axis),
                Err(EdgeArrayError::NotIncreasing {
                    axis,
                    index: 2,
                    lo: 0.5,
                    hi: 0.5
                }),
                "axis {axis}"
            );
            assert_eq!(
                UniformMesh::try_from_config_decomposed(&c, [1, 1, 1], [0, 0, 0]).err(),
                Some(DecompositionError::EdgeArray(
                    EdgeArrayError::NotIncreasing {
                        axis,
                        index: 2,
                        lo: 0.5,
                        hi: 0.5,
                    }
                )),
                "axis {axis}"
            );
            // What this prevents, stated as the number it would have produced:
            // the cell between the duplicated edges is exactly zero wide.
            assert_eq!(0.5 - 0.5, 0.0);
        }
    }

    /// A `NaN` edge has to be caught by an explicit finiteness test: every
    /// comparison against `NaN` is false, so `hi <= lo` does **not** fire on a
    /// pair containing one and a monotonicity-only check passes the array
    /// through. The error is matched, not compared: it carries the `NaN`, and
    /// `NaN != NaN` is what IEEE-754 says.
    #[test]
    fn a_nan_edge_is_refused_on_every_axis() {
        for axis in 0..3 {
            let bad = vec![0.0, 0.25, f64::NAN, 0.75, 1.0];
            let c = config_with_axis_edges(axis, 4, bad.clone());

            // The trap this test exists for: the pairwise test alone sees nothing.
            assert!(bad[2].partial_cmp(&bad[1]).is_none());
            assert!(bad[3].partial_cmp(&bad[2]).is_none());

            match c.validate_axis_edges(axis) {
                Err(EdgeArrayError::NonFinite {
                    axis: a,
                    index,
                    value,
                }) => {
                    assert_eq!((a, index), (axis, 2));
                    assert!(value.is_nan(), "axis {axis}: {value}");
                }
                other => panic!("axis {axis}: expected NonFinite, got {other:?}"),
            }
            match UniformMesh::try_from_config_decomposed(&c, [1, 1, 1], [0, 0, 0]).err() {
                Some(DecompositionError::EdgeArray(EdgeArrayError::NonFinite {
                    axis: a,
                    index,
                    value,
                })) => {
                    assert_eq!((a, index), (axis, 2));
                    assert!(value.is_nan());
                }
                other => panic!("axis {axis}: expected EdgeArray(NonFinite), got {other:?}"),
            }

            // An infinity is the same defect and the same variant.
            let inf = config_with_axis_edges(axis, 4, vec![0.0, 0.25, 0.5, 0.75, f64::INFINITY]);
            assert_eq!(
                inf.validate_axis_edges(axis),
                Err(EdgeArrayError::NonFinite {
                    axis,
                    index: 4,
                    value: f64::INFINITY
                }),
                "axis {axis}"
            );
        }
    }

    /// The length check that used to be the *only* check is still there, and is
    /// now the same typed error rather than an assertion inside the builder.
    #[test]
    fn a_wrong_length_edge_array_is_the_same_typed_error_not_a_panic() {
        for axis in 0..3 {
            let c = config_with_axis_edges(axis, 4, vec![0.0, 0.5, 1.0]);
            assert_eq!(
                c.validate_axis_edges(axis),
                Err(EdgeArrayError::WrongLength {
                    axis,
                    cells: 4,
                    got: 3
                })
            );
            assert_eq!(
                UniformMesh::try_from_config_decomposed(&c, [1, 1, 1], [0, 0, 0]).err(),
                Some(DecompositionError::EdgeArray(EdgeArrayError::WrongLength {
                    axis,
                    cells: 4,
                    got: 3,
                }))
            );
        }
    }

    #[test]
    fn collapsed_periodic_ghost_is_refused_on_every_rank() {
        let eps = f64::EPSILON;
        let last = 1.0 - eps / 2.0;
        for (edges, ng, expected) in [
            ([0.0, eps / 4.0, 0.5, last, 1.0], 1, Some(4)),
            ([0.0, eps / 4.0, 0.5, 0.75, 1.0], 1, Some(4)),
            ([0.0, eps, 0.5, last, 1.0], 1, Some(4)),
            ([-1.0, -last, -0.5, -eps / 4.0, 0.0], 1, Some(-1)),
            ([0.0, 2.0 * eps, 2.25 * eps, 0.75, 1.0], 2, Some(5)),
            ([0.0, 2.0 * eps, 0.5, last, 1.0], 1, None),
        ] {
            let c = UniformMeshConfig {
                nx: 4,
                ny: 1,
                nz: 1,
                ng,
                bounds_lo: [edges[0], 0.0, 0.0],
                bounds_hi: [edges[4], 1.0, 1.0],
                x_edges: Some(edges.to_vec()),
                ..cfg()
            };
            assert_eq!(c.validate_edges(), Ok(()));
            for (ranks, rank) in [(2, 1), (2, 0), (1, 0)] {
                let result = UniformMesh::try_from_config_decomposed_periodic(
                    &c,
                    [ranks, 1, 1],
                    [rank, 0, 0],
                    HaloTopology::FaceOnly,
                    HaloPeriodicity::only(0),
                );
                assert_eq!(
                    result.err(),
                    expected.map(|index| DecompositionError::InvalidPeriodicGhost { axis: 0, index }),
                    "rank {rank}/{ranks}, edges {edges:?}"
                );
            }
        }
    }

    #[test]
    fn coincident_cell_centres_are_refused_before_partitioning() {
        let lo = 1.0 - f64::EPSILON / 2.0;
        let hi = 1.0 + f64::EPSILON;
        let c = UniformMeshConfig {
            nx: 2,
            ny: 1,
            nz: 1,
            ng: 1,
            bounds_lo: [lo, 0.0, 0.0],
            bounds_hi: [hi, 1.0, 1.0],
            x_edges: Some(vec![lo, 1.0, hi]),
            ..cfg()
        };
        for (ranks, rank) in [(1, 0), (2, 0), (2, 1)] {
            match UniformMesh::try_from_config_decomposed(&c, [ranks, 1, 1], [rank, 0, 0]) {
                Err(DecompositionError::EdgeArray(e)) => assert_eq!(
                    e,
                    EdgeArrayError::InvalidCentre {
                        axis: 0,
                        index: 1,
                        value: 1.0,
                    }
                ),
                Err(e) => panic!("unexpected error: {e}"),
                Ok(mesh) => {
                    let n = mesh.n_cells_total();
                    let lap = crate::operators::two_point_laplacian(&mesh, &vec![1.0; n]);
                    let owned: Vec<_> = (0..n)
                        .filter(|&i| mesh.is_local_cell(i))
                        .map(|i| (mesh.cell_centroid(i)[0], lap[i]))
                        .collect();
                    panic!("rank {rank}/{ranks} accepted (x, Laplacian): {owned:?}");
                }
            }
        }
    }

    #[test]
    fn explicit_centres_must_be_finite_but_need_no_minimum_gap() {
        let eps = f64::EPSILON;
        for axis in 0..3 {
            let valid = config_with_axis_edges(axis, 2, vec![1.0 - eps, 1.0, 1.0 + 2.0 * eps]);
            assert_eq!(valid.validate_edges(), Ok(()));

            let overflow = config_with_axis_edges(axis, 1, vec![f64::MAX / 2.0, f64::MAX]);
            assert_eq!(
                overflow.validate_edges(),
                Err(EdgeArrayError::InvalidCentre {
                    axis,
                    index: 0,
                    value: f64::INFINITY,
                })
            );
        }
    }

    /// Validation is a property of the *global* config, so it cannot depend on
    /// the process grid: every rank of a decomposed run refuses the same array
    /// with the same index, which is what lets a caller skip the collective
    /// reduce it needs for the per-rank refusals.
    #[test]
    fn every_rank_refuses_a_bad_array_identically() {
        let c = config_with_axis_edges(1, 4, vec![0.0, 0.25, 0.75, 0.5, 1.0]);
        let want = Some(DecompositionError::EdgeArray(
            EdgeArrayError::NotIncreasing {
                axis: 1,
                index: 2,
                lo: 0.75,
                hi: 0.5,
            },
        ));
        for pos in 0..4 {
            assert_eq!(
                UniformMesh::try_from_config_decomposed(&c, [1, 4, 1], [0, pos, 0]).err(),
                want,
                "pos {pos}"
            );
        }
    }

    /// A zero-cell axis is still reported as `ZeroCellAxis`, not as an edge-array
    /// error: it is the stronger statement, and it names the process grid.
    #[test]
    fn a_zero_cell_axis_still_outranks_edge_validation() {
        let c = UniformMeshConfig { nz: 0, ..cfg() };
        assert!(matches!(
            UniformMesh::try_from_config_decomposed(&c, [1, 1, 1], [0, 0, 0]).err(),
            Some(DecompositionError::ZeroCellAxis { axis: 2, .. })
        ));
    }

    /// Every mesh that was valid before this guard existed is still accepted,
    /// and the geometry it builds is bitwise what the edge array says — on the
    /// uniform mesh and on all four graded combinations, serial and decomposed.
    ///
    /// This is the half of the goal that is not about refusing anything: the
    /// guard is a pre-flight check over the config, it does not touch the
    /// geometry path, and the assertion below is exact (`==` on `f64`, no
    /// tolerance) rather than banded, so any change at all to a width or a
    /// centroid fails it.
    #[test]
    fn every_currently_valid_mesh_is_accepted_and_bitwise_unchanged() {
        let base = UniformMeshConfig {
            nx: 12,
            ny: 10,
            nz: 8,
            bounds_hi: [1.3, 0.75, 0.45],
            ..cfg()
        };
        let cases: Vec<(&str, UniformMeshConfig)> = vec![
            ("uniform", base.clone()),
            ("x-graded", base.clone().geometric_x_edges(1.12)),
            ("y-graded", base.clone().geometric_y_edges(1.12)),
            ("z-graded", base.clone().geometric_z_edges(0.88)),
            (
                "x+y+z-graded",
                base.clone()
                    .geometric_x_edges(1.07)
                    .geometric_y_edges(1.12)
                    .geometric_z_edges(0.88),
            ),
            // A hand-written, non-smooth array: the shape a measured layer stack
            // has, and the one no generator would produce.
            ("lumpy-x", {
                let mut c = base.clone();
                let w = [
                    0.4, 0.05, 0.2, 0.1, 0.3, 0.05, 0.6, 0.15, 0.25, 0.35, 0.1, 0.45,
                ];
                let tot: f64 = w.iter().sum();
                let mut e = vec![0.0];
                for wi in w {
                    e.push(e[e.len() - 1] + 1.3 * wi / tot);
                }
                let last = e.len() - 1;
                e[last] = 1.3;
                c.nx = 12;
                c.x_edges = Some(e);
                c
            }),
        ];

        for (name, c) in cases {
            assert_eq!(c.validate_edges(), Ok(()), "{name} must still be accepted");
            let edges: Vec<Vec<f64>> = (0..3).map(|a| c.axis_edges(a)).collect();

            for decomp in [[1, 1, 1], [2, 1, 1], [1, 2, 2]] {
                for pos in [[0, 0, 0], [decomp[0] - 1, decomp[1] - 1, decomp[2] - 1]] {
                    let m = UniformMesh::try_from_config_decomposed(&c, decomp, pos)
                        .unwrap_or_else(|e| panic!("{name} {decomp:?} {pos:?}: {e}"));
                    let (_, offset) = extent_offset([c.nx, c.ny, c.nz], decomp, pos);
                    for axis in 0..3 {
                        for i in 0..[m.ni, m.nj, m.nk][axis] {
                            let g = offset[axis] + i;
                            // Bitwise, and bitwise against *the expression the
                            // axis has always used*, which is not the same
                            // expression on all three: a graded axis takes the
                            // difference of its two global edges, while a
                            // non-graded x keeps the historical closed-form
                            // scalar `dx = (hi - lo)/nx` (see `dx_uniform` and
                            // `a_non_graded_x_axis_is_bitwise_what_it_was_before_x_edges_existed`).
                            // Asserting the edge difference there would demand a
                            // last-bit change this guard must not make.
                            #[allow(clippy::cast_precision_loss)]
                            let w = if axis == 0 && c.x_edges.is_none() {
                                (c.bounds_hi[0] - c.bounds_lo[0]) / c.nx as f64
                            } else {
                                edges[axis][g + 1] - edges[axis][g]
                            };
                            assert_eq!(
                                m.spacing(axis, i),
                                w,
                                "{name} {decomp:?} {pos:?} axis {axis} cell {i}"
                            );
                            assert!(w > 0.0);
                        }
                    }
                    // Volumes are positive and sum to the local block exactly as
                    // the product of its edge spans.
                    let mut vol = 0.0;
                    for k in 0..m.nk {
                        for j in 0..m.nj {
                            for i in 0..m.ni {
                                let v = m.cell_volume(m.idx(i, j, k));
                                assert!(v > 0.0, "{name}: non-positive volume {v}");
                                vol += v;
                            }
                        }
                    }
                    let span = |axis: usize, n: usize| {
                        edges[axis][offset[axis] + n] - edges[axis][offset[axis]]
                    };
                    let want = span(0, m.ni) * span(1, m.nj) * span(2, m.nk);
                    // Band: 1e-12 relative. This one is a naive sum of up to
                    // 960 cell volumes against a product of three spans, so it
                    // is round-off limited, not exact. MEASURED, by tightening
                    // the band until it broke: every case passes at 2e-14 and
                    // the uniform serial mesh fails at 1.1e-14, so the worst
                    // residual here is in (1.1e-14, 2e-14] -- 50x of margin,
                    // and eleven orders below the smallest defect this assertion
                    // could hide, since one dropped or duplicated cell of this
                    // mesh is ~1e-3 of the total.
                    assert!(
                        (vol - want).abs() <= 1e-12 * want,
                        "{name} {decomp:?} {pos:?}: volume {vol} vs {want}"
                    );
                }
            }
        }
    }

    /// `PartitionDirectory` and `CellOracle` read the config's edges through the
    /// same validated accessor, so a valid config gives bitwise the extents and
    /// oracle geometry it did before — pinned here because both used to restate
    /// the uniform-edge expression themselves.
    #[test]
    fn the_partition_directory_still_agrees_with_the_mesh_it_describes() {
        let c = UniformMeshConfig {
            nx: 12,
            ny: 10,
            nz: 8,
            bounds_hi: [1.3, 0.75, 0.45],
            ..cfg()
        }
        .geometric_x_edges(1.12)
        .geometric_z_edges(0.88);
        let dir = crate::PartitionDirectory::from_uniform_config(&c, [2, 1, 2]);
        assert_eq!(dir.extents().len(), 4);
        let ex = c.axis_edges(0);
        let ez = c.axis_edges(2);
        // Rank [0,0,0] owns x cells 0..6 and z cells 0..4 of the graded arrays.
        let b = dir.extents()[0].bounds;
        assert_eq!(b.lo[0], ex[0]);
        assert_eq!(b.hi[0], ex[6]);
        assert_eq!(b.lo[2], ez[0]);
        assert_eq!(b.hi[2], ez[4]);
    }

    /// `n + 1` edges for an axis of `n` cells, placed on `axis`, with the other
    /// two axes left uniform.
    fn config_with_axis_edges(axis: usize, cells: usize, edges: Vec<f64>) -> UniformMeshConfig {
        let mut c = UniformMeshConfig {
            nx: 4,
            ny: 4,
            nz: 4,
            ng: 1,
            ..cfg()
        };
        match axis {
            0 => {
                c.nx = cells;
                c.x_edges = Some(edges);
            }
            1 => {
                c.ny = cells;
                c.y_edges = Some(edges);
            }
            _ => {
                c.nz = cells;
                c.z_edges = Some(edges);
            }
        }
        c
    }
}
