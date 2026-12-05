//! Mesh-shape-agnostic geometry and operator checks for the FIELD substrate.
//!
//! Everything here is written against `field_core::FvMesh` (and nothing more),
//! so the identical check runs on a `UniformMesh`, on `field_amr`'s block-AMR
//! `ForestMesh`, and on `field_p4est`'s p4est forest. That is deliberate: the
//! point of these checks is that the *substrate's* geometry and discrete
//! operators are right, independently of which mesh shape supplies them, and
//! the only way to say that is to run one implementation of the check against
//! every mesh.
//!
//! None of this is CFD. Four families of check live here:
//!
//! 1. [`cell_metrics`] — the **closed-cell metric identity**: the area-weighted
//!    face normals of a closed control volume must sum to the zero vector. This
//!    is the single sharpest statement that a mesh's face geometry is
//!    self-consistent: if it fails, every finite-volume flux divergence built on
//!    those faces has an O(1) error that no amount of refinement removes.
//! 2. [`face_audit`] — **`for_each_face` visits every face exactly once with a
//!    consistent orientation**: no `(owner, other)` pair is emitted twice or in
//!    both directions, `area_normal` points from `owner` toward `other`, and the
//!    face centroid sits on the owner cell's own boundary.
//! 3. [`face_divergence`] — the **geometric conservation law**: the discrete
//!    face-based divergence of a *linear* vector field must reproduce that
//!    field's exact constant divergence in every cell, to round-off, including
//!    cells that abut a refinement jump. Combined with (1) this is the standard
//!    freestream/GCL preservation test.
//! 4. The stage-2 manufactured trigonometric field ([`phi`], [`vec_f`]) used to
//!    measure observed order of accuracy.
//!
//! Errors are reported with [`summarize`], always volume-weighted, because on an
//! AMR mesh an unweighted cell average silently over-counts the fine region.

#![warn(missing_docs)]

use field_core::{FvMesh, Vec3};
use std::collections::HashMap;
use std::f64::consts::PI;

/// Dot product of two 3-vectors.
#[inline]
pub fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Euclidean length of a 3-vector.
#[inline]
pub fn norm3(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

// ---------------------------------------------------------------------------
// 1. Closed-cell metric identity
// ---------------------------------------------------------------------------

/// Per-cell accumulation of the outward area-weighted face normals.
pub struct CellMetrics {
    /// `Σ_f ± A_f n̂_f` over every face touching the cell, outward-signed.
    pub closure: Vec<[f64; 3]>,
    /// `Σ_f |A_f n̂_f|` — the cell's total surface area, used as the
    /// normalisation that makes the closure residual dimensionless.
    pub area_sum: Vec<f64>,
    /// Number of faces touching the cell.
    pub face_count: Vec<usize>,
}

/// Accumulate outward area-normals per cell from `for_each_face` alone.
///
/// A face is emitted once, owner-side; its outward normal is `+area_normal` for
/// `owner` and `-area_normal` for `other`. Summing that over every face touching
/// a closed cell must give zero. On an AMR mesh the coarse side of a refinement
/// jump receives several fine sub-faces instead of one coarse face, so this also
/// checks that the sub-faces *telescope* to the coarse face area exactly.
pub fn cell_metrics(mesh: &dyn FvMesh) -> CellMetrics {
    let n = mesh.n_cells_total();
    let mut closure = vec![[0.0f64; 3]; n];
    let mut area_sum = vec![0.0f64; n];
    let mut face_count = vec![0usize; n];
    mesh.for_each_face(&mut |f| {
        let a = norm3(f.area_normal);
        for d in 0..3 {
            closure[f.owner][d] += f.area_normal[d];
            closure[f.other][d] -= f.area_normal[d];
        }
        area_sum[f.owner] += a;
        area_sum[f.other] += a;
        face_count[f.owner] += 1;
        face_count[f.other] += 1;
    });
    CellMetrics { closure, area_sum, face_count }
}

impl CellMetrics {
    /// `|Σ ± A n̂|` for cell `c`, in area units.
    pub fn closure_abs(&self, c: usize) -> f64 {
        norm3(self.closure[c])
    }

    /// `|Σ ± A n̂| / Σ |A n̂|` for cell `c` — dimensionless, so it can be
    /// compared against a round-off band at any mesh size.
    pub fn closure_rel(&self, c: usize) -> f64 {
        if self.area_sum[c] > 0.0 {
            self.closure_abs(c) / self.area_sum[c]
        } else {
            0.0
        }
    }

    /// Per-local-cell relative closure residuals, as a vector [`summarize`] eats.
    pub fn rel_residuals(&self, mesh: &dyn FvMesh) -> Vec<f64> {
        (0..mesh.n_cells_total())
            .map(|c| if mesh.is_local_cell(c) { self.closure_rel(c) } else { 0.0 })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// 2. Face-list audit
// ---------------------------------------------------------------------------

/// What one pass of `for_each_face` looked like.
#[derive(Debug, Clone)]
pub struct FaceAudit {
    /// Total faces emitted.
    pub n_faces: usize,
    /// Faces with `patch == Some(_)` (physical domain boundary).
    pub n_boundary: usize,
    /// Faces with `patch == None`.
    pub n_interior: usize,
    /// Faces emitted more than once as the *same* `(owner, other, centroid)` —
    /// a genuine duplicate. Keyed on the centroid as well as the cell pair
    /// because `field_amr` legitimately emits one `(owner, other)` pair as
    /// several distinct fine sub-faces.
    pub duplicate_pairs: usize,
    /// The largest number of distinct faces sharing one `(owner, other)` pair.
    /// `1` on a mesh that emits one face per cell pair; `2` or `4` where a mesh
    /// splits a face into fine sub-faces.
    pub max_pair_multiplicity: usize,
    /// Pairs emitted in both `(a, b)` and `(b, a)` orientations.
    pub reversed_pairs: usize,
    /// Faces whose `area_normal` does not point from `owner` toward `other`.
    pub orientation_violations: usize,
    /// Faces whose centroid is not on the owner cell's own bounding surface
    /// (checked only where the mesh reports a cell size; see the callers).
    pub centroid_violations: usize,
    /// `Σ |A_f|` over boundary faces — the domain's wetted surface area.
    pub boundary_area: f64,
    /// `Σ A_f n̂_f` over boundary faces — must vanish for a closed domain.
    pub boundary_closure: [f64; 3],
    /// Faces whose `owner` is not a local cell (must be zero: FIELD's contract
    /// is that `owner` is always a cell this rank owns).
    pub nonlocal_owners: usize,
}

/// Audit a single `for_each_face` pass: uniqueness, orientation, boundary closure.
///
/// `centroid_ok` is an optional per-face predicate the caller supplies when it
/// knows the owner cell's extent (structured and Cartesian meshes do); it is
/// counted into `centroid_violations`.
pub fn face_audit(
    mesh: &dyn FvMesh,
    centroid_ok: Option<&dyn Fn(usize, Vec3, Vec3) -> bool>,
) -> FaceAudit {
    let mut seen: HashMap<(usize, usize, u64, u64, u64), usize> = HashMap::new();
    let mut pair_mult: HashMap<(usize, usize), usize> = HashMap::new();
    let mut a = FaceAudit {
        n_faces: 0,
        n_boundary: 0,
        n_interior: 0,
        duplicate_pairs: 0,
        max_pair_multiplicity: 0,
        reversed_pairs: 0,
        orientation_violations: 0,
        centroid_violations: 0,
        boundary_area: 0.0,
        boundary_closure: [0.0; 3],
        nonlocal_owners: 0,
    };
    mesh.for_each_face(&mut |f| {
        a.n_faces += 1;
        if f.patch.is_some() {
            a.n_boundary += 1;
            a.boundary_area += norm3(f.area_normal);
            for d in 0..3 {
                a.boundary_closure[d] += f.area_normal[d];
            }
        } else {
            a.n_interior += 1;
        }
        if !mesh.is_local_cell(f.owner) {
            a.nonlocal_owners += 1;
        }
        // A face is identified by its cell pair *and* its centroid: that is what
        // makes two fine sub-faces of one coarse interface distinct rather than
        // duplicates. Bit equality is the right comparison because a true
        // duplicate would be produced by the identical arithmetic.
        let key = (
            f.owner,
            f.other,
            f.centroid[0].to_bits(),
            f.centroid[1].to_bits(),
            f.centroid[2].to_bits(),
        );
        *seen.entry(key).or_insert(0) += 1;
        *pair_mult.entry((f.owner, f.other)).or_insert(0) += 1;

        // Orientation: the normal must have a positive component along the
        // owner -> other centroid offset. On a Cartesian coarse/fine face the
        // offset also has transverse components, but `area_normal` is
        // axis-aligned, so the dot product isolates the normal component.
        let co = mesh.cell_centroid(f.owner);
        let ct = mesh.cell_centroid(f.other);
        let d = [ct[0] - co[0], ct[1] - co[1], ct[2] - co[2]];
        if dot3(f.area_normal, d) <= 0.0 {
            a.orientation_violations += 1;
        }
        if let Some(pred) = centroid_ok {
            if !pred(f.owner, f.centroid, f.area_normal) {
                a.centroid_violations += 1;
            }
        }
    });
    for (_, &count) in seen.iter() {
        if count > 1 {
            a.duplicate_pairs += count - 1;
        }
    }
    for (&(o, t), &m) in pair_mult.iter() {
        a.max_pair_multiplicity = a.max_pair_multiplicity.max(m);
        if o < t && pair_mult.contains_key(&(t, o)) {
            a.reversed_pairs += 1;
        }
    }
    a
}

/// Where the face centroid of a coarse/fine face actually sits, measured from
/// the *finer* cell of the pair.
///
/// A correct sub-face centroid is the finer cell's own face centre: offset from
/// the fine cell's centroid by exactly `h_fine / 2` along the face normal and by
/// nothing at all transversely. Both discrepancies are reported separately so a
/// mesh that places the centroid somewhere else — for example at the midpoint of
/// the two *cell* centres — is caught directly from geometry, without going
/// through any operator.
#[derive(Debug, Clone, Copy, Default)]
pub struct JumpFaceProbe {
    /// Number of coarse/fine faces examined.
    pub n_faces: usize,
    /// Worst `|axial offset from the fine centroid − h_fine/2| / h_fine`.
    pub worst_axial_rel: f64,
    /// Worst `|transverse offset from the fine centroid| / h_fine`.
    pub worst_transverse_rel: f64,
    /// Same two quantities for the *same-level* faces, as a control.
    pub same_level_worst_axial_rel: f64,
    /// Transverse control on same-level faces.
    pub same_level_worst_transverse_rel: f64,
    /// Number of same-level faces examined.
    pub n_same_level: usize,
}

/// Measure face-centroid placement against the geometry of the adjacent cells.
///
/// `level` supplies the refinement level. Faces whose two cells share a level
/// are measured from the `owner`; faces across a jump are measured from
/// whichever cell is finer. Meshes that split a same-level face into fine
/// sub-faces (as `field_amr` does) will show a non-zero *same-level* transverse
/// figure by design — that is why the control is reported rather than gated.
pub fn jump_face_probe(mesh: &dyn FvMesh, level: &dyn Fn(usize) -> u8) -> JumpFaceProbe {
    let mut p = JumpFaceProbe::default();
    mesh.for_each_face(&mut |f| {
        let area = norm3(f.area_normal);
        if area <= 0.0 {
            return;
        }
        let axis = (0..3)
            .max_by(|&a, &b| f.area_normal[a].abs().total_cmp(&f.area_normal[b].abs()))
            .unwrap();
        let jump = f.patch.is_none() && level(f.owner) != level(f.other);
        let from = if !jump {
            f.owner
        } else if level(f.owner) > level(f.other) {
            f.owner
        } else {
            f.other
        };
        // The fine cell's extent along the face normal. Its own face carries the
        // cell's full cross-section, so V / A is the extent exactly.
        // Axial extent of `from` along the face normal. A face carrying its
        // cell's full cross-section gives `V / A` exactly, including on a
        // stretched grid. Where a mesh splits a face into sub-faces this
        // over-estimates the extent, which is why the same-level figures are a
        // reported control rather than a gate.
        let h = mesh.cell_volume(from) / area;
        let cc = mesh.cell_centroid(from);
        let off = [
            f.centroid[0] - cc[0],
            f.centroid[1] - cc[1],
            f.centroid[2] - cc[2],
        ];
        let axial = (off[axis].abs() - 0.5 * h).abs() / h;
        let mut trans: f64 = 0.0;
        for d in 0..3 {
            if d != axis {
                trans = trans.max(off[d].abs() / h);
            }
        }
        if jump {
            p.n_faces += 1;
            p.worst_axial_rel = p.worst_axial_rel.max(axial);
            p.worst_transverse_rel = p.worst_transverse_rel.max(trans);
        } else {
            p.n_same_level += 1;
            p.same_level_worst_axial_rel = p.same_level_worst_axial_rel.max(axial);
            p.same_level_worst_transverse_rel = p.same_level_worst_transverse_rel.max(trans);
        }
    });
    p
}

// ---------------------------------------------------------------------------
// 3. Geometric conservation law for a linear vector field
// ---------------------------------------------------------------------------

/// An affine vector field `u(x) = a + B x`, whose divergence is the constant
/// `tr(B)` everywhere — the reference the discrete divergence must reproduce
/// exactly (to round-off) on any consistent finite-volume mesh.
#[derive(Debug, Clone, Copy)]
pub struct LinearField {
    /// Constant part.
    pub a: Vec3,
    /// Gradient matrix, `b[i][j] = ∂u_i/∂x_j`.
    pub b: [[f64; 3]; 3],
}

impl LinearField {
    /// `u(x)`.
    pub fn eval(&self, x: Vec3) -> Vec3 {
        let mut out = self.a;
        for i in 0..3 {
            for j in 0..3 {
                out[i] += self.b[i][j] * x[j];
            }
        }
        out
    }
    /// The exact (constant) divergence `tr(B)`.
    pub fn divergence(&self) -> f64 {
        self.b[0][0] + self.b[1][1] + self.b[2][2]
    }
    /// A uniform (constant) field. Its discrete divergence must be exactly zero
    /// on any mesh whose face areas telescope, *whatever* the face centroids
    /// are — so this separates "the areas are right" from "the sampling point is
    /// right". This is the classic freestream-preservation check.
    pub fn constant() -> Self {
        LinearField { a: [1.3, -0.7, 2.9], b: [[0.0; 3]; 3] }
    }

    /// A deliberately generic field: every `B` entry non-zero so a dropped or
    /// mis-signed transverse face contribution cannot cancel by symmetry.
    pub fn generic() -> Self {
        LinearField {
            a: [0.37, -1.21, 2.05],
            b: [[2.0, 3.0, -1.0], [-0.5, 5.0, 2.5], [1.75, -2.25, 7.0]],
        }
    }
}

/// Discrete face-based divergence, `(1/V_c) Σ_f ± u(x_f)·A_f n̂_f`, for every
/// local cell (zero in ghosts). Boundary faces are included with `u` evaluated
/// analytically at the boundary face centroid, so the result is a pure
/// statement about the mesh's geometry, with no boundary-condition modelling in
/// the way.
pub fn face_divergence(mesh: &dyn FvMesh, u: &dyn Fn(Vec3) -> Vec3) -> Vec<f64> {
    let n = mesh.n_cells_total();
    let mut acc = vec![0.0f64; n];
    mesh.for_each_face(&mut |f| {
        let flux = dot3(u(f.centroid), f.area_normal);
        acc[f.owner] += flux;
        acc[f.other] -= flux;
    });
    for c in 0..n {
        if mesh.is_local_cell(c) {
            acc[c] /= mesh.cell_volume(c);
        } else {
            acc[c] = 0.0;
        }
    }
    acc
}

// ---------------------------------------------------------------------------
// 4. Manufactured trigonometric field for the stage-2 ladder
// ---------------------------------------------------------------------------

/// Wavenumbers of the manufactured field. Deliberately unequal and
/// non-commensurate in pairs so that a directional error cannot cancel.
pub const KVEC: [f64; 3] = [2.0 * PI, 3.0 * PI, 4.0 * PI];

/// Manufactured scalar `φ = sin(k₀x) sin(k₁y) cos(k₂z)`.
pub fn phi(x: Vec3) -> f64 {
    (KVEC[0] * x[0]).sin() * (KVEC[1] * x[1]).sin() * (KVEC[2] * x[2]).cos()
}

/// `∇²φ = -(k₀²+k₁²+k₂²) φ`, in closed form.
pub fn lap_phi(x: Vec3) -> f64 {
    -(KVEC[0] * KVEC[0] + KVEC[1] * KVEC[1] + KVEC[2] * KVEC[2]) * phi(x)
}

/// Manufactured vector field
/// `F = (sin k₀x cos k₁y cos k₂z, cos k₀x sin k₁y cos k₂z, cos k₀x cos k₁y sin k₂z)`.
pub fn vec_f(x: Vec3) -> Vec3 {
    let (s0, c0) = ((KVEC[0] * x[0]).sin(), (KVEC[0] * x[0]).cos());
    let (s1, c1) = ((KVEC[1] * x[1]).sin(), (KVEC[1] * x[1]).cos());
    let (s2, c2) = ((KVEC[2] * x[2]).sin(), (KVEC[2] * x[2]).cos());
    [s0 * c1 * c2, c0 * s1 * c2, c0 * c1 * s2]
}

/// `∇·F = (k₀+k₁+k₂) cos k₀x cos k₁y cos k₂z`, in closed form.
pub fn div_vec_f(x: Vec3) -> f64 {
    (KVEC[0] + KVEC[1] + KVEC[2])
        * (KVEC[0] * x[0]).cos()
        * (KVEC[1] * x[1]).cos()
        * (KVEC[2] * x[2]).cos()
}

// ---------------------------------------------------------------------------
// Error summaries
// ---------------------------------------------------------------------------

/// Volume-weighted error norms over a (possibly masked) set of local cells.
#[derive(Debug, Clone, Copy, Default)]
pub struct Summary {
    /// Number of cells summarised.
    pub count: usize,
    /// `max |e|`.
    pub linf: f64,
    /// Flat index of the cell attaining `linf`.
    pub argmax: usize,
    /// `sqrt(Σ V e² / Σ V)`.
    pub l2: f64,
    /// `Σ V |e| / Σ V`.
    pub l1: f64,
    /// `Σ V` over the summarised cells.
    pub volume: f64,
}

/// Summarise per-cell errors over local cells, optionally restricted to `mask`.
pub fn summarize(mesh: &dyn FvMesh, err: &[f64], mask: Option<&[bool]>) -> Summary {
    let mut s = Summary::default();
    let mut sum_sq = 0.0;
    let mut sum_abs = 0.0;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        if let Some(m) = mask {
            if !m[c] {
                continue;
            }
        }
        let e = err[c].abs();
        let v = mesh.cell_volume(c);
        s.count += 1;
        s.volume += v;
        sum_sq += v * e * e;
        sum_abs += v * e;
        if e > s.linf {
            s.linf = e;
            s.argmax = c;
        }
    }
    if s.volume > 0.0 {
        s.l2 = (sum_sq / s.volume).sqrt();
        s.l1 = sum_abs / s.volume;
    }
    s
}

/// Mark every cell that shares a face with a cell of a different refinement
/// level — i.e. the cells adjacent to a refinement jump, both the coarse side
/// and the fine side. Ghost cells are marked too; `summarize` filters them.
pub fn level_jump_mask(mesh: &dyn FvMesh, level: &dyn Fn(usize) -> u8) -> Vec<bool> {
    let mut mask = vec![false; mesh.n_cells_total()];
    mesh.for_each_face(&mut |f| {
        if f.patch.is_none() && level(f.owner) != level(f.other) {
            mask[f.owner] = true;
            mask[f.other] = true;
        }
    });
    mask
}

/// The complement of a mask over local cells.
pub fn invert_mask(mask: &[bool]) -> Vec<bool> {
    mask.iter().map(|&b| !b).collect()
}

/// Total volume of the local cells.
pub fn total_volume(mesh: &dyn FvMesh) -> f64 {
    (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| mesh.cell_volume(c))
        .sum()
}

/// Count of local cells.
pub fn n_local(mesh: &dyn FvMesh) -> usize {
    (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)).count()
}

/// Minimal JSON emitter — the sweep driver is stdlib-only Python, and pulling
/// `serde_json` in for six flat objects is not worth a dependency.
pub fn json_object(fields: &[(&str, String)]) -> String {
    let body: Vec<String> = fields.iter().map(|(k, v)| format!("  \"{k}\": {v}")).collect();
    format!("{{\n{}\n}}\n", body.join(",\n"))
}

/// Host label and build profile, so a committed JSON says where it came from.
/// The host arrives in `MESH_METRICS_HOST` (the sweep driver sets it) because
/// there is no portable std call for it; the profile is read from the build.
pub fn provenance() -> (String, &'static str) {
    let host = std::env::var("MESH_METRICS_HOST").unwrap_or_else(|_| "unknown".to_string());
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    (host, profile)
}

/// Quote a string for [`json_object`].
pub fn jstr(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Format an f64 for [`json_object`], keeping full round-trip precision and
/// emitting `null` for a non-finite value rather than invalid JSON.
pub fn jf64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.17e}")
    } else {
        "null".to_string()
    }
}
