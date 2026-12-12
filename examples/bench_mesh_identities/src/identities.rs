//! Exact geometric-metric identities for FIELD's finite-volume mesh substrate.
//!
//! Every check in this module is an **exact arithmetic identity**: it holds in
//! closed form, in the continuum, for any mesh made of axis-aligned boxes, so a
//! run either reproduces it to round-off or the mesh's stored metrics are wrong.
//! Nothing here converges, nothing here is fitted, and no check has a band that
//! depends on resolution.
//!
//! The checks are written against [`field_core::FvMesh`] plus a caller-supplied
//! table of **analytic** cell boxes, so one implementation runs on a
//! `UniformMesh`, on a geometrically stretched `UniformMesh`, and on
//! `field_amr`'s 2:1-refined `ForestMesh`. The analytic boxes are built from the
//! mesh *specification* (domain bounds, cell counts, stretch edges, refinement
//! list) and never from the mesh's own metric accessors — that is what makes
//! "stored area equals the exact value" a real comparison rather than a tautology.
//!
//! | id | identity |
//! |---|---|
//! | **I1** | `Σ_f ± A_f n̂_f = 0` over the closed surface of every owned cell. |
//! | **I2** | `V = (1/3) ∮ x·n dA`, evaluated from the *stored* face areas and face centroids. |
//! | **I3** | stored face area and face centroid equal the analytic values of the cell's box; so do `cell_volume`, `cell_centroid` and `spacing`. |
//! | **I4** | the face normal seen by the two cells sharing a face is an exact negation — within a rank, across the ghost layer (cross-rank), and across a 2:1 coarse/fine face. |
//! | **I5** | every metric is invariant under a uniform translation and scales as `λ^1` (centroids), `λ^2` (areas), `λ^3` (volumes) under a uniform dilation. |
//!
//! I4's cross-rank half lives in `main.rs`, because it needs a communicator.

use field_core::{FvMesh, Vec3};
use std::collections::HashMap;

/// A face identified **byte-exactly**: the cell pair plus the raw bits of the
/// two stored vectors. Bit equality is the right comparison for a duplicate —
/// a true duplicate is produced by the identical arithmetic — and raw bits are
/// hashable where `f64` is not.
type ByteKey = (usize, usize, u64, u64, u64, u64, u64, u64);

/// The two views of one unordered cell pair: what the lower-indexed cell sees
/// summed over every record, and what the higher-indexed one sees.
type PairViews = ([f64; 3], [f64; 3]);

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

/// `a - b`, componentwise.
#[inline]
pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Safe relative residual: `|v| / d`, or `|v|` when `d` is not positive.
#[inline]
pub fn rel(v: f64, d: f64) -> f64 {
    if d > 0.0 {
        v.abs() / d
    } else {
        v.abs()
    }
}

// ---------------------------------------------------------------------------
// Reporting
// ---------------------------------------------------------------------------

/// How a reported quantity combines across MPI ranks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Red {
    /// A residual: take the largest value any rank saw, print in exponent form.
    Max,
    /// A count: add the values every rank saw.
    Sum,
    /// An integer that is already a maximum or a mode, not a tally: take the
    /// largest value any rank saw, print as an integer. Reducing one of these
    /// with `Sum` is how a per-rank bound silently turns into `ranks x bound` in
    /// committed evidence.
    MaxInt,
}

/// An ordered, printable bag of named scalars with a per-entry reduction rule.
///
/// Keeping the reduction rule next to the value is what lets the multi-rank path
/// reduce a whole report without a hand-written reduction per field (the exact
/// place an MPI gate silently stops gating a rank).
#[derive(Clone, Default, Debug)]
pub struct Report {
    /// `(key, value, reduction)` in print order.
    pub rows: Vec<(String, f64, Red)>,
}

impl Report {
    /// A new, empty report.
    pub fn new() -> Self {
        Report { rows: Vec::new() }
    }

    /// Record a residual (reduced with `max` across ranks).
    pub fn max(&mut self, key: &str, v: f64) {
        self.rows.push((key.to_string(), v, Red::Max));
    }

    /// Record a count (reduced with `sum` across ranks).
    pub fn count(&mut self, key: &str, v: usize) {
        self.rows.push((key.to_string(), v as f64, Red::Sum));
    }

    /// Record an integer bound or mode (reduced with `max` across ranks).
    pub fn bound(&mut self, key: &str, v: usize) {
        self.rows.push((key.to_string(), v as f64, Red::MaxInt));
    }

    /// Append another report's rows.
    pub fn extend(&mut self, other: Report) {
        self.rows.extend(other.rows);
    }

    /// One `key=value` line, counts as integers and residuals in exponent form.
    pub fn line(&self, prefix: &str, tags: &str) -> String {
        let mut s = String::new();
        s.push_str(prefix);
        s.push(' ');
        s.push_str(tags);
        for (k, v, red) in &self.rows {
            match red {
                Red::Sum | Red::MaxInt => s.push_str(&format!(" {k}={v:.0}")),
                Red::Max => s.push_str(&format!(" {k}={v:.12e}")),
            }
        }
        s
    }
}

/// Running maximum of a residual, with the number of samples that fed it.
#[derive(Clone, Copy, Default, Debug)]
pub struct Acc {
    /// Number of samples.
    pub n: usize,
    /// Largest sample.
    pub max: f64,
}

impl Acc {
    /// Fold one sample in.
    #[inline]
    pub fn add(&mut self, v: f64) {
        self.n += 1;
        if v > self.max {
            self.max = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Analytic geometry
// ---------------------------------------------------------------------------

/// The analytic, closed-form axis-aligned box of one cell.
///
/// Built from the mesh specification, never from the mesh. All three families
/// FIELD can build on a Cartesian substrate produce exactly this shape, which is
/// why one comparison covers all of them.
#[derive(Clone, Copy, Debug)]
pub struct CellBox {
    /// Exact geometric centre.
    pub center: Vec3,
    /// Exact extents along x, y, z.
    pub size: Vec3,
    /// Refinement level (0 everywhere but on an AMR mesh).
    pub level: u8,
    /// Whether this cell is a ghost/halo cell rather than an owned cell.
    pub ghost: bool,
}

impl CellBox {
    /// Exact volume `dx·dy·dz`.
    pub fn volume(&self) -> f64 {
        self.size[0] * self.size[1] * self.size[2]
    }

    /// Exact area of the two sides normal to `axis`.
    pub fn side_area(&self, axis: usize) -> f64 {
        self.size[(axis + 1) % 3] * self.size[(axis + 2) % 3]
    }

    /// Exact centroid of the side normal to `axis`, on the high side if `hi`.
    pub fn side_centroid(&self, axis: usize, hi: bool) -> Vec3 {
        let mut c = self.center;
        c[axis] += if hi { 0.5 } else { -0.5 } * self.size[axis];
        c
    }

    /// Box diagonal — the natural length scale for a centroid residual.
    pub fn diag(&self) -> f64 {
        norm3(self.size)
    }
}

// ---------------------------------------------------------------------------
// Face harvest
// ---------------------------------------------------------------------------

/// One record from a single `for_each_face` pass, with its axis resolved.
#[derive(Clone, Copy, Debug)]
pub struct FaceRec {
    /// Owning cell index.
    pub owner: usize,
    /// The other cell index (interior, halo, or boundary ghost).
    pub other: usize,
    /// Stored area-weighted normal, `owner` → `other`.
    pub area_normal: Vec3,
    /// Stored face centroid.
    pub centroid: Vec3,
    /// `Some(side)` on a physical domain boundary.
    pub patch: Option<u32>,
    /// Axis the normal is (nominally) aligned with: the largest `|component|`.
    pub axis: usize,
    /// Whether the normal points along `+axis` as seen from `owner`.
    pub hi: bool,
    /// `|area_normal[axis]|` — the stored face area, if the normal is axis-aligned.
    pub area: f64,
    /// The largest `|component|` on a *non*-`axis` direction: must be 0 for a
    /// Cartesian mesh, and is reported so "axis-aligned" is measured, not assumed.
    pub off_axis: f64,
}

/// One `for_each_face` pass, materialised in emission order.
///
/// Emission order matters: [`transform_check`] compares two meshes record by
/// record, which is only meaningful because both implementations enumerate
/// deterministically.
pub fn harvest(mesh: &dyn FvMesh) -> Vec<FaceRec> {
    let mut out = Vec::new();
    mesh.for_each_face(&mut |f| {
        let mut axis = 0usize;
        for d in 1..3 {
            if f.area_normal[d].abs() > f.area_normal[axis].abs() {
                axis = d;
            }
        }
        let mut off_axis = 0.0f64;
        for (d, &an) in f.area_normal.iter().enumerate() {
            if d != axis {
                off_axis = off_axis.max(an.abs());
            }
        }
        out.push(FaceRec {
            owner: f.owner,
            other: f.other,
            area_normal: f.area_normal,
            centroid: f.centroid,
            patch: f.patch,
            axis,
            hi: f.area_normal[axis] > 0.0,
            area: f.area_normal[axis].abs(),
            off_axis,
        });
    });
    out
}

// ---------------------------------------------------------------------------
// I1 + I2 — closed-cell closure and the divergence-theorem volume
// ---------------------------------------------------------------------------

/// **I1** (closed-cell face-area closure) and **I2** (divergence-theorem volume).
///
/// I1: for every owned cell, `Σ_f s_f A_f n̂_f` over the faces touching it must
/// be the zero vector, where `s_f = +1` when the cell is the face's `owner` and
/// `-1` when it is the `other`. Reported as `|Σ| / Σ A_f`, dimensionless, so one
/// band covers every resolution and every mesh family. If this fails, every
/// finite-volume flux divergence built on these faces carries an O(1) error that
/// refinement never removes.
///
/// I2: the divergence theorem applied to `x` gives `∮ x·n dA = 3V`, so
/// `V = (1/3) Σ_f s_f (x_f · A_f n̂_f)` using the *stored* face centroids and
/// areas. This is the one identity that reads the face **centroid**, so it is the
/// check that separates "the areas telescope" from "the face is sampled in the
/// wrong place" — and the only reason it is exact for a box is that the face
/// centroid is the area-weighted mean of the face, which is precisely the claim.
///
/// Two normalisations are reported, both pre-registered:
/// - `i2_cond` divides by `(1/3) Σ_f |x_f · A_f n̂_f|`, the sum of the term
///   magnitudes the identity cancels. This is the honest, condition-aware
///   residual: the identity is origin-independent in exact arithmetic but its
///   floating-point cancellation is not, so a domain far from the origin
///   *must* lose digits for reasons that have nothing to do with the mesh.
/// - `i2_rel` divides by the cell volume. That is the figure a solver feels and
///   the one a real defect is O(1) in — it is gated against the *defect* band,
///   not the round-off band, for exactly the reason above.
// Explicit `0..3` axis loops and `0..n_cells` index loops read as the geometry
// they are, and several of them index two or three parallel arrays at once, which
// `enumerate` cannot express without a zip chain that obscures the arithmetic.
#[allow(clippy::needless_range_loop)]
pub fn closure_and_volume(mesh: &dyn FvMesh, faces: &[FaceRec]) -> Report {
    let n = mesh.n_cells_total();
    let mut sum = vec![[0.0f64; 3]; n];
    let mut area = vec![0.0f64; n];
    let mut vdiv = vec![0.0f64; n];
    let mut vmag = vec![0.0f64; n];
    let mut nface = vec![0usize; n];

    for f in faces {
        let a = norm3(f.area_normal);
        let xn = dot3(f.centroid, f.area_normal);
        for d in 0..3 {
            sum[f.owner][d] += f.area_normal[d];
            sum[f.other][d] -= f.area_normal[d];
        }
        area[f.owner] += a;
        area[f.other] += a;
        vdiv[f.owner] += xn;
        vdiv[f.other] -= xn;
        vmag[f.owner] += xn.abs();
        vmag[f.other] += xn.abs();
        nface[f.owner] += 1;
        nface[f.other] += 1;
    }

    let mut i1 = Acc::default();
    let mut cond = Acc::default();
    let mut plain = Acc::default();
    let mut owned = 0usize;
    let mut faceless = 0usize;
    for c in 0..n {
        if !mesh.is_local_cell(c) {
            continue;
        }
        owned += 1;
        if nface[c] == 0 {
            faceless += 1;
            continue;
        }
        i1.add(rel(norm3(sum[c]), area[c]));
        let v = mesh.cell_volume(c);
        let err = (vdiv[c] / 3.0 - v).abs();
        cond.add(rel(err, vmag[c] / 3.0));
        plain.add(rel(err, v));
    }

    let mut r = Report::new();
    r.count("cells_owned", owned);
    r.count("cells_faceless", faceless);
    r.count("faces", faces.len());
    r.max("i1_closure", i1.max);
    r.max("i2_cond", cond.max);
    r.max("i2_rel", plain.max);
    r
}

// ---------------------------------------------------------------------------
// I3 — stored metrics against the analytic box
// ---------------------------------------------------------------------------

/// **I3**: the stored metrics equal the analytic values of the cell's box.
///
/// Four comparisons, all against [`CellBox`] values derived from the mesh
/// specification alone:
///
/// 1. `cell_volume` and `cell_centroid` (`i3_vol`, `i3_cellcent`).
/// 2. **Per side, aggregated** (`i3_area_*`, `i3_cent_*`): for each cell and each
///    of its six sides, the stored face areas on that side must sum to the box's
///    exact side area, and the *area-weighted mean* of the stored face centroids
///    on that side must be the box's exact side centroid. Aggregating is what
///    makes the check mesh-shape-agnostic: a mesh is free to split one side into
///    sub-faces (`field_amr` does, at every face), and the aggregate is the
///    quantity every face-based flux integral actually consumes.
/// 3. The same, split by whether the side touches a **refinement jump**
///    (`i3_cent_jump` vs `i3_cent_flat`), so an AMR coarse/fine defect cannot
///    hide inside a global maximum, and so a failure is localised without a
///    second run.
/// 4. **Per face, un-aggregated** (`i3_face_area`, `i3_face_cent`), reported as a
///    *diagnostic*, not gated: it is the full-side comparison, so a mesh that
///    emits sub-faces fails it by construction. `i3_subfaces` counts the records
///    whose area is less than the owner's full side area, which is how a reader
///    tells the two conventions apart.
///
/// `i3_offaxis` is the largest non-axis normal component seen, in area units
/// relative to the face area: all three families must be exactly 0.
///
/// **Normalisation.** `i3_cent_local` and `i3_cent_ghost` are relative to the
/// *domain* diagonal — the floating-point noise floor of a coordinate — and are
/// what the fixed round-off band is stated against. `i3_cent_flat` and
/// `i3_cent_jump` are relative to the *cell* diagonal — the magnitude a flux
/// actually feels — and are what the defect band is stated against. The same
/// residual is reported both ways on purpose; see the band table in README.md.
#[allow(clippy::needless_range_loop)]
pub fn stored_vs_analytic(
    mesh: &dyn FvMesh,
    faces: &[FaceRec],
    boxes: &[Option<CellBox>],
    levels: &[u8],
    domain: f64,
) -> Report {
    let n = mesh.n_cells_total();
    // Per (cell, side) aggregate: side index = axis*2 + hi.
    let mut side_area = vec![0.0f64; 6 * n];
    let mut side_wc = vec![[0.0f64; 3]; 6 * n];
    let mut side_jump = vec![false; 6 * n];
    let mut side_recs = vec![0usize; 6 * n];

    let mut offaxis = Acc::default();
    let mut face_area = Acc::default();
    let mut face_cent = Acc::default();
    let mut face_cent_dom = Acc::default();
    let mut subfaces = 0usize;

    for f in faces {
        offaxis.add(rel(f.off_axis, f.area));
        let jump = f.patch.is_none() && levels[f.owner] != levels[f.other];

        for (cell, hi) in [(f.owner, f.hi), (f.other, !f.hi)] {
            let s = 6 * cell + 2 * f.axis + usize::from(hi);
            side_area[s] += f.area;
            for d in 0..3 {
                side_wc[s][d] += f.area * f.centroid[d];
            }
            side_recs[s] += 1;
            side_jump[s] |= jump;
        }

        // Un-aggregated diagnostic, measured from the owner.
        if let Some(b) = boxes[f.owner] {
            let a_exact = b.side_area(f.axis);
            face_area.add(rel(f.area - a_exact, a_exact));
            if f.area < a_exact * (1.0 - 1e-9) {
                subfaces += 1;
            }
            let c_exact = b.side_centroid(f.axis, f.hi);
            face_cent.add(rel(norm3(sub3(f.centroid, c_exact)), b.diag()));
            face_cent_dom.add(rel(norm3(sub3(f.centroid, c_exact)), domain));
        }
    }

    let mut vol = Acc::default();
    let mut cellcent = Acc::default();
    let mut area_local = Acc::default();
    let mut area_ghost = Acc::default();
    let mut cent_local = Acc::default();
    let mut cent_ghost = Acc::default();
    let mut cent_jump = Acc::default();
    let mut cent_flat = Acc::default();
    let mut missing = 0usize;
    let mut no_box = 0usize;

    for c in 0..n {
        let Some(b) = boxes[c] else {
            no_box += 1;
            continue;
        };
        vol.add(rel(mesh.cell_volume(c) - b.volume(), b.volume()));
        cellcent.add(rel(norm3(sub3(mesh.cell_centroid(c), b.center)), domain));
        let owned = mesh.is_local_cell(c);
        for axis in 0..3 {
            for hi in [false, true] {
                let s = 6 * c + 2 * axis + usize::from(hi);
                if side_recs[s] == 0 {
                    // Every side of an owned cell must carry at least one face
                    // record, or the control volume is not closed at all.
                    if owned {
                        missing += 1;
                    }
                    continue;
                }
                let a = side_area[s];
                let a_exact = b.side_area(axis);
                let ar = rel(a - a_exact, a_exact);
                let mean = [side_wc[s][0] / a, side_wc[s][1] / a, side_wc[s][2] / a];
                let dev = norm3(sub3(mean, b.side_centroid(axis, hi)));
                // Two normalisations, two different questions. Dividing by the
                // *domain* diagonal gives the floating-point noise floor, which
                // is set by the magnitude of the coordinates, so it is the figure
                // a fixed round-off band can be stated against. Dividing by the
                // *cell* diagonal gives the magnitude a solver would feel, which
                // is the figure a real defect is O(1) in. Neither alone is
                // honest: a cell-relative round-off band silently widens as the
                // domain moves away from the origin, and a domain-relative defect
                // band silently narrows as the mesh is refined.
                let cr_dom = rel(dev, domain);
                let cr_cell = rel(dev, b.diag());
                if owned {
                    area_local.add(ar);
                    cent_local.add(cr_dom);
                } else {
                    area_ghost.add(ar);
                    cent_ghost.add(cr_dom);
                }
                if side_jump[s] {
                    cent_jump.add(cr_cell);
                } else {
                    cent_flat.add(cr_cell);
                }
            }
        }
    }

    let mut r = Report::new();
    r.count("cells_no_box", no_box);
    r.max("i3_vol", vol.max);
    r.max("i3_cellcent", cellcent.max);
    r.max("i3_area_local", area_local.max);
    r.max("i3_area_ghost", area_ghost.max);
    r.max("i3_cent_local", cent_local.max);
    r.max("i3_cent_ghost", cent_ghost.max);
    r.max("i3_cent_flat", cent_flat.max);
    r.max("i3_cent_jump", cent_jump.max);
    r.count("i3_jump_sides", cent_jump.n);
    r.count("i3_missing_sides", missing);
    r.max("i3_offaxis", offaxis.max);
    r.max("i3_face_area", face_area.max);
    r.max("i3_face_cent", face_cent.max);
    r.max("i3_face_cent_dom", face_cent_dom.max);
    r.count("i3_subfaces", subfaces);
    r
}

// ---------------------------------------------------------------------------
// I4, within-rank half — orientation and uniqueness of the face records
// ---------------------------------------------------------------------------

/// **I4, within a rank**: the normals the two cells of a face see are exact
/// negations, and nothing in the face list can make that accidentally true.
///
/// FIELD's model is one record per face, consumed `+area_normal` by `owner` and
/// `-area_normal` by `other`, so *within a rank* the negation is structural. What
/// is therefore worth gating is everything that would break it:
///
/// - `i4_reversed`: a cell pair emitted in **both** orientations, `(a,b)` and
///   `(b,a)`. Those two records would add instead of cancelling, so the pair's
///   normals would no longer be antisymmetric. Must be 0.
/// - `i4_pair_antisym`: the exact, bitwise statement, aggregated over every
///   record of an unordered cell pair — `Σ(from a) + Σ(from b) == 0.0`, no
///   tolerance. Must be 0 violations. Structural, and reported so that a future
///   mesh that *does* store two normals per face is caught here rather than in a
///   solver.
/// - `i4_nonlocal_owners`: FIELD's contract is that `owner` is always a cell this
///   rank owns. A ghost owner would scatter a flux into a cell nobody reduces.
/// - `i4_bytedups`: records that are byte-identical in `(owner, other, centroid,
///   area_normal)`. These do **not** break any identity in this file — the areas
///   still telescope — but they violate the documented "visit every face exactly
///   once" contract, so the count is reported and gated against its pinned value.
/// - `i4_pair_mult`: the largest number of records sharing one `(owner, other)`
///   pair. `1` for a mesh that emits one face per cell pair, `>1` for one that
///   splits faces into sub-faces.
pub fn pair_orientation(mesh: &dyn FvMesh, faces: &[FaceRec]) -> Report {
    let mut bytekey: HashMap<ByteKey, usize> = HashMap::new();
    let mut pair_mult: HashMap<(usize, usize), usize> = HashMap::new();
    let mut pair_sum: HashMap<(usize, usize), PairViews> = HashMap::new();

    let mut nonlocal_owners = 0usize;
    let mut boundary = 0usize;
    let mut orientation_bad = 0usize;

    for f in faces {
        if !mesh.is_local_cell(f.owner) {
            nonlocal_owners += 1;
        }
        if f.patch.is_some() {
            boundary += 1;
        }
        // The normal must point from `owner` toward `other`. On a coarse/fine
        // face the centre-to-centre offset also has transverse components, but
        // `area_normal` is axis-aligned, so the dot product isolates the normal.
        let d = sub3(mesh.cell_centroid(f.other), mesh.cell_centroid(f.owner));
        if dot3(f.area_normal, d) <= 0.0 {
            orientation_bad += 1;
        }

        *bytekey
            .entry((
                f.owner,
                f.other,
                f.centroid[0].to_bits(),
                f.centroid[1].to_bits(),
                f.centroid[2].to_bits(),
                f.area_normal[0].to_bits(),
                f.area_normal[1].to_bits(),
                f.area_normal[2].to_bits(),
            ))
            .or_insert(0) += 1;
        *pair_mult.entry((f.owner, f.other)).or_insert(0) += 1;

        // Accumulate the *unordered* pair's two views separately: what the
        // lower-indexed cell of the pair sees, and what the higher-indexed one
        // sees. Exact negation makes their sum 0.0 bit for bit, so the
        // comparison below needs no tolerance at all.
        let lo = f.owner.min(f.other);
        let hi_c = f.owner.max(f.other);
        let e = pair_sum.entry((lo, hi_c)).or_insert(([0.0; 3], [0.0; 3]));
        for d in 0..3 {
            if f.owner == lo {
                e.0[d] += f.area_normal[d];
                e.1[d] -= f.area_normal[d];
            } else {
                e.0[d] -= f.area_normal[d];
                e.1[d] += f.area_normal[d];
            }
        }
    }

    let mut bytedups = 0usize;
    for &c in bytekey.values() {
        if c > 1 {
            bytedups += c - 1;
        }
    }
    let mut reversed = 0usize;
    let mut mult = 0usize;
    for (&(o, t), &m) in pair_mult.iter() {
        mult = mult.max(m);
        if o < t && pair_mult.contains_key(&(t, o)) {
            reversed += 1;
        }
    }
    let antisym_bad = pair_sum
        .values()
        .filter(|(a, b)| (0..3).any(|d| a[d] + b[d] != 0.0))
        .count();

    let mut r = Report::new();
    r.count("faces_boundary", boundary);
    r.count("i4_reversed", reversed);
    r.count("i4_pair_antisym", antisym_bad);
    r.count("i4_nonlocal_owners", nonlocal_owners);
    r.count("i4_orientation", orientation_bad);
    r.count("i4_bytedups", bytedups);
    r.bound("i4_pair_mult", mult);
    r
}

fn reflux_key(coarse: usize, fine: usize, normal: Vec3, centroid: Vec3) -> ByteKey {
    // Reversing an axis-aligned normal can flip the sign of transverse zeros.
    let [x, y, z] = normal.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
    let [cx, cy, cz] = centroid.map(f64::to_bits);
    (coarse, fine, x, y, z, cx, cy, cz)
}

/// **I4, coarse/fine half**: the 2:1 interface is exactly antisymmetric, and the
/// reflux enumeration agrees with the face enumeration.
///
/// At a 2:1 face a coarse cell's side abuts four fine sub-faces. The identity is
/// that the coarse side's *total* stored area-normal and the four fine cells'
/// *total* stored area-normals are exact negations — i.e. the sub-faces telescope
/// to the coarse side with no area lost and no sign flipped. `i4cf_telescope`
/// compares the stored total against the **analytic** coarse side area, which is
/// the half of the statement that is not structural.
///
/// `i4cf_reflux_*` cross-checks the two independent read paths an AMR solver has
/// onto the same interfaces: the jump faces found in `for_each_face`, and
/// `AdaptiveMesh::for_each_coarse_fine_face`. They must be the same multiset of
/// `(coarse, fine, coarse_to_fine_normal, centroid)`, with `cell_level(coarse) <
/// cell_level(fine)`.
pub fn coarse_fine(
    faces: &[FaceRec],
    boxes: &[Option<CellBox>],
    levels: &[u8],
    reflux: &[(usize, usize, Vec3, Vec3)],
) -> Report {
    // Group the jump faces by (coarse cell, side).
    type Key = (usize, usize, bool);
    let mut groups: HashMap<Key, ([f64; 3], [f64; 3], usize)> = HashMap::new();
    let mut jump_faces = 0usize;
    let mut from_faces: HashMap<ByteKey, usize> = HashMap::new();

    for f in faces {
        if f.patch.is_some() || levels[f.owner] == levels[f.other] {
            continue;
        }
        jump_faces += 1;
        let (coarse, fine) = if levels[f.owner] < levels[f.other] {
            (f.owner, f.other)
        } else {
            (f.other, f.owner)
        };
        // Side as seen from the coarse cell.
        let hi_coarse = if coarse == f.owner { f.hi } else { !f.hi };
        let e = groups
            .entry((coarse, f.axis, hi_coarse))
            .or_insert(([0.0; 3], [0.0; 3], 0));
        for d in 0..3 {
            // Coarse-side view.
            e.0[d] += if coarse == f.owner {
                f.area_normal[d]
            } else {
                -f.area_normal[d]
            };
            // Fine-side view.
            e.1[d] += if fine == f.owner {
                f.area_normal[d]
            } else {
                -f.area_normal[d]
            };
        }
        e.2 += 1;
        let normal = if coarse == f.owner {
            f.area_normal
        } else {
            f.area_normal.map(|x| -x)
        };
        *from_faces
            .entry(reflux_key(coarse, fine, normal, f.centroid))
            .or_insert(0) += 1;
    }

    let mut antisym_bad = 0usize;
    let mut telescope = Acc::default();
    let mut subface_count = HashMap::new();
    for (&(coarse, axis, _hi), &(cv, fv, nrec)) in groups.iter() {
        // Exact negation of the two aggregated views, bitwise.
        for d in 0..3 {
            if cv[d] + fv[d] != 0.0 {
                antisym_bad += 1;
                break;
            }
        }
        if let Some(b) = boxes[coarse] {
            let a_exact = b.side_area(axis);
            telescope.add(rel(norm3(cv) - a_exact, a_exact));
        }
        *subface_count.entry(nrec).or_insert(0usize) += 1;
    }

    let mut reflux_level_bad = 0usize;
    let mut from_reflux: HashMap<ByteKey, usize> = HashMap::new();
    for &(coarse, fine, an, ct) in reflux {
        if levels[coarse] >= levels[fine] {
            reflux_level_bad += 1;
        }
        *from_reflux
            .entry(reflux_key(coarse, fine, an, ct))
            .or_insert(0) += 1;
    }
    let mut missing = 0usize;
    for (k, &c) in from_faces.iter() {
        let got = from_reflux.get(k).copied().unwrap_or(0);
        if got < c {
            missing += c - got;
        }
    }
    let mut extra = 0usize;
    for (k, &c) in from_reflux.iter() {
        let got = from_faces.get(k).copied().unwrap_or(0);
        if got < c {
            extra += c - got;
        }
    }
    // The modal number of sub-faces per coarse/fine side (4 for a 2:1 Cartesian
    // interface). Reported so a degenerate grouping cannot pass unnoticed.
    let modal = subface_count
        .iter()
        .max_by_key(|&(_, &c)| c)
        .map(|(&k, _)| k)
        .unwrap_or(0);

    let mut r = Report::new();
    r.count("i4cf_jump_faces", jump_faces);
    r.count("i4cf_jump_sides", groups.len());
    r.bound("i4cf_subfaces_modal", modal);
    r.count("i4cf_antisym", antisym_bad);
    r.max("i4cf_telescope", telescope.max);
    r.count("i4cf_reflux_faces", reflux.len());
    r.count("i4cf_reflux_missing", missing);
    r.count("i4cf_reflux_extra", extra);
    r.count("i4cf_reflux_level", reflux_level_bad);
    r
}

// ---------------------------------------------------------------------------
// I5 — translation invariance and dilation scaling
// ---------------------------------------------------------------------------

/// **I5**: `x -> s·x + t` must move every metric by exactly the right power of `s`.
///
/// `base` and `moved` are two independently built meshes whose specifications
/// differ only by the map `x -> s·x + t`. Every stored metric then has a
/// predicted value, and the prediction is exact:
///
/// | metric | predicted |
/// |---|---|
/// | `cell_volume` | `s³ · base` |
/// | `cell_centroid` | `s · base + t` |
/// | `area_normal` (hence face area) | `s² · base` |
/// | face `centroid` | `s · base + t` |
/// | cell and face **counts**, and the face **emission order** | identical |
///
/// A mesh that stored a spacing, an area, or a centroid from anything other than
/// its own geometry — a hard-coded unit assumption, a dimensionally wrong
/// product, a centroid taken as a midpoint of indices rather than of coordinates
/// — fails at least one row. Residuals are relative to the *predicted* value, and
/// centroid residuals are relative to the moved domain's diagonal, so the figures
/// are dimensionless and comparable across `s`.
pub fn transform_check(
    base: &dyn FvMesh,
    fbase: &[FaceRec],
    moved: &dyn FvMesh,
    fmoved: &[FaceRec],
    s: f64,
    t: Vec3,
    length: f64,
) -> Report {
    let mut r = Report::new();
    let cells_differ = usize::from(base.n_cells_total() != moved.n_cells_total());
    let faces_differ = usize::from(fbase.len() != fmoved.len());
    r.count("i5_cellcount", cells_differ);
    r.count("i5_facecount", faces_differ);

    let mut vol = Acc::default();
    let mut cent = Acc::default();
    let mut owned_differ = 0usize;
    if cells_differ == 0 {
        let s3 = s * s * s;
        for c in 0..base.n_cells_total() {
            if base.is_local_cell(c) != moved.is_local_cell(c) {
                owned_differ += 1;
            }
            let pred = s3 * base.cell_volume(c);
            vol.add(rel(moved.cell_volume(c) - pred, pred));
            let cb = base.cell_centroid(c);
            let pc = [s * cb[0] + t[0], s * cb[1] + t[1], s * cb[2] + t[2]];
            cent.add(rel(norm3(sub3(moved.cell_centroid(c), pc)), s * length));
        }
    }
    r.count("i5_owned_differ", owned_differ);
    r.max("i5_vol", vol.max);
    r.max("i5_cellcent", cent.max);

    let mut normal = Acc::default();
    let mut fcent = Acc::default();
    let mut topo = 0usize;
    if faces_differ == 0 {
        let s2 = s * s;
        for (a, b) in fbase.iter().zip(fmoved.iter()) {
            if a.owner != b.owner || a.other != b.other || a.patch != b.patch {
                topo += 1;
            }
            let scale = s2 * norm3(a.area_normal);
            let mut worst = 0.0f64;
            for d in 0..3 {
                worst = worst.max(rel(b.area_normal[d] - s2 * a.area_normal[d], scale));
            }
            normal.add(worst);
            let pc = [
                s * a.centroid[0] + t[0],
                s * a.centroid[1] + t[1],
                s * a.centroid[2] + t[2],
            ];
            fcent.add(rel(norm3(sub3(b.centroid, pc)), s * length));
        }
    }
    r.count("i5_face_topology", topo);
    r.max("i5_normal", normal.max);
    r.max("i5_facecent", fcent.max);
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflux_checks_oriented_geometry_and_multiplicity() {
        let centroid = [0.5, 0.25, 0.25];
        let face = FaceRec {
            owner: 1,
            other: 0,
            area_normal: [0.25, 0.0, -0.0],
            centroid,
            patch: None,
            axis: 0,
            hi: true,
            area: 0.25,
            off_axis: 0.0,
        };
        let good = (0, 1, [-0.25, 0.0, 0.0], centroid);
        let check = |records: &[(usize, usize, Vec3, Vec3)], missing, extra| {
            let report = coarse_fine(&[face], &[None; 2], &[0, 1], records);
            for (key, expected) in [
                ("i4cf_reflux_missing", missing),
                ("i4cf_reflux_extra", extra),
            ] {
                let row = report.rows.iter().find(|r| r.0 == key).unwrap();
                assert_eq!(row.1, expected, "{key}");
            }
        };
        check(&[good], 0.0, 0.0);
        check(&[], 1.0, 0.0);
        check(&[good, good], 0.0, 1.0);
        check(&[(0, 1, face.area_normal, centroid)], 1.0, 1.0);
        let mut shifted = good;
        shifted.3[1] = f64::from_bits(centroid[1].to_bits() + 1);
        check(&[shifted], 1.0, 1.0);
    }
}
