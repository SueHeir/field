//! `field_amr` — a block-adaptive [`ForestMesh`] for the FIELD substrate.
//!
//! This is the M2 AMR branch FIELD was designed for: `FvMesh` made the physics
//! mesh-shape-agnostic, and [`field_core::AdaptiveMesh`] reserved the read-side
//! contract for refinement. `ForestMesh` is a block-refined Cartesian mesh — a
//! coarse base grid where selected interior cells are split into a uniform
//! `2^d × 2^d × 2^d` block of leaves, for any per-cell depth `d` — that
//! implements `FvMesh + AdaptiveMesh`, so the existing inviscid solver runs on
//! it unchanged. Two levels ([`ForestConfig`], `d = 1` everywhere it refines) is
//! the common case; [`ForestSpec`] expresses the general one, including a
//! deliberately **unbalanced** jump (a `d = 2` cell against a `d = 0`
//! neighbour is a 4:1 interface).
//!
//! ## Conservation across the coarse/fine interface
//!
//! The subtle part of AMR is the coarse/fine flux interface: a coarse cell's face
//! abuts several smaller fine faces, and naive independent fluxes are
//! non-conservative (the classic "refluxing" problem). `ForestMesh` sidesteps the
//! separate reflux pass: [`for_each_face`](field_core::FvMesh::for_each_face)
//! emits **one face per fine sub-interface** across a refinement jump, so a
//! coarse cell's refined side arrives as its fine sub-faces — four of them
//! across a 2:1 jump, sixteen across a 4:1 one. The solver's two-sided scatter
//! then sums the fine-face fluxes into the coarse owner automatically —
//! conservative by construction.
//!
//! Everywhere else — a same-level interface at any level — exactly **one**
//! record is emitted, carrying the full shared side. That is the `FvMesh`
//! contract ("visit every face exactly once") and it is what makes a face count,
//! a per-face limiter, a face-indexed array or a write-rather-than-accumulate
//! scheme correct on this mesh. In every case the emitted face is the *shared
//! side of the finer of the two leaves*, and its stored `centroid` is that
//! side's true geometric centre.
//!
//! ### The emit-once rule, stated once
//!
//! Faces are discovered by walking the **finest** slot grid: one slot per
//! `2^lmax`-refined cell, where `lmax` is the deepest refinement anywhere in the
//! mesh. A leaf at level `l` covers a `(2^(lmax-l))³` block of slots. The face
//! between two adjacent leaves is the finer leaf's side, so it is reachable from
//! `(2^(lmax-l_fine))²` distinct transverse slot pairs — and the rule is:
//!
//! > **emit only from the lowest slot pair covering the face.**
//!
//! Because slot blocks are dyadic and aligned, "lowest" is exactly
//! `slot % 2^(lmax-l_fine) == 0` on both transverse axes. This used to be
//! written as "skip unless both leaves are level 0 and both transverse slot
//! indices are even", which is the *same predicate* only when `lmax == 1` — i.e.
//! it was correct by accident, for as long as this mesh was two-level. At
//! `lmax = 2` it dropped three quarters of every level-0/level-0 face (the test
//! for level 0 fired, but `% 2` is not `% 4`) and emitted every level-1/level-1
//! face four times over (the test for level 0 did not fire at all), so a
//! three-level forest closed neither `Σ A n̂ = 0` nor "every face once".
//!
//! **What that buys you, and what it does not, measured.** The emission above
//! makes the *interior* face list telescope exactly: the discrete divergence
//! identity `Δ(Σ_c V_c U_c) + ∮ F·dA dt = 0` holds to round-off over a
//! multi-hundred-step ladder of a strong blast driven across a 2:1 jump
//! (`examples/bench_amr_conservation`, `div_resid`). It is **not**, on its own,
//! enough for a conservative *simulation*, and this crate shipped a defect that
//! proved it: the ghost band did not mirror refinement, so a refined coarse cell
//! at a domain or rank boundary presented 4 fine sub-faces against a single
//! coarse ghost cell. [`field_core::Face`]'s contract gives each boundary face
//! its own ghost to fill, so four owners writing one slot meant three of them
//! read a neighbour state belonging to a different cell: a slip wall then passed
//! a nonzero mass and energy flux and a closed box stopped conserving
//! (`dev_field_efvm`'s Sedov blast gained **3.2e-2** of total energy over 2657
//! steps while the same mesh with nothing refined held **1.4e-13**). The ghost
//! band now mirrors refinement, which restores the one-ghost-per-boundary-face
//! contract; the unit test `every_boundary_ghost_serves_exactly_one_owner` and
//! the benchmark's `audit_aliased_ghosts` both gate it.
//!
//! So: conservation of the *interior* flux assembly is by construction, and is
//! gated. Conservation of a whole run additionally needs the ghost layer to be
//! level-matched, which is now true by construction too, and separately gated.
//!
//! This is a pure-Rust, single-rank demonstration of the AMR architecture (no
//! p4est, no MPI, no dynamic regridding yet) — enough to prove the substrate
//! contract carries adaptive meshes and that the unchanged physics conserves
//! across refinement boundaries.
//!
//! ## Known costs and limits
//!
//! - A mirrored ghost cell is split the full `2x2x2` so leaf volumes keep tiling
//!   the base grid; the 4 children facing away from the interior are never
//!   referenced by a face. On a quasi-2D configuration (`ncz == 1`, where *every*
//!   refined cell is a z-boundary cell) that roughly doubles the leaf count.

#![warn(missing_docs)]

// `ForestMesh` is intentionally NOT a `StructuredMesh` (no global i,j,k):
// structured-only physics (viscous, IBM) stays on `UniformMesh`; the inviscid
// solver runs here through the generic `FvMesh` path.
use field_core::{
    AdaptiveMesh, CoarseFineFace, Face, FvMesh, GeometryRevision, GeometryRevisionCounter,
    HaloPlan, Vec3,
};

/// Build spec for a two-level [`ForestMesh`]: a coarse base grid plus the
/// interior coarse cells (0-based interior indices) to refine `2×2×2`.
///
/// This is the convenience face of [`ForestSpec`] — the common two-level case,
/// kept as-is so existing callers are untouched. For three or more levels, or
/// for a deliberately unbalanced jump, build a [`ForestSpec`] directly.
#[derive(Clone, Debug)]
pub struct ForestConfig {
    /// Coarse base-grid cell count along x.
    pub ncx: usize,
    /// Coarse base-grid cell count along y.
    pub ncy: usize,
    /// Coarse base-grid cell count along z.
    pub ncz: usize,
    /// Lower corner of the domain bounding box.
    pub bounds_lo: Vec3,
    /// Upper corner of the domain bounding box.
    pub bounds_hi: Vec3,
    /// Interior coarse cells `[i, j, k]` (each in `0..nc`) to refine. Cells on the
    /// boundary cannot be refined (keeps boundary faces coarse-coarse).
    pub refine: Vec<[usize; 3]>,
}

/// Build spec for a [`ForestMesh`] of **arbitrary** refinement depth: a coarse
/// base grid plus, per interior base cell, how many times to halve it.
///
/// `depth = 0` leaves a base cell whole. `depth = 1` splits it into a `2×2×2`
/// block (exactly what [`ForestConfig::refine`] expresses). `depth = 2` splits
/// it into `4×4×4`, so against a `depth = 1` neighbour it is a 2:1 interface
/// (three levels present, 2:1-balanced) and against a `depth = 0` neighbour it
/// is a **4:1** interface. Nothing here requires 2:1 balance: the face list is
/// derived from the geometry, not from an assumed level difference, and the
/// unbalanced case is a first-class test of that.
///
/// Refinement is uniform *within* a base cell. That is the whole point of a
/// *block*-adaptive mesh: the refinement region is chosen at base-cell
/// granularity, and the interesting interfaces are the ones between base cells.
///
/// **Cost.** Faces are found by walking the finest slot grid, which has
/// `((nc + 2) · 2^lmax)³` entries where `lmax` is the largest depth. That is
/// `8^lmax` times the base cell count, so a deep `lmax` on a large base grid is
/// expensive in build time and memory even though the leaf count is modest;
/// [`ForestMesh::from_spec`] refuses a slot grid above 2^26 entries rather than
/// allocate silently.
#[derive(Clone, Debug, Default)]
pub struct ForestSpec {
    /// Coarse base-grid cell count along x.
    pub ncx: usize,
    /// Coarse base-grid cell count along y.
    pub ncy: usize,
    /// Coarse base-grid cell count along z.
    pub ncz: usize,
    /// Lower corner of the domain bounding box.
    pub bounds_lo: Vec3,
    /// Upper corner of the domain bounding box.
    pub bounds_hi: Vec3,
    /// Per interior base cell `[i, j, k]` (each in `0..nc`), the number of 2:1
    /// splits to apply. A cell listed twice takes the **largest** depth given;
    /// a cell not listed stays at depth 0.
    pub depth: Vec<([usize; 3], u8)>,
}

/// Deepest refinement [`ForestMesh::from_spec`] will build. The slot grid is
/// `8^lmax` times the base cell count, so this is a guard against an accidental
/// allocation, not a property of the algorithm.
pub const MAX_DEPTH: u8 = 8;

/// Largest finest-slot-grid size [`ForestMesh::from_spec`] will allocate.
const MAX_SLOTS: usize = 1 << 26;

impl From<&ForestConfig> for ForestSpec {
    /// Every cell in `refine` becomes depth 1 — the two-level mesh, unchanged.
    fn from(cfg: &ForestConfig) -> Self {
        ForestSpec {
            ncx: cfg.ncx,
            ncy: cfg.ncy,
            ncz: cfg.ncz,
            bounds_lo: cfg.bounds_lo,
            bounds_hi: cfg.bounds_hi,
            depth: cfg.refine.iter().map(|&r| (r, 1u8)).collect(),
        }
    }
}

#[derive(Clone, Copy)]
struct Leaf {
    level: u8,
    center: Vec3,
    size: Vec3,
    coarse: [usize; 3],
    is_ghost: bool,
}

/// A block-adaptive Cartesian mesh of arbitrary refinement depth.
pub struct ForestMesh {
    leaves: Vec<Leaf>,
    base_dims: [usize; 3],
    n_local: usize,
    faces: Vec<Face>,
    coarse_fine: Vec<CoarseFineFace>,
    halo: HaloPlan,
    /// This mesh's geometry generation, for [`FvMesh::geometry_revision`].
    ///
    /// Like [`field_core::UniformMesh`], this mesh is immutable after
    /// construction (no `&mut self` method exists), so the token is taken once
    /// in `from_config` and never bumped. Re-running `from_config` — which is
    /// how a caller changes the refinement list — yields a different token, so a
    /// cache built against the previous mesh invalidates.
    geom_rev: GeometryRevisionCounter,
}

impl ForestMesh {
    /// Builds a two-level [`ForestMesh`] from a [`ForestConfig`] (coarse base
    /// grid plus a list of cells to split `2×2×2`).
    pub fn from_config(cfg: &ForestConfig) -> Self {
        Self::from_spec(&ForestSpec::from(cfg))
    }

    /// Builds a [`ForestMesh`] of arbitrary refinement depth from a
    /// [`ForestSpec`].
    ///
    /// Panics if a depth index is outside the interior base grid, if a depth
    /// exceeds [`MAX_DEPTH`], or if the finest slot grid the face walk needs
    /// would exceed `MAX_SLOTS` entries (see [`ForestSpec`], "Cost").
    pub fn from_spec(spec: &ForestSpec) -> Self {
        let nc = [spec.ncx, spec.ncy, spec.ncz];
        let ng = 1usize; // one coarse ghost layer
        let dc = [
            (spec.bounds_hi[0] - spec.bounds_lo[0]) / nc[0] as f64,
            (spec.bounds_hi[1] - spec.bounds_lo[1]) / nc[1] as f64,
            (spec.bounds_hi[2] - spec.bounds_lo[2]) / nc[2] as f64,
        ];
        let nct = [nc[0] + 2 * ng, nc[1] + 2 * ng, nc[2] + 2 * ng]; // coarse incl ghost

        // Refinement depth by raw (ghost-inclusive) coarse index. A cell given
        // twice takes the largest depth; face-adjacent ghost base cells mirror
        // their interior neighbour's depth below.
        let mut depth_of: std::collections::HashMap<[usize; 3], u8> =
            std::collections::HashMap::new();
        for &(r, d) in &spec.depth {
            assert!(
                r[0] < nc[0] && r[1] < nc[1] && r[2] < nc[2],
                "refine index out of range"
            );
            assert!(
                d <= MAX_DEPTH,
                "refinement depth {d} exceeds MAX_DEPTH {MAX_DEPTH}"
            );
            let e = depth_of
                .entry([r[0] + ng, r[1] + ng, r[2] + ng])
                .or_insert(0);
            *e = (*e).max(d);
        }
        let lmax = depth_of.values().copied().max().unwrap_or(0);

        // The finest slot grid: one slot per `2^lmax`-refined base cell, in
        // every direction. A leaf at level `l` owns a `(2^(lmax-l))³` block of
        // it, and that block is dyadic and aligned — which is what makes
        // "lowest slot pair covering the face" a modulo test below.
        let m = 1usize << lmax;
        let nf = [nct[0] * m, nct[1] * m, nct[2] * m];
        let n_slots = nf[0]
            .checked_mul(nf[1])
            .and_then(|v| v.checked_mul(nf[2]))
            .expect("slot grid size overflowed");
        assert!(
            n_slots <= MAX_SLOTS,
            "finest slot grid is {n_slots} entries ({nct:?} base cells incl. ghosts, \
             deepest refinement {lmax}); the limit is {MAX_SLOTS}. Refine a smaller \
             base grid, or less deeply."
        );

        // Lower corner of a raw coarse cell along an axis.
        let coarse_lo =
            |ci: usize, axis: usize| spec.bounds_lo[axis] + (ci as f64 - ng as f64) * dc[axis];
        let is_ghost_coarse = |c: [usize; 3]| (0..3).any(|a| c[a] < ng || c[a] >= ng + nc[a]);

        // **Mirror refinement into the ghost band.** A ghost coarse cell whose
        // axis neighbour is refined is split too, so it carries the same level as
        // the cell it shadows.
        //
        // This is a correctness requirement, not a convenience. `Face`'s contract
        // says a physical-boundary face's `other` is *the* ghost cell on that
        // side, which an owner-only boundary condition fills from `owner`; the
        // same holds for a halo ghost, which carries one neighbour cell's value.
        // Without mirroring, a refined coarse cell at a domain (or rank) boundary
        // presents its 4 fine sub-faces against a *single* coarse ghost cell:
        // four faces, four different owners, one storage slot. The BC's last
        // write wins and the other three faces see a neighbour state that belongs
        // to a different cell — so a slip wall passes a nonzero mass and energy
        // flux, and a closed box silently stops conserving.
        //
        // That was measured, not assumed: `examples/bench_amr_conservation`
        // reports 104 / 416 / 1,624 aliased ghosts (and 4x as many aliased
        // boundary faces) on the boundary-refined leg of its n = 16 / 32 / 64
        // ladder before this mirroring, with the whole energy drift accounted
        // for by flux through the slip walls (`wall_energy_leak` equal to
        // `energy_drift` to every printed digit: 1.220e-2 / 5.193e-3 /
        // 2.588e-3), while the discrete divergence identity -- the hanging-face
        // emission -- held to 1.4e-16 throughout. The emission was never the
        // defect; the ghost band was. See that example's `out_prefix/`.
        //
        // The split is always the full 2^d × 2^d × 2^d so the leaf volumes keep
        // tiling the base grid exactly — `restrict_to_base` /
        // `prolong_from_base` and the leaf->parent recovery in `field_transfer`
        // both depend on that. The outer children of a mirrored ghost are never
        // referenced by a face; they cost storage and nothing else.
        let mirrored: Vec<([usize; 3], u8)> = depth_of
            .iter()
            .filter(|&(_, &d)| d > 0)
            .flat_map(|(&c, &d)| {
                (0..3).flat_map(move |axis| {
                    [-1i64, 1].into_iter().filter_map(move |dir| {
                        let v = c[axis] as i64 + dir;
                        if v < 0 || v >= nct[axis] as i64 {
                            return None;
                        }
                        let mut n = c;
                        n[axis] = v as usize;
                        is_ghost_coarse(n).then_some((n, d))
                    })
                })
            })
            .collect();
        for (n, d) in mirrored {
            let e = depth_of.entry(n).or_insert(0);
            *e = (*e).max(d);
        }

        let mut leaves: Vec<Leaf> = Vec::new();
        // slot_to_leaf[fi*nf1*nf2 + fj*nf2 + fk] = leaf index
        let mut slot_to_leaf = vec![usize::MAX; n_slots];
        let slot_idx = |fi: usize, fj: usize, fk: usize| (fi * nf[1] + fj) * nf[2] + fk;

        // Build leaves base cell by base cell.
        for ci in 0..nct[0] {
            for cj in 0..nct[1] {
                for ck in 0..nct[2] {
                    let cc = [ci, cj, ck];
                    let ghost = is_ghost_coarse(cc);
                    let lo = [coarse_lo(ci, 0), coarse_lo(cj, 1), coarse_lo(ck, 2)];
                    let d = depth_of.get(&cc).copied().unwrap_or(0);
                    let nk = 1usize << d; // children per axis
                    let span = m >> d; // finest slots per child per axis
                    let hf = [dc[0] / nk as f64, dc[1] / nk as f64, dc[2] / nk as f64];
                    for sx in 0..nk {
                        for sy in 0..nk {
                            for sz in 0..nk {
                                let center = [
                                    lo[0] + (sx as f64 + 0.5) * hf[0],
                                    lo[1] + (sy as f64 + 0.5) * hf[1],
                                    lo[2] + (sz as f64 + 0.5) * hf[2],
                                ];
                                let li = leaves.len();
                                leaves.push(Leaf {
                                    level: d,
                                    center,
                                    size: hf,
                                    coarse: cc,
                                    is_ghost: ghost,
                                });
                                // This leaf's aligned block of finest slots.
                                let b0 =
                                    [ci * m + sx * span, cj * m + sy * span, ck * m + sz * span];
                                for ox in 0..span {
                                    for oy in 0..span {
                                        for oz in 0..span {
                                            slot_to_leaf
                                                [slot_idx(b0[0] + ox, b0[1] + oy, b0[2] + oz)] = li;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        debug_assert!(
            slot_to_leaf.iter().all(|&l| l != usize::MAX),
            "every finest slot must be covered by exactly one leaf"
        );
        let n_local = leaves.iter().filter(|l| !l.is_ghost).count();

        // Build faces by walking the finest slot grid. Each axis: the +direction
        // face of slot s connects to slot s+ê; emit once when the leaves differ.
        //
        // The geometric face between two leaves is the *shared side of the finer
        // one*: its footprint on each transverse axis is the finer leaf's extent,
        // and it lies in the plane where the two leaves meet. That is the single
        // statement both halves of this loop are derived from — the emitted
        // area, the emitted centroid, and which slot pair gets to emit it.
        let mut faces = Vec::new();
        let mut coarse_fine = Vec::new();
        for fi in 0..nf[0] {
            for fj in 0..nf[1] {
                for fk in 0..nf[2] {
                    let a = slot_to_leaf[slot_idx(fi, fj, fk)];
                    let here = [fi, fj, fk];
                    for axis in 0..3 {
                        let mut nb = here;
                        nb[axis] += 1;
                        if nb[axis] >= nf[axis] {
                            continue;
                        }
                        let b = slot_to_leaf[slot_idx(nb[0], nb[1], nb[2])];
                        if a == b {
                            continue;
                        }
                        let (ag, bg) = (leaves[a].is_ghost, leaves[b].is_ghost);
                        if ag && bg {
                            continue; // corner/edge ghost-ghost: irrelevant
                        }
                        let o1 = (axis + 1) % 3;
                        let o2 = (axis + 2) % 3;

                        // `near` is the finer of the two leaves (either one when
                        // they are at the same level): the face *is* its side.
                        let near = if leaves[a].level >= leaves[b].level {
                            a
                        } else {
                            b
                        };

                        // `for_each_face` must visit every face exactly once.
                        // The face is the finer leaf's side, which spans
                        // `mfine = 2^(lmax - l_fine)` finest slots on each
                        // transverse axis — so this one face is reached from
                        // `mfine²` slot pairs, every one of which would produce a
                        // byte-identical record. Emit only from the LOWEST of
                        // them; slot blocks are dyadic and aligned, so "lowest"
                        // is exactly "both transverse slot indices are multiples
                        // of `mfine`".
                        //
                        // Why the rule is stated in terms of the finer leaf and
                        // not "is either leaf at level 0": the two leaves'
                        // transverse slot footprints are aligned dyadic intervals
                        // that share a slot, hence nested, so the set of pairs
                        // reaching this face is exactly the finer leaf's
                        // footprint. At `lmax = 1` that gives `mfine = 2` for a
                        // level-0/level-0 face and `mfine = 1` for every face
                        // touching a level-1 leaf, which is where the old
                        // "level 0 and both slot indices even" predicate came
                        // from — and why it was correct only there. At `lmax = 2`
                        // it dropped ¾ of the level-0/level-0 faces (`% 2` where
                        // `% 4` was needed) and quadrupled every
                        // level-1/level-1 face (the `level == 0` test never
                        // fired).
                        let mfine = m >> leaves[near].level;
                        if here[o1] % mfine != 0 || here[o2] % mfine != 0 {
                            continue;
                        }

                        // Face area = the finer leaf's side area. Same-level: the
                        // full shared side. A jump: one fine sub-face — four of
                        // them cover a 2:1 coarse side, sixteen a 4:1 one.
                        let area = leaves[near].size[o1] * leaves[near].size[o2];

                        // Orient so `owner` is the local (interior) leaf.
                        let (owner, other, sign, patch) = if !ag {
                            // a (−side) is interior: outward normal points +axis.
                            let p = if bg {
                                Some((2 * axis + 1) as u32)
                            } else {
                                None
                            };
                            (a, b, 1.0, p)
                        } else {
                            // a is ghost ⇒ b (+side) is interior; outward normal −axis.
                            (b, a, -1.0, Some((2 * axis) as u32))
                        };
                        let mut area_normal = [0.0; 3];
                        area_normal[axis] = sign * area;

                        // Face centroid: on the transverse axes, the finer leaf's
                        // centre (the centre of the face's own footprint); along
                        // the normal, the plane where the leaves meet, which is
                        // the finer leaf's own side. NOT the midpoint of the two
                        // cell centres — that is only the face centre when the
                        // two leaves are the same size, and across a 2:1 jump it
                        // is off by dc/8 along the normal and dc/8 on both
                        // transverse axes, which breaks `V = (1/3)∮x·n dA` by a
                        // refinement-proof 25% in a jump-adjacent fine leaf.
                        let mut centroid = leaves[near].center;
                        centroid[axis] +=
                            if near == a { 0.5 } else { -0.5 } * leaves[near].size[axis];

                        if patch.is_none() && leaves[owner].level != leaves[other].level {
                            // Coarse/fine by comparing the two levels, not by
                            // testing either against 0: with three levels present
                            // a jump need not involve the base level at all — a
                            // level-1 leaf is the *coarse* side of a
                            // level-1/level-2 interface.
                            let (coarse, fine) = if leaves[owner].level < leaves[other].level {
                                (owner, other)
                            } else {
                                (other, owner)
                            };
                            coarse_fine.push(CoarseFineFace {
                                coarse,
                                fine,
                                area_normal: if coarse == owner {
                                    area_normal
                                } else {
                                    area_normal.map(|x| -x)
                                },
                                centroid,
                            });
                        }
                        faces.push(Face {
                            owner,
                            other,
                            area_normal,
                            centroid,
                            patch,
                        });
                    }
                }
            }
        }

        ForestMesh {
            leaves,
            base_dims: nct,
            n_local,
            faces,
            coarse_fine,
            halo: HaloPlan::empty(),
            geom_rev: GeometryRevisionCounter::new(),
        }
    }

    /// `(base-level leaves, refined leaves)` over all leaves including ghosts
    /// (for diagnostics/tests).
    ///
    /// "Refined" is `level != 0`, not `level == 1`: on a two-level mesh those
    /// are the same set, and on a deeper one only the first is what the name
    /// says. See [`leaves_per_level`](Self::leaves_per_level) for the full
    /// histogram.
    pub fn level_counts(&self) -> (usize, usize) {
        let fine = self.leaves.iter().filter(|l| l.level != 0).count();
        (self.leaves.len() - fine, fine)
    }

    /// Leaf count per refinement level, indexed by level: `[n_level0,
    /// n_level1, …]`, including ghosts. Length is `max level + 1`.
    pub fn leaves_per_level(&self) -> Vec<usize> {
        let lmax = self.leaves.iter().map(|l| l.level).max().unwrap_or(0) as usize;
        let mut out = vec![0usize; lmax + 1];
        for l in &self.leaves {
            out[l.level as usize] += 1;
        }
        out
    }

    /// Axis-aligned extent `[dx, dy, dz]` of leaf `c`.
    ///
    /// The face identities an AMR consumer needs to check — "the stored face
    /// area equals the finer leaf's side area", "the sub-faces of a jump
    /// telescope to the coarse side" — all need a leaf's extents, and deriving
    /// them from `cell_volume` alone is impossible for a non-cubic leaf. The
    /// p4est-backed mesh exposes the same thing as
    /// `field_p4est::ForestMesh::cell_size_at`.
    pub fn cell_size_at(&self, c: usize) -> Vec3 {
        self.leaves[c].size
    }

    /// Ghost-inclusive dimensions of the coarse/base hierarchy level.
    ///
    /// This is the level that exists before selected cells are split into fine
    /// leaves. Field arrays passed to [`restrict_to_base`](Self::restrict_to_base)
    /// and [`prolong_from_base`](Self::prolong_from_base) use this flat layout.
    pub fn base_dims(&self) -> [usize; 3] {
        self.base_dims
    }

    /// Number of cells in the ghost-inclusive coarse/base hierarchy level.
    pub fn n_base_cells_total(&self) -> usize {
        self.base_dims[0] * self.base_dims[1] * self.base_dims[2]
    }

    fn base_idx(&self, c: [usize; 3]) -> usize {
        (c[0] * self.base_dims[1] + c[1]) * self.base_dims[2] + c[2]
    }

    /// Restrict an AMR leaf field to the coarse/base hierarchy level.
    ///
    /// The restriction is volume-weighted: an unrefined base cell copies its one
    /// leaf value, while a refined base cell receives the mean of its child leaf
    /// values weighted by child volume. The operator is purely geometric and does
    /// not assume anything about the stored quantity.
    pub fn restrict_to_base(&self, amr: &[f64], base: &mut [f64]) {
        assert_eq!(amr.len(), self.n_cells_total(), "AMR field length mismatch");
        assert_eq!(
            base.len(),
            self.n_base_cells_total(),
            "base field length mismatch"
        );

        base.fill(0.0);
        let mut volume = vec![0.0; base.len()];
        for (leaf_i, leaf) in self.leaves.iter().enumerate() {
            let b = self.base_idx(leaf.coarse);
            let v = leaf.size[0] * leaf.size[1] * leaf.size[2];
            base[b] += amr[leaf_i] * v;
            volume[b] += v;
        }
        for (b, v) in base.iter_mut().zip(volume) {
            if v > 0.0 {
                *b /= v;
            }
        }
    }

    /// Prolong a coarse/base hierarchy field back onto the AMR leaves.
    ///
    /// Piecewise-constant injection fills each leaf with its parent base-cell
    /// value. Combined with [`restrict_to_base`](Self::restrict_to_base), this is
    /// the geometric transfer pair needed by multigrid-style hierarchy code; a
    /// solver tier supplies the operator, smoother, and cycle.
    pub fn prolong_from_base(&self, base: &[f64], amr: &mut [f64]) {
        assert_eq!(
            base.len(),
            self.n_base_cells_total(),
            "base field length mismatch"
        );
        assert_eq!(amr.len(), self.n_cells_total(), "AMR field length mismatch");

        for (leaf_i, leaf) in self.leaves.iter().enumerate() {
            amr[leaf_i] = base[self.base_idx(leaf.coarse)];
        }
    }
}

impl FvMesh for ForestMesh {
    fn n_local_cells(&self) -> usize {
        self.n_local
    }
    fn n_cells_total(&self) -> usize {
        self.leaves.len()
    }
    fn is_local_cell(&self, c: usize) -> bool {
        !self.leaves[c].is_ghost
    }
    fn cell_volume(&self, c: usize) -> f64 {
        let s = self.leaves[c].size;
        s[0] * s[1] * s[2]
    }
    fn cell_centroid(&self, c: usize) -> Vec3 {
        self.leaves[c].center
    }
    fn for_each_face(&self, f: &mut dyn FnMut(&Face)) {
        for face in &self.faces {
            f(face);
        }
    }
    fn halo_plan(&self) -> &HaloPlan {
        &self.halo
    }
    fn geometry_revision(&self) -> GeometryRevision {
        self.geom_rev.get()
    }
}

impl AdaptiveMesh for ForestMesh {
    fn cell_level(&self, c: usize) -> u8 {
        self.leaves[c].level
    }
    fn for_each_coarse_fine_face(&self, f: &mut dyn FnMut(&CoarseFineFace)) {
        for cf in &self.coarse_fine {
            f(cf);
        }
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)] // explicit axis indexing reads clearest
mod tests {
    use super::*;

    fn cfg() -> ForestConfig {
        ForestConfig {
            ncx: 4,
            ncy: 4,
            ncz: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0, 1.0, 0.25],
            refine: vec![[1, 1, 0], [2, 1, 0], [1, 2, 0], [2, 2, 0]], // a 2×2 refined block
        }
    }

    #[test]
    fn leaf_counts_and_volumes() {
        let m = ForestMesh::from_config(&cfg());
        // 6*6*3 coarse cells = 108; 4 refined → each +7 leaves (8 fine − 1
        // coarse). `cfg()` has `ncz == 1`, so every interior cell is a z-boundary
        // cell and the ghost band mirrors the refinement: each of the 4 refined
        // cells has a ghost z-neighbour on both sides, 8 ghost cells in all, each
        // also +7 leaves.
        assert_eq!(m.n_cells_total(), 108 + 4 * 7 + 8 * 7);
        // Total volume of interior leaves = domain volume (1*1*0.25) — mirroring
        // the ghost band must not change the interior tiling.
        let vol: f64 = (0..m.n_cells_total())
            .filter(|&c| m.is_local_cell(c))
            .map(|c| m.cell_volume(c))
            .sum();
        assert!((vol - 0.25).abs() < 1e-12, "interior volume {vol}");
        let (coarse, fine) = m.level_counts();
        assert_eq!(fine, 4 * 8 + 8 * 8); // 4 interior + 8 mirrored ghost cells × 8
        assert!(coarse > 0);
        // The leaf volumes still tile the ghost-inclusive base grid exactly,
        // which `restrict_to_base` and `field_transfer`'s leaf→parent recovery
        // both rely on.
        let total: f64 = (0..m.n_cells_total()).map(|c| m.cell_volume(c)).sum();
        let base_cell = (1.0 / 4.0) * (1.0 / 4.0) * 0.25;
        assert!(
            (total - base_cell * m.n_base_cells_total() as f64).abs() < 1e-12,
            "leaf volumes do not tile the base grid: {total}"
        );
    }

    #[test]
    fn every_boundary_ghost_serves_exactly_one_owner() {
        // The conservation defect this crate shipped with, as a unit test.
        //
        // `Face`'s contract says a physical-boundary face's `other` is *the*
        // ghost cell on that side, which an owner-only boundary condition fills
        // from `owner`. Before the ghost band mirrored refinement, a refined
        // coarse cell at a domain boundary presented its 4 fine sub-faces
        // against one coarse ghost cell: 4 faces, 4 different owners, 1 storage
        // slot. The BC's last write won, the other three faces saw another
        // cell's state, and a closed box leaked mass and energy through its
        // walls (measured: 3.2e-2 of total energy on `dev_field_efvm`'s Sedov
        // blast over 2657 steps, and 1.220e-2 over the 158 steps of
        // `examples/bench_amr_conservation`'s `ref_boundary_n16` leg -- see its
        // committed `out_prefix/`).
        //
        // `cfg()` is the configuration that triggered it: `ncz == 1`, so every
        // refined cell is a z-boundary cell.
        let m = ForestMesh::from_config(&cfg());
        let n = m.n_cells_total();
        let mut owner_of = vec![usize::MAX; n];
        let mut aliased = 0usize;
        let mut n_boundary = 0usize;
        m.for_each_face(&mut |f| {
            if f.patch.is_none() {
                return;
            }
            n_boundary += 1;
            assert!(
                !m.is_local_cell(f.other),
                "boundary face's other is not a ghost"
            );
            if owner_of[f.other] == usize::MAX {
                owner_of[f.other] = f.owner;
            } else if owner_of[f.other] != f.owner {
                aliased += 1;
            }
        });
        assert!(n_boundary > 0, "expected physical-boundary faces");
        assert_eq!(
            aliased, 0,
            "{aliased} of {n_boundary} boundary faces share a ghost cell with a different owner"
        );
    }

    #[test]
    fn face_centroid_is_the_subface_centroid() {
        // A face centroid must lie on the interface plane of the two cells and
        // inside both cells' face footprints. The midpoint of the two cell
        // centres satisfies neither at a coarse/fine jump, nor for the 2 or 4
        // emitted sub-faces of a same-level interface (which it collapsed onto
        // one coincident point).
        let m = ForestMesh::from_config(&cfg());
        let mut n_checked = 0usize;
        m.for_each_face(&mut |f| {
            let axis = (0..3)
                .find(|&a| f.area_normal[a] != 0.0)
                .expect("axis-aligned face");
            let oc = m.cell_centroid(f.owner);
            // On the interface plane: the centroid is half an owner-width along
            // the outward normal from the owner's centre.
            // Owner half-width on `axis`.
            let half = 0.5 * m.leaves[f.owner].size[axis];
            let sign = f.area_normal[axis].signum();
            let expect_axis = oc[axis] + sign * half;
            assert!(
                (f.centroid[axis] - expect_axis).abs() < 1e-12,
                "face centroid off the interface plane: {} vs {expect_axis}",
                f.centroid[axis]
            );
            // Inside both cells' footprints on the orthogonal axes.
            for &c in &[f.owner, f.other] {
                let cc = m.cell_centroid(c);
                let sz = m.leaves[c].size;
                for a in 0..3 {
                    if a == axis {
                        continue;
                    }
                    assert!(
                        (f.centroid[a] - cc[a]).abs() <= 0.5 * sz[a] + 1e-12,
                        "face centroid outside cell {c} footprint on axis {a}"
                    );
                }
            }
            n_checked += 1;
        });
        assert!(n_checked > 0);
    }

    #[test]
    fn faces_are_area_conservative_per_cell() {
        // For every interior leaf, the signed face areas sum to ~zero (closed
        // control volume) — a strong check that the face list is geometrically
        // consistent across coarse/fine interfaces.
        let m = ForestMesh::from_config(&cfg());
        let n = m.n_cells_total();
        let mut net = vec![[0.0f64; 3]; n];
        m.for_each_face(&mut |f| {
            for d in 0..3 {
                net[f.owner][d] -= f.area_normal[d];
                if f.patch.is_none() {
                    net[f.other][d] += f.area_normal[d];
                }
            }
        });
        for c in 0..n {
            if m.is_local_cell(c) {
                for d in 0..3 {
                    assert!(
                        net[c][d].abs() < 1e-12,
                        "cell {c} axis {d} net area {}",
                        net[c][d]
                    );
                }
            }
        }
    }

    #[test]
    fn flux_scatter_is_conservative() {
        // Mimic the solver's scatter with a unit flux: for every interior face the
        // owner −= area/Vo and other += area/Vother must telescope to zero, so the
        // total `Σ Vc·rhs` over interior cells equals only the boundary (one-sided)
        // contribution `−Σ_boundary area`. Any mismatch = a non-conservative face.
        let m = ForestMesh::from_config(&cfg());
        let n = m.n_cells_total();
        let area = |an: [f64; 3]| (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
        let mut rhs = vec![0.0f64; n];
        m.for_each_face(&mut |f| {
            let a = area(f.area_normal);
            rhs[f.owner] -= a / m.cell_volume(f.owner);
            if f.patch.is_none() && m.is_local_cell(f.other) {
                rhs[f.other] += a / m.cell_volume(f.other);
            }
        });
        let total: f64 = (0..n)
            .filter(|&c| m.is_local_cell(c))
            .map(|c| rhs[c] * m.cell_volume(c))
            .sum();
        let mut boundary = 0.0;
        m.for_each_face(&mut |f| {
            if f.patch.is_some() {
                boundary += area(f.area_normal);
            }
        });
        assert!(
            (total + boundary).abs() < 1e-9,
            "non-conservative face list: Σ Vc·rhs = {total}, −boundary = {}",
            -boundary
        );
    }

    /// `V = (1/3) ∮ x·n dA` recovered from the mesh's *own* stored face
    /// centroids and area-normals, for every leaf, on a mesh with a single 2:1
    /// patch. This is the identity that reads the face **centroid**, so it is
    /// the one that separates "the areas telescope" from "the face is sampled in
    /// the wrong place" — and it is the reproducer for the defect that placed a
    /// coarse/fine centroid at the midpoint of the two cell *centres*, which
    /// made every jump-adjacent fine leaf's recovered volume exactly 25% high.
    #[test]
    fn divergence_theorem_volume_from_stored_face_metrics() {
        for cfg in [
            cfg(),
            ForestConfig {
                ncx: 3,
                ncy: 3,
                ncz: 3,
                bounds_lo: [0.0; 3],
                bounds_hi: [3.0; 3],
                refine: vec![[1, 1, 1]], // one isolated 2:1 patch, dc = 1.0
            },
            ForestConfig {
                // Non-dyadic bounds, and two *adjacent* refined cells so the
                // mesh also carries a fine/fine interface.
                ncx: 5,
                ncy: 4,
                ncz: 4,
                bounds_lo: [0.37, -1.25, 2.5],
                bounds_hi: [1.87, 0.25, 4.0],
                refine: vec![[1, 1, 1], [2, 1, 1]],
            },
        ] {
            let m = ForestMesh::from_config(&cfg);
            let n = m.n_cells_total();
            let mut v = vec![0.0f64; n];
            m.for_each_face(&mut |f| {
                let xn: f64 = (0..3).map(|d| f.centroid[d] * f.area_normal[d]).sum();
                v[f.owner] += xn / 3.0;
                v[f.other] -= xn / 3.0;
            });
            for c in 0..n {
                if !m.is_local_cell(c) {
                    continue;
                }
                let exact = m.cell_volume(c);
                let rel = (v[c] / exact - 1.0).abs();
                assert!(
                    rel < 1e-12,
                    "cell {c} (level {}): divergence-theorem volume {} vs stored {exact}, \
                     relative {rel:e}",
                    m.cell_level(c),
                    v[c],
                );
            }
        }
    }

    /// Every stored face centroid is the true geometric centre of the face it
    /// describes: on the transverse axes the centre of the finer leaf, and along
    /// the normal the plane where the two leaves meet.
    #[test]
    fn face_centroid_is_the_face_centre_not_the_centre_midpoint() {
        let m = ForestMesh::from_config(&cfg());
        let mut n_jump = 0usize;
        m.for_each_face(&mut |f| {
            let axis = (0..3)
                .max_by(|&i, &j| f.area_normal[i].abs().total_cmp(&f.area_normal[j].abs()))
                .unwrap();
            let (o, t) = (f.owner, f.other);
            let fine = if m.cell_level(o) >= m.cell_level(t) {
                o
            } else {
                t
            };
            if m.cell_level(o) != m.cell_level(t) {
                n_jump += 1;
            }
            let c = m.cell_centroid(fine);
            let s = m.leaves[fine].size;
            // Plane: the finer leaf's side facing the other leaf.
            let toward = (m.cell_centroid(if fine == o { t } else { o })[axis] - c[axis]).signum();
            for d in 0..3 {
                let want = if d == axis {
                    c[d] + toward * 0.5 * s[d]
                } else {
                    c[d]
                };
                assert!(
                    (f.centroid[d] - want).abs() < 1e-13,
                    "face ({o},{t}) axis {axis} component {d}: stored {} want {want}",
                    f.centroid[d],
                );
            }
        });
        assert!(n_jump > 0, "the test mesh carries no 2:1 interface");
    }

    /// `FvMesh::for_each_face` is documented to visit every face exactly once.
    /// A 2:1 interface is four faces (one per fine leaf), so a `(owner, other)`
    /// pair must still appear exactly once — the defect this pins emitted a
    /// same-level coarse interface as its four byte-identical fine sub-slots.
    #[test]
    fn every_face_is_emitted_exactly_once() {
        let m = ForestMesh::from_config(&cfg());
        let mut seen: std::collections::HashMap<(usize, usize), usize> =
            std::collections::HashMap::new();
        m.for_each_face(&mut |f| {
            *seen
                .entry((f.owner.min(f.other), f.owner.max(f.other)))
                .or_insert(0) += 1;
        });
        let worst = seen.iter().max_by_key(|&(_, &c)| c).unwrap();
        assert_eq!(
            *worst.1, 1,
            "cell pair {:?} emitted {} times",
            worst.0, worst.1
        );
        // ... and the full side area is recovered on every side of every owned
        // leaf, so deduplicating did not lose any face area.
        let n = m.n_cells_total();
        let mut side = vec![0.0f64; 6 * n];
        m.for_each_face(&mut |f| {
            let axis = (0..3)
                .max_by(|&i, &j| f.area_normal[i].abs().total_cmp(&f.area_normal[j].abs()))
                .unwrap();
            let a = f.area_normal[axis].abs();
            let hi = f.area_normal[axis] > 0.0;
            side[6 * f.owner + 2 * axis + usize::from(hi)] += a;
            side[6 * f.other + 2 * axis + usize::from(!hi)] += a;
        });
        for c in 0..n {
            if !m.is_local_cell(c) {
                continue;
            }
            let s = m.leaves[c].size;
            for axis in 0..3 {
                let exact = s[(axis + 1) % 3] * s[(axis + 2) % 3];
                for hi in [false, true] {
                    let got = side[6 * c + 2 * axis + usize::from(hi)];
                    assert!(
                        (got / exact - 1.0).abs() < 1e-13,
                        "cell {c} axis {axis} hi={hi}: side area {got} vs exact {exact}"
                    );
                }
            }
        }
    }

    #[test]
    fn coarse_fine_faces_detected() {
        let m = ForestMesh::from_config(&cfg());
        let mut n_cf = 0;
        m.for_each_coarse_fine_face(&mut |_| n_cf += 1);
        assert!(n_cf > 0, "expected coarse/fine interface faces");
    }

    #[test]
    fn restriction_of_prolongation_is_identity_on_base_level() {
        let m = ForestMesh::from_config(&cfg());
        let base: Vec<f64> = (0..m.n_base_cells_total())
            .map(|i| (0.25 * i as f64).sin() + 0.1 * i as f64)
            .collect();

        let mut amr = vec![0.0; m.n_cells_total()];
        m.prolong_from_base(&base, &mut amr);

        let mut back = vec![0.0; m.n_base_cells_total()];
        m.restrict_to_base(&amr, &mut back);

        let max_err = base
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-14, "R(P(x)) deviated from x by {max_err:e}");
    }

    #[test]
    fn prolong_restrict_of_smooth_amr_field_is_near_identity() {
        // Acceptance test: start with a smooth leaf field on the AMR hierarchy,
        // restrict it to the base level, prolong it back, and verify the
        // two-level transfer is a close approximation. Piecewise-constant
        // prolongation cannot reproduce a sloped field exactly, but the error is
        // bounded by the field gradient times the child-centroid offset.
        let m = ForestMesh::from_config(&cfg());
        let smooth = |p: Vec3| 0.2 * p[0] + 0.1 * p[1] + 0.05 * p[2] + 1.0;
        let original: Vec<f64> = (0..m.n_cells_total())
            .map(|c| smooth(m.cell_centroid(c)))
            .collect();

        let mut base = vec![0.0; m.n_base_cells_total()];
        m.restrict_to_base(&original, &mut base);

        let mut roundtrip = vec![0.0; m.n_cells_total()];
        m.prolong_from_base(&base, &mut roundtrip);

        let mut max_err = 0.0f64;
        let mut l2 = 0.0f64;
        let mut n = 0usize;
        for c in 0..m.n_cells_total() {
            if m.is_local_cell(c) {
                let err = (roundtrip[c] - original[c]).abs();
                max_err = max_err.max(err);
                l2 += err * err;
                n += 1;
            }
        }
        let rms = (l2 / n as f64).sqrt();
        assert!(max_err < 2.2e-2, "P(R(u)) max error {max_err:e}");
        assert!(rms < 1.3e-2, "P(R(u)) RMS error {rms:e}");
    }

    // ---------------------------------------------------------------------
    // Multi-level meshes: three levels, and a deliberate 4:1 jump.
    //
    // Everything below is checked against an **independent** oracle: the leaf
    // boxes are re-derived from the `ForestSpec` alone, and the face list is
    // re-derived from those boxes by a geometric O(N²) adjacency test — a
    // different algorithm from the slot walk in `from_spec`, so agreement is
    // evidence and not a tautology. These are the identities
    // `examples/bench_mesh_identities` gates on the two-level mesh (I1 closure,
    // I2 divergence-theorem volume, I3 stored-vs-analytic, I4 antisymmetry and
    // emit-once); `examples/bench_forest_multilevel_faces` is the committed
    // gate that reports them as numbers.
    // ---------------------------------------------------------------------

    /// One analytic leaf box, derived from the spec with no help from the mesh.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct OracleLeaf {
        center: Vec3,
        size: Vec3,
        level: u8,
        ghost: bool,
    }

    /// Every leaf the spec implies, as an analytic box. Built by walking the
    /// ghost-inclusive base grid in the same *order* the mesh does (so leaf
    /// indices line up and a per-cell comparison is possible) but from
    /// independent arithmetic: lower corner plus `(s + 1/2) · dc/2^d`.
    fn oracle_leaves(spec: &ForestSpec) -> Vec<OracleLeaf> {
        let nc = [spec.ncx, spec.ncy, spec.ncz];
        let dc = [
            (spec.bounds_hi[0] - spec.bounds_lo[0]) / nc[0] as f64,
            (spec.bounds_hi[1] - spec.bounds_lo[1]) / nc[1] as f64,
            (spec.bounds_hi[2] - spec.bounds_lo[2]) / nc[2] as f64,
        ];
        let mut depth: std::collections::HashMap<[usize; 3], u8> = std::collections::HashMap::new();
        for &(r, d) in &spec.depth {
            let e = depth.entry([r[0] + 1, r[1] + 1, r[2] + 1]).or_insert(0);
            *e = (*e).max(d);
        }
        // Mirror interior refinement into face-adjacent ghost base cells,
        // matching the one-ghost-per-boundary-face contract.
        let nct = [nc[0] + 2, nc[1] + 2, nc[2] + 2];
        let mirrored: Vec<([usize; 3], u8)> = depth
            .iter()
            .filter(|&(_, &d)| d > 0)
            .flat_map(|(&c, &d)| {
                (0..3).flat_map(move |axis| {
                    [-1i64, 1].into_iter().filter_map(move |dir| {
                        let v = c[axis] as i64 + dir;
                        if v < 0 || v >= nct[axis] as i64 {
                            return None;
                        }
                        let mut n = c;
                        n[axis] = v as usize;
                        ((0..3).any(|a| n[a] == 0 || n[a] == nc[a] + 1)).then_some((n, d))
                    })
                })
            })
            .collect();
        for (n, d) in mirrored {
            let e = depth.entry(n).or_insert(0);
            *e = (*e).max(d);
        }
        let mut out = Vec::new();
        for ci in 0..nc[0] + 2 {
            for cj in 0..nc[1] + 2 {
                for ck in 0..nc[2] + 2 {
                    let cc = [ci, cj, ck];
                    let ghost = (0..3).any(|a| cc[a] == 0 || cc[a] == nc[a] + 1);
                    let d = depth.get(&cc).copied().unwrap_or(0);
                    let nk = 1usize << d;
                    let h = [dc[0] / nk as f64, dc[1] / nk as f64, dc[2] / nk as f64];
                    let lo = [
                        spec.bounds_lo[0] + (ci as f64 - 1.0) * dc[0],
                        spec.bounds_lo[1] + (cj as f64 - 1.0) * dc[1],
                        spec.bounds_lo[2] + (ck as f64 - 1.0) * dc[2],
                    ];
                    for sx in 0..nk {
                        for sy in 0..nk {
                            for sz in 0..nk {
                                out.push(OracleLeaf {
                                    center: [
                                        lo[0] + (sx as f64 + 0.5) * h[0],
                                        lo[1] + (sy as f64 + 0.5) * h[1],
                                        lo[2] + (sz as f64 + 0.5) * h[2],
                                    ],
                                    size: h,
                                    level: d,
                                    ghost,
                                });
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// One analytic physical face: the maximal planar contact rectangle between
    /// two adjacent leaf boxes. Keyed geometrically (axis, plane, rectangle
    /// centre, area) so it can be matched against a `Face` the mesh emitted
    /// without relying on either side's leaf indexing.
    #[derive(Clone, Copy, Debug)]
    struct OracleFace {
        axis: usize,
        centroid: Vec3,
        area: f64,
    }

    /// Enumerate physical faces by **geometric adjacency** over the analytic
    /// leaf boxes: an O(N²) pass that, for every unordered pair not both ghost,
    /// tests whether the boxes touch on some axis with positive overlap on the
    /// other two, and if so records the contact rectangle. This is the
    /// independent expectation the emitted face list is counted and compared
    /// against — and, because a box pair touches on at most one axis with at
    /// most one rectangle, "one entry per adjacent pair" is exactly the
    /// emit-once statement.
    fn oracle_faces(leaves: &[OracleLeaf]) -> Vec<OracleFace> {
        let tol = 1e-12;
        let mut out = Vec::new();
        for (i, a) in leaves.iter().enumerate() {
            for b in leaves.iter().skip(i + 1) {
                if a.ghost && b.ghost {
                    continue;
                }
                for axis in 0..3 {
                    let o1 = (axis + 1) % 3;
                    let o2 = (axis + 2) % 3;
                    let gap = (b.center[axis] - a.center[axis]).abs()
                        - 0.5 * (a.size[axis] + b.size[axis]);
                    if gap.abs() > tol * (a.size[axis] + b.size[axis]) {
                        continue; // not touching on this axis
                    }
                    // Overlap of the two footprints on the transverse axes.
                    let mut ok = true;
                    let mut lo = [0.0f64; 3];
                    let mut hi = [0.0f64; 3];
                    for &t in &[o1, o2] {
                        let al = a.center[t] - 0.5 * a.size[t];
                        let ah = a.center[t] + 0.5 * a.size[t];
                        let bl = b.center[t] - 0.5 * b.size[t];
                        let bh = b.center[t] + 0.5 * b.size[t];
                        lo[t] = al.max(bl);
                        hi[t] = ah.min(bh);
                        if hi[t] - lo[t] <= tol * a.size[t] {
                            ok = false;
                        }
                    }
                    if !ok {
                        continue; // edge or corner touch: no area
                    }
                    let plane = if b.center[axis] > a.center[axis] {
                        a.center[axis] + 0.5 * a.size[axis]
                    } else {
                        a.center[axis] - 0.5 * a.size[axis]
                    };
                    let mut c = [0.0f64; 3];
                    c[axis] = plane;
                    c[o1] = 0.5 * (lo[o1] + hi[o1]);
                    c[o2] = 0.5 * (lo[o2] + hi[o2]);
                    out.push(OracleFace {
                        axis,
                        centroid: c,
                        area: (hi[o1] - lo[o1]) * (hi[o2] - lo[o2]),
                    });
                }
            }
        }
        out
    }

    /// Sortable key for matching two face lists without depending on either
    /// side's enumeration order. Quantised at 1e-9 of the domain scale, which
    /// is far coarser than the round-off these coordinates carry and far finer
    /// than any geometric distinction in these meshes.
    fn face_key(axis: usize, c: Vec3, area: f64, scale: f64) -> (usize, i64, i64, i64, i64) {
        let q = |v: f64| (v / (1e-9 * scale)).round() as i64;
        (axis, q(c[0]), q(c[1]), q(c[2]), q(area / scale))
    }

    /// The three-level, 2:1-balanced forest: concentric depths 0/1/2 in a 5³
    /// base grid, so the mesh carries level-0/level-0, level-0/level-1,
    /// level-1/level-1 and level-1/level-2 interfaces — the last of which is a
    /// jump in which the *coarse* side is not the base level.
    fn three_level_spec() -> ForestSpec {
        let mut depth = Vec::new();
        for i in 1..4 {
            for j in 1..4 {
                for k in 1..4 {
                    depth.push(([i, j, k], 1u8));
                }
            }
        }
        depth.push(([2, 2, 2], 2u8));
        ForestSpec {
            ncx: 5,
            ncy: 5,
            ncz: 5,
            bounds_lo: [-0.75, 0.5, 2.25],
            bounds_hi: [1.75, 3.0, 4.75],
            depth,
        }
    }

    /// The deliberate 4:1 jump: a single depth-2 base cell with depth-0
    /// neighbours on all six sides. 2:1 balance is violated on purpose — the
    /// face list is derived from geometry, not from an assumed level
    /// difference, and this is the case that proves it.
    fn jump41_spec() -> ForestSpec {
        ForestSpec {
            ncx: 3,
            ncy: 3,
            ncz: 3,
            bounds_lo: [0.0; 3],
            bounds_hi: [3.0; 3],
            depth: vec![([1, 1, 1], 2u8)],
        }
    }

    /// Non-dyadic bounds and two adjacent 4:1 patches, so the mesh carries a
    /// level-2/level-2 interface as well as 4:1 jumps on both of their outer
    /// sides.
    fn jump41_pair_spec() -> ForestSpec {
        ForestSpec {
            ncx: 5,
            ncy: 4,
            ncz: 4,
            bounds_lo: [0.37, -1.25, 2.5],
            bounds_hi: [1.87, 0.25, 4.0],
            depth: vec![([1, 1, 1], 2u8), ([2, 1, 1], 2u8)],
        }
    }

    fn multilevel_specs() -> Vec<(&'static str, ForestSpec)> {
        vec![
            ("three_level", three_level_spec()),
            ("jump41", jump41_spec()),
            ("jump41_pair", jump41_pair_spec()),
        ]
    }

    /// The generalised builder reproduces the two-level builder exactly: a
    /// `ForestSpec` of all-depth-1 cells is the same mesh, face for face, in the
    /// same emission order, as the `ForestConfig` it came from. This is what
    /// makes the change safe for the committed two-level evidence in
    /// `examples/bench_mesh_identities` and `examples/bench_halo_partition`.
    #[test]
    fn two_level_path_is_unchanged_by_the_generalisation() {
        let c = cfg();
        let a = ForestMesh::from_config(&c);
        let b = ForestMesh::from_spec(&ForestSpec::from(&c));
        assert_eq!(a.n_cells_total(), b.n_cells_total());
        assert_eq!(a.faces.len(), b.faces.len());
        for (fa, fb) in a.faces.iter().zip(&b.faces) {
            assert_eq!(fa.owner, fb.owner);
            assert_eq!(fa.other, fb.other);
            assert_eq!(fa.patch, fb.patch);
            for d in 0..3 {
                assert_eq!(fa.area_normal[d].to_bits(), fb.area_normal[d].to_bits());
                assert_eq!(fa.centroid[d].to_bits(), fb.centroid[d].to_bits());
            }
        }
        // And a depth-1 `ForestSpec` really is the two-level mesh: exactly two
        // levels present, with the fine count the refinement list plus its
        // mirrored ghost z-neighbours imply (4 interior + 8 mirrored ghosts).
        assert_eq!(a.leaves_per_level().len(), 2);
        assert_eq!(a.leaves_per_level()[1], (4 + 8) * 8);
    }

    /// Leaf geometry matches the analytic boxes derived from the spec: level,
    /// extents, centre, volume, and the ghost flag — on three levels and across
    /// a 4:1 jump.
    #[test]
    fn multilevel_leaf_geometry_matches_the_analytic_boxes() {
        for (name, spec) in multilevel_specs() {
            let m = ForestMesh::from_spec(&spec);
            let want = oracle_leaves(&spec);
            assert_eq!(
                m.n_cells_total(),
                want.len(),
                "{name}: leaf count {} vs analytic {}",
                m.n_cells_total(),
                want.len()
            );
            let scale: f64 = (0..3)
                .map(|d| spec.bounds_hi[d] - spec.bounds_lo[d])
                .fold(0.0f64, f64::max);
            for (c, w) in want.iter().enumerate() {
                assert_eq!(m.cell_level(c), w.level, "{name}: cell {c} level");
                assert_eq!(m.is_local_cell(c), !w.ghost, "{name}: cell {c} ghost flag");
                for d in 0..3 {
                    assert!(
                        (m.cell_centroid(c)[d] - w.center[d]).abs() < 1e-13 * scale,
                        "{name}: cell {c} centre axis {d}: {} vs {}",
                        m.cell_centroid(c)[d],
                        w.center[d]
                    );
                    assert!(
                        (m.cell_size_at(c)[d] - w.size[d]).abs() < 1e-13 * scale,
                        "{name}: cell {c} size axis {d}"
                    );
                }
                let v = w.size[0] * w.size[1] * w.size[2];
                assert!(
                    (m.cell_volume(c) / v - 1.0).abs() < 1e-13,
                    "{name}: cell {c} volume {} vs {v}",
                    m.cell_volume(c)
                );
            }
            // Interior leaf volume still tiles the domain exactly.
            let dom: f64 = (0..3)
                .map(|d| spec.bounds_hi[d] - spec.bounds_lo[d])
                .product();
            let got: f64 = (0..m.n_cells_total())
                .filter(|&c| m.is_local_cell(c))
                .map(|c| m.cell_volume(c))
                .sum();
            assert!(
                (got / dom - 1.0).abs() < 1e-13,
                "{name}: interior volume {got} vs domain {dom}"
            );
        }
    }

    /// **Emit-once, against an independent expectation.** The faces
    /// `for_each_face` emits are exactly the physical faces a geometric
    /// adjacency pass over the analytic leaf boxes finds: same count, and the
    /// same multiset of (axis, centroid, area). Nothing is emitted twice and
    /// nothing is missing.
    ///
    /// This is the test the old predicate fails. On `three_level`
    /// (`lmax = 2`) it dropped three quarters of every level-0/level-0 face and
    /// emitted every level-1/level-1 face four times; on `jump41` it did the
    /// same to the base-level faces surrounding the patch.
    #[test]
    fn every_physical_face_is_emitted_exactly_once_on_a_multilevel_mesh() {
        for (name, spec) in multilevel_specs() {
            let m = ForestMesh::from_spec(&spec);
            let scale: f64 = (0..3)
                .map(|d| spec.bounds_hi[d] - spec.bounds_lo[d])
                .fold(0.0f64, f64::max);
            let leaves = oracle_leaves(&spec);
            let mut want: Vec<_> = oracle_faces(&leaves)
                .iter()
                .map(|f| face_key(f.axis, f.centroid, f.area, scale))
                .collect();
            let mut got: Vec<_> = Vec::new();
            m.for_each_face(&mut |f| {
                let axis = (0..3)
                    .max_by(|&i, &j| f.area_normal[i].abs().total_cmp(&f.area_normal[j].abs()))
                    .unwrap();
                got.push(face_key(axis, f.centroid, f.area_normal[axis].abs(), scale));
            });
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(
                got.len(),
                want.len(),
                "{name}: emitted {} faces, geometric adjacency oracle expects {}",
                got.len(),
                want.len()
            );
            assert_eq!(got, want, "{name}: face multiset differs from the oracle");
            // Per (owner, other) ordered pair, at most one record, and never
            // the same pair in both orientations.
            let mut mult: std::collections::HashMap<(usize, usize), usize> =
                std::collections::HashMap::new();
            m.for_each_face(&mut |f| {
                *mult.entry((f.owner, f.other)).or_insert(0) += 1;
            });
            for (&(o, t), &c) in &mult {
                assert_eq!(c, 1, "{name}: pair ({o},{t}) emitted {c} times");
                assert!(
                    !mult.contains_key(&(t, o)),
                    "{name}: pair ({o},{t}) also emitted reversed"
                );
            }
        }
    }

    /// **I1**: `Σ ± A n̂ = 0` over the closed surface of every interior leaf,
    /// and every one of a leaf's six sides recovers its exact side area from the
    /// records that touch it — on three levels and across a 4:1 jump.
    #[test]
    fn multilevel_faces_close_every_control_volume() {
        for (name, spec) in multilevel_specs() {
            let m = ForestMesh::from_spec(&spec);
            let n = m.n_cells_total();
            let mut net = vec![[0.0f64; 3]; n];
            let mut area = vec![0.0f64; n];
            let mut side = vec![0.0f64; 6 * n];
            m.for_each_face(&mut |f| {
                let axis = (0..3)
                    .max_by(|&i, &j| f.area_normal[i].abs().total_cmp(&f.area_normal[j].abs()))
                    .unwrap();
                let a = f.area_normal[axis].abs();
                let hi = f.area_normal[axis] > 0.0;
                for d in 0..3 {
                    net[f.owner][d] += f.area_normal[d];
                    net[f.other][d] -= f.area_normal[d];
                }
                area[f.owner] += a;
                area[f.other] += a;
                side[6 * f.owner + 2 * axis + usize::from(hi)] += a;
                side[6 * f.other + 2 * axis + usize::from(!hi)] += a;
            });
            for c in 0..n {
                if !m.is_local_cell(c) {
                    continue;
                }
                let norm: f64 = (0..3).map(|d| net[c][d] * net[c][d]).sum::<f64>().sqrt();
                assert!(
                    norm / area[c] < 1e-14,
                    "{name}: cell {c} (level {}) closure {norm:e} / {:e}",
                    m.cell_level(c),
                    area[c]
                );
                let s = m.cell_size_at(c);
                for axis in 0..3 {
                    let exact = s[(axis + 1) % 3] * s[(axis + 2) % 3];
                    for hi in [false, true] {
                        let got = side[6 * c + 2 * axis + usize::from(hi)];
                        assert!(
                            (got / exact - 1.0).abs() < 1e-13,
                            "{name}: cell {c} (level {}) axis {axis} hi={hi}: \
                             side area {got} vs exact {exact}",
                            m.cell_level(c)
                        );
                    }
                }
            }
        }
    }

    /// **I2**: `V = (1/3) ∮ x·n dA` from the mesh's own stored face centroids
    /// and area-normals, for every interior leaf, on three levels and across a
    /// 4:1 jump. This is the identity that reads the face **centroid**, so it is
    /// the one that separates "the areas telescope" from "the face is sampled in
    /// the wrong place".
    #[test]
    fn multilevel_divergence_theorem_volume_from_stored_face_metrics() {
        for (name, spec) in multilevel_specs() {
            let m = ForestMesh::from_spec(&spec);
            let n = m.n_cells_total();
            let mut v = vec![0.0f64; n];
            m.for_each_face(&mut |f| {
                let xn: f64 = (0..3).map(|d| f.centroid[d] * f.area_normal[d]).sum();
                v[f.owner] += xn / 3.0;
                v[f.other] -= xn / 3.0;
            });
            for c in 0..n {
                if !m.is_local_cell(c) {
                    continue;
                }
                let exact = m.cell_volume(c);
                let rel = (v[c] / exact - 1.0).abs();
                assert!(
                    rel < 1e-11,
                    "{name}: cell {c} (level {}): divergence-theorem volume {} vs \
                     stored {exact}, relative {rel:e}",
                    m.cell_level(c),
                    v[c]
                );
            }
        }
    }

    #[test]
    fn reflux_matches_analytic_leaf_slots() {
        for (spec, transitions) in [
            (three_level_spec(), &[(0, 1, 36), (1, 2, 16)][..]),
            (jump41_spec(), &[(0, 2, 16)][..]),
        ] {
            // Dyadic boxes make contact planes and subface metrics exact.
            let leaves = oracle_leaves(&spec);
            let mut slots = std::collections::HashMap::new();
            let mut counts = std::collections::HashMap::new();
            for (coarse, c) in leaves.iter().enumerate().filter(|(_, c)| !c.ghost) {
                for (fine, f) in leaves.iter().enumerate() {
                    if f.ghost || f.level <= c.level {
                        continue;
                    }
                    for axis in 0..3 {
                        let u = (axis + 1) % 3;
                        let v = (axis + 2) % 3;
                        let delta = f.center[axis] - c.center[axis];
                        if delta.abs() != 0.5 * (c.size[axis] + f.size[axis])
                            || [u, v]
                                .iter()
                                .any(|&d| (f.center[d] - c.center[d]).abs() >= 0.5 * c.size[d])
                        {
                            continue;
                        }
                        let mut centroid = f.center;
                        centroid[axis] = c.center[axis] + delta.signum() * 0.5 * c.size[axis];
                        let mut normal = [0.0; 3];
                        normal[axis] = delta.signum() * f.size[u] * f.size[v];
                        assert!(slots.insert((coarse, fine), (centroid, normal)).is_none());
                        let key = (c.level, f.level, axis, delta > 0.0);
                        *counts.entry(key).or_insert(0) += 1;
                    }
                }
            }
            for &(lo, hi, per_side) in transitions {
                for axis in 0..3 {
                    for positive in [false, true] {
                        assert_eq!(counts[&(lo, hi, axis, positive)], per_side);
                    }
                }
            }
            ForestMesh::from_spec(&spec).for_each_coarse_fine_face(&mut |cf| {
                let (centroid, normal) = slots
                    .remove(&(cf.coarse, cf.fine))
                    .expect("unexpected or duplicate reflux slot");
                assert_eq!(cf.centroid, centroid);
                assert_eq!(cf.area_normal, normal);
            });
            assert!(slots.is_empty(), "{} missing reflux slots", slots.len());
        }
    }

    /// **I4, coarse/fine half**: across *every* refinement jump, the coarse
    /// side's total stored area-normal and its fine sub-faces' total are exact
    /// negations — bit for bit, no tolerance — and the magnitude equals the
    /// coarse leaf's analytic side area. The sub-face count per jump side is
    /// asserted against `(coarse size / fine size)²`, so it is 4 at a 2:1
    /// interface and 16 at a 4:1 one.
    ///
    /// Both read paths onto those interfaces must agree: the jump faces found in
    /// `for_each_face` and the records from
    /// `AdaptiveMesh::for_each_coarse_fine_face` are the same multiset, with
    /// `cell_level(coarse) < cell_level(fine)` on every one.
    #[test]
    fn multilevel_coarse_fine_faces_are_antisymmetric_and_telescope() {
        for (name, spec) in multilevel_specs() {
            let m = ForestMesh::from_spec(&spec);
            // Group jump faces by (coarse cell, axis, side-as-seen-from-coarse).
            type Key = (usize, usize, bool);
            let mut groups: std::collections::HashMap<Key, ([f64; 3], [f64; 3], usize, usize)> =
                std::collections::HashMap::new();
            let mut from_faces = std::collections::HashMap::new();
            let mut n_jump = 0usize;
            let mut jump_ratios: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::new();
            m.for_each_face(&mut |f| {
                if f.patch.is_some() || m.cell_level(f.owner) == m.cell_level(f.other) {
                    return;
                }
                n_jump += 1;
                let axis = (0..3)
                    .max_by(|&i, &j| f.area_normal[i].abs().total_cmp(&f.area_normal[j].abs()))
                    .unwrap();
                let hi = f.area_normal[axis] > 0.0;
                let (coarse, fine) = if m.cell_level(f.owner) < m.cell_level(f.other) {
                    (f.owner, f.other)
                } else {
                    (f.other, f.owner)
                };
                let hi_coarse = if coarse == f.owner { hi } else { !hi };
                let e = groups
                    .entry((coarse, axis, hi_coarse))
                    .or_insert(([0.0; 3], [0.0; 3], 0, fine));
                for d in 0..3 {
                    let sgn = if coarse == f.owner { 1.0 } else { -1.0 };
                    e.0[d] += sgn * f.area_normal[d];
                    e.1[d] -= sgn * f.area_normal[d];
                }
                e.2 += 1;
                let normal = if coarse == f.owner {
                    f.area_normal
                } else {
                    f.area_normal.map(|x| -x)
                };
                assert!(from_faces
                    .insert((coarse, fine), (normal, f.centroid))
                    .is_none());
            });
            assert!(n_jump > 0, "{name}: no refinement jump in the mesh");

            for (&(coarse, axis, hi), &(cv, fv, nrec, fine)) in &groups {
                // Exact negation of the two aggregated views, bitwise.
                for d in 0..3 {
                    assert_eq!(
                        cv[d] + fv[d],
                        0.0,
                        "{name}: coarse cell {coarse} axis {axis} hi={hi} axis {d}: \
                         coarse view {} + fine view {} != 0",
                        cv[d],
                        fv[d]
                    );
                }
                // Telescoping, against the coarse leaf's analytic side area.
                let s = m.cell_size_at(coarse);
                let exact = s[(axis + 1) % 3] * s[(axis + 2) % 3];
                let mag: f64 = (0..3).map(|d| cv[d] * cv[d]).sum::<f64>().sqrt();
                assert!(
                    (mag / exact - 1.0).abs() < 1e-13,
                    "{name}: coarse cell {coarse} axis {axis} hi={hi}: sub-faces total \
                     {mag} vs coarse side area {exact}"
                );
                // Sub-face count = (level ratio)², independently of any assumed
                // 2:1 balance.
                let sf = m.cell_size_at(fine);
                let r = (s[(axis + 1) % 3] / sf[(axis + 1) % 3]).round() as usize;
                assert_eq!(
                    nrec,
                    r * r,
                    "{name}: coarse cell {coarse} axis {axis} hi={hi}: {nrec} sub-faces, \
                     size ratio {r} implies {}",
                    r * r
                );
                jump_ratios.entry(r).and_modify(|c| *c += 1).or_insert(1);
            }

            let mut signs = [[0usize; 2]; 3];
            let mut reversed = 0;
            m.for_each_coarse_fine_face(&mut |cf| {
                let (normal, centroid) = from_faces
                    .remove(&(cf.coarse, cf.fine))
                    .expect("duplicate or unexpected reflux pair");
                assert_eq!(cf.centroid, centroid);
                let axis = normal.iter().position(|&x| x != 0.0).unwrap();
                let delta = m.cell_centroid(cf.fine)[axis] - m.cell_centroid(cf.coarse)[axis];
                assert!(normal[axis] * delta > 0.0);
                signs[axis][usize::from(delta > 0.0)] += 1;
                if cf.area_normal != normal {
                    assert_eq!(cf.area_normal, normal.map(|x| -x));
                    reversed += 1;
                }
            });
            assert!(from_faces.is_empty(), "{name}: missing reflux pairs");
            assert!(signs.iter().flatten().all(|&n| n > 0));
            assert_eq!(reversed, 0, "{name}: reversed normals among {n_jump} pairs");

            // Each named mesh carries the jump ratio it was built for.
            let ratios: std::collections::BTreeSet<usize> = jump_ratios.keys().copied().collect();
            match name {
                "three_level" => assert_eq!(
                    ratios,
                    [2].into_iter().collect(),
                    "three_level should be 2:1-balanced throughout"
                ),
                "jump41" | "jump41_pair" => assert!(
                    ratios.contains(&4),
                    "{name} should carry a 4:1 jump, saw ratios {ratios:?}"
                ),
                _ => unreachable!(),
            }
        }
    }

    /// The flux scatter still telescopes on a multi-level mesh: `Σ Vc·rhs` over
    /// interior leaves equals only the one-sided boundary contribution.
    #[test]
    fn multilevel_flux_scatter_is_conservative() {
        for (name, spec) in multilevel_specs() {
            let m = ForestMesh::from_spec(&spec);
            let n = m.n_cells_total();
            let area = |an: Vec3| (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
            let mut rhs = vec![0.0f64; n];
            let mut boundary = 0.0f64;
            m.for_each_face(&mut |f| {
                let a = area(f.area_normal);
                rhs[f.owner] -= a / m.cell_volume(f.owner);
                if f.patch.is_none() && m.is_local_cell(f.other) {
                    rhs[f.other] += a / m.cell_volume(f.other);
                } else if f.patch.is_some() {
                    boundary += a;
                }
            });
            let total: f64 = (0..n)
                .filter(|&c| m.is_local_cell(c))
                .map(|c| rhs[c] * m.cell_volume(c))
                .sum();
            assert!(
                (total + boundary).abs() < 1e-9 * boundary.max(1.0),
                "{name}: Σ Vc·rhs = {total}, −boundary = {}",
                -boundary
            );
        }
    }

    /// Restriction/prolongation still round-trip on a multi-level mesh: a
    /// depth-2 base cell restricts 64 children, not 8, and
    /// `R(P(x)) = x` must stay exact.
    #[test]
    fn multilevel_restriction_of_prolongation_is_identity() {
        for (name, spec) in multilevel_specs() {
            let m = ForestMesh::from_spec(&spec);
            let base: Vec<f64> = (0..m.n_base_cells_total())
                .map(|i| (0.25 * i as f64).sin() + 0.1 * i as f64)
                .collect();
            let mut amr = vec![0.0; m.n_cells_total()];
            m.prolong_from_base(&base, &mut amr);
            let mut back = vec![0.0; m.n_base_cells_total()];
            m.restrict_to_base(&amr, &mut back);
            let err = base
                .iter()
                .zip(&back)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(err < 1e-13, "{name}: R(P(x)) deviated by {err:e}");
        }
    }

    /// The depth histogram is what the spec asked for, and `level_counts`
    /// reports "refined" as `level != 0` rather than `level == 1` (which on a
    /// three-level mesh would have under-counted by the whole deepest level).
    #[test]
    fn multilevel_level_histogram() {
        let m = ForestMesh::from_spec(&three_level_spec());
        let h = m.leaves_per_level();
        assert_eq!(h.len(), 3, "three levels present, got {h:?}");
        // 27 depth-1 cells, one of which is instead depth 2.
        assert_eq!(h[1], 26 * 8, "level-1 leaves");
        assert_eq!(h[2], 64, "level-2 leaves");
        let (coarse, fine) = m.level_counts();
        assert_eq!(fine, h[1] + h[2]);
        assert_eq!(coarse + fine, m.n_cells_total());
    }

    /// The slot-grid guard fires with a readable message rather than trying to
    /// allocate `(nct·2^lmax)³` entries.
    #[test]
    #[should_panic(expected = "finest slot grid is")]
    fn deep_refinement_of_a_large_base_grid_is_refused() {
        ForestMesh::from_spec(&ForestSpec {
            ncx: 64,
            ncy: 64,
            ncz: 64,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0; 3],
            depth: vec![([0, 0, 0], 6)],
        });
    }
}
