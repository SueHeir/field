//! `field_amr` — a block-adaptive [`ForestMesh`] for the FIELD substrate.
//!
//! This is the M2 AMR branch FIELD was designed for: `FvMesh` made the physics
//! mesh-shape-agnostic, and [`field_core::AdaptiveMesh`] reserved the read-side
//! contract for refinement. `ForestMesh` is a two-level, block-refined Cartesian
//! mesh — a coarse base grid where selected interior cells are split into a
//! `2×2×2` block of fine leaves — that implements `FvMesh + AdaptiveMesh`, so the
//! existing inviscid solver runs on it unchanged.
//!
//! ## Conservation across the coarse/fine interface
//!
//! The subtle part of AMR is the coarse/fine flux interface: a coarse cell's face
//! abuts several smaller fine faces, and naive independent fluxes are
//! non-conservative (the classic "refluxing" problem). `ForestMesh` sidesteps the
//! separate reflux pass: [`for_each_face`](field_core::FvMesh::for_each_face)
//! emits **one face per fine sub-interface** across a 2:1 jump, so a coarse
//! cell's refined side arrives as its four fine sub-faces. The solver's
//! two-sided scatter then sums the fine-face fluxes into the coarse owner
//! automatically — conservative by construction.
//!
//! Everywhere else — a same-level coarse/coarse or fine/fine interface — exactly
//! **one** record is emitted, carrying the full shared side. That is the
//! `FvMesh` contract ("visit every face exactly once") and it is what makes a
//! face count, a per-face limiter, a face-indexed array or a write-rather-than-
//! accumulate scheme correct on this mesh. In every case the emitted face is the
//! *shared side of the finer of the two leaves*, and its stored `centroid` is
//! that side's true geometric centre.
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

/// Build spec for a [`ForestMesh`]: a coarse base grid plus the interior coarse
/// cells (0-based interior indices) to refine `2×2×2`.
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

#[derive(Clone, Copy)]
struct Leaf {
    level: u8,
    center: Vec3,
    size: Vec3,
    coarse: [usize; 3],
    is_ghost: bool,
}

/// A two-level block-adaptive Cartesian mesh.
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
    /// Builds a [`ForestMesh`] from a [`ForestConfig`] (coarse base grid plus refinement list).
    pub fn from_config(cfg: &ForestConfig) -> Self {
        let nc = [cfg.ncx, cfg.ncy, cfg.ncz];
        let ng = 1usize; // one coarse ghost layer
        let dc = [
            (cfg.bounds_hi[0] - cfg.bounds_lo[0]) / nc[0] as f64,
            (cfg.bounds_hi[1] - cfg.bounds_lo[1]) / nc[1] as f64,
            (cfg.bounds_hi[2] - cfg.bounds_lo[2]) / nc[2] as f64,
        ];
        let nct = [nc[0] + 2 * ng, nc[1] + 2 * ng, nc[2] + 2 * ng]; // coarse incl ghost
        let nf = [2 * nct[0], 2 * nct[1], 2 * nct[2]]; // fine slot grid

        // Refined coarse cells, by raw (ghost-inclusive) coarse index.
        let mut refined = std::collections::HashSet::new();
        for r in &cfg.refine {
            assert!(
                r[0] < nc[0] && r[1] < nc[1] && r[2] < nc[2],
                "refine index out of range"
            );
            refined.insert([r[0] + ng, r[1] + ng, r[2] + ng]);
        }

        // Lower corner of a raw coarse cell along an axis.
        let coarse_lo =
            |ci: usize, axis: usize| cfg.bounds_lo[axis] + (ci as f64 - ng as f64) * dc[axis];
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
        // The split is always the full 2x2x2 so the leaf volumes keep tiling the
        // base grid exactly — `restrict_to_base` / `prolong_from_base` and the
        // leaf->parent recovery in `field_transfer` both depend on that. The four
        // outer children of a mirrored ghost are never referenced by a face; they
        // cost storage and nothing else.
        let mirrored: Vec<[usize; 3]> = refined
            .iter()
            .flat_map(|c| {
                let c = *c;
                (0..3).flat_map(move |axis| {
                    [-1i64, 1].into_iter().filter_map(move |dir| {
                        let v = c[axis] as i64 + dir;
                        if v < 0 || v >= nct[axis] as i64 {
                            return None;
                        }
                        let mut n = c;
                        n[axis] = v as usize;
                        is_ghost_coarse(n).then_some(n)
                    })
                })
            })
            .collect();
        refined.extend(mirrored);

        let mut leaves: Vec<Leaf> = Vec::new();
        // slot_to_leaf[fi*nf1*nf2 + fj*nf2 + fk] = leaf index
        let mut slot_to_leaf = vec![usize::MAX; nf[0] * nf[1] * nf[2]];
        let slot_idx = |fi: usize, fj: usize, fk: usize| (fi * nf[1] + fj) * nf[2] + fk;

        // Build leaves coarse cell by coarse cell.
        for ci in 0..nct[0] {
            for cj in 0..nct[1] {
                for ck in 0..nct[2] {
                    let cc = [ci, cj, ck];
                    let ghost = is_ghost_coarse(cc);
                    let lo = [coarse_lo(ci, 0), coarse_lo(cj, 1), coarse_lo(ck, 2)];
                    if refined.contains(&cc) {
                        // 8 fine leaves.
                        let hf = [dc[0] / 2.0, dc[1] / 2.0, dc[2] / 2.0];
                        for sx in 0..2 {
                            for sy in 0..2 {
                                for sz in 0..2 {
                                    let center = [
                                        lo[0] + (sx as f64 + 0.5) * hf[0],
                                        lo[1] + (sy as f64 + 0.5) * hf[1],
                                        lo[2] + (sz as f64 + 0.5) * hf[2],
                                    ];
                                    let li = leaves.len();
                                    leaves.push(Leaf {
                                        level: 1,
                                        center,
                                        size: hf,
                                        coarse: cc,
                                        is_ghost: ghost,
                                    });
                                    slot_to_leaf[slot_idx(2 * ci + sx, 2 * cj + sy, 2 * ck + sz)] =
                                        li;
                                }
                            }
                        }
                    } else {
                        let center = [
                            lo[0] + 0.5 * dc[0],
                            lo[1] + 0.5 * dc[1],
                            lo[2] + 0.5 * dc[2],
                        ];
                        let li = leaves.len();
                        leaves.push(Leaf {
                            level: 0,
                            center,
                            size: dc,
                            coarse: cc,
                            is_ghost: ghost,
                        });
                        for sx in 0..2 {
                            for sy in 0..2 {
                                for sz in 0..2 {
                                    slot_to_leaf[slot_idx(2 * ci + sx, 2 * cj + sy, 2 * ck + sz)] =
                                        li;
                                }
                            }
                        }
                    }
                }
            }
        }
        let n_local = leaves.iter().filter(|l| !l.is_ghost).count();

        // Build faces by walking fine-slot interfaces. Each axis: the +direction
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

                        // `for_each_face` must visit every face exactly once. A
                        // 2:1 interface is genuinely four faces — one per fine
                        // leaf — and each of those is reached from exactly one
                        // slot pair, because a fine leaf occupies a single slot.
                        // A *same-level* interface, however, is one face reached
                        // from 2×2 slot pairs (both leaves span two slots on each
                        // transverse axis). Emit it only from the lowest of those
                        // slots; the other three would be byte-identical copies.
                        if leaves[near].level == 0 && (here[o1] % 2 != 0 || here[o2] % 2 != 0) {
                            continue;
                        }

                        // Face area = the finer leaf's side area. Same-level: the
                        // full coarse (or full fine) side. 2:1: one fine sub-face.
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

                        if leaves[owner].level != leaves[other].level {
                            coarse_fine.push(CoarseFineFace {
                                coarse: if leaves[owner].level == 0 {
                                    owner
                                } else {
                                    other
                                },
                                fine: if leaves[owner].level == 1 {
                                    owner
                                } else {
                                    other
                                },
                                area_normal,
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

    /// Number of leaves at each refinement level (for diagnostics/tests).
    pub fn level_counts(&self) -> (usize, usize) {
        let fine = self.leaves.iter().filter(|l| l.level == 1).count();
        (self.leaves.len() - fine, fine)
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
}
