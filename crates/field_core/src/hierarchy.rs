//! [`MeshHierarchy`] — a coarsen/refine ladder of structured meshes plus the
//! **restriction** and **prolongation** grid-transfer operators a geometric
//! multigrid solve rides on.
//!
//! # Why this lives in the substrate (and stays equation-agnostic)
//!
//! Geometric multigrid needs one thing from the mesh that a single grid cannot
//! give: a *sequence* of nested grids and the two operators that move a field
//! between adjacent levels. Those operators are **purely geometric** — they are
//! defined by which fine cells sit inside which coarse cell, and by nothing about
//! what the field *means*. A density, a pressure, a temperature, or a multigrid
//! residual all restrict and prolong identically. So the hierarchy belongs here,
//! next to [`crate::UniformMesh`], exactly as the halo plan does: it is structure,
//! not physics. FIELD exposes the structure; a solver tier written on top supplies
//! the smoother, the operator, and the cycle.
//!
//! # The two operators (cell-centered, 2:1 coarsening)
//!
//! A coarse cell `(I,J,K)` agglomerates the `ratio_x·ratio_y·ratio_z` fine cells
//! it geometrically contains, where `ratio_a = 2` on every axis with more than one
//! cell and `1` on a singleton axis (so a 2-D `nz = 1` problem coarsens only in x
//! and y). With that agglomeration:
//!
//! - **Restriction** `R` (fine → coarse): each coarse value is the *average* of
//!   its fine children. This is the finite-volume / cell-centered full-weighting
//!   restriction (a volume-weighted mean; with equal child volumes it is the plain
//!   mean).
//! - **Prolongation** `P` (coarse → fine): each fine child copies its coarse
//!   parent's value (piecewise-constant injection).
//!
//! The pair satisfies three identities, which together are the correctness
//! contract a conservative multigrid transfer must meet, and which
//! [`crate::hierarchy`]'s tests check on manufactured fields:
//!
//! 1. **`R(P(x)) = x`** for any coarse field `x` — prolonging fills every child of
//!    a coarse cell with the same value, and a weighted mean of equal values
//!    returns that value.
//! 2. **Conservation of the cell integral**, `Σ_C V_C u_C = Σ_f V_f u_f`, so a
//!    coarse-grid correction neither creates nor destroys the conserved quantity.
//! 3. **Adjointness**: `R` is the transpose of `P` under the volume-weighted inner
//!    products, `⟨P x, y⟩_fine = ⟨x, R y⟩_coarse` with `⟨a, b⟩ = Σ V a b`.
//!
//! (2) and (3) are what the *volume* weighting buys. An unweighted mean satisfies
//! (1) but breaks both of the others the moment a coarse cell's children have
//! unequal volumes — i.e. on any stretched grid.
//!
//! Which also means a gate on (2) or (3) is **vacuous on a uniform ladder**,
//! where the two rules are one operator. That is why the ladder's grading is a
//! published number rather than an assumption:
//! [`MeshHierarchy::child_volume_spread`] reports the worst
//! max/min child-volume ratio per rung, so a test can assert it is distinguishing
//! the two rules before it believes a green result, and a solver tier can see how
//! graded the coarse rungs are before it picks a smoother. The sums those
//! identities are written in — `Σ_c a_c V_c` and `Σ_c a_c b_c V_c` over interior
//! cells only — are [`verify::volume_integral`](crate::verify::volume_integral)
//! and [`verify::volume_dot`](crate::verify::volume_dot).
//!
//! # Scope
//!
//! Like [`crate::field_amr`]'s first cut, the hierarchy is built on each rank's
//! **local** structured subdomain (single-rank coarsening of the interior). Each
//! level still carries its own [`crate::HaloPlan`] via its [`UniformMesh`], so a
//! solver exchanges ghosts per level; genuinely cross-rank *coarsening* (agglomer-
//! ating cells that live on different ranks near the coarse limit) is a later
//! addition and is out of scope for this substrate primitive.
//!
//! There are two constructors, and the difference matters for a solver.
//! [`MeshHierarchy::from_base`] builds *serial* levels (one rank, empty halo
//! plans) — enough to gate the transfer operators, and not enough to carry a
//! smoother. [`MeshHierarchy::try_from_base_decomposed`] builds this rank's
//! partition of every level with the same process grid throughout, so each level
//! carries a halo plan whose links address the same neighbours the fine level
//! does, and asserts that each rank's local block nests 2:1 rather than silently
//! needing the cross-rank agglomeration above. That is what
//! `examples/bench_multigrid_vcycle` drives a V-cycle on.

use crate::halo::{HaloPeriodicity, HaloTopology};
use crate::uniform::{extent_offset, DecompositionError, UniformMesh, UniformMeshConfig};
use crate::{FvMesh, StructuredMesh};

/// A ladder of structured [`UniformMesh`] levels related by 2:1 cell-centered
/// coarsening, with restriction (fine → coarse) and prolongation (coarse → fine)
/// operators between adjacent levels.
///
/// Level `0` is the **finest**; increasing the index coarsens. A field at level
/// `l` is a flat `f64` slice of length `self.level(l).n_cells_total()` — the same
/// full, ghost-inclusive layout every other FIELD store uses — so the transfer
/// operators drop straight in beside the halo exchange and touch only interior
/// cells (ghosts are refilled by a per-level halo exchange, not by transfer).
pub struct MeshHierarchy {
    levels: Vec<UniformMesh>,
}

impl MeshHierarchy {
    /// Build `n_levels` levels from a finest-level config by successive 2:1
    /// coarsening. Every axis with more than one cell must stay divisible by two
    /// through the whole ladder (i.e. each finer level's interior count is even on
    /// that axis); a singleton axis (`n = 1`) is carried through unchanged.
    ///
    /// Panics with a clear message if a level cannot be halved, so a misconfigured
    /// ladder fails loudly at construction rather than silently transferring onto a
    /// mismatched grid.
    pub fn from_base(cfg: &UniformMeshConfig, n_levels: usize) -> Self {
        assert!(n_levels >= 1, "a hierarchy needs at least one level");
        let mut levels = Vec::with_capacity(n_levels);
        let mut cur = cfg.clone();
        for l in 0..n_levels {
            levels.push(UniformMesh::from_config(&cur));
            if l + 1 < n_levels {
                cur = coarsen_config(&cur);
            }
        }
        Self { levels }
    }

    /// Build `n_levels` levels of **this rank's local partition** of a decomposed
    /// ladder, by successive 2:1 coarsening of the *global* config.
    ///
    /// [`from_base`](Self::from_base) builds serial levels: every level is the
    /// whole domain on one rank, with an empty halo plan. That is enough to gate
    /// the transfer operators, but it cannot carry a *solver*, because a smoother
    /// riding on a decomposed mesh needs a per-level [`crate::HaloPlan`] whose
    /// links address the same neighbours the fine level does. This entry point
    /// builds exactly that: level `l` is
    /// [`UniformMesh::try_from_config_decomposed_periodic`] applied to the config
    /// coarsened `l` times, with the **same** `decomp` and `pos` throughout, so
    /// every level is split the same way and each one carries its own halo plan.
    ///
    /// # Local nesting is required, and checked
    ///
    /// [`restrict`](Self::restrict) and [`prolong`](Self::prolong) agglomerate
    /// *rank-local* children into *rank-local* parents — they never communicate.
    /// That is only the right operator if each rank's local block nests exactly:
    /// the fine local extent must be twice the coarse one on every refined axis,
    /// and the fine local *offset* into the global grid must be twice the coarse
    /// one. Both hold whenever each axis's global cell count is divisible by
    /// `decomp[axis] · 2^(n_levels-1)`, and both are asserted here, so a ladder
    /// that would silently need cross-rank agglomeration fails loudly at
    /// construction instead of transferring onto a misaligned grid.
    ///
    /// # Errors
    ///
    /// Returns the [`DecompositionError`] from the first level that cannot be
    /// built — in practice the **coarsest**, where the local interior is smallest
    /// and `ng` is most likely to exceed it. The refusal is a local property, so
    /// a caller under MPI should reduce the result across the communicator and
    /// fail the run collectively (same contract as
    /// [`UniformMesh::try_from_config_decomposed`]).
    ///
    /// # Panics
    ///
    /// Panics if a multi-cell axis cannot be halved (same as
    /// [`from_base`](Self::from_base)), or if the local blocks do not nest.
    pub fn try_from_base_decomposed(
        cfg: &UniformMeshConfig,
        n_levels: usize,
        decomp: [i32; 3],
        pos: [i32; 3],
        topology: HaloTopology,
        periodicity: HaloPeriodicity,
    ) -> Result<Self, DecompositionError> {
        assert!(n_levels >= 1, "a hierarchy needs at least one level");
        let mut levels = Vec::with_capacity(n_levels);
        let mut cur = cfg.clone();
        let mut prev: Option<([usize; 3], [usize; 3])> = None;
        for l in 0..n_levels {
            let global = [cur.nx, cur.ny, cur.nz];
            let (local_n, offset) = extent_offset(global, decomp, pos);
            if let Some((fine_local, fine_offset)) = prev {
                for a in 0..3 {
                    let r = if global[a] == 1 { 1 } else { 2 };
                    assert_eq!(
                        fine_local[a],
                        r * local_n[a],
                        "level {}/{l} do not nest on this rank: axis {a} local extent {} is not \
                         {r}x the coarse {} (global cells must be divisible by \
                         decomp[{a}] * 2^(n_levels-1); decomp {decomp:?}, pos {pos:?})",
                        l - 1,
                        fine_local[a],
                        local_n[a]
                    );
                    assert_eq!(
                        fine_offset[a],
                        r * offset[a],
                        "level {}/{l} do not nest on this rank: axis {a} local offset {} is not \
                         {r}x the coarse {} (decomp {decomp:?}, pos {pos:?})",
                        l - 1,
                        fine_offset[a],
                        offset[a]
                    );
                }
            }
            prev = Some((local_n, offset));
            levels.push(UniformMesh::try_from_config_decomposed_periodic(
                &cur,
                decomp,
                pos,
                topology,
                periodicity,
            )?);
            if l + 1 < n_levels {
                cur = coarsen_config(&cur);
            }
        }
        Ok(Self { levels })
    }

    /// Number of levels in the ladder.
    pub fn n_levels(&self) -> usize {
        self.levels.len()
    }

    /// The mesh at level `l` (`0` = finest).
    pub fn level(&self, l: usize) -> &UniformMesh {
        &self.levels[l]
    }

    /// The finest level (`0`).
    pub fn finest(&self) -> &UniformMesh {
        &self.levels[0]
    }

    /// The coarsest level (`n_levels - 1`).
    pub fn coarsest(&self) -> &UniformMesh {
        &self.levels[self.levels.len() - 1]
    }

    /// Per-axis coarsening ratio between fine level `l` and coarse level `l+1`
    /// (`2` on refined axes, `1` on singleton axes). Panics if the two levels are
    /// not related by an integer 2:1 (or 1:1) ratio on every axis.
    fn ratio(&self, fine_level: usize) -> [usize; 3] {
        let fd = self.levels[fine_level].dims();
        let cd = self.levels[fine_level + 1].dims();
        let mut r = [1usize; 3];
        for a in 0..3 {
            assert!(
                cd[a] >= 1 && fd[a] == cd[a] * (fd[a] / cd[a]) && (fd[a] / cd[a]) >= 1,
                "levels {fine_level}/{} are not 2:1 on axis {a}: fine {} vs coarse {}",
                fine_level + 1,
                fd[a],
                cd[a]
            );
            r[a] = fd[a] / cd[a];
        }
        r
    }

    /// **Restriction** — set each coarse cell to the **volume-weighted** mean of
    /// its fine children, mapping a field on fine level `fine_level` down onto
    /// coarse level `fine_level + 1`:
    ///
    /// ```text
    /// u_C = ( Σ_{f ∈ C} V_f · u_f ) / ( Σ_{f ∈ C} V_f )
    /// ```
    ///
    /// On a uniform grid every child has the same volume and this is the plain
    /// mean; on a stretched grid (`x_edges` / `y_edges` / `z_edges`) the children of one coarse
    /// cell do *not*, and the plain mean is not the finite-volume restriction. It
    /// loses the cell integral `Σ_C V_C u_C = Σ_f V_f u_f` and it is not the
    /// adjoint of [`prolong`](Self::prolong) under the volume-weighted inner
    /// product — both of which a conservative multigrid cycle relies on. The
    /// weighted form satisfies both to round-off, and still satisfies
    /// `R(P(x)) = x`.
    ///
    /// `fine` must be sized to `self.level(fine_level).n_cells_total()` and
    /// `coarse` to `self.level(fine_level + 1).n_cells_total()`; only interior
    /// coarse cells are written.
    pub fn restrict(&self, fine_level: usize, fine: &[f64], coarse: &mut [f64]) {
        let r = self.ratio(fine_level);
        let fmesh = &self.levels[fine_level];
        let cmesh = &self.levels[fine_level + 1];
        assert_eq!(
            fine.len(),
            fmesh.n_cells_total(),
            "fine slice size mismatch"
        );
        assert_eq!(
            coarse.len(),
            cmesh.n_cells_total(),
            "coarse slice size mismatch"
        );

        let cd = cmesh.dims();
        for ci in 0..cd[0] {
            for cj in 0..cd[1] {
                for ck in 0..cd[2] {
                    // Volume-weighted mean over the children, with the summed
                    // child volume as the denominator — not the child *count*,
                    // and not the coarse cell's own volume. Summing the children
                    // is what makes `Σ_C V_C u_C = Σ_f V_f u_f` and the adjoint
                    // identity hold to round-off even when the coarse geometry is
                    // only nested to round-off itself, and it is the same rule
                    // `field_amr::ForestMesh::restrict_to_base` uses.
                    let mut acc = 0.0;
                    let mut vol = 0.0;
                    for di in 0..r[0] {
                        for dj in 0..r[1] {
                            for dk in 0..r[2] {
                                let f = fmesh.idx(r[0] * ci + di, r[1] * cj + dj, r[2] * ck + dk);
                                let v = fmesh.cell_volume(f);
                                acc += fine[f] * v;
                                vol += v;
                            }
                        }
                    }
                    debug_assert!(vol > 0.0, "a coarse cell with no child volume");
                    coarse[cmesh.idx(ci, cj, ck)] = acc / vol;
                }
            }
        }
    }

    /// **Prolongation** — inject each coarse value into all of its fine children,
    /// mapping a field on coarse level `fine_level + 1` up onto fine level
    /// `fine_level`.
    ///
    /// `coarse` must be sized to `self.level(fine_level + 1).n_cells_total()` and
    /// `fine` to `self.level(fine_level).n_cells_total()`; only interior fine cells
    /// are written.
    pub fn prolong(&self, fine_level: usize, coarse: &[f64], fine: &mut [f64]) {
        let r = self.ratio(fine_level);
        let fmesh = &self.levels[fine_level];
        let cmesh = &self.levels[fine_level + 1];
        assert_eq!(
            coarse.len(),
            cmesh.n_cells_total(),
            "coarse slice size mismatch"
        );
        assert_eq!(
            fine.len(),
            fmesh.n_cells_total(),
            "fine slice size mismatch"
        );

        let cd = cmesh.dims();
        for ci in 0..cd[0] {
            for cj in 0..cd[1] {
                for ck in 0..cd[2] {
                    let v = coarse[cmesh.idx(ci, cj, ck)];
                    for di in 0..r[0] {
                        for dj in 0..r[1] {
                            for dk in 0..r[2] {
                                let f = fmesh.idx(r[0] * ci + di, r[1] * cj + dj, r[2] * ck + dk);
                                fine[f] = v;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Worst `max child volume / min child volume` over the coarse cells of the
    /// `fine_level` → `fine_level + 1` transfer — the ladder's **grading** at
    /// that rung, as one number.
    ///
    /// Pure geometry: it reads cell volumes and the agglomeration map and never
    /// touches a field, so it answers "what kind of ladder is this?" before any
    /// transfer or solve has run. Exactly `1.0` on a uniform ladder, and `1.0`
    /// is also the floor — the return value is the worst ratio or `1.0`,
    /// whichever is larger, so a ladder with no coarse cells does not report
    /// something below one.
    ///
    /// # Why a caller wants it
    ///
    /// - **As a guard on a test.** [`restrict`](Self::restrict) is a
    ///   volume-weighted mean, which degenerates to the plain mean when the
    ///   children are equal. A gate that distinguishes the two operators is
    ///   therefore vacuous at spread `1.0`: *both* rules pass and a green run
    ///   means nothing. `examples/bench_hierarchy_restrict` asserts a floor on
    ///   this before it believes its own result.
    /// - **As a solver decision.** Grading is what makes a point smoother's
    ///   convergence anisotropic, so a multigrid tier reads it to choose between
    ///   a point and a line/plane smoother, and to decide where to stop
    ///   coarsening. It accumulates down the ladder (each rung multiplies by the
    ///   stretch ratio the decimation keeps), so the coarse rungs are the graded
    ///   ones — the number per rung, not one for the whole ladder, is the point.
    ///
    /// # Panics
    ///
    /// If `fine_level + 1` is not a level, or the two levels are not related by
    /// an integer per-axis ratio (same contract as [`restrict`](Self::restrict)).
    #[must_use]
    pub fn child_volume_spread(&self, fine_level: usize) -> f64 {
        let r = self.ratio(fine_level);
        let fmesh = &self.levels[fine_level];
        let cmesh = &self.levels[fine_level + 1];
        let cd = cmesh.dims();
        let mut worst = 1.0f64;
        for ci in 0..cd[0] {
            for cj in 0..cd[1] {
                for ck in 0..cd[2] {
                    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
                    for di in 0..r[0] {
                        for dj in 0..r[1] {
                            for dk in 0..r[2] {
                                let v = fmesh.cell_volume(fmesh.idx(
                                    r[0] * ci + di,
                                    r[1] * cj + dj,
                                    r[2] * ck + dk,
                                ));
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                        }
                    }
                    worst = worst.max(hi / lo);
                }
            }
        }
        worst
    }
}

/// Halve a config's interior cell counts (axes with `n = 1` are left alone), and
/// decimate any explicit stretching edges so the coarse cell edges are a subset of
/// the fine ones. Panics if a multi-cell axis is not even.
fn coarsen_config(cfg: &UniformMeshConfig) -> UniformMeshConfig {
    let halve = |n: usize, axis: char| -> usize {
        if n <= 1 {
            1
        } else {
            assert!(
                n.is_multiple_of(2),
                "cannot coarsen a {n}-cell axis ({axis}) by two: not even"
            );
            n / 2
        }
    };
    // Coarse edges keep every other fine edge: node 0, 2, 4, … 2·nc = n.
    let decimate = |edges: &Option<Vec<f64>>, nc: usize| -> Option<Vec<f64>> {
        edges.as_ref().map(|e| (0..=nc).map(|i| e[2 * i]).collect())
    };
    // Order matters only for which axis an odd-extent config names in its
    // panic: base `main` evaluated y, then z, then x (x was inline in the
    // struct literal), and `odd_axis_is_rejected` records that message. Keeping
    // the order makes `x_edges` a strictly additive change here.
    let ny = halve(cfg.ny, 'y');
    let nz = halve(cfg.nz, 'z');
    let nx = halve(cfg.nx, 'x');
    UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: cfg.ng,
        bounds_lo: cfg.bounds_lo,
        bounds_hi: cfg.bounds_hi,
        x_edges: decimate(&cfg.x_edges, nx),
        y_edges: decimate(&cfg.y_edges, ny),
        z_edges: decimate(&cfg.z_edges, nz),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::{analytic_multilinear, interior_max_abs, volume_dot, volume_integral};
    use crate::FvMesh;

    fn base(nx: usize, ny: usize, nz: usize) -> UniformMeshConfig {
        UniformMeshConfig {
            nx,
            ny,
            nz,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0, 1.0, 1.0],
            x_edges: None,
            y_edges: None,
            z_edges: None,
        }
    }

    #[test]
    fn ladder_dims_halve_each_level() {
        let h = MeshHierarchy::from_base(&base(8, 8, 1), 3);
        assert_eq!(h.n_levels(), 3);
        assert_eq!(h.level(0).dims(), [8, 8, 1]);
        assert_eq!(h.level(1).dims(), [4, 4, 1]); // z stays 1
        assert_eq!(h.level(2).dims(), [2, 2, 1]);
    }

    #[test]
    fn restriction_of_prolongation_is_identity_on_a_manufactured_field() {
        // Acceptance test #1: R∘P = I. Build a two-level ladder, lay down a smooth
        // manufactured field on the COARSE level, prolong it to the fine level,
        // restrict it back, and require the round trip to reproduce the original
        // coarse field to machine precision.
        let h = MeshHierarchy::from_base(&base(8, 8, 4), 2);
        let fine = h.level(0);
        let coarse = h.level(1);

        // Manufactured coarse field: f(x,y,z) = sin(2πx)·cos(3πy) + z², sampled at
        // each coarse cell centroid. Nothing about R∘P=I depends on the choice — it
        // holds for ANY field — which is exactly the point: the identity is a
        // property of the operators, not of the data.
        use std::f64::consts::PI;
        let manufactured = |c: usize, m: &UniformMesh| -> f64 {
            let p = m.cell_centroid(c);
            (2.0 * PI * p[0]).sin() * (3.0 * PI * p[1]).cos() + p[2] * p[2]
        };
        let mut x_coarse = vec![0.0; coarse.n_cells_total()];
        for ci in 0..coarse.dims()[0] {
            for cj in 0..coarse.dims()[1] {
                for ck in 0..coarse.dims()[2] {
                    let idx = coarse.idx(ci, cj, ck);
                    x_coarse[idx] = manufactured(idx, coarse);
                }
            }
        }

        let mut x_fine = vec![0.0; fine.n_cells_total()];
        h.prolong(0, &x_coarse, &mut x_fine);

        let mut x_back = vec![0.0; coarse.n_cells_total()];
        h.restrict(0, &x_fine, &mut x_back);

        let mut max_err = 0.0f64;
        for ci in 0..coarse.dims()[0] {
            for cj in 0..coarse.dims()[1] {
                for ck in 0..coarse.dims()[2] {
                    let idx = coarse.idx(ci, cj, ck);
                    max_err = max_err.max((x_back[idx] - x_coarse[idx]).abs());
                }
            }
        }
        assert!(max_err < 1e-14, "R(P(x)) deviated from x by {max_err:e}");
    }

    #[test]
    fn prolongation_fills_every_child_with_its_parent() {
        // A direct check of the injection semantics behind the identity: set one
        // coarse cell to a distinctive value and confirm all 2×2×2 fine children
        // pick it up, with a coarse average that returns it.
        let h = MeshHierarchy::from_base(&base(4, 4, 4), 2);
        let coarse = h.level(1);
        let fine = h.level(0);
        let mut xc = vec![0.0; coarse.n_cells_total()];
        xc[coarse.idx(1, 1, 1)] = 7.5;
        let mut xf = vec![0.0; fine.n_cells_total()];
        h.prolong(0, &xc, &mut xf);
        for di in 0..2 {
            for dj in 0..2 {
                for dk in 0..2 {
                    assert_eq!(xf[fine.idx(2 + di, 2 + dj, 2 + dk)], 7.5);
                }
            }
        }
        let mut back = vec![0.0; coarse.n_cells_total()];
        h.restrict(0, &xf, &mut back);
        assert!((back[coarse.idx(1, 1, 1)] - 7.5).abs() < 1e-15);
    }

    #[test]
    #[should_panic(expected = "not even")]
    fn odd_axis_is_rejected() {
        // A 6→3→? ladder can't reach three levels: 3 is odd.
        MeshHierarchy::from_base(&base(6, 6, 1), 3);
    }

    // ── volume weighting: the unequal-child case ──

    /// A deterministic, non-symmetric smooth field, so neither identity can be
    /// satisfied by a cancellation that symmetry hands it for free.
    fn manufactured(c: [f64; 3], phase: f64) -> f64 {
        0.531 + 1.9 * c[0] - 2.7 * c[1]
            + 1.1 * c[2]
            + 3.3 * c[0] * c[1]
            + (1.7 * c[0] + 0.9 * c[1] - 1.3 * c[2] + phase).sin()
    }

    #[test]
    fn a_coarse_cell_is_the_volume_weighted_mean_of_unequal_children() {
        // The smallest case that tells the two rules apart: one coarse cell, two
        // children of volume 0.25 and 0.75 holding 4.0 and 1.0.
        //   volume-weighted: (0.25·4 + 0.75·1) / 1.0 = 1.75
        //   plain mean:      (4 + 1) / 2           = 2.50
        let cfg = UniformMeshConfig {
            nx: 1,
            ny: 2,
            nz: 1,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0; 3],
            x_edges: None,
            y_edges: Some(vec![0.0, 0.25, 1.0]),
            z_edges: None,
        };
        let h = MeshHierarchy::from_base(&cfg, 2);
        let fine = h.level(0);
        let coarse = h.level(1);
        assert_eq!(fine.dims(), [1, 2, 1]);
        assert_eq!(coarse.dims(), [1, 1, 1]);
        let (lo, hi) = (fine.idx(0, 0, 0), fine.idx(0, 1, 0));
        assert!(
            (fine.cell_volume(lo) - 0.25).abs() < 1e-16
                && (fine.cell_volume(hi) - 0.75).abs() < 1e-16,
            "the two children must have unequal volumes for this to test anything"
        );

        let mut uf = vec![0.0; fine.n_cells_total()];
        uf[lo] = 4.0;
        uf[hi] = 1.0;
        let mut uc = vec![0.0; coarse.n_cells_total()];
        h.restrict(0, &uf, &mut uc);
        let got = uc[coarse.idx(0, 0, 0)];
        assert!(
            (got - 1.75).abs() < 1e-15,
            "restriction must be volume-weighted: got {got}, want 1.75 \
             (the unweighted mean would be 2.5)"
        );
    }

    #[test]
    fn restriction_conserves_the_cell_integral_and_is_the_adjoint_of_prolongation() {
        // The two identities volume weighting buys, on every level of a ladder
        // whose coarse cells have unequal children, plus R(P(x)) = x, which the
        // weighting must not cost.
        let h = bench_stretched_ladder();
        for l in 0..h.n_levels() - 1 {
            let (integral_rel, adjoint_rel) =
                identities(&h, l, &|h, l, f, c| h.restrict(l, f, c));
            assert!(
                integral_rel < 1e-14,
                "level {l}: restriction lost the cell integral by {integral_rel:e} relative"
            );
            assert!(
                adjoint_rel < 1e-14,
                "level {l}: R is not the adjoint of P, off by {adjoint_rel:e} relative"
            );

            let (fine, coarse) = (h.level(l), h.level(l + 1));
            let (nf, nc) = (fine.n_cells_total(), coarse.n_cells_total());
            let x: Vec<f64> = (0..nc)
                .map(|c| 0.41 + (c as f64) * 0.013 - (c as f64 * 0.0027).cos())
                .collect();
            let mut px = vec![0.0; nf];
            h.prolong(l, &x, &mut px);
            let mut rpx = vec![0.0; nc];
            h.restrict(l, &px, &mut rpx);
            let err: Vec<f64> = (0..nc).map(|c| rpx[c] - x[c]).collect();
            let rpx_max = interior_max_abs(coarse, &err);
            assert!(
                rpx_max < 1e-14,
                "level {l}: R(P(x)) deviated by {rpx_max:e}"
            );
        }
    }

    #[test]
    fn a_uniform_ladder_still_restricts_to_the_plain_mean() {
        // Volume weighting must not move the uniform-grid answer: with equal child
        // volumes the weighted mean is the plain mean, to round-off.
        let h = MeshHierarchy::from_base(&base(8, 8, 4), 2);
        let fine = h.level(0);
        let coarse = h.level(1);
        let uf: Vec<f64> = (0..fine.n_cells_total())
            .map(|c| manufactured(fine.cell_centroid(c), 0.4))
            .collect();
        let mut uc = vec![0.0; coarse.n_cells_total()];
        h.restrict(0, &uf, &mut uc);
        let cd = coarse.dims();
        let mut worst = 0.0f64;
        for ci in 0..cd[0] {
            for cj in 0..cd[1] {
                for ck in 0..cd[2] {
                    let mut acc = 0.0;
                    for di in 0..2 {
                        for dj in 0..2 {
                            for dk in 0..2 {
                                acc += uf[fine.idx(2 * ci + di, 2 * cj + dj, 2 * ck + dk)];
                            }
                        }
                    }
                    worst = worst.max((uc[coarse.idx(ci, cj, ck)] - acc / 8.0).abs());
                }
            }
        }
        assert!(worst < 1e-15, "uniform restriction moved by {worst:e}");
    }

    /// The unconditional `acc / count` restriction this module used before — kept
    /// in the tests only, so the before/after numbers below stay reproducible.
    fn restrict_unweighted(h: &MeshHierarchy, l: usize, fine: &[f64], coarse: &mut [f64]) {
        let r = h.ratio(l);
        let fmesh = h.level(l);
        let cmesh = h.level(l + 1);
        let cd = cmesh.dims();
        let count = (r[0] * r[1] * r[2]) as f64;
        for ci in 0..cd[0] {
            for cj in 0..cd[1] {
                for ck in 0..cd[2] {
                    let mut acc = 0.0;
                    for di in 0..r[0] {
                        for dj in 0..r[1] {
                            for dk in 0..r[2] {
                                acc += fine
                                    [fmesh.idx(r[0] * ci + di, r[1] * cj + dj, r[2] * ck + dk)];
                            }
                        }
                    }
                    coarse[cmesh.idx(ci, cj, ck)] = acc / count;
                }
            }
        }
    }

    /// A restriction operator under test: `(hierarchy, level, fine, coarse_out)`.
    /// Named so `identities` does not trip `clippy::type_complexity` — which it
    /// did under clippy 1.96, before this alias, on `main` as well as here.
    type RestrictOp = dyn Fn(&MeshHierarchy, usize, &[f64], &mut [f64]);

    /// Both identities for one restriction operator on one level: `(cell-integral
    /// relative loss, relative adjointness error)`.
    fn identities(h: &MeshHierarchy, l: usize, restrict: &RestrictOp) -> (f64, f64) {
        let fine = h.level(l);
        let coarse = h.level(l + 1);
        let (nf, nc) = (fine.n_cells_total(), coarse.n_cells_total());

        let uf: Vec<f64> = (0..nf)
            .map(|c| manufactured(fine.cell_centroid(c), 0.0))
            .collect();
        let mut uc = vec![0.0; nc];
        restrict(h, l, &uf, &mut uc);
        let int_fine = volume_integral(fine, &uf);
        let int_coarse = volume_integral(coarse, &uc);
        let integral_rel = (int_coarse - int_fine).abs() / int_fine.abs();

        let x: Vec<f64> = (0..nc)
            .map(|c| 0.41 + (c as f64) * 0.013 - (c as f64 * 0.0027).cos())
            .collect();
        let mut px = vec![0.0; nf];
        h.prolong(l, &x, &mut px);
        let y: Vec<f64> = (0..nf)
            .map(|c| manufactured(fine.cell_centroid(c), 1.7))
            .collect();
        let mut ry = vec![0.0; nc];
        restrict(h, l, &y, &mut ry);
        let lhs = volume_dot(fine, &px, &y);
        let rhs = volume_dot(coarse, &x, &ry);
        let adjoint_rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs());
        (integral_rel, adjoint_rel)
    }

    /// `examples/bench_halo_partition`'s stretched hierarchy case: a 24x16x8 base
    /// over [1.3, 0.75, 0.45], three levels, y on geometric edges of ratio 1.12.
    /// `coarsen_config` decimates those edges, so each coarse cell's two y
    /// children differ in volume by the stretch ratio.
    fn bench_stretched_ladder() -> MeshHierarchy {
        let cfg = UniformMeshConfig {
            nx: 24,
            ny: 16,
            nz: 8,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.3, 0.75, 0.45],
            x_edges: None,
            y_edges: Some(UniformMeshConfig::geometric_edges(16, 0.0, 0.75, 1.12)),
            z_edges: None,
        };
        MeshHierarchy::from_base(&cfg, 3)
    }

    /// **Four levels, both stretchable axes graded at once, against a closed
    /// form.** The cases above stretch y alone over three levels and check the
    /// operator against itself. This one pushes the ladder to the depth a real
    /// V-cycle bottoms out at (32x32x8 down to 4x4x1, so the coarse limit is
    /// genuinely 2-D), grades y *and* z so a coarse cell's children differ in
    /// two directions at once, and checks the answer against something this
    /// module does not compute: for a multilinear `f`, restricting the exact
    /// fine cell averages must reproduce the exact *coarse* cell averages, cell
    /// by cell, read off the coarse mesh's own centroids.
    ///
    /// That is strictly stronger than the aggregate identities — it cannot be
    /// satisfied by an operator that merely moves the error around inside a
    /// coarse cell — and the unweighted mean fails it, which is asserted here
    /// too so the check cannot quietly become vacuous.
    #[test]
    fn a_four_level_ladder_stretched_on_two_axes_matches_the_closed_form() {
        let cfg = UniformMeshConfig {
            nx: 32,
            ny: 32,
            nz: 8,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.3, 0.75, 0.45],
            x_edges: None,
            y_edges: None,
            z_edges: None,
        }
        .geometric_y_edges(1.12)
        .geometric_z_edges(1.20);
        let h = MeshHierarchy::from_base(&cfg, 4);
        assert_eq!(h.n_levels(), 4);
        assert_eq!(h.coarsest().dims(), [4, 4, 1]);

        for l in 0..h.n_levels() - 1 {
            let (fine, coarse) = (h.level(l), h.level(l + 1));

            // The guard that this level tests anything: the children of a coarse
            // cell must actually differ in volume. `child_volume_spread` is the
            // worst ratio over *every* coarse cell, where this test used to
            // compare one hand-picked pair -- never weaker, and the same number
            // `examples/bench_hierarchy_restrict` gates its `SPREAD` band on.
            let spread = h.child_volume_spread(l);
            assert!(
                spread - 1.0 > 0.05,
                "level {l}: worst child-volume spread is only {spread:e}; the \
                 weighted and unweighted means would be the same operator here"
            );

            let uf: Vec<f64> = (0..fine.n_cells_total())
                .map(|c| analytic_multilinear(fine.cell_centroid(c)))
                .collect();
            let want: Vec<f64> = (0..coarse.n_cells_total())
                .map(|c| analytic_multilinear(coarse.cell_centroid(c)))
                .collect();
            let scale = interior_max_abs(coarse, &want);

            let mut got = vec![0.0; coarse.n_cells_total()];
            h.restrict(l, &uf, &mut got);
            let mut plain = vec![0.0; coarse.n_cells_total()];
            restrict_unweighted(&h, l, &uf, &mut plain);

            let worst = |v: &[f64]| {
                let err: Vec<f64> = (0..coarse.n_cells_total())
                    .map(|c| v[c] - want[c])
                    .collect();
                interior_max_abs(coarse, &err) / scale
            };
            let (w_weighted, w_plain) = (worst(&got), worst(&plain));
            let (integral_rel, adjoint_rel) = identities(&h, l, &|h, l, f, c| h.restrict(l, f, c));
            println!(
                "RESTRICT4 level={l} closed_form_rel={w_weighted:e} \
                 closed_form_rel_unweighted={w_plain:e} \
                 integral_rel={integral_rel:e} adjoint_rel={adjoint_rel:e}"
            );

            assert!(
                w_weighted < 1e-13,
                "level {l}: volume-weighted restriction missed the closed-form \
                 coarse cell average by {w_weighted:e} relative"
            );
            assert!(
                w_plain > 1e-5,
                "level {l}: the unweighted mean should miss the closed form \
                 visibly here, but it was off by only {w_plain:e} -- this check \
                 is no longer distinguishing the two operators"
            );
            assert!(
                integral_rel < 1e-13 && adjoint_rel < 1e-13,
                "level {l}: cell integral off by {integral_rel:e}, adjointness \
                 by {adjoint_rel:e}"
            );
        }
    }

    /// The same ladder graded on **x** instead of y — the case `coarsen_config`
    /// could not express before `x_edges` existed.
    fn x_graded_ladder(levels: usize) -> MeshHierarchy {
        let cfg = UniformMeshConfig {
            nx: 32,
            ny: 8,
            nz: 4,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [0.05, 0.4, 0.3],
            x_edges: Some(UniformMeshConfig::geometric_edges(32, 0.0, 0.05, 1.12)),
            y_edges: None,
            z_edges: None,
        };
        MeshHierarchy::from_base(&cfg, levels)
    }

    #[test]
    fn coarsening_decimates_x_edges_so_coarse_x_faces_are_a_subset_of_fine_ones() {
        let h = x_graded_ladder(3);
        // Every coarse x face must coincide *bitwise* with a fine one: the
        // decimation keeps nodes 0, 2, 4, ..., so coarse face i is fine face 2i.
        // Compare through the meshes' own geometry, not the config, so a bug in
        // the x half of the geometry build would show up here.
        for l in 0..h.n_levels() - 1 {
            let (f, c) = (h.level(l), h.level(l + 1));
            assert_eq!(c.dims()[0] * 2, f.dims()[0]);
            for i in 0..c.dims()[0] {
                // Coarse cell i spans fine cells 2i and 2i+1, so its width is
                // their sum and its centre their volume-free midpoint.
                let want = f.spacing(0, 2 * i) + f.spacing(0, 2 * i + 1);
                let got = c.spacing(0, i);
                assert!(
                    (got - want).abs() <= 1e-18 + 4e-16 * want,
                    "level {l}->{}: coarse x cell {i} width {got:e} != {want:e}",
                    l + 1
                );
            }
        }
    }

    #[test]
    fn the_transfer_pair_is_conservative_and_adjoint_on_an_x_graded_ladder() {
        // Band, stated before running: cell-integral loss and adjointness error
        // both below 1e-14 relative, and R(P(x)) = x exactly. This is the y-graded
        // gate transposed onto x; before `x_edges` the mesh could not be built.
        let h = x_graded_ladder(3);
        for l in 0..h.n_levels() - 1 {
            let (int_rel, adj_rel) = identities(&h, l, &|h, l, f, c| h.restrict(l, f, c));
            println!("XGRADED level={l} integral_rel={int_rel:e} adjoint_rel={adj_rel:e}");
            assert!(
                int_rel < 1.0e-14 && adj_rel < 1.0e-14,
                "level {l}: integral {int_rel:e}, adjointness {adj_rel:e}"
            );
        }
    }

    #[test]
    fn child_volume_spread_is_exactly_one_on_a_uniform_ladder() {
        // `1.0` and not `1.0 ± eps`: every child of a coarse cell on a uniform
        // ladder is built from the same bitwise dx/dy/dz, so `hi / lo` is a
        // number divided by itself. Gating it at exactly 1.0 is what makes the
        // uniform rung a *control* -- a mesh whose "uniform" cells differ in the
        // last bit would be caught here rather than absorbed into a tolerance.
        for dims in [[8, 8, 4], [8, 8, 1], [16, 4, 2]] {
            let h = MeshHierarchy::from_base(&base(dims[0], dims[1], dims[2]), 3);
            for l in 0..h.n_levels() - 1 {
                let spread = h.child_volume_spread(l);
                assert_eq!(
                    spread, 1.0,
                    "dims {dims:?} level {l}: a uniform ladder's children must \
                     be equal, got spread {spread:e}"
                );
            }
        }

        // A singleton axis coarsens 1:1, so the x-only ladder below has children
        // that differ in x alone -- still equal volumes, still exactly 1.0.
        let h = MeshHierarchy::from_base(&base(8, 1, 1), 2);
        assert_eq!(h.child_volume_spread(0), 1.0);
    }

    #[test]
    fn child_volume_spread_reports_the_grading_it_accumulates_down_the_ladder() {
        // On the four-level y1.12 / z1.20 ladder the children of a level-0
        // coarse cell differ by one y step times one z step, `1.12 * 1.20`, and
        // each coarsening squares the per-rung y and z ratios because the
        // decimation keeps every other edge. So the expected spread at rung `l`
        // is `(1.12 * 1.20)^(2^l)` -- a closed form, not a recorded number.
        let cfg = UniformMeshConfig {
            nx: 32,
            ny: 32,
            nz: 8,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.3, 0.75, 0.45],
            x_edges: None,
            y_edges: None,
            z_edges: None,
        }
        .geometric_y_edges(1.12)
        .geometric_z_edges(1.20);
        let h = MeshHierarchy::from_base(&cfg, 4);
        for l in 0..h.n_levels() - 1 {
            let want = (1.12f64 * 1.20).powi(1 << l);
            let got = h.child_volume_spread(l);
            let rel = (got - want).abs() / want;
            println!("SPREAD level={l} got={got:e} want={want:e} rel={rel:e}");
            assert!(
                rel < 1e-12,
                "level {l}: spread {got:e} is not the accumulated grading {want:e}"
            );
            assert!(
                got > 1.0,
                "level {l}: a graded ladder's spread must exceed 1"
            );
        }
    }

    #[test]
    fn the_unweighted_mean_is_what_volume_weighting_replaced() {
        // The recorded defect, measured in place so the before/after numbers stay
        // reproducible from `cargo test` alone. `examples/bench_halo_partition`
        // recorded 2.09e-04 and 4.36e-04 for `acc / count` on the level-0 -> 1
        // transfer of this exact ladder; the weighted operator must be at
        // round-off on both.
        let h = bench_stretched_ladder();
        let (old_int, old_adj) = identities(&h, 0, &|h, l, f, c| restrict_unweighted(h, l, f, c));
        let (new_int, new_adj) = identities(&h, 0, &|h, l, f, c| h.restrict(l, f, c));
        println!(
            "RESTRICT unweighted_integral_rel={old_int:e} unweighted_adjoint_rel={old_adj:e} \
             weighted_integral_rel={new_int:e} weighted_adjoint_rel={new_adj:e}"
        );
        assert!(
            old_int > 1.0e-5 && old_adj > 1.0e-5,
            "the unweighted mean should be visibly non-conservative here; \
             got integral {old_int:e}, adjointness {old_adj:e}"
        );
        assert!(
            new_int < 1.0e-14 && new_adj < 1.0e-14,
            "volume-weighted restriction: cell-integral loss {new_int:e} and \
             adjointness error {new_adj:e} (unweighted, same ladder: \
             {old_int:e} and {old_adj:e})"
        );
    }
}
