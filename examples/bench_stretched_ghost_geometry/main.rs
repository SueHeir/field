//! `bench_stretched_ghost_geometry` — an exact geometric identity gate on a
//! deliberately stretched mesh.
//!
//! # What it gates, and why that is a gate and not a demo
//!
//! Every cell-centred scheme on this substrate derives its fluxes from three
//! numbers per cell: the centroid, the cell volume, and the face areas. Inside a
//! rank's owned block those come from the global edge array and are not in
//! dispute. In the **ghost band** they used to come from a uniform-spacing
//! assumption, and on a graded mesh that is simply wrong — which corrupts any
//! gradient taken across a block boundary, silently, because a wrong ghost
//! *geometry* produces a plausible number rather than a `NaN`.
//!
//! The substrate now has one law for the whole band, and this binary is the
//! measurement that it holds. For every ghost cell, on every rank, at every
//! decomposition in the ladder, it compares the mesh's own
//! [`FvMesh::cell_centroid`] and [`FvMesh::cell_volume`] against the **closed
//! form** of the continued stretching law:
//!
//! ```text
//!   E(k) = lo + (hi - lo) * (r^k - 1) / (r^n - 1),   k = 0 ..= n
//! ```
//!
//! That is the same grading `UniformMeshConfig::geometric_edges` produces, but
//! evaluated by a different expression — the substrate accumulates unit widths
//! `r^i` and renormalises by their sum, this binary evaluates the partial-sum
//! identity directly. So agreement is a real check at round-off level and not a
//! tautology, and disagreement at any larger scale is a defect.
//!
//! # The four identities
//!
//! 1. **In-domain ghost (an adjacent rank owns it).** Its edges are *the global
//!    edges*, so its centre and volume must equal the closed form to round-off,
//!    and must equal its owner's own values **bitwise** after a halo exchange.
//!    This is the identity whose failure was measured at 4.04e-02 on a
//!    1.12-stretched 20-cell axis (`field_core`'s
//!    `the_extrapolated_ghost_band_is_what_slicing_replaced`) before the band was
//!    sliced rather than extrapolated off the *local* end spacing.
//! 2. **Wrapped ghost (a periodic axis owns it, one period away).** Its centre
//!    must equal the closed form's periodic image — `E(k mod n)` displaced by
//!    whole periods — and its width must be its owner's width. This is the half
//!    that was still wrong: the band was continued linearly off the *opposite*
//!    end's spacing, so on a 1.12-stretched 20-cell axis a wrapped ghost's
//!    volume was out by the first-to-last cell ratio, 1.12^19 = 8.6. The binary
//!    reports what that old rule would have given (`legacy_*`) alongside the new
//!    number, so the before column is reproducible from the gate itself.
//! 3. **Out-of-domain ghost (a physical boundary; nothing owns it).** There the
//!    substrate continues the *end spacing* linearly, which is a modelling
//!    choice for a boundary-condition band and not an identity. The binary gates
//!    that the choice is the documented one, and separately **measures** how far
//!    it is from continuing the geometric law — the honest weakness, reported as
//!    `outside_geometric_gap_rel`.
//! 4. **Face-area closure, per cell.** Summing the signed outward face areas of
//!    a closed cell gives exactly zero on each axis, and summing their
//!    magnitudes gives `2(dx·dy + dy·dz + dz·dx)`. Walking
//!    [`FvMesh::for_each_face`] and accumulating into the owner with `+` and the
//!    other with `−` therefore pins the *face* half of the geometry — areas and
//!    which cells a face joins — which the centroid/volume checks do not see.
//!
//! # Why the ladder runs at 1, 2 and 4 ranks
//!
//! Serial is the control: with one rank the owned block is the whole domain, so
//! only the boundary band exists and identities 1 and 2 reduce to the interior.
//! At 2 and 4 ranks the ghost band straddles a rank boundary on a graded axis,
//! which is the only configuration in which a uniform-spacing assumption in the
//! band can be observed at all. The grid is deliberately not divisible by 2 or
//! 4 on any axis, so the ranks get *unequal* extents and the local end spacing a
//! wrong implementation would reach for differs per rank.
//!
//! # Second consumers
//!
//! None of this is CFD. `dev_field_fem` reads ghost geometry to build element
//! Jacobians on graded elements, and a conduction tier that grades its mesh into
//! a heated surface to resolve a thermal front needs the same ghost metrics at
//! the surface. Both would carry the same defect, so the gate belongs to the
//! substrate's own example set.

use std::env;
use std::process;

use field_core::prelude::*;
use field_core::uniform::{extent_offset, factor_decomposition, rank_position};
use field_core::verify::{HaloGeometry, POISON};
use field_core::{halo_exchange_forward_all, FieldRegistry};
use grass_io::{load_toml, Config};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};
use serde::Deserialize;

// ───────────────────────── configuration ─────────────────────────

/// The ladder this binary walks inside one launch: every ghost width crossed
/// with every stretch ratio. Rank count, periodicity and halo topology are set
/// per launch by `sweep.py`, because those change the `mpirun` invocation.
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
struct GeomCase {
    /// Ghost widths to gate. 1 is the narrowest a plan can carry, 2 the usual
    /// MUSCL width, 3 a 7-point-per-side stencil. The defect this gates grows
    /// with `ng` (the band reaches further into a region where the local and
    /// global spacings differ more), so the ladder must not stop at 1.
    ng_ladder: Vec<usize>,
    /// Geometric common ratios for the y axis. `1.0` is the uniform control —
    /// it must pass identically, which is what says the gate has not simply
    /// become a stretched-mesh-only check. The z axis uses the *reciprocal*, so
    /// y clusters at its low end and z at its high end and a y/z transpose
    /// cannot pass by symmetry.
    stretch_ratios: Vec<f64>,
}

impl Default for GeomCase {
    fn default() -> Self {
        Self {
            ng_ladder: vec![1, 2, 3],
            stretch_ratios: vec![1.0, 1.12, 1.35],
        }
    }
}

// ───────────────────────── the independent closed form ─────────────────────────

/// The geometric stretching law of one axis, in closed form.
///
/// `UniformMeshConfig::geometric_edges` builds the same grading by accumulating
/// unit widths `r^i`, dividing by their total and pinning the far edge; this
/// evaluates the partial-sum identity `(r^k − 1)/(r^n − 1)` instead. The two are
/// algebraically identical and numerically independent, which is what makes a
/// comparison between them a measurement rather than a restatement.
#[derive(Clone, Debug)]
struct StretchLaw {
    lo: f64,
    hi: f64,
    n: usize,
    ratio: f64,
}

impl StretchLaw {
    fn new(lo: f64, hi: f64, n: usize, ratio: f64) -> Self {
        assert!(n >= 1 && ratio.is_finite() && ratio > 0.0);
        Self { lo, hi, n, ratio }
    }

    /// Total extent — and, on a periodic axis, the period.
    fn period(&self) -> f64 {
        self.hi - self.lo
    }

    /// Edge `k` of the global array, `0 ..= n`.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn edge_in(&self, k: usize) -> f64 {
        assert!(k <= self.n);
        if k == 0 {
            self.lo
        } else if k == self.n {
            // Pinned, exactly as the substrate pins it, so the domain length
            // carries no accumulated drift.
            self.hi
        } else if self.ratio == 1.0 {
            self.lo + (k as f64) * (self.hi - self.lo) / (self.n as f64)
        } else {
            let num = self.ratio.powi(k as i32) - 1.0;
            let den = self.ratio.powi(self.n as i32) - 1.0;
            self.lo + (self.hi - self.lo) * num / den
        }
    }

    /// Edge at any **signed** global index, under the law the substrate
    /// documents: inside the array it is that edge; outside it on a periodic
    /// axis it is the periodic image; outside it on a non-periodic axis it is the
    /// linear continuation of the end spacing.
    #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
    fn edge(&self, g: i64, periodic: bool) -> f64 {
        let n = self.n as i64;
        if (0..=n).contains(&g) {
            self.edge_in(g as usize)
        } else if periodic {
            self.edge_in(g.rem_euclid(n) as usize) + (g.div_euclid(n) as f64) * self.period()
        } else if g < 0 {
            let d = self.edge_in(1) - self.edge_in(0);
            self.edge_in(0) + (g as f64) * d
        } else {
            let d = self.edge_in(self.n) - self.edge_in(self.n - 1);
            self.edge_in(self.n) + ((g - n) as f64) * d
        }
    }

    /// What the **pre-fix** rule gave outside the array on *either* side: a
    /// linear continuation off the near end's spacing, with no wrap. Reported so
    /// the defect's magnitude is a number this gate itself produces.
    #[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
    fn legacy_edge(&self, g: i64) -> f64 {
        self.edge(g, false)
    }

    /// The *geometric* continuation of the law past the end of the domain —
    /// `r^k` evaluated at a non-integer-in-range `k`. This is **not** what the
    /// substrate does on a non-periodic axis and must not be gated; it is the
    /// yardstick for how much the boundary band's linear continuation differs
    /// from continuing the grading, which is the honest weakness of identity 3.
    #[allow(clippy::cast_precision_loss)]
    fn geometric_continuation(&self, g: i64) -> f64 {
        if self.ratio == 1.0 {
            return self.lo + (g as f64) * (self.hi - self.lo) / (self.n as f64);
        }
        let num = self.ratio.powf(g as f64) - 1.0;
        let den = self.ratio.powi(i32::try_from(self.n).expect("n fits i32")) - 1.0;
        self.lo + (self.hi - self.lo) * num / den
    }
}

// ───────────────────────── exchanged geometry ─────────────────────────

/// The owner's own geometry, moved through the halo so a ghost can be compared
/// against the rank that owns it rather than only against an oracle. Two
/// columns, because the centroid and the volume fail independently: a wrong
/// ghost *width* with a right centre is exactly what a mirrored band gives.
#[derive(FieldData, Default)]
struct Geo {
    /// Owner's `cell_centroid`.
    #[forward]
    c: Vec<[f64; 3]>,
    /// Owner's `cell_volume`.
    #[forward]
    v: Vec<f64>,
}

// ───────────────────────── one case's measurements ─────────────────────────

/// Running maximum of a deviation, plus how many samples it saw.
#[derive(Clone, Copy, Debug, Default)]
struct Dev {
    max: f64,
    n: usize,
}

impl Dev {
    fn see(&mut self, v: f64) {
        self.n += 1;
        if v > self.max {
            self.max = v;
        }
    }
}

/// Everything one `(ng, ratio)` rung measures, already reduced across the
/// communicator.
#[derive(Clone, Debug, Default)]
struct CaseResult {
    ng: usize,
    ratio_y: f64,
    ratio_z: f64,
    refused: bool,
    // counts
    interior_cells: f64,
    inside_ghosts: f64,
    wrapped_ghosts: f64,
    outside_ghosts: f64,
    // identity 0: the owner's own geometry against the closed form
    interior_centre_rel: f64,
    interior_volume_rel: f64,
    // identity 1
    inside_centre_rel: f64,
    inside_volume_rel: f64,
    // identity 2
    wrapped_centre_rel: f64,
    wrapped_volume_rel: f64,
    legacy_wrapped_centre_rel: f64,
    legacy_wrapped_volume_rel: f64,
    // identity 3
    outside_centre_rel: f64,
    outside_volume_rel: f64,
    outside_geometric_gap_rel: f64,
    // identity 4
    closure_max_abs: f64,
    area_sum_rel: f64,
    // the exchange
    xchg_adjacent_centre_abs: f64,
    xchg_adjacent_volume_abs: f64,
    xchg_wrapped_centre_rel: f64,
    xchg_wrapped_volume_rel: f64,
    poisoned_ghosts: f64,
    diagonal_unfilled: f64,
    unowned_writes: f64,
}

// ───────────────────────── the measurement ─────────────────────────

#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn run_geom(
    grid: &UniformMeshConfig,
    case: &GeomCase,
    comm: &MpiCommBackend,
    decomp: [i32; 3],
    topology: HaloTopology,
    periodicity: HaloPeriodicity,
) -> Vec<CaseResult> {
    let rank = comm.rank();
    let pos = rank_position(rank, decomp);
    let global = [grid.nx, grid.ny, grid.nz];
    let mut out = Vec::new();
    // Max across the communicator. `all_reduce_max_f64` does not exist on the
    // backend; negating a min is the same reduction and is what the sibling
    // benches use.
    let rmax = |x: f64| -> f64 { -comm.all_reduce_min_f64(-x) };
    let rsum = |x: f64| -> f64 { comm.all_reduce_sum_f64(x) };

    for &ng in &case.ng_ladder {
        for &ratio_y in &case.stretch_ratios {
            let ratio_z = 1.0 / ratio_y;
            let mut cfg = grid.clone();
            cfg.ng = ng;
            cfg = cfg.geometric_y_edges(ratio_y).geometric_z_edges(ratio_z);

            let mesh = UniformMesh::try_from_config_decomposed_periodic(
                &cfg,
                decomp,
                pos,
                topology,
                periodicity,
            );
            // A refusal is a *local* property (unequal extents), so agree on it
            // collectively before either branch runs a collective of its own.
            let any_refused = rmax(if mesh.is_ok() { 0.0 } else { 1.0 }) > 0.5;
            if any_refused {
                out.push(CaseResult {
                    ng,
                    ratio_y,
                    ratio_z,
                    refused: true,
                    ..Default::default()
                });
                continue;
            }
            let mesh = mesh.expect("agreed non-refusal");
            let (extent, offset) = extent_offset(global, decomp, pos);
            assert_eq!(
                mesh.dims(),
                extent,
                "local extent disagrees with the partition"
            );

            let law = [
                StretchLaw::new(cfg.bounds_lo[0], cfg.bounds_hi[0], cfg.nx, 1.0),
                StretchLaw::new(cfg.bounds_lo[1], cfg.bounds_hi[1], cfg.ny, ratio_y),
                StretchLaw::new(cfg.bounds_lo[2], cfg.bounds_hi[2], cfg.nz, ratio_z),
            ];
            let per = periodicity.axes;
            let span = [law[0].period(), law[1].period(), law[2].period()];
            let geom = HaloGeometry::from_mesh(&mesh, offset, global).with_periodicity(per);

            // Signed global cell index of a raw index, and the winding number per
            // axis (how many whole periods the ghost sits from its owner).
            let signed = |raw: [usize; 3]| -> [i64; 3] {
                let mut g = [0i64; 3];
                for a in 0..3 {
                    g[a] = offset[a] as i64 + raw[a] as i64 - ng as i64;
                }
                g
            };
            let winding = |g: [i64; 3]| -> [i64; 3] {
                let mut w = [0i64; 3];
                for a in 0..3 {
                    let n = global[a] as i64;
                    if !(0..n).contains(&g[a]) {
                        w[a] = g[a].div_euclid(n);
                    }
                }
                w
            };
            // Centre and volume the law predicts for a signed global cell index.
            let law_centre_volume = |g: [i64; 3], periodic: [bool; 3]| -> ([f64; 3], f64) {
                let mut c = [0.0f64; 3];
                let mut v = 1.0f64;
                for a in 0..3 {
                    let e0 = law[a].edge(g[a], periodic[a]);
                    let e1 = law[a].edge(g[a] + 1, periodic[a]);
                    c[a] = 0.5 * (e0 + e1);
                    v *= e1 - e0;
                }
                (c, v)
            };

            let mut interior_c = Dev::default();
            let mut interior_v = Dev::default();
            let mut inside_c = Dev::default();
            let mut inside_v = Dev::default();
            let mut wrapped_c = Dev::default();
            let mut wrapped_v = Dev::default();
            let mut legacy_wrapped_c = Dev::default();
            let mut legacy_wrapped_v = Dev::default();
            let mut outside_c = Dev::default();
            let mut outside_v = Dev::default();
            let mut outside_gap = Dev::default();

            // ── identity 0: the owner's own cells against the closed form ──
            for i in 0..extent[0] {
                for j in 0..extent[1] {
                    for k in 0..extent[2] {
                        let c = mesh.idx(i, j, k);
                        let g = [
                            (offset[0] + i) as i64,
                            (offset[1] + j) as i64,
                            (offset[2] + k) as i64,
                        ];
                        let (wc, wv) = law_centre_volume(g, [false; 3]);
                        let gc = mesh.cell_centroid(c);
                        for a in 0..3 {
                            interior_c.see((gc[a] - wc[a]).abs() / span[a]);
                        }
                        interior_v.see((mesh.cell_volume(c) - wv).abs() / wv);
                    }
                }
            }

            // ── identities 1, 2, 3: every ghost, bucketed by what owns it ──
            geom.for_each_ghost(&mesh, &mut |raw, c, _owner, _class| {
                let g = signed(raw);
                let mut outside = false;
                let mut wrapped = false;
                for a in 0..3 {
                    let n = global[a] as i64;
                    if (0..n).contains(&g[a]) {
                        continue;
                    }
                    if per[a] {
                        wrapped = true;
                    } else {
                        outside = true;
                    }
                }
                let gc = mesh.cell_centroid(c);
                let gv = mesh.cell_volume(c);
                let (wc, wv) = law_centre_volume(g, per);
                if outside {
                    // The documented linear continuation at a physical boundary.
                    for a in 0..3 {
                        outside_c.see((gc[a] - wc[a]).abs() / span[a]);
                    }
                    outside_v.see((gv - wv).abs() / wv);
                    // ...and how far that is from continuing the grading.
                    let mut gap = 0.0f64;
                    for a in 0..3 {
                        let n = global[a] as i64;
                        if (0..n).contains(&g[a]) || per[a] {
                            continue;
                        }
                        let e0 = law[a].geometric_continuation(g[a]);
                        let e1 = law[a].geometric_continuation(g[a] + 1);
                        gap = gap.max((gc[a] - 0.5 * (e0 + e1)).abs() / span[a]);
                    }
                    outside_gap.see(gap);
                } else if wrapped {
                    for a in 0..3 {
                        wrapped_c.see((gc[a] - wc[a]).abs() / span[a]);
                    }
                    wrapped_v.see((gv - wv).abs() / wv);
                    // What the pre-fix rule would have put here.
                    let mut lc = [0.0f64; 3];
                    let mut lv = 1.0f64;
                    for a in 0..3 {
                        let e0 = law[a].legacy_edge(g[a]);
                        let e1 = law[a].legacy_edge(g[a] + 1);
                        lc[a] = 0.5 * (e0 + e1);
                        lv *= e1 - e0;
                    }
                    for a in 0..3 {
                        legacy_wrapped_c.see((lc[a] - wc[a]).abs() / span[a]);
                    }
                    legacy_wrapped_v.see((lv - wv).abs() / wv);
                } else {
                    for a in 0..3 {
                        inside_c.see((gc[a] - wc[a]).abs() / span[a]);
                    }
                    inside_v.see((gv - wv).abs() / wv);
                }
            });

            // ── identity 4: per-cell face-area closure ──
            let n_total = mesh.n_cells_total();
            let mut net = vec![[0.0f64; 3]; n_total];
            let mut abs_sum = vec![0.0f64; n_total];
            mesh.for_each_face(&mut |f| {
                let mag = (f.area_normal[0].abs())
                    .max(f.area_normal[1].abs())
                    .max(f.area_normal[2].abs());
                for (a, &an) in f.area_normal.iter().enumerate() {
                    net[f.owner][a] += an;
                    net[f.other][a] -= an;
                }
                abs_sum[f.owner] += mag;
                abs_sum[f.other] += mag;
            });
            let mut closure = Dev::default();
            let mut area_sum = Dev::default();
            for i in 0..extent[0] {
                for j in 0..extent[1] {
                    for k in 0..extent[2] {
                        let c = mesh.idx(i, j, k);
                        for &comp in &net[c] {
                            closure.see(comp.abs());
                        }
                        let (dx, dy, dz) =
                            (mesh.spacing(0, i), mesh.spacing(1, j), mesh.spacing(2, k));
                        let want = 2.0 * (dx * dy + dy * dz + dz * dx);
                        area_sum.see((abs_sum[c] - want).abs() / want);
                    }
                }
            }

            // ── the exchange: a ghost against the rank that owns it ──
            let mut reg = FieldRegistry::new();
            reg.register(Geo::default());
            reg.resize_all(n_total);
            {
                let mut gf = reg.get_mut::<Geo>().expect("Geo registered");
                for c in 0..n_total {
                    if mesh.is_local_cell(c) {
                        gf.c[c] = mesh.cell_centroid(c);
                        gf.v[c] = mesh.cell_volume(c);
                    } else {
                        gf.c[c] = [POISON; 3];
                        gf.v[c] = POISON;
                    }
                }
            }
            halo_exchange_forward_all(mesh.halo_plan(), &reg, comm);
            let mut xadj_c = Dev::default();
            let mut xadj_v = Dev::default();
            let mut xwrap_c = Dev::default();
            let mut xwrap_v = Dev::default();
            let mut poisoned = 0usize;
            let mut diagonal_unfilled = 0usize;
            let mut unowned = 0usize;
            let face_only = topology == HaloTopology::FaceOnly;
            {
                let gf = reg.get::<Geo>().expect("Geo registered");
                geom.for_each_ghost(&mesh, &mut |raw, c, owner, class| {
                    let got_poison = gf.v[c] == POISON;
                    match owner {
                        None => {
                            // Nothing owns it: a correct plan must not have
                            // written it. The negative control.
                            if !got_poison {
                                unowned += 1;
                            }
                        }
                        Some(_) => {
                            if got_poison {
                                // A face-only plan never writes an edge or corner
                                // ghost even when one is owned — documented, and
                                // counted separately so the real failure (an owned
                                // ghost a plan promised to fill and did not) stays
                                // a gate at zero. Its *geometry* is still checked
                                // above, which does not depend on the exchange.
                                if face_only && !class.reachable_by_face_only() {
                                    diagonal_unfilled += 1;
                                } else {
                                    poisoned += 1;
                                }
                                return;
                            }
                            let g = signed(raw);
                            let w = winding(g);
                            let mine = mesh.cell_centroid(c);
                            let theirs = gf.c[c];
                            let wrapped = w.iter().any(|&wi| wi != 0);
                            for a in 0..3 {
                                let shift = (w[a] as f64) * span[a];
                                let d = (mine[a] - theirs[a] - shift).abs();
                                if wrapped {
                                    xwrap_c.see(d / span[a]);
                                } else {
                                    xadj_c.see(d);
                                }
                            }
                            let dv = (mesh.cell_volume(c) - gf.v[c]).abs();
                            if wrapped {
                                xwrap_v.see(dv / gf.v[c]);
                            } else {
                                xadj_v.see(dv);
                            }
                        }
                    }
                });
            }

            out.push(CaseResult {
                ng,
                ratio_y,
                ratio_z,
                refused: false,
                interior_cells: rsum(interior_c.n as f64 / 3.0),
                inside_ghosts: rsum(inside_c.n as f64 / 3.0),
                wrapped_ghosts: rsum(wrapped_c.n as f64 / 3.0),
                outside_ghosts: rsum(outside_c.n as f64 / 3.0),
                interior_centre_rel: rmax(interior_c.max),
                interior_volume_rel: rmax(interior_v.max),
                inside_centre_rel: rmax(inside_c.max),
                inside_volume_rel: rmax(inside_v.max),
                wrapped_centre_rel: rmax(wrapped_c.max),
                wrapped_volume_rel: rmax(wrapped_v.max),
                legacy_wrapped_centre_rel: rmax(legacy_wrapped_c.max),
                legacy_wrapped_volume_rel: rmax(legacy_wrapped_v.max),
                outside_centre_rel: rmax(outside_c.max),
                outside_volume_rel: rmax(outside_v.max),
                outside_geometric_gap_rel: rmax(outside_gap.max),
                closure_max_abs: rmax(closure.max),
                area_sum_rel: rmax(area_sum.max),
                xchg_adjacent_centre_abs: rmax(xadj_c.max),
                xchg_adjacent_volume_abs: rmax(xadj_v.max),
                xchg_wrapped_centre_rel: rmax(xwrap_c.max),
                xchg_wrapped_volume_rel: rmax(xwrap_v.max),
                poisoned_ghosts: rsum(poisoned as f64),
                diagonal_unfilled: rsum(diagonal_unfilled as f64),
                unowned_writes: rsum(unowned as f64),
            });
        }
    }
    out
}

// ───────────────────────── CLI ─────────────────────────

fn parse_periodic(s: &str) -> HaloPeriodicity {
    if s == "none" {
        return HaloPeriodicity::NONE;
    }
    if s == "all" {
        return HaloPeriodicity::ALL;
    }
    let mut axes = [false; 3];
    for ch in s.chars() {
        match ch {
            'x' => axes[0] = true,
            'y' => axes[1] = true,
            'z' => axes[2] = true,
            _ => {
                eprintln!("--periodic must be none|all or a subset of xyz, got {s}");
                process::exit(64);
            }
        }
    }
    HaloPeriodicity::on(axes)
}

fn parse_decomp(s: &str) -> [i32; 3] {
    let v: Vec<i32> = s
        .split(',')
        .map(|t| t.trim().parse().expect("--decomp a,b,c"))
        .collect();
    assert_eq!(v.len(), 3, "--decomp needs three comma-separated integers");
    [v[0], v[1], v[2]]
}

fn periodic_tag(p: HaloPeriodicity) -> String {
    if !p.any() {
        return "none".to_string();
    }
    let mut s = String::new();
    for (a, name) in ['x', 'y', 'z'].iter().enumerate() {
        if p.axis(a) {
            s.push(*name);
        }
    }
    s
}

fn usage() -> ! {
    eprintln!(
        "usage: bench_stretched_ghost_geometry geom <config.toml> \
         [--periodic none|all|<subset of xyz>] [--topology face_only|full26] [--decomp a,b,c]"
    );
    process::exit(64);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
    }
    let mode = args[1].clone();
    let path = args[2].clone();
    let mut forced: Option<[i32; 3]> = None;
    let mut topology = HaloTopology::Full26;
    let mut periodicity = HaloPeriodicity::NONE;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--periodic" => {
                periodicity = parse_periodic(&args[i + 1]);
                i += 2;
            }
            "--topology" => {
                topology = match args[i + 1].as_str() {
                    "face_only" => HaloTopology::FaceOnly,
                    "full26" => HaloTopology::Full26,
                    other => {
                        eprintln!("--topology must be face_only or full26, got {other}");
                        usage();
                    }
                };
                i += 2;
            }
            "--decomp" => {
                forced = Some(parse_decomp(&args[i + 1]));
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
            }
        }
    }
    if mode != "geom" {
        eprintln!("unknown mode: {mode}");
        usage();
    }

    let cfg = Config::from_table(load_toml(&path));
    let grid: UniformMeshConfig = cfg.section("grid");
    let case: GeomCase = cfg.section("geom");

    let world = get_mpi_world();
    let mut comm = MpiCommBackend::new(world);
    let size = comm.size();
    let rank = comm.rank();
    let global = [grid.nx, grid.ny, grid.nz];
    let decomp = forced.unwrap_or_else(|| {
        factor_decomposition(size, global).expect("rank count must decompose over this grid")
    });
    assert_eq!(
        decomp[0] * decomp[1] * decomp[2],
        size,
        "decomposition {decomp:?} must cover all {size} ranks"
    );
    comm.set_processor_grid(decomp, rank_position(rank, decomp));

    let results = run_geom(&grid, &case, &comm, decomp, topology, periodicity);

    if rank == 0 {
        let tag = periodic_tag(periodicity);
        let topo = match topology {
            HaloTopology::FaceOnly => "face_only",
            HaloTopology::Full26 => "full26",
        };
        for r in &results {
            println!(
                "GEOM ranks={size} decomp={},{},{} ng={} ratio_y={:.6} ratio_z={:.6} \
                 periodic={tag} topology={topo} refused={} \
                 interior_cells={:.0} inside_ghosts={:.0} wrapped_ghosts={:.0} \
                 outside_ghosts={:.0} \
                 interior_centre_rel={:.6e} interior_volume_rel={:.6e} \
                 inside_centre_rel={:.6e} inside_volume_rel={:.6e} \
                 wrapped_centre_rel={:.6e} wrapped_volume_rel={:.6e} \
                 legacy_wrapped_centre_rel={:.6e} legacy_wrapped_volume_rel={:.6e} \
                 outside_centre_rel={:.6e} outside_volume_rel={:.6e} \
                 outside_geometric_gap_rel={:.6e} \
                 closure_max_abs={:.6e} area_sum_rel={:.6e} \
                 xchg_adjacent_centre_abs={:.6e} xchg_adjacent_volume_abs={:.6e} \
                 xchg_wrapped_centre_rel={:.6e} xchg_wrapped_volume_rel={:.6e} \
                 poisoned_ghosts={:.0} diagonal_unfilled={:.0} unowned_writes={:.0}",
                decomp[0],
                decomp[1],
                decomp[2],
                r.ng,
                r.ratio_y,
                r.ratio_z,
                u8::from(r.refused),
                r.interior_cells,
                r.inside_ghosts,
                r.wrapped_ghosts,
                r.outside_ghosts,
                r.interior_centre_rel,
                r.interior_volume_rel,
                r.inside_centre_rel,
                r.inside_volume_rel,
                r.wrapped_centre_rel,
                r.wrapped_volume_rel,
                r.legacy_wrapped_centre_rel,
                r.legacy_wrapped_volume_rel,
                r.outside_centre_rel,
                r.outside_volume_rel,
                r.outside_geometric_gap_rel,
                r.closure_max_abs,
                r.area_sum_rel,
                r.xchg_adjacent_centre_abs,
                r.xchg_adjacent_volume_abs,
                r.xchg_wrapped_centre_rel,
                r.xchg_wrapped_volume_rel,
                r.poisoned_ghosts,
                r.diagonal_unfilled,
                r.unowned_writes,
            );
        }
        println!("RESULT mode=geom ranks={size} cases={}", results.len());
    }

    finalize_mpi();
}
