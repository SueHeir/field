//! bench_graded_x_axis — FIELD's gate on **x-axis mesh grading**.
//!
//! # Why this exists
//!
//! `UniformMeshConfig` carried `y_edges` and `z_edges` but no `x_edges`, and
//! `UniformMesh` carried a scalar `dx`. Three measured consequences:
//!
//! 1. **A mesh graded in x could not be built.** x is the axis a plume
//!    impinging *normal* to a surface has to grade on, so every such CFD case
//!    had to be set up transposed onto y or z — a modelling constraint imposed
//!    by the substrate rather than by the physics.
//! 2. **`StructuredMesh::spacing(0, i)` ignored `i`.** Any consumer that graded
//!    x would have read a wrong spacing with nothing raised anywhere.
//! 3. **A bug confined to the x index arithmetic was invisible.** Every gate in
//!    the repo ran x uniform, so the x halves of `cell_volume`,
//!    `cell_centroid`, `for_each_face`, the ghost band and
//!    `restrict`/`prolong` were untested while the y and z halves were gated.
//!    `field_core::verify::interior_spacing_deviation` literally looped
//!    `for axis in 1..3`, and still does — see
//!    [`interior_spacing_deviation_all_axes`] below.
//!
//! This binary closes (3) and gates (1) and (2). Four modes, each with a band
//! stated in `README.md` *before* it was run:
//!
//! - **`closure`** (serial) — on an x-graded mesh, each interior cell's
//!   `FvMesh::cell_volume` equals the product of its three edge-array widths
//!   *bitwise*, and the assembled discrete divergence of the linear field
//!   `F = (a·x, b·y, c·z)` over each cell's six faces equals `(a + b + c)·V_c`.
//!   The second check is the one that matters: it couples the x **face area**
//!   (which carries `dx` on the y and z faces), the x **face centroid** (at
//!   `cc[0] ± dx_i/2`, which is *not* `cc[0] ± dx/2` on a graded axis) and the
//!   **cell volume** in one identity, so a plausible x bug — using `dx_0`, or
//!   the neighbour's `dx`, or half the wrong width — cannot pass it.
//! - **`spacing`** (serial) — `spacing(0, i)` and the cell centroid against the
//!   *closed-form* geometric grading law, not against another array built the
//!   same way. For `n` cells of common ratio `r` over `[lo, lo + L]`:
//!   `w_i = L·(r - 1)·r^i / (r^n - 1)` and `x_i = lo + L·(r^i - 1)/(r^n - 1) +
//!   w_i/2`. Run at `r` clustering towards the wall (`> 1`), away from it
//!   (`< 1`), and at `r = 1`, which must degenerate to the uniform axis.
//! - **`halo`** (MPI, 1/2/4 ranks) — every received ghost **bitwise** equal to
//!   the value its owner computed, via `field_core::verify`'s global
//!   `CellOracle`; the ghost band's own geometry bitwise equal to the oracle's;
//!   the interior spacing bitwise equal to the global spacing on all three
//!   axes; nothing written outside the plan; and the gathered interior field
//!   and cell-volume field reduced to 64-bit digests that must equal the
//!   single-rank digests exactly. The decomposition ladder includes `[4,1,1]`
//!   and `[2,1,1]`, which split the *graded* axis — the only shapes that
//!   exercise a graded-x ghost band at all.
//! - **`ladder`** (serial) — `MeshHierarchy::restrict` / `prolong` on an
//!   x-graded multi-level ladder: cell-integral conservation both ways,
//!   `R(P(x)) = x` exactly, and `R` adjoint to `P` under the volume-weighted
//!   inner product. On a graded axis the children of one coarse cell have
//!   different volumes, so an unweighted mean would fail; `coarsen_config` must
//!   also decimate `x_edges` or the coarse x faces stop being a subset of the
//!   fine ones.
//!
//! # The oracle, and why bitwise comparison is legitimate
//!
//! `closure` and `spacing` compare against **closed-form algebra** evaluated
//! independently of the mesh. `halo` compares against
//! `field_core::verify::CellOracle`, a pure function of a cell's *global*
//! integer index: two ranks holding the same global cell (one as owner, one as
//! ghost) evaluate the identical expression on identical inputs, so an exact bit
//! comparison is meaningful rather than a floating-point accident. `ladder`
//! compares two reductions of the same transfer, so only round-off separates
//! them.
//!
//! All output lines are `KEY k=v k=v ...`; `sweep.py` parses them, applies the
//! bands and writes the plot.

use std::env;
use std::process;

use field_core::invariance::{digest_f64, gather_cells_to_root, global_index};
use field_core::prelude::*;
use field_core::uniform::extent_offset;
use field_core::verify::{
    analytic_scalar, analytic_vec3, ghost_centroid_deviation, prefill_interior_and_poison,
    tally_ghosts, CellOracle, GhostComparison, GhostTally, HaloGeometry, POISON,
};
use field_core::{halo_exchange_forward_all, MeshHierarchy};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};

// ───────────────────────── the cases ─────────────────────────
//
// Fixed in code, not in a config file, because every band in README.md is
// quoted against *these* numbers. A reader who changes the grid has to change
// the bands too, and a TOML knob hides that.

/// Wall-normal-in-x geometry: a thin 50 mm stand-off normal to an impingement
/// surface at `x = 0`, with two lateral directions that are deliberately *not*
/// the same length as each other or as x, so an axis transposition cannot pass
/// any check by coincidence.
const NX: usize = 48;
const NY: usize = 12;
const NZ: usize = 8;
const NG: usize = 2;
const LO: Vec3 = [0.0, 0.0, 0.0];
const HI: Vec3 = [0.05, 0.4, 0.3];

/// Wall grading ratio. 1.12 is the ratio FIELD's existing stretched cases use on
/// y, kept identical here so the x and y paths are being compared at the same
/// stiffness rather than at a flattering one.
const RATIO: f64 = 1.12;

/// A second, *different* ratio on y for the `closure` case, so the x and y
/// widths cannot cancel in a product and an x/y swap is visible.
const RATIO_Y: f64 = 1.08;

/// Coefficients of the linear field `F = (a·x, b·y, c·z)` whose discrete
/// divergence must come out `a + b + c`. Mutually incommensurate and signed so
/// a dropped or sign-flipped term cannot cancel.
const DIV_A: f64 = 1.7;
const DIV_B: f64 = -2.3;
const DIV_C: f64 = 0.9;

/// The x-graded ladder: `nx` divisible by `2^(levels-1)` so every level halves.
const LADDER_NX: usize = 32;
const LADDER_NY: usize = 8;
const LADDER_NZ: usize = 4;
const LADDER_LEVELS: usize = 4;

/// The `spacing` sweep: clustering at the wall, away from it, and not at all.
const RATIO_LADDER: [f64; 5] = [1.0, 1.05, RATIO, 1.3, 0.9];

fn base_cfg(graded_y: bool) -> UniformMeshConfig {
    let cfg = UniformMeshConfig {
        nx: NX,
        ny: NY,
        nz: NZ,
        ng: NG,
        bounds_lo: LO,
        bounds_hi: HI,
        x_edges: None,
        y_edges: None,
        z_edges: None,
    }
    .geometric_x_edges(RATIO);
    if graded_y {
        cfg.geometric_y_edges(RATIO_Y)
    } else {
        cfg
    }
}

fn ladder_cfg() -> UniformMeshConfig {
    UniformMeshConfig {
        nx: LADDER_NX,
        ny: LADDER_NY,
        nz: LADDER_NZ,
        ng: 1,
        bounds_lo: LO,
        bounds_hi: HI,
        x_edges: None,
        y_edges: None,
        z_edges: None,
    }
    .geometric_x_edges(RATIO)
}

// ───────────────────────── field store ─────────────────────────

/// A scalar and a 3-vector, so the exchange moves an interleaved multi-component
/// payload rather than one column.
#[derive(FieldData, Default)]
struct Probe {
    #[forward]
    u: Vec<f64>,
    #[forward]
    v: Vec<[f64; 3]>,
}

// ───────────────────────── closure ─────────────────────────

/// What the divergence closure would read if the x face geometry used **one**
/// width for every cell — the scalar `dx` the mesh carried before `x_edges`
/// existed. This is the falsification that makes `div_max_rel` load-bearing:
/// with the real per-cell widths it is round-off, and with a single width it is
/// O(1), on the identical mesh and the identical assembly.
///
/// Returns the max relative divergence error under that substitution.
fn closure_with_one_x_width(cfg: &UniformMeshConfig) -> f64 {
    let mesh = UniformMesh::from_config(cfg);
    let [ni, nj, nk] = mesh.dims();
    // The uniform spacing a scalar-`dx` mesh would have used.
    #[allow(clippy::cast_precision_loss)]
    let dx_flat = (HI[0] - LO[0]) / NX as f64;
    let mut acc = vec![0.0f64; mesh.n_cells_total()];
    mesh.for_each_face(&mut |f: &Face| {
        // Rebuild the face with `dx_flat` wherever the real face used the owner's
        // own x width: the y/z face areas carry dx, and the x face centroid sits
        // half a width off the cell centre.
        let (mut a, mut cc) = (f.area_normal, f.centroid);
        let own = mesh.cell_centroid(f.owner);
        if a[0] == 0.0 {
            // A y or z face: its area is dx·d(other), so rescale by dx_flat/dx.
            // `idx(i,j,k)` is `(i+ng)·nj_total·nk_total + ...`, so the owner's
            // interior i index comes straight back out of the flat index.
            let [_, jt, kt] = mesh.total_dims();
            let i = f.owner / (jt * kt) - NG;
            let scale = dx_flat / mesh.spacing(0, i);
            a[1] *= scale;
            a[2] *= scale;
        } else {
            cc[0] = own[0] + 0.5 * dx_flat * a[0].signum();
        }
        let flux = DIV_A * cc[0] * a[0] + DIV_B * cc[1] * a[1] + DIV_C * cc[2] * a[2];
        acc[f.owner] += flux;
        if mesh.is_local_cell(f.other) {
            acc[f.other] -= flux;
        }
    });
    let want = DIV_A + DIV_B + DIV_C;
    let mut worst = 0.0f64;
    for i in 0..ni {
        for j in 0..nj {
            for k in 0..nk {
                let c = mesh.idx(i, j, k);
                let got = acc[c] / mesh.cell_volume(c);
                worst = worst.max(((got - want) / want).abs());
            }
        }
    }
    worst
}

/// Largest x-centroid deviation the **old** ghost rule would have produced on
/// this x-graded axis: extrapolate the whole ghost band from the rank's *local*
/// end spacing instead of slicing the global edge array. That is what
/// `field_core` did for y and z before 2026-11, measured in place here for x so
/// `ghost_geom_max_dev == 0.0` is a gate on something rather than a tautology.
///
/// Computed from the config alone, so it needs no MPI run.
fn legacy_extrapolated_ghost_dev(cfg: &UniformMeshConfig, decomps: &[[i32; 3]]) -> f64 {
    let e = cfg.axis_edges(0);
    let n = cfg.nx;
    let ng = cfg.ng;
    let mut worst = 0.0f64;
    for &decomp in decomps {
        for px in 0..decomp[0] {
            let pos = [px, 0, 0];
            let (ext, off) = extent_offset([cfg.nx, cfg.ny, cfg.nz], decomp, pos);
            let (o, m) = (off[0], ext[0]);
            let d_left = e[o + 1] - e[o];
            let d_right = e[o + m] - e[o + m - 1];
            for g in 1..=ng {
                // Low-side ghost `o - g`: only comparable when it has an owner.
                if o >= g {
                    #[allow(clippy::cast_precision_loss)]
                    let gf = g as f64;
                    let lo_old = e[o] - gf * d_left;
                    let hi_old = e[o] - (gf - 1.0) * d_left;
                    let want = 0.5 * (e[o - g] + e[o - g + 1]);
                    worst = worst.max((0.5 * (lo_old + hi_old) - want).abs());
                }
                // High-side ghost `o + m + g - 1`.
                if o + m + g <= n {
                    #[allow(clippy::cast_precision_loss)]
                    let gf = g as f64;
                    let lo_old = e[o + m] + (gf - 1.0) * d_right;
                    let hi_old = e[o + m] + gf * d_right;
                    let want = 0.5 * (e[o + m + g - 1] + e[o + m + g]);
                    worst = worst.max((0.5 * (lo_old + hi_old) - want).abs());
                }
            }
        }
    }
    worst
}

/// Per-cell volume and face closure on an x-graded mesh.
///
/// Returns `(volume_max_rel, div_max_rel, patch_area_max_rel, sum_vol_rel)`.
fn closure(cfg: &UniformMeshConfig) -> (f64, f64, f64, f64) {
    let mesh = UniformMesh::from_config(cfg);
    let ex = cfg.axis_edges(0);
    let ey = cfg.axis_edges(1);
    let ez = cfg.axis_edges(2);
    let [ni, nj, nk] = mesh.dims();

    // 1. Each interior cell's volume is the product of the three edge-array
    //    widths. Both sides are differences of the same global edge f64s, so the
    //    band is bitwise (0.0), not a tolerance.
    let mut vol_rel = 0.0f64;
    let mut sum_vol = 0.0f64;
    for i in 0..ni {
        for j in 0..nj {
            for k in 0..nk {
                let c = mesh.idx(i, j, k);
                let want = (ex[i + 1] - ex[i]) * (ey[j + 1] - ey[j]) * (ez[k + 1] - ez[k]);
                vol_rel = vol_rel.max(((mesh.cell_volume(c) - want) / want).abs());
                sum_vol += mesh.cell_volume(c);
            }
        }
    }
    let box_vol = (HI[0] - LO[0]) * (HI[1] - LO[1]) * (HI[2] - LO[2]);
    let sum_vol_rel = (sum_vol / box_vol - 1.0).abs();

    // 2. Assembled discrete divergence of F = (a x, b y, c z). `for_each_face`
    //    emits each interior face once (as some cell's +axis face) plus the
    //    low-boundary faces, so the assembly is the standard one a finite-volume
    //    solver does: credit the owner, debit the other side when it is local.
    let mut acc = vec![0.0f64; mesh.n_cells_total()];
    let mut patch_area = [0.0f64; 6];
    mesh.for_each_face(&mut |f: &Face| {
        let cc = f.centroid;
        let flux = DIV_A * cc[0] * f.area_normal[0]
            + DIV_B * cc[1] * f.area_normal[1]
            + DIV_C * cc[2] * f.area_normal[2];
        acc[f.owner] += flux;
        if mesh.is_local_cell(f.other) {
            acc[f.other] -= flux;
        }
        if let Some(p) = f.patch {
            let a = f.area_normal;
            patch_area[p as usize] += (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        }
    });
    let want_div = DIV_A + DIV_B + DIV_C;
    let mut div_rel = 0.0f64;
    for i in 0..ni {
        for j in 0..nj {
            for k in 0..nk {
                let c = mesh.idx(i, j, k);
                let got = acc[c] / mesh.cell_volume(c);
                div_rel = div_rel.max(((got - want_div) / want_div).abs());
            }
        }
    }

    // 3. Each boundary patch's summed face area is the corresponding face of the
    //    bounding box. The XLo/XHi patches use dy·dz (no x width), the YLo/YHi
    //    and ZLo/ZHi patches sum dx over a graded axis — which is the sum that
    //    goes wrong if the x width is taken from the wrong cell.
    let lx = HI[0] - LO[0];
    let ly = HI[1] - LO[1];
    let lz = HI[2] - LO[2];
    let want_area = [ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly];
    let mut area_rel = 0.0f64;
    for s in 0..6 {
        area_rel = area_rel.max(((patch_area[s] - want_area[s]) / want_area[s]).abs());
    }
    (vol_rel, div_rel, area_rel, sum_vol_rel)
}

// ───────────────────────── spacing ─────────────────────────

/// `spacing(0, i)` and the x centroid against the closed-form grading law.
///
/// Returns `(width_max_rel, width_max_abs_over_l, centre_max_rel,
/// first_width_rel, extent_rel)`.
fn spacing_law(ratio: f64) -> (f64, f64, f64, f64, f64) {
    let cfg = UniformMeshConfig {
        nx: NX,
        ny: 2,
        nz: 2,
        ng: NG,
        bounds_lo: LO,
        bounds_hi: HI,
        x_edges: None,
        y_edges: None,
        z_edges: None,
    }
    .geometric_x_edges(ratio);
    let mesh = UniformMesh::from_config(&cfg);
    let l = HI[0] - LO[0];
    #[allow(clippy::cast_precision_loss)]
    let n = NX as f64;

    // Closed form, evaluated independently of the mesh and of `geometric_edges`.
    // r = 1 degenerates to the uniform axis, which is the limit of the same
    // expression and is what the config promises to produce bitwise.
    let w = |i: usize| -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let ii = i as f64;
        if ratio == 1.0 {
            l / n
        } else {
            l * (ratio - 1.0) * ratio.powf(ii) / (ratio.powf(n) - 1.0)
        }
    };
    let x_lo = |i: usize| -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let ii = i as f64;
        if ratio == 1.0 {
            LO[0] + ii * l / n
        } else {
            LO[0] + l * (ratio.powf(ii) - 1.0) / (ratio.powf(n) - 1.0)
        }
    };

    let mut width_rel = 0.0f64;
    let mut width_abs = 0.0f64;
    let mut centre_rel = 0.0f64;
    let mut total = 0.0f64;
    for i in 0..NX {
        let got = mesh.spacing(0, i);
        width_rel = width_rel.max(((got - w(i)) / w(i)).abs());
        // The same deviation normalised by the *domain* length. A graded axis
        // builds its edges by cumulative addition and the mesh then differences
        // them, so the absolute error in a width is ~ulp(L) wherever it sits:
        // relative to the width itself it is amplified by L/w_i, which is 1.5e3
        // at the thin end of the r = 0.9 ladder rung. Both numbers are reported
        // so the band on each can be the one that arithmetic actually supports.
        width_abs = width_abs.max(((got - w(i)) / l).abs());
        total += got;
        let got_c = mesh.cell_centroid(mesh.idx(i, 0, 0))[0];
        let want_c = x_lo(i) + 0.5 * w(i);
        // Normalised by the domain length, not by the coordinate: the first cell
        // centre is ~1e-4 of L, and a relative-to-itself band there would be
        // tighter than the arithmetic can be.
        centre_rel = centre_rel.max(((got_c - want_c) / l).abs());
    }
    let first_rel = ((mesh.spacing(0, 0) - w(0)) / w(0)).abs();
    let extent_rel = (total / l - 1.0).abs();
    (width_rel, width_abs, centre_rel, first_rel, extent_rel)
}

// ───────────────────────── ladder ─────────────────────────

struct LadderResult {
    level: usize,
    nf: usize,
    nc: usize,
    restrict_integral_rel: f64,
    prolong_integral_rel: f64,
    rpx_max_abs: f64,
    adjoint_rel: f64,
    child_volume_spread: f64,
    face_subset_max_rel: f64,
}

/// `Σ_c V_c u_c` over one level's interior.
fn cell_integral(mesh: &UniformMesh, u: &[f64]) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let mut s = 0.0;
    for i in 0..ni {
        for j in 0..nj {
            for k in 0..nk {
                let c = mesh.idx(i, j, k);
                s += mesh.cell_volume(c) * u[c];
            }
        }
    }
    s
}

/// Volume-weighted inner product over one level's interior.
fn inner(mesh: &UniformMesh, a: &[f64], b: &[f64]) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let mut s = 0.0;
    for i in 0..ni {
        for j in 0..nj {
            for k in 0..nk {
                let c = mesh.idx(i, j, k);
                s += mesh.cell_volume(c) * a[c] * b[c];
            }
        }
    }
    s
}

fn ladder(h: &MeshHierarchy, level: usize) -> LadderResult {
    let fine = h.level(level);
    let coarse = h.level(level + 1);
    let (nf, nc) = (fine.n_cells_total(), coarse.n_cells_total());

    // Deterministic, non-symmetric fine data from the production geometry.
    let mut uf = vec![0.0f64; nf];
    for (c, slot) in uf.iter_mut().enumerate() {
        if fine.is_local_cell(c) {
            *slot = analytic_scalar(fine.cell_centroid(c));
        }
    }
    let mut uc = vec![0.0f64; nc];
    h.restrict(level, &uf, &mut uc);

    // 1. Restriction conserves the cell integral.
    let (if_, ic) = (cell_integral(fine, &uf), cell_integral(coarse, &uc));
    let restrict_integral_rel = ((ic - if_) / if_).abs();

    // 2. Prolongation conserves it too, and R(P(x)) = x exactly.
    let mut vc = vec![0.0f64; nc];
    for (c, slot) in vc.iter_mut().enumerate() {
        if coarse.is_local_cell(c) {
            *slot = analytic_scalar(coarse.cell_centroid(c));
        }
    }
    let mut vf = vec![0.0f64; nf];
    h.prolong(level, &vc, &mut vf);
    let prolong_integral_rel =
        ((cell_integral(fine, &vf) - cell_integral(coarse, &vc)) / cell_integral(coarse, &vc)).abs();
    let mut rpx = vec![0.0f64; nc];
    h.restrict(level, &vf, &mut rpx);
    let mut rpx_max_abs = 0.0f64;
    let cd = coarse.dims();
    for i in 0..cd[0] {
        for j in 0..cd[1] {
            for k in 0..cd[2] {
                let c = coarse.idx(i, j, k);
                rpx_max_abs = rpx_max_abs.max((rpx[c] - vc[c]).abs());
            }
        }
    }

    // 3. Adjointness: <P v, u>_V on the fine level equals <v, R u>_V on the
    //    coarse one.
    let lhs = inner(fine, &vf, &uf);
    let rhs = inner(coarse, &vc, &uc);
    let adjoint_rel = ((lhs - rhs) / rhs).abs();

    // 4. Diagnostics that make the above non-vacuous on a *graded* axis: the
    //    spread of child volumes inside one coarse cell (0 on a uniform grid, so
    //    an unweighted mean would pass there and must not pass here), and the
    //    agreement between a coarse x cell's width and its two fine children's.
    let mut spread = 0.0f64;
    let mut face_rel = 0.0f64;
    for i in 0..cd[0] {
        let (fa, fb) = (fine.spacing(0, 2 * i), fine.spacing(0, 2 * i + 1));
        spread = spread.max((fb / fa - 1.0).abs());
        let want = fa + fb;
        face_rel = face_rel.max(((coarse.spacing(0, i) - want) / want).abs());
    }

    LadderResult {
        level,
        nf: fine.n_local_cells(),
        nc: coarse.n_local_cells(),
        restrict_integral_rel,
        prolong_integral_rel,
        rpx_max_abs,
        adjoint_rel,
        child_volume_spread: spread,
        face_subset_max_rel: face_rel,
    }
}

// ───────────────────────── halo ─────────────────────────

struct HaloResult {
    face_ghosts: usize,
    face_exact: usize,
    face_unfilled: usize,
    outside_writes: usize,
    forward_max_err: f64,
    ghost_geom_max_dev: f64,
    spacing_max_dev: f64,
    digest_u: u64,
    digest_v: u64,
}

/// `field_core::verify::interior_spacing_deviation`, but over **all three**
/// axes rather than y and z.
///
/// The library function loops `for axis in 1..3`. That was not an oversight
/// when it was written: x could not be graded, so `spacing(0, i)` did not
/// depend on `i` and comparing it against `oracle.spacing(0, ..)` was vacuous.
/// Now that `x_edges` exists, x is the axis most worth covering — it is the
/// newest index arithmetic in `UniformMesh` — and the library function's x
/// column is exactly the one this benchmark needs.
///
/// Widening the library loop to `0..3` is a one-line, numerically inert change
/// (on a non-graded x axis both sides are the same scalar `(hi - lo) / nx`), but
/// it is a change to `field_core/src/`, which this goal is scoped out of. So the
/// x column is measured here, in the example, against the same `CellOracle` the
/// library function uses. See the FOLLOWUP in the PR: the loop bound belongs in
/// `field_core`, not duplicated in every bench that grades x.
fn interior_spacing_deviation_all_axes<M: StructuredMesh>(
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

fn halo(cfg: &UniformMeshConfig, decomp: [i32; 3], comm: &dyn CommBackend) -> HaloResult {
    let global = [cfg.nx, cfg.ny, cfg.nz];
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let rank = comm.rank();
    let pos = field_core::uniform::rank_position(rank, decomp);
    let (_extent, offset) = extent_offset(global, decomp, pos);
    let mesh = UniformMesh::from_config_decomposed(cfg, decomp, pos);
    let oracle = CellOracle::new(cfg);
    let geom = HaloGeometry::from_mesh(&mesh, offset, global);

    let mut reg = FieldRegistry::new();
    reg.register(Probe::default());
    reg.resize_all(mesh.n_cells_total());
    {
        let mut p = reg.get_mut::<Probe>().expect("Probe registered");
        prefill_interior_and_poison(&mesh, |c, cc| match cc {
            Some(cc) => {
                p.u[c] = analytic_scalar(cc);
                p.v[c] = analytic_vec3(cc);
            }
            None => {
                p.u[c] = POISON;
                p.v[c] = [POISON; 3];
            }
        });
    }

    // Geometry agreement, measured before the exchange touches anything. On an
    // x-graded mesh both of these are the new numbers: the ghost band's x edges
    // are sliced out of the *global* x edge array, so a ghost's centroid must be
    // bitwise its owner's, and the interior x spacing must be bitwise the global
    // x spacing.
    let ghost_geom_max_dev = ghost_centroid_deviation(&mesh, &geom, &oracle);
    let spacing_max_dev = interior_spacing_deviation_all_axes(&mesh, &geom, &oracle);

    halo_exchange_forward_all(mesh.halo_plan(), &reg, comm);

    let tally: GhostTally = {
        let p = reg.get::<Probe>().expect("Probe registered");
        tally_ghosts(
            &mesh,
            &geom,
            |c, g| {
                let centre = oracle.centre(g);
                let want = analytic_scalar(centre);
                let want_v = analytic_vec3(centre);
                GhostComparison {
                    filled: p.u[c] != POISON,
                    exact: p.u[c] == want && p.v[c] == want_v,
                    abs_err: (p.u[c] - want).abs(),
                }
            },
            |c| p.u[c] != POISON || p.v[c] != [POISON; 3],
        )
    };

    // Partition invariance: gather the interior scalar *and* the production
    // cell volume in global index order and digest the raw IEEE-754 bytes. The
    // volume digest is the one that catches an x-geometry bug that happens to be
    // symmetric in the field, because it is built from `dx_arr` alone.
    let gu = {
        let p = reg.get::<Probe>().expect("Probe registered");
        gather_cells_to_root(&mesh, offset, global, |c| p.u[c], comm)
    };
    let gv = gather_cells_to_root(&mesh, offset, global, |c| mesh.cell_volume(c), comm);
    let (digest_u, digest_v) = match (gu, gv) {
        (Some(a), Some(b)) => {
            assert_eq!(a.len(), global.iter().product::<usize>());
            assert_eq!(b.len(), a.len());
            // Touch `global_index` so the gather's ordering contract is stated
            // in this file as well as assumed.
            assert_eq!(global_index([0, 0, 0], global), 0);
            (digest_f64(&a), digest_f64(&b))
        }
        _ => (0, 0),
    };

    HaloResult {
        face_ghosts: tally.counts.face_ghosts,
        face_exact: tally.counts.face_exact,
        face_unfilled: tally.counts.face_unfilled,
        outside_writes: tally.counts.outside_writes,
        forward_max_err: tally.face_max_abs_err,
        ghost_geom_max_dev,
        spacing_max_dev,
        digest_u,
        digest_v,
    }
}

// ───────────────────────── driver ─────────────────────────

fn parse_decomp(s: &str) -> [i32; 3] {
    let v: Vec<i32> = s
        .split(',')
        .map(|t| t.trim().parse().expect("--decomp a,b,c"))
        .collect();
    assert_eq!(v.len(), 3, "--decomp needs three comma-separated integers");
    [v[0], v[1], v[2]]
}

fn usage() -> ! {
    eprintln!(
        "usage: bench_graded_x_axis <closure|spacing|ladder|halo> [--decomp a,b,c]\n\
         \n\
         closure  per-cell volume and face-area/divergence closure (serial)\n\
         spacing  interior spacing against the closed-form grading law (serial)\n\
         ladder   restrict/prolong pair on an x-graded multi-level ladder (serial)\n\
         halo     ghost exactness and partition invariance (run under mpirun)"
    );
    process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let mode = args[1].clone();
    let mut forced: Option<[i32; 3]> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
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

    match mode.as_str() {
        "closure" => {
            for (name, graded_y) in [("x_only", false), ("x_and_y", true)] {
                let cfg = base_cfg(graded_y);
                let (vol, div, area, sumvol) = closure(&cfg);
                let flat = closure_with_one_x_width(&cfg);
                println!(
                    "CLOSURE case={name} nx={NX} ny={NY} nz={NZ} ratio_x={RATIO} \
                     volume_max_rel={vol:.6e} div_max_rel={div:.6e} \
                     patch_area_max_rel={area:.6e} sum_volume_rel={sumvol:.6e} \
                     div_max_rel_one_x_width={flat:.6e}"
                );
            }
            // The ghost-band falsification, computed serially so it is recorded
            // even when the `halo` mode is not run.
            let legacy = legacy_extrapolated_ghost_dev(
                &base_cfg(false),
                &[[2, 1, 1], [3, 1, 1], [4, 1, 1], [6, 1, 1]],
            );
            #[allow(clippy::cast_precision_loss)]
            let w0 = UniformMeshConfig::geometric_edges(NX, LO[0], HI[0], RATIO)[1] - LO[0];
            #[allow(clippy::cast_precision_loss)]
            let dx_flat = (HI[0] - LO[0]) / NX as f64;
            println!(
                "LEGACY legacy_ghost_x_dev={legacy:.6e} first_cell_width={w0:.6e} \
                 uniform_dx={dx_flat:.6e} inexpressible_width_ratio={:.6e}",
                dx_flat / w0
            );
            println!("RESULT mode=closure cases=2");
        }
        "spacing" => {
            for r in RATIO_LADDER {
                let (w, wa, c, f, e) = spacing_law(r);
                println!(
                    "SPACING ratio={r} nx={NX} width_max_rel={w:.6e} \
                     width_max_abs_over_l={wa:.6e} centre_max_rel={c:.6e} \
                     first_width_rel={f:.6e} extent_rel={e:.6e}"
                );
            }
            println!("RESULT mode=spacing cases={}", RATIO_LADDER.len());
        }
        "ladder" => {
            let cfg = ladder_cfg();
            let h = MeshHierarchy::from_base(&cfg, LADDER_LEVELS);
            for l in 0..h.n_levels() - 1 {
                let r = ladder(&h, l);
                println!(
                    "LADDER level={} nf={} nc={} restrict_integral_rel={:.6e} \
                     prolong_integral_rel={:.6e} rpx_max_abs={:.6e} adjoint_rel={:.6e} \
                     child_volume_spread={:.6e} face_subset_max_rel={:.6e}",
                    r.level,
                    r.nf,
                    r.nc,
                    r.restrict_integral_rel,
                    r.prolong_integral_rel,
                    r.rpx_max_abs,
                    r.adjoint_rel,
                    r.child_volume_spread,
                    r.face_subset_max_rel,
                );
            }
            println!("RESULT mode=ladder levels={}", h.n_levels() - 1);
        }
        "halo" => {
            let world = get_mpi_world();
            let comm = MpiCommBackend::new(world);
            let size = comm.size();
            let decomp = forced.unwrap_or_else(|| {
                field_core::uniform::factor_decomposition(size, [NX, NY, NZ])
                    .expect("a decomposition for this rank count")
            });
            let cfg = base_cfg(false);
            let r = halo(&cfg, decomp, &comm);
            if comm.rank() == 0 {
                println!(
                    "HALO ranks={size} decomp={},{},{} ng={NG} face_ghosts={} face_exact={} \
                     face_unfilled={} outside_writes={} forward_max_err={:.6e} \
                     ghost_geom_max_dev={:.6e} spacing_max_dev={:.6e} \
                     digest_u={:016x} digest_v={:016x}",
                    decomp[0],
                    decomp[1],
                    decomp[2],
                    r.face_ghosts,
                    r.face_exact,
                    r.face_unfilled,
                    r.outside_writes,
                    r.forward_max_err,
                    r.ghost_geom_max_dev,
                    r.spacing_max_dev,
                    r.digest_u,
                    r.digest_v,
                );
                println!("RESULT mode=halo ranks={size}");
            }
            comm.barrier();
            finalize_mpi();
        }
        other => {
            eprintln!("unknown mode: {other}");
            usage();
        }
    }
}
