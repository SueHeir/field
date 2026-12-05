//! **`bench_hierarchy_restrict`** — does `field_core::MeshHierarchy`'s
//! restriction/prolongation pair actually behave like a conservative,
//! self-adjoint finite-volume transfer on a *stretched* four-level ladder?
//!
//! # Why this benchmark exists
//!
//! A geometric-multigrid transfer pair owes its solver three identities. Two of
//! them are bought entirely by weighting the restriction by **cell volume**:
//!
//! ```text
//! (1) R(P x) = x                              (partition of unity)
//! (2) Σ_C V_C (R u)_C = Σ_c v_c u_c           (the cell integral survives)
//! (3) ⟨P x, u⟩_V,fine = ⟨x, R u⟩_V,coarse     (R = P* in the FV metric)
//! ```
//!
//! An unweighted `Σ children / count` satisfies (1) and breaks (2) and (3) the
//! moment a coarse cell's children have unequal volumes — i.e. on any stretched
//! grid, which is every wall-resolved CFD mesh and every graded conduction mesh.
//! `field_core::hierarchy` used to do exactly that; `bench_halo_partition`
//! measured the damage (2.09e-04 relative cell-integral loss, 4.36e-04 relative
//! adjointness error on its 24x16x8 ratio-1.12 ladder) and recorded it rather
//! than fixing it. It is fixed now. This benchmark is the standing gate that
//! keeps it fixed, on a deliberately harder case: **four** levels, **two**
//! stretched axes, and a stretching-ratio ladder.
//!
//! # The independent reference
//!
//! Identities (1)–(3) are self-consistency checks: they relate the operator to
//! itself and to its partner. A gate built only from them could in principle be
//! satisfied by a pair of operators that are mutually consistent and both wrong.
//! So there is a fourth check, against a closed-form answer this code does not
//! compute the same way:
//!
//! > For a **multilinear** `f` (every term at most first degree in each
//! > coordinate), the exact cell average of `f` over an axis-aligned box is
//! > `f` evaluated at the box centroid, because the mean of a product of
//! > separable coordinates over a box is the product of the coordinate means.
//!
//! Two consequences, both exact in real arithmetic and therefore gateable at
//! round-off:
//!
//! - **`analytic_max_rel`**: restricting the exact fine cell averages of a
//!   multilinear `f` must reproduce the exact *coarse* cell averages, i.e.
//!   `(R f̄)_C = f(centroid of C)` cell by cell. This is a pointwise statement,
//!   strictly stronger than the aggregate identity (2), and it is computed from
//!   the coarse mesh's own geometry rather than from the fine mesh at all.
//! - **`domain_rel`**: `Σ_c v_c f̄_c` must equal the analytic
//!   `V_Ω · f(centroid of Ω)` on every level, which pins the mesh *geometry*
//!   (the edge arrays, the decimation in `coarsen_config`) and not just the
//!   transfer.
//!
//! The unweighted operator fails `analytic_max_rel` on a stretched ladder for
//! the same reason it fails (2) and (3).
//!
//! # What this does not cover
//!
//! - **Single rank only.** `MeshHierarchy` coarsens each rank's *local*
//!   interior by design (hierarchy.rs, "Scope"), so there is no cross-rank
//!   agglomeration to test and this benchmark launches no MPI. Partition
//!   invariance of the underlying mesh geometry is `bench_halo_partition`'s and
//!   `bench_periodic_halo`'s job.
//! - **No solver.** Nothing here runs a V-cycle, so this says nothing about
//!   multigrid *convergence rate* — only that the transfer pair is conservative
//!   and adjoint, which is the precondition for a conservative cycle.
//! - **x is never stretched.** `UniformMeshConfig` has no `x_edges`, so x stays
//!   uniform in every case. The unequal-child situation is produced on y and z.
//! - **Piecewise-constant prolongation.** `P` is injection, not linear
//!   interpolation. The adjointness statement is about this `P`.
//!
//! Every number printed below is gated by `sweep.py` or is explicitly a
//! measurement of something that *should* be large (the unweighted operator's
//! error, the child-volume spread).

use field_core::{FvMesh, MeshHierarchy, StructuredMesh, UniformMesh, UniformMeshConfig};

// ─────────────────────────── the ladder ───────────────────────────

/// Finest-level interior cell counts. Each axis must survive `LEVELS - 1`
/// halvings: 32 -> 16 -> 8 -> 4 and 8 -> 4 -> 2 -> 1.
const BASE: [usize; 3] = [32, 32, 8];

/// Four levels, so there are three level-to-level transfers and the coarsest
/// level is 4x4x1 — a genuinely 2-D coarse limit, which is what a real V-cycle
/// bottoms out on.
const LEVELS: usize = 4;

/// A deliberately non-cubic box: equal extents would let a transposition bug
/// cancel.
const BOUNDS_HI: [f64; 3] = [1.3, 0.75, 0.45];

/// One ghost layer. Transfer touches interior cells only, so `ng` is irrelevant
/// to the result — it is here so the field layout is the ghost-inclusive one
/// every other FIELD store uses, rather than a special dense case.
const NG: usize = 1;

/// A stretching case: geometric common ratios on y and z (1.0 = uniform).
struct Case {
    label: &'static str,
    ry: f64,
    rz: f64,
    /// Is this case expected to make the unweighted operator visibly wrong?
    /// `false` for the uniform control, where the two operators must agree.
    stretched: bool,
}

/// The uniform control first, then a ratio ladder on y alone, then the headline
/// case with *both* stretchable axes graded at once. The y-only rungs are what
/// make the error a trend rather than a single number: an unweighted mean's
/// defect grows monotonically with the ratio, and a gate that saw only one
/// ratio could not tell "wrong" from "wrong by a fixed offset".
const CASES: &[Case] = &[
    Case {
        label: "uniform",
        ry: 1.00,
        rz: 1.00,
        stretched: false,
    },
    Case {
        label: "y1.06",
        ry: 1.06,
        rz: 1.00,
        stretched: true,
    },
    Case {
        label: "y1.12",
        ry: 1.12,
        rz: 1.00,
        stretched: true,
    },
    Case {
        label: "y1.30",
        ry: 1.30,
        rz: 1.00,
        stretched: true,
    },
    Case {
        label: "yz1.12",
        ry: 1.12,
        rz: 1.20,
        stretched: true,
    },
];

fn ladder(ry: f64, rz: f64) -> MeshHierarchy {
    let cfg = UniformMeshConfig {
        nx: BASE[0],
        ny: BASE[1],
        nz: BASE[2],
        ng: NG,
        bounds_lo: [0.0; 3],
        bounds_hi: BOUNDS_HI,
        y_edges: None,
        z_edges: None,
    }
    .geometric_y_edges(ry)
    .geometric_z_edges(rz);
    // `geometric_edges` returns the plain uniform split bitwise when ratio ==
    // 1.0, so the `uniform` case is the same mesh as `y_edges: None` would
    // build and is a true control, not a near-miss of one.
    MeshHierarchy::from_base(&cfg, LEVELS)
}

// ─────────────────────────── the fields ───────────────────────────

/// A **multilinear** manufactured field: every term is at most first degree in
/// each coordinate, so its exact average over an axis-aligned box is its value
/// at the box centroid. That is what makes the analytic checks exact rather
/// than second-order accurate. Asymmetric in all three coordinates, and with
/// every cross term present, so no identity can be satisfied by a symmetry
/// cancellation.
fn f_multilinear(p: [f64; 3]) -> f64 {
    let (x, y, z) = (p[0], p[1], p[2]);
    0.531 + 1.9 * x - 2.7 * y + 1.1 * z + 3.3 * x * y - 0.7 * y * z + 2.1 * x * z + 1.45 * x * y * z
}

/// A transcendental companion. Identities (2) and (3) are exact for *any*
/// field, so they must also hold for one whose cell average is nothing nice —
/// which is the case a solver's residual actually is. The analytic checks do
/// not apply to it and are not run on it.
fn f_transcendental(p: [f64; 3]) -> f64 {
    let (x, y, z) = (p[0], p[1], p[2]);
    0.4 + (1.7 * x + 0.9 * y - 1.3 * z).sin() + 0.5 * (2.1 * x - 0.6 * y).cos()
}

/// The exact `∫_Ω f_multilinear dV` over the whole box, in closed form: for a
/// multilinear integrand the mean over a box is the integrand at the box
/// centroid, so the integral is `volume x f(centroid)`. Independent of the mesh.
fn analytic_domain_integral() -> f64 {
    let v: f64 = (0..3).map(|a| BOUNDS_HI[a]).product();
    v * f_multilinear([0.5 * BOUNDS_HI[0], 0.5 * BOUNDS_HI[1], 0.5 * BOUNDS_HI[2]])
}

/// Sample `f` at every cell centroid of `m` (ghosts included; only interior
/// cells are ever read back, but a poisoned ghost would make a transfer bug
/// that reads one unmissable rather than invisible).
fn sample(m: &UniformMesh, f: impl Fn([f64; 3]) -> f64) -> Vec<f64> {
    (0..m.n_cells_total())
        .map(|c| f(m.cell_centroid(c)))
        .collect()
}

/// A deterministic coarse-level vector for the adjointness and `R(P x) = x`
/// checks. Index-based rather than geometric so it is not smooth and cannot be
/// reproduced by any interpolation the operators might be doing.
fn coarse_probe(n: usize) -> Vec<f64> {
    (0..n)
        .map(|c| 0.41 + (c as f64) * 0.013 - (c as f64 * 0.0027).cos())
        .collect()
}

// ─────────────────── the two restriction operators ───────────────────

/// Per-axis coarsening ratio between level `l` and `l + 1`, from the dims.
/// `MeshHierarchy::ratio` is private, which is right — the public contract is
/// the operators, not the index arithmetic — so the benchmark derives it the
/// same way, from what `dims()` reports.
fn ratio(h: &MeshHierarchy, l: usize) -> [usize; 3] {
    let fd = h.level(l).dims();
    let cd = h.level(l + 1).dims();
    [fd[0] / cd[0], fd[1] / cd[1], fd[2] / cd[2]]
}

/// **The defect, kept runnable.** The unconditional `Σ children / count` that
/// `MeshHierarchy::restrict` did before volume weighting landed. It is here so
/// the before/after numbers are produced by one run of one binary on one mesh,
/// rather than by comparing two git revisions — which is the only way the
/// "before" column can be trusted not to have drifted with the mesh code.
fn restrict_unweighted(h: &MeshHierarchy, l: usize, fine: &[f64], coarse: &mut [f64]) {
    let r = ratio(h, l);
    let (fm, cm) = (h.level(l), h.level(l + 1));
    let count = (r[0] * r[1] * r[2]) as f64;
    let cd = cm.dims();
    for ci in 0..cd[0] {
        for cj in 0..cd[1] {
            for ck in 0..cd[2] {
                let mut acc = 0.0;
                for di in 0..r[0] {
                    for dj in 0..r[1] {
                        for dk in 0..r[2] {
                            acc += fine[fm.idx(r[0] * ci + di, r[1] * cj + dj, r[2] * ck + dk)];
                        }
                    }
                }
                coarse[cm.idx(ci, cj, ck)] = acc / count;
            }
        }
    }
}

/// `(hierarchy, fine level, fine field, coarse out)`. Named so the two
/// operators can be passed around identically and measured by the same code —
/// a separate measurement path per operator is how a before/after table stops
/// being a comparison.
type RestrictOp = fn(&MeshHierarchy, usize, &[f64], &mut [f64]);

fn restrict_weighted(h: &MeshHierarchy, l: usize, fine: &[f64], coarse: &mut [f64]) {
    h.restrict(l, fine, coarse);
}

// ─────────────────────────── measurement ───────────────────────────

/// Volume-weighted sum `Σ_interior a_c b_c V_c`. Ghosts are excluded: they are
/// copies of cells another rank owns, so including them would double-count.
fn dot_v(m: &UniformMesh, a: &[f64], b: &[f64]) -> f64 {
    (0..m.n_cells_total())
        .filter(|&c| m.is_local_cell(c))
        .map(|c| a[c] * b[c] * m.cell_volume(c))
        .sum()
}

/// `∫ a dV` over interior cells.
fn integral(m: &UniformMesh, a: &[f64]) -> f64 {
    (0..m.n_cells_total())
        .filter(|&c| m.is_local_cell(c))
        .map(|c| a[c] * m.cell_volume(c))
        .sum()
}

fn max_abs(m: &UniformMesh, a: &[f64]) -> f64 {
    (0..m.n_cells_total())
        .filter(|&c| m.is_local_cell(c))
        .map(|c| a[c].abs())
        .fold(0.0, f64::max)
}

struct Metrics {
    integral_rel: f64,
    adjoint_rel: f64,
    rpx_max_rel: f64,
    /// `NaN` when the field is not multilinear, i.e. when the analytic cell
    /// average is not the centroid value and the check does not apply.
    analytic_max_rel: f64,
}

/// Every identity for one operator, one level, one field.
fn measure(
    h: &MeshHierarchy,
    l: usize,
    restrict: RestrictOp,
    f: impl Fn([f64; 3]) -> f64 + Copy,
    analytic: bool,
) -> Metrics {
    let (fm, cm) = (h.level(l), h.level(l + 1));
    let (nf, nc) = (fm.n_cells_total(), cm.n_cells_total());

    // (2) the cell integral survives the transfer.
    let uf = sample(fm, f);
    let mut uc = vec![0.0; nc];
    restrict(h, l, &uf, &mut uc);
    let i_fine = integral(fm, &uf);
    let i_coarse = integral(cm, &uc);
    let integral_rel = (i_coarse - i_fine).abs() / i_fine.abs();

    // (3) ⟨P x, u⟩_fine = ⟨x, R u⟩_coarse.
    let x = coarse_probe(nc);
    let mut px = vec![0.0; nf];
    h.prolong(l, &x, &mut px);
    let lhs = dot_v(fm, &px, &uf);
    let rhs = dot_v(cm, &x, &uc);
    let adjoint_rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs());

    // (1) R(P x) = x. Relative to max|x| so it is comparable across cases.
    let mut rpx = vec![0.0; nc];
    restrict(h, l, &px, &mut rpx);
    let xscale = (0..nc)
        .filter(|&c| cm.is_local_cell(c))
        .map(|c| x[c].abs())
        .fold(0.0, f64::max);
    let rpx_max_rel = (0..nc)
        .filter(|&c| cm.is_local_cell(c))
        .map(|c| (rpx[c] - x[c]).abs())
        .fold(0.0, f64::max)
        / xscale;

    // The independent reference: restricting exact fine cell averages of a
    // multilinear field must give the exact *coarse* cell averages, cell by
    // cell, computed from the coarse mesh's own centroids.
    let analytic_max_rel = if analytic {
        let want = sample(cm, f);
        let scale = max_abs(cm, &want);
        (0..nc)
            .filter(|&c| cm.is_local_cell(c))
            .map(|c| (uc[c] - want[c]).abs())
            .fold(0.0, f64::max)
            / scale
    } else {
        f64::NAN
    };

    Metrics {
        integral_rel,
        adjoint_rel,
        rpx_max_rel,
        analytic_max_rel,
    }
}

/// Worst `max child volume / min child volume` over the coarse cells of one
/// transfer. The guard that this benchmark is testing anything at all: if the
/// children were equal, both operators would be the same operator and a green
/// gate would mean nothing.
fn child_volume_spread(h: &MeshHierarchy, l: usize) -> f64 {
    let r = ratio(h, l);
    let (fm, cm) = (h.level(l), h.level(l + 1));
    let cd = cm.dims();
    let mut worst = 1.0f64;
    for ci in 0..cd[0] {
        for cj in 0..cd[1] {
            for ck in 0..cd[2] {
                let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
                for di in 0..r[0] {
                    for dj in 0..r[1] {
                        for dk in 0..r[2] {
                            let v = fm.cell_volume(fm.idx(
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

/// Relative error of `Σ_c v_c f̄_c` against the closed-form domain integral, on
/// one level. Pins the mesh geometry: the edge arrays, and `coarsen_config`'s
/// decimation of them, independently of any transfer.
fn domain_integral_rel(m: &UniformMesh) -> f64 {
    let want = analytic_domain_integral();
    let got = integral(m, &sample(m, f_multilinear));
    (got - want).abs() / want.abs()
}

// ─────────────────────────── main ───────────────────────────

fn main() {
    println!(
        "LADDER levels={LEVELS} nx={} ny={} nz={} ng={NG} hi_x={} hi_y={} hi_z={} \
         analytic_domain_integral={:.17e}",
        BASE[0],
        BASE[1],
        BASE[2],
        BOUNDS_HI[0],
        BOUNDS_HI[1],
        BOUNDS_HI[2],
        analytic_domain_integral()
    );

    for case in CASES {
        let h = ladder(case.ry, case.rz);
        for l in 0..h.n_levels() {
            let d = h.level(l).dims();
            println!(
                "LEVEL case={} level={l} nx={} ny={} nz={} n_local={} domain_rel={:.6e}",
                case.label,
                d[0],
                d[1],
                d[2],
                h.level(l).n_local_cells(),
                domain_integral_rel(h.level(l))
            );
        }
        for l in 0..h.n_levels() - 1 {
            let spread = child_volume_spread(&h, l);
            let r = ratio(&h, l);
            println!(
                "SPREAD case={} level={l} ratio={}x{}x{} child_vol_spread={:.6e}",
                case.label, r[0], r[1], r[2], spread
            );
            for (op_name, op) in [
                ("unweighted", restrict_unweighted as RestrictOp),
                ("weighted", restrict_weighted as RestrictOp),
            ] {
                for (fname, analytic) in [("multilinear", true), ("transcendental", false)] {
                    let m = if analytic {
                        measure(&h, l, op, f_multilinear, true)
                    } else {
                        measure(&h, l, op, f_transcendental, false)
                    };
                    println!(
                        "XFER case={} stretched={} level={l} op={op_name} field={fname} \
                         integral_rel={:.6e} adjoint_rel={:.6e} rpx_max_rel={:.6e} \
                         analytic_max_rel={:.6e}",
                        case.label,
                        case.stretched,
                        m.integral_rel,
                        m.adjoint_rel,
                        m.rpx_max_rel,
                        m.analytic_max_rel
                    );
                }
            }
        }
    }
    println!("DONE");
}
