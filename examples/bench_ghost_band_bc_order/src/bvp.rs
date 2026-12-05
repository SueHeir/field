//! The boundary-value problem, the five ways of imposing a condition **through**
//! the ghost band, and the two things measured on each.
//!
//! # The problem
//!
//! `−u'' = f` on `y ∈ [0, 1]`, discretised as a cell-centred finite volume on
//! the graded axis of [`crate::geom::AxisGeom`]. Integrating over cell `j`:
//!
//! ```text
//!   −( G_{j+1} − G_j ) / h_j  =  f̄_j ,      G_m ≈ u'(E_m)
//! ```
//!
//! which is **exact** when `G_m = u'(E_m)` and `f̄_j` is the exact cell average
//! of `f` — both of which [`crate::mms`] supplies in closed form. The only
//! approximation is the two-point face gradient
//!
//! ```text
//!   Ĝ_m = (U_m − U_{m−1}) / (c_m − c_{m−1})
//! ```
//!
//! and, at the two physical boundary faces `E_0` and `E_n`, the ghost value the
//! boundary condition puts in the band. That is the whole point: the condition
//! is applied by **filling a ghost cell**, not by substituting a special
//! boundary flux formula, because that is how FIELD's BC plugins work and it is
//! the only path on which the ghost geometry can matter at all.
//!
//! # The five fills
//!
//! Every fill is affine in the owning interior cell, `U_ghost = α·U_own + β`,
//! so it eliminates into one tridiagonal row. `s` denotes the prescribed
//! `du/dy` at the wall (not the outward-normal flux — an unsigned convention
//! would hide a sign error between the two ends), `g` the prescribed value.
//!
//! | fill | low end | reads ghost geometry? |
//! |---|---|---|
//! | `dir_aware` | `U_{−1} = U_0 + (g − U_0)·(c_{−1} − c_0)/(E_0 − c_0)` | yes, the centroid |
//! | `dir_alg` | `U_{−1} = 2g − U_0` | **no** |
//! | `neu_aware` | `U_{−1} = U_0 − s·(c_0 − c_{−1})` | yes, the centroid |
//! | `neu_alg` | `U_{−1} = U_0 − s·h_0` | **no** (uses `spacing()`) |
//! | `prescribed` | `U_{−1} = ū` over the ghost cell's own span | yes, the span |
//!
//! The `aware`/`alg` split is the crux of the whole study, so it is worth being
//! explicit about why both are in scope. A *geometry-aware* fill writes the
//! condition in terms of the centroid distance the operator will then divide
//! by, and for a two-point operator the ghost coordinate **cancels
//! algebraically** — provably, not approximately. A *geometry-free* fill (the
//! mirror form `2g − U_0`, or `U_0 − s·spacing()`) is the idiom most codes
//! actually write, and it is correct only if the ghost cell happens to be the
//! mirror image of its owner. Which rule FIELD uses is therefore only visible
//! through a geometry-free fill, or through `prescribed` — where the ghost
//! value comes from outside and the geometry is not the operator's to cancel.
//!
//! `prescribed` is the condition a known external field imposes: an external
//! temperature profile, a far-field state, a radiative environment sampled at
//! the ghost centre. It is also, deliberately, the same ghost content
//! `examples/bench_mesh_operators` seeds, so arm `prescribed` under
//! `rule = linear` must reproduce that bench's landed finding — a cross-check
//! on this bench, run inside this bench, without touching that one.
//!
//! # The two measurements
//!
//! 1. **`tau`** — the truncation error of the discrete operator *with the fill
//!    in place*: `τ_j = −(Ĝ_{j+1} − Ĝ_j)/h_j − f̄_j`, evaluated on the **exact**
//!    cell averages. This is consistency, and it is where a bad band shows up
//!    first.
//! 2. **`err`** — the error of the **solved** field against the exact cell
//!    averages. This is the observed order of accuracy in the usual sense, and
//!    it is not the same question: a localised `O(1)` inconsistency at a
//!    Dirichlet boundary is damped by a Green's function that vanishes there and
//!    costs the solution nothing, while the same inconsistency at a Neumann
//!    boundary is not damped at all and costs it a whole order. Reporting only
//!    one of the two would give a different — and wrong — recommendation.

use crate::geom::AxisGeom;
use crate::mms;

/// One way of filling an out-of-domain ghost cell from a boundary condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    /// Dirichlet, written through the ghost **centroid** distance.
    DirAware,
    /// Dirichlet, written in the geometry-free mirror form `2g − U_own`.
    DirAlg,
    /// Neumann, written through the ghost **centroid** distance.
    NeuAware,
    /// Neumann, written geometry-free against the owning cell's own width
    /// (`StructuredMesh::spacing`), which is what a fill that cannot see a ghost
    /// centroid has to use.
    NeuAlg,
    /// The ghost value is given from outside: the exact cell average of `u` over
    /// the ghost cell's own span.
    Prescribed,
}

/// `(α, β)` such that `U_ghost = α·U_own + β`, for the low end.
fn coeffs_lo(g: &AxisGeom, fill: Fill) -> (f64, f64) {
    let e0 = g.edges[0];
    let c0 = g.cc(0);
    let cm1 = g.ghost_lo_c(1);
    match fill {
        Fill::DirAware => {
            let t = (cm1 - c0) / (e0 - c0);
            (1.0 - t, mms::u(e0) * t)
        }
        Fill::DirAlg => (-1.0, 2.0 * mms::u(e0)),
        Fill::NeuAware => (1.0, -mms::du(e0) * (c0 - cm1)),
        Fill::NeuAlg => (1.0, -mms::du(e0) * g.dd(0)),
        Fill::Prescribed => {
            let (a, b) = g.ghost_lo_span(1);
            (0.0, mms::u_avg(a, b))
        }
    }
}

/// `(α, β)` such that `U_ghost = α·U_own + β`, for the high end.
fn coeffs_hi(g: &AxisGeom, fill: Fill) -> (f64, f64) {
    let n = g.n;
    let en = g.edges[n];
    let cl = g.cc(n - 1);
    let cp1 = g.ghost_hi_c(1);
    match fill {
        Fill::DirAware => {
            let t = (cp1 - cl) / (en - cl);
            (1.0 - t, mms::u(en) * t)
        }
        Fill::DirAlg => (-1.0, 2.0 * mms::u(en)),
        Fill::NeuAware => (1.0, mms::du(en) * (cp1 - cl)),
        Fill::NeuAlg => (1.0, mms::du(en) * g.dd(n - 1)),
        Fill::Prescribed => {
            let (a, b) = g.ghost_hi_span(1);
            (0.0, mms::u_avg(a, b))
        }
    }
}

/// A named pair of fills — the bench's "arm".
#[derive(Debug, Clone, Copy)]
pub struct Arm {
    /// Report label.
    pub name: &'static str,
    /// Fill at the low (`y = 0`) end — the **fine** end when `ratio > 1`.
    pub lo: Fill,
    /// Fill at the high (`y = 1`) end — the **coarse** end when `ratio > 1`.
    pub hi: Fill,
}

/// The seven arms, in report order.
///
/// A pure-Neumann problem is singular, so each Neumann arm pairs the condition
/// under test with a geometry-aware Dirichlet at the other end — the arm that
/// has already been shown insensitive to the rule, so whatever the Neumann end
/// does is the Neumann end's. Both ends are run separately because `ratio > 1`
/// makes them physically different: the low end is the fine, clustered end and
/// the high end is the coarse one, and the band's error scales with the local
/// cell width.
pub const ARMS: [Arm; 7] = [
    Arm { name: "dir_aware", lo: Fill::DirAware, hi: Fill::DirAware },
    Arm { name: "dir_alg", lo: Fill::DirAlg, hi: Fill::DirAlg },
    Arm { name: "neu_lo_aware", lo: Fill::NeuAware, hi: Fill::DirAware },
    Arm { name: "neu_lo_alg", lo: Fill::NeuAlg, hi: Fill::DirAware },
    Arm { name: "neu_hi_aware", lo: Fill::DirAware, hi: Fill::NeuAware },
    Arm { name: "neu_hi_alg", lo: Fill::DirAware, hi: Fill::NeuAlg },
    Arm { name: "prescribed", lo: Fill::Prescribed, hi: Fill::Prescribed },
];

/// Volume-weighted norms of a per-interior-cell field over a cell subset.
#[derive(Debug, Clone, Copy, Default)]
pub struct Norms {
    /// `max |x_j|`.
    pub linf: f64,
    /// `Σ h_j |x_j| / Σ h_j`.
    pub l1: f64,
    /// `sqrt( Σ h_j x_j² / Σ h_j )`.
    pub l2: f64,
}

fn norms(g: &AxisGeom, x: &[f64], keep: impl Fn(usize) -> bool) -> Norms {
    let mut linf = 0.0f64;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut w = 0.0;
    for (j, &xj) in x.iter().enumerate().take(g.n) {
        if !keep(j) {
            continue;
        }
        let h = g.dd(j);
        linf = linf.max(xj.abs());
        s1 += h * xj.abs();
        s2 += h * xj * xj;
        w += h;
    }
    if w == 0.0 {
        return Norms::default();
    }
    Norms { linf, l1: s1 / w, l2: (s2 / w).sqrt() }
}

/// Everything one `(arm, rule, ratio, n)` case produces.
#[derive(Debug, Clone)]
pub struct ArmResult {
    /// Truncation error norms, one per [`SETS`] entry.
    pub tau: [Norms; 5],
    /// Solved-field error norms, one per [`SETS`] entry.
    pub err: [Norms; 5],
    /// `|Ĝ_0 − u'(0)|` from the solved field — the recovered low-end wall flux.
    pub flux_lo: f64,
    /// `|Ĝ_n − u'(1)|` from the solved field — the recovered high-end wall flux.
    pub flux_hi: f64,
}

/// The cell subsets, in the order [`ArmResult`] stores them.
///
/// `bdry_lo` and `bdry_hi` — the single interior cell at each end — are not a
/// convenience. Each arm imposes the condition under test at **one** end and a
/// geometry-aware Dirichlet at the other, and a Dirichlet end carries an
/// irreducible `O(1)` truncation error of its own (the half-cell one-sided wall
/// gradient; measured at `0.801` on the control, which is exactly
/// `−u''(1)/3`). That `O(1)` would mask everything the Neumann end does in an
/// `L∞` over `all` or even over `bdry`. The end-resolved sets are what let the
/// truncation order of the condition under test be read at all.
pub const SETS: [&str; 5] = ["all", "bdry", "interior", "bdry_lo", "bdry_hi"];

/// Assemble and solve one arm on one geometry, and measure both errors.
///
/// The tridiagonal system is solved by the Thomas algorithm. Every row is
/// scaled by its own `h_j`, which is what keeps the two ends of a strongly
/// graded axis on comparable footing in the elimination; the matrix is an
/// M-matrix for every arm here (the Dirichlet fills contribute a positive
/// diagonal term, the Neumann fills contribute none), so no pivoting is needed
/// and the elimination is stable as long as the mesh spread is not itself at
/// the limit of double precision — which is the rung-withholding criterion in
/// `main.rs`.
#[must_use]
pub fn run_arm(g: &AxisGeom, arm: &Arm) -> ArmResult {
    let n = g.n;
    let (a_lo, b_lo) = coeffs_lo(g, arm.lo);
    let (a_hi, b_hi) = coeffs_hi(g, arm.hi);

    // Exact cell averages and exact source averages.
    let ubar: Vec<f64> =
        (0..n).map(|j| mms::u_avg(g.edges[j], g.edges[j + 1])).collect();
    let fbar: Vec<f64> =
        (0..n).map(|j| mms::f_avg(g.edges[j], g.edges[j + 1])).collect();

    // Inverse centroid distances for the n-1 interior faces, index m = 1..n-1.
    let ainv: Vec<f64> = (0..=n)
        .map(|m| {
            if m == 0 || m == n {
                0.0
            } else {
                1.0 / (g.cc(m) - g.cc(m - 1))
            }
        })
        .collect();

    // Boundary-face gradients as affine functions of the owning cell:
    //   Ĝ_0 = p_lo·U_0 + q_lo,  Ĝ_n = p_hi·U_{n−1} + q_hi.
    let d_lo = g.cc(0) - g.ghost_lo_c(1);
    let d_hi = g.ghost_hi_c(1) - g.cc(n - 1);
    let p_lo = (1.0 - a_lo) / d_lo;
    let q_lo = -b_lo / d_lo;
    let p_hi = (a_hi - 1.0) / d_hi;
    let q_hi = b_hi / d_hi;

    // ---- the tridiagonal rows, h_j-scaled -------------------------------
    let mut sub = vec![0.0f64; n];
    let mut dia = vec![0.0f64; n];
    let mut sup = vec![0.0f64; n];
    let mut rhs = vec![0.0f64; n];
    for j in 0..n {
        let h = g.dd(j);
        rhs[j] = h * fbar[j];
        if j == 0 {
            dia[0] += p_lo;
            rhs[0] -= q_lo;
        } else {
            sub[j] = -ainv[j];
            dia[j] += ainv[j];
        }
        if j == n - 1 {
            dia[j] += -p_hi;
            rhs[j] += q_hi;
        } else {
            sup[j] = -ainv[j + 1];
            dia[j] += ainv[j + 1];
        }
    }

    // ---- Thomas ---------------------------------------------------------
    let mut cp = vec![0.0f64; n];
    let mut dp = vec![0.0f64; n];
    cp[0] = sup[0] / dia[0];
    dp[0] = rhs[0] / dia[0];
    for j in 1..n {
        let m = dia[j] - sub[j] * cp[j - 1];
        cp[j] = if j + 1 < n { sup[j] / m } else { 0.0 };
        dp[j] = (rhs[j] - sub[j] * dp[j - 1]) / m;
    }
    let mut uh = vec![0.0f64; n];
    uh[n - 1] = dp[n - 1];
    for j in (0..n - 1).rev() {
        uh[j] = dp[j] - cp[j] * uh[j + 1];
    }

    // ---- truncation error, on the exact averages ------------------------
    let residual = |u: &[f64]| -> Vec<f64> {
        let gl = p_lo * u[0] + q_lo;
        let gh = p_hi * u[n - 1] + q_hi;
        (0..n)
            .map(|j| {
                let g_lo = if j == 0 { gl } else { (u[j] - u[j - 1]) * ainv[j] };
                let g_hi =
                    if j == n - 1 { gh } else { (u[j + 1] - u[j]) * ainv[j + 1] };
                -(g_hi - g_lo) / g.dd(j) - fbar[j]
            })
            .collect()
    };
    let tau_v = residual(&ubar);
    let err_v: Vec<f64> = (0..n).map(|j| uh[j] - ubar[j]).collect();

    let bdry = |j: usize| j == 0 || j == n - 1;
    let sets: [Box<dyn Fn(usize) -> bool>; 5] = [
        Box::new(|_| true),
        Box::new(bdry),
        Box::new(move |j| !bdry(j)),
        Box::new(|j| j == 0),
        Box::new(move |j| j == n - 1),
    ];
    let mut tau = [Norms::default(); 5];
    let mut err = [Norms::default(); 5];
    for (i, keep) in sets.iter().enumerate() {
        tau[i] = norms(g, &tau_v, &**keep);
        err[i] = norms(g, &err_v, &**keep);
    }

    ArmResult {
        tau,
        err,
        flux_lo: (p_lo * uh[0] + q_lo - mms::du(g.edges[0])).abs(),
        flux_hi: (p_hi * uh[n - 1] + q_hi - mms::du(g.edges[n])).abs(),
    }
}
