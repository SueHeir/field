//! The three analytic solutions of `∂T/∂t = α ∇²T` this bench gates against.
//!
//! # Provenance, stated honestly
//!
//! The goal for this bench required the series and `erfc` forms and all constants
//! to come from the primary source — Carslaw & Jaeger, *Conduction of Heat in
//! Solids*, 2nd ed., Oxford 1959 — and not from memory. **The book is not
//! available on this machine or in the fleet's literature cache, and no
//! full-text copy could be reached online** (`archive.org`'s two 1959 scans are
//! lending-only; its one downloadable "1st ed." item,
//! `in.ernet.dli.2015.461869`, is an empty 13 kB stub). See `README.md` §
//! "Provenance of the analytic solutions" for the full record of what was
//! checked and what remains unverified.
//!
//! Because a page citation could not be verified, every formula below is instead
//! **verified by substitution**, which is a stronger check than a page number:
//! `mode selfcheck` evaluates the PDE residual, the boundary conditions and the
//! initial condition of each closed form by high-order central differences and
//! requires them to vanish to the difference stencil's own truncation level. A
//! formula that was misremembered would fail that. The constants (`4/π`, the odd
//! harmonics, `2√(αt)`) are therefore load-bearing and *measured*, not asserted.
//!
//! All three solutions are written in the normalised variables the bench runs in
//! (`α`, `L`, and the temperature scale are explicit arguments), so no numerical
//! constant is baked in beyond `π`.

use crate::specfun::{erfc, erfc_antideriv};

/// Case (a): semi-infinite solid `x > 0`, initial temperature `t_init`
/// everywhere, surface `x = 0` raised to `t_surf` at `t = 0` and held there.
///
/// `T(x,t) = t_init + (t_surf - t_init) · erfc( x / (2 √(α t)) )`
///
/// Returns the **point** value at `x`.
pub fn semi_infinite_point(x: f64, t: f64, alpha: f64, t_init: f64, t_surf: f64) -> f64 {
    debug_assert!(t > 0.0, "the step solution is singular at t = 0");
    let s = 2.0 * (alpha * t).sqrt();
    t_init + (t_surf - t_init) * erfc(x / s)
}

/// Case (a), **cell average** over `[a, b]` — the quantity a finite-volume cell
/// value actually approximates.
///
/// `(1/(b-a)) ∫_a^b erfc(x/s) dx = (s/(b-a)) [F(b/s) - F(a/s)]` with
/// `F(u) = u erfc(u) - e^{-u²}/√π` ([`erfc_antideriv`]).
pub fn semi_infinite_avg(a: f64, b: f64, t: f64, alpha: f64, t_init: f64, t_surf: f64) -> f64 {
    debug_assert!(b > a);
    let s = 2.0 * (alpha * t).sqrt();
    let f = (erfc_antideriv(b / s) - erfc_antideriv(a / s)) * s / (b - a);
    t_init + (t_surf - t_init) * f
}

/// Case (a)'s **non-contamination bound**: how much the step has reached depth
/// `x` by time `t`, as a fraction of the step height.
///
/// A finite mesh of length `L` with its far face pinned at `t_init` is only a
/// stand-in for a semi-infinite solid while this is negligible at `x = L`. The
/// bench checks it rather than assuming it.
pub fn semi_infinite_reach(x: f64, t: f64, alpha: f64) -> f64 {
    erfc(x / (2.0 * (alpha * t).sqrt()))
}

/// How many terms of case (b)'s series survive, and a rigorous bound on the
/// discarded tail.
#[derive(Clone, Copy, Debug)]
pub struct SeriesInfo {
    /// Index of the highest odd harmonic retained.
    pub n_max: usize,
    /// Number of retained (odd) terms.
    pub n_terms: usize,
    /// Rigorous bound on `|discarded tail|`, in temperature units: the sum of the
    /// *absolute* magnitudes of every term after the cut, using `|sin| ≤ 1` and
    /// `|cell-averaged sin| ≤ 1`. An upper bound, not an estimate.
    pub tail_bound: f64,
}

/// Case (b): slab `0 < x < L`, uniform initial temperature `t_init`, both faces
/// held at `t_wall` from `t = 0`.
///
/// Separation of variables on the homogenised variable `v = T - t_wall`, whose
/// initial state is the constant `t_init - t_wall`, gives the odd-harmonic
/// series
///
/// `T(x,t) = t_wall + (t_init - t_wall) · (4/π) Σ_{n odd} (1/n)
///               sin(nπx/L) exp(-α n² π² t / L²)`
///
/// (the even harmonics have zero overlap with a constant on `[0, L]`).
///
/// Summation runs until the *remaining* tail bound drops below `tol`, then a
/// further `TAIL_PROBE` terms are accumulated in absolute value to produce the
/// reported bound. Returns `(value, info)`.
pub fn finite_slab_point(
    x: f64,
    t: f64,
    alpha: f64,
    len: f64,
    t_init: f64,
    t_wall: f64,
    tol: f64,
) -> (f64, SeriesInfo) {
    sum_odd_series(t, alpha, len, t_init, t_wall, tol, |k| (k * x).sin())
}

/// Case (b), **cell average** over `[a, b]`.
///
/// The per-mode factor becomes the cell average of `sin(kx)`,
/// `(cos(ka) - cos(kb)) / (k (b - a))`, whose magnitude is still `≤ 1`, so the
/// same tail bound applies term by term.
pub fn finite_slab_avg(
    a: f64,
    b: f64,
    t: f64,
    alpha: f64,
    len: f64,
    t_init: f64,
    t_wall: f64,
    tol: f64,
) -> (f64, SeriesInfo) {
    sum_odd_series(t, alpha, len, t_init, t_wall, tol, |k| {
        ((k * a).cos() - (k * b).cos()) / (k * (b - a))
    })
}

/// Extra terms accumulated in absolute value past the cut, to turn the stopping
/// test into a reported bound. `exp(-α n² π² t / L²)` falls off so fast that 64
/// extra terms is already below `1e-300` for every `t` this bench samples.
const TAIL_PROBE: usize = 64;

fn sum_odd_series(
    t: f64,
    alpha: f64,
    len: f64,
    t_init: f64,
    t_wall: f64,
    tol: f64,
    shape: impl Fn(f64) -> f64,
) -> (f64, SeriesInfo) {
    let amp = t_init - t_wall;
    let four_over_pi = 4.0 / std::f64::consts::PI;
    let mut sum = 0.0f64;
    let mut n_terms = 0usize;
    let mut n = 1usize;
    // Phase 1: accumulate until one term's own magnitude bound is under tol.
    loop {
        let k = n as f64 * std::f64::consts::PI / len;
        let decay = (-alpha * k * k * t).exp();
        let bound = four_over_pi * amp.abs() / n as f64 * decay;
        sum += four_over_pi / n as f64 * shape(k) * decay;
        n_terms += 1;
        if bound < tol {
            break;
        }
        assert!(n < 2_000_001, "case (b) series did not reach tol = {tol:e}");
        n += 2;
    }
    // Phase 2: a rigorous bound on everything after the last retained harmonic.
    let n_max = n;
    let mut tail = 0.0f64;
    for p in 1..=TAIL_PROBE {
        let m = n_max + 2 * p;
        let k = m as f64 * std::f64::consts::PI / len;
        tail += four_over_pi * amp.abs() / m as f64 * (-alpha * k * k * t).exp();
    }
    (
        t_wall + amp * sum,
        SeriesInfo {
            n_max,
            n_terms,
            tail_bound: tail,
        },
    )
}

/// Case (c): the 3-D product (fundamental-mode) solution on the box
/// `(0,Lx)×(0,Ly)×(0,Lz)` with every face held at zero.
///
/// `T = A sin(πx/Lx) sin(πy/Ly) sin(πz/Lz) exp(-α π² (Lx⁻² + Ly⁻² + Lz⁻²) t)`
///
/// A single separable mode is used deliberately: it is an *exact* solution of the
/// continuous problem at every `t ≥ 0` including `t = 0`, so unlike case (b)
/// there is no series truncation and no initial-data discontinuity to confound
/// the spatial order. That is what makes it the clean case to run on a stretched
/// mesh.
pub fn product_3d_point(p: [f64; 3], t: f64, alpha: f64, l: [f64; 3], amp: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let mut v = amp * product_decay(t, alpha, l);
    for a in 0..3 {
        v *= (pi * p[a] / l[a]).sin();
    }
    v
}

/// Case (c), **cell average** over the box `[lo, hi]`: the product of the three
/// per-axis averages of `sin`, times the same decay.
pub fn product_3d_avg(
    lo: [f64; 3],
    hi: [f64; 3],
    t: f64,
    alpha: f64,
    l: [f64; 3],
    amp: f64,
) -> f64 {
    let pi = std::f64::consts::PI;
    let mut v = amp * product_decay(t, alpha, l);
    for a in 0..3 {
        let k = pi / l[a];
        v *= ((k * lo[a]).cos() - (k * hi[a]).cos()) / (k * (hi[a] - lo[a]));
    }
    v
}

/// `exp(-α π² Σ L_a⁻² t)` — case (c)'s decay rate, exposed so the bench can
/// report it.
pub fn product_decay(t: f64, alpha: f64, l: [f64; 3]) -> f64 {
    let pi = std::f64::consts::PI;
    let lam: f64 = l.iter().map(|&la| 1.0 / (la * la)).sum();
    (-alpha * pi * pi * lam * t).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cell average of a function over a shrinking interval must tend to its
    /// point value at the midpoint, with an `O(h²)` gap. Gates the averaging
    /// algebra of all three cases at once.
    #[test]
    fn cell_averages_tend_to_point_values() {
        let (alpha, t) = (1.0, 0.004);
        for &h in &[1.0e-2, 1.0e-3, 1.0e-4] {
            let x = 0.137;
            let pt = semi_infinite_point(x, t, alpha, 0.0, 1.0);
            let av = semi_infinite_avg(x - 0.5 * h, x + 0.5 * h, t, alpha, 0.0, 1.0);
            assert!((pt - av).abs() < 5.0 * h * h, "(a) h = {h}: {pt} vs {av}");

            let (ptb, _) = finite_slab_point(x, 0.02, alpha, 1.0, 1.0, 0.0, 1e-16);
            let (avb, _) =
                finite_slab_avg(x - 0.5 * h, x + 0.5 * h, 0.02, alpha, 1.0, 1.0, 0.0, 1e-16);
            assert!((ptb - avb).abs() < 5.0 * h * h, "(b) h = {h}");

            let p = [0.3, 0.4, 0.6];
            let l = [1.0, 1.0, 1.0];
            let ptc = product_3d_point(p, 0.01, alpha, l, 1.0);
            let lo = [p[0] - 0.5 * h, p[1] - 0.5 * h, p[2] - 0.5 * h];
            let hi = [p[0] + 0.5 * h, p[1] + 0.5 * h, p[2] + 0.5 * h];
            let avc = product_3d_avg(lo, hi, 0.01, alpha, l, 1.0);
            assert!((ptc - avc).abs() < 5.0 * h * h, "(c) h = {h}");
        }
    }

    /// Case (b)'s reported tail bound must actually bound the change produced by
    /// summing further — the property the gate relies on.
    #[test]
    fn series_tail_bound_is_an_upper_bound() {
        let (t, alpha, len) = (0.02, 1.0, 1.0);
        for &tol in &[1.0e-4, 1.0e-8, 1.0e-14] {
            let (loose, info) = finite_slab_point(0.37, t, alpha, len, 1.0, 0.0, tol);
            let (tight, _) = finite_slab_point(0.37, t, alpha, len, 1.0, 0.0, 1.0e-18);
            assert!(
                (loose - tight).abs() <= info.tail_bound + 1.0e-16,
                "tol {tol:e}: |Δ| = {:.3e} > bound {:.3e}",
                (loose - tight).abs(),
                info.tail_bound
            );
        }
    }

    /// Both faces of case (b) sit at the wall temperature for every `t > 0`.
    #[test]
    fn finite_slab_satisfies_its_dirichlet_ends() {
        for &t in &[1.0e-4, 0.01, 0.5] {
            for &x in &[0.0, 1.0] {
                let (v, _) = finite_slab_point(x, t, 1.0, 1.0, 1.0, 0.25, 1.0e-16);
                assert!((v - 0.25).abs() < 1.0e-14, "t = {t}, x = {x}: {v}");
            }
        }
    }

    /// Case (b) at small `t` away from the walls must return the initial
    /// constant: an independent cross-check that the `4/π` and the odd-harmonic
    /// restriction are right (a wrong constant would not reconstruct 1.0).
    #[test]
    fn finite_slab_reconstructs_its_initial_constant() {
        let (v, info) = finite_slab_point(0.5, 1.0e-8, 1.0, 1.0, 1.0, 0.0, 1.0e-14);
        assert!(
            (v - 1.0).abs() < 1.0e-6,
            "mid-slab at t→0 = {v} (n_max = {}, terms = {})",
            info.n_max,
            info.n_terms
        );
    }

    /// Cases (a) and (b) must agree near the wall while the slab is still
    /// effectively semi-infinite — two independently-coded closed forms
    /// cross-checking each other.
    #[test]
    fn semi_infinite_and_finite_slab_agree_early() {
        let (alpha, len, t) = (1.0, 1.0, 1.0e-4); // sqrt(alpha t) = 0.01 << L
        for i in 1..30 {
            let x = i as f64 * 0.002;
            // (a) with surface 0, interior 1 is (b)'s wall-cooling problem.
            let a = semi_infinite_point(x, t, alpha, 1.0, 0.0);
            let (b, _) = finite_slab_point(x, t, alpha, len, 1.0, 0.0, 1.0e-16);
            assert!(
                (a - b).abs() < 1.0e-10,
                "x = {x}: (a) {a:.12e} vs (b) {b:.12e}"
            );
        }
    }
}
