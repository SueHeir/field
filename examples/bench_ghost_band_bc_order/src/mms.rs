//! The manufactured solution, and its **exact cell averages**.
//!
//! One family: `u(y) = sin(k y + φ)` on `y ∈ [0, 1]`, with `k = 2.3` and
//! `φ = 0.37`. Those two constants are chosen so that
//!
//! - `u(0) = 0.3616…` and `u(1) = 0.4536…` are both non-zero, so a Dirichlet
//!   condition at either end carries real data rather than a zero that hides a
//!   scaling error;
//! - `u'(0) = +2.1445…` and `u'(1) = −2.0509…` are both non-zero and of
//!   *opposite sign*, so a Neumann condition at either end is a genuine
//!   constraint and a sign error cannot cancel between the two ends;
//! - `k` is not a multiple of `π`, so no cell boundary of any rung in the
//!   ladder lands on a node or an extremum of `u` by construction.
//!
//! **Why this family and not a polynomial.** The quantity the bench needs is the
//! exact *cell average* over an arbitrary interval, in closed form, for cells
//! that may lie **outside** `[0, 1]` (the ghost band). A sine has both: it is
//! entire, so the formula below is valid for any interval on the real line, and
//! its antiderivative is elementary. A polynomial of degree `≤ 2` would be
//! integrated exactly by every scheme under test and would measure nothing; a
//! polynomial of higher degree has no boundary-layer-free scaling to compare a
//! graded mesh against.
//!
//! The source term is `f = −u'' = k² u`, so the exact cell average of `f` is
//! exactly `k²` times the exact cell average of `u` — there is no second
//! quadrature to get wrong, and the right-hand side of the BVP is as exact as
//! the solution it is compared against.
//!
//! **The weakness this leaves.** One solution family, one wavenumber. Every
//! order reported by this bench is the order of *this* `u`. A solution with a
//! boundary layer of its own, or one whose high derivatives are not all `O(1)`,
//! could interact with the grading differently. See README.md, "Weaknesses".

/// Wavenumber of the manufactured solution.
pub const K: f64 = 2.3;
/// Phase of the manufactured solution.
pub const PHI: f64 = 0.37;

/// `u(y)`, the manufactured solution — valid on the whole real line, which is
/// what lets it supply an exact average over an out-of-domain ghost cell.
#[must_use]
pub fn u(y: f64) -> f64 {
    (K * y + PHI).sin()
}

/// `u'(y)`, the exact first derivative — the Neumann datum, and the reference
/// the recovered boundary flux is compared against.
#[must_use]
pub fn du(y: f64) -> f64 {
    K * (K * y + PHI).cos()
}

/// The **exact** average of `u` over `[a, b]`:
/// `(1/(b−a)) ∫ sin(k y + φ) dy = (cos(k a + φ) − cos(k b + φ)) / (k (b − a))`.
///
/// Closed form, no quadrature. Degenerates gracefully: if `b == a` it returns
/// the point value rather than dividing by zero.
#[must_use]
pub fn u_avg(a: f64, b: f64) -> f64 {
    let w = b - a;
    if w == 0.0 {
        return u(a);
    }
    ((K * a + PHI).cos() - (K * b + PHI).cos()) / (K * w)
}

/// The exact average of the source `f = −u'' = k² u` over `[a, b]`.
#[must_use]
pub fn f_avg(a: f64, b: f64) -> f64 {
    K * K * u_avg(a, b)
}
