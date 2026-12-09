//! `erfc` for `f64`, to full double precision, because `std` does not have one
//! and the analytic reference for case (a) *is* `erfc`.
//!
//! # Why this needs its own verification
//!
//! Case (a) gates an L2 error against `erfc`. If the `erfc` implementation were
//! only good to 1e-9, the "measured error" at the fine end of the ladder would be
//! the special function's error, not the solver's, and the fitted order would
//! bend for a reason that has nothing to do with FIELD. So this module is gated
//! against an **independent** reference: `tests` below compares it to values
//! produced by `mpmath` at 40 decimal digits (the generator command is recorded
//! in the test, so the table can be regenerated and re-checked).
//!
//! # The two branches
//!
//! Both come from the standard relation `erfc(z) = Q(1/2, z²)`, where `Q` is the
//! normalised upper incomplete gamma function, evaluated by the two classical
//! expansions (Press et al., *Numerical Recipes*, the `gser`/`gcf` pair), with the
//! switch at `z² < a + 1`:
//!
//! - **`z <= 1.2247448713915890`** (`z² < 1.5`): the *confluent* series for `erf`,
//!   `erf(z) = (2 z / √π) e^{-z²} Σ_{n≥0} (2 z²)^n / (1·3·5···(2n+1))`. Every term
//!   is positive, so there is no cancellation — unlike the alternating Taylor
//!   series, which loses digits for `z ≳ 1`.
//! - **`z > 1.2247448713915890`**: the continued fraction for `Q(1/2, z²)`,
//!   evaluated by the modified Lentz algorithm. Converges faster the larger `z`
//!   is, which is exactly where the series would stall.
//!
//! Neither branch is an approximation *formula* with fitted coefficients; both are
//! convergent expansions iterated to `1e-17` relative, so the accuracy is set by
//! round-off rather than by a table of magic numbers.

/// `1/√π`, as an exact `f64` literal (not built by arithmetic, so it does not
/// depend on the order of operations).
const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;

/// Relative convergence target for both expansions.
const EPS: f64 = 1.0e-17;
/// Floor used by the Lentz algorithm to step over a zero denominator.
const TINY: f64 = 1.0e-300;

/// Branch point: `z² = a + 1 = 1.5`.
const SWITCH: f64 = 1.224_744_871_391_589;

/// `e^{-z²}`, computed so that the *relative* accuracy does not degrade as `z`
/// grows.
///
/// The naive `(-z * z).exp()` loses relative accuracy like `z² · ε`: `z * z`
/// rounds, and `exp` amplifies an argument error of `δ` into a relative error of
/// `δ`. At `z = 11.18` that is `1.4e-14` — which is exactly the error the
/// `mpmath` table caught before this function existed.
///
/// The fix is the standard Dekker split: mask `z` down to its top 26 significant
/// bits, so `zh * zh` (52 bits) is **exact**, and write
/// `e^{-z²} = e^{-zh²} · e^{-(2 zh zl + zl²)}`. The first factor's argument is
/// exact; the second's is tiny (`~2⁻²⁵ z²`), so both are accurate to about an ulp
/// and so is the product.
#[inline]
fn exp_neg_sq(z: f64) -> f64 {
    let zh = f64::from_bits(z.to_bits() & 0xffff_ffff_f800_0000);
    let zl = z - zh;
    (-(zh * zh)).exp() * (-(2.0 * zh * zl + zl * zl)).exp()
}

/// The error function.
pub fn erf(z: f64) -> f64 {
    if z < 0.0 {
        return -erf(-z);
    }
    if z <= SWITCH {
        erf_series(z)
    } else {
        1.0 - erfc_cf(z)
    }
}

/// The complementary error function, `1 - erf(z)`.
///
/// Accurate to `< 1e-14` relative and `< 1e-15` absolute for all finite `z`
/// (worst case `1.67e-15` relative, at the branch point, where the `1 - erf`
/// form cancels — see `tests::erfc_matches_mpmath_table`); underflows smoothly
/// to `0.0` for `z` beyond about 27, where `erfc` is below `1e-310`.
pub fn erfc(z: f64) -> f64 {
    if z < 0.0 {
        return 2.0 - erfc(-z);
    }
    if z <= SWITCH {
        1.0 - erf_series(z)
    } else {
        erfc_cf(z)
    }
}

/// `∫ erfc(u) du` — the antiderivative with `F(0) = -1/√π`, i.e.
/// `F(u) = u erfc(u) - e^{-u²}/√π`.
///
/// Needed because the finite-volume reference for case (a) is the **cell
/// average** of `erfc`, not its value at the cell centre. Comparing a cell-
/// averaged field against a point value would add an `O(h²)` term of the wrong
/// provenance to the measured error.
pub fn erfc_antideriv(u: f64) -> f64 {
    u * erfc(u) - exp_neg_sq(u) * INV_SQRT_PI
}

/// Confluent (all-positive-term) series for `erf`, valid and well-conditioned for
/// `0 <= z <= SWITCH`.
fn erf_series(z: f64) -> f64 {
    if z == 0.0 {
        return 0.0;
    }
    let zz = z * z;
    // term_n = (2 z²)^n / (1·3·5···(2n+1)); term_0 = 1.
    let mut term = 1.0f64;
    let mut sum = 1.0f64;
    let mut n = 0usize;
    loop {
        n += 1;
        term *= 2.0 * zz / (2.0 * n as f64 + 1.0);
        sum += term;
        if term <= EPS * sum {
            break;
        }
        assert!(n < 500, "erf series failed to converge at z = {z}");
    }
    2.0 * z * INV_SQRT_PI * exp_neg_sq(z) * sum
}

/// Continued fraction for `Q(1/2, z²) = erfc(z)`, modified Lentz.
///
/// `Q(a, x) = e^{-x + a ln x} / Γ(a) · CF`, with `a = 1/2`, `x = z²`,
/// `Γ(1/2) = √π`.
fn erfc_cf(z: f64) -> f64 {
    let a = 0.5f64;
    let x = z * z;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    let mut i = 0usize;
    loop {
        i += 1;
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
        assert!(i < 1000, "erfc continued fraction failed to converge at z = {z}");
    }
    // exp(-x + a ln x) / Γ(a) · h, with a ln x = ln z, so e^{a ln x} = z.
    exp_neg_sq(z) * z * INV_SQRT_PI * h
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(z, erfc(z))` to 25 significant digits, generated independently of this
    /// crate with:
    ///
    /// ```text
    /// uv run --quiet --with mpmath python3 -I -c "
    /// from mpmath import mp, erfc, mpf
    /// mp.dps = 50
    /// zs = [0.0, 1e-8, 0.125, 0.5, 1.0, 1.2247448713915890, 1.3, 2.0, 3.5,
    ///       5.0, 6.0, 8.0, 11.1803398874989485, 15.0, 20.0, 26.0]
    /// for z in zs:
    ///     print('(%r, %s),' % (z, mp.nstr(erfc(mpf(z)), 25)))"
    /// ```
    ///
    /// **`mpf(float(z))`, not `mpf('<decimal>')`, and that matters.** `erfc` is
    /// exponentially steep: `d(erfc)/erfc = -2z dz`, so at `z ~ 11` a one-ulp
    /// difference between the decimal `11.1803398874989485` and the `f64` nearest
    /// it is a **4e-14** relative difference in `erfc`. Generating the reference
    /// at the decimal string would therefore measure the argument's rounding,
    /// not this module's accuracy — an earlier version of this table did exactly
    /// that and reported a spurious 1.3e-14 error. The table is generated at the
    /// exact `f64` arguments the test passes in.
    ///
    /// The table straddles the `SWITCH` branch point deliberately (1.2247…,
    /// then 1.3), so a discontinuity between the two expansions would show up.
    #[allow(clippy::excessive_precision)]
    const TABLE: &[(f64, f64)] = &[
        (0.0, 1.0),
        (1e-08, 0.9999999887162083290448744),
        (0.125, 0.8596837951986661826069706),
        (0.5, 0.4795001221869534623172533),
        (1.0, 0.1572992070502851306587794),
        (1.224744871391589, 0.08326451666355042915513652),
        (1.3, 0.06599205505934755414981464),
        (2.0, 0.004677734981047265837930744),
        (3.5, 0.0000007430983723414127455236838),
        (5.0, 1.537459794428034850188343e-12),
        (6.0, 2.151973671249891311659335e-17),
        (8.0, 1.122429717298292707996789e-29),
        (11.180339887498949, 2.596807039340154189430783e-56),
        (15.0, 7.212994172451206666565067e-100),
        (20.0, 5.395865611607900928934999e-176),
        (26.0, 5.663192408856142846475728e-296),
    ];

    /// Measured worst relative error against the table: **1.67e-15**, at
    /// `z = SWITCH` exactly. The band is `1e-14`, and the reason it is not a few
    /// ulp is structural rather than sloppy: below `SWITCH`, `erfc` is computed
    /// as `1 - erf`, and at the branch point `erfc ~ 0.0833`, so the subtraction
    /// amplifies `erf`'s own few-ulp error by `1/0.0833 ~ 12`. The *absolute*
    /// error is therefore still `<= 2e-16` for every `z` — ten orders of
    /// magnitude below the tightest band anywhere in this bench (`1e-6`, in
    /// `mode selfcheck`), so `erfc` is nowhere the limiting term.
    ///
    /// The alternative — a Cody-style rational approximation accurate to full
    /// relative precision across the mid-range — was rejected on purpose: its
    /// coefficients would have to be transcribed, which is the exact failure
    /// mode ("from memory") this bench exists to avoid. Two convergent
    /// expansions iterated to `1e-17` are auditable; a table of fitted constants
    /// is not.
    #[test]
    fn erfc_matches_mpmath_table() {
        let mut worst = 0.0f64;
        let mut worst_abs = 0.0f64;
        for &(z, want) in TABLE {
            let got = erfc(z);
            let rel = if want == 0.0 {
                got.abs()
            } else {
                ((got - want) / want).abs()
            };
            worst = worst.max(rel);
            worst_abs = worst_abs.max((got - want).abs());
            assert!(
                rel < 1.0e-14,
                "erfc({z}) = {got:.17e}, mpmath {want:.17e}, rel {rel:.3e}"
            );
        }
        assert!(
            worst_abs < 1.0e-15,
            "worst absolute deviation {worst_abs:.3e} (worst relative {worst:.3e})"
        );
    }

    #[test]
    fn erf_and_erfc_are_complementary() {
        for i in 0..400 {
            let z = i as f64 * 0.02;
            let s = erf(z) + erfc(z);
            assert!((s - 1.0).abs() < 4.0e-16, "erf+erfc at {z} = {s:.17e}");
        }
    }

    #[test]
    fn erfc_is_odd_about_one() {
        // erfc(-z) = 2 - erfc(z), exercised on the negative branch.
        for i in 1..200 {
            let z = i as f64 * 0.03;
            let lhs = erfc(-z);
            let rhs = 2.0 - erfc(z);
            assert!((lhs - rhs).abs() < 4.0e-16, "at {z}");
        }
    }

    #[test]
    fn antiderivative_differentiates_back_to_erfc() {
        // Central difference of the antiderivative must return erfc. This is a
        // check on `erfc_antideriv`'s algebra, not on erfc itself.
        for i in 1..60 {
            let u = i as f64 * 0.1;
            let d = 1.0e-5;
            let num = (erfc_antideriv(u + d) - erfc_antideriv(u - d)) / (2.0 * d);
            let want = erfc(u);
            // O(d²) truncation of the central difference dominates: ~1e-10·|f''|.
            assert!(
                (num - want).abs() < 1.0e-9 + 1.0e-9 * want.abs(),
                "d/du F at {u}: {num:.12e} vs erfc {want:.12e}"
            );
        }
    }
}
