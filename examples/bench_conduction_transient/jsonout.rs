//! A 60-line JSON writer, so this example adds no dependency the workspace does
//! not already carry (and so the committed JSON is byte-stable: fixed key order,
//! `{:.17e}` for every float, so a re-run's diff shows only numbers that moved).

use std::fmt::Write as _;

/// A JSON value, built explicitly in insertion order.
pub enum J {
    /// A floating-point number, written as `{:.17e}`; non-finite becomes `null`.
    N(f64),
    /// An integer.
    I(i64),
    /// A string.
    S(String),
    /// A boolean.
    B(bool),
    /// An ordered object.
    O(Vec<(String, J)>),
    /// An array.
    A(Vec<J>),
}

impl J {
    /// Convenience: an object from `(&str, J)` pairs.
    pub fn obj(pairs: Vec<(&str, J)>) -> J {
        J::O(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
    }
    /// Convenience: a string from a `&str`.
    pub fn s(v: &str) -> J {
        J::S(v.to_string())
    }

    fn write(&self, out: &mut String, indent: usize) {
        let pad = "  ".repeat(indent);
        let pad1 = "  ".repeat(indent + 1);
        match self {
            J::N(v) => {
                if v.is_finite() {
                    let _ = write!(out, "{v:.17e}");
                } else if v.is_nan() {
                    out.push_str("\"NaN\"");
                } else if *v > 0.0 {
                    out.push_str("\"Infinity\"");
                } else {
                    out.push_str("\"-Infinity\"");
                }
            }
            J::I(v) => {
                let _ = write!(out, "{v}");
            }
            J::S(v) => {
                out.push('"');
                for ch in v.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            J::B(v) => out.push_str(if *v { "true" } else { "false" }),
            J::O(kv) => {
                if kv.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (i, (k, v)) in kv.iter().enumerate() {
                    out.push_str(&pad1);
                    J::S(k.clone()).write(out, 0);
                    out.push_str(": ");
                    v.write(out, indent + 1);
                    if i + 1 < kv.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&pad);
                out.push('}');
            }
            J::A(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (i, v) in items.iter().enumerate() {
                    out.push_str(&pad1);
                    v.write(out, indent + 1);
                    if i + 1 < items.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                out.push_str(&pad);
                out.push(']');
            }
        }
    }

    /// Render to a pretty-printed JSON string with a trailing newline.
    pub fn to_string_pretty(&self) -> String {
        let mut s = String::new();
        self.write(&mut s, 0);
        s.push('\n');
        s
    }
}

/// Least-squares fit of `log|e_i| = p · log h_i + c`; returns the fitted order
/// `p` and the coefficient of determination `R²`.
///
/// Reported alongside the pairwise orders so a ladder that is drifting (an
/// `R²` well below 1) cannot be read as a clean power law.
pub fn fit_order(h: &[f64], e: &[f64]) -> (f64, f64) {
    let n = h.len() as f64;
    assert!(
        h.len() == e.len() && h.len() >= 2,
        "need >= 2 ladder points"
    );
    let xs: Vec<f64> = h.iter().map(|v| v.ln()).collect();
    let ys: Vec<f64> = e.iter().map(|v| v.abs().ln()).collect();
    let xm = xs.iter().sum::<f64>() / n;
    let ym = ys.iter().sum::<f64>() / n;
    let sxy: f64 = xs.iter().zip(&ys).map(|(x, y)| (x - xm) * (y - ym)).sum();
    let sxx: f64 = xs.iter().map(|x| (x - xm) * (x - xm)).sum();
    let p = sxy / sxx;
    let syy: f64 = ys.iter().map(|y| (y - ym) * (y - ym)).sum();
    let r2 = if syy > 0.0 {
        sxy * sxy / (sxx * syy)
    } else {
        1.0
    };
    (p, r2)
}

/// Pairwise observed orders between consecutive ladder rungs.
pub fn pairwise_orders(h: &[f64], e: &[f64]) -> Vec<f64> {
    (1..h.len())
        .map(|i| (e[i - 1] / e[i]).ln() / (h[i - 1] / h[i]).ln())
        .collect()
}
