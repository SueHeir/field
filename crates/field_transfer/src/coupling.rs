//! Partitioned multiphysics fixed-point coupling accelerators (preCICE parity).
//!
//! When two solvers are coupled in a partitioned (black-box) loop — fluid and
//! structure in FSI, fluid and solid conduction in CHT, or mesh and particle
//! domains — each coupling iteration evaluates the composed fixed-point map
//! `x_tilde = H(x_k)` with interface residual `r_k = x_tilde - x_k`.
//!
//! Under strong coupling (for example, incompressible FSI with high added-mass
//! ratio `m_a / m_s > 1`, or CHT with high conductivity contrast across a
//! Dirichlet–Neumann split), unrelaxed fixed-point iteration `x_{k+1} = H(x_k)`
//! is unconditionally unstable. This module provides the two standard preCICE
//! implicit coupling accelerators (plus constant under-relaxation as a
//! baseline):
//!
//! - [`AitkenAccelerator`]: Aitken dynamic under-relaxation (Irons & Tuck 1969;
//!   Küttler & Wall 2008), computing a scalar relaxation factor `omega_k` from
//!   consecutive interface residuals.
//! - [`IqnIlsAccelerator`]: Interface Quasi-Newton with Inverse Least Squares
//!   (Degroote, Bathe & Vierendeels 2009; Bungartz et al. 2016; Chourdakis et
//!   al. 2022), approximating the inverse residual Jacobian from secant pairs
//!   `(V, W)` with QR2-style collinearity filtering and optional time-window
//!   reuse across time steps.
//! - [`ConstantRelaxation`]: fixed under-relaxation `x_{k+1} = x_k + omega * r_k`
//!   (including explicit/unrelaxed coupling at `omega = 1.0`).
//!
//! # Solver-agnostic design
//!
//! All accelerators operate on plain `&[f64]` interface vectors, so they are
//! shared across CFD (`dev_field_efvm`), FEM (`dev_field_fem`), conduction,
//! peridynamics, and any other partitioned multiphysics consumer without
//! coupling to a specific mesh or physics crate.

use std::collections::VecDeque;

/// Common interface for partitioned fixed-point coupling accelerators.
///
/// Each coupling iteration produces an unrelaxed output `x_tilde = H(x_k)` from
/// the current interface iterate `x_k`. The accelerator combines `x_k`,
/// `x_tilde`, and its iteration history to produce the next iterate `x_next`.
pub trait CouplingAccelerator {
    /// Compute the next interface iterate `x_next` from `x_k` and `x_tilde = H(x_k)`.
    ///
    /// # Panics
    /// Panics if `x_k`, `x_tilde`, and `x_next` do not all have the same length.
    fn accelerate(&mut self, x_k: &[f64], x_tilde: &[f64], x_next: &mut [f64]);

    /// Notify the accelerator that the current time step (coupling window) has
    /// converged and a new time step is starting.
    fn advance_timestep(&mut self);

    /// Clear all stored history and restore the accelerator to its initial state.
    fn reset(&mut self);
}

/// Euclidean (L2) norm of the fixed-point residual `r = x_tilde - x_k`.
///
/// # Panics
/// Panics if `x_k.len() != x_tilde.len()`.
pub fn residual_l2(x_k: &[f64], x_tilde: &[f64]) -> f64 {
    assert_eq!(x_k.len(), x_tilde.len(), "x_k and x_tilde must have equal length");
    x_k.iter()
        .zip(x_tilde.iter())
        .map(|(&a, &b)| {
            let d = b - a;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

/// Relative L2 fixed-point residual `||x_tilde - x_k||_2 / max(||x_tilde||_2, 1e-30)`.
///
/// # Panics
/// Panics if `x_k.len() != x_tilde.len()`.
pub fn relative_residual_l2(x_k: &[f64], x_tilde: &[f64]) -> f64 {
    assert_eq!(x_k.len(), x_tilde.len(), "x_k and x_tilde must have equal length");
    let num = residual_l2(x_k, x_tilde);
    let den = l2_norm(x_tilde).max(1e-30);
    num / den
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

// ────────────────────────── Constant under-relaxation ─────────────────────────

/// Constant under-relaxation: `x_{k+1} = x_k + omega * (x_tilde - x_k)`.
///
/// Setting `omega = 1.0` yields unrelaxed (explicit / plain Gauss–Seidel)
/// fixed-point iteration.
#[derive(Clone, Copy, Debug)]
pub struct ConstantRelaxation {
    omega: f64,
}

impl ConstantRelaxation {
    /// Construct a constant-relaxation accelerator with factor `omega > 0`.
    ///
    /// # Panics
    /// Panics if `omega` is not finite or `omega <= 0.0`.
    pub fn new(omega: f64) -> Self {
        assert!(omega.is_finite() && omega > 0.0, "omega must be finite and > 0, got {omega}");
        Self { omega }
    }

    /// Return the fixed relaxation factor `omega`.
    pub fn omega(&self) -> f64 {
        self.omega
    }
}

impl CouplingAccelerator for ConstantRelaxation {
    fn accelerate(&mut self, x_k: &[f64], x_tilde: &[f64], x_next: &mut [f64]) {
        assert_eq!(x_k.len(), x_tilde.len(), "x_k and x_tilde must have equal length");
        assert_eq!(x_k.len(), x_next.len(), "x_k and x_next must have equal length");
        let w = self.omega;
        for ((dst, &xk), &xt) in x_next.iter_mut().zip(x_k.iter()).zip(x_tilde.iter()) {
            *dst = xk + w * (xt - xk);
        }
    }

    fn advance_timestep(&mut self) {}

    fn reset(&mut self) {}
}

// ────────────────────── Aitken dynamic under-relaxation ───────────────────────

/// Configuration for [`AitkenAccelerator`].
#[derive(Clone, Copy, Debug)]
pub struct AitkenConfig {
    /// Initial relaxation factor `omega_0` used on the first iteration before a
    /// secant residual difference is available. Typical values: `0.1..=0.5`.
    pub initial_omega: f64,
    /// Lower safeguard bound on the dynamic relaxation factor.
    pub min_omega: f64,
    /// Upper safeguard bound on the dynamic relaxation factor.
    pub max_omega: f64,
    /// Threshold on `||r_k - r_{k-1}||_2^2` below which `omega` is kept
    /// unchanged to avoid division by zero.
    pub zero_tol: f64,
}

impl Default for AitkenConfig {
    fn default() -> Self {
        Self {
            initial_omega: 0.5,
            min_omega: 1e-4,
            max_omega: 2.0,
            zero_tol: 1e-30,
        }
    }
}

/// Aitken dynamic under-relaxation accelerator (preCICE `aitken`).
///
/// On iteration `k = 0` of a time step, applies constant under-relaxation with
/// `omega_0`. For `k >= 1`, updates the scalar relaxation factor using the
/// secant formula:
///
/// ```text
/// delta_r = r_k - r_{k-1}
/// omega_k = -omega_{k-1} * (r_{k-1}^T delta_r) / (delta_r^T delta_r)
/// x_{k+1} = x_k + omega_k * r_k
/// ```
///
/// clamped to `[min_omega, max_omega]`.
#[derive(Clone, Debug)]
pub struct AitkenAccelerator {
    config: AitkenConfig,
    omega: f64,
    prev_r: Vec<f64>,
    has_prev: bool,
}

impl AitkenAccelerator {
    /// Create a new Aitken accelerator with the given configuration.
    ///
    /// # Panics
    /// Panics if configuration parameters are non-finite or out of valid bounds.
    pub fn new(config: AitkenConfig) -> Self {
        assert!(
            config.initial_omega.is_finite() && config.initial_omega > 0.0,
            "initial_omega must be finite and > 0"
        );
        assert!(
            config.min_omega.is_finite()
                && config.max_omega.is_finite()
                && config.min_omega > 0.0
                && config.min_omega <= config.max_omega,
            "must satisfy 0 < min_omega <= max_omega"
        );
        assert!(
            config.zero_tol.is_finite() && config.zero_tol >= 0.0,
            "zero_tol must be finite and >= 0"
        );
        Self {
            omega: config.initial_omega.clamp(config.min_omega, config.max_omega),
            config,
            prev_r: Vec::new(),
            has_prev: false,
        }
    }

    /// Return the most recently used relaxation factor `omega_k`.
    pub fn omega(&self) -> f64 {
        self.omega
    }
}

impl CouplingAccelerator for AitkenAccelerator {
    fn accelerate(&mut self, x_k: &[f64], x_tilde: &[f64], x_next: &mut [f64]) {
        assert_eq!(x_k.len(), x_tilde.len(), "x_k and x_tilde must have equal length");
        assert_eq!(x_k.len(), x_next.len(), "x_k and x_next must have equal length");
        let n = x_k.len();

        if self.has_prev {
            assert_eq!(
                self.prev_r.len(),
                n,
                "interface vector length changed within a time step"
            );
            let mut num = 0.0;
            let mut den = 0.0;
            for i in 0..n {
                let r_cur = x_tilde[i] - x_k[i];
                let r_old = self.prev_r[i];
                let dr = r_cur - r_old;
                num += r_old * dr;
                den += dr * dr;
                self.prev_r[i] = r_cur;
            }
            if den > self.config.zero_tol {
                let raw = -self.omega * (num / den);
                self.omega = raw.clamp(self.config.min_omega, self.config.max_omega);
            }
        } else {
            self.prev_r.resize(n, 0.0);
            for i in 0..n {
                self.prev_r[i] = x_tilde[i] - x_k[i];
            }
            self.has_prev = true;
        }

        let w = self.omega;
        for i in 0..n {
            x_next[i] = x_k[i] + w * self.prev_r[i];
        }
    }

    fn advance_timestep(&mut self) {
        self.has_prev = false;
        // Carry over the converged relaxation factor safeguarded to <= 1.0,
        // matching preCICE's cross-step Aitken initialization.
        let hi = self.config.max_omega.min(1.0).max(self.config.min_omega);
        self.omega = self.omega.clamp(self.config.min_omega, hi);
    }

    fn reset(&mut self) {
        self.omega = self
            .config
            .initial_omega
            .clamp(self.config.min_omega, self.config.max_omega);
        self.prev_r.clear();
        self.has_prev = false;
    }
}

// ────────────── IQN-ILS (Interface Quasi-Newton Inverse Least Squares) ────────

/// Configuration for [`IqnIlsAccelerator`].
#[derive(Clone, Copy, Debug)]
pub struct IqnIlsConfig {
    /// Initial under-relaxation factor used when no secant pairs are available
    /// yet (typically iteration 0 of the first time step).
    pub initial_omega: f64,
    /// Maximum total number of secant columns `(v_j, w_j)` included in the
    /// least-squares system across the current and reused time windows.
    pub max_used_iterations: usize,
    /// Number of past converged time windows whose secant pairs are retained
    /// and reused in subsequent time steps (`0` disables reuse).
    pub time_windows_reused: usize,
    /// QR2 collinearity filter tolerance `eps_filter`: a candidate secant
    /// column `v_j` is dropped if its orthogonal component after projection
    /// against newer columns satisfies `||v_j^perp||_2 <= eps_filter * ||v_j||_2`.
    pub qr_filter_tol: f64,
}

impl Default for IqnIlsConfig {
    fn default() -> Self {
        Self {
            initial_omega: 0.1,
            max_used_iterations: 50,
            time_windows_reused: 10,
            qr_filter_tol: 1e-12,
        }
    }
}

type SecantWindow = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// Interface Quasi-Newton with Inverse Least Squares (preCICE `IQN-ILS`).
///
/// Builds secant pairs `v_j = r_j - r_{j-1}` and `w_j = x_tilde_j - x_tilde_{j-1}`
/// ordered newest-first, applies QR2-filtered modified Gram–Schmidt with
/// reorthogonalization (DGKS) to drop collinear columns from `(V, W)`, solves
/// `min_alpha ||V alpha + r_k||_2` via `R alpha = -Q^T r_k`, and computes the
/// quasi-Newton update:
///
/// ```text
/// x_{k+1} = x_tilde_k + W * alpha
/// ```
///
/// On the first iteration before any secant pair exists (or if all columns are
/// filtered out), falls back to under-relaxation `x_{k+1} = x_k + initial_omega * r_k`.
#[derive(Clone, Debug)]
pub struct IqnIlsAccelerator {
    config: IqnIlsConfig,
    cur_v: Vec<Vec<f64>>,
    cur_w: Vec<Vec<f64>>,
    past_windows: VecDeque<SecantWindow>,
    prev_r: Vec<f64>,
    prev_x_tilde: Vec<f64>,
    has_prev: bool,
    last_rank: usize,
}

impl IqnIlsAccelerator {
    /// Create a new IQN-ILS accelerator with the given configuration.
    ///
    /// # Panics
    /// Panics if `initial_omega` is not finite/positive, `max_used_iterations == 0`,
    /// or `qr_filter_tol` is negative or non-finite.
    pub fn new(config: IqnIlsConfig) -> Self {
        assert!(
            config.initial_omega.is_finite() && config.initial_omega > 0.0,
            "initial_omega must be finite and > 0"
        );
        assert!(
            config.max_used_iterations > 0,
            "max_used_iterations must be > 0"
        );
        assert!(
            config.qr_filter_tol.is_finite() && config.qr_filter_tol >= 0.0,
            "qr_filter_tol must be finite and >= 0"
        );
        Self {
            config,
            cur_v: Vec::new(),
            cur_w: Vec::new(),
            past_windows: VecDeque::new(),
            prev_r: Vec::new(),
            prev_x_tilde: Vec::new(),
            has_prev: false,
            last_rank: 0,
        }
    }

    /// Number of linearly independent secant columns retained after QR2
    /// filtering during the most recent [`accelerate`](Self::accelerate) call.
    pub fn last_effective_rank(&self) -> usize {
        self.last_rank
    }

    /// Total number of secant columns currently stored across the active and
    /// reused time windows.
    pub fn stored_columns(&self) -> usize {
        let past: usize = self.past_windows.iter().map(|(v, _)| v.len()).sum();
        self.cur_v.len() + past
    }
}

impl CouplingAccelerator for IqnIlsAccelerator {
    fn accelerate(&mut self, x_k: &[f64], x_tilde: &[f64], x_next: &mut [f64]) {
        assert_eq!(x_k.len(), x_tilde.len(), "x_k and x_tilde must have equal length");
        assert_eq!(x_k.len(), x_next.len(), "x_k and x_next must have equal length");
        let n = x_k.len();

        let r_k: Vec<f64> = x_tilde.iter().zip(x_k.iter()).map(|(&xt, &xk)| xt - xk).collect();

        if self.has_prev {
            assert_eq!(
                self.prev_r.len(),
                n,
                "interface vector length changed within a time step"
            );
            let v: Vec<f64> = r_k
                .iter()
                .zip(self.prev_r.iter())
                .map(|(&rc, &rp)| rc - rp)
                .collect();
            let w: Vec<f64> = x_tilde
                .iter()
                .zip(self.prev_x_tilde.iter())
                .map(|(&xc, &xp)| xc - xp)
                .collect();
            self.cur_v.push(v);
            self.cur_w.push(w);
        }

        self.prev_r.clear();
        self.prev_r.extend_from_slice(&r_k);
        self.prev_x_tilde.clear();
        self.prev_x_tilde.extend_from_slice(x_tilde);
        self.has_prev = true;

        // Collect candidate (v, w) pairs newest-first, capped at max_used_iterations.
        let mut candidates: Vec<(&[f64], &[f64])> =
            Vec::with_capacity(self.config.max_used_iterations.min(self.stored_columns()));
        for (v, w) in self.cur_v.iter().rev().zip(self.cur_w.iter().rev()) {
            if candidates.len() >= self.config.max_used_iterations {
                break;
            }
            candidates.push((v.as_slice(), w.as_slice()));
        }
        for (win_v, win_w) in &self.past_windows {
            if candidates.len() >= self.config.max_used_iterations {
                break;
            }
            for (v, w) in win_v.iter().rev().zip(win_w.iter().rev()) {
                if candidates.len() >= self.config.max_used_iterations {
                    break;
                }
                if v.len() == n {
                    candidates.push((v.as_slice(), w.as_slice()));
                }
            }
        }

        if candidates.is_empty() {
            self.last_rank = 0;
            let w0 = self.config.initial_omega;
            for i in 0..n {
                x_next[i] = x_k[i] + w0 * r_k[i];
            }
            return;
        }

        // Economy QR with QR2 collinearity filtering and DGKS reorthogonalization.
        let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(candidates.len().min(n));
        let mut r_cols: Vec<Vec<f64>> = Vec::with_capacity(candidates.len().min(n));
        let mut kept_w: Vec<&[f64]> = Vec::with_capacity(candidates.len().min(n));

        for (v_col, w_col) in candidates {
            if q_cols.len() >= n {
                break;
            }
            let orig_norm = l2_norm(v_col);
            if orig_norm <= 1e-30 {
                continue;
            }

            let m = q_cols.len();
            let mut u = v_col.to_vec();
            let mut r_col = vec![0.0; m + 1];

            // Two-pass modified Gram–Schmidt (DGKS) for machine-precision orthogonality.
            for _ in 0..2 {
                for j in 0..m {
                    let h = dot(&q_cols[j], &u);
                    r_col[j] += h;
                    for (ui, &qji) in u.iter_mut().zip(q_cols[j].iter()) {
                        *ui -= h * qji;
                    }
                }
            }

            let rem_norm = l2_norm(&u);
            if rem_norm <= self.config.qr_filter_tol * orig_norm || rem_norm <= 1e-30 {
                continue;
            }

            let inv = 1.0 / rem_norm;
            for ui in &mut u {
                *ui *= inv;
            }
            r_col[m] = rem_norm;

            q_cols.push(u);
            r_cols.push(r_col);
            kept_w.push(w_col);
        }

        let m = kept_w.len();
        self.last_rank = m;

        if m == 0 {
            let w0 = self.config.initial_omega;
            for i in 0..n {
                x_next[i] = x_k[i] + w0 * r_k[i];
            }
            return;
        }

        // Solve R * alpha = -Q^T * r_k via upper-triangular back-substitution.
        let rhs: Vec<f64> = q_cols.iter().map(|q| -dot(q, &r_k)).collect();
        let mut alpha = vec![0.0; m];
        for j in (0..m).rev() {
            let mut sum = rhs[j];
            for col in (j + 1)..m {
                sum -= r_cols[col][j] * alpha[col];
            }
            alpha[j] = sum / r_cols[j][j];
        }

        // x_{k+1} = x_tilde_k + W * alpha.
        x_next.copy_from_slice(x_tilde);
        for (&a, w_col) in alpha.iter().zip(kept_w.iter()) {
            for (dst, &w_val) in x_next.iter_mut().zip(w_col.iter()) {
                *dst += a * w_val;
            }
        }
    }

    fn advance_timestep(&mut self) {
        if !self.cur_v.is_empty() && self.config.time_windows_reused > 0 {
            let v = std::mem::take(&mut self.cur_v);
            let w = std::mem::take(&mut self.cur_w);
            self.past_windows.push_front((v, w));
            while self.past_windows.len() > self.config.time_windows_reused {
                self.past_windows.pop_back();
            }
        } else {
            self.cur_v.clear();
            self.cur_w.clear();
        }
        self.has_prev = false;
    }

    fn reset(&mut self) {
        self.cur_v.clear();
        self.cur_w.clear();
        self.past_windows.clear();
        self.prev_r.clear();
        self.prev_x_tilde.clear();
        self.has_prev = false;
        self.last_rank = 0;
    }
}
