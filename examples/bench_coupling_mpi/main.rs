//! Multi-rank MPI parity gate for `field_transfer`'s reduced coupling
//! accelerators.
//!
//! A partitioned coupling interface of `N` DOFs is split into contiguous,
//! deliberately uneven slices across the MPI ranks. The fixed-point map is
//!
//! ```text
//! H(x) = D x + u (v^T x) + b(t)
//! ```
//!
//! — a diagonal part with every eigenvalue in `[-2.6, -1.4]` (unrelaxed
//! iteration diverges, as in strong added-mass FSI) plus a rank-one term that
//! couples every DOF to every other, so evaluating `H` itself needs an
//! all-reduce, like a real distributed interface. Each rank:
//!
//! 1. runs Aitken and IQN-ILS through `accelerate_reduced(&CommReduction, ..)`
//!    on its slice, converging on `relative_residual_l2_reduced < TOL`, for
//!    `STEPS` time windows (so IQN-ILS's time-window reuse is exercised);
//! 2. runs the **same** problem serially on the whole interface in-process
//!    (`SerialReduction`) — the one-rank reference — and compares its slice;
//! 3. compares the converged iterate with the closed-form fixed point
//!    (Sherman–Morrison), an independent reference;
//! 4. repeats (1) with the **unreduced** `accelerate` — the pre-hook behaviour —
//!    as a negative control that must *not* reproduce the serial trajectory on
//!    more than one rank.
//!
//! All comparisons are all-reduced; rank 0 prints one `RESULT` line per
//! accelerator. `sweep.py` runs this at 1, 2, 3 and 4 ranks and applies the
//! bands.

use std::env;
use std::time::Instant;

use field_transfer::{
    relative_residual_l2_reduced, AitkenAccelerator, AitkenConfig, CommReduction,
    CouplingAccelerator, IdentityReduction, IqnIlsAccelerator, IqnIlsConfig, SerialReduction,
};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};

const STEPS: usize = 3;
const TOL: f64 = 1e-10;
const MAX_ITERS: usize = 200;

fn d(i: usize) -> f64 {
    -2.0 - 0.5 * (i as f64 * 0.7).sin()
}
fn u(i: usize) -> f64 {
    0.05 * (1.0 + (i as f64 * 0.3).cos())
}
fn v(i: usize, n: usize) -> f64 {
    // Scaled by 1/n so `v^T u` (the rank-one term's strength) does not grow
    // with the interface size.
    40.0 / n as f64 * (1.0 + (i as f64 * 0.11).sin())
}
fn b(i: usize, step: usize) -> f64 {
    (i as f64 * 0.5 + step as f64).sin() + 0.3 * step as f64
}

struct Problem {
    n: usize,
}

impl Problem {
    fn eval_h(&self, red: &dyn IdentityReduction, lo: usize, x: &[f64], step: usize, out: &mut [f64]) {
        let local: f64 = x.iter().enumerate().map(|(k, &xk)| v(lo + k, self.n) * xk).sum();
        let vx = red.sum_f64(local);
        for (k, o) in out.iter_mut().enumerate() {
            let i = lo + k;
            *o = d(i) * x[k] + u(i) * vx + b(i, step);
        }
    }

    /// Closed-form fixed point on `[lo, lo+len)`, `x = (I - D - u v^T)^{-1} b`.
    fn exact(&self, step: usize, lo: usize, len: usize) -> Vec<f64> {
        let n = self.n;
        let m = |i: usize| 1.0 - d(i);
        let vmb: f64 = (0..n).map(|i| v(i, n) * b(i, step) / m(i)).sum();
        let vmu: f64 = (0..n).map(|i| v(i, n) * u(i) / m(i)).sum();
        (lo..lo + len)
            .map(|i| b(i, step) / m(i) + u(i) / m(i) * vmb / (1.0 - vmu))
            .collect()
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Aitken,
    IqnIls,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Aitken => "aitken",
            Kind::IqnIls => "iqn_ils",
        }
    }
}

/// Everything one run observed on this rank.
#[derive(Default)]
struct Trace {
    x_per_step: Vec<Vec<f64>>,
    iters: Vec<usize>,
    /// IQN-ILS retained QR rank after every iteration (empty for Aitken).
    qr_ranks: Vec<usize>,
    /// Aitken omega after every iteration (empty for IQN-ILS).
    omegas: Vec<f64>,
    /// Whether each omega is the first secant update of its time window
    /// (iteration index 1: the first with a previous residual to difference).
    omega_first: Vec<bool>,
}

fn run(
    p: &Problem,
    kind: Kind,
    red: &dyn IdentityReduction,
    reduce_accel: bool,
    lo: usize,
    len: usize,
) -> Trace {
    let mut aitken = AitkenAccelerator::new(AitkenConfig::default());
    let mut iqn = IqnIlsAccelerator::new(IqnIlsConfig::default());
    let mut x = vec![0.0; len];
    let mut xt = vec![0.0; len];
    let mut xn = vec![0.0; len];
    let mut t = Trace::default();
    for step in 0..STEPS {
        let mut it = 0;
        loop {
            p.eval_h(red, lo, &x, step, &mut xt);
            // The convergence test is always reduced: it is the loop's control
            // flow, and the control must not deadlock — only the accelerator's
            // inner products are switched off.
            let res = relative_residual_l2_reduced(red, &x, &xt);
            if res < TOL || it >= MAX_ITERS {
                break;
            }
            let acc: &mut dyn CouplingAccelerator = match kind {
                Kind::Aitken => &mut aitken,
                Kind::IqnIls => &mut iqn,
            };
            if reduce_accel {
                acc.accelerate_reduced(red, &x, &xt, &mut xn);
            } else {
                acc.accelerate(&x, &xt, &mut xn);
            }
            match kind {
                Kind::Aitken => {
                    t.omegas.push(aitken.omega());
                    t.omega_first.push(it == 1);
                }
                Kind::IqnIls => t.qr_ranks.push(iqn.last_effective_rank()),
            }
            x.copy_from_slice(&xn);
            it += 1;
        }
        t.iters.push(it);
        t.x_per_step.push(x.clone());
        match kind {
            Kind::Aitken => aitken.advance_timestep(),
            Kind::IqnIls => iqn.advance_timestep(),
        }
    }
    t
}

/// Contiguous, uneven slice for `rank` of `size`: rank `r` gets a share
/// weighted by `r + 1`, so no two ranks own the same count.
fn slice(n: usize, rank: usize, size: usize) -> (usize, usize) {
    let total_w: usize = (1..=size).sum();
    let mut lo = 0;
    for r in 0..size {
        let len = if r + 1 == size { n - lo } else { n * (r + 1) / total_w };
        if r == rank {
            return (lo, len);
        }
        lo += len;
    }
    unreachable!()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0_f64, |m, (&x, &y)| m.max((x - y).abs()))
}

fn max_abs(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, &x| m.max(x.abs()))
}

fn join<T: std::fmt::Display>(v: &[T]) -> String {
    v.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
}

fn main() {
    let mut n: usize = 4096;
    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--n" => {
                n = args[i + 1].parse().expect("--n N");
                i += 2;
            }
            other => {
                eprintln!("usage: bench_coupling_mpi [--n N]   (unknown argument {other})");
                std::process::exit(64);
            }
        }
    }

    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = usize::try_from(comm.rank()).expect("rank");
    let size = usize::try_from(comm.size()).expect("size");
    let red = CommReduction::new(&comm);
    let p = Problem { n };
    let (lo, len) = slice(n, rank, size);
    let min_len = -red.max_f64(-(len as f64));

    let mut all_ok = true;
    for kind in [Kind::Aitken, Kind::IqnIls] {
        let t0 = Instant::now();
        let dist = run(&p, kind, &red, true, lo, len);
        let wall = red.max_f64(t0.elapsed().as_secs_f64());
        let serial = run(&p, kind, &SerialReduction, true, 0, n);
        let unred = run(&p, kind, &red, false, lo, len);

        let mut parity = 0.0_f64;
        let mut exact_err = 0.0_f64;
        let mut unred_parity = 0.0_f64;
        let mut scale = 0.0_f64;
        for step in 0..STEPS {
            let s_slice = &serial.x_per_step[step][lo..lo + len];
            let ex = p.exact(step, lo, len);
            parity = parity.max(max_abs_diff(&dist.x_per_step[step], s_slice));
            unred_parity = unred_parity.max(max_abs_diff(&unred.x_per_step[step], s_slice));
            exact_err = exact_err.max(max_abs_diff(&dist.x_per_step[step], &ex));
            scale = scale.max(max_abs(&ex));
        }
        let scale = red.max_f64(scale);
        let parity_rel = red.max_f64(parity) / scale;
        let exact_rel = red.max_f64(exact_err) / scale;
        let unred_rel = red.max_f64(unred_parity) / scale;

        // Control-flow fingerprints: identical on every rank and equal to serial.
        let iters_differ = red.any(dist.iters != serial.iters);
        let qr_differ = red.any(dist.qr_ranks != serial.qr_ranks);
        // Aitken's omega is a recursive product of secant ratios
        // `r_{k-1}^T dr / dr^T dr`. Its round-off grows like |x| / |r| as the
        // residual falls, so late in a window it differs between summation
        // orders (measured: up to 3e-5 relative at 2-4 ranks) even though the
        // iterate it multiplies agrees to 1e-15 — the omega there scales a
        // residual of size ~TOL. The well-conditioned omega is the **first
        // secant update of each window**, formed from O(1) residuals: that is
        // gated (an unreduced Aitken gets it wrong at O(1)); the whole history
        // is reported as `omega_dev_all` and not gated.
        let omega_rel = |a: f64, b: f64| (a - b).abs() / b.abs();
        let omega_dev_all = red.max_f64(
            dist.omegas
                .iter()
                .zip(&serial.omegas)
                .fold(0.0_f64, |m, (&a, &b)| m.max(omega_rel(a, b))),
        );
        let omega_dev = red.max_f64(
            dist.omegas
                .iter()
                .zip(&serial.omegas)
                .zip(&serial.omega_first)
                .filter(|(_, &first)| first)
                .fold(0.0_f64, |m, ((&a, &b), _)| m.max(omega_rel(a, b))),
        );
        let unred_omega_dev = red.max_f64(
            unred
                .omegas
                .iter()
                .zip(&serial.omegas)
                .zip(&serial.omega_first)
                .filter(|(_, &first)| first)
                .fold(0.0_f64, |m, ((&a, &b), _)| m.max(omega_rel(a, b))),
        );
        let omega_len_differ = red.any(dist.omegas.len() != serial.omegas.len());
        let unred_iters_differ = red.any(unred.iters != serial.iters);
        // Every rank must hold the same reduced verdict bit for bit.
        let spread = red.max_f64(parity_rel) + red.max_f64(-parity_rel);

        let ok = parity_rel <= 1e-12
            && exact_rel <= 1e-8
            && !iters_differ
            && !qr_differ
            && !omega_len_differ
            && omega_dev <= 1e-12
            && spread == 0.0
            && (size > 1 || parity_rel == 0.0)
            && (size == 1 || unred_rel > 1e-9 || unred_iters_differ);
        all_ok &= ok;

        if rank == 0 {
            println!(
                "RESULT accel={} ranks={} n={} min_local={} steps={} iters={} serial_iters={} \
                 qr_ranks_match={} omega_dev={:e} omega_dev_all={:e} unreduced_omega_dev={:e} parity_rel={:e} exact_rel={:e} \
                 unreduced_parity_rel={:e} unreduced_iters={} unreduced_iters_differ={} \
                 spread={:e} wall_s={:.4} ok={}",
                kind.name(),
                size,
                n,
                min_len,
                STEPS,
                join(&dist.iters),
                join(&serial.iters),
                !qr_differ,
                omega_dev,
                omega_dev_all,
                unred_omega_dev,
                parity_rel,
                exact_rel,
                unred_rel,
                join(&unred.iters),
                unred_iters_differ,
                spread,
                wall,
                ok
            );
        }
    }

    let code = i32::from(!all_ok);
    drop(red);
    drop(comm);
    finalize_mpi();
    std::process::exit(code);
}
