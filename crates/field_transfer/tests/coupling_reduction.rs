//! Rank-count parity of the reduced coupling accelerators, with no launcher.
//!
//! A coupling interface partitioned over `p` "ranks" (threads here, sharing an
//! in-process all-reduce) must step exactly the same fixed-point iteration as
//! the same interface on one rank, up to the round-off of summing partials in a
//! different order. These tests run Aitken and IQN-ILS on a globally coupled
//! linear fixed-point map at 1, 2, 3 and 4 ranks — uneven slices, one rank
//! owning **zero** interface DOFs — and require:
//!
//! - the same number of coupling iterations in every time window;
//! - the same final iterate to `1e-12` relative (round-off band);
//! - IQN-ILS's retained QR rank equal in every iteration;
//! - the converged iterate equal to the closed-form fixed point (Sherman–
//!   Morrison) to `1e-8` relative — an independent reference;
//! - and, as the negative control, that the **unreduced** accelerator (each
//!   rank forming its own inner products, the pre-hook behaviour) does *not*
//!   reproduce the serial iterate on more than one rank.
//!
//! The MPI version of the same gate (real `mpirun`, 1/2/4 ranks) is
//! `examples/bench_coupling_mpi`.

use std::sync::{Barrier, Mutex};

use field_transfer::{
    relative_residual_l2_reduced, AitkenAccelerator, AitkenConfig, CouplingAccelerator,
    IdentityReduction, IqnIlsAccelerator, IqnIlsConfig, SerialReduction,
};

// ───────────────────────── in-process all-reduce ─────────────────────────

/// Shared state of an in-process communicator of `n` threads.
struct ThreadComm {
    n: usize,
    slots: Mutex<Vec<f64>>,
    barrier: Barrier,
}

impl ThreadComm {
    fn new(n: usize) -> Self {
        Self { n, slots: Mutex::new(vec![0.0; n]), barrier: Barrier::new(n) }
    }
}

/// One rank's handle. Sums in rank order, so every rank gets the same bits.
struct ThreadRank<'a> {
    comm: &'a ThreadComm,
    rank: usize,
}

impl ThreadRank<'_> {
    fn reduce(&self, local: f64, op: fn(f64, f64) -> f64, init: f64) -> f64 {
        self.comm.slots.lock().unwrap()[self.rank] = local;
        self.comm.barrier.wait();
        let out = self.comm.slots.lock().unwrap().iter().fold(init, |a, &b| op(a, b));
        // Nobody may overwrite a slot until everyone has read it.
        self.comm.barrier.wait();
        out
    }
}

impl IdentityReduction for ThreadRank<'_> {
    fn sum_f64(&self, local: f64) -> f64 {
        self.reduce(local, |a, b| a + b, 0.0)
    }
    fn max_f64(&self, local: f64) -> f64 {
        self.reduce(local, f64::max, f64::NEG_INFINITY)
    }
    fn any(&self, local: bool) -> bool {
        self.sum_f64(f64::from(local)) > 0.0
    }
    fn n_ranks(&self) -> usize {
        self.comm.n
    }
}

// ───────────────────────── the coupled problem ─────────────────────────

const N: usize = 24;
const STEPS: usize = 3;
const TOL: f64 = 1e-10;
const MAX_ITERS: usize = 200;

/// `H(x) = D x + u (v^T x) + b(t)`: a diagonal "stiff" part with every
/// eigenvalue in `[-2.6, -1.4]` (so unrelaxed iteration diverges, as in
/// strong added-mass FSI) plus a rank-one term that couples every DOF to every
/// other — so `H` itself needs a global reduction, like a real interface.
fn d(i: usize) -> f64 {
    -2.0 - 0.5 * (i as f64 * 0.7).sin()
}
fn u(i: usize) -> f64 {
    0.05 * (1.0 + (i as f64 * 0.3).cos())
}
fn v(i: usize) -> f64 {
    0.04 * (1.0 + (i as f64 * 0.11).sin())
}
fn b(i: usize, step: usize) -> f64 {
    (i as f64 * 0.5 + step as f64).sin() + 0.3 * step as f64
}

fn eval_h(red: &dyn IdentityReduction, lo: usize, x: &[f64], step: usize, out: &mut [f64]) {
    let vx = red.sum_f64(x.iter().enumerate().map(|(k, &xk)| v(lo + k) * xk).sum());
    for (k, o) in out.iter_mut().enumerate() {
        let i = lo + k;
        *o = d(i) * x[k] + u(i) * vx + b(i, step);
    }
}

/// Closed-form fixed point `x = (I - D - u v^T)^{-1} b` by Sherman–Morrison.
fn exact(step: usize) -> Vec<f64> {
    let m: Vec<f64> = (0..N).map(|i| 1.0 - d(i)).collect();
    let mb: Vec<f64> = (0..N).map(|i| b(i, step) / m[i]).collect();
    let mu: Vec<f64> = (0..N).map(|i| u(i) / m[i]).collect();
    let vmb: f64 = (0..N).map(|i| v(i) * mb[i]).sum();
    let vmu: f64 = (0..N).map(|i| v(i) * mu[i]).sum();
    (0..N).map(|i| mb[i] + mu[i] * vmb / (1.0 - vmu)).collect()
}

#[derive(Clone, Copy)]
enum Kind {
    Aitken,
    IqnIls,
}

fn make(kind: Kind) -> Box<dyn CouplingAccelerator> {
    match kind {
        Kind::Aitken => Box::new(AitkenAccelerator::new(AitkenConfig::default())),
        Kind::IqnIls => Box::new(IqnIlsAccelerator::new(IqnIlsConfig::default())),
    }
}

/// What one rank observed: its slice of each window's converged iterate and
/// the iteration count of each window.
#[derive(Debug, Default)]
struct Trace {
    x_per_step: Vec<Vec<f64>>,
    iters: Vec<usize>,
}

/// Run all time windows on the slice `[lo, lo + len)`. `red` is used for the
/// map, the convergence test, and (if `reduce_accel`) the accelerator.
fn run(
    kind: Kind,
    red: &dyn IdentityReduction,
    reduce_accel: bool,
    lo: usize,
    len: usize,
) -> Trace {
    let mut acc = make(kind);
    let mut x = vec![0.0; len];
    let mut xt = vec![0.0; len];
    let mut xn = vec![0.0; len];
    let mut trace = Trace::default();
    for step in 0..STEPS {
        let mut it = 0;
        loop {
            eval_h(red, lo, &x, step, &mut xt);
            if relative_residual_l2_reduced(red, &x, &xt) < TOL || it >= MAX_ITERS {
                break;
            }
            if reduce_accel {
                acc.accelerate_reduced(red, &x, &xt, &mut xn);
            } else {
                acc.accelerate(&x, &xt, &mut xn);
            }
            x.copy_from_slice(&xn);
            it += 1;
        }
        trace.iters.push(it);
        trace.x_per_step.push(x.clone());
        acc.advance_timestep();
    }
    trace
}

/// Slice sizes summing to `N`. The 4-rank layout gives rank 1 nothing.
fn layout(p: usize) -> Vec<usize> {
    match p {
        1 => vec![N],
        2 => vec![11, 13],
        3 => vec![5, 12, 7],
        4 => vec![7, 0, 9, 8],
        _ => unreachable!(),
    }
}

/// Run on `p` threaded ranks and stitch the global iterate back together.
fn run_partitioned(kind: Kind, p: usize, reduce_accel: bool) -> (Vec<Vec<f64>>, Vec<Vec<usize>>) {
    let sizes = layout(p);
    let comm = ThreadComm::new(p);
    let traces: Vec<Trace> = std::thread::scope(|s| {
        let mut lo = 0;
        let handles: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(rank, &len)| {
                let start = lo;
                lo += len;
                let comm = &comm;
                s.spawn(move || {
                    let r = ThreadRank { comm, rank };
                    run(kind, &r, reduce_accel, start, len)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let xs = (0..STEPS)
        .map(|s| traces.iter().flat_map(|t| t.x_per_step[s].iter().copied()).collect())
        .collect();
    let iters = traces.into_iter().map(|t| t.iters).collect();
    (xs, iters)
}

fn max_rel(a: &[f64], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
    a.iter().zip(b).fold(0.0_f64, |m, (&x, &y)| m.max((x - y).abs())) / scale
}

fn parity(kind: Kind) {
    let serial = run(kind, &SerialReduction, true, 0, N);
    for step in 0..STEPS {
        let err = max_rel(&serial.x_per_step[step], &exact(step));
        assert!(err < 1e-8, "serial vs closed form, step {step}: {err:e}");
        assert!(serial.iters[step] < MAX_ITERS, "serial did not converge at step {step}");
    }
    for p in 1..=4 {
        let (xs, iters) = run_partitioned(kind, p, true);
        for (rank, it) in iters.iter().enumerate() {
            assert_eq!(it, &serial.iters, "{p} ranks, rank {rank}: iteration counts differ");
        }
        for (step, (x, xs_serial)) in xs.iter().zip(&serial.x_per_step).enumerate() {
            let err = max_rel(x, xs_serial);
            assert!(err < 1e-12, "{p} ranks vs 1, step {step}: {err:e}");
        }
    }
}

#[test]
fn aitken_partitioned_matches_serial_at_1_to_4_ranks() {
    parity(Kind::Aitken);
}

#[test]
fn iqn_ils_partitioned_matches_serial_at_1_to_4_ranks() {
    parity(Kind::IqnIls);
}

/// The defect this hook fixes: each rank forming its own inner products steps
/// a different fixed-point iteration from the serial one.
#[test]
fn unreduced_accelerators_diverge_from_serial_on_two_ranks() {
    for kind in [Kind::Aitken, Kind::IqnIls] {
        let serial = run(kind, &SerialReduction, true, 0, N);
        let (xs, iters) = run_partitioned(kind, 2, false);
        // Iterates after the first window, before the shared convergence test
        // pulls both back to the same fixed point: compare iteration counts,
        // which are the trajectory's fingerprint.
        let same_iters = iters.iter().all(|it| it == &serial.iters);
        let err = max_rel(&xs[0], &serial.x_per_step[0]);
        assert!(
            !same_iters || err > 1e-12,
            "unreduced 2-rank run reproduced the serial trajectory — the control is not a control"
        );
    }
}

/// IQN-ILS's QR rank is a filter decision; it must be made identically on
/// every rank, iteration by iteration.
#[test]
fn iqn_ils_effective_rank_is_rank_independent() {
    let record = |red: &dyn IdentityReduction, lo: usize, len: usize| -> Vec<usize> {
        let mut acc = IqnIlsAccelerator::new(IqnIlsConfig::default());
        let mut x = vec![0.0; len];
        let mut xt = vec![0.0; len];
        let mut xn = vec![0.0; len];
        let mut ranks = Vec::new();
        for step in 0..STEPS {
            for _ in 0..30 {
                eval_h(red, lo, &x, step, &mut xt);
                if relative_residual_l2_reduced(red, &x, &xt) < TOL {
                    break;
                }
                acc.accelerate_reduced(red, &x, &xt, &mut xn);
                ranks.push(acc.last_effective_rank());
                x.copy_from_slice(&xn);
            }
            acc.advance_timestep();
        }
        ranks
    };
    let serial = record(&SerialReduction, 0, N);
    let sizes = layout(4);
    let comm = ThreadComm::new(4);
    let per_rank: Vec<Vec<usize>> = std::thread::scope(|s| {
        let mut lo = 0;
        let hs: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(rank, &len)| {
                let start = lo;
                lo += len;
                let comm = &comm;
                let record = &record;
                s.spawn(move || record(&ThreadRank { comm, rank }, start, len))
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (rank, r) in per_rank.iter().enumerate() {
        assert_eq!(r, &serial, "rank {rank}: IQN-ILS QR rank history differs from serial");
    }
}

/// The default `accelerate_reduced` must refuse a multi-rank reduction rather
/// than silently compute rank-local inner products.
#[test]
#[should_panic(expected = "no distributed implementation")]
fn default_hook_refuses_multi_rank() {
    struct Local;
    impl CouplingAccelerator for Local {
        fn accelerate(&mut self, _: &[f64], xt: &[f64], xn: &mut [f64]) {
            xn.copy_from_slice(xt);
        }
        fn advance_timestep(&mut self) {}
        fn reset(&mut self) {}
    }
    struct Two;
    impl IdentityReduction for Two {
        fn sum_f64(&self, l: f64) -> f64 {
            l
        }
        fn max_f64(&self, l: f64) -> f64 {
            l
        }
        fn any(&self, l: bool) -> bool {
            l
        }
        fn n_ranks(&self) -> usize {
            2
        }
    }
    let mut out = [0.0];
    Local.accelerate_reduced(&Two, &[0.0], &[1.0], &mut out);
}
