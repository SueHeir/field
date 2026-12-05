//! `bench_multigrid_vcycle` — the observed asymptotic convergence factor of a
//! geometric-multigrid V-cycle built on FIELD's `MeshHierarchy`, gated against a
//! band taken from a primary text **before** anything was run, plus bitwise rank
//! invariance of the cycle at 1, 2 and 4 ranks.
//!
//! See `README.md` for the band, its citation, the PASS/FAIL table, and an honest
//! account of what this does not test. One process writes one JSON file per case
//! the moment that case finishes, so a killed sweep loses only the case in flight.
//!
//! Usage (one case per process group):
//!
//! ```text
//! mpirun -n 2 bench_multigrid_vcycle \
//!     --geometry stretched --nx 64 --levels 4 --schedule 2_1 \
//!     --smoother rbgs --out results/case.json --max-secs 120
//! ```

mod vcycle;

use std::fmt::Write as _;
use std::time::Instant;

use field_core::halo::{HaloPeriodicity, HaloTopology};
use field_core::{
    extent_offset, partition_digest, FvMesh, MeshHierarchy, StructuredMesh, UniformMesh,
    UniformMeshConfig,
};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};
use vcycle::{Prolongation, Smoother, VCycle, JACOBI_OMEGA, JACOBI_OMEGA_2D};

// ──────────────────────────── the band, stated up front ──────────────────────
//
// Primary source, read rather than recalled: **Briggs, Henson & McCormick, *A
// Multigrid Tutorial*, 2nd ed., SIAM 2000** (the corrected printing hosted for
// CU Boulder APPM 6640). Three places in it are load-bearing here.
//
// 1. **The problem.** Chapter 4, p. 64, equation **(4.8)**:
//
//        -u_xx - u_yy = 2[(1 - 6x^2)y^2(1 - y^2) + (1 - 6y^2)x^2(1 - x^2)]  in Omega,
//        u = 0 on dOmega,   Omega = {(x,y) : 0 < x < 1, 0 < y < 1},
//
//    "Knowing that the analytical solution to this problem is
//    u(x, y) = (x^2 - x^4)(y^4 - y^2), errors can be computed." Both are
//    transcribed verbatim into `mms_source` / `mms_exact` below.
//
// 2. **The table.** **Table 4.2, p. 67**: "Average convergence factors over five
//    V-cycles on model problem (4.8) for various combinations of relaxation,
//    restriction, and interpolation operators." Its columns are a *restriction*
//    operator (Injection | Full Weighting | Half-Injection) crossed with an
//    *interpolation* operator (Linear | Cubic); its rows are (nu1,nu2) crossed
//    with the relaxation scheme. Transcribed in full:
//
//                     Injection      Full Weighting   Half-Injection
//       (nu1,nu2)     Linear Cubic   Linear  Cubic    Linear Cubic
//       (1,0) Jacobi   --     --      0.49    0.49     0.55   0.62
//             GS       0.89   0.66    0.33    0.34     0.38   0.37
//             RBGS     --     --      0.21    0.23     0.45   0.42
//       (1,1) Jacobi   0.94   0.56    0.35    0.34     0.54   0.52
//             GS       0.16   0.16    0.14    0.14     0.45   0.43
//             RBGS     --     --      0.06    0.05     0.12   0.16
//       (2,1) Jacobi   0.46   0.31    0.24    0.24     0.46   0.45
//             GS       0.07   0.07    0.08    0.07     0.40   0.39
//             RBGS     --     --      0.04    0.03     0.03   0.07
//
//    "The dashes indicate divergent schemes" (same caption). The column used is
//    **Full Weighting + Linear**, the nearest pair to FIELD's:
//    `MeshHierarchy::restrict` is cell-centred full weighting (the volume-
//    weighted child mean). Table 4.2 has **no column** for a piecewise-constant
//    interpolation, which is exactly what `MeshHierarchy::prolong` is -- Briggs'
//    lowest-order interpolation is linear. That mismatch is recorded as a
//    prediction before the first run; it is not a licence to widen anything.
//
//    Note also what the Injection column shows: degrading *one* transfer to
//    piecewise-constant makes RBGS diverge at every schedule and Jacobi diverge
//    at (1,0). The text's own table is therefore the evidence that the quality of
//    the transfer pair, not the smoother, is what decides whether the band is
//    reachable -- which is the reason `--prolong bilinear` exists as a control.
//
// 3. **Why Table 4.2 is NOT an asymptotic factor, and what is.** Table 4.2's
//    entries are *averages over five V-cycles*, so they include the transient --
//    which, p. 65's Table 4.1 shows, is much faster than the rate. Table 4.1 is
//    the **same scheme** as the Table 4.2 entry 0.04 (V(2,1), red-black
//    Gauss-Seidel, full weighting, linear interpolation, model problem (4.8));
//    its residual-ratio column climbs 0.01, 0.03, 0.04, 0.05, 0.06, 0.06, 0.07,
//    ... and p. 66 reads:
//
//      "The residual norms also decrease rapidly for 12 to 14 V-cycles, with the
//       value in the corresponding ratio column reaching a nearly constant value,
//       until the last few cycles. This constant value is a good estimate of the
//       asymptotic convergence factor of the scheme (approximately 0.07) for this
//       problem."
//
//    So for the one scheme where the book gives both, the asymptotic factor is
//    0.07 and the five-cycle average is 0.04: the average is low by a factor of
//    **1.75**. Gating a measured *asymptotic* factor directly against Table 4.2
//    would therefore demand something stricter than the book's own asymptotic
//    number, on the book's own problem, with the book's own scheme. Two
//    quantities are measured and gated separately instead, and both are fixed
//    before the first production run:
//
//      * `rho_table` -- Briggs' quantity, reproduced as he states it: six
//        V-cycles on model problem (4.8) from a pseudo-random initial guess,
//        averaged over the last five. Gated against the Table 4.2 entry **with no
//        widening at all**.
//      * `rho_asym` -- the asymptotic factor, from a residual-history window that
//        has actually settled (`measure_factor`). Gated against
//        `ASYM_OVER_TABLE * entry`.
//
//    The uniform 1.75 is itself an assumption: the book measures it for one cell
//    (RBGS, V(2,1)) and nowhere else. The README states that as a weakness rather
//    than hiding it in a constant.
//
//    The random initial guess is not a guess about Briggs' setup either. Table
//    4.1's cycle-0 error norms are 5.45e-01, 5.61e-01, 5.72e-01 and 5.74e-01 for
//    n = 16, 32, 64, 128, converging to 1/sqrt(3) = 5.7735e-01, which is the rms
//    of a uniform draw on [-1, 1]. A zero initial guess would have put the
//    cycle-0 error norm at the norm of the exact solution, ~5e-03.
//
// Also from the text, and used directly:
//
//  * **omega = 2/3** for damped Jacobi. p. 21: requiring
//    `lambda_{n/2}(R_omega) = -lambda_n(R_omega)`, "Solving this equation for
//    omega leads to the optimal value omega = 2/3." pp. 21-22: with omega = 2/3,
//    "|lambda_k| < 1/3 for all n/2 <= k <= n - 1 ... This damping factor for the
//    oscillatory modes ... is called the smoothing factor of the scheme." So the
//    smoothing factor is 1/3 and the weight is 2/3, both from p. 21.
//
//    **But that derivation is one-dimensional, and the book has a second
//    number.** Chapter 2's model problem is 1-D. Briggs' Chapter 4 **Exercise
//    8(c), p. 70** redoes the same calculation in two dimensions: "Show that the
//    optimal smoothing factor is obtained with omega = 4/5 and that its value is
//    mu = |G(+-pi, +-pi)| = 0.6." Model problem (4.8) *is* two-dimensional. The
//    text never states which weight the Jacobi rows of Table 4.2 were run at --
//    the only omega named anywhere near that experiment is the 2/3 of the
//    one-dimensional illustration on p. 61.
//
//    This is the one input to the Jacobi band that the primary source leaves
//    under-determined, and it is **not** resolved by picking one. `--omega 2_3`
//    and `--omega 4_5` are both runnable, the sweep runs the Jacobi arms at both,
//    and the spread between them is reported as the band's provenance
//    uncertainty rather than hidden in a constant. Neither value is tuned: both
//    are transcribed, with the page.
//  * **The `GS` row is unusable here.** Lexicographic Gauss-Seidel under a
//    decomposition is not the serial operator, so it cannot satisfy this
//    benchmark's rank-invariance gate; see `vcycle.rs`. Only the Jacobi and RBGS
//    rows are bands anything here is measured against.

/// Ratio of the asymptotic convergence factor to Briggs' five-V-cycle average,
/// `0.07 / 0.04` -- both numbers from the text, for the same scheme on the same
/// problem: p. 66 for the asymptotic estimate, Table 4.2 p. 67 for the average.
const ASYM_OVER_TABLE: f64 = 0.07 / 0.04;

/// V-cycles in Briggs' Table 4.2 experiment: "we performed six V-cycles ... The
/// entries in the table give the average convergence factor for the last five
/// V-cycles of each experiment" (p. 66).
const TABLE_CYCLES: usize = 6;
/// How many of those the average is taken over (the last five).
const TABLE_AVG_CYCLES: usize = 5;

/// One pre-registered band: the Table 4.2 entry, and the asymptotic ceiling
/// derived from it.
#[derive(Clone, Copy)]
struct Band {
    /// Briggs Table 4.2 (p. 67), Full Weighting + Linear column.
    table: f64,
    /// `table * ASYM_OVER_TABLE`: the ceiling for a measured asymptotic factor.
    asym: f64,
}

/// Briggs/Henson/McCormick Table 4.2 (p. 67), Full Weighting + Linear column,
/// for the two smoothers this benchmark can gate.
fn briggs_band(smoother: Smoother, schedule: (usize, usize)) -> Option<Band> {
    let table = match (smoother, schedule) {
        (Smoother::DampedJacobi, (1, 1)) => 0.35,
        (Smoother::DampedJacobi, (2, 1)) => 0.24,
        (Smoother::RedBlackGaussSeidel, (1, 1)) => 0.06,
        (Smoother::RedBlackGaussSeidel, (2, 1)) => 0.04,
        _ => return None,
    };
    Some(Band {
        table,
        asym: table * ASYM_OVER_TABLE,
    })
}

/// Total stretch `h_max / h_min` of the stretched ladder's y axis. Fixed across
/// resolutions on purpose: a fixed *per-cell* ratio would make the n = 16, 32 and
/// 64 meshes three different geometries rather than one refined three ways, and
/// no convergence statement across them would mean anything.
const STRETCH_TOTAL: f64 = 4.0;

/// Cycles whose residual ratio is ignored when hunting for the asymptotic window:
/// the first cycle is a transient, not a rate.
const WINDOW_SKIP: usize = 1;
/// Shortest window accepted as asymptotic.
const WINDOW_MIN: usize = 5;
/// A window is asymptotic when its per-cycle ratios agree to this factor.
const WINDOW_SPREAD: f64 = 1.10;
/// A residual that has fallen below `res[0] * WINDOW_FLOOR` carries no usable
/// relative precision, so the ratio *into* it is round-off, not a rate. Briggs
/// marks the same effect on the error column of his Table 4.1 with a `*` ("the
/// algebraic approximation is already accurate to near machine precision") and
/// describes it on the residual column as "the sharp increase in the residual
/// norm ratio during the last two cycles".
///
/// `1e-16` is f64 epsilon, and it is a *floor*, deliberately not a safety margin
/// above one. The first version of this file used `1e-12`, and feeding it the
/// n = 64 residual column of Briggs' own Table 4.1 (p. 65) showed why that is
/// wrong: his asymptotic plateau lives between relative `1e-13` and `1e-17`, so a
/// `1e-12` floor discards the very cycles the book calls asymptotic and the
/// window search then finds nothing at all. The test
/// `briggs_table_4_1_reproduces_his_own_quoted_asymptotic_factor` is that case,
/// kept as a gate on the measurement itself.
const WINDOW_FLOOR: f64 = 1e-16;

struct Args {
    geometry: String,
    nx: usize,
    levels: usize,
    schedule: (usize, usize),
    smoother: Smoother,
    prolong: Prolongation,
    stretch: f64,
    max_cycles: usize,
    coarse_sweeps: usize,
    max_secs: f64,
    out: String,
    family: String,
    /// Damped-Jacobi weight. Briggs gives two defensible values and never says
    /// which Table 4.2 used, so it is a flag and the sweep measures both.
    omega: f64,
}

fn parse_args() -> Args {
    let mut a = Args {
        geometry: "uniform".into(),
        nx: 64,
        levels: 4,
        schedule: (1, 1),
        smoother: Smoother::RedBlackGaussSeidel,
        prolong: Prolongation::Injection,
        stretch: STRETCH_TOTAL,
        max_cycles: 40,
        coarse_sweeps: 200,
        max_secs: 300.0,
        out: "results/case.json".into(),
        family: "matrix".into(),
        omega: JACOBI_OMEGA,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let key = argv[i].as_str();
        let val = || -> String {
            argv.get(i + 1)
                .unwrap_or_else(|| panic!("{key} needs a value"))
                .clone()
        };
        match key {
            "--geometry" => a.geometry = val(),
            "--nx" => a.nx = val().parse().expect("--nx"),
            "--levels" => a.levels = val().parse().expect("--levels"),
            "--schedule" => {
                let v = val();
                let (p, q) = v.split_once('_').expect("--schedule looks like 1_1");
                a.schedule = (p.parse().expect("nu1"), q.parse().expect("nu2"));
            }
            "--smoother" => a.smoother = Smoother::parse(&val()).expect("--smoother"),
            "--prolong" => a.prolong = Prolongation::parse(&val()).expect("--prolong"),
            "--stretch" => a.stretch = val().parse().expect("--stretch"),
            "--max-cycles" => a.max_cycles = val().parse().expect("--max-cycles"),
            "--coarse-sweeps" => a.coarse_sweeps = val().parse().expect("--coarse-sweeps"),
            "--max-secs" => a.max_secs = val().parse().expect("--max-secs"),
            "--out" => a.out = val(),
            "--family" => a.family = val(),
            // `2_3` and `4_5` rather than a free float: the two values are the
            // text's, and a bare `--omega 0.71` would make the band's citation a
            // fiction. An unrecognised tag is a hard error for the same reason.
            "--omega" => {
                a.omega = match val().as_str() {
                    "2_3" => JACOBI_OMEGA,
                    "4_5" => JACOBI_OMEGA_2D,
                    other => panic!(
                        "--omega is 2_3 (Briggs p. 21, 1-D optimum) or 4_5 \
                         (his Exercise 8(c) p. 70, 2-D optimum), not {other}"
                    ),
                }
            }
            other => panic!("unknown flag {other}"),
        }
        i += 2;
    }
    a
}

/// `[1,1,1]`, `[2,1,1]`, `[2,2,1]` for 1, 2 and 4 ranks. Chosen rather than
/// factored so the three rank counts split the *same* axes in the same order, and
/// so the 4-rank case cuts the **stretched** y axis as well as x — which is where
/// a ghost-geometry bug on a stretched mesh would show up.
fn decomp_for(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        n => panic!("this benchmark runs at 1, 2 or 4 ranks, not {n}"),
    }
}

fn base_config(geometry: &str, n: usize, stretch: f64) -> UniformMeshConfig {
    let y_edges = match geometry {
        "uniform" => None,
        "stretched" => Some(UniformMeshConfig::geometric_edges(
            n,
            0.0,
            1.0,
            stretch.powf(1.0 / ((n - 1) as f64)),
        )),
        other => panic!("--geometry is uniform or stretched, not {other}"),
    };
    UniformMeshConfig {
        nx: n,
        ny: n,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0, 1.0, 1.0],
        x_edges: None,
        y_edges,
        z_edges: None,
    }
}

/// A deterministic, decomposition-independent pseudo-random value in `[-1, 1]`,
/// keyed on the **global** cell index (splitmix64). The initial guess must be a
/// function of the global index and nothing else, or the rank-invariance gate
/// would be comparing different problems.
fn noise(global_idx: usize) -> f64 {
    let mut z = (global_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z ^= z >> 30;
    z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // 53 mantissa bits -> [0,1) -> [-1,1), exactly reproducible.
    ((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Briggs model problem (4.8): source term and its analytic solution.
fn mms_source(x: f64, y: f64) -> f64 {
    2.0 * ((1.0 - 6.0 * x * x) * y * y * (1.0 - y * y)
        + (1.0 - 6.0 * y * y) * x * x * (1.0 - x * x))
}
fn mms_exact(x: f64, y: f64) -> f64 {
    (x * x - x * x * x * x) * (y * y * y * y - y * y)
}

/// The asymptotic window and the factor measured over it.
struct Factor {
    rho: f64,
    window_start_cycle: usize,
    window_end_cycle: usize,
    settled: bool,
    ratios: Vec<f64>,
}

/// Pick the window and take the geometric mean of the per-cycle residual ratios
/// over it. `res[i]` is the residual norm after `i` cycles (`res[0]` = initial).
///
/// Deterministic, and fixed before any production run. A ratio index `i` (the
/// step from cycle `i` to cycle `i+1`) is **eligible** when `i >= WINDOW_SKIP`
/// (the first cycle is a transient, not a rate), `res[i+1]` is still above the
/// [`WINDOW_FLOOR`] machine-precision floor, and the ratio is finite and
/// positive. Among contiguous runs of eligible indices, the window is the one
/// that **ends latest**, and among windows with that end the **longest**, subject
/// to having at least [`WINDOW_MIN`] ratios whose max/min is within
/// [`WINDOW_SPREAD`]. The reported factor is the geometric mean over it.
///
/// "Ends latest" because the asymptotic rate is what the scheme settles *to*;
/// "longest at that end" because a flat run is better estimated from more of it;
/// and the spread test is what makes the window asymptotic rather than the first
/// cycles, which Briggs' own Table 4.1 (p. 65) shows are much faster than the
/// rate.
///
/// The window must be allowed to **end before the data does**. The first version
/// of this function only ever considered windows running to the end of the
/// eligible run, so a single round-off-contaminated ratio in the tail made every
/// candidate fail the spread test and no window was ever found. That is not
/// hypothetical: it is what Briggs' own n = 64 column does, and the test
/// `briggs_table_4_1_reproduces_his_own_quoted_asymptotic_factor` is that column.
fn measure_factor(res: &[f64]) -> Factor {
    let r0 = res[0];
    let floor = r0 * WINDOW_FLOOR;
    let ratios: Vec<f64> = (0..res.len().saturating_sub(1))
        .map(|i| {
            if res[i] > 0.0 {
                res[i + 1] / res[i]
            } else {
                f64::NAN
            }
        })
        .collect();
    let eligible: Vec<usize> = (0..ratios.len())
        .filter(|&i| {
            i >= WINDOW_SKIP && res[i + 1] > floor && ratios[i].is_finite() && ratios[i] > 0.0
        })
        .collect();
    let geo = |w: &[usize]| -> f64 {
        let s: f64 = w.iter().map(|&i| ratios[i].ln()).sum();
        (s / w.len() as f64).exp()
    };
    // Eligible indices are contiguous in practice (a prefix condition plus a
    // decreasing-residual one), but do not rely on it: segment them.
    let mut segments: Vec<Vec<usize>> = Vec::new();
    for &i in &eligible {
        match segments.last_mut() {
            Some(seg) if *seg.last().unwrap() + 1 == i => seg.push(i),
            _ => segments.push(vec![i]),
        }
    }
    for seg in segments.iter().rev() {
        if seg.len() < WINDOW_MIN {
            continue;
        }
        // Latest end first; for a given end, the longest window (earliest start).
        for end in (WINDOW_MIN..=seg.len()).rev() {
            for start in 0..=(end - WINDOW_MIN) {
                let w = &seg[start..end];
                let (lo, hi) = w.iter().fold((f64::MAX, 0.0f64), |(lo, hi), &i| {
                    (lo.min(ratios[i]), hi.max(ratios[i]))
                });
                if lo > 0.0 && hi / lo <= WINDOW_SPREAD {
                    return Factor {
                        rho: geo(w),
                        window_start_cycle: w[0],
                        window_end_cycle: w[w.len() - 1] + 1,
                        settled: true,
                        ratios,
                    };
                }
            }
        }
    }
    // No settled window: report the last `WINDOW_MIN` eligible ratios and say so.
    let tail: Vec<usize> = eligible
        .iter()
        .rev()
        .take(WINDOW_MIN)
        .rev()
        .copied()
        .collect();
    if tail.is_empty() {
        return Factor {
            rho: f64::NAN,
            window_start_cycle: 0,
            window_end_cycle: 0,
            settled: false,
            ratios,
        };
    }
    let rho = geo(&tail);
    Factor {
        rho,
        window_start_cycle: tail[0],
        window_end_cycle: tail[tail.len() - 1] + 1,
        settled: false,
        ratios,
    }
}

fn main() {
    let args = parse_args();
    {
        let world = get_mpi_world();
        let comm = MpiCommBackend::new(world);
        run(&args, &comm);
    }
    finalize_mpi();
}

fn run(args: &Args, comm: &MpiCommBackend) {
    let size = comm.size();
    let rank = comm.rank();
    let decomp = decomp_for(size);
    let pos = field_core::uniform::rank_position(rank, decomp);
    let cfg = base_config(&args.geometry, args.nx, args.stretch);
    let global = [cfg.nx, cfg.ny, cfg.nz];
    let (_local, offset) = extent_offset(global, decomp, pos);

    // Build the ladder, and refuse collectively rather than aborting one rank.
    let built = MeshHierarchy::try_from_base_decomposed(
        &cfg,
        args.levels,
        decomp,
        pos,
        // Full26, not FaceOnly: the 7-point operator and both smoothers only ever
        // read a *face* ghost, but the multilinear control prolongation reads a
        // diagonal coarse neighbour, and an unfilled corner ghost there is a
        // silent, partition-dependent wrong answer rather than a crash. Widening
        // the plan does not change what the face-only consumers see.
        HaloTopology::Full26,
        HaloPeriodicity::NONE,
    );
    let n_bad = comm.all_reduce_sum_f64(f64::from(built.is_err())) as i32;
    if n_bad > 0 {
        if rank == 0 {
            eprintln!(
                "REFUSED: {n_bad}/{size} ranks cannot build a {}-level ladder on {global:?} \
                 over {decomp:?}",
                args.levels
            );
        }
        std::process::exit(2);
    }
    let hierarchy = built.unwrap();

    let t0 = Instant::now();
    let mut solver = VCycle::new(
        &hierarchy,
        global,
        offset,
        args.smoother,
        args.prolong,
        args.schedule,
        args.coarse_sweeps,
    );
    solver.jacobi_omega = args.omega;

    // ── phase 1: the asymptotic factor, measured on A u = 0 ──
    //
    // The homogeneous problem with a pseudo-random initial guess is the classic
    // way to measure a cycle's own amplification factor: there is no
    // discretisation-error floor for the residual to stall on (Briggs' Table 4.1
    // hits one at 1e-6 and marks the rest with a `*`), so the asymptotic window is
    // long and the rate is the operator's, not the right-hand side's.
    let fine = hierarchy.finest();
    {
        solver.rhs_mut().fill(0.0);
        let u = solver.solution_mut();
        u.fill(0.0);
        let dims = fine.dims();
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let g = [offset[0] + i, offset[1] + j, offset[2] + k];
                    u[fine.idx(i, j, k)] = noise(field_core::global_index(g, global));
                }
            }
        }
    }
    let gnorm = |s: &mut VCycle, comm: &MpiCommBackend| -> f64 {
        comm.all_reduce_sum_f64(s.residual_sq_local(comm)).sqrt()
    };
    let digest_of = |s: &VCycle, comm: &MpiCommBackend| -> (u64, f64) {
        let u = s.solution();
        match partition_digest(fine, offset, global, |c| u[c], comm) {
            Some(g) => (g.digest, g.sum),
            None => (0, 0.0),
        }
    };

    let mut res = vec![gnorm(&mut solver, comm)];
    let (d0, s0) = digest_of(&solver, comm);
    let mut digests = vec![d0];
    let mut sums = vec![s0];
    let mut timed_out = false;
    for _ in 0..args.max_cycles {
        solver.cycle(comm);
        res.push(gnorm(&mut solver, comm));
        let (d, s) = digest_of(&solver, comm);
        digests.push(d);
        sums.push(s);
        // The cap must be a collective decision or the ranks desynchronise.
        let over = comm.all_reduce_sum_f64(f64::from(t0.elapsed().as_secs_f64() > args.max_secs));
        if over > 0.0 {
            timed_out = true;
            break;
        }
    }
    let factor = measure_factor(&res);

    // ── phase 2: Briggs' own Table 4.2 experiment, run as he states it ──
    //
    // Model problem (4.8), pseudo-random initial guess, exactly TABLE_CYCLES = 6
    // V-cycles, and the convergence factor averaged over the last
    // TABLE_AVG_CYCLES = 5 of them. This is the one quantity in this benchmark
    // that is directly comparable to a number printed in the book, and it is
    // gated against that number with no widening.
    //
    // The same run is then continued to algebraic convergence so the discrete
    // solution can be compared against the analytic `mms_exact`. That second part
    // is not a rate claim -- it is the check that the operator, the boundary
    // condition and the cycle are solving the problem the band was measured on,
    // rather than converging quickly to the wrong thing.
    let mut mms_cycles = 0usize;
    let mms_err;
    let mms_res_rel;
    let table_res: Vec<f64>;
    let rho_table;
    let rho_table_arith;
    {
        let dims = fine.dims();
        {
            let f = solver.rhs_mut();
            for i in 0..dims[0] {
                for j in 0..dims[1] {
                    for k in 0..dims[2] {
                        let c = fine.idx(i, j, k);
                        let p = fine.cell_centroid(c);
                        f[c] = mms_source(p[0], p[1]);
                    }
                }
            }
        }
        // The same decomposition-independent random field phase 1 starts from,
        // which is what Briggs' cycle-0 error norms say he used (see the band
        // comment above).
        {
            let u = solver.solution_mut();
            u.fill(0.0);
            for i in 0..dims[0] {
                for j in 0..dims[1] {
                    for k in 0..dims[2] {
                        let g = [offset[0] + i, offset[1] + j, offset[2] + k];
                        u[fine.idx(i, j, k)] = noise(field_core::global_index(g, global));
                    }
                }
            }
        }
        let mut hist = vec![gnorm(&mut solver, comm)];
        // Briggs' six cycles. Run unconditionally (no residual-triggered exit),
        // because the quantity is defined over a fixed cycle count.
        for _ in 0..TABLE_CYCLES {
            solver.cycle(comm);
            hist.push(gnorm(&mut solver, comm));
            mms_cycles += 1;
            let over =
                comm.all_reduce_sum_f64(f64::from(t0.elapsed().as_secs_f64() > args.max_secs));
            if over > 0.0 {
                timed_out = true;
                break;
            }
        }
        table_res = hist.clone();
        // "the average convergence factor for the last five V-cycles": the
        // geometric mean of the last five per-cycle residual ratios, which is
        // (r_6/r_1)^(1/5). The arithmetic mean of the same five ratios is
        // recorded alongside it because the text does not say which mean it used
        // and the two differ in the third decimal; the gate uses the geometric
        // one, fixed here before any run.
        let (g, a) = table_average(&hist);
        rho_table = g;
        rho_table_arith = a;

        // Continue to algebraic convergence for the discretisation check.
        let r0 = *hist.first().unwrap();
        let mut r = *hist.last().unwrap();
        while mms_cycles < args.max_cycles && r > r0 * 1e-10 && !timed_out {
            solver.cycle(comm);
            r = gnorm(&mut solver, comm);
            mms_cycles += 1;
            let over =
                comm.all_reduce_sum_f64(f64::from(t0.elapsed().as_secs_f64() > args.max_secs));
            if over > 0.0 {
                timed_out = true;
                break;
            }
        }
        mms_res_rel = r / r0;
        let u = solver.solution();
        let mut acc = 0.0;
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let c = fine.idx(i, j, k);
                    let p = fine.cell_centroid(c);
                    let e = u[c] - mms_exact(p[0], p[1]);
                    acc += e * e;
                }
            }
        }
        let n_global = (global[0] * global[1] * global[2]) as f64;
        mms_err = (comm.all_reduce_sum_f64(acc) / n_global).sqrt();
    }

    if rank != 0 {
        return;
    }
    let band = briggs_band(args.smoother, args.schedule);
    // Two independent verdicts against two pre-registered numbers; the case
    // verdict is the conjunction, so a PASS means both held.
    let verdict_table = match band {
        Some(b) if rho_table.is_finite() && rho_table <= b.table => "PASS",
        Some(_) => "FAIL",
        None => "NO-BAND",
    };
    let verdict_asym = match band {
        Some(b) if factor.rho.is_finite() && factor.rho <= b.asym => "PASS",
        Some(_) => "FAIL",
        None => "NO-BAND",
    };
    let verdict = match (verdict_table, verdict_asym) {
        ("NO-BAND", _) => "NO-BAND",
        ("PASS", "PASS") => "PASS",
        _ => "FAIL",
    };
    let json = render_json(
        args,
        size,
        decomp,
        &hierarchy,
        fine,
        &res,
        &digests,
        &sums,
        &factor,
        band,
        Verdicts {
            overall: verdict,
            table: verdict_table,
            asym: verdict_asym,
        },
        timed_out,
        TableArm {
            residuals: &table_res,
            rho_geo: rho_table,
            rho_arith: rho_table_arith,
        },
        mms_cycles,
        mms_res_rel,
        mms_err,
        t0.elapsed().as_secs_f64(),
    );
    if let Some(dir) = std::path::Path::new(&args.out).parent() {
        std::fs::create_dir_all(dir).ok();
    }
    std::fs::write(&args.out, &json).unwrap_or_else(|e| panic!("write {}: {e}", args.out));
    println!(
        "{verdict} geometry={} nx={} levels={} schedule=V({},{}) smoother={} prolong={} \
         ranks={} rho_asym={:.4} [{verdict_asym} vs {}] rho_table={:.4} \
         [{verdict_table} vs {}] window=[{},{}] settled={} -> {}",
        args.geometry,
        args.nx,
        args.levels,
        args.schedule.0,
        args.schedule.1,
        args.smoother.tag(),
        args.prolong.tag(),
        size,
        factor.rho,
        band.map(|b| format!("{:.4}", b.asym))
            .unwrap_or_else(|| "none".into()),
        rho_table,
        band.map(|b| format!("{:.2}", b.table))
            .unwrap_or_else(|| "none".into()),
        factor.window_start_cycle,
        factor.window_end_cycle,
        factor.settled,
        args.out
    );
}

/// The two averages of the last [`TABLE_AVG_CYCLES`] per-cycle residual ratios in
/// `hist` (`hist[i]` = residual after `i` cycles): geometric first, arithmetic
/// second. Returns `(NaN, NaN)` if the history is too short -- which happens only
/// when the wall-clock cap cut the six cycles short, and the JSON records that.
fn table_average(hist: &[f64]) -> (f64, f64) {
    if hist.len() < TABLE_AVG_CYCLES + 1 {
        return (f64::NAN, f64::NAN);
    }
    let tail = &hist[hist.len() - (TABLE_AVG_CYCLES + 1)..];
    let ratios: Vec<f64> = (0..TABLE_AVG_CYCLES)
        .map(|i| tail[i + 1] / tail[i])
        .collect();
    let geo = (ratios.iter().map(|r| r.ln()).sum::<f64>() / TABLE_AVG_CYCLES as f64).exp();
    let arith = ratios.iter().sum::<f64>() / TABLE_AVG_CYCLES as f64;
    (geo, arith)
}

/// The three verdicts a case reports, so `render_json` takes one argument for
/// them rather than three positional `&str`s that are easy to transpose.
struct Verdicts {
    overall: &'static str,
    table: &'static str,
    asym: &'static str,
}

/// The Table-4.2-comparable arm's results.
struct TableArm<'a> {
    residuals: &'a [f64],
    rho_geo: f64,
    rho_arith: f64,
}

#[allow(clippy::too_many_arguments)]
fn render_json(
    args: &Args,
    size: i32,
    decomp: [i32; 3],
    h: &MeshHierarchy,
    fine: &UniformMesh,
    res: &[f64],
    digests: &[u64],
    sums: &[f64],
    factor: &Factor,
    band: Option<Band>,
    verdicts: Verdicts,
    timed_out: bool,
    table: TableArm<'_>,
    mms_cycles: usize,
    mms_res_rel: f64,
    mms_err: f64,
    wall_secs: f64,
) -> String {
    let arr_f = |v: &[f64]| -> String {
        let mut s = String::from("[");
        for (i, x) in v.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "{x:.17e}");
        }
        s.push(']');
        s
    };
    let arr_u = |v: &[u64]| -> String {
        let mut s = String::from("[");
        for (i, x) in v.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            let _ = write!(s, "{x}");
        }
        s.push(']');
        s
    };
    let dims: Vec<String> = (0..h.n_levels())
        .map(|l| {
            let d = h.level(l).dims();
            format!("[{}, {}, {}]", d[0], d[1], d[2])
        })
        .collect();
    let host = std::env::var("MAC_RUN_HOST").unwrap_or_else(|_| {
        std::fs::read_to_string("/proc/sys/kernel/hostname")
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".into())
    });
    let mut s = String::new();
    let _ = write!(
        s,
        r#"{{
  "schema": "bench_multigrid_vcycle/1",
  "family": "{family}",
  "geometry": "{geometry}",
  "stretch_total": {stretch},
  "nx": {nx},
  "ny": {nx},
  "nz": 1,
  "n_ghost": {ng},
  "levels": {levels},
  "level_local_dims": [{dims}],
  "schedule": "V({nu1},{nu2})",
  "nu1": {nu1},
  "nu2": {nu2},
  "smoother": "{smoother}",
  "prolongation": "{prolong}",
  "jacobi_omega": {omega:.17e},
  "coarse_sweeps": {coarse},
  "ranks": {size},
  "decomp": [{d0}, {d1}, {d2}],
  "host": "{host}",
  "arch": "{arch}",
  "wall_secs": {wall:.6},
  "timed_out": {timed_out},
  "residual_history": {res},
  "residual_ratios": {ratios},
  "iterate_digests": {digests},
  "iterate_sums": {sums},
  "rho_asym": {rho:.17e},
  "window_start_cycle": {ws},
  "window_end_cycle": {we},
  "window_settled": {settled},
  "table_cycles": {tcyc},
  "table_avg_cycles": {tavg},
  "table_residual_history": {tres},
  "rho_table": {rho_t:.17e},
  "rho_table_arithmetic_mean": {rho_ta:.17e},
  "band_source": "Briggs, Henson & McCormick, A Multigrid Tutorial, 2nd ed., SIAM 2000: Table 4.2 p. 67 (Full Weighting restriction + Linear interpolation column) on model problem (4.8) p. 64; asymptotic ceiling = 1.75x that entry, from the 0.07 asymptotic estimate on p. 66 against the 0.04 Table 4.2 entry for the same scheme",
  "band_rho_table_max": {band_t},
  "band_rho_asym_max": {band_a},
  "asym_over_table": {aot:.17e},
  "verdict": "{verdict}",
  "verdict_rho_table": "{v_table}",
  "verdict_rho_asym": "{v_asym}",
  "mms_cycles": {mms_cycles},
  "mms_final_residual_rel": {mms_res:.17e},
  "mms_discrete_l2_error": {mms_err:.17e}
}}
"#,
        family = args.family,
        geometry = args.geometry,
        stretch = if args.geometry == "stretched" {
            args.stretch
        } else {
            1.0
        },
        nx = args.nx,
        ng = fine.n_ghost(),
        levels = args.levels,
        dims = dims.join(", "),
        nu1 = args.schedule.0,
        nu2 = args.schedule.1,
        smoother = args.smoother.tag(),
        prolong = args.prolong.tag(),
        omega = if args.smoother == Smoother::DampedJacobi {
            args.omega
        } else {
            f64::NAN
        },
        coarse = args.coarse_sweeps,
        size = size,
        d0 = decomp[0],
        d1 = decomp[1],
        d2 = decomp[2],
        host = host,
        arch = std::env::consts::ARCH,
        wall = wall_secs,
        timed_out = timed_out,
        res = arr_f(res),
        ratios = arr_f(&factor.ratios),
        digests = arr_u(digests),
        sums = arr_f(sums),
        rho = factor.rho,
        ws = factor.window_start_cycle,
        we = factor.window_end_cycle,
        settled = factor.settled,
        tcyc = TABLE_CYCLES,
        tavg = TABLE_AVG_CYCLES,
        tres = arr_f(table.residuals),
        rho_t = table.rho_geo,
        rho_ta = table.rho_arith,
        band_t = band
            .map(|b| format!("{}", b.table))
            .unwrap_or_else(|| "null".into()),
        band_a = band
            .map(|b| format!("{:.17e}", b.asym))
            .unwrap_or_else(|| "null".into()),
        aot = ASYM_OVER_TABLE,
        verdict = verdicts.overall,
        v_table = verdicts.table,
        v_asym = verdicts.asym,
        mms_cycles = mms_cycles,
        mms_res = mms_res_rel,
        mms_err = mms_err,
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_window_is_the_last_settled_run_not_the_first_cycles() {
        // A history whose first ratios are much better than the rate it settles to
        // -- the shape Briggs' Table 4.1 shows. The window must land on the tail.
        let mut res = vec![1.0];
        for r in [0.01, 0.02, 0.04, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20] {
            let last = *res.last().unwrap();
            res.push(last * r);
        }
        let f = measure_factor(&res);
        assert!(f.settled, "should have found a settled window");
        assert!((f.rho - 0.20).abs() < 1e-12, "rho = {}", f.rho);
        // Ratio index 3 is the first 0.20; the window is the longest flat run
        // ending as late as possible, so it starts there and not at the 0.04.
        assert_eq!(
            f.window_start_cycle, 3,
            "window should start at the plateau"
        );
        assert_eq!(f.window_end_cycle, 9, "window should run to the last cycle");
    }

    #[test]
    fn a_history_that_never_settles_is_reported_as_unsettled() {
        let mut res = vec![1.0];
        for r in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] {
            let last = *res.last().unwrap();
            res.push(last * r);
        }
        let f = measure_factor(&res);
        assert!(
            !f.settled,
            "a monotonically degrading history is not asymptotic"
        );
        assert!(f.rho.is_finite());
    }

    #[test]
    fn machine_precision_ratios_are_excluded_from_the_window() {
        // Ten clean cycles at 0.3, then the residual hits round-off and the ratio
        // jumps to ~1. Including those would wreck the measured factor.
        let mut res = vec![1.0];
        for _ in 0..10 {
            let last = *res.last().unwrap();
            res.push(last * 0.3);
        }
        res.extend(std::iter::repeat_n(1.0e-16, 4));
        let f = measure_factor(&res);
        assert!(f.settled);
        assert!((f.rho - 0.3).abs() < 1e-9, "rho = {}", f.rho);
    }

    /// Both Jacobi weights are the text's, to the exact rational, and they are
    /// *different* -- which is the point: a reader who sees only one of them in
    /// the code would think the weight was pinned down when it is not.
    #[test]
    fn both_jacobi_weights_are_the_texts_own_rationals() {
        // p. 21: "the optimal value omega = 2/3" (1-D model problem).
        assert_eq!(JACOBI_OMEGA, 2.0 / 3.0);
        // Exercise 8(c), p. 70: "optimal smoothing factor is obtained with
        // omega = 4/5" (2-D, which is what model problem (4.8) is).
        assert_eq!(JACOBI_OMEGA_2D, 4.0 / 5.0);
        assert_ne!(
            JACOBI_OMEGA, JACOBI_OMEGA_2D,
            "if these ever coincide the sensitivity arm is measuring nothing"
        );
    }

    #[test]
    fn the_band_table_is_the_text_not_an_average() {
        // Guard against a well-meaning edit: these four numbers are transcribed
        // from Briggs/Henson/McCormick Table 4.2 (p. 67), Full Weighting + Linear
        // column, and must not drift.
        let t = |s, sch| briggs_band(s, sch).map(|b| b.table);
        assert_eq!(t(Smoother::DampedJacobi, (1, 1)), Some(0.35));
        assert_eq!(t(Smoother::DampedJacobi, (2, 1)), Some(0.24));
        assert_eq!(t(Smoother::RedBlackGaussSeidel, (1, 1)), Some(0.06));
        assert_eq!(t(Smoother::RedBlackGaussSeidel, (2, 1)), Some(0.04));
        assert_eq!(t(Smoother::DampedJacobi, (3, 3)), None);
    }

    #[test]
    fn the_asymptotic_ceiling_is_the_texts_own_ratio_of_its_own_two_numbers() {
        // The one cell where the book gives both: V(2,1) RBGS, full weighting,
        // linear interpolation. Table 4.2 (p. 67) says 0.04; p. 66 says the
        // asymptotic factor for that scheme is "approximately 0.07". The ceiling
        // must therefore land on 0.07 for that cell, not on something chosen to
        // make a run pass.
        let b = briggs_band(Smoother::RedBlackGaussSeidel, (2, 1)).unwrap();
        assert!(
            (b.asym - 0.07).abs() < 1e-12,
            "asym ceiling {} is not the text's 0.07",
            b.asym
        );
        // And it is a widening, not a narrowing, everywhere.
        for (s, sch) in [
            (Smoother::DampedJacobi, (1, 1)),
            (Smoother::DampedJacobi, (2, 1)),
            (Smoother::RedBlackGaussSeidel, (1, 1)),
            (Smoother::RedBlackGaussSeidel, (2, 1)),
        ] {
            let b = briggs_band(s, sch).unwrap();
            assert!(
                b.asym > b.table,
                "{:?} {:?}: {} !> {}",
                s,
                sch,
                b.asym,
                b.table
            );
        }
    }

    #[test]
    fn the_table_average_is_over_the_last_five_cycles_only() {
        // Six cycles: a fast first one and five at 0.3. Briggs averages the last
        // five, so the 0.001 transient must not enter the number.
        let mut hist = vec![1.0];
        for r in [0.001, 0.3, 0.3, 0.3, 0.3, 0.3] {
            let last = *hist.last().unwrap();
            hist.push(last * r);
        }
        let (geo, arith) = table_average(&hist);
        assert!((geo - 0.3).abs() < 1e-12, "geometric mean {geo}");
        assert!((arith - 0.3).abs() < 1e-12, "arithmetic mean {arith}");
        // The geometric mean is exactly (r_last / r_first)^(1/5) over the window.
        let n = hist.len();
        let want = (hist[n - 1] / hist[n - 6]).powf(0.2);
        assert!((geo - want).abs() < 1e-14);
        // A history cut short by the wall-clock cap is NaN rather than a number
        // computed over the wrong window.
        assert!(table_average(&[1.0, 0.5, 0.25]).0.is_nan());
    }

    #[test]
    fn briggs_table_4_1_reproduces_his_own_quoted_asymptotic_factor() {
        // Sanity-check the *measurement* against the book rather than the code:
        // feed `measure_factor` the n = 64 residual column of Table 4.1 (p. 65)
        // and it must land on the 0.07 that p. 66 calls the asymptotic factor --
        // not on the 0.04 of Table 4.2, and not on the 0.01 of the first cycle.
        let res = [
            1.06e+04, 7.56e+01, 2.07e+00, 8.30e-02, 4.10e-03, 2.29e-04, 1.39e-05, 8.92e-07,
            5.97e-08, 4.10e-09, 2.87e-10, 2.04e-11, 1.46e-12, 1.08e-13, 2.60e-14, 2.30e-14,
        ];
        let f = measure_factor(&res);
        assert!(f.settled, "Briggs' own history should settle");
        assert!(
            (f.rho - 0.07).abs() < 0.005,
            "measured {:.4} from Table 4.1's n=64 column; the text says ~0.07",
            f.rho
        );
    }

    #[test]
    fn the_stretched_ladder_keeps_its_total_stretch_across_resolutions() {
        for n in [16usize, 32, 64] {
            let cfg = base_config("stretched", n, STRETCH_TOTAL);
            let e = cfg.y_edges.as_ref().unwrap();
            let first = e[1] - e[0];
            let last = e[n] - e[n - 1];
            assert!(
                (last / first - STRETCH_TOTAL).abs() < 1e-12,
                "n = {n}: total stretch {} not {STRETCH_TOTAL}",
                last / first
            );
        }
    }
}
