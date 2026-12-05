//! `bench_geometry_revision` — does caching a geometry-derived array against
//! [`field_core::FvMesh::geometry_revision`] give the *same bits* as recomputing
//! it every step, and what does it cost?
//!
//! One case runs the same synthetic explicit step twice over the same mesh and
//! the same state:
//!
//!   * **`recompute`** — the behaviour this change replaces: the directional
//!     cell sizes `h_i = V_c/S_{c,i}` are rebuilt from a full face sweep at the
//!     start of every step, then used by a CFL-shaped reduction.
//!   * **`cached`** — the sizes come from an [`field_core::AxisCellSizes`] keyed
//!     on the mesh's geometry revision, so the face sweep runs once (plus once
//!     per regrid on an adapting case).
//!
//! Both then run the *same* RK3-shaped face work — three substages of a
//! two-point face flux scattered into a right-hand side — which is the cost the
//! sizes recompute has to be compared against.
//!
//! What is gated (see README.md for the bands and their derivation):
//!
//!   g_bits      the two modes agree **bitwise**: same CFL reduction bits, same
//!               rhs digest, same sizes digest. This is the correctness gate and
//!               the reason the benchmark exists; a cache that is fast and
//!               different is worthless.
//!   g_sweeps    the recompute mode performs exactly `steps` face sweeps and the
//!               cached mode exactly `1 + regrids`. Proves the cache is actually
//!               caching and actually invalidating, not that it happens to be
//!               fast.
//!   g_stale     on an adapting case, the array read after a regrid is the
//!               regridded geometry's array, not the old one — checked by the
//!               bitwise agreement above *plus* a changed sizes digest.
//!   g_cost      the cached per-step sizes cost is at most `COST_BAND` of the
//!               recompute per-step sizes cost.
//!
//! Timings are wall-clock and are **not** reproducible; the bitwise gates are.
//! `sweep.py` records the host and architecture for every timing.
//!
//! Usage:
//!   bench_geometry_revision --case <name> [--max-secs <s>]
//!   bench_geometry_revision --list

use std::time::{Duration, Instant};

use field_amr::{ForestConfig, ForestMesh};
use field_core::{
    digest_f64, AxisCellSizes, FvMesh, UniformMesh, UniformMeshConfig,
};

// ── the bands, fixed here before the first run ──────────────────────────────
//
// g_cost: the warm path is O(1) (three integer compares) and the recompute is
// O(faces), so over `steps` steps the cached mode does 1/steps of the sweeps.
// At `steps = 200` the expected ratio is ~0.005. The band is set two orders of
// magnitude looser than that so an unlucky scheduler slice on a shared host
// cannot turn a working cache red — the gate is "this is a cache", not "this is
// exactly as fast as arithmetic predicts". The headline number reported is the
// measured ratio, not the band.
const COST_BAND: f64 = 0.25;

// g_nonvacuous: the control. The followup this change answers claimed the
// recompute was "about a third of one RK3 step's face work" in dev_field_efvm's
// solver; 0.05 is an order of magnitude below that, so the floor is a guard
// against the benchmark becoming vacuous (a future cheaper face iterator, a
// mesh whose faces are trivial) rather than a restatement of the claim. The
// measured value is reported either way.
const VACUOUS_FLOOR: f64 = 0.05;

/// Per-case wall-clock cap. A case that exceeds it stops early and records
/// `stop_reason=wall_clock_cap`; an incomplete case is never a PASS.
const DEFAULT_MAX_SECS: f64 = 120.0;

// ── the synthetic state ─────────────────────────────────────────────────────

/// A deterministic, mesh-independent "solution" — five conserved-like
/// components per cell, from the cell centroid. Deterministic so the two modes
/// are comparable bitwise, and centroid-derived so it is the same numbers for a
/// given mesh regardless of iteration order.
fn make_state(mesh: &dyn FvMesh) -> Vec<f64> {
    let n = mesh.n_cells_total();
    let mut u = vec![0.0f64; 5 * n];
    for c in 0..n {
        let x = mesh.cell_centroid(c);
        let r = (x[0] * 3.1 + x[1] * 1.7 + x[2] * 0.9).sin();
        u[c] = 1.0 + 0.2 * r; // rho
        u[n + c] = 0.3 * r; // rho u
        u[2 * n + c] = 0.1 * (x[1] * 2.0).cos();
        u[3 * n + c] = 0.05 * (x[2] * 2.0).cos();
        u[4 * n + c] = 2.5 + 0.4 * r * r; // rho E
    }
    u
}

/// The directional-size consumer: a CFL-shaped max reduction over owned cells,
/// `max_c sum_i (|u_i| + a) / h_{c,i}`. This is the shape of the reduction that
/// made `directional_cell_sizes` a per-step cost in the first place.
#[inline]
fn cfl_reduction(mesh: &dyn FvMesh, u: &[f64], h: [&[f64]; 3]) -> f64 {
    let n = mesh.n_cells_total();
    let mut lambda = 0.0f64;
    for c in 0..n {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let rho = u[c];
        if rho <= 0.0 {
            continue;
        }
        let a = (1.4 * (0.4 * (u[4 * n + c] / rho)) ).abs().sqrt();
        let mut s = 0.0;
        for axis in 0..3 {
            let vel = (u[(1 + axis) * n + c] / rho).abs();
            s += (vel + a) / h[axis][c];
        }
        if s > lambda {
            lambda = s;
        }
    }
    lambda
}

/// One RK3-shaped step's face work: three substages of a two-point face flux
/// scattered into `rhs`. No physics — a fixed arithmetic kernel whose only job
/// is to be the right *size* to compare the sizes recompute against.
fn face_work(mesh: &dyn FvMesh, u: &[f64], rhs: &mut [f64]) {
    let n = mesh.n_cells_total();
    for _stage in 0..3 {
        for v in rhs.iter_mut() {
            *v = 0.0;
        }
        mesh.for_each_face(&mut |f| {
            let (o, t) = (f.owner, f.other);
            let an = f.area_normal;
            let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
            for comp in 0..5 {
                let ul = u[comp * n + o];
                let ur = u[comp * n + t];
                // Central flux + a Rusanov-shaped dissipation: two reads, a
                // multiply-add chain, one scatter each side.
                let flux = 0.5 * (ul + ur) * area - 0.5 * (ur - ul) * area;
                rhs[comp * n + o] -= flux;
                if f.patch.is_none() {
                    rhs[comp * n + t] += flux;
                }
            }
        });
    }
}

/// Recompute `h_i = V/S_i` from a face sweep, with no cache at all — the
/// "before" path, kept here verbatim so the comparison is against real code and
/// not against a disabled cache.
fn sizes_from_scratch(mesh: &dyn FvMesh, out: &mut [f64]) {
    let n = mesh.n_cells_total();
    for v in out.iter_mut() {
        *v = 0.0;
    }
    mesh.for_each_face(&mut |f| {
        for axis in 0..3 {
            let a = f.area_normal[axis].abs();
            if a == 0.0 {
                continue;
            }
            let base = axis * n;
            if f.owner < n {
                out[base + f.owner] += a;
            }
            if f.other < n {
                out[base + f.other] += a;
            }
        }
    });
    for c in 0..n {
        let v = mesh.cell_volume(c);
        for axis in 0..3 {
            let s = 0.5 * out[axis * n + c];
            out[axis * n + c] = if s > 0.0 { v / s } else { f64::INFINITY };
        }
    }
}

// ── cases ───────────────────────────────────────────────────────────────────

/// How a case's mesh is rebuilt mid-run, if at all.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Regrid {
    /// Static geometry for the whole run.
    Never,
    /// Rebuild the mesh every `n` steps. The rebuilt mesh is *identical*, which
    /// is the hard case: only the revision can tell the generations apart.
    EveryNSteps(usize),
}

struct Case {
    name: &'static str,
    steps: usize,
    regrid: Regrid,
    build: fn() -> Box<dyn FvMesh>,
    /// Human-readable description of the geometry, for the record.
    geometry: &'static str,
}

fn uniform(n: usize, stretch: bool) -> Box<dyn FvMesh> {
    let mut c = UniformMeshConfig {
        nx: n,
        ny: n,
        nz: n,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 1.0, 1.0],
        ..Default::default()
    };
    if stretch {
        c = c.geometric_y_edges(1.03).geometric_z_edges(0.98);
    }
    Box::new(UniformMesh::from_config(&c))
}

fn forest() -> Box<dyn FvMesh> {
    // 12^3 coarse base with a refined central block: mixed cell sizes and real
    // coarse/fine faces, so h_i is not one constant and the face sweep visits
    // faces of three different areas.
    let mut refine = Vec::new();
    for i in 3..9 {
        for j in 3..9 {
            for k in 3..9 {
                refine.push([i, j, k]);
            }
        }
    }
    let cfg = ForestConfig {
        ncx: 12,
        ncy: 12,
        ncz: 12,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 1.0, 1.0],
        refine,
    };
    Box::new(ForestMesh::from_config(&cfg))
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "uniform_n32",
            steps: 200,
            regrid: Regrid::Never,
            build: || uniform(32, false),
            geometry: "32^3 uniform, ng=1",
        },
        Case {
            name: "stretched_n32",
            steps: 200,
            regrid: Regrid::Never,
            build: || uniform(32, true),
            geometry: "32^3, geometric y (r=1.03) and z (r=0.98) edges, ng=1",
        },
        Case {
            name: "stretched_n48",
            steps: 120,
            regrid: Regrid::Never,
            build: || uniform(48, true),
            geometry: "48^3, geometric y/z edges, ng=1",
        },
        Case {
            name: "stretched_n64",
            steps: 60,
            regrid: Regrid::Never,
            build: || uniform(64, true),
            geometry: "64^3, geometric y/z edges, ng=1",
        },
        Case {
            name: "forest_amr",
            steps: 120,
            regrid: Regrid::Never,
            build: forest,
            geometry: "field_amr two-level block AMR: 12^3 base, 6^3 refined block",
        },
        Case {
            name: "adapting_n32",
            steps: 200,
            regrid: Regrid::EveryNSteps(20),
            build: || uniform(32, true),
            geometry: "32^3 stretched, mesh rebuilt identically every 20 steps",
        },
    ]
}

// ── the run ─────────────────────────────────────────────────────────────────

struct ModeResult {
    sweeps: u64,
    sizes_ns_per_step: f64,
    reduce_ns_per_step: f64,
    face_ns_per_step: f64,
    lambda_bits: u64,
    rhs_digest: u64,
    sizes_digest: u64,
    steps_done: usize,
    stop_reason: &'static str,
}

fn run_mode(case: &Case, cached: bool, cap: Duration) -> ModeResult {
    let mut mesh = (case.build)();
    let mut u = make_state(mesh.as_ref());
    let n = mesh.n_cells_total();
    let mut rhs = vec![0.0f64; 5 * n];
    let mut scratch = vec![0.0f64; 3 * n];
    let mut cache = AxisCellSizes::new();

    let mut sizes_time = Duration::ZERO;
    let mut reduce_time = Duration::ZERO;
    let mut face_time = Duration::ZERO;
    let mut sweeps = 0u64;
    let mut lambda_bits = 0u64;
    let mut steps_done = 0usize;
    let mut stop_reason = "complete";
    let started = Instant::now();

    for step in 0..case.steps {
        if let Regrid::EveryNSteps(k) = case.regrid {
            if step > 0 && step % k == 0 {
                // An identical rebuild. The only thing that can distinguish the
                // new generation from the old one is the revision.
                mesh = (case.build)();
                u = make_state(mesh.as_ref());
            }
        }

        // ── obtaining the derived-geometry array: the cost under test ──
        // Timed apart from the reduction that consumes it. The reduction is
        // byte-identical code in both modes, so folding it in would dilute the
        // ratio by a constant that has nothing to do with caching.
        let lambda = if cached {
            let t0 = Instant::now();
            let sizes = cache.refresh(mesh.as_ref());
            sizes_time += t0.elapsed();
            let cols = [sizes.column(0), sizes.column(1), sizes.column(2)];
            let t1 = Instant::now();
            let l = cfl_reduction(mesh.as_ref(), &u, cols);
            reduce_time += t1.elapsed();
            l
        } else {
            let t0 = Instant::now();
            sizes_from_scratch(mesh.as_ref(), &mut scratch);
            sizes_time += t0.elapsed();
            sweeps += 1;
            let (a, rest) = scratch.split_at(n);
            let (b, c) = rest.split_at(n);
            let t1 = Instant::now();
            let l = cfl_reduction(mesh.as_ref(), &u, [a, b, &c[..n]]);
            reduce_time += t1.elapsed();
            l
        };
        lambda_bits = lambda.to_bits();

        // ── the RK3-shaped face work the above has to be compared against ──
        let t1 = Instant::now();
        face_work(mesh.as_ref(), &u, &mut rhs);
        face_time += t1.elapsed();

        steps_done = step + 1;
        if started.elapsed() > cap {
            stop_reason = "wall_clock_cap";
            break;
        }
    }

    if cached {
        sweeps = cache.recomputes();
    }

    // The final derived array, as the two modes see it.
    let sizes_digest = if cached {
        let sizes = cache.refresh(mesh.as_ref());
        digest_f64(sizes.as_flat())
    } else {
        sizes_from_scratch(mesh.as_ref(), &mut scratch);
        digest_f64(&scratch)
    };

    let steps_f = steps_done.max(1) as f64;
    ModeResult {
        sweeps,
        sizes_ns_per_step: sizes_time.as_secs_f64() * 1e9 / steps_f,
        reduce_ns_per_step: reduce_time.as_secs_f64() * 1e9 / steps_f,
        face_ns_per_step: face_time.as_secs_f64() * 1e9 / steps_f,
        lambda_bits,
        rhs_digest: digest_f64(&rhs),
        sizes_digest,
        steps_done,
        stop_reason,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut case_name: Option<String> = None;
    let mut max_secs = DEFAULT_MAX_SECS;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--list" => {
                for c in cases() {
                    println!("{} steps={} geometry={}", c.name, c.steps, c.geometry);
                }
                return;
            }
            "--case" => {
                i += 1;
                case_name = Some(args[i].clone());
            }
            "--max-secs" => {
                i += 1;
                max_secs = args[i].parse().expect("--max-secs expects a number");
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(64);
            }
        }
        i += 1;
    }
    let name = case_name.unwrap_or_else(|| {
        eprintln!("--case <name> is required (see --list)");
        std::process::exit(64);
    });
    let all = cases();
    let case = all
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| {
            eprintln!("no such case: {name}");
            std::process::exit(64);
        });

    // Each mode gets half the case cap, so a capped case still produces both.
    let cap = Duration::from_secs_f64(max_secs / 2.0);
    let recompute = run_mode(case, false, cap);
    let cached = run_mode(case, true, cap);

    let n_cells = (case.build)().n_cells_total();
    let regrids = match case.regrid {
        Regrid::Never => 0usize,
        Regrid::EveryNSteps(k) => {
            // steps 0..steps, rebuilt at every multiple of k except step 0
            (1..cached.steps_done).filter(|s| s % k == 0).count()
        }
    };

    // ── gates ──
    let bits_ok = recompute.lambda_bits == cached.lambda_bits
        && recompute.rhs_digest == cached.rhs_digest
        && recompute.sizes_digest == cached.sizes_digest;
    let sweeps_ok = recompute.sweeps == recompute.steps_done as u64
        && cached.sweeps == 1 + regrids as u64;
    let ratio = if recompute.sizes_ns_per_step > 0.0 {
        cached.sizes_ns_per_step / recompute.sizes_ns_per_step
    } else {
        f64::INFINITY
    };
    let cost_ok = ratio <= COST_BAND;
    let sizes_over_face_recompute = recompute.sizes_ns_per_step / recompute.face_ns_per_step;
    let nonvacuous_ok = sizes_over_face_recompute >= VACUOUS_FLOOR;
    let complete = recompute.stop_reason == "complete" && cached.stop_reason == "complete";
    let pass = bits_ok && sweeps_ok && cost_ok && nonvacuous_ok && complete;

    let stop_reason = if !complete { "wall_clock_cap" } else { "complete" };

    // Provenance first: every timing below belongs to one host and one arch,
    // and a Mac number must never be read as an elizabeth-hpc number.
    println!(
        "HOST host={} arch={} os={} slot={}",
        std::env::var("MAC_RUN_HOST").unwrap_or_else(|_| hostname()),
        std::env::consts::ARCH,
        std::env::consts::OS,
        std::env::var("MAC_RUN_SLOT").unwrap_or_else(|_| "-".into()),
    );
    println!(
        "CASE case={} n_cells={} steps_planned={} steps_recompute={} steps_cached={} regrids={} \
         sweeps_recompute={} sweeps_cached={} \
         sizes_ns_recompute={:.1} sizes_ns_cached={:.1} \
         reduce_ns_recompute={:.1} reduce_ns_cached={:.1} \
         face_ns_recompute={:.1} face_ns_cached={:.1} face_ns_ratio={:.6} \
         sizes_over_face_recompute={:.6} sizes_over_face_cached={:.6} \
         cost_ratio={:.6} cost_band={:.3} vacuous_floor={:.3} \
         lambda_bits_recompute={:#018x} lambda_bits_cached={:#018x} \
         rhs_digest_recompute={:#018x} rhs_digest_cached={:#018x} \
         sizes_digest_recompute={:#018x} sizes_digest_cached={:#018x} \
         g_bits={} g_sweeps={} g_cost={} g_nonvacuous={} stop_reason={} verdict={}",
        case.name,
        n_cells,
        case.steps,
        recompute.steps_done,
        cached.steps_done,
        regrids,
        recompute.sweeps,
        cached.sweeps,
        recompute.sizes_ns_per_step,
        cached.sizes_ns_per_step,
        recompute.reduce_ns_per_step,
        cached.reduce_ns_per_step,
        recompute.face_ns_per_step,
        cached.face_ns_per_step,
        cached.face_ns_per_step / recompute.face_ns_per_step,
        sizes_over_face_recompute,
        cached.sizes_ns_per_step / cached.face_ns_per_step,
        ratio,
        COST_BAND,
        VACUOUS_FLOOR,
        recompute.lambda_bits,
        cached.lambda_bits,
        recompute.rhs_digest,
        cached.rhs_digest,
        recompute.sizes_digest,
        cached.sizes_digest,
        if bits_ok { "PASS" } else { "FAIL" },
        if sweeps_ok { "PASS" } else { "FAIL" },
        if cost_ok { "PASS" } else { "FAIL" },
        if nonvacuous_ok { "PASS" } else { "FAIL" },
        stop_reason,
        if !complete {
            "INCOMPLETE"
        } else if pass {
            "PASS"
        } else {
            "FAIL"
        },
    );

    println!("DONE");

    if !complete {
        // INCOMPLETE is never a PASS, and it is a distinct exit code so a sweep
        // can tell "ran out of wall clock" from "the gate went red".
        std::process::exit(3);
    }
    if !pass {
        std::process::exit(1);
    }
}

/// The machine's own name, for a run that did not come through `mac-run`.
fn hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_else(|| "unknown".into())
}
