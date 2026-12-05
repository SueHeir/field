//! `bench_ghost_band_bc_order` — which out-of-domain ghost-band continuation
//! rule keeps a boundary condition second order on a strongly graded axis.
//!
//! See `README.md` for the problem statement, the pre-registered order bands and
//! the weaknesses. The short version:
//!
//! `field_core::UniformMesh` has no owner for a ghost cell outside the physical
//! domain on a non-periodic axis, so it continues the **end spacing linearly**.
//! `examples/bench_stretched_ghost_geometry` measured that two other rules —
//! continuing the grading geometrically, and mirroring the interior — disagree
//! with it by up to `5.122e-01` of the axis extent, and deliberately refused to
//! gate any of the three, because picking one is a choice and nobody had the
//! data. This bench is that data: a refinement ladder at four grading ratios,
//! with a Dirichlet and then a Neumann condition imposed *through* the band,
//! measuring the observed order of accuracy of each rule against the
//! uniform-mesh control.
//!
//! One process does one `(family, ratio, n)` case and prints every arm of it;
//! `sweep.py` runs the 40 cases concurrently on the Macs and does the fitting
//! and the gating.

#![warn(missing_docs)]

mod bvp;
mod geom;
mod mms;

use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use geom::{AxisGeom, Rule, RULES};
use std::time::Instant;

/// Ghost layers per side. Three, which is the width
/// `bench_stretched_ghost_geometry` quoted its `5.122e-01` disagreement at, and
/// wide enough that the second and third layers — where `linear` and `mirrored`
/// finally differ — exist to be measured even though the two-point operator in
/// this bench does not read them.
const NG: usize = 3;

/// Interior cells on the two *ungraded* axes. Eight, and the domain is the unit
/// cube, so `dx = dz = 2⁻³` exactly and `dx·dz = 2⁻⁶` exactly. That is not
/// cosmetic: it makes `cell_volume(c) / (dx·dz)` recover FIELD's own
/// `dy_arr[jr]` **bitwise** (the division is an exact power-of-two scaling), so
/// the ghost *widths* this bench compares against the mesh are the mesh's, not
/// a rounding of them. Eight is also `≥ NG`, which a ghost band needs.
const N_CROSS: usize = 8;

/// Base rung of the ladder. The grading `ratio` the case is labelled with is the
/// per-cell ratio **at this rung**; see [`q_for`].
const N_BASE: f64 = 10.0;

/// Mesh spread (`max h / min h`) past which a rung is withheld rather than
/// reported. At `1e8` the tridiagonal elimination still has eight decimal
/// digits of headroom in double precision; past it the fine-end rows and the
/// coarse-end rows no longer share a usable exponent range and what comes out
/// is round-off, not an order. Only the `fixed` family ever trips it.
const SPREAD_CAP: f64 = 1e8;

/// The per-cell grading ratio this `(family, ratio, n)` case is built with.
///
/// This is the single most consequential choice in the bench, so it is stated
/// in one function and argued in full in README.md.
///
/// - `map` — the **primary** family. The label `ratio` fixes a *total* stretch
///   `R = ratio^10`, and the per-cell ratio at `n` cells is `q = R^(1/n)`. Every
///   rung is then the same fixed smooth stretching map
///   `y(ξ) = (R^ξ − 1)/(R − 1)` sampled more finely: `max h / min h` is `R` at
///   every rung, and `q − 1 = ln(R)/n = O(h)`. That is the only setting in which
///   "order of accuracy" is a well-posed question, and it is still strongly
///   graded — `R = 20.1` at `ratio = 1.35`.
/// - `fixed` — the **literal** reading, kept and reported because the goal that
///   commissioned this bench named the ratios as per-cell ratios. Holding `q`
///   fixed while `n` grows does not refine a map: the coarsest cell stays
///   `(q−1)/q ≈ 0.26` of the axis at every rung, so the coarse end is never
///   resolved and no scheme can converge there. Its fitted exponents are
///   reported as **NOT-AN-ORDER** and gate nothing.
#[must_use]
fn q_for(family: &str, ratio: f64, n: usize) -> f64 {
    match family {
        "fixed" => ratio,
        _ => {
            if ratio == 1.0 {
                1.0
            } else {
                ratio.powf(N_BASE / n as f64)
            }
        }
    }
}

/// Short hostname, so any number in this bench can be traced to the box that
/// produced it.
fn host_label() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::fs::read_to_string("/proc/sys/kernel/hostname")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            std::process::Command::new("hostname")
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

/// Read the y-axis geometry out of a real `field_core::UniformMesh`, by raw
/// index, through the public trait surface only.
///
/// Returns `(centroids, widths)`, both of length `ny + 2·NG`. The widths come
/// from `cell_volume` divided by the exactly-representable `dx·dz`; see
/// [`N_CROSS`] for why that is bitwise and not merely close.
fn field_axis(mesh: &UniformMesh) -> (Vec<f64>, Vec<f64>) {
    let [_, nj, _] = mesh.dims();
    let [_, nj_t, _] = mesh.total_dims();
    assert_eq!(nj_t, nj + 2 * NG);
    let ir = NG;
    let kr = NG;
    let dxdz = (1.0 / N_CROSS as f64) * (1.0 / N_CROSS as f64);
    let mut c = Vec::with_capacity(nj_t);
    let mut d = Vec::with_capacity(nj_t);
    for jr in 0..nj_t {
        let cell = mesh.idx_raw(ir, jr, kr);
        c.push(mesh.cell_centroid(cell)[1]);
        d.push(mesh.cell_volume(cell) / dxdz);
    }
    (c, d)
}

/// `max |a − b|` elementwise.
fn max_dev(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!(
            "usage: {} <map|fixed> <ratio> <n> [--max-secs S]\n\
             \n\
             family  map   : total stretch R = ratio^10 held fixed, q = R^(1/n)\n\
             family  fixed : per-cell ratio q = ratio held fixed (NOT-AN-ORDER)",
            args[0]
        );
        std::process::exit(2);
    }
    let family = args[1].clone();
    assert!(family == "map" || family == "fixed", "family must be map or fixed");
    let ratio: f64 = args[2].parse().expect("ratio must be a float");
    let n: usize = args[3].parse().expect("n must be an integer");
    let mut max_secs = 600.0f64;
    let mut i = 4;
    while i < args.len() {
        if args[i] == "--max-secs" && i + 1 < args.len() {
            max_secs = args[i + 1].parse().expect("--max-secs wants a float");
            i += 2;
        } else {
            eprintln!("unrecognised argument {}", args[i]);
            std::process::exit(2);
        }
    }
    let t0 = Instant::now();

    let q = q_for(&family, ratio, n);
    let edges = UniformMeshConfig::geometric_edges(n, 0.0, 1.0, q);

    // The real mesh. Non-periodic on every axis, which is what makes the y
    // band an *out-of-domain* band with no owner — the case under test.
    let cfg = UniformMeshConfig {
        nx: N_CROSS,
        ny: n,
        nz: N_CROSS,
        ng: NG,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        // Added when `UniformMeshConfig` grew an x grading axis; this bench
        // grades **y** and that is the axis under test, so x stays uniform as
        // it already was.
        x_edges: None,
        y_edges: Some(edges.clone()),
        z_edges: None,
    };
    let mesh = UniformMesh::from_config_decomposed(&cfg, [1, 1, 1], [0, 0, 0]);
    let (fc, fd) = field_axis(&mesh);

    let g_lin = AxisGeom::from_rule(&edges, NG, Rule::Linear, q);
    let g_geo = AxisGeom::from_rule(&edges, NG, Rule::Geometric, q);
    let g_mir = AxisGeom::from_rule(&edges, NG, Rule::Mirrored, q);

    println!(
        "HOST host={} family={} ratio={} n={} ng={} q={:.17e} arch={}",
        host_label(),
        family,
        ratio,
        n,
        NG,
        q,
        std::env::consts::ARCH
    );
    println!(
        "MESH extent={:.17e} hmin={:.17e} hmax={:.17e} spread={:.17e} \
         grade_dq={:.17e} href={:.17e}",
        g_lin.extent(),
        (0..n).map(|j| g_lin.dd(j)).fold(f64::INFINITY, f64::min),
        (0..n).map(|j| g_lin.dd(j)).fold(0.0f64, f64::max),
        g_lin.spread(),
        g_lin.grade_dq(),
        1.0 / n as f64,
    );

    // ---- gate 1: the `linear` rule in this bench *is* FIELD's --------------
    //
    // Bitwise, both arrays, ghost band included. If this is not zero the bench
    // is measuring a model of FIELD's rule and every conclusion below is about
    // the model. `spacing()` is checked separately for the interior because it
    // is the accessor a BC fill actually calls (the `neu_alg` arm calls it).
    let spacing_dev = (0..n).fold(0.0f64, |m, j| {
        m.max((mesh.spacing(1, j) - g_lin.dd(j)).abs())
    });
    println!(
        "CHECK centroid_dev={:.17e} width_dev={:.17e} spacing_dev={:.17e} n_raw={}",
        max_dev(&fc, &g_lin.c),
        max_dev(&fd, &g_lin.d),
        spacing_dev,
        fc.len()
    );

    // ---- gate 2: the layer-1 identity --------------------------------------
    //
    // `mirrored` and `linear` are the same cell at the first ghost layer, on
    // both ends, for every q — the low-side mirror of cell 0 has width d_0,
    // which is what the linear continuation gives, and likewise at the high end.
    // It is an algebraic identity, and this is it measured. It is also the
    // reason this bench cannot separate those two rules: its operator is
    // two-point and never reads layer 2.
    println!(
        "IDENT mir_lin_l1_lo={:.17e} mir_lin_l1_hi={:.17e} \
         geo_lin_l1_lo={:.17e} geo_lin_l1_hi={:.17e}",
        (g_mir.ghost_lo_c(1) - g_lin.ghost_lo_c(1)).abs(),
        (g_mir.ghost_hi_c(1) - g_lin.ghost_hi_c(1)).abs(),
        (g_geo.ghost_lo_c(1) - g_lin.ghost_lo_c(1)).abs(),
        (g_geo.ghost_hi_c(1) - g_lin.ghost_hi_c(1)).abs(),
    );

    // ---- the geometric disagreement, per layer -----------------------------
    for (which, gg) in [("geometric", &g_geo), ("mirrored", &g_mir)] {
        for (k, dlo, dhi) in gg.layer_deltas(&g_lin) {
            println!(
                "GEOM rule={which} vs=linear layer={k} dlo={dlo:.17e} dhi={dhi:.17e}"
            );
        }
    }

    // ---- the withholding criterion -----------------------------------------
    if g_lin.spread() > SPREAD_CAP {
        println!(
            "WITHHELD reason=mesh_spread spread={:.17e} cap={:.17e} \
             note=tridiagonal_elimination_is_roundoff_at_this_spread",
            g_lin.spread(),
            SPREAD_CAP
        );
        return;
    }

    // ---- the arms ----------------------------------------------------------
    for (rule, rname) in RULES {
        let gg = match rule {
            Rule::Linear => &g_lin,
            Rule::Geometric => &g_geo,
            Rule::Mirrored => &g_mir,
        };
        for arm in &bvp::ARMS {
            if t0.elapsed().as_secs_f64() > max_secs {
                println!(
                    "WITHHELD reason=max_secs elapsed={:.3} cap={:.3} \
                     note=incomplete_arm_set",
                    t0.elapsed().as_secs_f64(),
                    max_secs
                );
                return;
            }
            let r = bvp::run_arm(gg, arm);
            for (si, sname) in bvp::SETS.iter().enumerate() {
                println!(
                    "ARM arm={} rule={} set={} tau_linf={:.17e} tau_l1={:.17e} \
                     tau_l2={:.17e} err_linf={:.17e} err_l1={:.17e} err_l2={:.17e}",
                    arm.name,
                    rname,
                    sname,
                    r.tau[si].linf,
                    r.tau[si].l1,
                    r.tau[si].l2,
                    r.err[si].linf,
                    r.err[si].l1,
                    r.err[si].l2,
                );
            }
            println!(
                "FLUX arm={} rule={} lo={:.17e} hi={:.17e}",
                arm.name, rname, r.flux_lo, r.flux_hi
            );
        }
    }
    println!("DONE elapsed={:.3}", t0.elapsed().as_secs_f64());
}
