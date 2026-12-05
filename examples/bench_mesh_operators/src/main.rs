//! `bench_mesh_operators` — **observed order of accuracy, by manufactured
//! solution**, of the two discrete operators every finite-volume scheme on
//! FIELD is built from, on FIELD's three mesh families.
//!
//! This is the follow-on rung named in `examples/bench_mesh_identities/README.md`
//! and it is deliberately the *other* half of the problem:
//!
//! > **MMS only. No metric identities.** Every exact geometric identity — closed
//! > cell closure, the divergence-theorem volume, stored-versus-analytic areas
//! > and centroids, pair antisymmetry, transform covariance — is gated in
//! > `bench_mesh_identities` and is **not** repeated here. What is here is the
//! > thing no identity can establish: that the operators built on those metrics
//! > are *consistent*, and at what order.
//!
//! The three operators are [`field_core::operators`] — this bench was where
//! they were written, and they moved into the substrate once they were measured
//! because they contain no physics (the caller supplies the flux as a closure);
//! each carries, as its doc comment, the stencil analysis that fixes this
//! bench's pre-registered order band. `src/mms.rs` keeps what *is* specific to
//! the measurement: the manufactured fields, their closed-form derivatives, and
//! the face sampling rule. One process runs one `(family, resolution)` case:
//!
//! ```text
//! bench_mesh_operators uniform 32
//! bench_mesh_operators graded  32 --max-secs 120
//! bench_mesh_operators forest  16
//! ```
//!
//! and prints `MESH`, `PRE` and one `OP` line per `(operator, variant, cell
//! set)`. `sweep.py` launches the whole ladder (one `mac-run` job per case,
//! several at once), fits the orders, gates them against the bands in
//! `README.md`, and regenerates `plots/mesh_operators.svg`.

#![warn(missing_docs)]

// `identities.rs` is **reused in place**, not copied: it already owns the one
// `for_each_face` walker this repo should have (`harvest`) and the analytic
// box type (`CellBox`) that the corrected-centroid variant needs. A `#[path]`
// module is how a second example consumes it without a third copy of the face
// walk and without editing `bench_mesh_identities/`'s own manifest (two agents
// land benchmarks in this repo at once; its `Cargo.toml` is not mine to touch).
// `dead_code` is allowed because this bench uses the harvest and the geometry
// and none of the identity checks — which is the scope split, stated in code.
#[allow(dead_code)]
#[path = "../../bench_mesh_identities/src/identities.rs"]
mod identities;

mod mms;

use field_amr::{ForestConfig, ForestMesh};
use field_core::mesh::AdaptiveMesh;
use field_core::operators::{face_divergence, face_divergence_pair, two_point_laplacian};
use field_core::verify::non_orthogonality;
use field_core::{Face, FvMesh, UniformMesh, UniformMeshConfig, Vec3};
use identities::{harvest, norm3, rel, CellBox, FaceRec, Report};
use mms::Sample;
use std::time::Instant;

/// The domain, the same `[0,1]³` for all three families so that the nominal `h`
/// of a rung means the same thing in every arm.
const LO: Vec3 = [0.0, 0.0, 0.0];
/// See [`LO`].
const HI: Vec3 = [1.0, 1.0, 1.0];

/// Ghost layers on the structured families. Two, matching
/// `bench_mesh_identities`, so the ghost geometry under test is the same one
/// that bench proved exact.
const NG: usize = 2;

/// Total expansion of the graded family along y: the last cell is `GRADE_Y`
/// times the first. Fixed, resolution-independent — see the discussion in
/// [`field_core::operators::two_point_laplacian`] on why the *sequence* and not just the mesh is
/// part of the claim.
const GRADE_Y: f64 = 3.0;
/// Total **contraction** along z, so the family grades in both directions and a
/// dimensionally wrong product would show up with opposite signs on the two
/// axes.
const GRADE_Z: f64 = 1.0 / 3.0;

/// The refined region of the forest family: coarse cells whose centre lies
/// inside this ball are split `2×2×2`.
///
/// A **geometrically fixed** region, not a fixed list of indices. That is what
/// makes a convergence ladder on an AMR mesh meaningful at all: the refinement
/// pattern has to converge to the same physical interface as `nc` grows, or the
/// error at the interface is being measured on a different problem at every
/// rung. The centre is off-centre and the radius is not a multiple of any coarse
/// width, so the interface cuts the base grid differently at every rung and no
/// rung can pass by a symmetry accident.
const BALL_C: Vec3 = [0.52, 0.48, 0.55];
/// Radius of [`BALL_C`]'s ball. `0.28` keeps the refined region clear of the
/// domain boundary at every `nc` in the ladder (`ForestConfig` keeps boundary
/// coarse cells unrefined, and a refined cell touching the boundary would mix a
/// boundary face into the jump statistics).
const BALL_R: f64 = 0.28;

// ---------------------------------------------------------------------------
// Error norms
// ---------------------------------------------------------------------------

/// Volume-weighted error norms over a selected set of owned cells.
///
/// All three are reported at every rung because the *three* answers are
/// different and each is pre-registered separately: an error concentrated on a
/// refinement interface occupies a volume fraction `O(h)`, so an `O(1)` defect
/// there reads order `0` in `L∞`, `1/2` in `L2` and `1` in `L1`. Reporting only
/// one of them would hide two thirds of the evidence, and reporting `L2` alone
/// is how a surface defect gets mistaken for half-order convergence of the
/// scheme.
#[derive(Clone, Copy, Default, Debug)]
struct Norms {
    /// `max |e_c|`.
    linf: f64,
    /// `sqrt( Σ V_c e_c² / Σ V_c )`.
    l2: f64,
    /// `Σ V_c |e_c| / Σ V_c`.
    l1: f64,
    /// Cells in the set.
    n: usize,
    /// Volume of the set.
    vol: f64,
}

/// Norms of `num − exact` over the owned cells `keep` selects.
// The explicit cell-index loop reads as the cell sweep it is and indexes `num`
// alongside three mesh accessors; see the file-level note in `src/mms.rs`.
#[allow(clippy::needless_range_loop)]
fn norms(
    mesh: &dyn FvMesh,
    num: &[f64],
    exact: &dyn Fn(Vec3) -> f64,
    keep: &dyn Fn(usize) -> bool,
) -> Norms {
    let mut o = Norms::default();
    let mut s2 = 0.0f64;
    let mut s1 = 0.0f64;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) || !keep(c) {
            continue;
        }
        let v = mesh.cell_volume(c);
        let e = (num[c] - exact(mesh.cell_centroid(c))).abs();
        o.n += 1;
        o.vol += v;
        s2 += v * e * e;
        s1 += v * e;
        if e > o.linf {
            o.linf = e;
        }
    }
    if o.vol > 0.0 {
        o.l2 = (s2 / o.vol).sqrt();
        o.l1 = s1 / o.vol;
    }
    o
}

/// One `OP` line.
fn print_op(family: &str, n: usize, op: &str, variant: &str, set: &str, m: Norms) {
    println!(
        "OP family={family} n={n} op={op} variant={variant} set={set} \
         linf={:.12e} l2={:.12e} l1={:.12e} cells={} volfrac={:.12e}",
        m.linf, m.l2, m.l1, m.n, m.vol
    );
}

// ---------------------------------------------------------------------------
// Mesh families
// ---------------------------------------------------------------------------

/// Cell edges of a geometrically graded axis: `n` cells spanning `lo..hi` whose
/// last cell is `total_ratio` times the first.
///
/// The per-cell ratio is `q = total_ratio^(1/(n-1))`, so **`q → 1` as `n` grows**
/// and the sequence of meshes is a single fixed smooth stretching map sampled
/// ever more finely. That is the whole design decision of this family; see
/// [`field_core::operators::two_point_laplacian`].
///
/// Closed form, not a running product, for the same reason
/// `bench_mesh_identities` uses one: a recurrence accumulates its own drift into
/// the edges and quietly widens every residual built on them.
fn graded_edges(n: usize, lo: f64, hi: f64, total_ratio: f64) -> (Vec<f64>, f64) {
    let q = if n >= 2 {
        total_ratio.powf(1.0 / (n as f64 - 1.0))
    } else {
        1.0
    };
    let mut partial = Vec::with_capacity(n + 1);
    let mut acc = 0.0f64;
    let mut qp = 1.0f64;
    partial.push(0.0);
    for _ in 0..n {
        acc += qp;
        partial.push(acc);
        qp *= q;
    }
    let total = partial[n];
    let mut e: Vec<f64> = (0..=n)
        .map(|j| lo + (hi - lo) * (partial[j] / total))
        .collect();
    e[0] = lo;
    e[n] = hi;
    (e, q)
}

/// A built mesh plus the harvested faces and the analytic boxes the
/// corrected-centroid variant needs.
struct Built {
    mesh: Box<dyn FvMesh>,
    faces: Vec<FaceRec>,
    /// `None` on the structured families, which have no refinement jump and so
    /// no face at which `Sample::Corrected` could differ from `Sample::Stored`.
    boxes: Vec<Option<CellBox>>,
    /// Refinement level per cell (`0` everywhere on the structured families).
    levels: Vec<u8>,
    /// Preconditions and geometry diagnostics for the `PRE` line.
    pre: Report,
    /// Largest and smallest owned cell extent along any axis.
    h_max: f64,
    /// See [`Built::h_max`].
    h_min: f64,
    /// `max |h_{j+1} − h_j| / h_j` over the graded axes; `0` when uniform.
    grade_dq: f64,
}

/// Uniform or graded `UniformMesh`, serial (one rank, one process).
fn build_structured(n: usize, graded: bool) -> Built {
    let (y_edges, qy) = if graded {
        let (e, q) = graded_edges(n, LO[1], HI[1], GRADE_Y);
        (Some(e), q)
    } else {
        (None, 1.0)
    };
    let (z_edges, qz) = if graded {
        let (e, q) = graded_edges(n, LO[2], HI[2], GRADE_Z);
        (Some(e), q)
    } else {
        (None, 1.0)
    };
    let cfg = UniformMeshConfig {
        nx: n,
        ny: n,
        nz: n,
        ng: NG,
        bounds_lo: LO,
        bounds_hi: HI,
        // Compile-only addition for field_core's new x grading axis (this bench
        // grades y/z); x grading is gated by field_core's own unit tests.
        x_edges: None,
        y_edges,
        z_edges,
    };
    let mesh = UniformMesh::from_config(&cfg);
    let faces = harvest(&mesh);
    let total = mesh.n_cells_total();
    Built {
        boxes: vec![None; total],
        levels: vec![0u8; total],
        pre: Report::new(),
        h_max: 0.0,
        h_min: 0.0,
        grade_dq: (qy - 1.0).abs().max((qz - 1.0).abs()),
        mesh: Box::new(mesh),
        faces,
    }
}

/// A 2:1 refined `ForestMesh` with `nc³` coarse base cells and the ball of
/// [`BALL_C`] refined.
///
/// The analytic [`CellBox`] of every cell — ghosts included — is rebuilt from the
/// **specification** through the quarter-cell integer lattice
/// `lo + k·(dc/4)`: a two-level 2:1 forest on a Cartesian base grid can only
/// place a leaf centre there, and the parity of `k` says which level the leaf is
/// (a coarse centre lands on `4c+2`, even; a fine centre on `4c+2s+1`, odd). So
/// the box — centre, size, level, ghost flag — follows from the integer alone,
/// with no reference to the mesh's own metrics.
///
/// The `PRE` line then reports how well the mesh agreed: the worst lattice
/// residual, level and ghost-flag disagreements, and the relative deviation of
/// `cell_volume` and `cell_centroid` from the analytic box. These are
/// **preconditions of this bench's construction**, not a re-run of
/// `bench_mesh_identities`' I3: `Sample::Corrected` is built out of these boxes,
/// so if any of them disagreed, the corrected arm would be measuring a different
/// mesh from the stored arm and the controlled comparison would be void.
fn build_forest(nc: usize) -> Built {
    let dc = [
        (HI[0] - LO[0]) / nc as f64,
        (HI[1] - LO[1]) / nc as f64,
        (HI[2] - LO[2]) / nc as f64,
    ];
    let mut refine: Vec<[usize; 3]> = Vec::new();
    for i in 1..nc - 1 {
        for j in 1..nc - 1 {
            for k in 1..nc - 1 {
                let c = [
                    LO[0] + (i as f64 + 0.5) * dc[0],
                    LO[1] + (j as f64 + 0.5) * dc[1],
                    LO[2] + (k as f64 + 0.5) * dc[2],
                ];
                let r2: f64 = (0..3).map(|d| (c[d] - BALL_C[d]).powi(2)).sum();
                if r2 < BALL_R * BALL_R {
                    refine.push([i, j, k]);
                }
            }
        }
    }
    let n_refined = refine.len();
    let mesh = ForestMesh::from_config(&ForestConfig {
        ncx: nc,
        ncy: nc,
        ncz: nc,
        bounds_lo: LO,
        bounds_hi: HI,
        refine,
    });

    // Analytic boxes through the quarter-cell lattice.
    let q = [dc[0] / 4.0, dc[1] / 4.0, dc[2] / 4.0];
    let ncl = nc as i64;
    let total = mesh.n_cells_total();
    let mut boxes: Vec<Option<CellBox>> = vec![None; total];
    let mut levels = vec![0u8; total];
    let mut lattice = 0.0f64;
    let mut parity_bad = 0usize;
    let mut level_bad = 0usize;
    let mut ghost_bad = 0usize;
    let mut vol_rel = 0.0f64;
    let mut cent_rel = 0.0f64;
    let diag = norm3([HI[0] - LO[0], HI[1] - LO[1], HI[2] - LO[2]]);
    for c in 0..total {
        let cc = mesh.cell_centroid(c);
        let mut key = [0i64; 3];
        let mut res = 0.0f64;
        for d in 0..3 {
            let f = (cc[d] - LO[d]) / q[d];
            key[d] = f.round() as i64;
            res = res.max((f - f.round()).abs());
        }
        lattice = lattice.max(res);
        let odd: Vec<bool> = (0..3).map(|d| key[d].rem_euclid(2) == 1).collect();
        if odd[0] != odd[1] || odd[1] != odd[2] {
            parity_bad += 1;
            continue;
        }
        let level: u8 = u8::from(odd[0]);
        let size = if level == 0 {
            dc
        } else {
            [dc[0] / 2.0, dc[1] / 2.0, dc[2] / 2.0]
        };
        let center = [
            LO[0] + key[0] as f64 * q[0],
            LO[1] + key[1] as f64 * q[1],
            LO[2] + key[2] as f64 * q[2],
        ];
        let ci = [
            key[0].div_euclid(4),
            key[1].div_euclid(4),
            key[2].div_euclid(4),
        ];
        let ghost = (0..3).any(|d| ci[d] < 0 || ci[d] >= ncl);
        let b = CellBox { center, size, level, ghost };
        if mesh.cell_level(c) != level {
            level_bad += 1;
        }
        if mesh.is_local_cell(c) == ghost {
            ghost_bad += 1;
        }
        vol_rel = vol_rel.max(rel(mesh.cell_volume(c) - b.volume(), b.volume()));
        cent_rel = cent_rel.max(rel(
            norm3([
                cc[0] - center[0],
                cc[1] - center[1],
                cc[2] - center[2],
            ]),
            diag,
        ));
        boxes[c] = Some(b);
        levels[c] = level;
    }

    let faces = harvest(&mesh);
    let mut pre = Report::new();
    pre.count("coarse_refined", n_refined);
    pre.max("lattice_res", lattice);
    pre.count("parity_bad", parity_bad);
    pre.count("level_bad", level_bad);
    pre.count("ghostflag_bad", ghost_bad);
    pre.max("vol_rel", vol_rel);
    pre.max("cellcent_rel", cent_rel);

    Built {
        mesh: Box::new(mesh),
        faces,
        boxes,
        levels,
        pre,
        h_max: 0.0,
        h_min: 0.0,
        grade_dq: 0.0,
    }
}

// ---------------------------------------------------------------------------
// Per-cell classification and the geometry diagnostics
// ---------------------------------------------------------------------------

/// Faces per cell, jump-adjacency per cell, and the non-orthogonality extremes.
///
/// A face is a **jump** face when the two cells it joins sit at different
/// refinement levels; a cell is jump-adjacent when at least one of its faces is.
/// `flat` is the complement among owned cells. Splitting the ladder by this flag
/// is what turns "the AMR arm loses order" into "the AMR arm loses order
/// *exactly at the interface and nowhere else*", which is a different and much
/// stronger statement — and it is measured at every rung rather than argued.
struct Classes {
    /// Cell touches at least one refinement-jump face.
    jump: Vec<bool>,
    /// Cell touches at least one **physical-boundary** face. Where the ghost
    /// geometry, rather than the interior stencil, sets the truncation error.
    bdry: Vec<bool>,
    /// Faces touching the cell.
    nface: Vec<u32>,
    /// Worst non-orthogonality on a same-level and on a jump face.
    no_flat: f64,
    /// See [`Classes::no_flat`].
    no_jump: f64,
    /// Jump faces in the whole mesh.
    jump_faces: usize,
}

fn classify(b: &Built) -> Classes {
    let n = b.mesh.n_cells_total();
    let mut c = Classes {
        jump: vec![false; n],
        bdry: vec![false; n],
        nface: vec![0u32; n],
        no_flat: 0.0,
        no_jump: 0.0,
        jump_faces: 0,
    };
    for f in &b.faces {
        c.nface[f.owner] += 1;
        c.nface[f.other] += 1;
        if f.patch.is_some() {
            c.bdry[f.owner] = true;
            c.bdry[f.other] = true;
        }
        let isjump = b.levels[f.owner] != b.levels[f.other];
        // `FaceRec` is `identities.rs`' harvested record; `non_orthogonality`
        // takes the substrate's own `Face`. Rebuilding one from the record copies
        // five stored fields and does no arithmetic, so the diagnostic sees
        // bit-identical inputs to the ones the harvest saw.
        let no = non_orthogonality(
            b.mesh.as_ref(),
            &Face {
                owner: f.owner,
                other: f.other,
                area_normal: f.area_normal,
                centroid: f.centroid,
                patch: f.patch,
            },
        );
        if isjump {
            c.jump_faces += 1;
            c.jump[f.owner] = true;
            c.jump[f.other] = true;
            c.no_jump = c.no_jump.max(no);
        } else {
            c.no_flat = c.no_flat.max(no);
        }
    }
    c
}

/// A named cell set: the label it is reported under and the owned-cell predicate.
type CellSet<'a> = (&'static str, Box<dyn Fn(usize) -> bool + 'a>);

/// The cell sets each norm is reported over, besides `all`.
///
/// `all` is the only **pre-registered** set on the structured families and
/// `all`/`flat`/`jump` the only pre-registered ones on the forest (README.md's
/// band table). The rest are **post-hoc diagnostics**, added after the first
/// production run to localise three arms that missed their band, and they are
/// labelled as such wherever they are reported. They add no gate and they do
/// not touch one: adding a *measurement* after seeing data is how a failure gets
/// explained, and the thing that must not move — the band — did not.
///
/// - `bdry` / `interior` — owned cells that do and do not touch a
///   physical-boundary face. `UniformMesh`'s ghost layer repeats the outermost
///   interior cell's width outward, which on a *graded* mesh is not the
///   stretching map's own continuation, so the boundary cell layer has a
///   different stencil from the interior.
/// - `jumpcoarse` / `jumpfine` — jump-adjacent cells at level 0 and level 1.
///   The two sides of a 2:1 interface see different quadrature, so an arm that
///   misses its band on `jump` is localised to one side or the other.
fn cell_sets<'a>(
    is_forest: bool,
    jump: &'a [bool],
    bdry: &'a [bool],
    levels: &'a [u8],
) -> Vec<CellSet<'a>> {
    let mut v: Vec<CellSet<'a>> = vec![
        ("bdry", Box::new(move |c: usize| bdry[c])),
        ("interior", Box::new(move |c: usize| !bdry[c])),
    ];
    if is_forest {
        v.push(("flat", Box::new(move |c: usize| !jump[c])));
        v.push(("jump", Box::new(move |c: usize| jump[c])));
        v.push(("jumpcoarse", Box::new(move |c: usize| jump[c] && levels[c] == 0)));
        v.push(("jumpfine", Box::new(move |c: usize| jump[c] && levels[c] == 1)));
    }
    v
}

// ---------------------------------------------------------------------------
// One case
// ---------------------------------------------------------------------------

/// Run every arm of one `(family, n)` case. Returns `false` if the wall-clock
/// cap was hit before the arms were complete.
fn run_case(family: &str, n: usize, max_secs: f64) -> bool {
    let t0 = Instant::now();
    let mut b = match family {
        "uniform" => build_structured(n, false),
        "graded" => build_structured(n, true),
        "forest" => build_forest(n),
        _ => {
            eprintln!("unknown family {family:?}; expected uniform, graded or forest");
            std::process::exit(64);
        }
    };
    let mesh: &dyn FvMesh = b.mesh.as_ref();
    let ntot = mesh.n_cells_total();

    // Owned-cell extent extremes, from the stored volumes and the known cell
    // shape (a box): the per-axis widths are not on the `FvMesh` trait, so the
    // reported `h_max`/`h_min` are cube roots of the owned cell volumes. That is
    // the right scale for a norm anyway and it is family-independent.
    let mut hmax = 0.0f64;
    let mut hmin = f64::INFINITY;
    let mut vol = 0.0f64;
    let mut owned = 0usize;
    for c in 0..ntot {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let v = mesh.cell_volume(c);
        let h = v.cbrt();
        hmax = hmax.max(h);
        hmin = hmin.min(h);
        vol += v;
        owned += 1;
    }
    b.h_max = hmax;
    b.h_min = hmin;

    let cls = classify(&b);
    let (jump, bdry) = (&cls.jump, &cls.bdry);
    let (no_flat, no_jump, jump_faces) = (cls.no_flat, cls.no_jump, cls.jump_faces);
    let n_nofaces = (0..ntot)
        .filter(|&c| mesh.is_local_cell(c) && cls.nface[c] == 0)
        .count();
    let n_jump_cells = (0..ntot)
        .filter(|&c| mesh.is_local_cell(c) && jump[c])
        .count();
    let n_bdry_cells = (0..ntot)
        .filter(|&c| mesh.is_local_cell(c) && bdry[c])
        .count();
    let levels = &b.levels;

    println!(
        "MESH family={family} n={n} cells_owned={owned} cells_total={ntot} faces={} \
         h_nom={:.12e} h_eff={:.12e} h_max={:.12e} h_min={:.12e} grade_dq={:.12e} \
         vol={:.12e} build_secs={:.3}",
        b.faces.len(),
        1.0 / n as f64,
        (vol / owned as f64).cbrt(),
        b.h_max,
        b.h_min,
        b.grade_dq,
        vol,
        t0.elapsed().as_secs_f64(),
    );

    let mut pre = b.pre.clone();
    pre.count("cells_nofaces", n_nofaces);
    pre.count("jump_faces", jump_faces);
    pre.count("jump_cells", n_jump_cells);
    pre.count("bdry_cells", n_bdry_cells);
    pre.max("nonorth_flat", no_flat);
    pre.max("nonorth_jump", no_jump);

    if t0.elapsed().as_secs_f64() > max_secs {
        println!("{}", pre.line("PRE", &format!("family={family} n={n}")));
        println!("WITHHELD family={family} n={n} stage=mesh elapsed={:.1}", t0.elapsed().as_secs_f64());
        return false;
    }

    // ---- divergence arm -------------------------------------------------
    let is_forest = family == "forest";
    let variants: &[(&str, Sample)] = if is_forest {
        &[("stored", Sample::Stored), ("corrected", Sample::Corrected)]
    } else {
        &[("stored", Sample::Stored)]
    };
    // On the forest both variants come out of a single face pass, which is what
    // makes `div_flat_delta` a bit-exact zero independent of codegen; see
    // `field_core::operators::face_divergence_pair`. The structured families
    // have no jump face and
    // so only one variant to compute.
    let (div_stored, div_corrected) = if is_forest {
        face_divergence_pair(mesh, |f| mms::face_flux_pair(f, &b.boxes, levels))
    } else {
        (
            face_divergence(mesh, |f| mms::face_flux(f, Sample::Stored, &b.boxes)),
            Vec::new(),
        )
    };
    for (label, d) in variants
        .iter()
        .map(|(l, s)| (*l, if *s == Sample::Stored { &div_stored } else { &div_corrected }))
    {
        print_op(family, n, "div", label, "all",
                 norms(mesh, d, &mms::div_flux, &|_| true));
        for (set, keep) in cell_sets(is_forest, jump, bdry, levels) {
            print_op(family, n, "div", label, set,
                     norms(mesh, d, &mms::div_flux, keep.as_ref()));
        }
    }

    // The null test of the corrected variant: on a face with no refinement jump
    // the two sampling rules are the same point, so the two divergence fields
    // must agree **exactly** on every cell with no jump face. If they did not,
    // the corrected arm would be changing something besides the jump sampling
    // and the controlled comparison would be worthless.
    if is_forest {
        let mut worst = 0.0f64;
        let mut worst_c = usize::MAX;
        for c in 0..ntot {
            if mesh.is_local_cell(c) && !jump[c] {
                let d = (div_stored[c] - div_corrected[c]).abs();
                if d > worst {
                    worst = d;
                    worst_c = c;
                }
            }
        }
        pre.max("div_flat_delta", worst);
        // Localise it rather than only reporting it: name the cell, its level,
        // how many faces it has, and the level pair of each of them. A nonzero
        // value here means a cell this bench calls "flat" is fed by a face the
        // two variants sample differently, and the only readable evidence for
        // *why* is the face list. Unconditional, not behind a debug flag: this
        // is a precondition the gate fails on, and a gate that fails without
        // saying where is a gate someone has to re-run to use.
        if worst > 0.0 {
            println!(
                "DBGFLAT family={family} n={n} cell={worst_c} level={} nface={} \
                 delta={worst:.6e} vol={:.6e}",
                b.levels[worst_c],
                cls.nface[worst_c],
                mesh.cell_volume(worst_c)
            );
            for f in &b.faces {
                if f.owner == worst_c || f.other == worst_c {
                    println!(
                        "DBGFACE owner={} other={} lo={} lt={} axis={} hi={} \
                         area={:.6e} cx={:.17e} cy={:.17e} cz={:.17e}",
                        f.owner, f.other, b.levels[f.owner], b.levels[f.other],
                        f.axis, f.hi, f.area, f.centroid[0], f.centroid[1], f.centroid[2]
                    );
                }
            }
        }
    }

    if t0.elapsed().as_secs_f64() > max_secs {
        println!("{}", pre.line("PRE", &format!("family={family} n={n}")));
        println!("WITHHELD family={family} n={n} stage=div elapsed={:.1}", t0.elapsed().as_secs_f64());
        return false;
    }

    // ---- Laplacian arm --------------------------------------------------
    let uc: Vec<f64> = (0..ntot).map(|c| mms::u(mesh.cell_centroid(c))).collect();
    let l = two_point_laplacian(mesh, &uc);
    print_op(family, n, "lap", "stored", "all", norms(mesh, &l, &mms::lap_u, &|_| true));
    for (set, keep) in cell_sets(is_forest, jump, bdry, levels) {
        print_op(family, n, "lap", "stored", set,
                 norms(mesh, &l, &mms::lap_u, keep.as_ref()));
    }

    println!("{}", pre.line("PRE", &format!("family={family} n={n}")));
    println!(
        "DONE family={family} n={n} secs={:.3}",
        t0.elapsed().as_secs_f64()
    );
    true
}

/// `MAC_RUN_HOST`, else `HOSTNAME`, else the kernel's own name.
///
/// Every number this bench reports has to say which host produced it: an f64
/// result can differ in the last bits between aarch64/macOS and x86-64/Linux,
/// and this track's first-choice compute is the Macs.
fn host_label() -> String {
    std::env::var("MAC_RUN_HOST")
        .ok()
        .or_else(|| std::env::var("HOSTNAME").ok())
        .or_else(|| {
            std::fs::read_to_string("/proc/sys/kernel/hostname")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: bench_mesh_operators <uniform|graded|forest> <n> [--max-secs S]");
        std::process::exit(64);
    }
    let family = args[1].clone();
    let n: usize = args[2].parse().expect("n must be a positive integer");
    assert!(n >= 4, "n must be at least 4");
    let mut max_secs = 600.0f64;
    let mut i = 3;
    while i < args.len() {
        if args[i] == "--max-secs" {
            max_secs = args[i + 1].parse().expect("--max-secs takes a number");
            i += 2;
        } else {
            eprintln!("unknown argument {:?}", args[i]);
            std::process::exit(64);
        }
    }

    println!(
        "HOST host={} arch={} family={family} n={n} max_secs={max_secs:.1}",
        host_label(),
        std::env::consts::ARCH
    );
    let ok = run_case(&family, n, max_secs);
    if !ok {
        // Exit 0: a withheld rung is a result the sweep records, not a crash.
        // `sweep.py` gates on the `WITHHELD` line, not on the exit code.
        println!("CASE withheld=1");
    }
}
