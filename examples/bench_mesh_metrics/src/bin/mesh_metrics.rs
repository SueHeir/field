//! `mesh_metrics` — FIELD mesh geometry/operator verification, p4est-free arm.
//!
//! Two subcommands:
//!
//! ```text
//! mesh_metrics stage1 [--out results/stage1_uniform.json]
//! mesh_metrics ladder --level L [--out results/ladder_uniform_L.json]
//! ```
//!
//! **stage1** is seconds-cheap and deterministic. It runs the four stage-1 check
//! families from `bench_mesh_metrics` on three meshes: a `UniformMesh`, a
//! *stretched* `UniformMesh` (non-uniform `y_edges`/`z_edges`, which nothing else
//! in this repo exercises), and `field_amr`'s block-AMR `ForestMesh`, which has a
//! real refinement jump. Everything is an exact identity: the pass band is a
//! round-off band, not a fitted tolerance.
//!
//! **ladder** runs exactly one rung of the stage-2 order-of-accuracy ladder and
//! writes its JSON before returning, so a rung that is killed by the driver's
//! wall clock costs only itself.

use std::time::Instant;

use bench_mesh_metrics as bmm;
use bench_mesh_metrics::{jf64, json_object, jstr};
use field_core::{
    CellVector, FvMesh, LinearOperator, StructuredMesh, UniformMesh, UniformMeshConfig, Vec3,
    Vector,
};

// ---------------------------------------------------------------------------
// The matrix-free structured negative Laplacian (same stencil as
// examples/matrixfree_laplacian, which gates only a cubic polynomial).
// ---------------------------------------------------------------------------

struct NegativeLaplacian<'m> {
    mesh: &'m UniformMesh,
}

impl LinearOperator for NegativeLaplacian<'_> {
    type Vector = CellVector;

    fn apply(&self, x: &CellVector, y: &mut CellVector) {
        let mesh = self.mesh;
        let ng = mesh.n_ghost();
        let dims = mesh.dims();
        y.fill(0.0);
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let (ir, jr, kr) = (i + ng, j + ng, k + ng);
                    let c = mesh.idx_raw(ir, jr, kr);
                    let uc = x.get(c);
                    let hx = mesh.spacing(0, i);
                    let hy = mesh.spacing(1, j);
                    let hz = mesh.spacing(2, k);
                    let v = (2.0 * uc
                        - x.get(mesh.idx_raw(ir - 1, jr, kr))
                        - x.get(mesh.idx_raw(ir + 1, jr, kr)))
                        / (hx * hx)
                        + (2.0 * uc
                            - x.get(mesh.idx_raw(ir, jr - 1, kr))
                            - x.get(mesh.idx_raw(ir, jr + 1, kr)))
                            / (hy * hy)
                        + (2.0 * uc
                            - x.get(mesh.idx_raw(ir, jr, kr - 1))
                            - x.get(mesh.idx_raw(ir, jr, kr + 1)))
                            / (hz * hz);
                    y.set(c, v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared stage-1 reporting
// ---------------------------------------------------------------------------

/// A generic Cartesian face-centroid predicate: the face centroid must sit on
/// the owner cell's own boundary — offset from the owner centroid purely along
/// the face-normal axis, by exactly half the owner's extent in that direction
/// (`V_owner / A_face` for a Cartesian cell whose face carries the full cell
/// cross-section), with the sign of the normal.
///
/// Valid wherever a face carries its owner's full cross-section, which is every
/// serial face of `UniformMesh` and of the p4est `ForestMesh`. It is *not* valid
/// for `field_amr`, which deliberately emits same-level coarse faces as their
/// fine sub-faces, so that mesh is audited without this predicate.
fn cartesian_centroid_ok(mesh: &dyn FvMesh, owner: usize, fc: Vec3, an: Vec3) -> bool {
    let axis = (0..3).max_by(|&a, &b| an[a].abs().total_cmp(&an[b].abs())).unwrap();
    let area = bmm::norm3(an);
    if area <= 0.0 {
        return false;
    }
    let co = mesh.cell_centroid(owner);
    let off = [fc[0] - co[0], fc[1] - co[1], fc[2] - co[2]];
    let half = 0.5 * mesh.cell_volume(owner) / area;
    let scale = half.max(1e-30);
    for d in 0..3 {
        if d == axis {
            let want = half * an[axis].signum();
            if (off[d] - want).abs() > 1e-11 * scale {
                return false;
            }
        } else if off[d].abs() > 1e-11 * scale {
            return false;
        }
    }
    true
}

struct MeshReport {
    name: String,
    n_local: usize,
    n_total: usize,
    volume: f64,
    volume_exact: f64,
    audit: bmm::FaceAudit,
    faces_expected: Option<usize>,
    boundary_faces_expected: Option<usize>,
    boundary_area_exact: f64,
    closure_worst_rel: f64,
    closure_worst_abs: f64,
    closure_cell: usize,
    closure_jump_worst_rel: f64,
    n_jump_cells: usize,
    gcl_exact: f64,
    gcl_worst_rel: f64,
    gcl_cell: usize,
    gcl_jump_worst_rel: f64,
    freestream_worst_rel: f64,
    probe: bmm::JumpFaceProbe,
    min_faces_per_cell: usize,
}

fn report_mesh(
    name: &str,
    mesh: &dyn FvMesh,
    volume_exact: f64,
    boundary_area_exact: f64,
    faces_expected: Option<usize>,
    boundary_faces_expected: Option<usize>,
    jump_mask: Option<Vec<bool>>,
    use_centroid_pred: bool,
    level: Option<&dyn Fn(usize) -> u8>,
) -> MeshReport {
    let metrics = bmm::cell_metrics(mesh);
    let rel = metrics.rel_residuals(mesh);
    let all = bmm::summarize(mesh, &rel, None);

    let lf = bmm::LinearField::generic();
    let exact = lf.divergence();
    let div = bmm::face_divergence(mesh, &|x| lf.eval(x));
    let gcl_err: Vec<f64> =
        (0..mesh.n_cells_total()).map(|c| (div[c] - exact).abs() / exact.abs()).collect();
    let gcl_all = bmm::summarize(mesh, &gcl_err, None);

    // Freestream preservation. For a constant field u = a this is algebraically
    // (1/V) a . (sum of outward area normals), i.e. the closed-cell identity of
    // check 1 contracted with `a` — so it carries no information beyond check 1
    // and must pass wherever check 1 does. It is evaluated anyway because that
    // is exactly what localises a *linear*-field failure: if the constant field
    // is exact and the linear one is not, the areas are right and the sampling
    // point is wrong.
    let cf = bmm::LinearField::constant();
    let a_mag = bmm::norm3(cf.a);
    let fs = bmm::face_divergence(mesh, &|x| cf.eval(x));
    let fs_err: Vec<f64> = (0..mesh.n_cells_total())
        .map(|c| {
            if mesh.is_local_cell(c) {
                // Non-dimensionalised by |a| / (axial cell extent), the natural
                // scale of a divergence built from this field on this cell.
                fs[c].abs() * mesh.cell_volume(c) / (a_mag * metrics.area_sum[c].max(1e-300))
            } else {
                0.0
            }
        })
        .collect();
    let fs_all = bmm::summarize(mesh, &fs_err, None);

    let probe = match level {
        Some(l) => bmm::jump_face_probe(mesh, l),
        None => bmm::JumpFaceProbe::default(),
    };

    let (closure_jump, gcl_jump, n_jump) = match &jump_mask {
        Some(m) => {
            let a = bmm::summarize(mesh, &rel, Some(m));
            let b = bmm::summarize(mesh, &gcl_err, Some(m));
            (a.linf, b.linf, a.count)
        }
        None => (0.0, 0.0, 0),
    };

    let pred = |o: usize, fc: Vec3, an: Vec3| cartesian_centroid_ok(mesh, o, fc, an);
    let audit = if use_centroid_pred {
        bmm::face_audit(mesh, Some(&pred))
    } else {
        bmm::face_audit(mesh, None)
    };

    let min_faces_per_cell = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| metrics.face_count[c])
        .min()
        .unwrap_or(0);

    MeshReport {
        name: name.to_string(),
        n_local: bmm::n_local(mesh),
        n_total: mesh.n_cells_total(),
        volume: bmm::total_volume(mesh),
        volume_exact,
        audit,
        faces_expected,
        boundary_faces_expected,
        boundary_area_exact,
        closure_worst_rel: all.linf,
        closure_worst_abs: metrics.closure_abs(all.argmax),
        closure_cell: all.argmax,
        closure_jump_worst_rel: closure_jump,
        n_jump_cells: n_jump,
        gcl_exact: exact,
        gcl_worst_rel: gcl_all.linf,
        gcl_cell: gcl_all.argmax,
        gcl_jump_worst_rel: gcl_jump,
        freestream_worst_rel: fs_all.linf,
        probe,
        min_faces_per_cell,
    }
}

/// Round-off pass bands for the stage-1 identities. Set from the arithmetic,
/// not fitted: each identity is a sum of O(10) floating-point terms of like
/// magnitude, so `1e-13` is ~450 ulp of relative slack and `1e-12` for the GCL
/// allows for the extra division by the cell volume and the field evaluation.
/// What contract a given mesh is held to. Two of the three meshes here satisfy
/// `FvMesh`'s documented contract in full; `field_amr` deliberately does not,
/// and its deviations are *pinned* rather than ignored — see [`AMR_CONTRACT`].
#[derive(Clone, Copy)]
struct Expect {
    /// `FvMesh::for_each_face` must "visit every face exactly once".
    faces_exactly_once: bool,
    /// The discrete divergence of a linear field must equal `tr(B)` to round-off
    /// in every cell (the geometric conservation law).
    gcl_exact: bool,
    /// A coarse/fine face's centroid must be the finer cell's own face centre.
    jump_centroid_exact: bool,
}

const FULL_CONTRACT: Expect =
    Expect { faces_exactly_once: true, gcl_exact: true, jump_centroid_exact: true };

/// `field_amr`'s recorded deviations. These are **not** a weakened band: each is
/// gated as "the deviation is still exactly what was measured", so if the
/// substrate is fixed this gate goes red and says so.
///
/// 1. `for_each_face` emits every same-level coarse face as **four identical**
///    `Face` records (same owner, other, area_normal and centroid), each
///    carrying a quarter of the area. Conservation survives — four quarters sum
///    to the whole — but the documented "exactly once" contract does not, and a
///    consumer that counts faces or caches per-face state will be wrong.
/// 2. A coarse/fine `Face::centroid` is the midpoint of the two **cell** centres
///    (`crates/field_amr/src/lib.rs:206`), not the face centroid: off by
///    `h_fine/4` along the face normal and `h_fine/4` transversely. Any
///    face-centred evaluation — a boundary value, a source term, a flux of a
///    non-constant field — is therefore sampled at the wrong point, and the
///    discrete divergence of even a *linear* field is wrong by O(1) in every
///    jump-adjacent cell.
const AMR_CONTRACT: Expect =
    Expect { faces_exactly_once: false, gcl_exact: false, jump_centroid_exact: false };

/// Recorded `field_amr` same-level face multiplicity (deviation 1 above).
const AMR_RECORDED_PAIR_MULTIPLICITY: usize = 4;
/// Recorded `field_amr` coarse/fine centroid misplacement along the normal,
/// in units of the fine cell's extent (deviation 2 above). An exact rational.
const AMR_RECORDED_PROBE_AXIAL: f64 = 0.25;
/// Recorded `field_amr` coarse/fine centroid misplacement transverse to the
/// normal, in units of the fine cell's extent. An exact rational.
const AMR_RECORDED_PROBE_TRANSVERSE: f64 = 0.25;

const CLOSURE_BAND: f64 = 1.0e-13;
const VOLUME_BAND: f64 = 1.0e-12;
const AREA_BAND: f64 = 1.0e-12;
const GCL_BAND: f64 = 1.0e-12;

fn print_mesh_report(r: &MeshReport, expect: Expect) -> bool {
    let mut ok = true;
    let vol_rel = (r.volume - r.volume_exact).abs() / r.volume_exact;
    let area_rel =
        (r.audit.boundary_area - r.boundary_area_exact).abs() / r.boundary_area_exact;
    let bclose = bmm::norm3(r.audit.boundary_closure) / r.boundary_area_exact;

    println!("\n--- mesh: {} ---", r.name);
    println!(
        "  cells: {} local, {} total (incl. ghosts); faces: {} ({} interior, {} boundary); \
min faces/cell {}; max faces per (owner,other) pair {}",
        r.n_local,
        r.n_total,
        r.audit.n_faces,
        r.audit.n_interior,
        r.audit.n_boundary,
        r.min_faces_per_cell,
        r.audit.max_pair_multiplicity
    );

    macro_rules! check {
        ($label:expr, $value:expr, $band:expr) => {{
            let v: f64 = $value;
            let pass = v <= $band;
            if !pass {
                ok = false;
            }
            println!(
                "  [{}] {:<46} {:.6e}  (band <= {:.1e})",
                if pass { "ok  " } else { "FAIL" },
                $label,
                v,
                $band as f64
            );
        }};
    }
    macro_rules! check_eq {
        ($label:expr, $got:expr, $want:expr) => {{
            let pass = $got == $want;
            if !pass {
                ok = false;
            }
            println!(
                "  [{}] {:<46} {} (expected {})",
                if pass { "ok  " } else { "FAIL" },
                $label,
                $got,
                $want
            );
        }};
    }

    check!("closed-cell metric identity, worst relative", r.closure_worst_rel, CLOSURE_BAND);
    println!(
        "         worst cell {} absolute residual {:.6e} area units",
        r.closure_cell, r.closure_worst_abs
    );
    if r.n_jump_cells > 0 {
        check!(
            "  ... restricted to refinement-jump cells",
            r.closure_jump_worst_rel,
            CLOSURE_BAND
        );
        println!("         {} cells adjacent to a refinement jump", r.n_jump_cells);
    }
    check!("volume completeness vs analytic domain volume", vol_rel, VOLUME_BAND);
    println!("         Sigma V = {:.17e}, exact {:.17e}", r.volume, r.volume_exact);
    check!("boundary area vs analytic wetted area", area_rel, AREA_BAND);
    check!("boundary normal closure (closed domain)", bclose, AREA_BAND);
    if expect.faces_exactly_once {
        check_eq!("identical faces emitted more than once", r.audit.duplicate_pairs, 0);
        check_eq!("max faces per (owner,other) pair", r.audit.max_pair_multiplicity, 1);
    } else {
        let still = r.audit.duplicate_pairs > 0
            && r.audit.max_pair_multiplicity == AMR_RECORDED_PAIR_MULTIPLICITY;
        if !still {
            ok = false;
        }
        println!(
            "  [{}] {:<46} {} duplicates, multiplicity {} (recorded deviation: \
multiplicity {})",
            if still { "xfail" } else { "FAIL " },
            "for_each_face does NOT visit faces once",
            r.audit.duplicate_pairs,
            r.audit.max_pair_multiplicity,
            AMR_RECORDED_PAIR_MULTIPLICITY
        );
        if !still {
            println!(
                "         the recorded deviation no longer reproduces. If field_amr was \
fixed, move this mesh to FULL_CONTRACT."
            );
        }
    }
    check_eq!("faces emitted in both orientations", r.audit.reversed_pairs, 0);
    check_eq!("faces with normal not owner->other", r.audit.orientation_violations, 0);
    check_eq!("faces whose centroid is off the owner", r.audit.centroid_violations, 0);
    check_eq!("faces whose owner is not a local cell", r.audit.nonlocal_owners, 0);
    if let Some(e) = r.faces_expected {
        check_eq!("total face count vs analytic", r.audit.n_faces, e);
    }
    if let Some(e) = r.boundary_faces_expected {
        check_eq!("boundary face count vs analytic", r.audit.n_boundary, e);
    }
    check!("freestream: discrete div(const) == 0, worst rel", r.freestream_worst_rel, GCL_BAND);
    if expect.gcl_exact {
        check!("GCL: discrete div(a+Bx) vs tr(B), worst rel", r.gcl_worst_rel, GCL_BAND);
        println!(
            "         exact tr(B) = {:.17e}, worst at cell {}",
            r.gcl_exact, r.gcl_cell
        );
        if r.n_jump_cells > 0 {
            check!("  ... restricted to refinement-jump cells", r.gcl_jump_worst_rel, GCL_BAND);
        }
    } else {
        let still = r.gcl_worst_rel > GCL_BAND;
        if !still {
            ok = false;
        }
        println!(
            "  [{}] {:<46} {:.6e} relative (recorded deviation: > {:.1e})",
            if still { "xfail" } else { "FAIL " },
            "GCL FAILS: div(a+Bx) != tr(B)",
            r.gcl_worst_rel,
            GCL_BAND
        );
        println!(
            "         exact tr(B) = {:.17e}, worst at cell {}; the freestream check above \
is exact, so the face areas telescope and the *sampling point* is what is wrong",
            r.gcl_exact, r.gcl_cell
        );
        if !still {
            println!(
                "         the recorded deviation no longer reproduces. If field_amr was \
fixed, move this mesh to FULL_CONTRACT."
            );
        }
    }
    if r.probe.n_faces > 0 && !expect.jump_centroid_exact {
        let still = (r.probe.worst_axial_rel - AMR_RECORDED_PROBE_AXIAL).abs() < 1e-12
            && (r.probe.worst_transverse_rel - AMR_RECORDED_PROBE_TRANSVERSE).abs() < 1e-12;
        if !still {
            ok = false;
        }
        println!(
            "  [{}] {:<46} axial {:.6e}, transverse {:.6e} h_fine (recorded {}, {})",
            if still { "xfail" } else { "FAIL " },
            "coarse/fine face centroid is misplaced",
            r.probe.worst_axial_rel,
            r.probe.worst_transverse_rel,
            AMR_RECORDED_PROBE_AXIAL,
            AMR_RECORDED_PROBE_TRANSVERSE
        );
    } else if r.probe.n_faces > 0 {
        check!("coarse/fine face centroid, axial error", r.probe.worst_axial_rel, 1.0e-12);
        check!(
            "coarse/fine face centroid, transverse error",
            r.probe.worst_transverse_rel,
            1.0e-12
        );
    }
    if r.probe.n_faces > 0 || r.probe.n_same_level > 0 {
        println!(
            "  face-centroid placement probe: {} coarse/fine faces, worst axial \
discrepancy {:.6e} h_fine, worst transverse {:.6e} h_fine; {} same-level faces \
(control, axial {:.6e}, transverse {:.6e})",
            r.probe.n_faces,
            r.probe.worst_axial_rel,
            r.probe.worst_transverse_rel,
            r.probe.n_same_level,
            r.probe.same_level_worst_axial_rel,
            r.probe.same_level_worst_transverse_rel
        );
    }

    println!(
        "RESULT stage=1 mesh={} n_local={} n_faces={} closure_rel={:.6e} \
closure_jump_rel={:.6e} volume_rel={:.6e} area_rel={:.6e} boundary_closure={:.6e} \
gcl_rel={:.6e} gcl_jump_rel={:.6e} freestream_rel={:.6e} probe_axial={:.6e} \
probe_transverse={:.6e} dup={} rev={} orient={} centroid={} pair_mult={} jump_cells={} status={}",
        r.name,
        r.n_local,
        r.audit.n_faces,
        r.closure_worst_rel,
        r.closure_jump_worst_rel,
        vol_rel,
        area_rel,
        bclose,
        r.gcl_worst_rel,
        r.gcl_jump_worst_rel,
        r.freestream_worst_rel,
        r.probe.worst_axial_rel,
        r.probe.worst_transverse_rel,
        r.audit.duplicate_pairs,
        r.audit.reversed_pairs,
        r.audit.orientation_violations,
        r.audit.centroid_violations,
        r.audit.max_pair_multiplicity,
        r.n_jump_cells,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn mesh_json(r: &MeshReport) -> String {
    let vol_rel = (r.volume - r.volume_exact).abs() / r.volume_exact;
    let area_rel =
        (r.audit.boundary_area - r.boundary_area_exact).abs() / r.boundary_area_exact;
    let bclose = bmm::norm3(r.audit.boundary_closure) / r.boundary_area_exact;
    json_object(&[
        ("mesh", jstr(&r.name)),
        ("n_local", r.n_local.to_string()),
        ("n_total", r.n_total.to_string()),
        ("n_faces", r.audit.n_faces.to_string()),
        ("n_boundary_faces", r.audit.n_boundary.to_string()),
        ("closure_worst_rel", jf64(r.closure_worst_rel)),
        ("closure_worst_abs", jf64(r.closure_worst_abs)),
        ("closure_jump_worst_rel", jf64(r.closure_jump_worst_rel)),
        ("n_jump_cells", r.n_jump_cells.to_string()),
        ("volume", jf64(r.volume)),
        ("volume_exact", jf64(r.volume_exact)),
        ("volume_rel", jf64(vol_rel)),
        ("boundary_area_rel", jf64(area_rel)),
        ("boundary_closure_rel", jf64(bclose)),
        ("duplicate_pairs", r.audit.duplicate_pairs.to_string()),
        ("reversed_pairs", r.audit.reversed_pairs.to_string()),
        ("orientation_violations", r.audit.orientation_violations.to_string()),
        ("centroid_violations", r.audit.centroid_violations.to_string()),
        ("nonlocal_owners", r.audit.nonlocal_owners.to_string()),
        ("gcl_exact", jf64(r.gcl_exact)),
        ("gcl_worst_rel", jf64(r.gcl_worst_rel)),
        ("gcl_jump_worst_rel", jf64(r.gcl_jump_worst_rel)),
        ("freestream_worst_rel", jf64(r.freestream_worst_rel)),
        ("max_pair_multiplicity", r.audit.max_pair_multiplicity.to_string()),
        ("probe_jump_faces", r.probe.n_faces.to_string()),
        ("probe_worst_axial_rel", jf64(r.probe.worst_axial_rel)),
        ("probe_worst_transverse_rel", jf64(r.probe.worst_transverse_rel)),
        ("probe_same_level_faces", r.probe.n_same_level.to_string()),
        ("probe_same_level_axial_rel", jf64(r.probe.same_level_worst_axial_rel)),
        ("probe_same_level_transverse_rel", jf64(r.probe.same_level_worst_transverse_rel)),
    ])
}

// ---------------------------------------------------------------------------
// locate / idx / idx_raw round-trip, including the ghost layers
// ---------------------------------------------------------------------------

struct LocateReport {
    cells_tested: usize,
    ghost_cells_tested: usize,
    roundtrip_failures: usize,
    idx_mismatches: usize,
    bracket_out_of_range: usize,
    fraction_out_of_range: usize,
    unexpected_none: usize,
    xhi_outer_ghost_rejected: usize,
    offcentre_failures: usize,
    offcentre_tested: usize,
    outside_rejected: usize,
    outside_probed: usize,
}

fn locate_roundtrip(mesh: &UniformMesh, uniform_spacing: bool) -> LocateReport {
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();
    let dims = mesh.dims();
    let mut r = LocateReport {
        cells_tested: 0,
        ghost_cells_tested: 0,
        roundtrip_failures: 0,
        idx_mismatches: 0,
        bracket_out_of_range: 0,
        fraction_out_of_range: 0,
        unexpected_none: 0,
        xhi_outer_ghost_rejected: 0,
        offcentre_failures: 0,
        offcentre_tested: 0,
        outside_rejected: 0,
        outside_probed: 0,
    };

    // `idx` must be exactly `idx_raw` with the ghost offset applied, for every
    // interior cell. This is the contract wide stencils rely on.
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                if mesh.idx(i, j, k) != mesh.idx_raw(i + ng, j + ng, k + ng) {
                    r.idx_mismatches += 1;
                }
            }
        }
    }

    for ir in 0..tot[0] {
        for jr in 0..tot[1] {
            for kr in 0..tot[2] {
                let c = mesh.idx_raw(ir, jr, kr);
                let is_ghost = ir < ng
                    || jr < ng
                    || kr < ng
                    || ir >= ng + dims[0]
                    || jr >= ng + dims[1]
                    || kr >= ng + dims[2];
                let x = mesh.cell_centroid(c);
                match mesh.locate(x) {
                    None => {
                        // Documented asymmetry: `locate` rejects the outermost
                        // +x raw cell because its x bracket needs `lo+1` to
                        // exist, while in y and z the same point is accepted as
                        // the `t = 1` end of the last bracket.
                        if ir + 1 == tot[0] {
                            r.xhi_outer_ghost_rejected += 1;
                        } else {
                            r.unexpected_none += 1;
                        }
                    }
                    Some((lo, t)) => {
                        r.cells_tested += 1;
                        if is_ghost {
                            r.ghost_cells_tested += 1;
                        }
                        if t.iter().any(|&v| !(0.0..=1.0).contains(&v)) {
                            r.fraction_out_of_range += 1;
                        }
                        // The cell containing the probe point is recovered from
                        // the bracket as lo + round(t): t == 0 at the low end of
                        // a bracket, t == 1 at the high end.
                        let rec = [
                            lo[0] + t[0].round() as usize,
                            lo[1] + t[1].round() as usize,
                            lo[2] + t[2].round() as usize,
                        ];
                        if rec != [ir, jr, kr] || mesh.idx_raw(rec[0], rec[1], rec[2]) != c {
                            r.roundtrip_failures += 1;
                        }
                        // Every one of the 8 bracketing cells must be addressable.
                        for di in 0..2 {
                            for dj in 0..2 {
                                for dk in 0..2 {
                                    let b =
                                        mesh.idx_raw(lo[0] + di, lo[1] + dj, lo[2] + dk);
                                    if b >= mesh.n_cells_total() {
                                        r.bracket_out_of_range += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Off-centre probe: a quarter cell up in every axis must return the same
    // lower-corner cell with t = 0.25. Only meaningful where the spacing is
    // uniform in all three axes (the stretched mesh has a per-index dy/dz).
    if uniform_spacing {
        let h = mesh.spacing(0, 0);
        for ir in 0..tot[0].saturating_sub(1) {
            for jr in 0..tot[1].saturating_sub(1) {
                for kr in 0..tot[2].saturating_sub(1) {
                    let c = mesh.idx_raw(ir, jr, kr);
                    let x0 = mesh.cell_centroid(c);
                    let x = [x0[0] + 0.25 * h, x0[1] + 0.25 * h, x0[2] + 0.25 * h];
                    r.offcentre_tested += 1;
                    match mesh.locate(x) {
                        Some((lo, t)) => {
                            let bad = lo != [ir, jr, kr]
                                || (0..3).any(|a| (t[a] - 0.25).abs() > 1e-10);
                            if bad {
                                r.offcentre_failures += 1;
                            }
                        }
                        None => r.offcentre_failures += 1,
                    }
                }
            }
        }
    }

    // Negative control: points well outside the ghost-inclusive extent must be
    // rejected on every axis and in both directions.
    for probe in [
        [-5.0, 0.5, 0.5],
        [5.0, 0.5, 0.5],
        [0.5, -5.0, 0.5],
        [0.5, 5.0, 0.5],
        [0.5, 0.5, -5.0],
        [0.5, 0.5, 5.0],
    ] {
        r.outside_probed += 1;
        if mesh.locate(probe).is_none() {
            r.outside_rejected += 1;
        }
    }
    r
}

fn print_locate_report(name: &str, r: &LocateReport) -> bool {
    let mut ok = true;
    println!("\n--- locate / idx / idx_raw round-trip: {name} ---");
    let mut c = |label: &str, got: usize, want: usize| {
        let pass = got == want;
        if !pass {
            ok = false;
        }
        println!(
            "  [{}] {:<46} {} (expected {})",
            if pass { "ok  " } else { "FAIL" },
            label,
            got,
            want
        );
    };
    c("idx(i,j,k) != idx_raw(i+ng,..) mismatches", r.idx_mismatches, 0);
    c("locate round-trip failures", r.roundtrip_failures, 0);
    c("bracket cells out of storage range", r.bracket_out_of_range, 0);
    c("trilinear fractions outside [0,1]", r.fraction_out_of_range, 0);
    c("unexpected None inside the extent", r.unexpected_none, 0);
    c("off-centre probes mislocated", r.offcentre_failures, 0);
    c("outside probes not rejected", r.outside_probed - r.outside_rejected, 0);
    println!(
        "         {} raw cells round-tripped, of which {} are ghost cells; \
{} off-centre probes; {} outermost +x raw cells rejected by design",
        r.cells_tested, r.ghost_cells_tested, r.offcentre_tested, r.xhi_outer_ghost_rejected
    );
    if r.ghost_cells_tested == 0 {
        println!("  [FAIL] no ghost cell was exercised");
        ok = false;
    }
    println!(
        "RESULT stage=1 check=locate mesh={} cells={} ghost_cells={} roundtrip_fail={} \
idx_mismatch={} bracket_oob={} frac_oob={} unexpected_none={} offcentre_fail={} \
outside_not_rejected={} xhi_rejected={} status={}",
        name,
        r.cells_tested,
        r.ghost_cells_tested,
        r.roundtrip_failures,
        r.idx_mismatches,
        r.bracket_out_of_range,
        r.fraction_out_of_range,
        r.unexpected_none,
        r.offcentre_failures,
        r.outside_probed - r.outside_rejected,
        r.xhi_outer_ghost_rejected,
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn locate_json(name: &str, r: &LocateReport) -> String {
    json_object(&[
        ("mesh", jstr(name)),
        ("cells_tested", r.cells_tested.to_string()),
        ("ghost_cells_tested", r.ghost_cells_tested.to_string()),
        ("roundtrip_failures", r.roundtrip_failures.to_string()),
        ("idx_mismatches", r.idx_mismatches.to_string()),
        ("bracket_out_of_range", r.bracket_out_of_range.to_string()),
        ("fraction_out_of_range", r.fraction_out_of_range.to_string()),
        ("unexpected_none", r.unexpected_none.to_string()),
        ("offcentre_tested", r.offcentre_tested.to_string()),
        ("offcentre_failures", r.offcentre_failures.to_string()),
        ("outside_probed", r.outside_probed.to_string()),
        ("outside_rejected", r.outside_rejected.to_string()),
        ("xhi_outer_ghost_rejected", r.xhi_outer_ghost_rejected.to_string()),
    ])
}

// ---------------------------------------------------------------------------
// stage 1
// ---------------------------------------------------------------------------

fn uniform_cfg(n: usize, ng: usize, stretched: bool) -> UniformMeshConfig {
    let (y_edges, z_edges) = if stretched {
        // A smooth, strictly increasing stretch on [0,1]: e_j = s^2 (3 - 2 s)
        // with s = j/n (a cubic ease), so no two cells share a spacing and the
        // extreme ratio is about 4:1. Still exactly [0,1], so the analytic
        // domain volume and wetted area are unchanged.
        let edges: Vec<f64> = (0..=n)
            .map(|j| {
                let s = j as f64 / n as f64;
                s * s * (3.0 - 2.0 * s)
            })
            .collect();
        (Some(edges.clone()), Some(edges))
    } else {
        (None, None)
    };
    UniformMeshConfig {
        nx: n,
        ny: n,
        nz: n,
        ng,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        y_edges,
        z_edges,
    }
}

fn stage1(out: Option<&str>) -> i32 {
    let t0 = Instant::now();
    let mut ok = true;
    let mut json_parts: Vec<String> = Vec::new();

    println!("=== FIELD stage-1 mesh metric identities (exact, deterministic) ===");
    println!(
        "Linear GCL field: u = a + Bx with tr(B) = {:.17e}",
        bmm::LinearField::generic().divergence()
    );

    // 1. UniformMesh, uniform spacing, two ghost layers.
    let n = 8;
    let m_uniform = UniformMesh::from_config(&uniform_cfg(n, 2, false));
    let faces = 3 * n * n * n + 3 * n * n;
    let bfaces = 6 * n * n;
    let r = report_mesh(
        "uniform_8cubed_ng2",
        &m_uniform,
        1.0,
        6.0,
        Some(faces),
        Some(bfaces),
        None,
        true,
        Some(&|_c| 0u8),
    );
    ok &= print_mesh_report(&r, FULL_CONTRACT);
    json_parts.push(mesh_json(&r));

    // 2. UniformMesh with stretched y and z (nothing else in this repo covers
    //    the y_edges / z_edges path).
    let m_stretch = UniformMesh::from_config(&uniform_cfg(n, 2, true));
    let r = report_mesh(
        "uniform_8cubed_stretched_yz",
        &m_stretch,
        1.0,
        6.0,
        Some(faces),
        Some(bfaces),
        None,
        true,
        Some(&|_c| 0u8),
    );
    ok &= print_mesh_report(&r, FULL_CONTRACT);
    json_parts.push(mesh_json(&r));

    // 3. field_amr block-AMR forest: a 4x4x4 coarse base with two interior
    //    coarse cells split 2x2x2, which puts real refinement jumps in the face
    //    list. This mesh emits same-level coarse faces as fine sub-faces too, so
    //    the Cartesian centroid predicate does not apply (see its doc comment).
    let amr = field_amr::ForestMesh::from_config(&field_amr::ForestConfig {
        ncx: 4,
        ncy: 4,
        ncz: 4,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        refine: vec![[1, 1, 1], [2, 2, 1]],
    });
    let amr_level = |c: usize| {
        use field_core::AdaptiveMesh;
        amr.cell_level(c)
    };
    let jump = bmm::level_jump_mask(&amr, &amr_level);
    let r = report_mesh(
        "field_amr_forest_4cubed_2refined",
        &amr,
        1.0,
        6.0,
        None,
        None,
        Some(jump),
        false,
        Some(&amr_level),
    );
    ok &= print_mesh_report(&r, AMR_CONTRACT);
    json_parts.push(mesh_json(&r));

    // 4. locate / idx / idx_raw round-trip in the ghost layers.
    let lr = locate_roundtrip(&m_uniform, true);
    ok &= print_locate_report("uniform_8cubed_ng2", &lr);
    json_parts.push(locate_json("uniform_8cubed_ng2", &lr));
    let lr2 = locate_roundtrip(&m_stretch, false);
    ok &= print_locate_report("uniform_8cubed_stretched_yz", &lr2);
    json_parts.push(locate_json("uniform_8cubed_stretched_yz", &lr2));

    let secs = t0.elapsed().as_secs_f64();
    println!("\nSTAGE1 status={} seconds={:.3}", if ok { "PASS" } else { "FAIL" }, secs);

    if let Some(path) = out {
        let body = format!(
            "{{\n  \"stage\": 1,\n  \"status\": {},\n  \"seconds\": {},\n  \"host\": {},\n  \"profile\": {},\n  \"reports\": [\n{}\n  ]\n}}\n",
            jstr(if ok { "PASS" } else { "FAIL" }),
            jf64(secs),
            jstr(&bmm::provenance().0),
            jstr(bmm::provenance().1),
            json_parts
                .iter()
                .map(|p| p
                    .lines()
                    .map(|l| format!("    {l}"))
                    .collect::<Vec<_>>()
                    .join("\n"))
                .collect::<Vec<_>>()
                .join(",\n")
        );
        write_out(path, &body);
    }
    if ok {
        0
    } else {
        1
    }
}

fn write_out(path: &str, body: &str) {
    if let Some(parent) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(path, body) {
        Ok(()) => println!("wrote {path}"),
        Err(e) => {
            eprintln!("could not write {path}: {e}");
            std::process::exit(2);
        }
    }
}

// ---------------------------------------------------------------------------
// stage 2: one rung of the uniform ladder
// ---------------------------------------------------------------------------

/// Rung `L` of the uniform ladder: `n = 16 << L` cells per axis on `[0,1]^3`.
/// Four rungs (L = 0..3, n = 16..128) is the cap: rung 4 at n = 256 is 16.8 M
/// cells, and a five-rung ladder on both arms is exactly what ran the previous
/// attempt at this goal out of wall clock.
fn ladder(level: u32, out: Option<&str>) -> i32 {
    let t0 = Instant::now();
    let n = 16usize << level;
    let h = 1.0 / n as f64;
    let mesh = UniformMesh::from_config(&uniform_cfg(n, 1, false));

    // Fill every cell, ghosts included, with the analytic phi. Analytic ghosts
    // are the point: they remove boundary-condition error so what is measured is
    // the operator's truncation error and nothing else.
    let mut u = CellVector::from_mesh(&mesh);
    let tot = mesh.total_dims();
    for ir in 0..tot[0] {
        for jr in 0..tot[1] {
            for kr in 0..tot[2] {
                let c = mesh.idx_raw(ir, jr, kr);
                u.set(c, bmm::phi(mesh.cell_centroid(c)));
            }
        }
    }

    let t_lap = Instant::now();
    let mut y = CellVector::zeros_like(&u);
    NegativeLaplacian { mesh: &mesh }.apply(&u, &mut y);
    let lap_secs = t_lap.elapsed().as_secs_f64();
    let lap_err: Vec<f64> = (0..mesh.n_cells_total())
        .map(|c| {
            if mesh.is_local_cell(c) {
                y.get(c) - (-bmm::lap_phi(mesh.cell_centroid(c)))
            } else {
                0.0
            }
        })
        .collect();
    let lap = bmm::summarize(&mesh, &lap_err, None);

    let t_div = Instant::now();
    let div = bmm::face_divergence(&mesh, &bmm::vec_f);
    let div_secs = t_div.elapsed().as_secs_f64();
    let div_err: Vec<f64> = (0..mesh.n_cells_total())
        .map(|c| {
            if mesh.is_local_cell(c) {
                div[c] - bmm::div_vec_f(mesh.cell_centroid(c))
            } else {
                0.0
            }
        })
        .collect();
    let dv = bmm::summarize(&mesh, &div_err, None);

    // The closed-cell identity is free here and must hold at every rung.
    let metrics = bmm::cell_metrics(&mesh);
    let closure = bmm::summarize(&mesh, &metrics.rel_residuals(&mesh), None);

    let secs = t0.elapsed().as_secs_f64();
    println!(
        "RESULT stage=2 mesh=uniform level={level} n={n} h={h:.17e} cells={} \
lap_linf={:.17e} lap_l2={:.17e} lap_l1={:.17e} \
div_linf={:.17e} div_l2={:.17e} div_l1={:.17e} closure_rel={:.6e} \
lap_seconds={lap_secs:.3} div_seconds={div_secs:.3} seconds={secs:.3}",
        lap.count, lap.linf, lap.l2, lap.l1, dv.linf, dv.l2, dv.l1, closure.linf
    );

    if let Some(path) = out {
        write_out(
            path,
            &json_object(&[
                ("stage", "2".to_string()),
                ("arm", jstr("uniform")),
                ("level", level.to_string()),
                ("n", n.to_string()),
                ("h", jf64(h)),
                ("n_cells", lap.count.to_string()),
                ("lap_linf", jf64(lap.linf)),
                ("lap_l2", jf64(lap.l2)),
                ("lap_l1", jf64(lap.l1)),
                ("div_linf", jf64(dv.linf)),
                ("div_l2", jf64(dv.l2)),
                ("div_l1", jf64(dv.l1)),
                ("closure_worst_rel", jf64(closure.linf)),
                ("lap_seconds", jf64(lap_secs)),
                ("div_seconds", jf64(div_secs)),
                ("seconds", jf64(secs)),
            ("host", jstr(&bmm::provenance().0)),
            ("profile", jstr(bmm::provenance().1)),
                ("host", jstr(&bmm::provenance().0)),
                ("profile", jstr(bmm::provenance().1)),
            ]),
        );
    }
    0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut out: Option<String> = None;
    let mut level: Option<u32> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                out = args.get(i + 1).cloned();
                i += 2;
            }
            "--level" => {
                level = args.get(i + 1).and_then(|s| s.parse().ok());
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                std::process::exit(64);
            }
        }
    }
    let code = match args.get(1).map(String::as_str) {
        Some("stage1") => stage1(out.as_deref()),
        Some("ladder") => match level {
            Some(l) if l <= 3 => ladder(l, out.as_deref()),
            Some(l) => {
                eprintln!("level {l} is above the four-rung cap (0..3)");
                64
            }
            None => {
                eprintln!("ladder needs --level L with L in 0..3");
                64
            }
        },
        _ => {
            eprintln!("usage: mesh_metrics stage1 [--out PATH] | ladder --level L [--out PATH]");
            64
        }
    };
    std::process::exit(code);
}
