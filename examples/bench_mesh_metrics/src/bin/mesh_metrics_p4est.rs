//! `mesh_metrics_p4est` — the same stage-1 identities and the stage-2 AMR ladder
//! on a real p4est forest-of-octrees mesh.
//!
//! ```text
//! mesh_metrics_p4est stage1 [--out results/stage1_p4est.json]
//! mesh_metrics_p4est ladder --level L [--out results/ladder_p4est_L.json]
//! ```
//!
//! Requires the `p4est` cargo feature and a p4est install located by
//! `P4EST_PREFIX` (see `crates/field_p4est/build.rs`). Single rank: the forest
//! is built with p4est's own singleton `MPI_Init`, so this binary runs without
//! `mpirun`. The cross-rank ghost path is a different gate
//! (`examples/p4est_crossrank_halo`) and is deliberately not duplicated here.

use std::time::Instant;

use bench_mesh_metrics as bmm;
use bench_mesh_metrics::{jf64, json_object, jstr};
use field_core::{AdaptiveMesh, FvMesh, Vec3};
use field_p4est::{finalize, ForestGrid, ForestLayout, ForestMesh};

/// Domain and refinement geometry, shared by both stages so the two report on
/// the same mesh family. A sphere of radius 0.25 about the domain centre is
/// refined one extra level; the sphere is fixed in *physical* space, so as the
/// base level rises the whole family refines uniformly and the observed order of
/// an operator on it is well defined.
const REFINE_CENTRE: Vec3 = [0.5, 0.5, 0.5];
const REFINE_RADIUS: f64 = 0.25;

fn build_forest(min_level: i32, extra_levels: i32) -> ForestMesh {
    let layout = ForestLayout {
        trees_x: 1,
        trees_y: 1,
        trees_z: 1,
        xmin: 0.0,
        xmax: 1.0,
        ymin: 0.0,
        ymax: 1.0,
        zmin: 0.0,
        zmax: 1.0,
        min_level,
    };
    let mut grid = ForestGrid::new(layout).expect("p4est forest construction failed");
    grid.refine(min_level + extra_levels, |cx, cy, cz, _h| {
        let d = (cx - REFINE_CENTRE[0]).powi(2)
            + (cy - REFINE_CENTRE[1]).powi(2)
            + (cz - REFINE_CENTRE[2]).powi(2);
        d <= REFINE_RADIUS * REFINE_RADIUS
    });
    ForestMesh::new(grid)
}

/// Same Cartesian face-centroid predicate as the p4est-free arm: in a serial
/// forest every emitted face carries its owner's full cross-section, so the
/// centroid must be half the owner's extent along the normal and nothing else.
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
            if (off[d] - half * an[axis].signum()).abs() > 1e-11 * scale {
                return false;
            }
        } else if off[d].abs() > 1e-11 * scale {
            return false;
        }
    }
    true
}

const CLOSURE_BAND: f64 = 1.0e-13;
const VOLUME_BAND: f64 = 1.0e-12;
const AREA_BAND: f64 = 1.0e-12;
const GCL_BAND: f64 = 1.0e-12;

fn stage1(out: Option<&str>) -> i32 {
    let t0 = Instant::now();
    let mut ok = true;

    // 4^3 base cells with a one-level sphere refinement: small enough to be
    // seconds-cheap, big enough that the sphere cuts the base grid and produces
    // coarse/fine seams on all three axes.
    let mesh = build_forest(2, 1);
    let (n_coarse, n_fine) = {
        let mut c = 0usize;
        let mut f = 0usize;
        for i in 0..mesh.n_cells_total() {
            if mesh.is_local_cell(i) {
                if mesh.cell_level(i) == 2 {
                    c += 1;
                } else {
                    f += 1;
                }
            }
        }
        (c, f)
    };

    let metrics = bmm::cell_metrics(&mesh);
    let rel = metrics.rel_residuals(&mesh);
    let jump = bmm::level_jump_mask(&mesh, &|c| mesh.cell_level(c));
    let n_jump = jump
        .iter()
        .enumerate()
        .filter(|(c, &m)| m && mesh.is_local_cell(*c))
        .count();
    let all = bmm::summarize(&mesh, &rel, None);
    let jmp = bmm::summarize(&mesh, &rel, Some(&jump));

    let lf = bmm::LinearField::generic();
    let exact = lf.divergence();
    let div = bmm::face_divergence(&mesh, &|x| lf.eval(x));
    let gcl: Vec<f64> =
        (0..mesh.n_cells_total()).map(|c| (div[c] - exact).abs() / exact.abs()).collect();
    let gcl_all = bmm::summarize(&mesh, &gcl, None);
    let gcl_jmp = bmm::summarize(&mesh, &gcl, Some(&jump));

    // Freestream preservation: for a constant field this is algebraically the
    // closed-cell identity contracted with the constant vector, so it carries no
    // information beyond the identity above. It is evaluated anyway because it
    // is what separates "the areas telescope" from "the sampling point is
    // right" if the linear-field GCL below ever fails.
    let cf = bmm::LinearField::constant();
    let a_mag = bmm::norm3(cf.a);
    let fsd = bmm::face_divergence(&mesh, &|x| cf.eval(x));
    let fs_err: Vec<f64> = (0..mesh.n_cells_total())
        .map(|c| {
            if mesh.is_local_cell(c) {
                fsd[c].abs() * mesh.cell_volume(c) / (a_mag * metrics.area_sum[c].max(1e-300))
            } else {
                0.0
            }
        })
        .collect();
    let fs_all = bmm::summarize(&mesh, &fs_err, None);

    // Direct geometric probe of where coarse/fine face centroids actually sit.
    let probe = bmm::jump_face_probe(&mesh, &|c| mesh.cell_level(c));

    let pred = |o: usize, fc: Vec3, an: Vec3| cartesian_centroid_ok(&mesh, o, fc, an);
    let audit = bmm::face_audit(&mesh, Some(&pred));

    let volume = bmm::total_volume(&mesh);
    let vol_rel = (volume - 1.0).abs();
    let area_rel = (audit.boundary_area - 6.0).abs() / 6.0;
    let bclose = bmm::norm3(audit.boundary_closure) / 6.0;

    println!("=== FIELD stage-1 mesh metric identities on a p4est forest ===");
    println!(
        "  base level 2 (4^3), sphere r={REFINE_RADIUS} about {REFINE_CENTRE:?} refined to level 3"
    );
    println!(
        "  cells: {} local ({} at level 2, {} at level 3), {} total; faces: {} ({} interior, \
{} boundary); {} cells adjacent to a refinement jump",
        bmm::n_local(&mesh),
        n_coarse,
        n_fine,
        mesh.n_cells_total(),
        audit.n_faces,
        audit.n_interior,
        audit.n_boundary,
        n_jump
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

    check!("closed-cell metric identity, worst relative", all.linf, CLOSURE_BAND);
    println!(
        "         worst cell {} absolute residual {:.6e} area units",
        all.argmax,
        metrics.closure_abs(all.argmax)
    );
    check!("  ... restricted to refinement-jump cells", jmp.linf, CLOSURE_BAND);
    check!("volume completeness vs analytic domain volume", vol_rel, VOLUME_BAND);
    println!("         Sigma V = {volume:.17e}, exact 1.0");
    check!("boundary area vs analytic wetted area", area_rel, AREA_BAND);
    check!("boundary normal closure (closed domain)", bclose, AREA_BAND);
    check_eq!("identical faces emitted more than once", audit.duplicate_pairs, 0);
    check_eq!("max faces per (owner,other) pair", audit.max_pair_multiplicity, 1);
    check_eq!("faces emitted in both orientations", audit.reversed_pairs, 0);
    check_eq!("faces with normal not owner->other", audit.orientation_violations, 0);
    check_eq!("faces whose centroid is off the owner", audit.centroid_violations, 0);
    check_eq!("faces whose owner is not a local cell", audit.nonlocal_owners, 0);
    if n_jump == 0 {
        println!("  [FAIL] no refinement jump in the mesh — the AMR case was not exercised");
        ok = false;
    }
    check!("coarse/fine face centroid, axial error", probe.worst_axial_rel, 1.0e-12);
    check!("coarse/fine face centroid, transverse error", probe.worst_transverse_rel, 1.0e-12);
    println!(
        "         {} coarse/fine faces probed, {} same-level faces (control: axial \
{:.6e}, transverse {:.6e})",
        probe.n_faces,
        probe.n_same_level,
        probe.same_level_worst_axial_rel,
        probe.same_level_worst_transverse_rel
    );
    check!("freestream: discrete div(const) == 0, worst rel", fs_all.linf, GCL_BAND);
    check!("GCL: discrete div(a+Bx) vs tr(B), worst rel", gcl_all.linf, GCL_BAND);
    println!("         exact tr(B) = {exact:.17e}, worst at cell {}", gcl_all.argmax);
    check!("  ... restricted to refinement-jump cells", gcl_jmp.linf, GCL_BAND);

    let secs = t0.elapsed().as_secs_f64();
    println!(
        "RESULT stage=1 mesh=p4est_forest_L2_sphereL3 n_local={} n_faces={} closure_rel={:.6e} \
closure_jump_rel={:.6e} volume_rel={:.6e} area_rel={:.6e} boundary_closure={:.6e} \
gcl_rel={:.6e} gcl_jump_rel={:.6e} freestream_rel={:.6e} probe_axial={:.6e} \
probe_transverse={:.6e} dup={} rev={} orient={} centroid={} pair_mult={} jump_cells={} status={}",
        bmm::n_local(&mesh),
        audit.n_faces,
        all.linf,
        jmp.linf,
        vol_rel,
        area_rel,
        bclose,
        gcl_all.linf,
        gcl_jmp.linf,
        fs_all.linf,
        probe.worst_axial_rel,
        probe.worst_transverse_rel,
        audit.duplicate_pairs,
        audit.reversed_pairs,
        audit.orientation_violations,
        audit.centroid_violations,
        audit.max_pair_multiplicity,
        n_jump,
        if ok { "PASS" } else { "FAIL" }
    );
    println!("\nSTAGE1 status={} seconds={:.3}", if ok { "PASS" } else { "FAIL" }, secs);

    if let Some(path) = out {
        write_out(
            path,
            &json_object(&[
                ("stage", "1".to_string()),
                ("mesh", jstr("p4est_forest_L2_sphereL3")),
                ("status", jstr(if ok { "PASS" } else { "FAIL" })),
                ("n_local", bmm::n_local(&mesh).to_string()),
                ("n_total", mesh.n_cells_total().to_string()),
                ("n_coarse_cells", n_coarse.to_string()),
                ("n_fine_cells", n_fine.to_string()),
                ("n_faces", audit.n_faces.to_string()),
                ("n_boundary_faces", audit.n_boundary.to_string()),
                ("n_jump_cells", n_jump.to_string()),
                ("closure_worst_rel", jf64(all.linf)),
                ("closure_worst_abs", jf64(metrics.closure_abs(all.argmax))),
                ("closure_jump_worst_rel", jf64(jmp.linf)),
                ("volume", jf64(volume)),
                ("volume_rel", jf64(vol_rel)),
                ("boundary_area_rel", jf64(area_rel)),
                ("boundary_closure_rel", jf64(bclose)),
                ("duplicate_pairs", audit.duplicate_pairs.to_string()),
                ("reversed_pairs", audit.reversed_pairs.to_string()),
                ("orientation_violations", audit.orientation_violations.to_string()),
                ("centroid_violations", audit.centroid_violations.to_string()),
                ("nonlocal_owners", audit.nonlocal_owners.to_string()),
                ("gcl_exact", jf64(exact)),
                ("gcl_worst_rel", jf64(gcl_all.linf)),
                ("gcl_jump_worst_rel", jf64(gcl_jmp.linf)),
                ("freestream_worst_rel", jf64(fs_all.linf)),
                ("max_pair_multiplicity", audit.max_pair_multiplicity.to_string()),
                ("probe_jump_faces", probe.n_faces.to_string()),
                ("probe_worst_axial_rel", jf64(probe.worst_axial_rel)),
                ("probe_worst_transverse_rel", jf64(probe.worst_transverse_rel)),
                ("probe_same_level_faces", probe.n_same_level.to_string()),
                ("probe_same_level_axial_rel", jf64(probe.same_level_worst_axial_rel)),
                ("probe_same_level_transverse_rel", jf64(probe.same_level_worst_transverse_rel)),
                ("seconds", jf64(secs)),
            ("host", jstr(&bmm::provenance().0)),
            ("profile", jstr(bmm::provenance().1)),
                ("host", jstr(&bmm::provenance().0)),
                ("profile", jstr(bmm::provenance().1)),
            ]),
        );
    }
    // libsc's `sc_finalize` aborts on an unbalanced allocation count, so the
    // forest must be released before the runtime is torn down.
    drop(mesh);
    finalize();
    if ok {
        0
    } else {
        1
    }
}

/// Rung `L` of the AMR ladder: base level `3 + L` (8..64 cells per axis) with the
/// fixed physical sphere refined one extra level, so the finest cells are
/// 16..128 per axis. Four rungs is the cap.
fn ladder(level: u32, out: Option<&str>) -> i32 {
    let t0 = Instant::now();
    let min_level = 3 + level as i32;
    let t_build = Instant::now();
    let mesh = build_forest(min_level, 1);
    let build_secs = t_build.elapsed().as_secs_f64();
    let h_coarse = 1.0 / (1i64 << min_level) as f64;

    let jump = bmm::level_jump_mask(&mesh, &|c| mesh.cell_level(c));
    let no_jump = bmm::invert_mask(&jump);
    let n_jump = jump
        .iter()
        .enumerate()
        .filter(|(c, &m)| m && mesh.is_local_cell(*c))
        .count();

    let t_div = Instant::now();
    let div = bmm::face_divergence(&mesh, &bmm::vec_f);
    let div_secs = t_div.elapsed().as_secs_f64();
    let err: Vec<f64> = (0..mesh.n_cells_total())
        .map(|c| {
            if mesh.is_local_cell(c) {
                div[c] - bmm::div_vec_f(mesh.cell_centroid(c))
            } else {
                0.0
            }
        })
        .collect();
    let all = bmm::summarize(&mesh, &err, None);
    let jmp = bmm::summarize(&mesh, &err, Some(&jump));
    let away = bmm::summarize(&mesh, &err, Some(&no_jump));

    let metrics = bmm::cell_metrics(&mesh);
    let closure = bmm::summarize(&mesh, &metrics.rel_residuals(&mesh), None);

    let secs = t0.elapsed().as_secs_f64();
    println!(
        "RESULT stage=2 mesh=p4est level={level} min_level={min_level} h_coarse={h_coarse:.17e} \
cells={} jump_cells={n_jump} \
div_linf={:.17e} div_l2={:.17e} div_l1={:.17e} \
jump_linf={:.17e} jump_l2={:.17e} away_linf={:.17e} away_l2={:.17e} \
closure_rel={:.6e} build_seconds={build_secs:.3} div_seconds={div_secs:.3} seconds={secs:.3}",
        all.count,
        all.linf,
        all.l2,
        all.l1,
        jmp.linf,
        jmp.l2,
        away.linf,
        away.l2,
        closure.linf
    );

    if let Some(path) = out {
        write_out(
            path,
            &json_object(&[
                ("stage", "2".to_string()),
                ("arm", jstr("p4est_amr")),
                ("level", level.to_string()),
                ("min_level", min_level.to_string()),
                ("h", jf64(h_coarse)),
                ("n_cells", all.count.to_string()),
                ("n_jump_cells", n_jump.to_string()),
                ("div_linf", jf64(all.linf)),
                ("div_l2", jf64(all.l2)),
                ("div_l1", jf64(all.l1)),
                ("jump_linf", jf64(jmp.linf)),
                ("jump_l2", jf64(jmp.l2)),
                ("jump_l1", jf64(jmp.l1)),
                ("jump_volume_fraction", jf64(jmp.volume / all.volume.max(1e-300))),
                ("away_linf", jf64(away.linf)),
                ("away_l2", jf64(away.l2)),
                ("away_l1", jf64(away.l1)),
                ("closure_worst_rel", jf64(closure.linf)),
                ("build_seconds", jf64(build_secs)),
                ("div_seconds", jf64(div_secs)),
                ("seconds", jf64(secs)),
            ("host", jstr(&bmm::provenance().0)),
            ("profile", jstr(bmm::provenance().1)),
                ("host", jstr(&bmm::provenance().0)),
                ("profile", jstr(bmm::provenance().1)),
            ]),
        );
    }
    drop(mesh);
    finalize();
    0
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
            eprintln!(
                "usage: mesh_metrics_p4est stage1 [--out PATH] | ladder --level L [--out PATH]"
            );
            64
        }
    };
    std::process::exit(code);
}
