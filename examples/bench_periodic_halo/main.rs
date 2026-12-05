//! bench_periodic_halo — FIELD's gate on the periodic rank-wrap halo.
//!
//! # Why this exists
//!
//! `field_core` could build adjacent-rank halo links but had no periodic wrap, so
//! the ghost band at the edge of the process grid had no owner on *any* axis.
//! A periodic problem therefore could not be decomposed at all: a solver either
//! refused the mesh or filled those ghosts from a boundary condition, which
//! changes the answer rather than erroring. `HaloPeriodicity` is the opt-in that
//! supplies the links; this binary is the end-to-end gate on a real
//! communicator.
//!
//! `crates/field_core/tests/periodic_halo_ladder.rs` gates the same ladder
//! *in process*, by building every rank's mesh at once and exchanging through
//! the plans alone. The two are complements, and both are needed: the unit test
//! can reach decompositions this bench's rank count cannot and fails on an index
//! disagreement with no launcher, while this bench exercises the MPI transport,
//! the buffer sizing, and the batched `sendrecv` the wrap made necessary.
//!
//! # The three modes
//!
//! 1. **`halo`** (multi-rank) — fill every interior cell with a non-symmetric
//!    analytic function of its *global* cell index, poison every ghost, exchange,
//!    and require every ghost **the wrap gave an owner** to be bitwise equal to
//!    the value its owner computed. Reported separately from the ghosts an
//!    adjacent-rank link owns, so "the wrap delivered N ghosts, all exact" is a
//!    number and not an inference. Also gates reverse (ghost → owner,
//!    accumulate) exchange across the wrap, the negative control (a fully
//!    periodic box has no ghost without an owner, so `outside_writes` has
//!    nothing to count and the control moves to the no-wrap run), and that a
//!    periodic axis emits no physical-boundary face.
//! 2. **`relax`** (multi-rank) — N steps of a deterministic fully periodic
//!    27-point relaxation, gathered to rank 0 in global index order and reduced
//!    to a 64-bit digest of the raw IEEE-754 bytes. `sweep.py` requires the
//!    digest at 1, 2, 3, 4, 6 and 8 ranks — and at forced pencil and cube
//!    decompositions — to be *identical*. The 27-point stencil reads all 26
//!    neighbours, so this is also the gate that the wrap delivers edge and
//!    corner periodic ghosts and not only faces.
//! 3. **`nowrap`** (multi-rank) — the same `relax` run with the wrap switched
//!    off. Its digest must *differ*; otherwise the gate above would be green for
//!    a run in which periodicity made no difference.
//!
//! # The oracle, and why bitwise comparison is legitimate
//!
//! Every expected value is a pure function of a cell's **global integer index**,
//! never of its floating-point centroid. A periodic ghost's owner index is that
//! index taken modulo the global extent, so the owner and the ghost's holder
//! evaluate the identical expression on identical inputs and `==` on `f64` is
//! meaningful rather than a floating-point accident. Interior cells are *filled*
//! from `FvMesh::cell_centroid` — the production geometry — so the comparison
//! also pins the owner's interior geometry to the global oracle.
//!
//! A periodic ghost's own **geometry** is deliberately *not* its owner's: the
//! cell one layer past the high end of a periodic axis is the image of the cell
//! at the low end, one period away, so its centroid is the extrapolated one.
//! That is what the wrap must do, and the bench reports the resulting
//! ghost-centroid offset rather than gating it to zero.

use std::env;
use std::fs;
use std::process;

use field_core::invariance::{gather_cells_to_root, GlobalFieldSummary};
use field_core::prelude::*;
use field_core::uniform::{extent_offset, factor_decomposition, rank_position};
use field_core::verify::{
    analytic_scalar, analytic_vec3, prefill_interior_and_poison, tally_ghosts, CellOracle,
    GhostComparison, GhostTally, HaloGeometry, POISON,
};
use field_core::{halo_exchange_forward_all, halo_exchange_reverse_all, FieldRegistry};
use grass_io::{load_toml, Config};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};
use serde::Deserialize;

// ───────────────────────── configuration ─────────────────────────

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
struct HaloCase {
    ng_ladder: Vec<usize>,
    stretch_ratio: f64,
    /// Also probe `ng = thinnest interior extent`, the widest band this
    /// decomposition can carry. With every axis periodic *every* axis has a
    /// neighbour, so the refusal applies on all three and the widest legal band
    /// is the communicator-wide minimum extent over all three axes — not just
    /// the split ones, which is what the non-periodic bench uses.
    probe_widest: bool,
}

impl Default for HaloCase {
    fn default() -> Self {
        Self {
            ng_ladder: vec![1, 2, 3],
            stretch_ratio: 1.12,
            probe_widest: true,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
struct RelaxCase {
    steps: usize,
    /// Relaxation coefficient. Total 27-point stencil weight is 14, so this must
    /// stay below 1/14 for the explicit update to be stable.
    coef: f64,
}

impl Default for RelaxCase {
    fn default() -> Self {
        Self {
            steps: 40,
            coef: 0.05,
        }
    }
}

// ───────────────────────── field store ─────────────────────────

/// Three columns so the registry path moves an interleaved multi-store,
/// multi-component payload across the wrap rather than one scalar: a scalar, a
/// 3-vector, and a reverse-only accumulator.
#[derive(FieldData, Default)]
struct Probe {
    #[forward]
    u: Vec<f64>,
    #[forward]
    v: Vec<[f64; 3]>,
    #[reverse]
    r: Vec<f64>,
}

/// The relaxed scalar.
#[derive(FieldData, Default)]
struct Relaxed {
    #[forward]
    u: Vec<f64>,
}

// ───────────────────────── helpers ─────────────────────────

fn parse_periodic(s: &str) -> HaloPeriodicity {
    match s {
        "none" => HaloPeriodicity::NONE,
        "all" => HaloPeriodicity::ALL,
        "x" => HaloPeriodicity::only(0),
        "y" => HaloPeriodicity::only(1),
        "z" => HaloPeriodicity::only(2),
        "xz" => HaloPeriodicity::on([true, false, true]),
        "xy" => HaloPeriodicity::on([true, true, false]),
        other => {
            eprintln!("--periodic must be none|x|y|z|xy|xz|all, got {other}");
            process::exit(64);
        }
    }
}

fn periodic_name(p: HaloPeriodicity) -> &'static str {
    match p.axes {
        [false, false, false] => "none",
        [true, false, false] => "x",
        [false, true, false] => "y",
        [false, false, true] => "z",
        [true, true, false] => "xy",
        [true, false, true] => "xz",
        [false, true, true] => "yz",
        [true, true, true] => "all",
    }
}

fn parse_decomp(s: &str) -> [i32; 3] {
    let parts: Vec<i32> = s
        .split(',')
        .map(|t| t.trim().parse().expect("--decomp a,b,c"))
        .collect();
    assert_eq!(
        parts.len(),
        3,
        "--decomp takes three comma-separated integers"
    );
    [parts[0], parts[1], parts[2]]
}

fn raw_of(mesh: &UniformMesh, c: usize) -> (usize, usize, usize) {
    let t = mesh.total_dims();
    (c / (t[1] * t[2]), (c / t[2]) % t[1], c % t[2])
}

/// Count the ghosts on this rank that **only the wrap** can own: those lying
/// outside the global domain, on periodic axes only.
///
/// Without the wrap these have no owner anywhere and a correct plan must leave
/// them poisoned; with it they are owned and must come back bitwise exact. The
/// number is what makes "the wrap works" non-vacuous, so it is printed on every
/// row and gated to be positive on the rungs where it must be.
fn wrap_owned_ghosts(
    mesh: &UniformMesh,
    geom: &HaloGeometry,
    periodicity: HaloPeriodicity,
) -> usize {
    let mut n = 0usize;
    let offset = geom.offset;
    let global = geom.global;
    geom.for_each_ghost(mesh, &mut |raw, _c, _g, _class| {
        let mut outside_any = false;
        let mut outside_only_periodic = true;
        for a in 0..3 {
            let i = raw[a] as i64 - geom.ng as i64 + offset[a] as i64;
            if i < 0 || i >= global[a] as i64 {
                outside_any = true;
                if !periodicity.axis(a) {
                    outside_only_periodic = false;
                }
            }
        }
        if outside_any && outside_only_periodic {
            n += 1;
        }
    });
    n
}

// ───────────────────────── mode: halo ─────────────────────────

struct HaloResult {
    ng: usize,
    topology: HaloTopology,
    periodicity: HaloPeriodicity,
    refused: bool,
    expected_refusal: bool,
    stretched: bool,
    decomp: [i32; 3],
    min_local_extent: usize,
    widest_legal: usize,
    at_widest: bool,
    /// Links to other ranks, and self-owned periodic blocks: the two halves of
    /// the plan the wrap can add to.
    n_links: usize,
    n_local_copies: usize,
    /// Ghosts only the wrap can own (outside the global domain, periodic axes
    /// only), and how many of those came back bitwise exact / unwritten.
    wrap_ghosts: usize,
    wrap_exact: usize,
    wrap_unfilled: usize,
    /// The whole-plan tally, face/edge/corner.
    face_ghosts: usize,
    face_exact: usize,
    face_unfilled: usize,
    edge_ghosts: usize,
    edge_filled: usize,
    edge_exact: usize,
    corner_ghosts: usize,
    corner_filled: usize,
    corner_exact: usize,
    forward_max_err: f64,
    outside_writes: usize,
    reverse_mismatch: usize,
    boundary_faces: usize,
    ghost_geom_max_dev: f64,
}

#[allow(clippy::too_many_lines)]
fn run_halo(
    base: &UniformMeshConfig,
    case: &HaloCase,
    comm: &MpiCommBackend,
    forced: Option<[i32; 3]>,
    topology: HaloTopology,
    periodicity: HaloPeriodicity,
    stretch_y: bool,
) -> Vec<HaloResult> {
    let size = comm.size();
    let global = [base.nx, base.ny, base.nz];
    let decomp = forced.unwrap_or_else(|| {
        factor_decomposition(size, global).expect("rank count must decompose over this grid")
    });
    assert_eq!(
        decomp[0] * decomp[1] * decomp[2],
        size,
        "decomposition must cover every rank"
    );
    let pos = rank_position(comm.rank(), decomp);

    // Which axes carry a link: a split axis, or a periodic one (which has a
    // neighbour across it even when unsplit — possibly this rank itself).
    let linked_axes: Vec<usize> = (0..3)
        .filter(|&a| decomp[a] > 1 || periodicity.axis(a))
        .collect();

    // The thinnest interior extent anywhere in the communicator on a linked
    // axis: the widest ghost band every rank can carry. Reduced so every rank
    // runs the same ladder — a per-rank ladder would put ranks in collectives
    // their neighbours never enter.
    let thinnest = if linked_axes.is_empty() {
        0
    } else {
        let (ext, _) = extent_offset(global, decomp, pos);
        let local = linked_axes.iter().map(|&a| ext[a]).min().unwrap_or(1);
        comm.all_reduce_min_f64(local as f64) as usize
    };

    let mut ng_ladder = case.ng_ladder.clone();
    // Never offer a band no rank can carry: unlike the non-periodic bench, this
    // one is not gating the refusal (bench_halo_partition already does, and the
    // refusal's periodic case is a unit test), so an over-wide row would only
    // produce a row with nothing measured.
    ng_ladder.retain(|&ng| thinnest == 0 || ng <= thinnest);
    if case.probe_widest && thinnest > 0 && !ng_ladder.contains(&thinnest) {
        ng_ladder.push(thinnest);
    }
    ng_ladder.sort_unstable();
    ng_ladder.dedup();

    let mut out = Vec::new();
    for &ng in &ng_ladder {
        let mut cfg = base.clone();
        cfg.ng = ng;
        if stretch_y {
            cfg = cfg.geometric_y_edges(case.stretch_ratio);
        }
        let oracle = CellOracle::new(&cfg);
        let (extent, offset) = extent_offset(global, decomp, pos);
        let min_local = extent.iter().copied().min().unwrap_or(0);

        let expected_refusal = linked_axes.iter().any(|&a| ng > extent[a]);
        let built = UniformMesh::try_from_config_decomposed_periodic(
            &cfg,
            decomp,
            pos,
            topology,
            periodicity,
        );
        let n_expected = comm.all_reduce_sum_f64(f64::from(expected_refusal)) as usize;
        let n_refused = comm.all_reduce_sum_f64(f64::from(built.is_err())) as usize;
        if n_expected > 0 || n_refused > 0 {
            if built.is_err() != expected_refusal {
                eprintln!(
                    "rank {}: refusal disagreement at ng={ng}: extent {extent:?}, linked axes \
                     {linked_axes:?}, refused={}",
                    comm.rank(),
                    built.is_err()
                );
            }
            out.push(HaloResult {
                ng,
                topology,
                periodicity,
                refused: built.is_err(),
                expected_refusal,
                stretched: stretch_y,
                decomp,
                min_local_extent: min_local,
                widest_legal: thinnest,
                at_widest: thinnest > 0 && ng == thinnest,
                n_links: 0,
                n_local_copies: 0,
                wrap_ghosts: 0,
                wrap_exact: 0,
                wrap_unfilled: 0,
                face_ghosts: 0,
                face_exact: 0,
                face_unfilled: 0,
                edge_ghosts: 0,
                edge_filled: 0,
                edge_exact: 0,
                corner_ghosts: 0,
                corner_filled: 0,
                corner_exact: 0,
                forward_max_err: 0.0,
                outside_writes: 0,
                reverse_mismatch: 0,
                boundary_faces: 0,
                ghost_geom_max_dev: 0.0,
            });
            continue;
        }
        let mesh = built.expect("no rank refused this ghost width");
        assert_eq!(
            mesh.dims(),
            extent,
            "local extent disagrees with the partition arithmetic"
        );
        assert_eq!(
            mesh.halo_periodicity(),
            periodicity,
            "mesh built with the wrong periodicity"
        );
        // The guard a periodic consumer calls at setup. It must accept the plan
        // the mesh just built, for the axes the plan claims.
        mesh.halo_plan()
            .require_periodic_coverage(periodicity.axes, "bench_periodic_halo");
        if topology.covers_diagonals() {
            mesh.halo_plan()
                .require_diagonal_coverage("bench_periodic_halo's 27-point relaxation");
        }
        // No link may be to this rank: a self-owned block is a local copy.
        for l in &mesh.halo_plan().links {
            assert_ne!(
                l.rank,
                comm.rank(),
                "a plan link addresses this rank itself"
            );
        }

        let mut reg = FieldRegistry::new();
        reg.register(Probe::default());
        reg.resize_all(mesh.n_cells_total());

        let geom =
            HaloGeometry::from_mesh(&mesh, offset, global).with_periodicity(periodicity.axes);
        let global_of = |raw: [usize; 3]| geom.global_of(raw);
        let wrap_ghosts = wrap_owned_ghosts(&mesh, &geom, periodicity);

        {
            let mut p = reg.get_mut::<Probe>().expect("Probe registered");
            prefill_interior_and_poison(&mesh, |c, cc| match cc {
                Some(cc) => {
                    p.u[c] = analytic_scalar(cc);
                    p.v[c] = analytic_vec3(cc);
                }
                None => {
                    p.u[c] = POISON;
                    p.v[c] = [POISON; 3];
                }
            });
        }

        // A periodic ghost's own centroid is the extrapolated image, *not* the
        // owner's coordinate — reported, not gated, because that is what a
        // periodic ghost must be.
        let mut ghost_geom_max_dev = 0.0f64;
        geom.for_each_ghost(&mesh, &mut |raw, c, g, _class| {
            if let Some(g) = g {
                let mine = mesh.cell_centroid(c);
                let theirs = oracle.centre(g);
                let _ = raw;
                for a in 0..3 {
                    ghost_geom_max_dev = ghost_geom_max_dev.max((mine[a] - theirs[a]).abs());
                }
            }
        });

        halo_exchange_forward_all(mesh.halo_plan(), &reg, comm);

        let tally: GhostTally = {
            let p = reg.get::<Probe>().expect("Probe registered");
            tally_ghosts(
                &mesh,
                &geom,
                |c, g| {
                    let centre = oracle.centre(g);
                    let want = analytic_scalar(centre);
                    let want_v = analytic_vec3(centre);
                    GhostComparison {
                        filled: p.u[c] != POISON,
                        exact: p.u[c] == want && p.v[c] == want_v,
                        abs_err: (p.u[c] - want).abs(),
                    }
                },
                |c| p.u[c] != POISON || p.v[c] != [POISON; 3],
            )
        };

        // The wrap-owned subset, counted separately: the whole-plan tally cannot
        // distinguish "the adjacent-rank links worked" from "the wrap worked".
        let (wrap_exact, wrap_unfilled) = {
            let p = reg.get::<Probe>().expect("Probe registered");
            let mut exact = 0usize;
            let mut unfilled = 0usize;
            geom.for_each_ghost(&mesh, &mut |raw, c, g, class| {
                let mut outside_any = false;
                let mut only_periodic = true;
                for a in 0..3 {
                    let i = raw[a] as i64 - geom.ng as i64 + offset[a] as i64;
                    if i < 0 || i >= global[a] as i64 {
                        outside_any = true;
                        if !periodicity.axis(a) {
                            only_periodic = false;
                        }
                    }
                }
                if !(outside_any && only_periodic) {
                    return;
                }
                // Diagonal wrap ghosts are only claimed by a corner-complete
                // plan; on a face-only plan they are expected to be unfilled, so
                // they are counted but not required exact (see the gate in
                // sweep.py, which branches on the topology exactly as the
                // face/edge/corner totals do).
                let claimed = class.reachable_by_face_only() || topology.covers_diagonals();
                let g = g.expect("a wrap-owned ghost has an owner");
                let centre = oracle.centre(g);
                if p.u[c] == POISON {
                    unfilled += 1;
                } else if claimed
                    && p.u[c] == analytic_scalar(centre)
                    && p.v[c] == analytic_vec3(centre)
                {
                    exact += 1;
                }
            });
            (exact, unfilled)
        };

        let mut boundary_faces = 0usize;
        mesh.for_each_face(&mut |f| {
            if f.patch.is_some() {
                boundary_faces += 1;
            }
        });

        let mut res = HaloResult {
            ng,
            topology,
            periodicity,
            refused: false,
            expected_refusal: false,
            stretched: stretch_y,
            decomp,
            min_local_extent: min_local,
            widest_legal: thinnest,
            at_widest: thinnest > 0 && ng == thinnest,
            n_links: mesh.halo_plan().links.len(),
            n_local_copies: mesh.halo_plan().local_copies.len(),
            wrap_ghosts,
            wrap_exact,
            wrap_unfilled,
            face_ghosts: tally.counts.face_ghosts,
            face_exact: tally.counts.face_exact,
            face_unfilled: tally.counts.face_unfilled,
            edge_ghosts: tally.counts.edge_ghosts,
            edge_filled: tally.counts.edge_filled,
            edge_exact: tally.counts.edge_exact,
            corner_ghosts: tally.counts.corner_ghosts,
            corner_filled: tally.counts.corner_filled,
            corner_exact: tally.counts.corner_exact,
            forward_max_err: tally.face_max_abs_err,
            outside_writes: tally.counts.outside_writes,
            reverse_mismatch: 0,
            boundary_faces,
            ghost_geom_max_dev,
        };

        // Reverse exchange across the wrap: set `r` from the global oracle
        // everywhere (so a wrapped ghost holds its *owner's* value, which is what
        // it would hold after a forward exchange), then require each interior
        // cell to have accumulated one contribution per block that sends to it —
        // cross-rank links first, in link order, then the self-owned periodic
        // copies, in their order. The expected value is built with the identical
        // floating-point operation sequence, so the comparison stays exact.
        {
            let mut p = reg.get_mut::<Probe>().expect("Probe registered");
            let total = mesh.total_dims();
            for ir in 0..total[0] {
                for jr in 0..total[1] {
                    for kr in 0..total[2] {
                        let c = mesh.idx_raw(ir, jr, kr);
                        p.r[c] = match global_of([ir, jr, kr]) {
                            Some(g) => analytic_scalar(oracle.centre(g)),
                            None => 0.0,
                        };
                    }
                }
            }
        }
        let oracle_at = |c: usize| -> f64 {
            let (ir, jr, kr) = raw_of(&mesh, c);
            match global_of([ir, jr, kr]) {
                Some(g) => analytic_scalar(oracle.centre(g)),
                None => 0.0,
            }
        };
        let mut expect_r: Vec<f64> = (0..mesh.n_cells_total()).map(oracle_at).collect();
        for link in &mesh.halo_plan().links {
            for &c in &link.send_cells {
                expect_r[c] += oracle_at(c);
            }
        }
        for lc in &mesh.halo_plan().local_copies {
            for (&src, &dst) in lc.src_cells.iter().zip(lc.dst_cells.iter()) {
                expect_r[src] += oracle_at(dst);
            }
        }
        halo_exchange_reverse_all(mesh.halo_plan(), &reg, comm);
        {
            let p = reg.get::<Probe>().expect("Probe registered");
            for (c, &want) in expect_r.iter().enumerate() {
                if mesh.is_local_cell(c) && p.r[c] != want {
                    res.reverse_mismatch += 1;
                }
            }
        }

        out.push(res);
    }
    out
}

// ───────────────────────── mode: relax ─────────────────────────

/// One step of a 27-point relaxation with a **fixed** neighbour-offset table.
///
/// Determinism is the caller's job, not the halo's: floating-point addition is
/// not associative, so an accumulation order that depended on the local index
/// range would make the digest move for a correct reason and the gate useless.
/// The `(di,dj,dk)` table below is traversed in the same order on every rank and
/// at every decomposition, and the weights are exact binary fractions.
fn relax_step(mesh: &UniformMesh, u: &[f64], out: &mut [f64], coef: f64) {
    let n = mesh.dims();
    let ng = mesh.n_ghost();
    out.copy_from_slice(u);
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let mut acc = 0.0f64;
                for di in -1i64..=1 {
                    for dj in -1i64..=1 {
                        for dk in -1i64..=1 {
                            if di == 0 && dj == 0 && dk == 0 {
                                continue;
                            }
                            // 1, 1/2, 1/4 by distance class: exact in binary.
                            let w = match di.abs() + dj.abs() + dk.abs() {
                                1 => 1.0,
                                2 => 0.5,
                                _ => 0.25,
                            };
                            let nb = mesh.idx_raw(
                                (i as i64 + di + ng as i64) as usize,
                                (j as i64 + dj + ng as i64) as usize,
                                (k as i64 + dk + ng as i64) as usize,
                            );
                            acc += w * (u[nb] - u[c]);
                        }
                    }
                }
                out[c] = u[c] + coef * acc;
            }
        }
    }
}

struct RelaxResult {
    decomp: [i32; 3],
    steps: usize,
    periodicity: HaloPeriodicity,
    summary: GlobalFieldSummary,
    /// The gathered global field itself, so `sweep.py` can diff two
    /// decompositions cell by cell rather than only comparing digests.
    gathered: Vec<f64>,
}

fn run_relax(
    base: &UniformMeshConfig,
    case: &RelaxCase,
    comm: &MpiCommBackend,
    forced: Option<[i32; 3]>,
    periodicity: HaloPeriodicity,
    stretch_y: bool,
    stretch_ratio: f64,
) -> Option<RelaxResult> {
    let size = comm.size();
    let rank = comm.rank();
    let global = [base.nx, base.ny, base.nz];
    let decomp = forced.unwrap_or_else(|| {
        factor_decomposition(size, global).expect("rank count must decompose over this grid")
    });
    assert_eq!(
        decomp[0] * decomp[1] * decomp[2],
        size,
        "decomposition must cover every rank"
    );
    let pos = rank_position(rank, decomp);
    let (extent, offset) = extent_offset(global, decomp, pos);

    let mut cfg = base.clone();
    if stretch_y {
        cfg = cfg.geometric_y_edges(stretch_ratio);
    }
    let oracle = CellOracle::new(&cfg);
    let mesh = UniformMesh::try_from_config_decomposed_periodic(
        &cfg,
        decomp,
        pos,
        HaloTopology::Full26,
        periodicity,
    )
    .unwrap_or_else(|e| panic!("rank {rank}: {e}"));
    mesh.halo_plan()
        .require_diagonal_coverage("bench_periodic_halo's 27-point relaxation");
    assert_eq!(
        mesh.dims(),
        extent,
        "local extent disagrees with the partition arithmetic"
    );
    assert!(
        case.coef * 14.0 < 1.0,
        "configured coef is unstable: {}",
        case.coef * 14.0
    );

    let mut reg = FieldRegistry::new();
    reg.register(Relaxed::default());
    reg.resize_all(mesh.n_cells_total());

    let n_total = mesh.n_cells_total();
    let mut scratch = vec![0.0f64; n_total];
    {
        let mut f = reg.get_mut::<Relaxed>().expect("Relaxed registered");
        // Ghosts start at zero, not at poison: with the wrap off they are *never*
        // written, and that is the control's whole point — the field then relaxes
        // against zeros at the domain edge instead of against its periodic image.
        for c in 0..n_total {
            f.u[c] = 0.0;
        }
        let n = mesh.dims();
        let ng = mesh.n_ghost();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    let g = [offset[0] + i, offset[1] + j, offset[2] + k];
                    f.u[mesh.idx_raw(i + ng, j + ng, k + ng)] = analytic_scalar(oracle.centre(g));
                }
            }
        }
    }

    for _ in 0..case.steps {
        halo_exchange_forward_all(mesh.halo_plan(), &reg, comm);
        let mut f = reg.get_mut::<Relaxed>().expect("Relaxed registered");
        relax_step(&mesh, &f.u, &mut scratch, case.coef);
        let n = mesh.dims();
        let ng = mesh.n_ghost();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    f.u[c] = scratch[c];
                }
            }
        }
    }

    let gathered = {
        let f = reg.get::<Relaxed>().expect("Relaxed registered");
        gather_cells_to_root(&mesh, offset, global, |c| f.u[c], comm)
    };
    let gathered = gathered?;
    let summary = GlobalFieldSummary::of(&gathered);
    Some(RelaxResult {
        decomp,
        steps: case.steps,
        periodicity,
        summary,
        gathered,
    })
}

// ───────────────────────── main ─────────────────────────

fn usage() -> ! {
    eprintln!(
        "usage: bench_periodic_halo <halo|relax> <config.toml> [--decomp a,b,c] \
         [--periodic none|x|y|z|xy|xz|all] [--topology face_only|full26] [--stretch-y] \
         [--steps N] [--out PATH]"
    );
    process::exit(64)
}

#[allow(clippy::too_many_lines)]
fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        usage();
    }
    let mode = args[1].clone();
    let path = args[2].clone();
    let mut forced: Option<[i32; 3]> = None;
    let mut steps_override: Option<usize> = None;
    let mut out_path: Option<String> = None;
    let mut stretch_y = false;
    let mut topology = HaloTopology::Full26;
    let mut periodicity = HaloPeriodicity::ALL;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--decomp" => {
                forced = Some(parse_decomp(&args[i + 1]));
                i += 2;
            }
            "--periodic" => {
                periodicity = parse_periodic(&args[i + 1]);
                i += 2;
            }
            "--topology" => {
                topology = match args[i + 1].as_str() {
                    "face_only" => HaloTopology::FaceOnly,
                    "full26" => HaloTopology::Full26,
                    other => {
                        eprintln!("--topology must be face_only or full26, got {other}");
                        usage();
                    }
                };
                i += 2;
            }
            "--steps" => {
                steps_override = Some(args[i + 1].parse().expect("--steps N"));
                i += 2;
            }
            "--out" => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--stretch-y" => {
                stretch_y = true;
                i += 1;
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
            }
        }
    }

    let cfg = Config::from_table(load_toml(&path));
    let grid: UniformMeshConfig = cfg.section("grid");
    let halo: HaloCase = cfg.section("halo");
    let mut relax: RelaxCase = cfg.section("relax");
    if let Some(s) = steps_override {
        relax.steps = s;
    }

    let mut failures = 0usize;

    match mode.as_str() {
        "halo" => {
            let world = get_mpi_world();
            let mut comm = MpiCommBackend::new(world);
            let size = comm.size();
            let rank = comm.rank();
            let global = [grid.nx, grid.ny, grid.nz];
            let decomp = forced.unwrap_or_else(|| {
                factor_decomposition(size, global).expect("rank count must decompose")
            });
            comm.set_processor_grid(decomp, rank_position(rank, decomp));

            let results = run_halo(
                &grid,
                &halo,
                &comm,
                forced,
                topology,
                periodicity,
                stretch_y,
            );
            let n_cases = results.len();
            for r in &results {
                // Whole-communicator reductions, so the printed line is the job's
                // result and not rank 0's slice.
                let red = |v: usize| comm.all_reduce_sum_f64(v as f64) as usize;
                let wrap = red(r.wrap_ghosts);
                let wrap_exact = red(r.wrap_exact);
                let wrap_unfilled = red(r.wrap_unfilled);
                let face = red(r.face_ghosts);
                let face_exact = red(r.face_exact);
                let face_unfilled = red(r.face_unfilled);
                let edge = red(r.edge_ghosts);
                let edge_filled = red(r.edge_filled);
                let edge_exact = red(r.edge_exact);
                let corner = red(r.corner_ghosts);
                let corner_filled = red(r.corner_filled);
                let corner_exact = red(r.corner_exact);
                let outside = red(r.outside_writes);
                let rev_bad = red(r.reverse_mismatch);
                let links = red(r.n_links);
                let copies = red(r.n_local_copies);
                let bfaces = red(r.boundary_faces);
                let max_err = -comm.all_reduce_min_f64(-r.forward_max_err);
                let geom = -comm.all_reduce_min_f64(-r.ghost_geom_max_dev);
                let min_ext = comm.all_reduce_min_f64(r.min_local_extent as f64) as usize;
                let widest = comm.all_reduce_min_f64(r.widest_legal as f64) as usize;
                let at_widest = comm.all_reduce_sum_f64(f64::from(r.at_widest)) as i32 == size;
                let refused = red(usize::from(r.refused));
                let refusal_expected = red(usize::from(r.expected_refusal));

                let diagonals = r.topology.covers_diagonals();
                let ok = if refused > 0 || refusal_expected > 0 {
                    refused == refusal_expected
                } else {
                    let faces_ok = face_exact == face && face_unfilled == 0;
                    let diag_ok = if diagonals {
                        edge_exact == edge && corner_exact == corner
                    } else {
                        edge_filled == 0 && corner_filled == 0
                    };
                    // The wrap's own subset. On a face-only plan only the face
                    // class of wrap ghosts is claimed, so the exact count is
                    // compared against the claimed ones rather than against all.
                    let wrap_ok = if diagonals {
                        wrap_exact == wrap && wrap_unfilled == 0
                    } else {
                        wrap_exact + wrap_unfilled == wrap
                    };
                    faces_ok && diag_ok && wrap_ok && outside == 0 && rev_bad == 0 && max_err == 0.0
                };
                if !ok {
                    failures += 1;
                }
                if rank == 0 {
                    println!(
                        "PERIODIC ranks={size} decomp={},{},{} ng={} topology={} periodic={} \
                         stretch_y={} min_extent={min_ext} widest_legal={widest} \
                         at_widest={at_widest} refused={refused} \
                         refusal_expected={refusal_expected} links={links} \
                         local_copies={copies} boundary_faces={bfaces} wrap_ghosts={wrap} \
                         wrap_exact={wrap_exact} wrap_unfilled={wrap_unfilled} \
                         face_ghosts={face} face_exact={face_exact} \
                         face_unfilled={face_unfilled} edge_ghosts={edge} \
                         edge_filled={edge_filled} edge_exact={edge_exact} \
                         corner_ghosts={corner} corner_filled={corner_filled} \
                         corner_exact={corner_exact} outside_writes={outside} \
                         reverse_mismatch={rev_bad} forward_max_err={:.6e} \
                         ghost_geom_max_dev={:.6e} status={}",
                        r.decomp[0],
                        r.decomp[1],
                        r.decomp[2],
                        r.ng,
                        if diagonals { "full26" } else { "face_only" },
                        periodic_name(r.periodicity),
                        r.stretched,
                        max_err,
                        geom,
                        if ok { "PASS" } else { "FAIL" }
                    );
                }
            }
            if rank == 0 {
                println!("RESULT mode=halo ranks={size} cases={n_cases} failures={failures}");
            }
            finalize_mpi();
        }
        "relax" => {
            let world = get_mpi_world();
            let mut comm = MpiCommBackend::new(world);
            let size = comm.size();
            let rank = comm.rank();
            let global = [grid.nx, grid.ny, grid.nz];
            let decomp = forced.unwrap_or_else(|| {
                factor_decomposition(size, global).expect("rank count must decompose")
            });
            comm.set_processor_grid(decomp, rank_position(rank, decomp));

            let res = run_relax(
                &grid,
                &relax,
                &comm,
                forced,
                periodicity,
                stretch_y,
                halo.stretch_ratio,
            );
            if let Some(r) = res {
                if rank != 0 {
                    eprintln!("gather returned a field on rank {rank}, expected rank 0 only");
                    failures += 1;
                }
                println!(
                    "RELAX ranks={size} decomp={},{},{} steps={} periodic={} stretch_y={} \
                     cells={} digest={:016x} sum={:.17e} min={:.17e} max={:.17e}",
                    r.decomp[0],
                    r.decomp[1],
                    r.decomp[2],
                    r.steps,
                    periodic_name(r.periodicity),
                    stretch_y,
                    r.gathered.len(),
                    r.summary.digest,
                    r.summary.sum,
                    r.summary.min,
                    r.summary.max,
                );
                if let Some(p) = &out_path {
                    // Raw little-endian f64 of the gathered global field, so
                    // sweep.py can diff two decompositions cell by cell and not
                    // only compare digests.
                    let mut bytes = Vec::with_capacity(r.gathered.len() * 8);
                    for v in &r.gathered {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    fs::write(p, &bytes).unwrap_or_else(|e| panic!("writing {p}: {e}"));
                }
                println!("RESULT mode=relax ranks={size} failures={failures}");
            } else if rank == 0 {
                eprintln!("gather returned nothing on rank 0");
                failures += 1;
                println!("RESULT mode=relax ranks={size} failures={failures}");
            }
            finalize_mpi();
        }
        other => {
            eprintln!("unknown mode: {other}");
            usage();
        }
    }

    if failures > 0 {
        process::exit(1);
    }
}
