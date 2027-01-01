//! `bench_p4est_mpi` — the multi-rank gate for the `field_p4est` forest mesh.
//!
//! One binary, one `P4EST_MPI ...` line per rank, run at every rung of a rank
//! ladder by `sweep.py`. It checks two different things that used to live in two
//! different places and at two rank counts between them:
//!
//! 1. **Ghost / mirror bookkeeping and plan shape** — moved here verbatim in
//!    substance from `crates/field_p4est/tests/mpi_two_rank.rs`, which was a
//!    `harness = false` crate test gated by a python script *next to it*. The
//!    script existed, passed, and was run by nothing: CI discovers gates from
//!    the `[gate]` block of `examples/*/bench.toml`, and a crate test has no
//!    `bench.toml`. So the defect it closes could come back silently. It is an
//!    `examples/bench_<name>/` benchmark now, discovered by the same
//!    `tools/registry.py gates` step as every other gate in this repo.
//! 2. **Value exchange** — that `halo_exchange_forward`,
//!    `halo_exchange_forward_all` and `halo_exchange_reverse_all` move the
//!    *right numbers* on a forest mesh, not merely that the plan has a
//!    plausible shape. Owned cells are filled from a rank-independent analytic
//!    function of cell centroid; every received ghost must then equal its
//!    owner's value, and the reverse accumulation must equal the owner's own
//!    value plus one contribution per link that mirrors it.
//!
//! # Why this binary owns `main` (and why that is not incidental)
//!
//! `ForestGrid::new` → `amr_init` calls `MPI_Init` when nothing else has, and
//! `amr_finalize` then owns the matching `MPI_Finalize` (`csrc/shim.c`). libtest
//! owns `main` in a `#[test]` binary, runs its tests on a thread pool in an
//! unspecified order, and ends the process itself — so no `#[test]` function
//! can be the last thing that runs, and nothing in a libtest binary from
//! `field_p4est` ever reaches `field_p4est::finalize()`.
//!
//! Measured consequence, on linux-x86_64 and macos-arm64-b on 2026-12-05: a libtest
//! binary from that crate under `mpirun -np 2` passes every assertion on every
//! rank and `mpirun` still exits **1**, because OpenMPI's `prterun` reports
//! that the processes "called MPI_Init ... but exited without calling
//! MPI_Finalize". Any CI step or sweep that gates on `mpirun`'s exit code
//! therefore reads green tests as a failure — which is exactly what a gate must
//! not do. A plain `[[bin]]` has no such problem: it owns `main`, so it can run
//! the checks, finalize on **every** rank, and only then exit 0. `sweep.py`
//! gates `mpirun`'s exit code at every rung, which is what keeps that true.
//!
//! # Failure policy, and why it is not "finalize, then exit non-zero"
//!
//! `MPI_Finalize` is collective, and so are the halo exchanges below. A rank
//! that abandoned a check part-way may have skipped collectives its peers are
//! still inside, so finalising — or exchanging — after a failure can **deadlock**
//! instead of failing. Every check therefore runs to completion and records its
//! complaints in a list; a non-empty list prints `status=FAIL` and exits 101
//! *without* finalising, so `mpirun` tears the job down promptly. The ugly
//! `prterun` message is then the correct signal rather than a false one.
//!
//! # What is gated where
//!
//! The per-rank quantities on the `P4EST_MPI` line (local leaf count, local
//! volume, ghost/mirror counts, the value-exchange error maxima and mismatch
//! counts) are summed or maximised by `sweep.py`, across the whole ladder, and
//! gated there. Nothing in this file decides the benchmark's verdict on its own
//! beyond its own per-rank `status=`; see `README.md` for the bands.

// Explicit axis indexing (`for d in 0..3`) reads clearest for the per-cell
// area-normal sum, exactly as in `crates/field_p4est/tests/forest_mesh.rs`.
#![allow(clippy::needless_range_loop)]

use field_core::{
    halo_exchange_forward, halo_exchange_forward_all, halo_exchange_reverse_all, AdaptiveMesh,
    FieldData, FieldRegistry, FvMesh, Vec3,
};
use field_p4est::{ForestGrid, ForestLayout, ForestMesh, ForestPartitionDirectory};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};
use std::process;

/// Volume of the layout below: `1 × 1 × 0.25`. The leaf volumes must sum to it.
const DOMAIN_VOLUME: f64 = 0.25;

/// What a ghost cell holds *before* the exchange. Far outside the analytic
/// function's range, so "this ghost was written by the exchange" and "this ghost
/// holds the right value" are two separate, separately-counted facts: a gate
/// that only compared values would pass if the prefill happened to be right.
const POISON: f64 = -9.876_543_21e30;

/// Band on the forward ghost value error, and on the reverse accumulated sum.
///
/// Stated as round-off (the analytic field is O(10) over this domain, so 1e-13
/// absolute is ~1e-14 relative) because "a halo moved the right number" is a
/// round-off claim, not a bitwise one in general. The *measured* value is
/// exactly `0.000e0` on every rung, and the bit-exact column counts below are
/// gated separately — see the note at the `want_*` tables for why that is
/// legitimate here and would not be if the analytic field were evaluated twice.
const FWD_TOL: f64 = 1.0e-13;
/// Band on the reverse accumulation error. Same reasoning as [`FWD_TOL`].
const REV_TOL: f64 = 1.0e-13;

/// 4×4×1 brick over `[0,1]×[0,1]×[0,0.25]`: tree extent 0.25 on every axis, so
/// cells stay isotropic at every level. `min_level = 1` gives 128 base leaves,
/// refined to level 3 at the centre for 2256 leaves — enough that an 8-way
/// partition still gives every rank a non-trivial seam.
///
/// Fixed in code, with no `config.toml`: a gate whose forest can be tuned from
/// outside is a gate that can be tuned until it passes.
fn layout() -> ForestLayout {
    ForestLayout {
        trees_x: 4,
        trees_y: 4,
        trees_z: 1,
        xmin: 0.0,
        xmax: 1.0,
        ymin: 0.0,
        ymax: 1.0,
        zmin: 0.0,
        zmax: 0.25,
        min_level: 1,
    }
}

/// Refine towards the domain centre, so the seam between any two ranks crosses
/// cells of more than one level.
fn refine_criterion(cx: f64, cy: f64, cz: f64, _h: f64) -> bool {
    ((cx - 0.5).powi(2) + (cy - 0.5).powi(2) + (cz - 0.125).powi(2)).sqrt() < 0.30
}

// ───────────────────────── the analytic field ─────────────────────────
//
// Rank-independent by construction: a function of the cell centroid and nothing
// else — no rank, no local index, no cell count. So the value a ghost *must*
// hold is computable on the receiving rank without asking the owner, which is
// what makes the forward check a real check rather than a tautology.
//
// Deliberately non-symmetric and deliberately not separable (the cross terms):
// a permuted-but-same-length `send_cells`/`recv_cells` pairing passes the size
// assertions inside `exchange_batch` and delivers wrong-neighbour values
// silently, and only a field that distinguishes the cells can catch it. The
// `ghost_spread` reported below is the evidence that it does distinguish them.
//
// Plain `+`/`-`/`*` on f64 only: the same operations in the same order on every
// rank, so owner and ghost agree bit-for-bit and the measured error is a real
// zero rather than a tolerance.

/// Scalar column (`Solo::s` and `Probe::u`).
fn analytic_scalar(p: Vec3) -> f64 {
    1.0 + 2.0 * p[0] - 3.0 * p[1] + 5.0 * p[2] + 11.0 * p[0] * p[1] - 13.0 * p[1] * p[2]
        + 17.0 * p[2] * p[0]
}

/// Vector column (`Probe::v`): three different functions, so a component-order
/// mix-up inside the interleaved registry payload cannot cancel out.
fn analytic_vec3(p: Vec3) -> [f64; 3] {
    [
        7.0 - 1.5 * p[0] + 0.25 * p[1] * p[1],
        -4.0 + 3.5 * p[1] - 0.75 * p[2] * p[0],
        9.0 + 6.25 * p[2] - 2.5 * p[0] * p[1] * p[2],
    ]
}

/// Reverse column (`Probe::r`). Separate from the forward ones so a reverse
/// exchange that accidentally moved the forward payload would be visible.
fn analytic_reverse(p: Vec3) -> f64 {
    0.5 + 4.0 * p[0] * p[0] - 6.0 * p[1] + 8.0 * p[2] * p[2]
}

// ───────────────────────── field stores ─────────────────────────

/// Single-store forward path: what [`halo_exchange_forward`] takes.
#[derive(FieldData, Default)]
struct Solo {
    #[forward]
    s: Vec<f64>,
}

/// Registry path: an interleaved multi-store, multi-component payload for
/// [`halo_exchange_forward_all`], plus the reverse-only accumulator for
/// [`halo_exchange_reverse_all`]. Four `f64` per cell forward, one reverse.
#[derive(FieldData, Default)]
struct Probe {
    #[forward]
    u: Vec<f64>,
    #[forward]
    v: Vec<[f64; 3]>,
    #[reverse]
    r: Vec<f64>,
}

/// The `proc` that owns ghost-layer entry `gi`, from p4est's `proc_offsets`.
fn ghost_owner(offsets: &[i32], gi: usize) -> Option<usize> {
    (0..offsets.len().saturating_sub(1))
        .find(|&p| (offsets[p] as usize..offsets[p + 1] as usize).contains(&gi))
}

fn check_split_faces(comm: &dyn CommBackend, bad: &mut Vec<String>) {
    let mut grid = ForestGrid::new(ForestLayout {
        trees_x: 3,
        trees_y: 1,
        trees_z: 1,
        xmax: 3.0,
        zmax: 1.0,
        min_level: 0,
        ..layout()
    })
    .expect("split-face forest");
    grid.refine(1, |x, _, _, _| x == 1.5);
    let mesh = ForestMesh::new(grid);
    // The middle tree has four quarter-area contacts on each of its two x ends.
    let slots: [_; 8] = std::array::from_fn(|i| {
        let (x, sign) = if i < 4 { (1.0, 1.0) } else { (2.0, -1.0) };
        let y = if i & 2 == 0 { 0.25 } else { 0.75 };
        let z = if i & 1 == 0 { 0.25 } else { 0.75 };
        let coarse = [x - sign * 0.5, 0.5, 0.5];
        let fine = [x + sign * 0.25, y, z];
        ([coarse, fine], [x, y, z], [sign * 0.25, 0.0, 0.0])
    });
    let expected = slots.map(|(cells, _, _)| {
        cells.map(|center| (0..mesh.n_local_cells()).find(|&c| mesh.cell_centroid(c) == center))
    });
    let mut visits = [[0; 2]; 8];
    let mut records = 0;
    let mut reflux = std::collections::HashSet::new();
    mesh.for_each_coarse_fine_face(&mut |cf| {
        records += 1;
        let cells = [cf.coarse, cf.fine];
        let centers = cells.map(|c| mesh.cell_centroid(c));
        let Some(slot) = slots.iter().position(|s| s.0 == centers) else {
            bad.push(format!("unexpected reflux endpoints {centers:?}"));
            return;
        };
        let local = cells.map(|c| mesh.is_local_cell(c).then_some(c));
        if local == [None, None]
            || local != expected[slot]
            || mesh.cell_level(cf.coarse) != 0
            || mesh.cell_level(cf.fine) != 1
            || cf.centroid != slots[slot].1
            || cf.area_normal != slots[slot].2
        {
            bad.push(format!("invalid reflux slot {slot}: normal={:?}", cf.area_normal));
        }
        for (side, cell) in local.iter().enumerate() {
            visits[slot][side] += usize::from(cell.is_some());
        }
        if !reflux.insert((cf.coarse, cf.fine)) {
            bad.push(format!("duplicate reflux slot {slot}"));
        }
    });

    let mut flux = [0.0; 2];
    let mut geometry_bad = 0;
    let mut reflux_bad = 0;
    mesh.for_each_face(&mut |f| {
        if f.patch.is_some() || mesh.cell_level(f.owner) == mesh.cell_level(f.other) {
            return;
        }
        let coarse_owner = mesh.cell_level(f.owner) < mesh.cell_level(f.other);
        let (c, h) = if coarse_owner { (f.owner, f.other) } else { (f.other, f.owner) };
        let centers = [mesh.cell_centroid(c), mesh.cell_centroid(h)];
        let Some(&(_, centroid, normal)) = slots.iter().find(|s| s.0 == centers) else {
            geometry_bad += 1;
            return;
        };
        let outward = if coarse_owner { normal } else { normal.map(|v| -v) };
        if !mesh.is_local_cell(f.owner) || f.centroid != centroid || f.area_normal != outward {
            geometry_bad += 1;
        }
        if !reflux.remove(&(c, h)) {
            reflux_bad += 1;
        }
        let q = f.area_normal[0] * f.centroid[0].powi(2);
        let owner = usize::from(!coarse_owner);
        flux[owner] += q;
        if mesh.is_local_cell(f.other) {
            flux[1 - owner] -= q;
        }
    });
    if geometry_bad + reflux_bad + reflux.len() != 0 {
        bad.push(format!("geometry_bad={geometry_bad} reflux_bad={reflux_bad} extra={}", reflux.len()));
    }
    for (slot, sides) in visits.iter().enumerate() {
        for (side, &count) in sides.iter().enumerate() {
            let global = comm.all_reduce_sum_f64(count as f64);
            if count != usize::from(expected[slot][side].is_some()) || global != 1.0 {
                bad.push(format!("subface {slot} side {side} not visited exactly once"));
            }
        }
    }
    let split = comm.all_reduce_sum_f64(mesh.cross_rank_refinement_faces() as f64);
    let records = comm.all_reduce_sum_f64(records as f64);
    let totals = flux.map(|v| comm.all_reduce_sum_f64(v));
    // Serial integral of x² over the two unit squares: 1² - 2².
    if split % 2.0 != 0.0
        || records - split / 2.0 != slots.len() as f64
        || (comm.size() > 1 && split == 0.0)
        || totals != [-3.0, 3.0]
    {
        bad.push(format!("records={records} split incidences={split} flux={totals:?}"));
    }
    if comm.rank() == 0 {
        println!("FACE_CHECK records={records} split_incidences={split} flux={totals:?}");
    }
}

fn main() {
    let mut bad: Vec<String> = Vec::new();

    // grass_mpi takes MPI first, so `amr_init` sees an initialized MPI and does
    // not claim ownership of it (`csrc/shim.c`). Teardown is then
    // `finalize()` (sc + p4est) followed by `finalize_mpi()`, in that order.
    let comm = MpiCommBackend::new(get_mpi_world());

    check_split_faces(&comm, &mut bad);

    let mut grid = match ForestGrid::new(layout()) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("P4EST_MPI FATAL forest creation failed: {e}");
            process::exit(101);
        }
    };
    grid.refine(3, refine_criterion);

    let size = grid.mpisize();
    let rank = grid.mpirank();
    if rank >= size {
        bad.push(format!("rank {rank} out of range for size {size}"));
    }
    // The forest and the communicator must agree about who we are, or every
    // per-rank number below is attributed to the wrong rank.
    if comm.size() != size as i32 {
        bad.push(format!("comm size {} != forest mpisize {size}", comm.size()));
    }
    if comm.rank() != rank as i32 {
        bad.push(format!("comm rank {} != forest mpirank {rank}", comm.rank()));
    }

    // ── p4est's own ghost / mirror bookkeeping ──────────────────────────────
    let n_local = grid.n_local_leaves();
    let global_leaves = grid.leaf_count();
    if n_local == 0 {
        bad.push("rank owns no leaves; this layout cannot produce an empty rank".into());
    }
    if global_leaves < n_local as i64 {
        bad.push(format!("global leaf count {global_leaves} < local {n_local}"));
    }

    let ghosts = grid.ghosts();
    let recv_off = grid.ghost_proc_offsets();
    if recv_off.len() != size + 1 {
        bad.push(format!("ghost_proc_offsets len {} != size+1 = {}", recv_off.len(), size + 1));
    } else {
        if recv_off[0] != 0 {
            bad.push(format!("ghost_proc_offsets[0] = {} != 0", recv_off[0]));
        }
        if recv_off[size] as usize != ghosts.len() {
            bad.push(format!(
                "ghost_proc_offsets last = {} != ghost count {}",
                recv_off[size],
                ghosts.len()
            ));
        }
        if recv_off.windows(2).any(|w| w[0] > w[1]) {
            bad.push(format!("ghost_proc_offsets not non-decreasing: {recv_off:?}"));
        }
        // A rank never ghosts its own cells.
        if (recv_off[rank + 1] - recv_off[rank]) != 0 {
            bad.push(format!(
                "rank {rank} has {} ghosts attributed to itself",
                recv_off[rank + 1] - recv_off[rank]
            ));
        }
        for gi in 0..ghosts.len() {
            match ghost_owner(&recv_off, gi) {
                Some(p) if p != rank => {}
                Some(p) => bad.push(format!("ghost {gi} attributed to own rank {p}")),
                None => bad.push(format!("ghost {gi} falls outside every proc range")),
            }
        }
    }

    let (send_off, send_locals) = grid.mirror_sends();
    if send_off.len() != size + 1 {
        bad.push(format!("mirror offsets len {} != size+1 = {}", send_off.len(), size + 1));
    } else {
        if send_off[0] != 0 {
            bad.push(format!("mirror offsets[0] = {} != 0", send_off[0]));
        }
        if send_off[size] as usize != send_locals.len() {
            bad.push(format!(
                "mirror offsets last = {} != mirror count {}",
                send_off[size],
                send_locals.len()
            ));
        }
        if send_off.windows(2).any(|w| w[0] > w[1]) {
            bad.push(format!("mirror offsets not non-decreasing: {send_off:?}"));
        }
        if (send_off[rank + 1] - send_off[rank]) != 0 {
            bad.push(format!("rank {rank} would send mirrors to itself"));
        }
    }
    for &li in &send_locals {
        if li < 0 || li as usize >= n_local {
            bad.push(format!("mirror local index {li} outside 0..{n_local}"));
        }
    }

    // Single rank: the whole cross-rank layer must be an exact no-op, so the
    // multi-rank wiring can never perturb the serial path.
    if size == 1 {
        if !ghosts.is_empty() {
            bad.push(format!("size 1 but {} off-rank ghosts", ghosts.len()));
        }
        if recv_off != vec![0, 0] {
            bad.push(format!("size 1 but ghost_proc_offsets = {recv_off:?}"));
        }
        if !send_locals.is_empty() {
            bad.push(format!("size 1 but {} mirror sends", send_locals.len()));
        }
    } else {
        // 128 base leaves refined to level 3 at the centre, split over >1 rank:
        // the forest is 2:1 balanced and contiguous in Morton order, so every
        // rank must both receive and send across its seam.
        if ghosts.is_empty() {
            bad.push("size > 1 but this rank received no ghosts".into());
        }
        if send_locals.is_empty() {
            bad.push("size > 1 but this rank sends no mirrors".into());
        }
    }

    // ── the ownership directory, cross-checked against p4est's own search ───
    //
    // The one invariant the whole directory convention exists for, checked
    // independently on every rank:
    //
    //     owner_rank_at(p) == Some(r)  <=>  rank r's find_leaf_at(p) is Some(_)
    //
    // Checked on every rank, that biconditional also forces rank *agreement*: a
    // rank naming an owner its peers did not name is the rank whose own leaf
    // search contradicts it. `boundary_owners=` on the report line below is
    // additionally compared *between* processes by `sweep.py`, which is the only
    // place a cross-rank comparison can happen in a binary that holds no MPI
    // binding of its own.
    //
    // Three probe groups, all gated, and the reason there are three.
    //
    //   * **Leaf-interior probes.** Every coordinate is an *odd* multiple of
    //     1/64. The finest leaf on this forest is 1/32 on a side (tree extent
    //     1/4, level 3) and every coarser leaf is a multiple of that, so an odd
    //     multiple of 1/64 is a half-cell offset from every leaf boundary at
    //     every level — it cannot land on a face, an edge or a corner however
    //     p4est refines or cuts. These probe the common case.
    //   * **Leaf corners, faces and edges**, which is where a containment rule
    //     that is half-open on one side and closed on the other shows up. These
    //     are the 14 domain corners and face centres carried over from
    //     `crates/field_p4est/tests/mpi_two_rank.rs` (which this example
    //     replaces), plus `[0.5, 0.5, 0.125]` — the domain centre, a corner
    //     shared by eight level-3 leaves.
    //   * **Outside the domain**, which must be `None` on every rank.
    //
    // History, because the predecessor of this file recorded the opposite and
    // was right at the time. On the base this benchmark was first written
    // against, `owner_rank_at` used a *closed* containment rule while
    // `find_leaf_at` used a half-open one, so the two disagreed on the closed
    // upper boundary (`owner_rank_at([1.0, 1.0, 0.25])` answered `Some(rank)`
    // on whichever rank asked, while `find_leaf_at` answered `None`
    // everywhere), and at `np = 4, 6, 8` they disagreed about *which* rank owns
    // the interior leaf corner `[0.5, 0.5, 0.125]`. Both were then left
    // un-gated here as defects this benchmark does not own. `main` has since
    // fixed exactly that, in `crates/field_p4est/csrc/shim.c`
    // (`partition_point_owner_cb` now uses `[qlo, qhi)` on every axis, "which
    // is what makes `amr_forest_owner_rank` and `amr_forest_search_point`
    // answer about the same cell"), so the probes are gated again — and now
    // over the whole ladder rather than at `np = 1, 2` only, which is where the
    // interior-corner split lived and why two rank counts never saw it.
    const INTERIOR_PROBES: [[f64; 3]; 5] = [
        [7.0 / 64.0, 7.0 / 64.0, 3.0 / 64.0],
        [23.0 / 64.0, 41.0 / 64.0, 13.0 / 64.0],
        [33.0 / 64.0, 31.0 / 64.0, 9.0 / 64.0],
        [57.0 / 64.0, 23.0 / 64.0, 5.0 / 64.0],
        [61.0 / 64.0, 61.0 / 64.0, 11.0 / 64.0],
    ];
    for point in INTERIOR_PROBES {
        let owner = match grid.owner_rank_at(point) {
            Some(o) => o,
            None => {
                bad.push(format!("in-domain point {point:?} has no owner"));
                continue;
            }
        };
        if !(0..size as i32).contains(&owner) {
            bad.push(format!("owner {owner} of {point:?} outside 0..{size}"));
        }
        let found_locally = grid.find_leaf_at(point[0], point[1], point[2]).is_some();
        if found_locally != (owner == rank as i32) {
            bad.push(format!(
                "global owner {owner} disagrees with local leaf search ({found_locally}) at {point:?} on rank {rank}"
            ));
        }
    }
    // Outside the domain is `None` on every rank, which *is* rank-consistent.
    for point in [[-0.01, 0.5, 0.125], [0.5, 1.01, 0.125], [0.5, 0.5, -0.01]] {
        if let Some(o) = grid.owner_rank_at(point) {
            bad.push(format!("out-of-domain point {point:?} claims owner {o}"));
        }
    }

    // Eight corners of [0,1]x[0,1]x[0,0.25], the six face centres, and the
    // domain centre -- an interior corner shared by eight level-3 leaves, which
    // is the probe that the np = 1, 2 predecessor of this gate could not reach.
    const BOUNDARY_PROBES: [[f64; 3]; 15] = [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.25],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.25],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.25],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 0.25],
        [0.0, 0.5, 0.125],
        [1.0, 0.5, 0.125],
        [0.5, 0.0, 0.125],
        [0.5, 1.0, 0.125],
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.25],
        [0.5, 0.5, 0.125],
    ];
    /// `true` when any coordinate is on the domain's upper boundary. Leaves are
    /// half-open on every axis, so such a point lies in no leaf and must answer
    /// `None` on every rank; the lower boundary is included and must not.
    fn on_upper_boundary(point: [f64; 3]) -> bool {
        const HI: [f64; 3] = [1.0, 1.0, 0.25];
        (0..3).any(|axis| point[axis] == HI[axis])
    }

    // A quarter of the finest cell: clears float wobble at the boundary without
    // leaving the cell that abuts it.
    let eps = 0.25 * grid.cell_size_at_level(3);
    if !eps.is_finite() || eps <= 0.0 {
        bad.push(format!("finest cell size {eps} is not positive"));
    }
    let mut boundary_owners: Vec<String> = Vec::with_capacity(BOUNDARY_PROBES.len());
    for point in BOUNDARY_PROBES {
        let owner = grid.owner_rank_at(point);
        boundary_owners.push(match owner {
            Some(o) => o.to_string(),
            None => "x".to_string(),
        });
        let found_locally = grid.find_leaf_at(point[0], point[1], point[2]).is_some();
        if found_locally != (owner == Some(rank as i32)) {
            bad.push(format!(
                "boundary point {point:?}: owner {owner:?} disagrees with local leaf search ({found_locally}) on rank {rank}"
            ));
        }
        if on_upper_boundary(point) {
            if owner.is_some() {
                bad.push(format!(
                    "upper-boundary point {point:?} claims owner {owner:?}; half-open leaves contain no such point"
                ));
            }
        } else {
            match owner {
                Some(o) if (0..size as i32).contains(&o) => {}
                Some(o) => bad.push(format!("owner {o} of {point:?} outside 0..{size}")),
                None => bad.push(format!(
                    "{point:?} is inside the half-open domain but has no owner"
                )),
            }
        }
        // The cell abutting the boundary is owned, and by the rank whose leaf
        // search finds it -- so the `None` above is a convention, not a hole.
        let mut inside = point;
        for axis in 0..3 {
            if inside[axis] == [1.0, 1.0, 0.25][axis] {
                inside[axis] -= eps;
            }
        }
        match grid.owner_rank_at(inside) {
            Some(o) => {
                if !(0..size as i32).contains(&o) {
                    bad.push(format!("owner {o} of nudged point {inside:?} outside 0..{size}"));
                }
                let found = grid.find_leaf_at(inside[0], inside[1], inside[2]).is_some();
                if found != (o == rank as i32) {
                    bad.push(format!(
                        "nudged point {inside:?} (from {point:?}): owner {o} disagrees with local leaf search ({found}) on rank {rank}"
                    ));
                }
            }
            None => bad.push(format!(
                "nudged-inward point {inside:?} (from {point:?}) has no owner"
            )),
        }
    }
    let boundary_owners = boundary_owners.join(",");


    let directory = ForestPartitionDirectory::new(&grid);
    if directory.role_size() != size as i32 {
        bad.push(format!("directory role_size {} != mpisize {size}", directory.role_size()));
    }
    let all: Vec<i32> = (0..size as i32).collect();
    let whole = field_core::Bounds3::new([0.0, 0.0, 0.0], [1.0, 1.0, 0.25]);
    if directory.overlapping_ranks(whole) != all {
        bad.push(format!(
            "whole-domain support overlaps {:?}, expected {all:?}",
            directory.overlapping_ranks(whole)
        ));
    }

    // ── the FV mesh built on this rank's share of the forest ────────────────
    let mesh = ForestMesh::new(grid);
    if mesh.n_local_cells() != n_local {
        bad.push(format!("mesh n_local_cells {} != forest leaves {n_local}", mesh.n_local_cells()));
    }

    // Geometric closure, per local cell: Σ area-normal = 0. Partition-
    // independent, so it is a real check on every rank.
    let n = mesh.n_cells_total();
    let mut net = vec![[0.0f64; 3]; n];
    mesh.for_each_face(&mut |f| {
        for d in 0..3 {
            net[f.owner][d] -= f.area_normal[d];
            if f.patch.is_none() && mesh.is_local_cell(f.other) {
                net[f.other][d] += f.area_normal[d];
            }
        }
    });
    let mut worst_closure = 0.0f64;
    for c in 0..n {
        if mesh.is_local_cell(c) {
            for d in 0..3 {
                worst_closure = worst_closure.max(net[c][d].abs());
            }
        }
    }
    if worst_closure >= 1e-9 {
        bad.push(format!("worst per-cell closure {worst_closure:.3e} >= 1e-9"));
    }

    let local_volume: f64 = (0..n)
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| mesh.cell_volume(c))
        .sum();
    if !(local_volume > 0.0 && local_volume <= DOMAIN_VOLUME * (1.0 + 1e-12)) {
        bad.push(format!("local volume {local_volume} outside (0, {DOMAIN_VOLUME}]"));
    }

    // The halo plan derived from that ghost layer.
    let plan = mesh.halo_plan();
    if plan.is_serial() != (size == 1) {
        bad.push(format!("halo plan is_serial() = {} at size {size}", plan.is_serial()));
    }
    if !plan.local_copies.is_empty() {
        // A non-periodic p4est plan has no self-owned blocks; if that changes,
        // every expectation below about who writes a ghost changes with it.
        bad.push(format!("p4est plan has {} local copies", plan.local_copies.len()));
    }
    let mut recv_total = 0usize;
    let mut send_total = 0usize;
    let mut asym_links = 0usize;
    let mut peers: Vec<i32> = Vec::new();
    for link in &plan.links {
        if link.rank == rank as i32 || !(0..size as i32).contains(&link.rank) {
            bad.push(format!("halo link to rank {} is not a valid peer of {rank}", link.rank));
        }
        if peers.contains(&link.rank) {
            bad.push(format!("duplicate halo link to rank {}", link.rank));
        }
        peers.push(link.rank);
        // Per-link sizes, tied back to p4est's own per-peer counts rather than
        // to each other.
        //
        // This check used to be `send_cells.len() == recv_cells.len()`, on the
        // belief that p4est's mirror/ghost pairing is per-link symmetric. It is
        // not, and the belief survived only because the check had never run
        // above np = 2. Measured on linux-x86_64, 2026-12-05, job 7440: at
        // np = 6 rank 3's link to rank 0 carries **53 sends and 42 recvs**, and
        // rank 0's link to rank 3 carries the mirror image, 42 and 53. At
        // np = 8 nearly every link is asymmetric. The exchange is still
        // correct — the value checks below are bit-exact at every rung,
        // including those — because `exchange_batch` only needs this rank's
        // send size to equal the *peer's* recv size for the same link, which is
        // what p4est's matched mirror/ghost ordering guarantees. Equality
        // *within* a link was never required and is not a property of a forest:
        // a rank can mirror more cells to a peer than it ghosts back from it,
        // which is exactly what a 2:1-balanced AMR seam cut at a Morton
        // boundary produces.
        //
        // So the real invariant is this one: the plan's per-link counts must be
        // precisely p4est's per-peer ghost and mirror counts. That is strictly
        // stronger than the equality it replaces (it pins both numbers, not
        // their difference) and it is true.
        if let (Some(&g0), Some(&g1)) =
            (recv_off.get(link.rank as usize), recv_off.get(link.rank as usize + 1))
        {
            let want = (g1 - g0) as usize;
            if link.recv_cells.len() != want {
                bad.push(format!(
                    "link to {}: {} recv cells but p4est ghosts {want} from that rank",
                    link.rank,
                    link.recv_cells.len()
                ));
            }
        }
        if let (Some(&m0), Some(&m1)) =
            (send_off.get(link.rank as usize), send_off.get(link.rank as usize + 1))
        {
            let want = (m1 - m0) as usize;
            if link.send_cells.len() != want {
                bad.push(format!(
                    "link to {}: {} send cells but p4est mirrors {want} to that rank",
                    link.rank,
                    link.send_cells.len()
                ));
            }
        }
        if link.send_cells.len() != link.recv_cells.len() {
            asym_links += 1;
        }
        for &c in &link.recv_cells {
            if mesh.is_local_cell(c) {
                bad.push(format!("recv cell {c} on link to {} is a local cell", link.rank));
            }
        }
        for &c in &link.send_cells {
            if !mesh.is_local_cell(c) {
                bad.push(format!("send cell {c} on link to {} is not local", link.rank));
            }
        }
        recv_total += link.recv_cells.len();
        send_total += link.send_cells.len();
    }
    if recv_total != ghosts.len() {
        bad.push(format!("halo recv total {recv_total} != p4est ghost count {}", ghosts.len()));
    }
    if send_total != send_locals.len() {
        bad.push(format!("halo send total {send_total} != p4est mirror count {}", send_locals.len()));
    }
    // ... and no peer p4est names may be missing a link, which the totals above
    // would not catch on their own if two links were merged or one duplicated.
    for p in 0..size {
        let has_traffic = (recv_off.len() == size + 1 && recv_off[p + 1] > recv_off[p])
            || (send_off.len() == size + 1 && send_off[p + 1] > send_off[p]);
        if has_traffic && !peers.contains(&(p as i32)) {
            bad.push(format!("p4est exchanges with rank {p} but the halo plan has no link to it"));
        }
    }

    let (coarse, fine) = mesh.level_counts();
    let mut n_cf = 0usize;
    mesh.for_each_coarse_fine_face(&mut |_| n_cf += 1);
    let cross_rank_faces = mesh.cross_rank_refinement_faces();

    // ─────────────────────── value exchange ───────────────────────
    //
    // Everything above is bookkeeping: shapes, counts, offsets, and whether a
    // seam exists at all. None of it would notice an exchange that moved the
    // wrong cell's number, or no number, as long as the buffer lengths matched.
    //
    // The analytic field is evaluated **once per cell**, here, into three
    // tables indexed by local cell id, covering owned cells and ghosts alike.
    // Everything afterwards reads those tables rather than calling the analytic
    // functions again. That is what makes a bit-exact comparison legitimate: a
    // ghost's centroid is its owner's centroid bit-for-bit, and both ranks pass
    // it through the same single call site, so `want_*[ghost]` on the receiver
    // is the same f64 as `want_*[owner]` on the sender, with no second
    // floating-point evaluation anywhere that an inliner could contract
    // differently.
    let want_s: Vec<f64> = (0..n).map(|c| analytic_scalar(mesh.cell_centroid(c))).collect();
    let want_v: Vec<[f64; 3]> = (0..n).map(|c| analytic_vec3(mesh.cell_centroid(c))).collect();
    let want_r: Vec<f64> = (0..n).map(|c| analytic_reverse(mesh.cell_centroid(c))).collect();

    // (a) single store, `halo_exchange_forward`.
    let mut solo = Solo::default();
    solo.resize(n);
    for c in 0..n {
        solo.s[c] = if mesh.is_local_cell(c) { want_s[c] } else { POISON };
    }
    halo_exchange_forward(plan, &mut solo, &comm);

    // (b) the registry, `halo_exchange_forward_all` — four interleaved f64 per
    //     cell from two stores, which is the path physics actually calls.
    let mut reg = FieldRegistry::new();
    reg.register(Probe::default());
    reg.resize_all(n);
    {
        let mut p = reg.expect_mut::<Probe>("Probe registered");
        for c in 0..n {
            if mesh.is_local_cell(c) {
                p.u[c] = want_s[c];
                p.v[c] = want_v[c];
            } else {
                p.u[c] = POISON;
                p.v[c] = [POISON; 3];
            }
            // Reverse column: set on *every* cell, owned and ghost alike. A
            // ghost's centroid is its owner's centroid, so the contribution the
            // owner must receive back is known here without asking anyone.
            p.r[c] = want_r[c];
        }
    }
    halo_exchange_forward_all(plan, &reg, &comm);

    // (c) the reverse driver, `halo_exchange_reverse_all`: ghost → owner, `+=`.
    //     The expectation is built *before* the call, by replaying the same
    //     additions in the same link order on the same operands, so the
    //     comparison is a floating-point identity and not a tolerance.
    let mut expect_r: Vec<f64> = want_r.clone();
    for link in &plan.links {
        for &c in &link.send_cells {
            expect_r[c] += want_r[c];
        }
    }
    halo_exchange_reverse_all(plan, &reg, &comm);

    // ── what the exchanges must have produced ──────────────────────────────
    let mut fwd_unwritten = 0usize; // ghost columns the exchange never touched
    let mut fwd_err = 0.0f64; // worst |received - owner's value|
    let mut fwd_bitexact = 0usize; // ghost columns matching to the last bit
    let mut fwd_checked = 0usize;
    let mut ghost_min = f64::INFINITY; // discriminating power of the analytic
    let mut ghost_max = f64::NEG_INFINITY; // field over the ghosts actually sent
    {
        let p = reg.expect::<Probe>("Probe registered");
        for link in &plan.links {
            for &c in &link.recv_cells {
                ghost_min = ghost_min.min(want_s[c]);
                ghost_max = ghost_max.max(want_s[c]);
                // Five columns per ghost: Solo::s, Probe::u, Probe::v[0..3].
                let got = [solo.s[c], p.u[c], p.v[c][0], p.v[c][1], p.v[c][2]];
                let want = [want_s[c], want_s[c], want_v[c][0], want_v[c][1], want_v[c][2]];
                for k in 0..5 {
                    if got[k] == POISON {
                        fwd_unwritten += 1;
                    }
                    fwd_err = fwd_err.max((got[k] - want[k]).abs());
                    if got[k] == want[k] {
                        fwd_bitexact += 1;
                    }
                    fwd_checked += 1;
                }
            }
        }
    }
    if fwd_unwritten != 0 {
        bad.push(format!("{fwd_unwritten} forward ghost column(s) still hold the prefill poison"));
    }
    if fwd_err > FWD_TOL {
        bad.push(format!("forward ghost value error {fwd_err:.3e} > {FWD_TOL:e}"));
    }
    if fwd_bitexact != fwd_checked {
        bad.push(format!(
            "{} of {fwd_checked} forward ghost column(s) not bit-exact",
            fwd_checked - fwd_bitexact
        ));
    }

    // A local cell must not have been written by a forward exchange: owner →
    // ghost is one-directional, and a plan that packed a ghost index as a send,
    // or unpacked into an interior one, shows up here as a clobbered cell.
    // Compared against the `want_*` tables the fill itself used, so this is a
    // bitwise "unchanged", not a re-derivation.
    let mut fwd_local_clobbered = 0usize;
    {
        let p = reg.expect::<Probe>("Probe registered");
        for c in 0..n {
            if !mesh.is_local_cell(c) {
                continue;
            }
            if solo.s[c] != want_s[c] || p.u[c] != want_s[c] {
                fwd_local_clobbered += 1;
            }
            if p.v[c] != want_v[c] {
                fwd_local_clobbered += 1;
            }
        }
    }
    if fwd_local_clobbered != 0 {
        bad.push(format!("{fwd_local_clobbered} local cell(s) overwritten by forward exchange"));
    }

    let mut rev_mismatch = 0usize;
    let mut rev_err = 0.0f64;
    let mut rev_accumulated = 0usize; // owner cells that actually grew
    {
        let p = reg.expect::<Probe>("Probe registered");
        for c in 0..n {
            if !mesh.is_local_cell(c) {
                continue;
            }
            if p.r[c] != expect_r[c] {
                rev_mismatch += 1;
            }
            rev_err = rev_err.max((p.r[c] - expect_r[c]).abs());
            if expect_r[c] != want_r[c] {
                rev_accumulated += 1;
            }
        }
    }
    if rev_err > REV_TOL {
        bad.push(format!("worst reverse-sum error {rev_err:.3e} > {REV_TOL:e}"));
    }
    if rev_mismatch != 0 {
        bad.push(format!(
            "{rev_mismatch} local cell(s) hold a reverse sum that is not bit-exact \
             (worst {rev_err:.3e})"
        ));
    }
    // At size > 1 the reverse exchange must have had something to do, or
    // "reverse works" would be provable by a driver that moved nothing.
    if size > 1 && rev_accumulated == 0 {
        bad.push("size > 1 but no local cell received a reverse contribution".into());
    }
    if size == 1 && (fwd_checked != 0 || rev_accumulated != 0) {
        bad.push(format!(
            "size 1 but the exchange had work: {fwd_checked} ghost columns, \
             {rev_accumulated} reverse accumulations"
        ));
    }

    let spread = if fwd_checked == 0 { 0.0 } else { ghost_max - ghost_min };

    let status = if bad.is_empty() { "PASS" } else { "FAIL" };
    println!(
        "P4EST_MPI rank={rank} size={size} local_leaves={n_local} global_leaves={global_leaves} \
         local_volume={local_volume:.17e} ghosts={} mirrors={} links={} recv_total={recv_total} \
         send_total={send_total} asym_links={asym_links} coarse={coarse} fine={fine} coarse_fine_faces={n_cf} \
         cross_rank_refinement_faces={cross_rank_faces} worst_closure={worst_closure:.3e} \
         fwd_checked={fwd_checked} fwd_bitexact={fwd_bitexact} fwd_unwritten={fwd_unwritten} \
         fwd_err={fwd_err:.3e} fwd_local_clobbered={fwd_local_clobbered} \
         rev_accumulated={rev_accumulated} rev_mismatch={rev_mismatch} rev_err={rev_err:.3e} \
         ghost_spread={spread:.6e} boundary_owners={boundary_owners} status={status}",
        ghosts.len(),
        send_locals.len(),
        plan.links.len(),
    );
    for msg in &bad {
        eprintln!("rank {rank}: CHECK FAILED: {msg}");
    }

    if !bad.is_empty() {
        // Deliberately NOT finalising: see the failure-policy note at the top.
        process::exit(101);
    }

    comm.barrier();
    drop(reg);
    drop(solo);
    drop(mesh);
    // The point of this whole file: p4est's sc teardown first, then the MPI
    // lifecycle grass_mpi owns. Getting here on every rank is what makes
    // `mpirun`'s exit code mean something.
    field_p4est::finalize();
    finalize_mpi();
}
