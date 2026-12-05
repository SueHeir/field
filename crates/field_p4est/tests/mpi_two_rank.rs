//! Multi-rank gate for the p4est forest, with a **custom harness** so that the
//! process calls `MPI_Finalize` before it exits.
//!
//! # Why this is not a `#[test]`
//!
//! `amr_init` (via [`ForestGrid::new`]) calls `MPI_Init` when nothing else has
//! already done so, and `amr_finalize` then owns the matching `MPI_Finalize`
//! (`csrc/shim.c`). libtest owns `main`, runs the `#[test]` functions in an
//! unspecified order on a thread pool, and ends the process itself — so no
//! `#[test]` function can be the last thing that runs, and nothing in a libtest
//! binary from this crate ever reaches `field_p4est::finalize()`.
//!
//! Measured consequence, on mini-1 and mini-2 on 2026-12-05: a libtest binary
//! from this crate under `mpirun -np 2` passes every assertion on every rank
//! and `mpirun` still exits **1**, because OpenMPI's `prterun` reports that the
//! processes "called MPI_Init ... but exited without calling MPI_Finalize". Any
//! CI step or sweep that gates on `mpirun`'s exit code therefore reads green
//! tests as a failure — which is exactly what a gate must not do.
//!
//! With `harness = false` (see this crate's `Cargo.toml`) this file owns `main`,
//! so it can run the checks, call [`field_p4est::finalize`] on **every** rank,
//! and only then exit 0. `cargo test -p field_p4est` still runs it, serially,
//! where it is the single-rank half of the same gate.
//!
//! # Failure policy, and why it is not "finalize, then exit non-zero"
//!
//! `MPI_Finalize` is collective. A rank that abandoned a check part-way may
//! have skipped collectives its peers are still inside, so finalising after a
//! failure can **deadlock** instead of failing. Every check below therefore
//! runs to completion and records its complaints in a list; a non-empty list
//! prints `status=FAIL` and exits 101 *without* finalising, so `mpirun` tears
//! the job down promptly. The ugly `prterun` message is then the correct
//! signal rather than a false one.
//!
//! # What the multi-rank result is gated on
//!
//! This binary prints one `P4EST_MPI ...` line **per rank**; the per-rank
//! quantities (local leaf count, local volume, ghost/mirror counts) are summed
//! and gated by `tests/mpi_two_rank_gate.py`, which is what makes the two-rank
//! run gated on its real result rather than on a launcher exit code alone.
//! Nothing here needs an MPI binding of its own: all it reports is rank-local,
//! plus p4est's own global leaf count.

// Explicit axis indexing (`for d in 0..3`) reads clearest for the per-cell
// area-normal sum, exactly as in `tests/forest_mesh.rs`.
#![allow(clippy::needless_range_loop)]

use field_core::{AdaptiveMesh, FvMesh};
use field_p4est::{ForestGrid, ForestLayout, ForestMesh, ForestPartitionDirectory};
use std::process;

/// Volume of the layout below: `1 × 1 × 0.25`. The leaf volumes must sum to it.
const DOMAIN_VOLUME: f64 = 0.25;

/// 4×4×1 brick over [0,1]×[0,1]×[0,0.25]: tree extent 0.25 on every axis, so
/// cells stay isotropic at every level. `min_level = 1` gives 128 base leaves,
/// enough that a 2-way partition has a non-trivial seam.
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

/// The `proc` that owns ghost-layer entry `gi`, from p4est's `proc_offsets`.
fn ghost_owner(offsets: &[i32], gi: usize) -> Option<usize> {
    (0..offsets.len().saturating_sub(1))
        .find(|&p| (offsets[p] as usize..offsets[p + 1] as usize).contains(&gi))
}

fn main() {
    let mut bad: Vec<String> = Vec::new();

    let mut grid = match ForestGrid::new(layout()) {
        Ok(g) => g,
        Err(e) => {
            // Before MPI_Init succeeded there is nothing to finalize.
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

    // ── p4est's own ghost / mirror bookkeeping ──────────────────────────────
    let n_local = grid.n_local_leaves();
    let global_leaves = grid.leaf_count();
    if n_local == 0 {
        bad.push("rank owns no leaves; this layout cannot produce an empty rank".into());
    }
    if global_leaves < n_local as i64 {
        bad.push(format!(
            "global leaf count {global_leaves} < local {n_local}"
        ));
    }

    let ghosts = grid.ghosts();
    let recv_off = grid.ghost_proc_offsets();
    if recv_off.len() != size + 1 {
        bad.push(format!(
            "ghost_proc_offsets len {} != size+1 = {}",
            recv_off.len(),
            size + 1
        ));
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
            bad.push(format!(
                "ghost_proc_offsets not non-decreasing: {recv_off:?}"
            ));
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
        bad.push(format!(
            "mirror offsets len {} != size+1 = {}",
            send_off.len(),
            size + 1
        ));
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
    // Strictly-interior probes first, then the eight domain corners and six
    // face centres. `owner_rank_at` is half-open (`[lo, hi)` on every axis,
    // like `find_leaf_at`), so a point on the domain's *upper* boundary belongs
    // to no cell and must answer `None` on every rank; the lower boundary is
    // included. Both groups are gated the same way, by the one invariant the
    // convention exists for:
    //
    //     owner_rank_at(p) == Some(r)  <=>  rank r's find_leaf_at(p) is Some(_)
    //
    // Checked independently on every rank, that biconditional also forces rank
    // *agreement*: a rank naming an owner its peers did not name is the rank
    // whose own leaf search contradicts it. The owners are additionally printed
    // below as `boundary_owners=` and compared between processes by
    // `tests/mpi_two_rank_gate.py`, which is the only place a cross-rank
    // comparison can happen in a binary with no MPI binding of its own.
    const INTERIOR_PROBES: [[f64; 3]; 5] = [
        [0.125, 0.125, 0.0625],
        [0.375, 0.625, 0.1875],
        [0.5, 0.5, 0.125],
        [0.875, 0.375, 0.0625],
        [0.9375, 0.9375, 0.1875],
    ];
    // Eight corners of [0,1]×[0,1]×[0,0.25], then the six face centres.
    const BOUNDARY_PROBES: [[f64; 3]; 14] = [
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
    ];
    /// `true` when any coordinate is on the domain's upper boundary.
    fn on_upper_boundary(point: [f64; 3]) -> bool {
        const HI: [f64; 3] = [1.0, 1.0, 0.25];
        (0..3).any(|axis| point[axis] == HI[axis])
    }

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
                    "upper-boundary point {point:?} claims owner {owner:?}; half-open cells contain no such point"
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
                    bad.push(format!(
                        "owner {o} of nudged point {inside:?} outside 0..{size}"
                    ));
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

    // Outside the domain is `None` on every rank, which *is* rank-consistent.
    for point in [[-0.01, 0.5, 0.125], [0.5, 1.01, 0.125], [0.5, 0.5, -0.01]] {
        if let Some(o) = grid.owner_rank_at(point) {
            bad.push(format!("out-of-domain point {point:?} claims owner {o}"));
        }
    }

    let directory = ForestPartitionDirectory::new(&grid);
    if directory.role_size() != size as i32 {
        bad.push(format!(
            "directory role_size {} != mpisize {size}",
            directory.role_size()
        ));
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
        bad.push(format!(
            "mesh n_local_cells {} != forest leaves {n_local}",
            mesh.n_local_cells()
        ));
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
        bad.push(format!(
            "worst per-cell closure {worst_closure:.3e} >= 1e-9"
        ));
    }

    let local_volume: f64 = (0..n)
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| mesh.cell_volume(c))
        .sum();
    if !(local_volume > 0.0 && local_volume <= DOMAIN_VOLUME * (1.0 + 1e-12)) {
        bad.push(format!(
            "local volume {local_volume} outside (0, {DOMAIN_VOLUME}]"
        ));
    }

    // The halo plan derived from that ghost layer.
    let plan = mesh.halo_plan();
    if plan.is_serial() != (size == 1) {
        bad.push(format!(
            "halo plan is_serial() = {} at size {size}",
            plan.is_serial()
        ));
    }
    let mut recv_total = 0usize;
    let mut send_total = 0usize;
    let mut peers: Vec<i32> = Vec::new();
    for link in &plan.links {
        if link.rank == rank as i32 || !(0..size as i32).contains(&link.rank) {
            bad.push(format!(
                "halo link to rank {} is not a valid peer of {rank}",
                link.rank
            ));
        }
        if peers.contains(&link.rank) {
            bad.push(format!("duplicate halo link to rank {}", link.rank));
        }
        peers.push(link.rank);
        if link.send_cells.len() != link.recv_cells.len() {
            // p4est's mirror/ghost pairing is per-link symmetric by construction;
            // if it ever is not, `send_cells[k] ↔ recv_cells[k]` is meaningless.
            bad.push(format!(
                "link to {}: {} sends vs {} recvs",
                link.rank,
                link.send_cells.len(),
                link.recv_cells.len()
            ));
        }
        for &c in &link.recv_cells {
            if mesh.is_local_cell(c) {
                bad.push(format!(
                    "recv cell {c} on link to {} is a local cell",
                    link.rank
                ));
            }
        }
        for &c in &link.send_cells {
            if !mesh.is_local_cell(c) {
                bad.push(format!(
                    "send cell {c} on link to {} is not local",
                    link.rank
                ));
            }
        }
        recv_total += link.recv_cells.len();
        send_total += link.send_cells.len();
    }
    if recv_total != ghosts.len() {
        bad.push(format!(
            "halo recv total {recv_total} != p4est ghost count {}",
            ghosts.len()
        ));
    }
    if send_total != send_locals.len() {
        bad.push(format!(
            "halo send total {send_total} != p4est mirror count {}",
            send_locals.len()
        ));
    }

    let (coarse, fine) = mesh.level_counts();
    let mut n_cf = 0usize;
    mesh.for_each_coarse_fine_face(&mut |_| n_cf += 1);
    let cross_rank_faces = mesh.cross_rank_refinement_faces();

    let status = if bad.is_empty() { "PASS" } else { "FAIL" };
    println!(
        "P4EST_MPI rank={rank} size={size} local_leaves={n_local} global_leaves={global_leaves} \
         local_volume={local_volume:.17e} ghosts={} mirrors={} links={} recv_total={recv_total} \
         send_total={send_total} coarse={coarse} fine={fine} coarse_fine_faces={n_cf} \
         cross_rank_refinement_faces={cross_rank_faces} worst_closure={worst_closure:.3e} \
         boundary_owners={boundary_owners} status={status}",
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

    drop(mesh);
    // The point of this whole file.
    field_p4est::finalize();
}
