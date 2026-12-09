//! Standalone multi-rank test for `owner_rank_at` when a forest has fewer
//! leaves than MPI ranks, leaving at least one rank empty.
//!
//! Uses `harness = false` so `main` can drop the `ForestGrid` and call
//! [`field_p4est::finalize`] on every rank before exiting 0. On any check
//! failure, the rank prints diagnostics and exits 101 without calling
//! `finalize` (matching `tests/mpi_two_rank.rs`, since `MPI_Finalize` is
//! collective).
//!
//! Running serially (`cargo test -p field_p4est`) exercises the single-rank
//! baseline; running under `mpirun -np <N>` with `N >= 2` exercises the
//! empty-rank path because a single-tree level-0 forest has exactly one leaf.

use field_p4est::{ForestGrid, ForestLayout};
use std::process;

/// Single-tree, level-zero unit cube: exactly one leaf covering `[0, 1)^3`.
fn layout() -> ForestLayout {
    ForestLayout {
        trees_x: 1,
        trees_y: 1,
        trees_z: 1,
        xmin: 0.0,
        xmax: 1.0,
        ymin: 0.0,
        ymax: 1.0,
        zmin: 0.0,
        zmax: 1.0,
        min_level: 0,
    }
}

/// Serial oracle for the single-tree level-zero forest: the sole leaf covers
/// the half-open box `[xmin, xmax) x [ymin, ymax) x [zmin, zmax)`.
fn serial_oracle_owned(point: [f64; 3], cfg: &ForestLayout) -> bool {
    (cfg.xmin..cfg.xmax).contains(&point[0])
        && (cfg.ymin..cfg.ymax).contains(&point[1])
        && (cfg.zmin..cfg.zmax).contains(&point[2])
}

const PROBES: [[f64; 3]; 26] = [
    // Strictly interior points.
    [0.5, 0.5, 0.5],
    [0.25, 0.25, 0.25],
    [0.75, 0.25, 0.75],
    [0.125, 0.875, 0.5],
    [1e-9, 1e-9, 1e-9],
    [1.0 - 1e-9, 1.0 - 1e-9, 1.0 - 1e-9],
    // Eight corners of [0, 1]^3.
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 1.0],
    [1.0, 0.0, 0.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0],
    [1.0, 1.0, 1.0],
    // Six face centres of [0, 1]^3.
    [0.0, 0.5, 0.5],
    [1.0, 0.5, 0.5],
    [0.5, 0.0, 0.5],
    [0.5, 1.0, 0.5],
    [0.5, 0.5, 0.0],
    [0.5, 0.5, 1.0],
    // Out-of-domain points past each face.
    [-0.01, 0.5, 0.5],
    [1.01, 0.5, 0.5],
    [0.5, -0.01, 0.5],
    [0.5, 1.01, 0.5],
    [0.5, 0.5, -0.01],
    [0.5, 0.5, 1.01],
];

fn main() {
    let mut bad: Vec<String> = Vec::new();
    let cfg = layout();

    let mut grid = match ForestGrid::new(layout()) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("EMPTY_RANK_OWNER FATAL forest creation failed: {e}");
            process::exit(101);
        }
    };

    let size = grid.mpisize();
    let rank = grid.mpirank();
    if size == 0 || rank >= size {
        bad.push(format!("invalid rank {rank} for size {size}"));
    }

    let global_leaves = grid.leaf_count();
    let n_local = grid.n_local_leaves();
    if global_leaves != 1 {
        bad.push(format!(
            "expected 1 global leaf for 1x1x1 level-0 forest, got {global_leaves}"
        ));
    }
    if n_local > 1 {
        bad.push(format!(
            "local leaf count {n_local} exceeds single global leaf"
        ));
    }

    let is_empty = n_local == 0;
    if size == 1 {
        if is_empty {
            bad.push("size 1 must own the single leaf, but n_local == 0".into());
        }
    } else {
        if global_leaves >= size as i64 {
            bad.push(format!(
                "expected fewer leaves than ranks, got global_leaves={global_leaves} size={size}"
            ));
        }
        // With 1 global leaf and size > 1, either this rank is empty (n_local == 0)
        // or this rank holds the sole leaf (n_local == 1), proving the remaining
        // size - 1 >= 1 ranks are empty.
        let other_leaves = global_leaves - n_local as i64;
        if !is_empty && other_leaves != 0 {
            bad.push(format!(
                "owning rank has n_local={n_local}, expected 0 leaves on other ranks, got {other_leaves}"
            ));
        }
    }

    // A single-leaf forest has no inter-cell neighbours on any rank.
    let ghosts = grid.ghosts();
    let recv_off = grid.ghost_proc_offsets();
    if !ghosts.is_empty() {
        bad.push(format!("expected 0 ghosts for 1-leaf forest, got {}", ghosts.len()));
    }
    if recv_off != vec![0; size + 1] {
        bad.push(format!("expected all-zero ghost_proc_offsets, got {recv_off:?}"));
    }
    let (send_off, send_locals) = grid.mirror_sends();
    if !send_locals.is_empty() {
        bad.push(format!(
            "expected 0 mirror sends for 1-leaf forest, got {}",
            send_locals.len()
        ));
    }
    if send_off != vec![0; size + 1] {
        bad.push(format!("expected all-zero mirror offsets, got {send_off:?}"));
    }

    // Compare owner_rank_at against the serial oracle and local find_leaf_at.
    let mut observed_owner: Option<i32> = None;
    for point in PROBES {
        let oracle_owned = serial_oracle_owned(point, &cfg);
        let owner = grid.owner_rank_at(point);
        let found_locally = grid.find_leaf_at(point[0], point[1], point[2]).is_some();

        if oracle_owned {
            match owner {
                Some(o) => {
                    if !(0..size as i32).contains(&o) {
                        bad.push(format!("owner {o} of {point:?} outside 0..{size}"));
                    }
                    if let Some(prev) = observed_owner {
                        if o != prev {
                            bad.push(format!(
                                "inconsistent owner for 1-leaf forest at {point:?}: {o} vs {prev}"
                            ));
                        }
                    } else {
                        observed_owner = Some(o);
                    }
                    if size == 1 && o != 0 {
                        bad.push(format!("serial owner at {point:?} is {o}, expected 0"));
                    }
                    if is_empty && o == rank as i32 {
                        bad.push(format!(
                            "empty rank {rank} claims ownership of {point:?}"
                        ));
                    }
                    if !is_empty && o != rank as i32 {
                        bad.push(format!(
                            "owning rank {rank} reports owner {o} for {point:?}"
                        ));
                    }
                }
                None => {
                    bad.push(format!(
                        "serial oracle says {point:?} is owned, but owner_rank_at returned None on rank {rank}"
                    ));
                }
            }
        } else if let Some(o) = owner {
            bad.push(format!(
                "serial oracle says {point:?} is unowned, but owner_rank_at returned Some({o}) on rank {rank}"
            ));
        }

        if found_locally != (owner == Some(rank as i32)) {
            bad.push(format!(
                "rank {rank} at {point:?}: find_leaf_at={found_locally} disagrees with owner_rank_at={owner:?}"
            ));
        }
        if is_empty && found_locally {
            bad.push(format!(
                "empty rank {rank} found a local leaf at {point:?}"
            ));
        }
    }

    if observed_owner.is_none() {
        bad.push("no owned probe point produced an owner rank".into());
    }

    let owner_str = match observed_owner {
        Some(o) => o.to_string(),
        None => "none".to_string(),
    };
    let status = if bad.is_empty() { "PASS" } else { "FAIL" };
    println!(
        "EMPTY_RANK_OWNER rank={rank} size={size} local_leaves={n_local} global_leaves={global_leaves} \
         is_empty={is_empty} owner={owner_str} probes={} status={status}",
        PROBES.len(),
    );
    for msg in &bad {
        eprintln!("rank {rank}: CHECK FAILED: {msg}");
    }

    if !bad.is_empty() {
        process::exit(101);
    }

    drop(grid);
    field_p4est::finalize();
}
