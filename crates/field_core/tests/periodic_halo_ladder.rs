//! The periodic rank-wrap halo, proved on a rank ladder in field's own tests.
//!
//! # Why this is an in-process emulation and not an `mpirun` test
//!
//! `cargo test` runs one process, so a `#[test]` cannot obtain a real
//! multi-rank communicator. What it *can* do is build **every** rank's
//! `UniformMesh` for a given process grid in one process and move the data
//! between them through the plans those meshes produced — which is a strictly
//! stronger test of the thing that actually breaks. The failure mode a periodic
//! wrap introduces is not "MPI dropped a message"; it is "the two ends of a
//! channel disagree about which block is which", and that is a property of the
//! index lists. Emulating the exchange **only** through
//! `HaloPlan::{links, local_copies}`, pairing the `k`-th link from `a` to `b`
//! with the `k`-th link from `b` to `a` exactly as untagged MPI post-order
//! matching does, tests that disagreement directly and at every rung of the
//! ladder, with no launcher.
//!
//! The same ladder is run against a real communicator by
//! `examples/bench_periodic_halo`, which is where the MPI transport itself is
//! gated. The two are complements: this file can fail for a reason the bench
//! cannot (a decomposition the bench's rank count never reaches), and the bench
//! can fail for a reason this file cannot (a transport or buffer-sizing bug).
//!
//! # What is gated here
//!
//! 1. **Pairing is well-formed.** For every ordered pair of ranks, the two ends
//!    agree on how many links the channel has and on every block's length. A
//!    plan that fails this cannot be exchanged at all.
//! 2. **A periodic ghost equals its owner bitwise.** Every interior cell is
//!    filled from the mesh's *production* `cell_centroid`, every ghost poisoned;
//!    after the exchange every ghost with an owner — including every ghost the
//!    wrap gave an owner — must be bitwise equal to the value the owner computed,
//!    and nothing without an owner anywhere may be written.
//! 3. **Partition invariance.** A deterministic fully-periodic 27-point
//!    relaxation, gathered in global index order and reduced to a digest of its
//!    raw IEEE-754 bytes, must give the *same 64 bits* at 1, 2, 3, 4, 6 and 8
//!    ranks and at forced pencil and cube decompositions.
//! 4. **The negative control.** With the wrap switched off, the same run differs
//!    — otherwise the gate above would be vacuous.
//!
//! Every rung runs on the **stretched** ladder (geometric y edges, ratio 1.12)
//! as well as the uniform one, because a stretched axis is where ghost geometry
//! and owner geometry part company.

use field_core::invariance::{digest_f64, global_index};
use field_core::uniform::{extent_offset, factor_decomposition};
use field_core::verify::{
    analytic_scalar, tally_ghosts, CellOracle, GhostComparison, GhostTally, HaloGeometry, POISON,
};
use field_core::{FvMesh, HaloPeriodicity, HaloTopology, StructuredMesh, UniformMesh};
use field_core::{UniformMesh as Mesh, UniformMeshConfig};

/// The global grid. Deliberately not a multiple of 2, 3 or 4 on any axis, so the
/// remainder partition gives ranks *different* extents on every rung and the
/// wrapped channels connect blocks of unequal neighbours.
fn base_cfg(ng: usize, stretch: bool) -> UniformMeshConfig {
    let mut cfg = UniformMeshConfig {
        nx: 13,
        ny: 11,
        nz: 7,
        ng,
        bounds_lo: [-0.3, 0.0, 0.1],
        bounds_hi: [1.7, 1.0, 0.8],
        ..Default::default()
    };
    if stretch {
        cfg.y_edges = Some(UniformMeshConfig::geometric_edges(cfg.ny, 0.0, 1.0, 1.12));
    }
    cfg
}

/// `rank = px·npy·npz + py·npz + pz`, the ordering `UniformMesh` partitions with.
fn rank_of(pos: [i32; 3], d: [i32; 3]) -> i32 {
    pos[0] * (d[1] * d[2]) + pos[1] * d[2] + pos[2]
}

fn positions(d: [i32; 3]) -> Vec<[i32; 3]> {
    let mut v = Vec::new();
    for px in 0..d[0] {
        for py in 0..d[1] {
            for pz in 0..d[2] {
                v.push([px, py, pz]);
            }
        }
    }
    v
}

/// Every rank's mesh for one process grid, in rank order.
fn build_all(
    cfg: &UniformMeshConfig,
    decomp: [i32; 3],
    topology: HaloTopology,
    periodicity: HaloPeriodicity,
) -> Vec<UniformMesh> {
    let mut by_rank: Vec<Option<UniformMesh>> = (0..(decomp[0] * decomp[1] * decomp[2]))
        .map(|_| None)
        .collect();
    for pos in positions(decomp) {
        let m = Mesh::try_from_config_decomposed_periodic(cfg, decomp, pos, topology, periodicity)
            .unwrap_or_else(|e| panic!("decomp {decomp:?} pos {pos:?}: {e}"));
        by_rank[rank_of(pos, decomp) as usize] = Some(m);
    }
    by_rank
        .into_iter()
        .map(|m| m.expect("every rank position built"))
        .collect()
}

/// Check the producer contract that makes an exchange possible at all, then
/// return, for each rank, the list of `(peer, k)` pairings its links take.
///
/// Positional pairing — the `k`-th link from `a` to `b` pairs with the `k`-th
/// from `b` to `a` — is what untagged MPI post-order matching does, so this is
/// not a convention invented here: it is the contract `HaloPlan` documents and
/// the exchange relies on.
fn check_pairing(meshes: &[UniformMesh], what: &str) {
    for (r, m) in meshes.iter().enumerate() {
        let plan = m.halo_plan();
        for l in &plan.links {
            assert_ne!(
                l.rank as usize, r,
                "{what}: rank {r} has a link to itself; a self-owned block must be a \
                 HaloPlan::local_copy, not a message"
            );
            assert_eq!(
                l.send_cells.len(),
                l.recv_cells.len(),
                "{what}: rank {r} link to {}: send/recv length differ",
                l.rank
            );
            assert!(
                !l.send_cells.is_empty(),
                "{what}: rank {r} has an empty link"
            );
        }
        for lc in &plan.local_copies {
            assert_eq!(
                lc.src_cells.len(),
                lc.dst_cells.len(),
                "{what}: rank {r} local copy: src/dst length differ"
            );
            // A self-wrap reads the interior and writes a ghost; the two blocks
            // must be disjoint or the copy would read what it just wrote.
            for (&sc, &dc) in lc.src_cells.iter().zip(lc.dst_cells.iter()) {
                assert!(
                    m.is_local_cell(sc),
                    "{what}: rank {r} local copy reads a ghost"
                );
                assert!(
                    !m.is_local_cell(dc),
                    "{what}: rank {r} local copy writes an interior cell"
                );
            }
        }
    }
    for (r, m) in meshes.iter().enumerate() {
        for (s, n) in meshes.iter().enumerate() {
            let here: Vec<usize> = m
                .halo_plan()
                .links
                .iter()
                .filter(|l| l.rank as usize == s)
                .map(|l| l.send_cells.len())
                .collect();
            let there: Vec<usize> = n
                .halo_plan()
                .links
                .iter()
                .filter(|l| l.rank as usize == r)
                .map(|l| l.recv_cells.len())
                .collect();
            assert_eq!(
                here, there,
                "{what}: channel {r} -> {s} is paired inconsistently: this end's send block \
                 lengths {here:?}, the other end's recv block lengths {there:?}. The exchange \
                 matches these positionally, so a mismatch delivers another block's data."
            );
        }
    }
}

/// Emulate one forward exchange of a scalar across every rank, using only the
/// plans: for each rank's `k`-th link to peer `s`, take the payload from `s`'s
/// `k`-th link back to this rank.
fn exchange_forward(meshes: &[UniformMesh], u: &mut [Vec<f64>]) {
    let nranks = meshes.len();
    // Snapshot, so every rank sends pre-exchange values (as a real exchange does:
    // a send buffer is packed from the interior, which no exchange writes).
    let pre: Vec<Vec<f64>> = u.to_vec();
    for r in 0..nranks {
        // Which link index this is, among the links from `r` to the same peer.
        let mut seen = vec![0usize; nranks];
        for l in &meshes[r].halo_plan().links {
            let s = l.rank as usize;
            let k = seen[s];
            seen[s] += 1;
            let peer = meshes[s]
                .halo_plan()
                .links
                .iter()
                .filter(|p| p.rank as usize == r)
                .nth(k)
                .expect("the peer has a matching k-th link (checked by check_pairing)");
            assert_eq!(peer.send_cells.len(), l.recv_cells.len());
            for (&dst, &src) in l.recv_cells.iter().zip(peer.send_cells.iter()) {
                u[r][dst] = pre[s][src];
            }
        }
        for lc in &meshes[r].halo_plan().local_copies {
            for (&dst, &src) in lc.dst_cells.iter().zip(lc.src_cells.iter()) {
                u[r][dst] = pre[r][src];
            }
        }
    }
}

/// Fill interiors from the mesh's production centroid and poison every ghost.
fn prefill(meshes: &[UniformMesh]) -> Vec<Vec<f64>> {
    meshes
        .iter()
        .map(|m| {
            (0..m.n_cells_total())
                .map(|c| {
                    if m.is_local_cell(c) {
                        analytic_scalar(m.cell_centroid(c))
                    } else {
                        POISON
                    }
                })
                .collect()
        })
        .collect()
}

/// One rung: build the ladder, exchange, and tally every rank's ghosts against
/// the global oracle. Returns the summed tally and the number of ghosts the wrap
/// is responsible for (those outside the global domain on a periodic axis).
fn run_rung(
    cfg: &UniformMeshConfig,
    decomp: [i32; 3],
    topology: HaloTopology,
    periodicity: HaloPeriodicity,
    what: &str,
) -> (GhostTally, usize) {
    let global = [cfg.nx, cfg.ny, cfg.nz];
    let oracle = CellOracle::new(cfg);
    let meshes = build_all(cfg, decomp, topology, periodicity);
    check_pairing(&meshes, what);
    let mut u = prefill(&meshes);
    exchange_forward(&meshes, &mut u);

    let mut total = GhostTally::default();
    let mut wrapped_ghosts = 0usize;
    for (r, m) in meshes.iter().enumerate() {
        let (_, offset) = extent_offset(global, decomp, m.process_grid().1);
        let geom = HaloGeometry::from_mesh(m, offset, global).with_periodicity(periodicity.axes);
        let t = tally_ghosts(
            m,
            &geom,
            |c, g| {
                let want = analytic_scalar(oracle.centre(g));
                let got = u[r][c];
                GhostComparison {
                    filled: got != POISON,
                    exact: got == want,
                    abs_err: (got - want).abs(),
                }
            },
            |c| u[r][c] != POISON,
        );
        // Count the ghosts only the wrap can own: outside the global domain on a
        // periodic axis. Without the wrap these have no owner at all.
        geom.for_each_ghost(m, &mut |raw, _c, _g, _class| {
            let outside = (0..3).any(|a| {
                let i = raw[a] as i64 - geom.ng as i64 + offset[a] as i64;
                i < 0 || i >= global[a] as i64
            });
            if outside && (0..3).any(|a| periodicity.axis(a)) {
                let only_periodic = (0..3).all(|a| {
                    let i = raw[a] as i64 - geom.ng as i64 + offset[a] as i64;
                    !(i < 0 || i >= global[a] as i64) || periodicity.axis(a)
                });
                if only_periodic {
                    wrapped_ghosts += 1;
                }
            }
        });
        let c = &t.counts;
        total.counts.face_ghosts += c.face_ghosts;
        total.counts.face_exact += c.face_exact;
        total.counts.face_unfilled += c.face_unfilled;
        total.counts.edge_ghosts += c.edge_ghosts;
        total.counts.edge_filled += c.edge_filled;
        total.counts.edge_exact += c.edge_exact;
        total.counts.corner_ghosts += c.corner_ghosts;
        total.counts.corner_filled += c.corner_filled;
        total.counts.corner_exact += c.corner_exact;
        total.counts.outside_writes += c.outside_writes;
        total.face_max_abs_err = total.face_max_abs_err.max(t.face_max_abs_err);
        total.diagonal_max_abs_err = total.diagonal_max_abs_err.max(t.diagonal_max_abs_err);
    }
    (total, wrapped_ghosts)
}

/// (ranks, forced decomposition or None, label). 1 is the control; 3 and 6 give
/// odd grids; the forced entries reach the pencils and the all-three-axes cube
/// that `factor_decomposition` never picks on a 13x11x7 grid — including the
/// `decomp[axis] == 2` shapes where a rank's low and high neighbours on a
/// periodic axis are the *same* rank, and `[1,1,1]`-on-an-axis shapes where the
/// wrap lands on the rank itself.
const LADDER: &[(i32, Option<[i32; 3]>, &str)] = &[
    (1, None, "1 auto"),
    (2, None, "2 auto"),
    (3, None, "3 auto"),
    (4, None, "4 auto"),
    (6, None, "6 auto"),
    (8, None, "8 auto"),
    (2, Some([1, 2, 1]), "2 y-pencil"),
    (2, Some([1, 1, 2]), "2 z-pencil"),
    (4, Some([2, 2, 1]), "4 xy"),
    (4, Some([1, 4, 1]), "4 y-pencil"),
    (6, Some([1, 3, 2]), "6 yz"),
    (8, Some([2, 2, 2]), "8 cube"),
    (8, Some([8, 1, 1]), "8 x-pencil"),
];

/// The widest ghost band this decomposition can carry, capped at 2.
///
/// With every axis periodic *every* axis has a neighbour across it, so the
/// `GhostBandWiderThanInterior` refusal applies on all three — including the
/// remainder ranks, which own fewer cells than the rest. `[8,1,1]` on a 13-cell
/// x axis gives three ranks one cell each, so that rung runs at `ng = 1`. Taking
/// the widest band each rung *can* carry is deliberate: the send block is then
/// the rank's whole interior on the thinnest axis, which is where every index
/// the packer emits sits at the edge of the legal range.
fn widest_ng(cfg: &UniformMeshConfig, decomp: [i32; 3]) -> usize {
    let global = [cfg.nx, cfg.ny, cfg.nz];
    let mut ng = 2usize;
    for pos in positions(decomp) {
        let (extent, _) = extent_offset(global, decomp, pos);
        for e in extent {
            ng = ng.min(e.max(1));
        }
    }
    ng
}

fn decomp_for(ranks: i32, forced: Option<[i32; 3]>, cfg: &UniformMeshConfig) -> [i32; 3] {
    forced.unwrap_or_else(|| {
        factor_decomposition(ranks, [cfg.nx, cfg.ny, cfg.nz]).expect("ranks factor")
    })
}

#[test]
fn a_periodic_ghost_equals_its_owner_bitwise_at_every_rung() {
    for &stretch in &[false, true] {
        for &(topology, periodicity, pname) in &[
            (HaloTopology::FaceOnly, HaloPeriodicity::ALL, "all axes"),
            (HaloTopology::Full26, HaloPeriodicity::ALL, "all axes"),
            // The realistic wall-resolved case: periodic in the two homogeneous
            // directions, physical walls on the stretched one.
            (
                HaloTopology::Full26,
                HaloPeriodicity::on([true, false, true]),
                "x and z",
            ),
        ] {
            for &(ranks, forced, label) in LADDER {
                let probe = base_cfg(2, stretch);
                let decomp = decomp_for(ranks, forced, &probe);
                let cfg = base_cfg(widest_ng(&probe, decomp), stretch);
                let what = format!(
                    "{label} decomp {decomp:?} ng={} {topology:?} periodic {pname} \
                     stretch_y={stretch}",
                    cfg.ng
                );
                let (t, wrapped) = run_rung(&cfg, decomp, topology, periodicity, &what);
                let c = &t.counts;

                // The plan's own claim: faces always, diagonals iff Full26.
                assert!(
                    t.passes(topology.covers_diagonals()),
                    "{what}: tally {c:?} (face max |err| {:.3e}, diagonal {:.3e})",
                    t.face_max_abs_err,
                    t.diagonal_max_abs_err
                );
                // Bitwise, not nearly: the oracle is a function of the global
                // integer index, so an exact comparison is meaningful.
                assert_eq!(
                    t.face_max_abs_err, 0.0,
                    "{what}: a face ghost is not bitwise exact"
                );
                if topology.covers_diagonals() {
                    assert_eq!(
                        t.diagonal_max_abs_err, 0.0,
                        "{what}: a diagonal ghost is not bitwise exact"
                    );
                }
                // Non-vacuity. Without this the gate goes green on a run that
                // exchanged nothing, which is the one way a halo test lies.
                assert!(wrapped > 0, "{what}: the wrap owned no ghost at all");
                assert!(c.face_ghosts > 0, "{what}: no owned face ghost");
                assert_eq!(
                    c.outside_writes, 0,
                    "{what}: the plan wrote {} cell(s) with no owner anywhere",
                    c.outside_writes
                );
            }
        }
    }
}

#[test]
fn without_the_wrap_those_same_ghosts_have_no_owner() {
    // The control for the test above: with periodicity off, the ghosts the wrap
    // owns are outside the global domain, unowned, and must stay poisoned. If
    // this ever starts passing with a filled count, the wrap is not what is
    // filling them.
    let cfg = base_cfg(2, true);
    let decomp = [2, 2, 2];
    let meshes = build_all(&cfg, decomp, HaloTopology::Full26, HaloPeriodicity::NONE);
    check_pairing(&meshes, "no wrap");
    let mut u = prefill(&meshes);
    exchange_forward(&meshes, &mut u);
    let global = [cfg.nx, cfg.ny, cfg.nz];
    let mut unowned = 0usize;
    let mut written = 0usize;
    for (r, m) in meshes.iter().enumerate() {
        let (_, offset) = extent_offset(global, decomp, m.process_grid().1);
        let geom = HaloGeometry::from_mesh(m, offset, global);
        geom.for_each_ghost(m, &mut |_raw, c, g, _class| {
            if g.is_none() {
                unowned += 1;
                if u[r][c] != POISON {
                    written += 1;
                }
            }
        });
        assert!(
            m.halo_plan().local_copies.is_empty(),
            "rank {r}: a non-periodic plan must have no self-owned block"
        );
    }
    assert!(
        unowned > 0,
        "the control is vacuous: every ghost had an owner"
    );
    assert_eq!(
        written, 0,
        "{written} of {unowned} unowned ghosts were written"
    );
}

#[test]
fn an_unsplit_periodic_axis_wraps_onto_this_rank_as_a_local_copy() {
    // `[4,1,1]` with all axes periodic: x is split so the x wrap is a message,
    // but y and z are not, so those wraps are this rank's own interior copied
    // into its own ghost band. That is the case a single-rank or pencil run
    // lives on, and the case the serial comm backend could not service as a
    // message at all.
    let cfg = base_cfg(2, true);
    let meshes = build_all(&cfg, [4, 1, 1], HaloTopology::Full26, HaloPeriodicity::ALL);
    for (r, m) in meshes.iter().enumerate() {
        let plan = m.halo_plan();
        assert!(
            !plan.local_copies.is_empty(),
            "rank {r}: expected self-owned periodic blocks"
        );
        assert!(
            !plan.is_serial(),
            "rank {r}: a plan with local copies is not serial"
        );
        for l in &plan.links {
            assert_ne!(l.rank as usize, r, "rank {r}: no link may be to self");
        }
    }
    // One rank, all axes periodic: *every* wrap is a local copy, there is no
    // link at all, and the ghosts are still exact. This is the rung that proves
    // a periodic run needs no communicator.
    let one = build_all(&cfg, [1, 1, 1], HaloTopology::Full26, HaloPeriodicity::ALL);
    assert!(
        one[0].halo_plan().links.is_empty(),
        "a 1-rank plan has no links"
    );
    assert_eq!(
        one[0].halo_plan().local_copies.len(),
        26,
        "a 1-rank fully periodic Full26 plan wraps all 26 directions onto itself"
    );
    let (t, wrapped) = run_rung(
        &cfg,
        [1, 1, 1],
        HaloTopology::Full26,
        HaloPeriodicity::ALL,
        "1 rank all periodic",
    );
    assert!(t.passes(true), "{:?}", t.counts);
    assert_eq!(t.face_max_abs_err, 0.0);
    assert_eq!(t.diagonal_max_abs_err, 0.0);
    assert!(wrapped > 0);
}

#[test]
fn a_periodic_axis_is_not_a_physical_boundary() {
    // The wrap has to remove the BC face as well as supply the ghost: a boundary
    // condition applied on top of a filled periodic ghost would overwrite the
    // owner's value, which is a wrong answer rather than an error.
    let cfg = base_cfg(2, false);
    let plain = Mesh::from_config(&cfg);
    let px = Mesh::from_config_periodic(&cfg, HaloTopology::FaceOnly, HaloPeriodicity::only(0));
    let all = Mesh::from_config_periodic(&cfg, HaloTopology::FaceOnly, HaloPeriodicity::ALL);
    let count = |m: &UniformMesh| {
        let mut n = 0usize;
        m.for_each_face(&mut |f| {
            if f.patch.is_some() {
                n += 1;
            }
        });
        n
    };
    // 2*(ny*nz) + 2*(nx*nz) + 2*(nx*ny) on a serial mesh.
    let (nx, ny, nz) = (cfg.nx, cfg.ny, cfg.nz);
    assert_eq!(count(&plain), 2 * (ny * nz + nx * nz + nx * ny));
    assert_eq!(
        count(&px),
        2 * (nx * nz + nx * ny),
        "the x faces must stop being boundaries"
    );
    assert_eq!(
        count(&all),
        0,
        "a fully periodic box has no physical boundary face"
    );
}

#[test]
fn a_periodic_wrap_is_refused_when_the_ghost_band_is_wider_than_the_interior() {
    // `ng` wider than the local interior would make the self-wrap pack its send
    // block out of the interior and into the opposite ghost band — sending ghost
    // data as owned data with matching buffer sizes and no error. A periodic axis
    // has a neighbour across it even unsplit, so the existing refusal must cover
    // it. nz = 7 with ng = 8 is over-wide even on one rank.
    let cfg = base_cfg(8, false);
    assert!(
        Mesh::try_from_config_decomposed_periodic(
            &cfg,
            [1, 1, 1],
            [0, 0, 0],
            HaloTopology::FaceOnly,
            HaloPeriodicity::only(2),
        )
        .is_err(),
        "ng = 8 on a periodic 7-cell axis must be refused"
    );
    // ...and is accepted without the wrap, where that axis has no neighbour.
    assert!(
        Mesh::try_from_config_decomposed_periodic(
            &cfg,
            [1, 1, 1],
            [0, 0, 0],
            HaloTopology::FaceOnly,
            HaloPeriodicity::NONE,
        )
        .is_ok(),
        "the same width is fine with no neighbour across the axis"
    );
}

// ───────────────────────── partition invariance ─────────────────────────

/// One step of a deterministic 27-point relaxation with a fixed neighbour-offset
/// table, applied to every interior cell.
///
/// Determinism is the caller's job, not the halo's: floating-point addition is
/// not associative, so the accumulation order must not depend on the local index
/// range. A fixed `(di,dj,dk)` table in a fixed order gives the same last bit on
/// every decomposition — which is what makes the digest below a legitimate
/// bitwise gate rather than a tolerance in disguise.
fn relax_step(m: &UniformMesh, u: &[f64], coef: f64) -> Vec<f64> {
    let mut out = u.to_vec();
    let ng = m.n_ghost() as i64;
    let [ni, nj, nk] = m.dims();
    for i in 0..ni as i64 {
        for j in 0..nj as i64 {
            for k in 0..nk as i64 {
                let c = m.idx(i as usize, j as usize, k as usize);
                let mut acc = 0.0;
                for di in -1i64..=1 {
                    for dj in -1i64..=1 {
                        for dk in -1i64..=1 {
                            if di == 0 && dj == 0 && dk == 0 {
                                continue;
                            }
                            let w = 1.0 / (3 - (di.abs() + dj.abs() + dk.abs())).max(1) as f64;
                            let n = m.idx_raw(
                                (i + di + ng) as usize,
                                (j + dj + ng) as usize,
                                (k + dk + ng) as usize,
                            );
                            acc += w * (u[n] - u[c]);
                        }
                    }
                }
                out[c] = u[c] + coef * acc;
            }
        }
    }
    out
}

/// Run `steps` of `relax_step` on a whole ladder rung and digest the gathered
/// global interior field. The initial condition is a function of the **global**
/// cell index, so it is identical on every decomposition by construction.
fn run_digest(
    cfg: &UniformMeshConfig,
    decomp: [i32; 3],
    periodicity: HaloPeriodicity,
    steps: usize,
) -> u64 {
    let global = [cfg.nx, cfg.ny, cfg.nz];
    let oracle = CellOracle::new(cfg);
    let meshes = build_all(cfg, decomp, HaloTopology::Full26, periodicity);
    check_pairing(&meshes, "digest");
    let offsets: Vec<[usize; 3]> = meshes
        .iter()
        .map(|m| extent_offset(global, decomp, m.process_grid().1).1)
        .collect();

    let mut u: Vec<Vec<f64>> = meshes
        .iter()
        .enumerate()
        .map(|(r, m)| {
            let [ni, nj, nk] = m.dims();
            let mut v = vec![0.0; m.n_cells_total()];
            for i in 0..ni {
                for j in 0..nj {
                    for k in 0..nk {
                        let g = [offsets[r][0] + i, offsets[r][1] + j, offsets[r][2] + k];
                        v[m.idx(i, j, k)] = analytic_scalar(oracle.centre(g));
                    }
                }
            }
            v
        })
        .collect();

    for _ in 0..steps {
        exchange_forward(&meshes, &mut u);
        for (r, m) in meshes.iter().enumerate() {
            u[r] = relax_step(m, &u[r], 0.05);
        }
    }

    // Gather in global index order, independently of who owns what.
    let mut flat = vec![f64::NAN; global[0] * global[1] * global[2]];
    for (r, m) in meshes.iter().enumerate() {
        let [ni, nj, nk] = m.dims();
        for i in 0..ni {
            for j in 0..nj {
                for k in 0..nk {
                    let g = [offsets[r][0] + i, offsets[r][1] + j, offsets[r][2] + k];
                    flat[global_index(g, global)] = u[r][m.idx(i, j, k)];
                }
            }
        }
    }
    assert!(flat.iter().all(|v| !v.is_nan()), "the gather left a hole");
    digest_f64(&flat)
}

#[test]
fn a_periodic_run_is_bitwise_partition_invariant_at_every_rung() {
    const STEPS: usize = 12;
    for &stretch in &[false, true] {
        let cfg = base_cfg(1, stretch);
        let reference = run_digest(&cfg, [1, 1, 1], HaloPeriodicity::ALL, STEPS);
        for &(ranks, forced, label) in LADDER {
            let decomp = decomp_for(ranks, forced, &cfg);
            let got = run_digest(&cfg, decomp, HaloPeriodicity::ALL, STEPS);
            assert_eq!(
                got, reference,
                "{label} decomp {decomp:?} stretch_y={stretch}: digest {got} != serial \
                 {reference} after {STEPS} steps of a fully periodic 27-point relaxation. The \
                 periodic halo is not partition-invariant on this decomposition."
            );
        }
    }
}

#[test]
fn the_invariance_gate_is_not_vacuous() {
    // Three ways the gate above could be green for the wrong reason, each ruled
    // out by showing the digest *moves* when it should.
    const STEPS: usize = 12;
    let cfg = base_cfg(1, true);
    let periodic = run_digest(&cfg, [1, 1, 1], HaloPeriodicity::ALL, STEPS);
    // 1. The wrap changes the answer. Without it the edge cells relax against
    //    BC-less (zero-initialised) ghosts instead of their periodic images.
    let open = run_digest(&cfg, [1, 1, 1], HaloPeriodicity::NONE, STEPS);
    assert_ne!(
        periodic, open,
        "periodicity made no difference to the relaxed field"
    );
    // 2. The stencil actually moves the field.
    let initial = run_digest(&cfg, [1, 1, 1], HaloPeriodicity::ALL, 0);
    assert_ne!(periodic, initial, "12 steps of relaxation changed nothing");
    // 3. The digest is sensitive to one bit.
    let mut v = vec![1.0f64; 8];
    let d0 = digest_f64(&v);
    v[5] = f64::from_bits(v[5].to_bits() + 1);
    assert_ne!(d0, digest_f64(&v), "the digest is not bit-sensitive");
}

// ───────────────── x grading (added 2026-12-05) ─────────────────
//
// `x_edges` made x a per-cell axis like y and z. Everything above runs x
// *uniform*, so the x half of the ghost-band and partition arithmetic had no
// gate at all. These two tests are the ladder's two central properties — a
// ghost is bitwise its owner, and the run is bitwise partition-invariant —
// re-run with the grading on x, at the 1- and 2-rank shapes the goal calls for
// plus the 4-rank x-pencil, which is the first shape where a rank's low and high
// x neighbours are two *different* ranks and neither is itself.

/// The same global grid as [`base_cfg`], graded on **x** instead of y. The
/// grading is on the axis the decompositions below split, which is the point:
/// the ghost band then has to slice its widths out of the global x edge array
/// rather than recompute them from a local step.
fn x_graded_cfg(ng: usize) -> UniformMeshConfig {
    let mut cfg = base_cfg(ng, false);
    cfg.x_edges = Some(UniformMeshConfig::geometric_edges(
        cfg.nx,
        cfg.bounds_lo[0],
        cfg.bounds_hi[0],
        1.12,
    ));
    cfg
}

/// (decomposition, label). 1 rank, every 2-rank shape, and the 4-rank x-pencil.
const X_GRADED_LADDER: &[([i32; 3], &str)] = &[
    ([1, 1, 1], "1 rank"),
    ([2, 1, 1], "2 x-pencil"),
    ([1, 2, 1], "2 y-pencil"),
    ([1, 1, 2], "2 z-pencil"),
    ([4, 1, 1], "4 x-pencil"),
];

#[test]
fn an_x_graded_ghost_equals_its_owner_bitwise_at_one_and_two_ranks() {
    // Bitwise, not nearly: `CellOracle::centre` is a function of the *global*
    // integer index, so `got == want` is a meaningful comparison and is what
    // `tally_ghosts` reports through `face_max_abs_err`/`diagonal_max_abs_err`.
    // Pass band: both maxima exactly 0.0, no unowned cell written, and a
    // non-vacuity floor (the wrap must have owned at least one ghost and the
    // plan must have had at least one owned face ghost).
    for &(topology, periodicity, pname) in &[
        (HaloTopology::FaceOnly, HaloPeriodicity::ALL, "all axes"),
        (HaloTopology::Full26, HaloPeriodicity::ALL, "all axes"),
        // The wall-resolved shape this axis exists for: a physical wall on the
        // graded axis, periodic in the two homogeneous ones.
        (
            HaloTopology::Full26,
            HaloPeriodicity::on([false, true, true]),
            "y and z",
        ),
    ] {
        for &(decomp, label) in X_GRADED_LADDER {
            let probe = x_graded_cfg(2);
            let cfg = x_graded_cfg(widest_ng(&probe, decomp));
            let what = format!(
                "x-graded {label} decomp {decomp:?} ng={} {topology:?} periodic {pname}",
                cfg.ng
            );
            let (t, wrapped) = run_rung(&cfg, decomp, topology, periodicity, &what);
            let c = &t.counts;
            assert!(
                t.passes(topology.covers_diagonals()),
                "{what}: tally {c:?} (face max |err| {:.3e}, diagonal {:.3e})",
                t.face_max_abs_err,
                t.diagonal_max_abs_err
            );
            assert_eq!(
                t.face_max_abs_err, 0.0,
                "{what}: a face ghost is not bitwise exact"
            );
            if topology.covers_diagonals() {
                assert_eq!(
                    t.diagonal_max_abs_err, 0.0,
                    "{what}: a diagonal ghost is not bitwise exact"
                );
            }
            assert!(wrapped > 0, "{what}: the wrap owned no ghost at all");
            assert!(c.face_ghosts > 0, "{what}: no owned face ghost");
            assert_eq!(
                c.outside_writes, 0,
                "{what}: the plan wrote {} cell(s) with no owner anywhere",
                c.outside_writes
            );
        }
    }
}

#[test]
fn an_x_graded_periodic_run_is_bitwise_partition_invariant() {
    // The strongest statement available without a launcher: 12 steps of a
    // fully periodic 27-point relaxation, gathered in global index order and
    // reduced to a digest of the raw IEEE-754 bytes, must give the *same 64
    // bits* at every shape as it does serially. Pass band: equality of the
    // digest, i.e. zero tolerance.
    const STEPS: usize = 12;
    let cfg = x_graded_cfg(1);
    let reference = run_digest(&cfg, [1, 1, 1], HaloPeriodicity::ALL, STEPS);
    for &(decomp, label) in X_GRADED_LADDER {
        let got = run_digest(&cfg, decomp, HaloPeriodicity::ALL, STEPS);
        assert_eq!(
            got, reference,
            "x-graded {label} decomp {decomp:?}: digest {got} != serial {reference} after \
             {STEPS} steps of a fully periodic 27-point relaxation. The graded-x halo is not \
             partition-invariant on this decomposition."
        );
    }
    // Non-vacuity: the x grading must actually have changed the run, or this
    // gate is the uniform-x gate wearing a different name.
    let uniform = run_digest(&base_cfg(1, false), [1, 1, 1], HaloPeriodicity::ALL, STEPS);
    assert_ne!(
        reference, uniform,
        "grading x made no difference to the relaxed field"
    );
}
