//! `UniformMesh`'s **declared per-cell face accumulation order**, proved
//! partition-independent — and the defect it replaces, reproduced so the gate
//! cannot quietly become vacuous.
//!
//! # The property
//!
//! A finite-volume update does not get to choose its own summation order. The
//! order a cell's six face contributions arrive in is whatever order the mesh
//! emitted its faces in, and floating-point addition is not associative. So if
//! the emission order depends on where the partition falls, the identical
//! physics lands on a different last bit at a different rank count, and every
//! bitwise rank-invariance gate built on top of it is passing by luck.
//!
//! [`UniformMesh`] now declares the order: **axis-major, plane-ascending**, so
//! every cell — interior, on a subdomain edge, or on a physical boundary —
//! receives its contributions as `x-lo, x-hi, y-lo, y-hi, z-lo, z-hi`, on every
//! decomposition. This file gates that four ways:
//!
//! 1. **Structurally** (`the_declared_per_cell_face_order_holds_on_every_rank`):
//!    for every local cell of every rank of every process grid, the `(axis,
//!    sign)` sequence of the faces touching it, in emission order, is exactly
//!    that sequence. No arithmetic, so it cannot be satisfied by a coincidence
//!    of round-off.
//! 2. **Arithmetically** (`cell_sums_are_bitwise_identical_at_1_2_4_and_8_ranks`):
//!    a deterministic, deliberately order-sensitive per-face quantity is
//!    accumulated with the production `acc[owner] += q; acc[other] -= q;`
//!    idiom, gathered in global index order, and digested over its raw IEEE-754
//!    bytes. Every rank count and process grid must give the serial run's **same
//!    64 bits**.
//! 3. **Face geometry** (`face_geometry_is_bitwise_partition_independent`): the
//!    centroid and area a face carries, keyed by its *global* identity, must be
//!    bitwise equal on every decomposition. An order alone is not enough — a
//!    cross-rank face whose centroid depends on which rank emitted it defeats
//!    any position-dependent flux (MMS forcing, analytic boundary states, body
//!    forces).
//! 4. **Non-vacuously** (`the_legacy_cell_major_order_really_did_depend_on_the_partition`
//!    and `the_quantity_is_order_sensitive_at_all`): the superseded cell-major
//!    order, re-implemented here from the public `StructuredMesh` API, is shown
//!    to give a *different* digest serial versus partitioned — so the gate above
//!    is measuring something real — and any permutation of a cell's six
//!    contributions is shown to move the digest.
//!
//! # Why this lives in field's own tests and not behind `mpirun`
//!
//! The quantity accumulated here is a function of face geometry only, so no rank
//! ever needs a neighbour's *data*: there is nothing for a halo exchange to
//! carry and nothing a communicator could contribute. What is under test is the
//! face emission itself. Building every rank's `UniformMesh` for a process grid
//! in one process and running the loop on each is therefore the complete test,
//! and a strictly stronger one than a launcher gives — it reaches process grids
//! (`[1,2,2]`, `[4,1,1]`) that a fixed `mpirun -n` ladder never visits. The same
//! approach, for the same reason, is what `tests/periodic_halo_ladder.rs` uses.

use field_core::invariance::{digest_f64, global_index};
use field_core::uniform::{extent_offset, factor_decomposition};
use field_core::{FvMesh, HaloPeriodicity, HaloTopology, StructuredMesh, UniformMesh};
use field_core::{UniformMesh as Mesh, UniformMeshConfig};
use std::collections::BTreeMap;

/// The global grid. Deliberately coprime-ish on every axis so the remainder
/// partition gives ranks *unequal* extents on every rung — an edge cell on one
/// rank is an interior cell on another, which is exactly the situation the old
/// order got wrong.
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
        // Grade x *and* y: a graded axis is where ghost geometry and owner
        // geometry part company, and x is the newest of the three axes to
        // support grading at all.
        cfg.x_edges = Some(UniformMeshConfig::geometric_edges(cfg.nx, -0.3, 1.7, 1.17));
        cfg.y_edges = Some(UniformMeshConfig::geometric_edges(cfg.ny, 0.0, 1.0, 1.12));
    }
    cfg
}

fn global_of(cfg: &UniformMeshConfig) -> [usize; 3] {
    [cfg.nx, cfg.ny, cfg.nz]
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

/// Every rank's mesh for one process grid, or `None` if the grid is refused
/// (a ghost band wider than some rank's interior). A refusal is a legitimate
/// outcome for a fine grid on a small mesh, not a failure — but the callers
/// below count how many grids actually ran, so a refusal can never make the
/// gate vacuous.
fn build_all(
    cfg: &UniformMeshConfig,
    decomp: [i32; 3],
    periodicity: HaloPeriodicity,
) -> Option<Vec<UniformMesh>> {
    let mut out = Vec::new();
    for pos in positions(decomp) {
        match Mesh::try_from_config_decomposed_periodic(
            cfg,
            decomp,
            pos,
            HaloTopology::FaceOnly,
            periodicity,
        ) {
            Ok(m) => out.push(m),
            Err(_) => return None,
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// The per-face quantity
// ---------------------------------------------------------------------------

/// Per-axis magnitudes, fourteen orders of magnitude apart end to end.
///
/// This is what makes the gate able to *see* a reordering. Six addends of
/// comparable size sum to nearly the same `f64` in any order; six addends
/// spanning `1e7 … 1e-7` do not — the small ones are absorbed or not depending
/// on what is already in the accumulator, so a permutation of the six moves the
/// result by far more than one ulp of the small terms.
const AXIS_SCALE: [f64; 3] = [1.0e7, 1.0, 1.0e-7];

/// A deterministic function of a face's own geometry: no state, no cell index,
/// no rank. `signed_area` is the face's area-weighted normal component along
/// `axis`, so the quantity is *antisymmetric* under the normal flip a face gets
/// when the other side of it emits it — which is the property that lets the two
/// ranks sharing a face agree without communicating.
fn face_q(axis: usize, centroid: [f64; 3], signed_area: f64) -> f64 {
    let shape = 1.0
        + 0.5 * (31.0 * centroid[0]).sin()
        + 0.25 * (17.0 * centroid[1]).cos()
        + 0.125 * (11.0 * centroid[2]).sin();
    AXIS_SCALE[axis] * shape * signed_area
}

/// The axis a Cartesian face's normal lies on, and the signed area on it.
fn axis_of(area_normal: [f64; 3]) -> (usize, f64) {
    let mut axis = 0usize;
    for d in 1..3 {
        if area_normal[d].abs() > area_normal[axis].abs() {
            axis = d;
        }
    }
    (axis, area_normal[axis])
}

/// The production FV accumulation: one `for_each_face` pass, `+q` into `owner`
/// and `-q` into `other`. Ghost cells are written exactly as a real solver
/// writes them (and, exactly as in a real solver, never read back).
fn accumulate(m: &UniformMesh) -> Vec<f64> {
    let mut acc = vec![0.0f64; m.n_cells_total()];
    m.for_each_face(&mut |f| {
        let (axis, signed_area) = axis_of(f.area_normal);
        let q = face_q(axis, f.centroid, signed_area);
        acc[f.owner] += q;
        acc[f.other] -= q;
    });
    acc
}

/// Gather every rank's interior cells into one array in **global index order**,
/// independently of who owns what. A hole is a hard failure, not a silently
/// wrong digest.
fn gather(cfg: &UniformMeshConfig, decomp: [i32; 3], meshes: &[UniformMesh]) -> Vec<f64> {
    let global = global_of(cfg);
    let mut out = vec![f64::NAN; global[0] * global[1] * global[2]];
    let mut written = 0usize;
    for (r, m) in meshes.iter().enumerate() {
        let (_, pos) = m.process_grid();
        let (extent, offset) = extent_offset(global, decomp, pos);
        let acc = accumulate(m);
        for i in 0..extent[0] {
            for j in 0..extent[1] {
                for k in 0..extent[2] {
                    let g = [offset[0] + i, offset[1] + j, offset[2] + k];
                    let gi = global_index(g, global);
                    assert!(
                        out[gi].is_nan(),
                        "rank {r} wrote global cell {g:?} a second time: the gather overlaps"
                    );
                    out[gi] = acc[m.idx(i, j, k)];
                    written += 1;
                }
            }
        }
    }
    assert_eq!(
        written,
        out.len(),
        "the gather covered {written} of {} global cells",
        out.len()
    );
    assert!(
        !out.iter().any(|v| v.is_nan()),
        "a global cell was never written"
    );
    out
}

/// The process grids every arm below walks: the `1 / 2 / 4 / 8` rank ladder the
/// goal names, taken through the production `factor_decomposition`, plus forced
/// pencil and slab grids that put the split on each axis in turn (an x-only
/// split never exercises a y subdomain edge).
fn grids(global: [usize; 3]) -> Vec<(String, [i32; 3])> {
    let mut v = Vec::new();
    for size in [1i32, 2, 4, 8] {
        let d = factor_decomposition(size, global).expect("ladder rank count must decompose");
        v.push((format!("{size} rank(s), auto {d:?}"), d));
    }
    for d in [
        [2, 1, 1],
        [1, 2, 1],
        [1, 1, 2],
        [2, 2, 1],
        [2, 1, 2],
        [1, 2, 2],
        [2, 2, 2],
        [4, 1, 1],
        [1, 4, 1],
        [1, 1, 4],
        [4, 2, 1],
        [8, 1, 1],
    ] {
        v.push((format!("forced {d:?}"), d));
    }
    v
}

// ---------------------------------------------------------------------------
// 1 — the declared order, structurally
// ---------------------------------------------------------------------------

/// `axis * 2 + (hi as usize)`, the direction key the declared order is stated
/// in: `0 = x-lo, 1 = x-hi, 2 = y-lo, 3 = y-hi, 4 = z-lo, 5 = z-hi`.
const DECLARED: [u8; 6] = [0, 1, 2, 3, 4, 5];

#[test]
fn the_declared_per_cell_face_order_holds_on_every_rank() {
    let mut grids_run = 0usize;
    let mut cells_checked = 0usize;
    for stretch in [false, true] {
        let cfg = base_cfg(2, stretch);
        let global = global_of(&cfg);
        for (what, decomp) in grids(global) {
            for periodicity in [HaloPeriodicity::NONE, HaloPeriodicity::ALL] {
                let Some(meshes) = build_all(&cfg, decomp, periodicity) else {
                    continue;
                };
                grids_run += 1;
                for (r, m) in meshes.iter().enumerate() {
                    // The emission-order sequence of direction keys for every
                    // cell, from both sides of every face.
                    let mut seq: Vec<Vec<u8>> = vec![Vec::new(); m.n_cells_total()];
                    m.for_each_face(&mut |f| {
                        let (axis, signed_area) = axis_of(f.area_normal);
                        assert_ne!(signed_area, 0.0, "{what} rank {r}: zero-area face");
                        let hi_from_owner = signed_area > 0.0;
                        #[allow(clippy::cast_possible_truncation)]
                        let key = |hi: bool| (axis * 2 + usize::from(hi)) as u8;
                        seq[f.owner].push(key(hi_from_owner));
                        seq[f.other].push(key(!hi_from_owner));
                    });
                    for (c, cell_seq) in seq.iter().enumerate() {
                        if !m.is_local_cell(c) {
                            continue;
                        }
                        assert_eq!(
                            cell_seq.as_slice(),
                            &DECLARED[..],
                            "{what} rank {r} (local dims {:?}, stretch={stretch}) cell {c}: \
                             faces arrived as {cell_seq:?}, not the declared \
                             x-lo,x-hi,y-lo,y-hi,z-lo,z-hi",
                            m.dims(),
                        );
                        cells_checked += 1;
                    }
                }
            }
        }
    }
    assert!(
        grids_run >= 20,
        "only {grids_run} process grids ran; the arm is thin"
    );
    assert!(cells_checked > 50_000, "only {cells_checked} cells checked");
    println!("COUNT declared_order grids={grids_run} local_cells_checked={cells_checked}");
}

// ---------------------------------------------------------------------------
// 2 — the same bits at 1, 2, 4 and 8 ranks
// ---------------------------------------------------------------------------

#[test]
fn cell_sums_are_bitwise_identical_at_1_2_4_and_8_ranks() {
    for stretch in [false, true] {
        for ng in [1usize, 2, 3] {
            let cfg = base_cfg(ng, stretch);
            let global = global_of(&cfg);
            for periodicity in [HaloPeriodicity::NONE, HaloPeriodicity::ALL] {
                let serial = build_all(&cfg, [1, 1, 1], periodicity)
                    .expect("the serial mesh must always build");
                let want_field = gather(&cfg, [1, 1, 1], &serial);
                let want = digest_f64(&want_field);
                // Non-vacuity, part one: the field is actually populated, and
                // populated with distinct values, so "bitwise equal" is not a
                // statement about a constant. Part two — that permuting a cell's
                // six addends *moves* this digest, which is what makes bitwise
                // agreement across partitions mean something — is
                // `the_quantity_is_order_sensitive_at_all` below. (The dynamic
                // range the probe needs is *within* a cell's six addends, not
                // across cells: every cell's sum is dominated by its two x
                // faces, so the gathered field is smooth even though each entry
                // is a sum over 1e7 … 1e-7.)
                let mut distinct: Vec<u64> = want_field.iter().map(|v| v.to_bits()).collect();
                distinct.sort_unstable();
                distinct.dedup();
                assert!(
                    distinct.len() * 2 > want_field.len(),
                    "only {} distinct values in {} cells",
                    distinct.len(),
                    want_field.len()
                );

                let mut ran = 0usize;
                for (what, decomp) in grids(global) {
                    let Some(meshes) = build_all(&cfg, decomp, periodicity) else {
                        continue;
                    };
                    let got = digest_f64(&gather(&cfg, decomp, &meshes));
                    assert_eq!(
                        got,
                        want,
                        "ng={ng} stretch={stretch} periodic={} — {what}: digest \
                         {got:016x} != serial {want:016x}",
                        periodicity != HaloPeriodicity::NONE
                    );
                    ran += 1;
                }
                assert!(ran >= 10, "only {ran} grids ran at ng={ng}");
                println!(
                    "COUNT cell_sums ng={ng} stretch={stretch} periodic={} grids={ran} \
                     cells={} serial_digest={want:016x}",
                    periodicity != HaloPeriodicity::NONE,
                    want_field.len()
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3 — the face's own geometry, keyed by global identity
// ---------------------------------------------------------------------------

/// A face's global identity: `(axis, global plane index, the two global
/// transverse cell indices)`. Two decompositions that emit the same physical
/// face must agree on this key *and* on the geometry under it.
type FaceKey = (usize, usize, usize, usize);

/// Every face this rank emits, keyed globally, with the geometry it carries.
/// The signed area is normalised to the `+axis` convention so that the same
/// physical face emitted from either side compares equal.
fn face_table(
    cfg: &UniformMeshConfig,
    decomp: [i32; 3],
    meshes: &[UniformMesh],
) -> BTreeMap<FaceKey, (f64, f64)> {
    let global = global_of(cfg);
    let mut out = BTreeMap::new();
    for m in meshes {
        let (_, pos) = m.process_grid();
        let (_, offset) = extent_offset(global, decomp, pos);
        let ng = m.n_ghost();
        m.for_each_face(&mut |f| {
            let (axis, signed_area) = axis_of(f.area_normal);
            // Raw per-axis indices of the owner, hence of the plane: the owner
            // is the low-side cell for a `+axis` normal and the high-side cell
            // for a `-axis` one.
            let (ir, jr, kr) = {
                let total = m.total_dims();
                let c = f.owner;
                (
                    c / (total[1] * total[2]),
                    (c / total[2]) % total[1],
                    c % total[2],
                )
            };
            let raw = [ir, jr, kr];
            let mut g = [0usize; 3];
            for d in 0..3 {
                g[d] = offset[d] + raw[d] - ng;
            }
            // Plane index along `axis`: the owner's own global index for a
            // `+axis` face (the plane on its low side is `g`, its high side
            // `g+1`), and the owner's index for a `-axis` face is the plane.
            let plane = if signed_area > 0.0 {
                g[axis] + 1
            } else {
                g[axis]
            };
            let (t1, t2) = ((axis + 1) % 3, (axis + 2) % 3);
            let key = (axis, plane, g[t1], g[t2]);
            let geom = (f.centroid[axis], signed_area.abs());
            if let Some(prev) = out.insert(key, geom) {
                // Two ranks (or the two sides within a rank, on a periodic
                // wrap) saw the same face. Both must have computed the same
                // bits, which is the whole claim.
                assert_eq!(
                    prev, geom,
                    "face {key:?}: one emission gave {prev:?}, another {geom:?}"
                );
            }
        });
    }
    out
}

#[test]
fn face_geometry_is_bitwise_partition_independent() {
    for stretch in [false, true] {
        let cfg = base_cfg(2, stretch);
        let global = global_of(&cfg);
        let serial =
            build_all(&cfg, [1, 1, 1], HaloPeriodicity::NONE).expect("serial mesh must build");
        let want = face_table(&cfg, [1, 1, 1], &serial);
        assert_eq!(
            want.len(),
            (global[0] + 1) * global[1] * global[2]
                + global[0] * (global[1] + 1) * global[2]
                + global[0] * global[1] * (global[2] + 1),
            "the serial face table is not the global face count"
        );
        let mut ran = 0usize;
        for (what, decomp) in grids(global) {
            let Some(meshes) = build_all(&cfg, decomp, HaloPeriodicity::NONE) else {
                continue;
            };
            let got = face_table(&cfg, decomp, &meshes);
            assert_eq!(
                got.len(),
                want.len(),
                "{what}: {} faces, want {}",
                got.len(),
                want.len()
            );
            for (key, g) in &got {
                let w = want
                    .get(key)
                    .unwrap_or_else(|| panic!("{what}: face {key:?} is new"));
                assert_eq!(
                    (g.0.to_bits(), g.1.to_bits()),
                    (w.0.to_bits(), w.1.to_bits()),
                    "{what} stretch={stretch}: face {key:?} carries centroid/area \
                     {g:?}, serial carries {w:?}"
                );
            }
            ran += 1;
        }
        assert!(ran >= 10, "only {ran} grids ran");
        println!(
            "COUNT face_geometry stretch={stretch} grids={ran} faces_per_grid={}",
            want.len()
        );
    }
}

// ---------------------------------------------------------------------------
// 4 — non-vacuity: the defect, and the sensitivity of the probe
// ---------------------------------------------------------------------------

/// The **superseded** cell-major emission order, re-implemented from the public
/// `StructuredMesh` API so it survives the implementation it describes being
/// deleted: for each interior cell in `(i,j,k)` order emit `+x`, then `-x` only
/// if `i == 0`, then `+y`, then `-y` only if `j == 0`, then `+z`, then `-z` only
/// if `k == 0` — with the low face's centroid taken from the *owner* (`cc -
/// dx/2`), as it was.
///
/// This is what FIELD emitted until 2026-12-05. It is kept here as the gate's
/// control: it must disagree between serial and partitioned, or arm 2 above
/// proves nothing.
fn accumulate_legacy_order(m: &UniformMesh) -> Vec<f64> {
    let [ni, nj, nk] = m.dims();
    let ng = m.n_ghost();
    let mut acc = vec![0.0f64; m.n_cells_total()];
    let emit = |acc: &mut Vec<f64>,
                owner: usize,
                other: usize,
                axis: usize,
                centroid: [f64; 3],
                signed_area: f64| {
        let q = face_q(axis, centroid, signed_area);
        acc[owner] += q;
        acc[other] -= q;
    };
    for i in 0..ni {
        for j in 0..nj {
            for k in 0..nk {
                let owner = m.idx(i, j, k);
                let cc = m.cell_centroid(owner);
                let d = [m.spacing(0, i), m.spacing(1, j), m.spacing(2, k)];
                let area = [d[1] * d[2], d[0] * d[2], d[0] * d[1]];
                let raw = [i + ng, j + ng, k + ng];
                let lo_edge = [i == 0, j == 0, k == 0];
                for axis in 0..3 {
                    // the positive face
                    let mut up = raw;
                    up[axis] += 1;
                    let mut c_hi = cc;
                    c_hi[axis] += 0.5 * d[axis];
                    emit(
                        &mut acc,
                        owner,
                        m.idx_raw(up[0], up[1], up[2]),
                        axis,
                        c_hi,
                        area[axis],
                    );
                    // the negative face, only at the low edge of this rank
                    if lo_edge[axis] {
                        let mut dn = raw;
                        dn[axis] -= 1;
                        let mut c_lo = cc;
                        c_lo[axis] -= 0.5 * d[axis];
                        emit(
                            &mut acc,
                            owner,
                            m.idx_raw(dn[0], dn[1], dn[2]),
                            axis,
                            c_lo,
                            -area[axis],
                        );
                    }
                }
            }
        }
    }
    acc
}

fn gather_with(
    cfg: &UniformMeshConfig,
    decomp: [i32; 3],
    meshes: &[UniformMesh],
    f: impl Fn(&UniformMesh) -> Vec<f64>,
) -> Vec<f64> {
    let global = global_of(cfg);
    let mut out = vec![0.0f64; global[0] * global[1] * global[2]];
    for m in meshes {
        let (_, pos) = m.process_grid();
        let (extent, offset) = extent_offset(global, decomp, pos);
        let acc = f(m);
        for i in 0..extent[0] {
            for j in 0..extent[1] {
                for k in 0..extent[2] {
                    let g = [offset[0] + i, offset[1] + j, offset[2] + k];
                    out[global_index(g, global)] = acc[m.idx(i, j, k)];
                }
            }
        }
    }
    out
}

#[test]
fn the_legacy_cell_major_order_really_did_depend_on_the_partition() {
    // The control for arm 2. Under the old cell-major emission the identical
    // physics summed each subdomain-edge cell's six faces in a different order
    // from the serial run, so the gathered field differs — and it differs by far
    // more than a last bit, because the six addends span 1e7 … 1e-7.
    let cfg = base_cfg(2, true);
    let serial = build_all(&cfg, [1, 1, 1], HaloPeriodicity::NONE).unwrap();
    let legacy_serial = gather_with(&cfg, [1, 1, 1], &serial, accumulate_legacy_order);
    let mut differing_grids = 0usize;
    let mut worst_cells = 0usize;
    for decomp in [[2, 1, 1], [1, 2, 1], [1, 1, 2], [2, 2, 2], [4, 2, 1]] {
        let Some(meshes) = build_all(&cfg, decomp, HaloPeriodicity::NONE) else {
            continue;
        };
        let legacy = gather_with(&cfg, decomp, &meshes, accumulate_legacy_order);
        let n_diff = legacy
            .iter()
            .zip(&legacy_serial)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert!(
            n_diff > 0,
            "{decomp:?}: the legacy order happened to agree with serial here, so this \
             control says nothing; pick a quantity or a grid that exposes it"
        );
        worst_cells = worst_cells.max(n_diff);
        differing_grids += 1;

        // ...and the *declared* order, on the very same meshes, agrees bitwise.
        let fixed = gather_with(&cfg, decomp, &meshes, accumulate);
        let fixed_serial = gather_with(&cfg, [1, 1, 1], &serial, accumulate);
        assert_eq!(
            digest_f64(&fixed),
            digest_f64(&fixed_serial),
            "{decomp:?}: the declared order did not reproduce serial"
        );
    }
    assert_eq!(
        differing_grids, 5,
        "every grid in the control list must have run"
    );
    assert!(
        worst_cells > 100,
        "the legacy order disagreed on only {worst_cells} cells"
    );
    println!(
        "COUNT legacy_control grids={differing_grids} worst_cells_differing={worst_cells} \
         of {}",
        legacy_serial.len()
    );
}

#[test]
fn the_quantity_is_order_sensitive_at_all() {
    // The floor under every arm above: if the six contributions summed to the
    // same bits in any order, "bitwise identical across partitions" would be a
    // statement about nothing. Sum each cell's six faces in a rotated order and
    // the digest must move.
    let cfg = base_cfg(2, true);
    let m = Mesh::from_config(&cfg);
    let mut per_cell: Vec<Vec<f64>> = vec![Vec::new(); m.n_cells_total()];
    m.for_each_face(&mut |f| {
        let (axis, signed_area) = axis_of(f.area_normal);
        let q = face_q(axis, f.centroid, signed_area);
        per_cell[f.owner].push(q);
        per_cell[f.other].push(-q);
    });
    let sum_rotated = |by: usize| -> Vec<f64> {
        let mut out = Vec::new();
        for i in 0..cfg.nx {
            for j in 0..cfg.ny {
                for k in 0..cfg.nz {
                    let v = &per_cell[m.idx(i, j, k)];
                    let n = v.len();
                    let mut s = 0.0f64;
                    for t in 0..n {
                        s += v[(t + by) % n];
                    }
                    out.push(s);
                }
            }
        }
        out
    };
    for i in 0..cfg.nx {
        for j in 0..cfg.ny {
            for k in 0..cfg.nz {
                assert_eq!(
                    per_cell[m.idx(i, j, k)].len(),
                    6,
                    "cell ({i},{j},{k}) was touched by {} faces, not 6",
                    per_cell[m.idx(i, j, k)].len()
                );
            }
        }
    }
    let base = sum_rotated(0);
    let mut moved = 0usize;
    for by in 1..6 {
        if digest_f64(&sum_rotated(by)) != digest_f64(&base) {
            moved += 1;
        }
    }
    assert_eq!(moved, 5, "only {moved} of 5 rotations moved the digest");
    println!("COUNT order_sensitivity rotations_that_moved_the_digest={moved} of 5");
}

// ---------------------------------------------------------------------------
// The face set itself is unchanged by the reordering
// ---------------------------------------------------------------------------

#[test]
fn the_reordering_changed_no_face_count_and_no_patch_tag() {
    // The reorder must be a permutation, not a different mesh: the same number
    // of faces, the same number of physical-boundary faces per side, and the
    // same closed-cell area sum. (The area/moment identities themselves are
    // gated in `uniform.rs`'s own tests and in `bench_mesh_identities`.)
    for stretch in [false, true] {
        let cfg = base_cfg(2, stretch);
        let (nx, ny, nz) = (cfg.nx, cfg.ny, cfg.nz);
        let m = Mesh::from_config(&cfg);
        let mut faces = 0usize;
        let mut by_side = [0usize; 6];
        let mut area = vec![[0.0f64; 3]; m.n_cells_total()];
        m.for_each_face(&mut |f| {
            faces += 1;
            if let Some(p) = f.patch {
                by_side[p as usize] += 1;
            }
            for a in 0..3 {
                area[f.owner][a] += f.area_normal[a];
                area[f.other][a] -= f.area_normal[a];
            }
        });
        assert_eq!(faces, 3 * nx * ny * nz + ny * nz + nx * nz + nx * ny);
        println!("COUNT face_set stretch={stretch} faces={faces} boundary={by_side:?}");
        assert_eq!(
            by_side,
            [ny * nz, ny * nz, nx * nz, nx * nz, nx * ny, nx * ny]
        );
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let c = m.idx(i, j, k);
                    let (dx, dy, dz) = (m.spacing(0, i), m.spacing(1, j), m.spacing(2, k));
                    let biggest = (dy * dz).max(dx * dz).max(dx * dy);
                    for (a, &sum_a) in area[c].iter().enumerate() {
                        assert!(
                            sum_a.abs() <= 2e-16 * biggest,
                            "Sum n_{a} at ({i},{j},{k}) is {sum_a:e}",
                        );
                    }
                }
            }
        }
    }
}
