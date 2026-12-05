//! bench_halo_partition — FIELD's MPI-correctness gate.
//!
//! # Why this exists
//!
//! Before this bench, `examples/VERIFICATION.md` recorded `UniformMesh`'s MPI
//! decomposition as "a hole, not a gate": four serial unit tests inspected the
//! decomposition *metadata*, `crates/field_core/src/halo.rs` carried **zero**
//! `#[test]`s, and no test or example ever built a `UniformMesh` on more than one
//! real rank and moved data through it. Every `dev_field_efvm` result rides on
//! that path. This binary is the missing end-to-end gate.
//!
//! # The three checks
//!
//! 1. **`halo`** (multi-rank) — fill every interior cell with a non-symmetric
//!    analytic function of its *global* cell index, poison every ghost, exchange,
//!    and require each received ghost to be **bitwise** equal to the value its
//!    owner computed. Ghosts are classified by how many axes they lie outside the
//!    interior on (1 = face, 2 = edge, 3 = corner) and reported separately, so the
//!    face-only limitation documented in `halo.rs` is *measured* rather than
//!    assumed. Also gates reverse (ghost → owner, accumulate) exchange, the
//!    no-write-outside-the-plan negative control, and the widest ghost width the
//!    plan can carry.
//! 2. **`advect`** (multi-rank) — N steps of a deterministic sign-mixed donor-cell
//!    upwind advection, gathered to rank 0 in global index order and reduced to a
//!    64-bit digest of the raw IEEE-754 bytes. `sweep.py` requires the digest at
//!    2, 3, 4, 6 and 8 ranks — and at forced pencil decompositions — to equal the
//!    single-rank digest exactly.
//! 3. **`amr`** (serial) — across a real refinement jump (`field_amr::ForestMesh`,
//!    a coarse base grid with 2x2x2-split blocks) and on the uniform
//!    `MeshHierarchy` ladder: prolongation/restriction conserve the cell integral
//!    `Σ V_c u_c` to round-off, `R(P(x)) = x` exactly, and `R` is the adjoint of
//!    `P` under the volume-weighted inner product.
//!
//! # The oracle, and why bitwise comparison is legitimate
//!
//! Every expected value is a pure function of a cell's **global integer index**,
//! not of its floating-point centroid. Two ranks that hold the same global cell
//! (one as owner, one as ghost) therefore evaluate the identical expression on the
//! identical inputs, so an exact bit comparison is meaningful and not a
//! floating-point accident. Interior cells are *filled* from
//! `FvMesh::cell_centroid` — the production geometry — so the bit comparison also
//! pins the owner's interior geometry to the global oracle.
//!
//! The advection stencil deliberately takes its grid spacing from the config
//! (`(hi - lo) / n`) rather than from `StructuredMesh::spacing`, because a rank's
//! ghost-band spacing is *extrapolated* from its local edges rather than sliced
//! from the global edge array. That difference is reported as a measurement
//! (`ghost_geom_max_dev`), not hidden.

use std::env;
use std::fs;
use std::process;

use field_amr::{ForestConfig, ForestMesh};
use field_core::prelude::*;
use field_core::uniform::{factor_decomposition, rank_position};
use field_core::{
    halo_exchange_forward_all, halo_exchange_reverse_all, HaloPlanError, HaloTopology,
    MeshHierarchy,
};
use grass_app::prelude::*;
use grass_io::{load_toml, Config};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, CommResource, MpiCommBackend};
use serde::Deserialize;

/// Value written into every ghost cell before an exchange. Any ghost still
/// holding it afterwards was not written by the halo plan.
const POISON: f64 = -1.234_567_890_123_45e30;

// ───────────────────────── configuration ─────────────────────────

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
struct HaloCase {
    ng_ladder: Vec<usize>,
    stretch_y: bool,
    stretch_ratio: f64,
    /// Also probe `ng = thinnest split-axis extent + 1`, which no rank can pack:
    /// the plan must *refuse* it. Before the refusal existed the bench skipped
    /// these rather than trigger the corruption.
    probe_overwide: bool,
    /// Also probe `ng = thinnest split-axis extent`, the *widest* ghost band a
    /// `UniformMesh` halo plan can carry on this decomposition — one layer below
    /// the refusal. At that width the send block is the rank's whole interior on
    /// the thinnest split axis, so every index the packer emits sits at the edge
    /// of the legal range. The fixed `ng_ladder` never reaches it except by
    /// coincidence, which would leave the goal's "widest stencil halo.rs
    /// supports" claim resting on `ng = 3`.
    probe_widest: bool,
}

impl Default for HaloCase {
    fn default() -> Self {
        Self {
            ng_ladder: vec![1, 2, 3],
            stretch_y: false,
            stretch_ratio: 1.12,
            probe_overwide: true,
            probe_widest: true,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
struct AdvectCase {
    steps: usize,
    velocity: [f64; 3],
    dt: f64,
    /// Relaxation coefficient of the 27-point stencil variant (`--stencil
    /// box27`). Total stencil weight is 14, so this must stay below 1/14 for the
    /// explicit update to be stable.
    box27_coef: f64,
}

impl Default for AdvectCase {
    fn default() -> Self {
        Self {
            steps: 40,
            velocity: [0.7, -0.45, 0.3],
            dt: 0.01,
            box27_coef: 0.05,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
struct AmrCase {
    base: [usize; 3],
    refine: Vec<[usize; 3]>,
    hierarchy_base: [usize; 3],
    hierarchy_levels: usize,
    hierarchy_stretch_ratio: f64,
}

impl Default for AmrCase {
    fn default() -> Self {
        Self {
            base: [6, 5, 4],
            refine: vec![[2, 2, 1], [3, 2, 1], [2, 3, 2]],
            hierarchy_base: [24, 16, 8],
            hierarchy_levels: 3,
            hierarchy_stretch_ratio: 1.12,
        }
    }
}

// ───────────────────────── field stores ─────────────────────────

/// Three columns so the registry path (`halo_exchange_forward_all`) moves an
/// interleaved multi-store, multi-component payload rather than one scalar:
/// a scalar, a 3-vector, and a reverse-only accumulator.
#[derive(FieldData, Default)]
struct Probe {
    #[forward]
    u: Vec<f64>,
    #[forward]
    v: Vec<[f64; 3]>,
    #[reverse]
    r: Vec<f64>,
}

/// The advected scalar.
#[derive(FieldData, Default)]
struct Advected {
    #[forward]
    u: Vec<f64>,
}

// ───────────────────────── geometry oracle ─────────────────────────

/// Global cell edges along one axis: uniform, or geometrically stretched with
/// ratio `q` (renormalised so the total length is unchanged).
fn global_edges(n: usize, lo: f64, hi: f64, q: f64) -> Vec<f64> {
    if q == 1.0 {
        return (0..=n)
            .map(|i| lo + (i as f64) * (hi - lo) / (n as f64))
            .collect();
    }
    let mut w = Vec::with_capacity(n);
    let mut s = 1.0;
    let mut tot = 0.0;
    for _ in 0..n {
        w.push(s);
        tot += s;
        s *= q;
    }
    let mut e = Vec::with_capacity(n + 1);
    let mut x = lo;
    e.push(x);
    for wi in &w {
        x += (hi - lo) * wi / tot;
        e.push(x);
    }
    // Pin the far edge exactly so the domain length carries no drift.
    let last = e.len() - 1;
    e[last] = hi;
    e
}

/// The global oracle: a cell centre from a global integer index, computed exactly
/// as `UniformMesh` computes it for an interior cell it owns.
struct Oracle {
    origin: Vec3,
    dx: f64,
    y_edges: Vec<f64>,
    z_edges: Vec<f64>,
}

impl Oracle {
    fn new(cfg: &UniformMeshConfig) -> Self {
        Self {
            origin: cfg.bounds_lo,
            dx: (cfg.bounds_hi[0] - cfg.bounds_lo[0]) / cfg.nx as f64,
            y_edges: cfg
                .y_edges
                .clone()
                .unwrap_or_else(|| global_edges(cfg.ny, cfg.bounds_lo[1], cfg.bounds_hi[1], 1.0)),
            z_edges: cfg
                .z_edges
                .clone()
                .unwrap_or_else(|| global_edges(cfg.nz, cfg.bounds_lo[2], cfg.bounds_hi[2], 1.0)),
        }
    }

    /// Cell centre of global index `g`. The x term reproduces
    /// `UniformMesh::x_center_raw`'s expression term-for-term, and the y/z terms
    /// reproduce the midpoint of the two global edges that `build_local_arrays`
    /// slices for an interior cell — so an owner's `cell_centroid` is bitwise
    /// equal to this.
    fn centre(&self, g: [usize; 3]) -> Vec3 {
        [
            self.origin[0] + (g[0] as f64) * self.dx + 0.5 * self.dx,
            0.5 * (self.y_edges[g[1]] + self.y_edges[g[1] + 1]),
            0.5 * (self.z_edges[g[2]] + self.z_edges[g[2] + 1]),
        ]
    }
}

/// A deliberately non-symmetric analytic field: no symmetry under an axis swap,
/// a reflection, or a sign flip, so a transposed or mirrored halo index list
/// cannot pass by coincidence.
fn analytic(c: Vec3) -> f64 {
    let (x, y, z) = (c[0], c[1], c[2]);
    0.370_1 + 1.7 * x - 2.3 * y + 0.9 * z + 4.1 * x * y - 1.3 * y * z * z
        + 2.9 * x * x * x
        + (0.7 * x + 1.1 * y + 1.9 * z).sin()
        + 0.37 * (2.3 * x - 0.9 * y).cos()
}

/// The 3-vector companion column: three independent non-symmetric functions.
fn analytic_vec(c: Vec3) -> [f64; 3] {
    [
        analytic(c),
        2.0 * analytic(c) - 0.5 * c[0],
        (1.0 + c[1]).ln() - analytic(c),
    ]
}

// ───────────────────────── partition arithmetic ─────────────────────────

/// This rank's local interior extent and global cell offset, reproducing
/// `UniformMesh::from_config_decomposed`'s base/remainder split. Asserted against
/// `StructuredMesh::dims()` at every use, so a divergence is a hard failure rather
/// than a silently mis-addressed gather.
fn extent_offset(global: [usize; 3], decomp: [i32; 3], pos: [i32; 3]) -> ([usize; 3], [usize; 3]) {
    let mut n = [0usize; 3];
    let mut off = [0usize; 3];
    for d in 0..3 {
        let base = global[d] / decomp[d] as usize;
        let rem = global[d] % decomp[d] as usize;
        let p = pos[d] as usize;
        if p < rem {
            n[d] = base + 1;
            off[d] = p * (base + 1);
        } else {
            n[d] = base;
            off[d] = rem * (base + 1) + (p - rem) * base;
        }
    }
    (n, off)
}

fn parse_decomp(s: &str) -> [i32; 3] {
    let v: Vec<i32> = s
        .split(',')
        .map(|t| t.trim().parse().expect("--decomp a,b,c"))
        .collect();
    assert_eq!(v.len(), 3, "--decomp needs three comma-separated integers");
    [v[0], v[1], v[2]]
}

// ───────────────────────── digest ─────────────────────────

/// FNV-1a over the little-endian IEEE-754 bytes of a field, in global index
/// order. Two runs agree on this iff they agree bit-for-bit.
fn digest(values: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for v in values {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    }
    h
}

// ───────────────────────── plugin-path parity ─────────────────────────

/// Installs the real MPI backend under the `"comm"` capability, so
/// `UniformMeshPlugin`'s `PreSetup` decomposition system runs on a live
/// communicator. `field_core`'s own `CommPlugin` would need `field_core`'s
/// `mpi_backend` feature, and enabling that feature from an example unifies it
/// across the whole workspace build (it would hand every other example an MPI
/// backend too), so the example supplies its own provider instead.
struct MpiCommPlugin;

impl Plugin for MpiCommPlugin {
    fn build(&self, app: &mut App) {
        app.add_resource(CommResource(Box::new(MpiCommBackend::new(get_mpi_world()))));
    }
    fn provides(&self) -> Vec<&str> {
        vec!["comm"]
    }
}

/// `parity` mode: build the mesh through the production GRASS plugin stack
/// (`FieldRegistryPlugin` + `UniformMeshPlugin` + a live comm) and require the
/// result to match a direct `UniformMesh::from_config_decomposed` call on the
/// decomposition `plugin::decompose_mesh` chooses. This is what makes the other
/// two modes' direct mesh construction a legitimate stand-in for the path a real
/// solver takes.
///
/// Only one `MpiCommBackend` exists in this process (the App owns it), and every
/// reduction here goes through it.
fn run_parity(grid: &UniformMeshConfig) -> bool {
    let mut app = App::new();
    app.add_plugins(MpiCommPlugin);
    app.add_plugins(FieldRegistryPlugin);
    app.add_plugins(UniformMeshPlugin::new(grid.clone()));
    register_field_data!(app, Probe::default());
    app.prepare();

    let ok = {
        let comm = app
            .get_resource_ref::<CommResource>()
            .expect("CommResource");
        let mesh = app
            .get_resource_ref::<UniformMesh>()
            .expect("UniformMesh resource");
        let reg = app
            .get_resource_ref::<FieldRegistry>()
            .expect("FieldRegistry resource");
        let probe = reg.expect::<Probe>("Probe must be registered");
        let size = comm.size();
        let rank = comm.rank();
        let global = [grid.nx, grid.ny, grid.nz];
        let decomp = factor_decomposition(size, global).expect("rank count must decompose");
        let pos = rank_position(rank, decomp);

        let direct = UniformMesh::from_config_decomposed(grid, decomp, pos);
        let dplan = direct.halo_plan();
        let plan = mesh.halo_plan();
        let (extent, _offset) = extent_offset(global, decomp, pos);

        let mut ok = true;
        let mut note = |cond: bool, what: &str| {
            if !cond {
                eprintln!("rank {rank}: PLUGIN PARITY MISMATCH: {what}");
                ok = false;
            }
        };
        note(
            comm.processor_decomposition() == decomp,
            "comm processor grid",
        );
        note(comm.processor_position() == pos, "comm processor position");
        note(
            mesh.process_grid() == (decomp, pos),
            "mesh-recorded process grid and position",
        );
        note(
            mesh.halo_topology() == direct.halo_topology(),
            "halo topology vs direct",
        );
        note(mesh.dims() == extent, "local interior extent");
        note(mesh.dims() == direct.dims(), "dims vs direct");
        note(
            mesh.total_dims() == direct.total_dims(),
            "total dims vs direct",
        );
        note(
            mesh.n_cells_total() == direct.n_cells_total(),
            "cell count vs direct",
        );
        note(
            mesh.cell_centroid(mesh.idx(0, 0, 0)) == direct.cell_centroid(direct.idx(0, 0, 0)),
            "first interior centroid (offset) vs direct",
        );
        note(
            plan.links.len() == dplan.links.len(),
            "halo link count vs direct",
        );
        note(
            plan.links.iter().map(|l| l.rank).collect::<Vec<_>>()
                == dplan.links.iter().map(|l| l.rank).collect::<Vec<_>>(),
            "halo link neighbour ranks vs direct",
        );
        note(
            plan.links
                .iter()
                .map(|l| l.send_cells.clone())
                .collect::<Vec<_>>()
                == dplan
                    .links
                    .iter()
                    .map(|l| l.send_cells.clone())
                    .collect::<Vec<_>>(),
            "halo send index lists vs direct",
        );
        note(
            plan.links
                .iter()
                .map(|l| l.recv_cells.clone())
                .collect::<Vec<_>>()
                == dplan
                    .links
                    .iter()
                    .map(|l| l.recv_cells.clone())
                    .collect::<Vec<_>>(),
            "halo recv index lists vs direct",
        );
        note(
            probe.u.len() == mesh.n_cells_total(),
            "registry store sized to the mesh",
        );
        note(
            probe.v.len() == mesh.n_cells_total(),
            "vector column sized to the mesh",
        );

        let bad = comm.all_reduce_sum_f64(if ok { 0.0 } else { 1.0 });
        if rank == 0 {
            println!(
                "PARITY ranks={size} decomp={},{},{} bad_ranks={} status={}",
                decomp[0],
                decomp[1],
                decomp[2],
                bad as usize,
                if bad == 0.0 { "PASS" } else { "FAIL" }
            );
            println!("RESULT mode=parity ranks={size} failures={}", bad as usize);
        }
        bad == 0.0
    };
    app.run_cleanup();
    ok
}

// ───────────────────────── mode: halo ─────────────────────────

struct HaloResult {
    ng: usize,
    topology: HaloTopology,
    /// Set when the plan refused this `ng` (see `expected_refusal`); every
    /// measurement below is then zero, because no mesh was built.
    refused: bool,
    /// Whether *this* rank's own extent makes a refusal mandatory.
    expected_refusal: bool,
    /// How many interior-layer indices the pre-refusal face-only packing would
    /// have taken from the opposite ghost band on this rank (0 when the plan is
    /// legal). Measured, not assumed — see `legacy_mispacked_sends`.
    legacy_ghost_sends: usize,
    serial_plan: bool,
    stretched: bool,
    decomp: [i32; 3],
    min_local_extent: usize,
    /// The widest ghost band this decomposition can carry on *every* rank:
    /// the communicator-wide minimum interior extent over the split axes, or 0
    /// when nothing is split (a serial mesh has no link to mis-pack, so the
    /// substrate accepts any `ng`).
    widest_legal: usize,
    /// This row *is* that widest legal band.
    at_widest: bool,
    face_ghosts: usize,
    edge_ghosts: usize,
    corner_ghosts: usize,
    face_exact: usize,
    face_unfilled: usize,
    edge_filled: usize,
    edge_exact: usize,
    corner_filled: usize,
    corner_exact: usize,
    forward_max_err: f64,
    outside_writes: usize,
    reverse_mismatch: usize,
    ghost_geom_max_dev: f64,
    spacing_max_dev: f64,
}

#[allow(clippy::too_many_lines)]
fn run_halo(
    base: &UniformMeshConfig,
    case: &HaloCase,
    comm: &MpiCommBackend,
    forced: Option<[i32; 3]>,
    topology: HaloTopology,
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

    // Axes this decomposition actually splits: only those carry links, and only
    // a split axis can make `ng` illegal.
    let split_axes: Vec<usize> = (0..3).filter(|&a| decomp[a] > 1).collect();

    // The thinnest interior extent anywhere in the communicator on a split
    // axis. Reduced over all ranks so every rank runs the *same* ng ladder —
    // a per-rank ladder would put ranks in collectives their neighbours never
    // enter. `thinnest` is the widest ghost band every rank can carry, and
    // `thinnest + 1` the narrowest that at least one rank must refuse.
    let thinnest_split = if split_axes.is_empty() {
        0
    } else {
        let (ext, _) = extent_offset(global, decomp, pos);
        let local = split_axes.iter().map(|&a| ext[a]).min().unwrap_or(1);
        comm.all_reduce_min_f64(local as f64) as usize
    };

    let mut ng_ladder = case.ng_ladder.clone();
    if case.probe_widest && thinnest_split > 0 && !ng_ladder.contains(&thinnest_split) {
        // The widest legal band. On this grid the fixed ladder tops out at 3,
        // while a 2-rank x split can carry 13 — so without this row the
        // deepest packing the exactness gate ever exercises is three layers,
        // whatever the decomposition allows.
        ng_ladder.push(thinnest_split);
    }
    if case.probe_overwide && thinnest_split > 0 && !ng_ladder.contains(&(thinnest_split + 1)) {
        ng_ladder.push(thinnest_split + 1);
    }
    ng_ladder.sort_unstable();

    let mut out = Vec::new();
    for &ng in &ng_ladder {
        let mut cfg = base.clone();
        cfg.ng = ng;
        if case.stretch_y {
            cfg.y_edges = Some(global_edges(
                cfg.ny,
                cfg.bounds_lo[1],
                cfg.bounds_hi[1],
                case.stretch_ratio,
            ));
        }
        let oracle = Oracle::new(&cfg);
        let (extent, offset) = extent_offset(global, decomp, pos);
        let min_local = extent.iter().copied().min().unwrap_or(0);

        // A plan packs `ng` interior layers per face, so it is only buildable
        // when every *split* axis is at least `ng` cells deep on this rank. That
        // is a per-rank property: remainder partitions give ranks different
        // extents. `try_from_config_decomposed_with` must refuse exactly the
        // ranks for which it fails, and the bench requires that count to match,
        // reduced over the communicator.
        let expected_refusal = split_axes.iter().any(|&a| ng > extent[a]);
        let built =
            UniformMesh::try_from_config_decomposed_with(&cfg, decomp, pos, topology);
        let n_expected = comm.all_reduce_sum_f64(f64::from(expected_refusal)) as usize;
        let n_refused = comm.all_reduce_sum_f64(f64::from(built.is_err())) as usize;
        if n_expected > 0 || n_refused > 0 {
            // At least one rank cannot carry this ghost width, so no rank runs
            // the data part (the reductions below would mismatch and hang). The
            // row records the refusal itself as the gated result.
            if let Err(e) = &built {
                if !expected_refusal {
                    eprintln!("rank {}: UNEXPECTED REFUSAL at ng={ng}: {e}", comm.rank());
                }
            } else if expected_refusal {
                eprintln!(
                    "rank {}: MISSING REFUSAL at ng={ng}: extent {:?} on split axes \
                     {split_axes:?} cannot carry {ng} ghost layers, but the plan was built",
                    comm.rank(),
                    extent
                );
            }
            out.push(HaloResult {
                ng,
                topology,
                refused: built.is_err(),
                expected_refusal,
                legacy_ghost_sends: legacy_mispacked_sends(extent, ng, decomp, pos),
                serial_plan: false,
                stretched: case.stretch_y,
                decomp,
                min_local_extent: min_local,
                widest_legal: thinnest_split,
                at_widest: thinnest_split > 0 && ng == thinnest_split,
                face_ghosts: 0,
                edge_ghosts: 0,
                corner_ghosts: 0,
                face_exact: 0,
                face_unfilled: 0,
                edge_filled: 0,
                edge_exact: 0,
                corner_filled: 0,
                corner_exact: 0,
                forward_max_err: 0.0,
                outside_writes: 0,
                reverse_mismatch: 0,
                ghost_geom_max_dev: 0.0,
                spacing_max_dev: 0.0,
            });
            continue;
        }
        let mesh = built.expect("no rank refused this ghost width");
        assert_eq!(
            mesh.dims(),
            extent,
            "local extent disagrees with the partition arithmetic"
        );
        assert_eq!(mesh.halo_topology(), topology, "mesh built with the wrong topology");
        assert_eq!(
            mesh.halo_plan().covers_diagonals(),
            topology.covers_diagonals() || mesh.halo_plan().is_serial(),
            "plan's diagonal-coverage predicate disagrees with its topology"
        );

        let mut reg = FieldRegistry::new();
        reg.register(Probe::default());
        reg.resize_all(mesh.n_cells_total());

        let total = mesh.total_dims();
        let ngz = mesh.n_ghost();

        // Global index of a raw cell, and whether it is in-domain on every axis.
        let global_of = |raw: [usize; 3]| -> Option<[usize; 3]> {
            let mut g = [0usize; 3];
            for a in 0..3 {
                let i = raw[a] as i64 - ngz as i64 + offset[a] as i64;
                if i < 0 || i >= global[a] as i64 {
                    return None;
                }
                g[a] = i as usize;
            }
            Some(g)
        };
        let ghost_class = |raw: [usize; 3]| -> usize {
            (0..3)
                .filter(|&a| raw[a] < ngz || raw[a] >= ngz + mesh.dims()[a])
                .count()
        };

        // Fill interior from the production geometry; poison every ghost.
        {
            let mut p = reg.get_mut::<Probe>().expect("Probe registered");
            for c in 0..mesh.n_cells_total() {
                if mesh.is_local_cell(c) {
                    let cc = mesh.cell_centroid(c);
                    p.u[c] = analytic(cc);
                    p.v[c] = analytic_vec(cc);
                } else {
                    p.u[c] = POISON;
                    p.v[c] = [POISON; 3];
                }
            }
        }

        // Measure geometry agreement before the exchange perturbs anything:
        // the deviation between a ghost's own centroid and the global oracle, and
        // between the mesh's interior spacing and the global spacing.
        let mut ghost_geom_max_dev = 0.0f64;
        let mut spacing_max_dev = 0.0f64;
        for ir in 0..total[0] {
            for jr in 0..total[1] {
                for kr in 0..total[2] {
                    let raw = [ir, jr, kr];
                    let c = mesh.idx_raw(ir, jr, kr);
                    if mesh.is_local_cell(c) {
                        continue;
                    }
                    if let Some(g) = global_of(raw) {
                        let got = mesh.cell_centroid(c);
                        let want = oracle.centre(g);
                        for a in 0..3 {
                            ghost_geom_max_dev = ghost_geom_max_dev.max((got[a] - want[a]).abs());
                        }
                    }
                }
            }
        }
        for j in 0..mesh.dims()[1] {
            let want = oracle.y_edges[offset[1] + j + 1] - oracle.y_edges[offset[1] + j];
            spacing_max_dev = spacing_max_dev.max((mesh.spacing(1, j) - want).abs());
        }
        for k in 0..mesh.dims()[2] {
            let want = oracle.z_edges[offset[2] + k + 1] - oracle.z_edges[offset[2] + k];
            spacing_max_dev = spacing_max_dev.max((mesh.spacing(2, k) - want).abs());
        }

        halo_exchange_forward_all(mesh.halo_plan(), &reg, comm);

        // Classify every ghost cell that *has* an owner somewhere in the domain.
        let mut res = HaloResult {
            ng,
            topology,
            refused: false,
            expected_refusal: false,
            legacy_ghost_sends: legacy_mispacked_sends(extent, ng, decomp, pos),
            serial_plan: mesh.halo_plan().is_serial(),
            stretched: case.stretch_y,
            decomp,
            min_local_extent: min_local,
            widest_legal: thinnest_split,
            at_widest: thinnest_split > 0 && ng == thinnest_split,
            face_ghosts: 0,
            edge_ghosts: 0,
            corner_ghosts: 0,
            face_exact: 0,
            face_unfilled: 0,
            edge_filled: 0,
            edge_exact: 0,
            corner_filled: 0,
            corner_exact: 0,
            forward_max_err: 0.0,
            outside_writes: 0,
            reverse_mismatch: 0,
            ghost_geom_max_dev,
            spacing_max_dev,
        };
        {
            let p = reg.get::<Probe>().expect("Probe registered");
            for ir in 0..total[0] {
                for jr in 0..total[1] {
                    for kr in 0..total[2] {
                        let raw = [ir, jr, kr];
                        let c = mesh.idx_raw(ir, jr, kr);
                        if mesh.is_local_cell(c) {
                            continue;
                        }
                        match global_of(raw) {
                            None => {
                                // Outside the global domain: no owner exists, so the
                                // plan must not have touched it (negative control).
                                if p.u[c] != POISON || p.v[c] != [POISON; 3] {
                                    res.outside_writes += 1;
                                }
                            }
                            Some(g) => {
                                let want = analytic(oracle.centre(g));
                                let want_v = analytic_vec(oracle.centre(g));
                                let exact = p.u[c] == want && p.v[c] == want_v;
                                let filled = p.u[c] != POISON;
                                match ghost_class(raw) {
                                    1 => {
                                        res.face_ghosts += 1;
                                        if exact {
                                            res.face_exact += 1;
                                        }
                                        if !filled {
                                            res.face_unfilled += 1;
                                        }
                                        if filled {
                                            res.forward_max_err =
                                                res.forward_max_err.max((p.u[c] - want).abs());
                                        }
                                    }
                                    2 => {
                                        res.edge_ghosts += 1;
                                        if filled {
                                            res.edge_filled += 1;
                                        }
                                        if exact {
                                            res.edge_exact += 1;
                                        }
                                    }
                                    _ => {
                                        res.corner_ghosts += 1;
                                        if filled {
                                            res.corner_filled += 1;
                                        }
                                        if exact {
                                            res.corner_exact += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Reverse exchange: set r from the global oracle everywhere, then require
        // each interior cell to have accumulated one neighbour contribution per
        // link that sends it, in link order (so the expected value is computed with
        // the identical floating-point operation sequence and the comparison is
        // still exact).
        {
            let mut p = reg.get_mut::<Probe>().expect("Probe registered");
            for ir in 0..total[0] {
                for jr in 0..total[1] {
                    for kr in 0..total[2] {
                        let c = mesh.idx_raw(ir, jr, kr);
                        p.r[c] = match global_of([ir, jr, kr]) {
                            Some(g) => analytic(oracle.centre(g)),
                            None => 0.0,
                        };
                    }
                }
            }
        }
        let oracle_at = |c: usize| -> f64 {
            let (ir, jr, kr) = raw_of(&mesh, c);
            match global_of([ir, jr, kr]) {
                Some(g) => analytic(oracle.centre(g)),
                None => 0.0,
            }
        };
        let mut expect_r: Vec<f64> = (0..mesh.n_cells_total()).map(oracle_at).collect();
        for link in &mesh.halo_plan().links {
            for &c in &link.send_cells {
                expect_r[c] += oracle_at(c);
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

/// How many send indices the **pre-refusal** face-only packing would have taken
/// from outside this rank's interior block, for `ng` ghost layers on a rank with
/// interior `extent` at process-grid position `pos`.
///
/// That packing was, per axis `dim` with a neighbour:
///
/// ```text
/// lo side: send raw(ng + g, ...)        for g in 0..ng
/// hi side: send raw(n[dim] + g, ...)    for g in 0..ng
/// ```
///
/// and the interior occupies raw indices `[ng, ng + n[dim])` on that axis. So the
/// lo list leaves the interior as soon as `ng + g >= ng + n[dim]`, i.e. for the
/// `max(0, ng - n)` largest `g`, and the hi list starts *inside the lo ghost
/// band* while `n[dim] + g < ng`, i.e. for the `max(0, ng - n)` smallest `g`.
/// Each such layer is a whole transverse interior plane. The result is the number
/// of cells this rank would have packed out of its *ghost* band and sent to a
/// neighbour as owned interior data — same buffer size, no error, wrong values.
/// Zero whenever the plan is legal, which is why it can be reported on every row.
fn legacy_mispacked_sends(
    extent: [usize; 3],
    ng: usize,
    decomp: [i32; 3],
    pos: [i32; 3],
) -> usize {
    let mut total = 0usize;
    for dim in 0..3 {
        let bad_layers = ng.saturating_sub(extent[dim]);
        if bad_layers == 0 {
            continue;
        }
        let transverse = extent[(dim + 1) % 3] * extent[(dim + 2) % 3];
        let sides = usize::from(pos[dim] > 0) + usize::from(pos[dim] < decomp[dim] - 1);
        total += bad_layers * transverse * sides;
    }
    total
}

/// `refuse` mode: the refusal matrix, serial and launcher-free.
///
/// For a grid of (process grid, rank position, `ng`, topology) combinations,
/// require `UniformMesh::try_from_config_decomposed_with` to return
/// `Err(GhostBandWiderThanInterior)` **exactly** when `ng` exceeds this rank's
/// interior extent on an axis it has a neighbour across, and `Ok` otherwise. For
/// every accepted plan, also require the structural invariant the refusal exists
/// to protect: every `send_cells` index is a local interior cell and every
/// `recv_cells` index is a ghost.
///
/// Returns the number of failures.
fn run_refuse(base: &UniformMeshConfig) -> usize {
    let global = [base.nx, base.ny, base.nz];
    let mut failures = 0usize;
    let mut checked = 0usize;
    let mut refused = 0usize;
    let mut accepted = 0usize;
    let mut mispacked_avoided = 0usize;

    // Decompositions that put a thin rank on each axis in turn, plus the serial
    // control (no neighbour anywhere, so no ng is ever illegal) and a 2x2x2 that
    // splits all three at once.
    let grids: [[i32; 3]; 6] =
        [[1, 1, 1], [8, 1, 1], [1, 8, 1], [1, 1, 8], [2, 2, 2], [4, 2, 1]];
    for decomp in grids {
        let nranks = decomp[0] * decomp[1] * decomp[2];
        for rank in 0..nranks {
            let pos = rank_position(rank, decomp);
            let (extent, _) = extent_offset(global, decomp, pos);
            for ng in 1..=6usize {
                for topology in [HaloTopology::FaceOnly, HaloTopology::Full26] {
                    let mut cfg = base.clone();
                    cfg.ng = ng;
                    // The substrate's own rule, restated independently here: an
                    // axis has a neighbour iff it is split.
                    let want_err = (0..3).any(|a| decomp[a] > 1 && ng > extent[a]);
                    checked += 1;
                    match UniformMesh::try_from_config_decomposed_with(
                        &cfg, decomp, pos, topology,
                    ) {
                        Err(HaloPlanError::GhostBandWiderThanInterior {
                            axis,
                            ng: e_ng,
                            extent: e_ext,
                            neighbor,
                        }) => {
                            refused += 1;
                            mispacked_avoided +=
                                legacy_mispacked_sends(extent, ng, decomp, pos);
                            if !want_err {
                                eprintln!(
                                    "REFUSAL NOT EXPECTED: decomp={decomp:?} pos={pos:?} \
                                     ng={ng} extent={extent:?}"
                                );
                                failures += 1;
                            }
                            if e_ng != ng
                                || e_ext != extent[axis]
                                || ng <= extent[axis]
                                || decomp[axis] <= 1
                                || neighbor < 0
                                || neighbor >= nranks
                            {
                                eprintln!(
                                    "REFUSAL MISREPORTS ITSELF: decomp={decomp:?} \
                                     pos={pos:?} ng={ng} extent={extent:?} -> axis={axis} \
                                     ng={e_ng} extent={e_ext} neighbor={neighbor}"
                                );
                                failures += 1;
                            }
                        }
                        Ok(mesh) => {
                            accepted += 1;
                            if want_err {
                                eprintln!(
                                    "REFUSAL MISSING: decomp={decomp:?} pos={pos:?} ng={ng} \
                                     extent={extent:?} topology={topology:?} — the plan would \
                                     pack {} ghost cells as owned interior data",
                                    legacy_mispacked_sends(extent, ng, decomp, pos)
                                );
                                failures += 1;
                            }
                            // The invariant: an accepted plan never sends a ghost
                            // and never receives into an interior cell.
                            for link in &mesh.halo_plan().links {
                                if link.send_cells.len() != link.recv_cells.len() {
                                    eprintln!("LINK LENGTH MISMATCH {decomp:?} {pos:?} ng={ng}");
                                    failures += 1;
                                }
                                if link.send_cells.iter().any(|&c| !mesh.is_local_cell(c)) {
                                    eprintln!(
                                        "PLAN SENDS A GHOST: decomp={decomp:?} pos={pos:?} \
                                         ng={ng} topology={topology:?}"
                                    );
                                    failures += 1;
                                }
                                if link.recv_cells.iter().any(|&c| mesh.is_local_cell(c)) {
                                    eprintln!(
                                        "PLAN RECEIVES INTO AN INTERIOR CELL: \
                                         decomp={decomp:?} pos={pos:?} ng={ng}"
                                    );
                                    failures += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "REFUSE checked={checked} refused={refused} accepted={accepted} \
         mispacked_sends_avoided={mispacked_avoided} failures={failures} status={}",
        if failures == 0 { "PASS" } else { "FAIL" }
    );
    println!("RESULT mode=refuse checked={checked} refused={refused} failures={failures}");
    failures
}

/// Raw per-axis indices of a flat cell index (the inverse of `idx_raw`).
fn raw_of(mesh: &UniformMesh, c: usize) -> (usize, usize, usize) {
    let t = mesh.total_dims();
    let kr = c % t[2];
    let jr = (c / t[2]) % t[1];
    let ir = c / (t[1] * t[2]);
    (ir, jr, kr)
}

// ───────────────────────── mode: advect ─────────────────────────

/// One step of sign-aware donor-cell upwind advection. Reads only axis
/// neighbours at distance one, which is exactly what the face-only halo plan
/// supports. Every cell's arithmetic is written in a fixed order so the result is
/// independent of which rank owns the cell.
fn advect_step(mesh: &UniformMesh, u: &[f64], un: &mut [f64], vel: [f64; 3], dt: f64, d: [f64; 3]) {
    let n = mesh.dims();
    let ng = mesh.n_ghost();
    let t = mesh.total_dims();
    let stride = [t[1] * t[2], t[2], 1usize];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let mut flux = 0.0;
                for a in 0..3 {
                    let s = stride[a];
                    let du = if vel[a] >= 0.0 {
                        u[c] - u[c - s]
                    } else {
                        u[c + s] - u[c]
                    };
                    flux += vel[a] * du / d[a];
                }
                un[c] = u[c] - dt * flux;
            }
        }
    }
}

/// The 26 neighbour offsets of a cell, in a fixed order, with D3Q27-style
/// distance weights (face 1, edge 1/2, corner 1/4). Fixed order ⇒ every cell's
/// update is the same floating-point operation sequence on every rank, which is
/// what lets the partition-invariance gate be bitwise.
const BOX27: [([i32; 3], f64); 26] = {
    let mut out = [([0i32; 3], 0.0f64); 26];
    let mut n = 0;
    let mut dx = -1i32;
    while dx <= 1 {
        let mut dy = -1i32;
        while dy <= 1 {
            let mut dz = -1i32;
            while dz <= 1 {
                let nz = (dx != 0) as u32 + (dy != 0) as u32 + (dz != 0) as u32;
                if nz > 0 {
                    out[n] = (
                        [dx, dy, dz],
                        match nz {
                            1 => 1.0,
                            2 => 0.5,
                            _ => 0.25,
                        },
                    );
                    n += 1;
                }
                dz += 1;
            }
            dy += 1;
        }
        dx += 1;
    }
    out
};

/// One step of a **27-point** explicit relaxation: every one of the 26 neighbour
/// directions contributes, including the 12 edge and 8 corner diagonals. This is
/// the stencil shape a D3Q27 lattice-Boltzmann stream, a mixed derivative
/// `∂²/∂x∂y` or an IBM image point needs — and the shape a face-only halo plan
/// cannot feed, because its diagonal ghosts are never written.
fn box27_step(mesh: &UniformMesh, u: &[f64], un: &mut [f64], coef: f64) {
    let n = mesh.dims();
    let ng = mesh.n_ghost();
    let t = mesh.total_dims();
    let stride = [(t[1] * t[2]) as i64, t[2] as i64, 1i64];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let mut acc = 0.0;
                for (off, w) in BOX27 {
                    let nb = c as i64
                        + off[0] as i64 * stride[0]
                        + off[1] as i64 * stride[1]
                        + off[2] as i64 * stride[2];
                    acc += w * (u[nb as usize] - u[c]);
                }
                un[c] = u[c] + coef * acc;
            }
        }
    }
}

/// Zero-gradient fill of the physical-boundary ghost band: a ghost outside the
/// global domain copies the nearest interior cell along that axis. The copied cell
/// is always owned by the same rank (the rank that owns the domain edge owns the
/// cells next to it), so the filled value is identical for every decomposition.
fn fill_physical_ghosts(mesh: &UniformMesh, offset: [usize; 3], global: [usize; 3], u: &mut [f64]) {
    let t = mesh.total_dims();
    let n = mesh.dims();
    let ng = mesh.n_ghost();
    for ir in 0..t[0] {
        for jr in 0..t[1] {
            for kr in 0..t[2] {
                let raw = [ir, jr, kr];
                let mut src = raw;
                let mut outside = false;
                for a in 0..3 {
                    let gi = raw[a] as i64 - ng as i64 + offset[a] as i64;
                    if gi < 0 {
                        src[a] = ng;
                        outside = true;
                    } else if gi >= global[a] as i64 {
                        src[a] = ng + n[a] - 1;
                        outside = true;
                    }
                }
                if outside {
                    let dst = mesh.idx_raw(raw[0], raw[1], raw[2]);
                    let s = mesh.idx_raw(src[0], src[1], src[2]);
                    u[dst] = u[s];
                }
            }
        }
    }
}

/// Which stencil the partition-invariance gate integrates with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stencil {
    /// Sign-aware donor-cell upwind: axis neighbours only — what a face-only
    /// halo plan supports.
    Upwind,
    /// 27-point relaxation: reads all 26 neighbours, diagonals included.
    Box27,
}

struct AdvectResult {
    decomp: [i32; 3],
    steps: usize,
    digest: u64,
    global_sum: f64,
    global_min: f64,
    global_max: f64,
    gathered: Vec<f64>,
}

fn run_advect(
    base: &UniformMeshConfig,
    case: &AdvectCase,
    comm: &MpiCommBackend,
    forced: Option<[i32; 3]>,
    stencil: Stencil,
    topology: HaloTopology,
) -> Option<AdvectResult> {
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

    let cfg = base.clone();
    let oracle = Oracle::new(&cfg);
    let mesh = UniformMesh::try_from_config_decomposed_with(&cfg, decomp, pos, topology)
        .unwrap_or_else(|e| panic!("rank {rank}: {e}"));
    if stencil == Stencil::Box27 && topology.covers_diagonals() {
        // The guard a diagonal-reading consumer is meant to call at setup.
        mesh.halo_plan().require_diagonal_coverage("the bench's 27-point stencil");
    }
    assert_eq!(
        mesh.dims(),
        extent,
        "local extent disagrees with the partition arithmetic"
    );
    assert!(
        cfg.ng >= 1 && extent.iter().all(|&e| e >= cfg.ng),
        "every local extent must be at least ng cells deep"
    );

    let d = [
        (cfg.bounds_hi[0] - cfg.bounds_lo[0]) / cfg.nx as f64,
        (cfg.bounds_hi[1] - cfg.bounds_lo[1]) / cfg.ny as f64,
        (cfg.bounds_hi[2] - cfg.bounds_lo[2]) / cfg.nz as f64,
    ];
    let cfl = case.dt * (0..3).map(|a| case.velocity[a].abs() / d[a]).sum::<f64>();
    assert!(cfl < 1.0, "configured dt is unstable: CFL = {cfl}");
    // Total BOX27 weight is 6*1 + 12*0.5 + 8*0.25 = 14.
    assert!(
        case.box27_coef * 14.0 < 1.0,
        "configured box27_coef is unstable: {}",
        case.box27_coef * 14.0
    );

    let mut reg = FieldRegistry::new();
    reg.register(Advected::default());
    reg.resize_all(mesh.n_cells_total());

    let n_total = mesh.n_cells_total();
    let mut scratch = vec![0.0f64; n_total];
    {
        let mut f = reg.get_mut::<Advected>().expect("Advected registered");
        for c in 0..n_total {
            f.u[c] = 0.0;
        }
        let n = mesh.dims();
        let ng = mesh.n_ghost();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    let g = [offset[0] + i, offset[1] + j, offset[2] + k];
                    f.u[mesh.idx_raw(i + ng, j + ng, k + ng)] = analytic(oracle.centre(g));
                }
            }
        }
    }

    for _ in 0..case.steps {
        halo_exchange_forward_all(mesh.halo_plan(), &reg, comm);
        let mut f = reg.get_mut::<Advected>().expect("Advected registered");
        fill_physical_ghosts(&mesh, offset, global, &mut f.u);
        match stencil {
            Stencil::Upwind => {
                advect_step(&mesh, &f.u, &mut scratch, case.velocity, case.dt, d)
            }
            Stencil::Box27 => box27_step(&mesh, &f.u, &mut scratch, case.box27_coef),
        }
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

    // Gather the interior field to rank 0 in global index order. Header carries
    // the sender's offset and extent so rank 0 never assumes a layout.
    let mut payload: Vec<f64> = Vec::with_capacity(6 + extent.iter().product::<usize>());
    for v in offset {
        payload.push(v as f64);
    }
    for v in extent {
        payload.push(v as f64);
    }
    {
        let f = reg.get::<Advected>().expect("Advected registered");
        let ng = mesh.n_ghost();
        for i in 0..extent[0] {
            for j in 0..extent[1] {
                for k in 0..extent[2] {
                    payload.push(f.u[mesh.idx_raw(i + ng, j + ng, k + ng)]);
                }
            }
        }
    }

    if rank != 0 {
        comm.send_f64(0, &payload);
        comm.barrier();
        return None;
    }

    let mut gathered = vec![f64::NAN; global[0] * global[1] * global[2]];
    let gidx = |g: [usize; 3]| (g[0] * global[1] + g[1]) * global[2] + g[2];
    let mut place = |buf: &[f64]| {
        let off = [buf[0] as usize, buf[1] as usize, buf[2] as usize];
        let ext = [buf[3] as usize, buf[4] as usize, buf[5] as usize];
        let mut p = 6;
        for i in 0..ext[0] {
            for j in 0..ext[1] {
                for k in 0..ext[2] {
                    gathered[gidx([off[0] + i, off[1] + j, off[2] + k])] = buf[p];
                    p += 1;
                }
            }
        }
        assert_eq!(p, buf.len(), "gather payload length mismatch");
    };
    place(&payload);
    for _ in 1..size {
        let buf = comm.recv_f64_any();
        place(&buf);
    }
    comm.barrier();
    assert!(
        gathered.iter().all(|v| v.is_finite()),
        "gather left holes in the global field"
    );

    let mut sum = 0.0;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in &gathered {
        sum += v;
        lo = lo.min(v);
        hi = hi.max(v);
    }
    Some(AdvectResult {
        decomp,
        steps: case.steps,
        digest: digest(&gathered),
        global_sum: sum,
        global_min: lo,
        global_max: hi,
        gathered,
    })
}

// ───────────────────────── mode: amr ─────────────────────────

/// Deterministic coefficients for a non-symmetric test field on a leaf mesh,
/// used for both the conservation and adjointness checks.
fn amr_field(c: Vec3, phase: f64) -> f64 {
    0.531 + 1.9 * c[0] - 2.7 * c[1]
        + 1.1 * c[2]
        + 3.3 * c[0] * c[1]
        + (1.7 * c[0] + 0.9 * c[1] - 1.3 * c[2] + phase).sin()
}

struct AmrResult {
    name: String,
    n_coarse: usize,
    n_fine: usize,
    restrict_integral_rel: f64,
    prolong_integral_rel: f64,
    rpx_max_abs: f64,
    adjoint_rel: f64,
}

/// `field_amr::ForestMesh`: a real refinement jump (coarse base grid with
/// 2x2x2-split blocks), whose restriction is volume-weighted.
fn amr_forest(case: &AmrCase, base_cfg: &UniformMeshConfig) -> AmrResult {
    let cfg = ForestConfig {
        ncx: case.base[0],
        ncy: case.base[1],
        ncz: case.base[2],
        bounds_lo: base_cfg.bounds_lo,
        bounds_hi: base_cfg.bounds_hi,
        refine: case.refine.clone(),
    };
    let mesh = ForestMesh::from_config(&cfg);
    let (n_coarse, n_fine) = mesh.level_counts();
    let n_leaf = mesh.n_cells_total();
    let n_base = mesh.n_base_cells_total();
    let bd = mesh.base_dims();
    let base_is_local = |b: usize| -> bool {
        let k = b % bd[2];
        let j = (b / bd[2]) % bd[1];
        let i = b / (bd[1] * bd[2]);
        i >= 1 && i + 1 < bd[0] && j >= 1 && j + 1 < bd[1] && k >= 1 && k + 1 < bd[2]
    };
    let dc = [
        (cfg.bounds_hi[0] - cfg.bounds_lo[0]) / cfg.ncx as f64,
        (cfg.bounds_hi[1] - cfg.bounds_lo[1]) / cfg.ncy as f64,
        (cfg.bounds_hi[2] - cfg.bounds_lo[2]) / cfg.ncz as f64,
    ];
    // Base-cell volumes, summed from the leaves inside each base cell, so the
    // coarse-level inner product uses the same volumes the operator does.
    let mut base_vol = vec![0.0f64; n_base];
    for c in 0..n_leaf {
        base_vol[base_cell_of(&mesh, c, bd, cfg.bounds_lo, dc)] += mesh.cell_volume(c);
    }
    {
        // Negative control on the leaf -> base map: restricting the constant 1
        // must return 1 on every populated base cell, which it cannot do if the
        // map above put a leaf in the wrong parent.
        let ones = vec![1.0f64; n_leaf];
        let mut acc = vec![0.0f64; n_base];
        mesh.restrict_to_base(&ones, &mut acc);
        for (b, a) in acc.iter().enumerate() {
            if base_vol[b] > 0.0 {
                assert!(
                    (a - 1.0).abs() < 1e-14,
                    "restrict(1) != 1 at base cell {b}: {a}"
                );
            }
        }
        // Every leaf must land in a base cell, and the populated base cells must
        // tile the domain: the summed volume equals the bounding-box volume of the
        // ghost-inclusive base grid.
        let want: f64 = base_vol.iter().sum();
        let have = (bd[0] as f64 * dc[0]) * (bd[1] as f64 * dc[1]) * (bd[2] as f64 * dc[2]);
        assert!(
            (want - have).abs() / have < 1.0e-12,
            "leaf volumes do not tile the base grid: {want} vs {have}"
        );
    }

    // (1) restriction conserves the cell integral across the refinement jump.
    let leaf: Vec<f64> = (0..n_leaf)
        .map(|c| amr_field(mesh.cell_centroid(c), 0.0))
        .collect();
    let mut coarse = vec![0.0f64; n_base];
    mesh.restrict_to_base(&leaf, &mut coarse);
    let int_fine: f64 = (0..n_leaf)
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| leaf[c] * mesh.cell_volume(c))
        .sum();
    let int_coarse: f64 = (0..n_base)
        .filter(|&b| base_is_local(b))
        .map(|b| coarse[b] * base_vol[b])
        .sum();
    let restrict_integral_rel = (int_coarse - int_fine).abs() / int_fine.abs();

    // (2) prolongation conserves it in the other direction.
    let x: Vec<f64> = (0..n_base)
        .map(|b| 0.3 + (b as f64) * 0.017 - (b as f64 * 0.0031).sin())
        .collect();
    let mut px = vec![0.0f64; n_leaf];
    mesh.prolong_from_base(&x, &mut px);
    let int_x: f64 = (0..n_base)
        .filter(|&b| base_is_local(b))
        .map(|b| x[b] * base_vol[b])
        .sum();
    let int_px: f64 = (0..n_leaf)
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| px[c] * mesh.cell_volume(c))
        .sum();
    let prolong_integral_rel = (int_px - int_x).abs() / int_x.abs();

    // (3) R(P(x)) == x on every populated base cell.
    let mut rpx = vec![0.0f64; n_base];
    mesh.restrict_to_base(&px, &mut rpx);
    let rpx_max_abs = (0..n_base)
        .filter(|&b| base_vol[b] > 0.0)
        .map(|b| (rpx[b] - x[b]).abs())
        .fold(0.0f64, f64::max);

    // (4) adjointness under the volume-weighted inner products:
    //     <P x, y>_leaf == <x, R y>_base.
    let y: Vec<f64> = (0..n_leaf)
        .map(|c| amr_field(mesh.cell_centroid(c), 1.7))
        .collect();
    let mut ry = vec![0.0f64; n_base];
    mesh.restrict_to_base(&y, &mut ry);
    let lhs: f64 = (0..n_leaf)
        .map(|c| px[c] * y[c] * mesh.cell_volume(c))
        .sum();
    let rhs: f64 = (0..n_base).map(|b| x[b] * ry[b] * base_vol[b]).sum();
    let adjoint_rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs());

    AmrResult {
        name: "forest_jump".to_string(),
        n_coarse,
        n_fine,
        restrict_integral_rel,
        prolong_integral_rel,
        rpx_max_abs,
        adjoint_rel,
    }
}

/// Which base cell a leaf belongs to. `ForestMesh` keeps its leaf -> parent map
/// private, so it is recovered geometrically: the base grid is uniform with one
/// ghost layer per side, and a leaf centre sits at an offset of 0.25, 0.5 or 0.75
/// cells inside its parent, never near a cell edge, so the floor is unambiguous.
/// The `restrict(1) == 1` and volume-tiling assertions above are the check that
/// this inversion agrees with the operator's own mapping.
fn base_cell_of(mesh: &ForestMesh, c: usize, bd: [usize; 3], lo: Vec3, dc: [f64; 3]) -> usize {
    let cc = mesh.cell_centroid(c);
    let mut idx = [0usize; 3];
    for a in 0..3 {
        let f = (cc[a] - lo[a]) / dc[a] + 1.0; // +1 for the single ghost layer
        assert!(
            f >= 0.0,
            "leaf centre {cc:?} falls outside the ghost-inclusive base grid"
        );
        idx[a] = f.floor() as usize;
        assert!(
            idx[a] < bd[a],
            "leaf centre {cc:?} maps outside base dims {bd:?}"
        );
    }
    (idx[0] * bd[1] + idx[1]) * bd[2] + idx[2]
}

/// `MeshHierarchy`: the uniform 2:1 multigrid ladder. Run twice — uniform cells,
/// then geometrically stretched y edges, where the coarse cells have unequal
/// children.
fn amr_hierarchy(case: &AmrCase, base_cfg: &UniformMeshConfig, stretch: f64) -> AmrResult {
    let mut cfg = base_cfg.clone();
    cfg.nx = case.hierarchy_base[0];
    cfg.ny = case.hierarchy_base[1];
    cfg.nz = case.hierarchy_base[2];
    cfg.ng = 1;
    if stretch != 1.0 {
        cfg.y_edges = Some(global_edges(
            cfg.ny,
            cfg.bounds_lo[1],
            cfg.bounds_hi[1],
            stretch,
        ));
    }
    let h = MeshHierarchy::from_base(&cfg, case.hierarchy_levels);
    let fine = h.level(0);
    let coarse = h.level(1);
    let nf = fine.n_cells_total();
    let nc = coarse.n_cells_total();

    let uf: Vec<f64> = (0..nf)
        .map(|c| amr_field(fine.cell_centroid(c), 0.0))
        .collect();
    let mut uc = vec![0.0f64; nc];
    h.restrict(0, &uf, &mut uc);
    let int_fine: f64 = (0..nf)
        .filter(|&c| fine.is_local_cell(c))
        .map(|c| uf[c] * fine.cell_volume(c))
        .sum();
    let int_coarse: f64 = (0..nc)
        .filter(|&c| coarse.is_local_cell(c))
        .map(|c| uc[c] * coarse.cell_volume(c))
        .sum();
    let restrict_integral_rel = (int_coarse - int_fine).abs() / int_fine.abs();

    let x: Vec<f64> = (0..nc)
        .map(|c| 0.41 + (c as f64) * 0.013 - (c as f64 * 0.0027).cos())
        .collect();
    let mut px = vec![0.0f64; nf];
    h.prolong(0, &x, &mut px);
    let int_x: f64 = (0..nc)
        .filter(|&c| coarse.is_local_cell(c))
        .map(|c| x[c] * coarse.cell_volume(c))
        .sum();
    let int_px: f64 = (0..nf)
        .filter(|&c| fine.is_local_cell(c))
        .map(|c| px[c] * fine.cell_volume(c))
        .sum();
    let prolong_integral_rel = (int_px - int_x).abs() / int_x.abs();

    let mut rpx = vec![0.0f64; nc];
    h.restrict(0, &px, &mut rpx);
    let rpx_max_abs = (0..nc)
        .filter(|&c| coarse.is_local_cell(c))
        .map(|c| (rpx[c] - x[c]).abs())
        .fold(0.0f64, f64::max);

    let y: Vec<f64> = (0..nf)
        .map(|c| amr_field(fine.cell_centroid(c), 1.7))
        .collect();
    let mut ry = vec![0.0f64; nc];
    h.restrict(0, &y, &mut ry);
    let lhs: f64 = (0..nf)
        .filter(|&c| fine.is_local_cell(c))
        .map(|c| px[c] * y[c] * fine.cell_volume(c))
        .sum();
    let rhs: f64 = (0..nc)
        .filter(|&c| coarse.is_local_cell(c))
        .map(|c| x[c] * ry[c] * coarse.cell_volume(c))
        .sum();
    let adjoint_rel = (lhs - rhs).abs() / lhs.abs().max(rhs.abs());

    AmrResult {
        name: if stretch == 1.0 {
            "hierarchy_uniform".to_string()
        } else {
            format!("hierarchy_stretch_{stretch}")
        },
        n_coarse: nc,
        n_fine: nf,
        restrict_integral_rel,
        prolong_integral_rel,
        rpx_max_abs,
        adjoint_rel,
    }
}

// ───────────────────────── main ─────────────────────────

/// Stable lower-case spelling of a topology for the machine-read output lines
/// (`sweep.py` keys on it).
fn topology_name(t: HaloTopology) -> &'static str {
    match t {
        HaloTopology::FaceOnly => "face_only",
        HaloTopology::Full26 => "full26",
    }
}

fn usage() -> ! {
    eprintln!(
        "Usage: bench_halo_partition <halo|advect|amr|parity|refuse> <config.toml> \
         [--decomp a,b,c] [--steps N] [--out FILE] [--stretch-y] \
         [--topology face_only|full26] [--stencil upwind|box27]"
    );
    process::exit(2);
}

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
    let mut stretch_y: Option<bool> = None;
    let mut topology = HaloTopology::FaceOnly;
    let mut stencil = Stencil::Upwind;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--decomp" => {
                forced = Some(parse_decomp(&args[i + 1]));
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
                stretch_y = Some(true);
                i += 1;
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
            "--stencil" => {
                stencil = match args[i + 1].as_str() {
                    "upwind" => Stencil::Upwind,
                    "box27" => Stencil::Box27,
                    other => {
                        eprintln!("--stencil must be upwind or box27, got {other}");
                        usage();
                    }
                };
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
            }
        }
    }

    let cfg = Config::from_table(load_toml(&path));
    let grid: UniformMeshConfig = cfg.section("grid");
    let mut halo: HaloCase = cfg.section("halo");
    if let Some(v) = stretch_y {
        halo.stretch_y = v;
    }
    let mut advect: AdvectCase = cfg.section("advect");
    let amr: AmrCase = cfg.section("amr");
    if let Some(s) = steps_override {
        advect.steps = s;
    }

    let mut failures = 0usize;

    match mode.as_str() {
        "amr" => {
            // Serial: no communicator is created at all, so this mode runs under a
            // bare `cargo run` with no MPI launcher.
            let results = vec![
                amr_forest(&amr, &grid),
                amr_hierarchy(&amr, &grid, 1.0),
                amr_hierarchy(&amr, &grid, amr.hierarchy_stretch_ratio),
            ];
            for r in &results {
                println!(
                    "AMR case={} n_coarse={} n_fine={} restrict_integral_rel={:.6e} \
                     prolong_integral_rel={:.6e} rpx_max_abs={:.6e} adjoint_rel={:.6e}",
                    r.name,
                    r.n_coarse,
                    r.n_fine,
                    r.restrict_integral_rel,
                    r.prolong_integral_rel,
                    r.rpx_max_abs,
                    r.adjoint_rel,
                );
            }
            println!("RESULT mode=amr cases={}", results.len());
        }
        "refuse" => {
            // Serial, like `amr`: no communicator is created, so this runs under
            // a bare `cargo run` with no MPI launcher.
            failures += run_refuse(&grid);
        }
        "parity" => {
            if !run_parity(&grid) {
                failures += 1;
            }
            finalize_mpi();
        }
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

            let results = run_halo(&grid, &halo, &comm, forced, topology);
            let n_cases = results.len();
            for r in &results {
                // Global reductions so the printed line is the whole-communicator
                // result, not rank 0's slice.
                let face = comm.all_reduce_sum_f64(r.face_ghosts as f64) as usize;
                let face_exact = comm.all_reduce_sum_f64(r.face_exact as f64) as usize;
                let face_unfilled = comm.all_reduce_sum_f64(r.face_unfilled as f64) as usize;
                let edge = comm.all_reduce_sum_f64(r.edge_ghosts as f64) as usize;
                let edge_filled = comm.all_reduce_sum_f64(r.edge_filled as f64) as usize;
                let edge_exact = comm.all_reduce_sum_f64(r.edge_exact as f64) as usize;
                let corner = comm.all_reduce_sum_f64(r.corner_ghosts as f64) as usize;
                let corner_filled = comm.all_reduce_sum_f64(r.corner_filled as f64) as usize;
                let corner_exact = comm.all_reduce_sum_f64(r.corner_exact as f64) as usize;
                let outside = comm.all_reduce_sum_f64(r.outside_writes as f64) as usize;
                let rev_bad = comm.all_reduce_sum_f64(r.reverse_mismatch as f64) as usize;
                let max_err = -comm.all_reduce_min_f64(-r.forward_max_err);
                let geom = -comm.all_reduce_min_f64(-r.ghost_geom_max_dev);
                let spac = -comm.all_reduce_min_f64(-r.spacing_max_dev);
                let min_ext = comm.all_reduce_min_f64(r.min_local_extent as f64) as usize;
                // `widest_legal` is already a communicator-wide reduction, but
                // reduce again so the printed value cannot depend on which rank
                // formatted the line.
                let widest = comm.all_reduce_min_f64(r.widest_legal as f64) as usize;
                let at_widest =
                    comm.all_reduce_sum_f64(f64::from(r.at_widest)) as i32 == size;

                // The contracted gate. On more than one rank: every face ghost
                // that has an owner is bitwise exact, nothing outside the plan is
                // written, reverse accumulates exactly. Edge/corner coverage is
                // reported, not gated — see the README.
                //
                // On one rank the same run is the negative control: the plan is
                // empty, so there must be *no* owned ghost at all and nothing may
                // have been written.
                let refused = comm.all_reduce_sum_f64(f64::from(r.refused)) as usize;
                let refusal_expected =
                    comm.all_reduce_sum_f64(f64::from(r.expected_refusal)) as usize;
                let legacy_sends = comm.all_reduce_sum_f64(r.legacy_ghost_sends as f64) as usize;
                // Branch on the *reduced* counts, not on this rank's own flags:
                // with remainder partitions only some ranks are too thin for a
                // given `ng`, and every rank must evaluate the same gate.
                let gate_ok = if refused > 0 || refusal_expected > 0 {
                    // Refusal row: the gate is that the plan refused on exactly
                    // the ranks whose interior is too thin for `ng`, and nowhere
                    // else. Before the refusal existed, those ranks would have
                    // sent `legacy_sends` ghost cells as owned interior data.
                    refusal_expected > 0 && refused == refusal_expected && legacy_sends > 0
                } else if size == 1 {
                    face == 0
                        && edge == 0
                        && corner == 0
                        && outside == 0
                        && rev_bad == 0
                        && r.serial_plan
                } else if topology.covers_diagonals() {
                    // Corner-complete plan: *every* ghost with an owner must be
                    // bitwise exact, diagonals included. A pencil decomposition
                    // has no diagonal neighbour at all, so edge/corner counts of
                    // zero are correct here; `sweep.py` is what requires the
                    // *ladder* to reach a decomposition that has them.
                    face > 0
                        && face_exact == face
                        && face_unfilled == 0
                        && edge_filled == edge
                        && edge_exact == edge
                        && corner_filled == corner
                        && corner_exact == corner
                        && outside == 0
                        && rev_bad == 0
                        && max_err == 0.0
                } else {
                    // Face-only plan: faces exact, diagonals recorded (the
                    // documented limitation), nothing outside the plan written.
                    face > 0
                        && face_exact == face
                        && face_unfilled == 0
                        && edge_filled == 0
                        && corner_filled == 0
                        && outside == 0
                        && rev_bad == 0
                        && max_err == 0.0
                };
                if !gate_ok {
                    failures += 1;
                }
                if rank == 0 {
                    println!(
                        "HALO ranks={size} decomp={},{},{} ng={} topology={} stretch_y={} \
                         min_local_extent={} widest_legal_ng={} at_widest={} \
                         refused={} refusal_expected={} \
                         legacy_ghost_sends={} \
                         face_ghosts={} face_exact={} face_unfilled={} edge_ghosts={} \
                         edge_filled={} edge_exact={} corner_ghosts={} corner_filled={} \
                         corner_exact={} outside_writes={} \
                         reverse_mismatch={} forward_max_err={:.6e} ghost_geom_max_dev={:.6e} \
                         spacing_max_dev={:.6e} serial_plan={} status={}",
                        r.decomp[0],
                        r.decomp[1],
                        r.decomp[2],
                        r.ng,
                        topology_name(r.topology),
                        r.stretched,
                        min_ext,
                        widest,
                        at_widest,
                        refused,
                        refusal_expected,
                        legacy_sends,
                        face,
                        face_exact,
                        face_unfilled,
                        edge,
                        edge_filled,
                        edge_exact,
                        corner,
                        corner_filled,
                        corner_exact,
                        outside,
                        rev_bad,
                        max_err,
                        geom,
                        spac,
                        r.serial_plan,
                        if gate_ok { "PASS" } else { "FAIL" },
                    );
                }
            }
            if rank == 0 {
                println!("RESULT mode=halo ranks={size} cases={n_cases} failures={failures}");
            }
            comm.barrier();
            drop(comm);
            finalize_mpi();
        }
        "advect" => {
            let world = get_mpi_world();
            let mut comm = MpiCommBackend::new(world);
            let size = comm.size();
            let rank = comm.rank();
            let global = [grid.nx, grid.ny, grid.nz];
            let decomp = forced.unwrap_or_else(|| {
                factor_decomposition(size, global).expect("rank count must decompose")
            });
            comm.set_processor_grid(decomp, rank_position(rank, decomp));
            let res = run_advect(&grid, &advect, &comm, forced, stencil, topology);
            if let Some(r) = res {
                if let Some(p) = &out_path {
                    let mut bytes = Vec::with_capacity(r.gathered.len() * 8);
                    for v in &r.gathered {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    fs::write(p, &bytes).expect("writing the gathered field");
                }
                println!(
                    "ADVECT ranks={size} decomp={},{},{} stencil={} topology={} nx={} ny={} \
                     nz={} steps={} digest={:016x} sum={:.17e} min={:.17e} max={:.17e}",
                    r.decomp[0],
                    r.decomp[1],
                    r.decomp[2],
                    match stencil {
                        Stencil::Upwind => "upwind",
                        Stencil::Box27 => "box27",
                    },
                    topology_name(topology),
                    grid.nx,
                    grid.ny,
                    grid.nz,
                    r.steps,
                    r.digest,
                    r.global_sum,
                    r.global_min,
                    r.global_max,
                );
                println!("RESULT mode=advect ranks={size} digest={:016x}", r.digest);
            }
            comm.barrier();
            drop(comm);
            finalize_mpi();
        }
        other => {
            eprintln!("unknown mode: {other}");
            usage();
        }
    }

    if failures > 0 {
        eprintln!("CHECKS FAILED: {failures} gated case(s) failed");
        process::exit(1);
    }
}
