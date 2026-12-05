//! Halo (ghost-cell) exchange — the parallel boundary, expressed without any
//! physics types.
//!
//! # The particle → mesh inversion
//!
//! In SOIL the halo is *dynamic*: particles move, so every rebuild recomputes
//! which atoms are ghosts and reconstructs the swap lists. In FIELD the mesh is
//! *static*, so the halo is computed **once** and reused every step. A
//! [`HaloPlan`] is just two index lists per neighbor rank: "pack these local
//! cells, send them; unpack what comes back into these ghost cells".
//!
//! Crucially, the plan holds no notion of *what* lives in a cell — it moves
//! whatever the [`FieldRegistry`] says is forward/reverse exchangeable. This is
//! what fixes toy-cfd's layering inversion, where `cfd_grid::ghost_exchange`
//! hardcoded `ConsVar` and `FIELDS_PER_CELL = 5`.
//!
//! # Face-only or corner-complete: [`HaloTopology`]
//!
//! A [`crate::UniformMesh`] plan exchanges either
//!
//! - [`HaloTopology::FaceOnly`] (the default) — the six axis-face slabs only. No
//!   corner/edge (diagonal) ghost is ever written. This is sufficient for
//!   face-flux FVM and for *separable* stencils (a Laplacian `∂xx+∂yy+∂zz` only
//!   reads axis neighbors), and it is the cheapest plan: 6 links instead of 26.
//! - [`HaloTopology::Full26`] — all 26 neighbour directions, so **every** ghost
//!   cell that has an owner elsewhere in the domain is delivered. Required by any
//!   scheme that reads a diagonal ghost: a mixed derivative `∂²/∂x∂y`, a 27-point
//!   stencil, D3Q19/D3Q27 lattice-Boltzmann streaming, trilinear sampling that
//!   straddles a subdomain corner, or an immersed-boundary image point.
//!
//! Which one a mesh builds is a **physics-tier** opt-in, not a user knob: a
//! scheme that reads diagonals needs them in every run, so it should not be
//! possible to configure it wrongly. Request it where the mesh is built —
//! [`crate::UniformMeshPlugin::with_halo_topology`] through the plugin stack, or
//! [`crate::UniformMesh::try_from_config_decomposed_with`] directly. The
//! face-only default was measured by
//! `examples/bench_halo_partition` to leave 18,048 owned diagonal ghosts stale
//! across its rank ladder, with **no** error of any kind — a diagonal-reading
//! scheme on a face-only plan is silently wrong under MPI. A consumer that needs
//! diagonals should therefore say so at setup rather than trust the default:
//!
//! ```rust,ignore
//! // dev_field_lbm, D3Q27 streaming — refuse to run on a face-only plan.
//! mesh.halo_plan().require_diagonal_coverage("D3Q27 streaming");
//! ```
//!
//! # Periodic rank wrap: [`HaloPeriodicity`]
//!
//! A [`HaloPlan`] is built from the process grid, so by default a rank at the
//! edge of the grid has **no** neighbour across that face: the ghost band there
//! lies outside the global domain, has no owner, and a boundary condition fills
//! it. That is right for a wall or an inflow and wrong for a *periodic* axis,
//! where the owner of the low-side ghost band is the rank at the far end of the
//! same axis.
//!
//! [`HaloPeriodicity`] is the per-axis opt-in that supplies those links. On an
//! axis marked periodic the process-grid lookup wraps (`pos + off` is taken
//! modulo the grid extent on that axis), so
//!
//! - the edge ranks gain links to each other, and every ghost cell on a periodic
//!   axis has an owner;
//! - the wrapped face stops being a physical boundary, so
//!   [`FvMesh::for_each_face`](crate::FvMesh::for_each_face) no longer emits a
//!   `patch` there and no BC is applied on top of the halo;
//! - a periodic ghost is filled with the owner's value **bitwise** — the wrap is
//!   an index permutation, not an interpolation.
//!
//! Three things make this more than "one more neighbour direction", and all
//! three are why it had to go in the substrate rather than in a solver:
//!
//! 1. **Self-wrap.** When a periodic axis is not split (`decomp[axis] == 1`, the
//!    usual case for a periodic channel decomposed along its other axes) the
//!    wrapped neighbour *is* this rank. That is not a message; it is a local
//!    copy, from this rank's interior layers on one side into its own ghost band
//!    on the other. Those blocks live in [`HaloPlan::local_copies`] and never
//!    reach the communicator, which is also what keeps a **single-rank** periodic
//!    run working with the serial backend (whose point-to-point methods are
//!    `unreachable!`).
//! 2. **Two links to the same rank.** With `decomp[axis] == 2` a rank's low and
//!    high neighbours on that axis are the *same* rank, and with
//!    [`HaloTopology::Full26`] on a 2x2 grid as many as four of a rank's links can
//!    land on one peer. The exchange routines move untagged buffers that match by
//!    **post order**, so the two ends must enumerate a shared channel in the same
//!    order. They do, because every producer sorts a rank's links by a key that is
//!    equal for the two ends of a link (see [`HaloPlan`]'s producer contract) —
//!    the unordered direction pair, then the set of axes the link wrapped on,
//!    which is provably the same set at both ends.
//! 3. **The exchange is one batch.** With wrap links the per-link
//!    "`Isend` then blocking receive" pattern is no longer obviously
//!    deadlock-free, so [`halo_exchange_forward_all`] and friends post every
//!    swap through [`CommBackend::sendrecv_batch_f64_into`] and wait on all of
//!    them — which is what GRASS added that method for.
//!
//! Periodicity is a **physics-tier** opt-in like [`HaloTopology`], requested
//! where the mesh is built ([`crate::UniformMeshPlugin::with_halo_periodicity`],
//! or [`crate::UniformMesh::try_from_config_decomposed_periodic`]), and a
//! consumer that requires it should say so loudly at setup:
//!
//! ```rust,ignore
//! // dev_field_lbm, a periodic channel: refuse to run without the x wrap.
//! mesh.halo_plan().require_periodic_coverage([true, false, false], "periodic channel");
//! ```
//!
//! No physics lives here: the wrap is pure index arithmetic on the process grid.
//! The named second consumer is **`dev_field_lbm`**, which needs periodic
//! channels under MPI; `dev_field_fem` and a future conduction / material-
//! response solver need the same for periodic unit cells.
//!
//! # Ghost width: the plan refuses a band wider than the interior
//!
//! A plan packs `ng` interior layers per face. If `ng` exceeds a rank's local
//! interior extent on an axis it has a neighbour on, those "interior" indices run
//! off the far side of the interior block and land in the *opposite* ghost band —
//! so the rank would send ghost data as owned data, with matching buffer sizes
//! and no warning. [`HaloPlanError::GhostBandWiderThanInterior`] is returned
//! instead; see [`crate::UniformMesh::try_from_config_decomposed`].

use crate::field_data::{FieldData, FieldRegistry};
use grass_mpi::{CommBackend, SendRecvOp};

/// One neighbor-rank link in a [`HaloPlan`].
///
/// `send_cells[k]` on this rank corresponds to `recv_cells[k]` on the neighbor's
/// matching link (and vice-versa), so both ends agree on cell ordering and the
/// flat `f64` buffer lines up. Both lists have equal length.
///
/// `rank` is never this rank's own. A link whose owner turns out to be this rank
/// — which a periodic wrap on an unsplit axis produces — is a
/// [`HaloLocalCopy`] instead, so nothing is ever sent to self.
pub struct HaloLink {
    /// Rank to exchange with. Never equal to this rank.
    pub rank: i32,
    /// Local interior cells to pack and send (in order).
    pub send_cells: Vec<usize>,
    /// Local ghost cells to unpack received data into (in order).
    pub recv_cells: Vec<usize>,
}

/// A block of ghost cells whose owner is **this rank itself**.
///
/// Produced only by a [`HaloPeriodicity`] wrap on an axis the process grid does
/// not split (`decomp[axis] == 1`): the ghost band on one side of the rank is
/// owned by the rank's own interior layers on the other side. There is no
/// message — the exchange routines copy `src_cells[k]` into `dst_cells[k]`
/// (forward) or accumulate `dst_cells[k]` into `src_cells[k]` (reverse).
///
/// Keeping these out of [`HaloPlan::links`] is what lets a **serial** run carry a
/// periodic halo at all: [`grass_mpi::SingleProcessComm`]'s point-to-point
/// methods are `unreachable!` by design, and a self-send under real MPI is
/// documented as the caller's job, not the backend's.
///
/// `src_cells` and `dst_cells` have equal length, are disjoint (interior versus
/// ghost band), and are in matching order.
pub struct HaloLocalCopy {
    /// Local interior cells to read (in order).
    pub src_cells: Vec<usize>,
    /// Local ghost cells to write (in order).
    pub dst_cells: Vec<usize>,
}

/// The full halo communication pattern for one rank's subdomain. A serial
/// single-rank run produces an empty plan (no links), so exchange is a no-op and
/// the serial `CommBackend`'s `unreachable!` point-to-point methods are never hit.
///
/// **Producer contract** (every backend that builds a `HaloPlan` must uphold):
///
/// 1. For a link to rank `r`, this rank's `recv_cells` order MUST match the order
///    in which rank `r`'s matching link enumerates the *same* cells in its
///    `send_cells` (and vice-versa). The exchange routines move a flat `f64`
///    buffer positionally — a permuted-but-same-length ordering passes the size
///    `debug_assert` yet delivers wrong-neighbour values silently. `reverse`
///    exchange swaps the send/recv roles, so the ordering must hold in both
///    directions. (The p4est backend gets this for free from p4est's matched
///    mirror/ghost ordering; a structured-pencil backend gets it from matching
///    face traversal on both sides.)
/// 2. When a rank has **more than one** link to the same peer — which only a
///    [`HaloPeriodicity`] wrap produces, on a process grid with one or two ranks
///    on a periodic axis — the two ends MUST enumerate that channel's links in
///    the same relative order, because the exchange posts untagged buffers that
///    MPI matches by post order. Positional pairing is therefore "the `k`-th link
///    from `a` to `b` pairs with the `k`-th link from `b` to `a`".
/// 3. No link's `rank` is this rank's own. A block this rank owns itself is a
///    [`HaloLocalCopy`] in [`local_copies`](Self::local_copies).
///
/// [`UniformMesh`](crate::UniformMesh) satisfies (2) by sorting a rank's links on a
/// key that is *provably equal at both ends of a link*: the unordered direction
/// pair (`off` and `-off` canonicalise to the same code) followed by the set of
/// axes the link wrapped on (if this rank's `off` link wrapped on axis `a`, the
/// peer's `-off` link wrapped on `a` too, and conversely). That key is also
/// injective over the links to one peer, which is exactly what (2) needs.
#[derive(Default)]
pub struct HaloPlan {
    /// Per-neighbour exchange links that make up this plan.
    pub links: Vec<HaloLink>,
    /// Blocks whose owner is this rank itself — a periodic wrap on an axis the
    /// process grid does not split. Copied locally; never communicated.
    pub local_copies: Vec<HaloLocalCopy>,
    /// Which neighbour directions the links cover. Set by the producer; read by
    /// consumers through [`HaloPlan::covers_diagonals`].
    pub topology: HaloTopology,
    /// Which axes this plan wraps periodically. Set by the producer; read by
    /// consumers through [`HaloPlan::periodicity`].
    pub periodicity: HaloPeriodicity,
}

impl HaloPlan {
    /// An empty plan with no links (serial run — nothing to exchange). A serial
    /// plan has no cross-rank ghosts at all, so it satisfies every topology:
    /// [`covers_diagonals`](Self::covers_diagonals) is `true` for it.
    pub fn empty() -> Self {
        Self {
            links: Vec::new(),
            local_copies: Vec::new(),
            topology: HaloTopology::Full26,
            periodicity: HaloPeriodicity::NONE,
        }
    }

    /// A plan from its links, declaring which directions the producer covered.
    /// Non-periodic: no local copies and no wrapped axes.
    pub fn new(links: Vec<HaloLink>, topology: HaloTopology) -> Self {
        Self {
            links,
            local_copies: Vec::new(),
            topology,
            periodicity: HaloPeriodicity::NONE,
        }
    }

    /// A plan from its links *and* its self-owned periodic blocks, declaring both
    /// the directions covered and the axes wrapped.
    pub fn new_periodic(
        links: Vec<HaloLink>,
        local_copies: Vec<HaloLocalCopy>,
        topology: HaloTopology,
        periodicity: HaloPeriodicity,
    ) -> Self {
        Self {
            links,
            local_copies,
            topology,
            periodicity,
        }
    }

    /// `true` when there is nothing to exchange at all — no cross-rank link and
    /// no self-owned periodic block.
    ///
    /// A periodic single-rank mesh is **not** serial by this definition: it has
    /// no links but it does have [`local_copies`](Self::local_copies) that must
    /// run, and its ghosts do have owners. Reporting it as serial is what would
    /// make [`covers_diagonals`](Self::covers_diagonals) wrongly green on a
    /// face-only periodic plan.
    pub fn is_serial(&self) -> bool {
        self.links.is_empty() && self.local_copies.is_empty()
    }

    /// Which axes this plan wraps periodically.
    pub fn periodicity(&self) -> HaloPeriodicity {
        self.periodicity
    }

    /// Panic unless this plan wraps every axis `axes` asks for, naming
    /// `consumer` in the message.
    ///
    /// The counterpart of [`require_diagonal_coverage`](Self::require_diagonal_coverage)
    /// for a scheme whose *problem* is periodic (a periodic channel, a periodic
    /// unit cell, a Taylor-Green or isentropic-vortex verification case). Without
    /// the wrap those ghosts have no owner and a boundary condition fills them,
    /// which changes the answer rather than erroring — so a consumer that needs
    /// the wrap should refuse at setup.
    pub fn require_periodic_coverage(&self, axes: [bool; 3], consumer: &str) {
        for (a, &want) in axes.iter().enumerate() {
            assert!(
                !want || self.periodicity.axis(a),
                "{consumer} requires a periodic halo wrap on axis {a}, but this halo plan \
                 wraps {:?}. Without the wrap the ghost band on that axis has no owner and \
                 is filled by a boundary condition instead, silently changing the answer. \
                 Build the mesh with the wrap: \
                 UniformMeshPlugin::new(cfg).with_halo_periodicity(HaloPeriodicity::on({axes:?})), \
                 or UniformMesh::try_from_config_decomposed_periodic(.., HaloPeriodicity::on({axes:?})).",
                self.periodicity.axes
            );
        }
    }

    /// `true` when a scheme that reads a diagonal (edge or corner) ghost is safe
    /// under this plan — either the plan covers all 26 neighbour directions, or
    /// there is nothing to exchange at all (serial, so no ghost has a remote
    /// owner).
    pub fn covers_diagonals(&self) -> bool {
        self.is_serial() || self.topology.covers_diagonals()
    }

    /// Panic unless [`covers_diagonals`](Self::covers_diagonals) holds, naming
    /// `consumer` in the message. This is the "fail loudly instead of reading
    /// stale data" guard for a diagonal-reading scheme (D3Q19/D3Q27 streaming, a
    /// mixed-derivative element stencil, an IBM image point): call it once at
    /// setup, where a configuration error is cheap to report, rather than
    /// silently producing wrong answers for the whole run.
    pub fn require_diagonal_coverage(&self, consumer: &str) {
        assert!(
            self.covers_diagonals(),
            "{consumer} reads diagonal (edge/corner) ghost cells, but this halo plan is \
             {:?} — it exchanges only the six axis-face slabs, so every diagonal ghost would \
             hold stale data with no error. Build the mesh with \
             HaloTopology::Full26: UniformMeshPlugin::new(cfg)\
             .with_halo_topology(HaloTopology::Full26), or \
             UniformMesh::try_from_config_decomposed_with(.., HaloTopology::Full26).",
            self.topology
        );
    }
}

/// Which axes a [`HaloPlan`] wraps periodically.
///
/// Opt-in, per axis, and `NONE` by default — a plan that does not wrap is the
/// historical behaviour, where the ghost band at the edge of the process grid has
/// no owner and a boundary condition fills it.
///
/// Marking an axis periodic changes three things at once, which is why it is one
/// flag and not three: the process-grid neighbour lookup wraps on that axis, the
/// faces on that axis stop being physical boundaries (so no BC is applied on top
/// of the halo), and the ghost band on that axis gains an owner — possibly this
/// rank itself, see [`HaloPlan::local_copies`].
///
/// Like [`HaloTopology`], this belongs to the tier that owns the *problem*, not
/// to a user knob that could disagree with the boundary conditions: request it
/// where the mesh is built.
///
/// ```
/// use field_core::HaloPeriodicity;
/// let p = HaloPeriodicity::on([true, false, true]);
/// assert!(p.axis(0) && !p.axis(1) && p.axis(2));
/// assert!(p.any());
/// assert_eq!(p.count(), 2);
/// assert!(!HaloPeriodicity::NONE.any());
/// assert_eq!(HaloPeriodicity::ALL.count(), 3);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct HaloPeriodicity {
    /// Per-axis wrap flags (0 = x, 1 = y, 2 = z).
    pub axes: [bool; 3],
}

impl HaloPeriodicity {
    /// No axis wraps — the default, and the historical behaviour.
    pub const NONE: Self = Self { axes: [false; 3] };
    /// All three axes wrap (a fully periodic box / unit cell).
    pub const ALL: Self = Self { axes: [true; 3] };

    /// Wrap exactly the axes flagged `true`.
    #[must_use]
    pub const fn on(axes: [bool; 3]) -> Self {
        Self { axes }
    }

    /// Wrap only `axis` (0 = x, 1 = y, 2 = z).
    ///
    /// # Panics
    ///
    /// Panics if `axis > 2`.
    #[must_use]
    pub fn only(axis: usize) -> Self {
        assert!(axis < 3, "axis {axis} is not 0, 1 or 2");
        let mut axes = [false; 3];
        axes[axis] = true;
        Self { axes }
    }

    /// Whether `axis` wraps. `false` for `axis > 2`, so a caller indexing a
    /// direction offset does not need its own bound check.
    #[must_use]
    pub fn axis(self, axis: usize) -> bool {
        axis < 3 && self.axes[axis]
    }

    /// Whether any axis wraps.
    #[must_use]
    pub fn any(self) -> bool {
        self.axes.iter().any(|&p| p)
    }

    /// How many axes wrap (0..=3).
    #[must_use]
    pub fn count(self) -> usize {
        self.axes.iter().filter(|&&p| p).count()
    }
}

/// Which neighbour directions a [`HaloPlan`] exchanges with.
///
/// A structured rank has up to 26 neighbours in 3-D: 6 across a face, 12 across
/// an edge, 8 across a corner. A plan that omits the diagonal 20 is cheaper and
/// correct for separable stencils, and silently wrong for anything that reads a
/// diagonal ghost — so which one a plan is must be queryable, not assumed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HaloTopology {
    /// The six axis-face slabs only (the historical [`crate::UniformMesh`]
    /// behaviour, and still the default). Edge and corner ghosts are never
    /// written.
    #[default]
    FaceOnly,
    /// All 26 neighbour directions: every ghost cell with an owner elsewhere in
    /// the domain is delivered (corner-complete).
    Full26,
}

impl HaloTopology {
    /// `true` for [`HaloTopology::Full26`] — the plan delivers edge and corner
    /// ghosts as well as faces.
    pub fn covers_diagonals(self) -> bool {
        matches!(self, HaloTopology::Full26)
    }
}

/// Why a [`HaloPlan`] could not be built for a mesh partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HaloPlanError {
    /// This rank owns fewer interior cells along `axis` than the `ng` ghost
    /// layers the plan would have to pack from it, and it has a neighbour on that
    /// axis, so the plan would send ghost cells as owned interior data.
    GhostBandWiderThanInterior {
        /// Axis (0 = x, 1 = y, 2 = z) whose local interior is too thin.
        axis: usize,
        /// Ghost layers per side requested by the mesh config.
        ng: usize,
        /// This rank's local interior extent along `axis`.
        extent: usize,
        /// A neighbour rank on `axis` — the rank that would have received the
        /// mis-packed data.
        neighbor: i32,
    },
}

impl std::fmt::Display for HaloPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HaloPlanError::GhostBandWiderThanInterior {
                axis,
                ng,
                extent,
                neighbor,
            } => write!(
                f,
                "halo plan refused: ng = {ng} ghost layers on axis {axis}, but this rank owns \
                 only {extent} interior cell(s) there and has neighbour rank {neighbor} across \
                 it. The plan would pack send indices from the opposite ghost band and send \
                 them as owned interior data, with matching buffer sizes and no error. Use \
                 ng <= {extent}, fewer ranks on axis {axis}, or a finer global grid."
            ),
        }
    }
}

impl std::error::Error for HaloPlanError {}

/// Post every link's swap in one batch and wait for all of them.
///
/// `per` is the number of `f64` per cell. `pack(cell, &mut buf)` appends one
/// cell's payload; `unpack(cell, &buf)` consumes it and returns how many it
/// took. The two are called in the link order the plan declares, which is the
/// order both ends of a channel agree on (see [`HaloPlan`]'s producer contract).
///
/// # Why one batch rather than a `sendrecv` per link
///
/// The per-link form was `immediate_send` followed by a *blocking* receive. With
/// one link per peer and a fixed direction order that happens to work, but a
/// [`HaloPeriodicity`] wrap can give a rank two (or, on a 2x2 grid with
/// [`HaloTopology::Full26`], four) links to the same peer, and the order the
/// peers reach each other's channels is then no longer lock-step. Posting every
/// `Irecv`/`Isend` first and waiting on all of them afterwards is deadlock-free
/// for any link set, and it is what [`CommBackend::sendrecv_batch_f64_into`]
/// exists for. Results are unchanged: the same bytes move between the same cells
/// in the same order.
fn exchange_batch(
    plan: &HaloPlan,
    per: usize,
    send_of: &[Vec<usize>],
    recv_of: &[Vec<usize>],
    mut pack: impl FnMut(usize, &mut Vec<f64>),
    mut unpack: impl FnMut(usize, &[f64]) -> usize,
    comm: &dyn CommBackend,
) {
    debug_assert_eq!(send_of.len(), plan.links.len());
    debug_assert_eq!(recv_of.len(), plan.links.len());
    if plan.links.is_empty() {
        return;
    }
    let mut sends: Vec<Vec<f64>> = Vec::with_capacity(plan.links.len());
    let mut recvs: Vec<Vec<f64>> = Vec::with_capacity(plan.links.len());
    for (s_cells, r_cells) in send_of.iter().zip(recv_of.iter()) {
        let mut buf = Vec::with_capacity(s_cells.len() * per);
        for &c in s_cells {
            pack(c, &mut buf);
        }
        sends.push(buf);
        recvs.push(vec![0.0; r_cells.len() * per]);
    }
    {
        let mut ops: Vec<SendRecvOp<'_>> = plan
            .links
            .iter()
            .zip(sends.iter())
            .zip(recvs.iter_mut())
            .map(|((link, s), r)| SendRecvOp {
                dest: link.rank,
                send_buf: s.as_slice(),
                source: link.rank,
                recv_buf: r.as_mut_slice(),
            })
            .collect();
        comm.sendrecv_batch_f64_into(&mut ops);
    }
    for (r_cells, buf) in recv_of.iter().zip(recvs.iter()) {
        let mut off = 0;
        for &c in r_cells {
            off += unpack(c, &buf[off..]);
        }
        debug_assert_eq!(off, buf.len(), "halo size mismatch");
    }
}

/// Copy the self-owned periodic blocks of `plan`: `src_cells[k]` → `dst_cells[k]`
/// with the caller's pack/unpack, in two passes so `pack` sees only pre-exchange
/// values even when a later copy's destination is an earlier copy's source.
///
/// (That cannot happen for a [`UniformMesh`](crate::UniformMesh) plan — sources
/// are interior cells and destinations are ghosts, which are disjoint — but a
/// future producer should not be able to break it by accident.)
fn apply_local_copies(
    plan: &HaloPlan,
    per: usize,
    forward: bool,
    mut pack: impl FnMut(usize, &mut Vec<f64>),
    mut unpack: impl FnMut(usize, &[f64]) -> usize,
) {
    if plan.local_copies.is_empty() {
        return;
    }
    let mut bufs: Vec<Vec<f64>> = Vec::with_capacity(plan.local_copies.len());
    for lc in &plan.local_copies {
        // Forward: read the interior sources. Reverse: read the ghost
        // destinations and accumulate back into the interior sources.
        let from = if forward {
            &lc.src_cells
        } else {
            &lc.dst_cells
        };
        let mut buf = Vec::with_capacity(from.len() * per);
        for &c in from {
            pack(c, &mut buf);
        }
        bufs.push(buf);
    }
    for (lc, buf) in plan.local_copies.iter().zip(bufs.iter()) {
        let into = if forward {
            &lc.dst_cells
        } else {
            &lc.src_cells
        };
        let mut off = 0;
        for &c in into {
            off += unpack(c, &buf[off..]);
        }
        debug_assert_eq!(off, buf.len(), "local periodic copy size mismatch");
    }
}

/// Forward-exchange a single [`FieldData`] store: owner cells → ghost cells,
/// overwrite semantics. No-op when the store has no forward fields or the plan
/// has nothing to move.
pub fn halo_exchange_forward(plan: &HaloPlan, field: &mut dyn FieldData, comm: &dyn CommBackend) {
    let per = field.forward_size();
    if per == 0 {
        return;
    }
    let sends: Vec<Vec<usize>> = plan.links.iter().map(|l| l.send_cells.clone()).collect();
    let recvs: Vec<Vec<usize>> = plan.links.iter().map(|l| l.recv_cells.clone()).collect();
    {
        let f = std::cell::RefCell::new(&mut *field);
        exchange_batch(
            plan,
            per,
            &sends,
            &recvs,
            |c, buf| f.borrow_mut().pack_forward(c, buf),
            |c, buf| f.borrow_mut().unpack_forward(c, buf),
            comm,
        );
        apply_local_copies(
            plan,
            per,
            true,
            |c, buf| f.borrow_mut().pack_forward(c, buf),
            |c, buf| f.borrow_mut().unpack_forward(c, buf),
        );
    }
}

/// Forward-exchange **every** forward-participating store in the registry in one
/// pass per neighbor (cell data interleaved in declaration order). This is the
/// per-step entry point physics calls; it is the mesh counterpart to SOIL's
/// `forward_comm`.
pub fn halo_exchange_forward_all(
    plan: &HaloPlan,
    registry: &FieldRegistry,
    comm: &dyn CommBackend,
) {
    let per = registry.forward_size();
    if per == 0 {
        return;
    }
    let sends: Vec<Vec<usize>> = plan.links.iter().map(|l| l.send_cells.clone()).collect();
    let recvs: Vec<Vec<usize>> = plan.links.iter().map(|l| l.recv_cells.clone()).collect();
    exchange_batch(
        plan,
        per,
        &sends,
        &recvs,
        |c, buf| registry.pack_forward_all(c, buf),
        |c, buf| registry.unpack_forward_all(c, buf),
        comm,
    );
    apply_local_copies(
        plan,
        per,
        true,
        |c, buf| registry.pack_forward_all(c, buf),
        |c, buf| registry.unpack_forward_all(c, buf),
    );
}

/// Reverse-exchange every reverse-participating store: ghost contributions →
/// owner cells, **accumulate** (`+=`) semantics. The send/recv roles swap
/// relative to forward — we pack the *ghost* cells and add into the *interior*
/// cells that own them. Used for AMR reflux corrections and FEM-style assembly.
pub fn halo_exchange_reverse_all(
    plan: &HaloPlan,
    registry: &FieldRegistry,
    comm: &dyn CommBackend,
) {
    let per = registry.reverse_size();
    if per == 0 {
        return;
    }
    // Reverse: pack what we received as ghosts (recv_cells), add into the
    // interior cells we originally sent from (send_cells).
    let sends: Vec<Vec<usize>> = plan.links.iter().map(|l| l.recv_cells.clone()).collect();
    let recvs: Vec<Vec<usize>> = plan.links.iter().map(|l| l.send_cells.clone()).collect();
    exchange_batch(
        plan,
        per,
        &sends,
        &recvs,
        |c, buf| registry.pack_reverse_all(c, buf),
        |c, buf| registry.unpack_reverse_all(c, buf),
        comm,
    );
    apply_local_copies(
        plan,
        per,
        false,
        |c, buf| registry.pack_reverse_all(c, buf),
        |c, buf| registry.unpack_reverse_all(c, buf),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(rank: i32) -> HaloLink {
        HaloLink {
            rank,
            send_cells: vec![0],
            recv_cells: vec![1],
        }
    }

    #[test]
    fn serial_plan_satisfies_every_topology() {
        // Nothing to exchange ⇒ no ghost has a remote owner ⇒ a diagonal-reading
        // scheme is safe, even though the declared topology is the face-only one.
        let p = HaloPlan {
            topology: HaloTopology::FaceOnly,
            ..HaloPlan::empty()
        };
        assert!(p.is_serial());
        assert!(p.covers_diagonals());
        p.require_diagonal_coverage("a 27-point stencil");
        assert!(HaloPlan::empty().covers_diagonals());
        assert!(HaloPlan::default().covers_diagonals());
    }

    #[test]
    fn face_only_plan_with_links_does_not_cover_diagonals() {
        let p = HaloPlan::new(vec![link(1)], HaloTopology::FaceOnly);
        assert!(!p.is_serial());
        assert!(!p.covers_diagonals());
        assert!(!HaloTopology::FaceOnly.covers_diagonals());
    }

    #[test]
    fn full26_plan_covers_diagonals() {
        let p = HaloPlan::new(vec![link(1)], HaloTopology::Full26);
        assert!(p.covers_diagonals());
        assert!(HaloTopology::Full26.covers_diagonals());
        p.require_diagonal_coverage("D3Q27 streaming");
    }

    #[test]
    #[should_panic(expected = "D3Q27 streaming reads diagonal")]
    fn require_diagonal_coverage_refuses_a_face_only_plan() {
        HaloPlan::new(vec![link(1)], HaloTopology::FaceOnly)
            .require_diagonal_coverage("D3Q27 streaming");
    }

    #[test]
    fn periodicity_accessors() {
        let p = HaloPeriodicity::on([false, true, false]);
        assert!(!p.axis(0) && p.axis(1) && !p.axis(2));
        // Out-of-range axis answers `false` rather than panicking, so a caller
        // walking a direction offset needs no bound check of its own.
        assert!(!p.axis(3));
        assert_eq!(p.count(), 1);
        assert_eq!(
            HaloPeriodicity::only(2),
            HaloPeriodicity::on([false, false, true])
        );
        assert_eq!(HaloPeriodicity::default(), HaloPeriodicity::NONE);
        assert!(!HaloPeriodicity::NONE.any());
        assert!(HaloPeriodicity::ALL.any());
    }

    #[test]
    fn a_periodic_single_rank_plan_is_not_serial() {
        // No links, but local copies to run: calling that "serial" is what would
        // make `covers_diagonals` green on a face-only periodic plan whose
        // diagonal periodic ghosts are never written.
        let p = HaloPlan::new_periodic(
            Vec::new(),
            vec![HaloLocalCopy {
                src_cells: vec![3],
                dst_cells: vec![0],
            }],
            HaloTopology::FaceOnly,
            HaloPeriodicity::only(0),
        );
        assert!(!p.is_serial());
        assert!(!p.covers_diagonals());
        assert_eq!(p.periodicity(), HaloPeriodicity::only(0));
        p.require_periodic_coverage([true, false, false], "a periodic channel");
    }

    #[test]
    #[should_panic(expected = "requires a periodic halo wrap on axis 1")]
    fn require_periodic_coverage_refuses_a_non_wrapping_plan() {
        HaloPlan::new(vec![link(1)], HaloTopology::Full26)
            .require_periodic_coverage([false, true, false], "a periodic unit cell");
    }

    #[test]
    fn require_periodic_coverage_accepts_more_wrap_than_asked_for() {
        // Asking for one axis must not refuse a fully periodic box.
        HaloPlan::new_periodic(
            vec![link(1)],
            Vec::new(),
            HaloTopology::Full26,
            HaloPeriodicity::ALL,
        )
        .require_periodic_coverage([false, false, true], "a periodic unit cell");
    }

    #[test]
    fn plan_error_names_the_axis_extent_and_neighbour() {
        let e = HaloPlanError::GhostBandWiderThanInterior {
            axis: 2,
            ng: 3,
            extent: 2,
            neighbor: 1,
        };
        let s = e.to_string();
        assert!(s.contains("ng = 3 ghost layers on axis 2"), "{s}");
        assert!(s.contains("only 2 interior cell(s)"), "{s}");
        assert!(s.contains("neighbour rank 1"), "{s}");
        assert!(s.contains("ng <= 2"), "{s}");
    }
}
