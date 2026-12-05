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
//! # Ghost width: the plan refuses a band wider than the interior
//!
//! A plan packs `ng` interior layers per face. If `ng` exceeds a rank's local
//! interior extent on an axis it has a neighbour on, those "interior" indices run
//! off the far side of the interior block and land in the *opposite* ghost band —
//! so the rank would send ghost data as owned data, with matching buffer sizes
//! and no warning. [`HaloPlanError::GhostBandWiderThanInterior`] is returned
//! instead; see [`crate::UniformMesh::try_from_config_decomposed`].

use crate::field_data::{FieldData, FieldRegistry};
use grass_mpi::CommBackend;

/// One neighbor-rank link in a [`HaloPlan`].
///
/// `send_cells[k]` on this rank corresponds to `recv_cells[k]` on the neighbor's
/// matching link (and vice-versa), so both ends agree on cell ordering and the
/// flat `f64` buffer lines up. Both lists have equal length.
pub struct HaloLink {
    /// Rank to exchange with.
    pub rank: i32,
    /// Local interior cells to pack and send (in order).
    pub send_cells: Vec<usize>,
    /// Local ghost cells to unpack received data into (in order).
    pub recv_cells: Vec<usize>,
}

/// The full halo communication pattern for one rank's subdomain. A serial
/// single-rank run produces an empty plan (no links), so exchange is a no-op and
/// the serial `CommBackend`'s `unreachable!` point-to-point methods are never hit.
///
/// **Producer contract** (every backend that builds a `HaloPlan` must uphold):
/// for a link to rank `r`, this rank's `recv_cells` order MUST match the order in
/// which rank `r`'s matching link enumerates the *same* cells in its `send_cells`
/// (and vice-versa). The exchange routines move a flat `f64` buffer positionally —
/// a permuted-but-same-length ordering passes the size `debug_assert` yet delivers
/// wrong-neighbour values silently. `reverse` exchange swaps the send/recv roles,
/// so the ordering must hold in both directions. (The p4est backend gets this for
/// free from p4est's matched mirror/ghost ordering; a structured-pencil backend
/// gets it from matching face traversal on both sides.)
#[derive(Default)]
pub struct HaloPlan {
    /// Per-neighbour exchange links that make up this plan.
    pub links: Vec<HaloLink>,
    /// Which neighbour directions the links cover. Set by the producer; read by
    /// consumers through [`HaloPlan::covers_diagonals`].
    pub topology: HaloTopology,
}

impl HaloPlan {
    /// An empty plan with no links (serial run — nothing to exchange). A serial
    /// plan has no cross-rank ghosts at all, so it satisfies every topology:
    /// [`covers_diagonals`](Self::covers_diagonals) is `true` for it.
    pub fn empty() -> Self {
        Self { links: Vec::new(), topology: HaloTopology::Full26 }
    }

    /// A plan from its links, declaring which directions the producer covered.
    pub fn new(links: Vec<HaloLink>, topology: HaloTopology) -> Self {
        Self { links, topology }
    }

    /// `true` when there is nothing to exchange (serial run).
    pub fn is_serial(&self) -> bool {
        self.links.is_empty()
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
            HaloPlanError::GhostBandWiderThanInterior { axis, ng, extent, neighbor } => write!(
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

/// Forward-exchange a single [`FieldData`] store: owner cells → ghost cells,
/// overwrite semantics. No-op when the store has no forward fields or the plan
/// is serial.
pub fn halo_exchange_forward(
    plan: &HaloPlan,
    field: &mut dyn FieldData,
    comm: &dyn CommBackend,
) {
    let per = field.forward_size();
    if per == 0 {
        return;
    }
    for link in &plan.links {
        let mut send = Vec::with_capacity(link.send_cells.len() * per);
        for &c in &link.send_cells {
            field.pack_forward(c, &mut send);
        }
        let recv = comm.sendrecv_f64(link.rank, &send, link.rank);
        let mut off = 0;
        for &c in &link.recv_cells {
            off += field.unpack_forward(c, &recv[off..]);
        }
        debug_assert_eq!(off, recv.len(), "forward halo size mismatch");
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
    for link in &plan.links {
        let mut send = Vec::with_capacity(link.send_cells.len() * per);
        for &c in &link.send_cells {
            registry.pack_forward_all(c, &mut send);
        }
        let recv = comm.sendrecv_f64(link.rank, &send, link.rank);
        let mut off = 0;
        for &c in &link.recv_cells {
            off += registry.unpack_forward_all(c, &recv[off..]);
        }
        debug_assert_eq!(off, recv.len(), "forward halo size mismatch");
    }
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
    for link in &plan.links {
        // Reverse: pack what we received as ghosts (recv_cells), add into the
        // interior cells we originally sent from (send_cells).
        let mut send = Vec::with_capacity(link.recv_cells.len() * per);
        for &c in &link.recv_cells {
            registry.pack_reverse_all(c, &mut send);
        }
        let recv = comm.sendrecv_f64(link.rank, &send, link.rank);
        let mut off = 0;
        for &c in &link.send_cells {
            off += registry.unpack_reverse_all(c, &recv[off..]);
        }
        debug_assert_eq!(off, recv.len(), "reverse halo size mismatch");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(rank: i32) -> HaloLink {
        HaloLink { rank, send_cells: vec![0], recv_cells: vec![1] }
    }

    #[test]
    fn serial_plan_satisfies_every_topology() {
        // Nothing to exchange ⇒ no ghost has a remote owner ⇒ a diagonal-reading
        // scheme is safe, even though the declared topology is the face-only one.
        let p = HaloPlan { links: Vec::new(), topology: HaloTopology::FaceOnly };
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
