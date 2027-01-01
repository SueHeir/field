//! Decomposition invariance: reduce a distributed cell field to a
//! **partition-independent** digest.
//!
//! # The question this module answers
//!
//! "Did changing the rank count or the process grid change the answer?" is the
//! single most useful question to ask of a distributed mesh solver, and the only
//! honest way to ask it is to compare *bytes*. A tolerance-based comparison
//! ("the checksums agree to 14 digits") cannot distinguish a correct answer from
//! one whose halo is one cell stale: a stale ghost perturbs the interior by a
//! quantity that looks exactly like round-off at step one and like physics by
//! step a thousand.
//!
//! So this module does two things, and nothing else:
//!
//! 1. [`gather_cells_to_root`] — collect every rank's interior cells onto rank 0
//!    **in global index order**, independently of which rank owns what. The
//!    per-rank payload carries its own `(offset, extent)` header, so rank 0 never
//!    assumes a layout and a hole in the gather is a hard failure rather than a
//!    silently wrong digest.
//! 2. [`digest_f64`] — FNV-1a over the raw little-endian IEEE-754 bytes of that
//!    global array. Two runs agree on this value *iff* they agree bit for bit.
//!
//! [`partition_digest`] is the two composed, which is what a gate actually calls.
//!
//! # Why it lives in the substrate
//!
//! Nothing here knows any physics: the input is a `Fn(cell) -> f64` and the
//! output is 64 bits. Every mesh tier on FIELD needs the same gate, and three
//! have already hand-rolled a weaker version of it:
//!
//! - **`dev_field_lbm`** and **`dev_field_fem`** — their `VALIDATION.md` records
//!   multi-rank agreement as *checksums agreeing to 14 digits*. Routed through
//!   [`partition_digest`] those become bitwise gates with no change of intent.
//! - **`dev_soil_mpm`** — runs the same [`UniformMesh`](crate::UniformMesh) halo
//!   with no partition gate of its own at all; its grid momentum field is a
//!   `Fn(cell) -> f64` like any other.
//! - **`dev_field_efvm`** — the CFD tier, whose conserved-variable columns are
//!   gated this way by `examples/bench_halo_partition`.
//!
//! # Determinism is the caller's job, not this module's
//!
//! A digest can only be partition-invariant if the *update* is. Floating-point
//! addition is not associative, so a stencil whose accumulation order depends on
//! the local index range will produce a different last bit on a different
//! decomposition — correctly, and this gate will correctly flag it. Write the
//! per-cell arithmetic in a fixed order (a fixed neighbour-offset table, not an
//! iteration over a rank-local neighbour list) and the digest is exactly
//! reproducible; see `examples/bench_halo_partition`'s `BOX27`.
//!
//! **A face loop is the one case the substrate now settles for you.** A
//! finite-volume update does not choose its own summation order: the order a
//! cell's six contributions arrive in is whatever order the mesh emitted its
//! faces in. [`UniformMesh`](crate::UniformMesh) therefore *declares* that order
//! and keeps it identical serial and partitioned (`x-lo, x-hi, y-lo, y-hi,
//! z-lo, z-hi` for every cell, on every decomposition), so
//! `acc[owner] += F; acc[other] -= F;` over
//! [`FvMesh::for_each_face`](crate::FvMesh::for_each_face) is bitwise
//! rank-invariant with no care required from the caller. The forest meshes do
//! not declare one yet. See `crates/field_core/tests/face_accumulation_order.rs`.

use crate::mesh::StructuredMesh;
use grass_mpi::CommBackend;

/// Header length of a gather payload: `offset[3]` then `extent[3]`.
const HEADER: usize = 6;

/// FNV-1a-style offset basis: the canonical FNV-64 one.
const DIGEST_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// The odd multiplier [`digest_f64`] mixes with.
///
/// **This is not the canonical FNV-64 prime.** That is `0x0000_0100_0000_01b3`;
/// this is one hex digit longer. The constant is kept exactly as written because
/// every digest recorded in `examples/bench_halo_partition/README.md` (and in the
/// CI gate that reproduces them) was produced with it, and the whole value of a
/// bitwise gate is that its reference numbers do not move. It remains a sound
/// mixing function for the one job asked of it — multiplication by an odd number
/// is a bijection on `u64`, so no two inputs collapse for want of period, and a
/// one-bit input change still avalanches. What matters here is "different bytes
/// ⇒ different digest, with overwhelming probability", not conformance to the
/// FNV specification; a consumer that needs a *standard* FNV hash should not use
/// this function.
const DIGEST_MULTIPLIER: u64 = 0x1000_0000_01b3;

/// FNV-1a-style digest over the little-endian IEEE-754 bytes of `values`, in the
/// order given.
///
/// Two runs agree on this value **iff** they agree bit for bit, so it is a
/// legitimate exactness gate and not a tolerance in disguise. `-0.0` and `0.0`
/// hash differently (they *are* different bit patterns), and any `NaN` payload
/// difference shows up — both are deliberate: this is a byte comparison with a
/// short name. See `DIGEST_MULTIPLIER` in the source for why the multiplier is not the
/// canonical FNV prime.
///
/// ```
/// use field_core::invariance::digest_f64;
/// assert_eq!(digest_f64(&[]), 0xcbf2_9ce4_8422_2325);
/// assert_ne!(digest_f64(&[0.0]), digest_f64(&[-0.0]));
/// ```
#[must_use]
pub fn digest_f64(values: &[f64]) -> u64 {
    let mut h: u64 = DIGEST_OFFSET_BASIS;
    for v in values {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(DIGEST_MULTIPLIER);
        }
    }
    h
}

/// What a gate prints about a gathered global field: the exactness digest plus
/// three human-readable reductions that make a digest mismatch diagnosable.
///
/// The digest is the gate. `sum`/`min`/`max` are there so that when it *does*
/// mismatch you can see whether the field drifted by round-off or by physics
/// without re-running.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalFieldSummary {
    /// [`digest_f64`] of the global field in global index order.
    pub digest: u64,
    /// Sum over every global cell, accumulated in global index order.
    pub sum: f64,
    /// Minimum over every global cell.
    pub min: f64,
    /// Maximum over every global cell.
    pub max: f64,
}

impl GlobalFieldSummary {
    /// Reduce a global field (already in global index order) to a summary.
    ///
    /// The accumulation order is the array order, so the `sum` is itself
    /// partition-independent for a partition-independent array.
    #[must_use]
    pub fn of(values: &[f64]) -> Self {
        let mut sum = 0.0;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for &v in values {
            sum += v;
            min = min.min(v);
            max = max.max(v);
        }
        Self {
            digest: digest_f64(values),
            sum,
            min,
            max,
        }
    }
}

/// Row-major global cell index: `(g[0] * global[1] + g[1]) * global[2] + g[2]`.
///
/// This is the canonical order every function in this module gathers and digests
/// in. It is *not* a mesh index: it has no ghost band and no rank, which is the
/// point — it is the one ordering every decomposition agrees on.
#[must_use]
pub fn global_index(g: [usize; 3], global: [usize; 3]) -> usize {
    (g[0] * global[1] + g[1]) * global[2] + g[2]
}

/// Gather every rank's **interior** cells onto rank 0 in [`global_index`] order.
///
/// `offset` is this rank's global cell offset and `global` the global grid
/// dimensions — obtain both from
/// [`extent_offset`](crate::uniform::extent_offset), which is the same
/// arithmetic [`UniformMesh`](crate::UniformMesh) partitions with. `value` reads
/// one cell of whatever field is being gated, by flat local cell index.
///
/// Returns `Some(global_field)` on rank 0 and `None` on every other rank. Every
/// rank must call it (it ends in a barrier).
///
/// **A field containing `NaN` cannot be gathered**: `NaN` is the sentinel for
/// "no rank wrote this cell", so a genuine `NaN` in the data is reported as a
/// hole. That is deliberate — a `NaN` in a field being gated for bitwise
/// partition invariance is a bug worth stopping on, and the alternative (a
/// parallel occupancy mask) would double the payload for a case that should not
/// occur. Infinities gather normally.
///
/// # Panics
///
/// Panics on rank 0 if `mesh.dims()` disagrees with the gathered extents, if a
/// payload length does not match its header, or if any cell has zero or
/// multiple owners — each of which would otherwise produce a confidently wrong digest.
/// A disagreement between `offset`/`global` and the mesh's own partition is
/// therefore a hard failure, not a silent mis-addressed gather.
pub fn gather_cells_to_root<M, F>(
    mesh: &M,
    offset: [usize; 3],
    global: [usize; 3],
    value: F,
    comm: &dyn CommBackend,
) -> Option<Vec<f64>>
where
    M: StructuredMesh,
    F: Fn(usize) -> f64,
{
    let extent = mesh.dims();
    let ng = mesh.n_ghost();

    let mut payload: Vec<f64> = Vec::with_capacity(HEADER + extent.iter().product::<usize>());
    for v in offset {
        #[allow(clippy::cast_precision_loss)]
        payload.push(v as f64);
    }
    for v in extent {
        #[allow(clippy::cast_precision_loss)]
        payload.push(v as f64);
    }
    for i in 0..extent[0] {
        for j in 0..extent[1] {
            for k in 0..extent[2] {
                payload.push(value(mesh.idx_raw(i + ng, j + ng, k + ng)));
            }
        }
    }

    if comm.rank() != 0 {
        comm.send_f64(0, &payload);
        comm.barrier();
        return None;
    }

    let n_global = global[0] * global[1] * global[2];
    let mut gathered = vec![f64::NAN; n_global];
    let mut claims = 0usize;
    let mut place = |buf: &[f64]| {
        assert!(buf.len() >= HEADER, "gather payload is shorter than its header");
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let off = [buf[0] as usize, buf[1] as usize, buf[2] as usize];
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ext = [buf[3] as usize, buf[4] as usize, buf[5] as usize];
        let mut p = HEADER;
        for i in 0..ext[0] {
            for j in 0..ext[1] {
                for k in 0..ext[2] {
                    let g = [off[0] + i, off[1] + j, off[2] + k];
                    assert!(
                        (0..3).all(|a| g[a] < global[a]),
                        "gather payload claims global cell {g:?} outside {global:?}"
                    );
                    gathered[global_index(g, global)] = buf[p];
                    p += 1;
                }
            }
        }
        assert_eq!(p, buf.len(), "gather payload length disagrees with its header");
        claims += p - HEADER;
    };
    place(&payload);
    for _ in 1..comm.size() {
        let buf = comm.recv_f64_any();
        place(&buf);
    }
    comm.barrier();
    assert!(
        gathered.iter().all(|v| !v.is_nan()),
        "gather left holes in the global field: the offsets do not tile it"
    );
    // With every cell covered, any extra claim proves duplicate ownership,
    // regardless of arrival order or the values written.
    assert_eq!(claims, n_global, "gather found duplicate cell ownership");
    Some(gathered)
}

/// [`gather_cells_to_root`] reduced to a [`GlobalFieldSummary`] — the gate call.
///
/// Returns `Some` on rank 0, `None` elsewhere. Every rank must call it.
///
/// A multi-rank run passes the decomposition-invariance gate when this digest
/// equals the single-rank one *exactly*. Compare the digests, not the sums.
///
/// # Panics
///
/// Propagates every panic [`gather_cells_to_root`] documents.
pub fn partition_digest<M, F>(
    mesh: &M,
    offset: [usize; 3],
    global: [usize; 3],
    value: F,
    comm: &dyn CommBackend,
) -> Option<GlobalFieldSummary>
where
    M: StructuredMesh,
    F: Fn(usize) -> f64,
{
    gather_cells_to_root(mesh, offset, global, value, comm)
        .map(|g| GlobalFieldSummary::of(&g))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::FvMesh;
    use crate::uniform::{extent_offset, UniformMesh, UniformMeshConfig};
    use grass_mpi::SingleProcessComm;

    fn cfg(n: [usize; 3], ng: usize) -> UniformMeshConfig {
        UniformMeshConfig {
            nx: n[0],
            ny: n[1],
            nz: n[2],
            ng,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [1.0, 1.0, 1.0],
            ..Default::default()
        }
    }

    #[test]
    fn digest_is_the_fnv1a_offset_basis_on_an_empty_field() {
        assert_eq!(digest_f64(&[]), 0xcbf2_9ce4_8422_2325);
    }

    #[test]
    fn digest_separates_values_a_tolerance_would_not() {
        // One ULP apart: any "agrees to 14 digits" check passes these, which is
        // exactly the weakness this digest exists to remove.
        let a = 1.0f64;
        let b = f64::from_bits(a.to_bits() + 1);
        assert!((a - b).abs() < 1e-15);
        assert_ne!(digest_f64(&[a]), digest_f64(&[b]));
        // Signed zero and NaN payloads are distinct bit patterns, so distinct.
        assert_ne!(digest_f64(&[0.0]), digest_f64(&[-0.0]));
    }

    #[test]
    fn digest_is_order_sensitive() {
        assert_ne!(digest_f64(&[1.0, 2.0]), digest_f64(&[2.0, 1.0]));
    }

    #[test]
    fn serial_gather_is_the_interior_in_global_index_order() {
        let c = cfg([4, 3, 2], 2);
        let mesh = UniformMesh::from_config(&c);
        let comm = SingleProcessComm::default();
        let global = [c.nx, c.ny, c.nz];
        let (extent, offset) = extent_offset(global, [1, 1, 1], [0, 0, 0]);
        assert_eq!(extent, mesh.dims());
        // Tag every cell with its own global index so a transposed or
        // ghost-shifted gather cannot pass.
        let ng = mesh.n_ghost();
        let mut tag = vec![-1.0f64; mesh.n_cells_total()];
        for i in 0..extent[0] {
            for j in 0..extent[1] {
                for k in 0..extent[2] {
                    #[allow(clippy::cast_precision_loss)]
                    let g = global_index([i, j, k], global) as f64;
                    tag[mesh.idx_raw(i + ng, j + ng, k + ng)] = g;
                }
            }
        }
        let got = gather_cells_to_root(&mesh, offset, global, |c| tag[c], &comm)
            .expect("rank 0 gathers");
        #[allow(clippy::cast_precision_loss)]
        let want: Vec<f64> = (0..global[0] * global[1] * global[2])
            .map(|i| i as f64)
            .collect();
        assert_eq!(got, want);
        assert_eq!(digest_f64(&got), digest_f64(&want));
    }

    #[test]
    fn summary_reductions_match_the_gathered_array() {
        let v = vec![1.0, -2.0, 3.5, 0.25];
        let s = GlobalFieldSummary::of(&v);
        assert_eq!(s.digest, digest_f64(&v));
        assert!((s.sum - 2.75).abs() < 1e-15);
        assert!((s.min + 2.0).abs() < 1e-15);
        assert!((s.max - 3.5).abs() < 1e-15);
    }

    #[test]
    #[should_panic(expected = "left holes in the global field")]
    fn a_gather_that_does_not_tile_the_domain_is_a_hard_failure() {
        // One rank claiming a 4x3x2 grid while owning only 4x3x1 cells: the
        // digest would be computed over uninitialised cells if this were allowed.
        let c = cfg([4, 3, 1], 1);
        let mesh = UniformMesh::from_config(&c);
        let comm = SingleProcessComm::default();
        let _ = gather_cells_to_root(&mesh, [0, 0, 0], [4, 3, 2], |_| 0.0, &comm);
    }
}

#[cfg(test)]
mod fleet_regression {
    use super::*;
    use crate::uniform::{UniformMesh, UniformMeshConfig};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    #[derive(Debug)]
    struct Root {
        incoming: Vec<f64>,
        received: AtomicUsize,
        barriers: AtomicUsize,
    }

    impl CommBackend for Root {
        fn processor_decomposition(&self) -> [i32; 3] {
            unreachable!()
        }
        fn processor_position(&self) -> [i32; 3] {
            unreachable!()
        }
        fn set_processor_grid(&mut self, _: [i32; 3], _: [i32; 3]) {
            unreachable!()
        }
        fn all_reduce_sum_f64(&self, _: f64) -> f64 {
            unreachable!()
        }
        fn all_reduce_min_f64(&self, _: f64) -> f64 {
            unreachable!()
        }
        fn send_f64(&self, _: i32, _: &[f64]) {
            unreachable!()
        }
        fn recv_f64(&self, _: i32) -> Vec<f64> {
            unreachable!()
        }
        fn sendrecv_f64(&self, _: i32, _: &[f64], _: i32) -> Vec<f64> {
            unreachable!()
        }
        fn sendrecv_f64_into(&self, _: i32, _: &[f64], _: i32, _: &mut [f64]) {
            unreachable!()
        }
        fn sendrecv_batch_f64_into(&self, _: &mut [grass_mpi::SendRecvOp<'_>]) {
            unreachable!()
        }

        fn rank(&self) -> i32 {
            0
        }
        fn size(&self) -> i32 {
            i32::try_from(self.incoming.len()).unwrap() + 1
        }
        fn recv_f64_any(&self) -> Vec<f64> {
            let value = self.incoming[self.received.fetch_add(1, SeqCst)];
            vec![1., 0., 0., 1., 1., 1., value]
        }
        fn barrier(&self) {
            assert_eq!(self.received.load(SeqCst), self.incoming.len());
            self.barriers.fetch_add(1, SeqCst);
        }
    }

    fn gather(incoming: &[f64]) -> std::thread::Result<Vec<f64>> {
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 1,
            ny: 1,
            nz: 1,
            ng: 1,
            bounds_lo: [0.; 3],
            bounds_hi: [1.; 3],
            ..Default::default()
        });
        let comm = Root {
            incoming: incoming.to_vec(),
            received: AtomicUsize::new(0),
            barriers: AtomicUsize::new(0),
        };
        let result = std::panic::catch_unwind(|| {
            gather_cells_to_root(&mesh, [0; 3], [2, 1, 1], |_| 7., &comm).unwrap()
        });
        assert_eq!(comm.received.load(SeqCst), incoming.len());
        assert_eq!(comm.barriers.load(SeqCst), 1);
        result
    }

    #[test]
    fn duplicate_owners_are_rejected() {
        for values in [[11., 13.], [13., 11.], [11., 11.], [f64::NAN, 11.]] {
            let result = gather(&values);
            assert!(
                result.is_err(),
                "offsets [0, 1, 1], values {values:?}: got {result:?}"
            );
        }
    }

    #[test]
    fn disjoint_owners_and_missing_values() {
        for value in [11., f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(gather(&[value]).unwrap(), [7., value]);
        }
        assert!(gather(&[]).is_err());
        assert!(gather(&[f64::NAN]).is_err());
    }
}
