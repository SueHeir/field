//! Matrix-free negative-Laplacian operators on FIELD's [`LinearOperator`] seam.
//!
//! The concrete operator lives in this example, not in `field_core`, because a
//! Laplacian is an equation-level choice. The substrate provides the mesh-shaped
//! vector, halo-compatible storage, and `apply` interface; a consumer supplies the
//! stencil and any solver it wants above this seam.
//!
//! Two operators are exported, and they agree where their domains overlap:
//!
//! - [`NegativeLaplacian`] — the original worked example: the uniform-spacing
//!   7-point stencil `(2u_C - u_- - u_+)/h²` summed over the three axes, reading
//!   whatever is in the ghost cells. This is what `main.rs` prints and what the
//!   hand-computed case in `examples/VALIDATION.md` gates.
//! - [`FvNegativeLaplacian`] — the finite-volume form of the same operator:
//!   `(1/V_C) Σ_faces A_f (u_C - u_N)/d_CN`. It is correct on a **stretched**
//!   axis (where the two-point difference above is not), it knows about physical
//!   Dirichlet boundaries, and it exposes its [`diagonal`](FvNegativeLaplacian::diagonal)
//!   so a relaxation scheme can be written against it. On a uniform mesh with
//!   [`Boundary::GhostGiven`] it reduces to [`NegativeLaplacian`] bitwise — there
//!   is a test for exactly that.
//!
//! `examples/bench_multigrid_vcycle` uses [`FvNegativeLaplacian`] as the operator
//! of a geometric-multigrid V-cycle on `field_core`'s `MeshHierarchy`.

use field_core::{CellVector, FvMesh, LinearOperator, StructuredMesh, UniformMesh, Vector};

/// The original worked example: a uniform-spacing 7-point negative Laplacian that
/// reads the ghost band as given (no boundary condition of its own).
pub struct NegativeLaplacian<'m> {
    /// The mesh the stencil walks.
    pub mesh: &'m UniformMesh,
}

impl LinearOperator for NegativeLaplacian<'_> {
    type Vector = CellVector;

    fn apply(&self, x: &CellVector, y: &mut CellVector) {
        let mesh = self.mesh;
        let ng = mesh.n_ghost();
        let dims = mesh.dims();
        y.fill(0.0);

        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let ir = i + ng;
                    let jr = j + ng;
                    let kr = k + ng;
                    let c = mesh.idx_raw(ir, jr, kr);
                    let uc = x.get(c);

                    let hx = mesh.spacing(0, i);
                    let hy = mesh.spacing(1, j);
                    let hz = mesh.spacing(2, k);
                    let value = (2.0 * uc
                        - x.get(mesh.idx_raw(ir - 1, jr, kr))
                        - x.get(mesh.idx_raw(ir + 1, jr, kr)))
                        / (hx * hx)
                        + (2.0 * uc
                            - x.get(mesh.idx_raw(ir, jr - 1, kr))
                            - x.get(mesh.idx_raw(ir, jr + 1, kr)))
                            / (hy * hy)
                        + (2.0 * uc
                            - x.get(mesh.idx_raw(ir, jr, kr - 1))
                            - x.get(mesh.idx_raw(ir, jr, kr + 1)))
                            / (hz * hz);
                    y.set(c, value);
                }
            }
        }
    }
}

/// The two per-axis geometric arrays a finite-volume stencil needs, precomputed
/// so that every number in them is **bitwise independent of the decomposition**.
///
/// That is a hard requirement, not a nicety: the whole point of
/// `examples/bench_multigrid_vcycle`'s rank gate is that the same cycle at 1, 2
/// and 4 ranks produces the same iterate *to round-off*, and a geometric
/// coefficient that differs in its last bit between partitions breaks that gate
/// without any physics being wrong. Two routes were tried and rejected:
///
/// - **Recovering widths from cell volumes.** A Cartesian cell volume is
///   separable, so `h_y(r) = h_y(ref) · V(ref,r,ref)/V(ref,ref,ref)` is exact in
///   real arithmetic. In floating point it is `(a·b)/a`, which does not round back
///   to `b`, and because `ref` is the rank-local corner the error *differs per
///   rank*. Measured: splitting a stretched y axis over 4 ranks moved the first
///   V-cycle iterate by ~1e-15 relative, enough to change a bitwise digest.
/// - **Differencing x centroids.** The x centroid is `origin + (offset + i + ½)·dx`,
///   so `c(i+1) − c(i)` is a subtraction of two *offset-dependent* products and is
///   also rank-dependent in the last bit.
///
/// What is used instead:
///
/// - **Widths** come from [`StructuredMesh::spacing`] at *interior* indices only,
///   which is all a stencil needs — the `A_f/V_C = 1/h_a` factor is always the
///   **owned** cell's own width, never a ghost's.
/// - **Face distances** on x are the uniform `dx` exactly. On y and z they are
///   differences of [`FvMesh::cell_centroid`], whose arrays `UniformMesh` slices
///   straight out of the *global* edge array (including the ghost band, since
///   `origin/main` 629ab09) and which are therefore bitwise equal to the owner's.
pub struct AxisMetrics {
    /// `width[axis][i]`: the interior cell width at interior index `i`.
    width: [Vec<f64>; 3],
    /// `gap[axis][r]`: centroid-to-centroid distance from raw index `r` to `r+1`.
    gap: [Vec<f64>; 3],
}

impl AxisMetrics {
    /// Precompute both arrays for `mesh`.
    pub fn from_mesh(mesh: &UniformMesh) -> Self {
        let ng = mesh.n_ghost();
        let total = mesh.total_dims();
        let dims = mesh.dims();
        let dx = mesh.spacing(0, 0);
        let mut width: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut gap: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for axis in 0..3 {
            width[axis] = (0..dims[axis]).map(|i| mesh.spacing(axis, i)).collect();
            gap[axis] = (0..total[axis].saturating_sub(1))
                .map(|r| {
                    if axis == 0 {
                        // x is uniform by construction, and `dx` is the same f64 on
                        // every rank. Differencing centroids here would not be.
                        dx
                    } else {
                        let mut a = [ng, ng, ng];
                        let mut b = [ng, ng, ng];
                        a[axis] = r;
                        b[axis] = r + 1;
                        let ca = mesh.cell_centroid(mesh.idx_raw(a[0], a[1], a[2]));
                        let cb = mesh.cell_centroid(mesh.idx_raw(b[0], b[1], b[2]));
                        cb[axis] - ca[axis]
                    }
                })
                .collect();
        }
        Self { width, gap }
    }

    /// Interior cell width on `axis` at interior index `i`.
    #[inline]
    pub fn width(&self, axis: usize, i: usize) -> f64 {
        self.width[axis][i]
    }

    /// Centroid-to-centroid distance from raw index `r` to raw index `r + 1`.
    #[inline]
    pub fn gap(&self, axis: usize, r: usize) -> f64 {
        self.gap[axis][r]
    }
}

/// What the operator does at a **physical** domain boundary (as opposed to a rank
/// boundary, where the ghost cell is the neighbour rank's owned value and is read
/// as given in both variants).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Read the ghost value as given, with no boundary condition applied. This is
    /// what [`NegativeLaplacian`] does, and what the hand-computed worked example
    /// needs.
    GhostGiven,
    /// Homogeneous Dirichlet `u = 0` on every physical face: the boundary face's
    /// flux is `A_f·(u_C − 0)/(h_C/2)` and the ghost value is never read. This is
    /// Briggs–Henson–McCormick's model problem (4.8) boundary condition.
    HomogeneousDirichlet,
}

/// The finite-volume negative Laplacian,
/// `(A u)_C = (1/V_C) Σ_faces A_f (u_C − u_N) / d_CN`, in **divided** (pointwise,
/// `1/h²`-scaled) form so that `A u = f` discretises `−∇²u = f` with `f` the
/// pointwise source — the same normalisation [`NegativeLaplacian`] uses and the
/// same one Briggs–Henson–McCormick's model problems use.
///
/// For a structured Cartesian cell, `A_f / V_C = 1 / h_a(C)` on axis `a`, so the
/// stencil reduces to
///
/// ```text
/// (A u)_C = Σ_a  [ (u_C − u_{a−}) / d_{a−} + (u_C − u_{a+}) / d_{a+} ] / h_a(C)
/// ```
///
/// with `d = (h_C + h_N)/2` across an interior or ghost face and `d = h_C/2`
/// across a physical Dirichlet face. On a uniform axis `d = h` and this is
/// `(2u_C − u_− − u_+)/h²`; on a stretched axis it is not, and the stretched form
/// is the one that is second order.
///
/// An axis whose **global** cell count is 1 is inactive: it contributes nothing,
/// so a `nz = 1` config is a genuinely two-dimensional problem rather than a
/// three-dimensional one with a spurious z coupling.
pub struct FvNegativeLaplacian<'m> {
    mesh: &'m UniformMesh,
    sp: AxisMetrics,
    /// Global interior cell counts (all ranks).
    global: [usize; 3],
    /// This rank's local cell offset into the global grid.
    offset: [usize; 3],
    bc: Boundary,
    ng: usize,
}

impl<'m> FvNegativeLaplacian<'m> {
    /// Build the operator for `mesh`, which is this rank's partition of a global
    /// grid of `global` cells starting at cell `offset`.
    ///
    /// `global` and `offset` are what make the physical-boundary test a *global*
    /// property: a cell is on the low physical face of axis `a` exactly when
    /// `offset[a] + i == 0`, and on the high one when it is `global[a] - 1`.
    /// Everything else is either interior or a rank ghost, and is read as given —
    /// which is why the operator is identical under any decomposition once the
    /// halo has been exchanged.
    pub fn new(
        mesh: &'m UniformMesh,
        global: [usize; 3],
        offset: [usize; 3],
        bc: Boundary,
    ) -> Self {
        Self {
            sp: AxisMetrics::from_mesh(mesh),
            ng: mesh.n_ghost(),
            mesh,
            global,
            offset,
            bc,
        }
    }

    /// The mesh this operator is bound to.
    pub fn mesh(&self) -> &'m UniformMesh {
        self.mesh
    }

    /// Which axes contribute (global cell count > 1).
    pub fn active_axis(&self, axis: usize) -> bool {
        self.global[axis] > 1
    }

    /// The diagonal entry `A_CC` for the interior cell at interior index
    /// `(i,j,k)` — what a relaxation scheme divides by.
    pub fn diagonal(&self, i: usize, j: usize, k: usize) -> f64 {
        let raw = [i + self.ng, j + self.ng, k + self.ng];
        let loc = [i, j, k];
        let mut d = 0.0;
        for axis in 0..3 {
            if !self.active_axis(axis) {
                continue;
            }
            let hc = self.sp.width(axis, loc[axis]);
            for hi in [false, true] {
                d += 1.0 / (self.face_distance(axis, raw, loc, hi) * hc);
            }
        }
        d
    }

    /// Centroid-to-centroid distance across the face of cell `raw` on `axis`
    /// (`hi` = the high-side face), or centroid-to-face distance when that face is
    /// a physical Dirichlet boundary.
    #[inline]
    fn face_distance(&self, axis: usize, raw: [usize; 3], loc: [usize; 3], hi: bool) -> f64 {
        if self.bc == Boundary::HomogeneousDirichlet && self.is_physical(axis, loc, hi) {
            // Centroid to the boundary face: half the owned cell's own width.
            return 0.5 * self.sp.width(axis, loc[axis]);
        }
        if hi {
            self.sp.gap(axis, raw[axis])
        } else {
            self.sp.gap(axis, raw[axis] - 1)
        }
    }

    /// Is the `hi`/lo face of the interior cell at local index `loc` a *physical*
    /// domain boundary (as opposed to interior or a rank seam)?
    #[inline]
    fn is_physical(&self, axis: usize, loc: [usize; 3], hi: bool) -> bool {
        let g = self.offset[axis] + loc[axis];
        if hi {
            g + 1 == self.global[axis]
        } else {
            g == 0
        }
    }

    /// `y ← A x` on flat, ghost-inclusive slices. Ghost cells of `y` are left
    /// untouched; `x`'s ghosts must already hold the neighbour ranks' values
    /// (`halo_exchange_forward`) for a cross-rank stencil to be correct.
    pub fn apply_slice(&self, x: &[f64], y: &mut [f64]) {
        let dims = self.mesh.dims();
        let ng = self.ng;
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let raw = [i + ng, j + ng, k + ng];
                    let loc = [i, j, k];
                    let c = self.mesh.idx_raw(raw[0], raw[1], raw[2]);
                    y[c] = self.row(x, raw, loc, x[c]);
                }
            }
        }
    }

    /// One row of `A·x`, shared by [`apply_slice`](Self::apply_slice) and the
    /// smoothers so there is exactly one stencil in this file.
    #[inline]
    pub fn row(&self, x: &[f64], raw: [usize; 3], loc: [usize; 3], uc: f64) -> f64 {
        let mut acc = 0.0;
        for axis in 0..3 {
            if !self.active_axis(axis) {
                continue;
            }
            let hc = self.sp.width(axis, loc[axis]);
            for hi in [false, true] {
                let d = self.face_distance(axis, raw, loc, hi);
                let un = if self.bc == Boundary::HomogeneousDirichlet
                    && self.is_physical(axis, loc, hi)
                {
                    0.0
                } else {
                    let mut nraw = raw;
                    nraw[axis] = if hi { raw[axis] + 1 } else { raw[axis] - 1 };
                    x[self.mesh.idx_raw(nraw[0], nraw[1], nraw[2])]
                };
                acc += (uc - un) / (d * hc);
            }
        }
        acc
    }
}

impl LinearOperator for FvNegativeLaplacian<'_> {
    type Vector = CellVector;

    fn apply(&self, x: &CellVector, y: &mut CellVector) {
        y.fill(0.0);
        self.apply_slice(x.as_slice(), y.as_mut_slice());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use field_core::{UniformMeshConfig, Vector};

    /// The worked example's own case: `u(raw_i) = raw_i³` on a 3x1x1 mesh, where
    /// the negative x second difference is exactly `[-6, -12, -18]`.
    fn cubic_case() -> (UniformMesh, CellVector) {
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 3,
            ny: 1,
            nz: 1,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [3.0, 1.0, 1.0],
            x_edges: None,
            y_edges: None,
            z_edges: None,
        });
        let mut u = CellVector::from_mesh(&mesh);
        let total = mesh.total_dims();
        for ir in 0..total[0] {
            for jr in 0..total[1] {
                for kr in 0..total[2] {
                    u.set(mesh.idx_raw(ir, jr, kr), (ir as f64).powi(3));
                }
            }
        }
        (mesh, u)
    }

    #[test]
    fn the_fv_form_reproduces_the_hand_computed_uniform_case_bitwise() {
        // The tie between the two operators: on a uniform mesh, with the ghost band
        // read as given, the finite-volume form and the two-point difference are
        // not merely close -- they are the same arithmetic, so the agreement is
        // bitwise. ny = nz = 1 makes y and z inactive, which is exactly what the
        // hand-computed case assumes (its y/z differences vanish).
        let (mesh, u) = cubic_case();
        let mut y_fv = CellVector::zeros_like(&u);
        FvNegativeLaplacian::new(&mesh, [3, 1, 1], [0, 0, 0], Boundary::GhostGiven)
            .apply(&u, &mut y_fv);
        let want = [-6.0, -12.0, -18.0];
        for (i, w) in want.iter().enumerate() {
            let got = y_fv.get(mesh.idx(i, 0, 0));
            assert_eq!(got, *w, "cell {i}: FV form gave {got}, want {w}");
        }
    }

    #[test]
    fn homogeneous_dirichlet_is_the_half_cell_boundary_flux() {
        // Two cells on [0,1] (h = 0.5), Dirichlet on both physical x faces, y and z
        // inactive. Row 0 has one physical face (d = h/2 = 0.25) and one interior
        // face (d = h = 0.5), so with A_f/V_C = 1/h:
        //     (A u)_0 = (u_0 - 0)/(0.25 * 0.5) + (u_0 - u_1)/(0.5 * 0.5)
        //             = 8 (u_0 - 0) + 4 (u_0 - u_1).
        // With u = [1, 1] that is 8; the diagonal is 8 + 4 = 12.
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 2,
            ny: 1,
            nz: 1,
            ng: 1,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0, 1.0, 1.0],
            x_edges: None,
            y_edges: None,
            z_edges: None,
        });
        let mut u = CellVector::from_mesh(&mesh);
        u.fill(1.0);
        let mut y = CellVector::zeros_like(&u);
        let op =
            FvNegativeLaplacian::new(&mesh, [2, 1, 1], [0, 0, 0], Boundary::HomogeneousDirichlet);
        op.apply(&u, &mut y);
        for i in 0..2 {
            let got = y.get(mesh.idx(i, 0, 0));
            assert!((got - 8.0).abs() < 1e-14, "cell {i}: got {got}, want 8.0");
            let d = op.diagonal(i, 0, 0);
            assert!(
                (d - 12.0).abs() < 1e-14,
                "cell {i}: diagonal {d}, want 12.0"
            );
        }
    }

    #[test]
    fn axis_metrics_gaps_are_the_half_sum_of_neighbouring_widths() {
        // The centroid difference must be (h_r + h_{r+1})/2 on a stretched axis --
        // that is what makes it the right face distance. Checked on the interior,
        // where both widths are askable.
        let cfg = UniformMeshConfig {
            nx: 4,
            ny: 8,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0, 1.0, 1.0],
            x_edges: None,
            y_edges: Some(UniformMeshConfig::geometric_edges(8, 0.0, 1.0, 1.3)),
            z_edges: None,
        };
        let mesh = UniformMesh::from_config(&cfg);
        let m = AxisMetrics::from_mesh(&mesh);
        let ng = mesh.n_ghost();
        let mut worst = 0.0f64;
        for j in 0..mesh.dims()[1] - 1 {
            let want = 0.5 * (mesh.spacing(1, j) + mesh.spacing(1, j + 1));
            worst = worst.max((m.gap(1, j + ng) - want).abs());
        }
        assert!(worst < 1e-15, "y gap off the half-sum by {worst:e}");
        // The stretch really is there, so the check above is not vacuous.
        let ratio = mesh.spacing(1, 7) / mesh.spacing(1, 0);
        assert!(ratio > 5.0, "stretch ratio only {ratio}");
        // x stays exactly the uniform spacing on every raw index, ghosts included.
        for r in 0..mesh.total_dims()[0] - 1 {
            assert_eq!(m.gap(0, r), mesh.spacing(0, 0));
        }
    }

    #[test]
    fn the_stretched_operator_is_consistent_where_the_two_point_form_is_not() {
        // The reason the FV form exists. On a geometrically stretched axis the
        // two-point difference (2u - u_- - u_+)/h^2 divides by the *local* h twice,
        // which is not the distance to either neighbour's centroid, so it is not
        // even consistent: its truncation error grows under refinement. The FV form
        // divides each face flux by the actual centroid distance and converges.
        //
        // The mesh family is refined at a FIXED total stretch (h_max/h_min = 4), so
        // the per-cell ratio shrinks as n grows -- otherwise the family is not a
        // refinement of one geometry at all and the measured order is meaningless.
        // The number this asserts is consistency (order > 0.9), not second order:
        // the cell-centred FV Laplacian's pointwise truncation error on a smoothly
        // varying grid is first order even though the solution error is second
        // (`examples/bench_mesh_operators` is the MMS order study).
        use std::f64::consts::PI;
        let run = |n: usize| -> (f64, f64) {
            let cfg = UniformMeshConfig {
                nx: n,
                ny: n,
                nz: 1,
                ng: 1,
                bounds_lo: [0.0; 3],
                bounds_hi: [1.0, 1.0, 1.0],
                x_edges: None,
                y_edges: Some(UniformMeshConfig::geometric_edges(
                    n,
                    0.0,
                    1.0,
                    4.0f64.powf(1.0 / (n as f64)),
                )),
                z_edges: None,
            };
            let mesh = UniformMesh::from_config(&cfg);
            let u_exact = |p: [f64; 3]| (PI * p[0]).sin() * (PI * p[1]).sin();
            let mut u = CellVector::from_mesh(&mesh);
            let total = mesh.total_dims();
            for ir in 0..total[0] {
                for jr in 0..total[1] {
                    for kr in 0..total[2] {
                        let c = mesh.idx_raw(ir, jr, kr);
                        u.set(c, u_exact(mesh.cell_centroid(c)));
                    }
                }
            }
            let op = FvNegativeLaplacian::new(&mesh, [n, n, 1], [0, 0, 0], Boundary::GhostGiven);
            let mut y = CellVector::zeros_like(&u);
            op.apply(&u, &mut y);
            let old = NegativeLaplacian { mesh: &mesh };
            let mut y_old = CellVector::zeros_like(&u);
            old.apply(&u, &mut y_old);
            let (mut e_fv, mut e_old) = (0.0f64, 0.0f64);
            for i in 1..n - 1 {
                for j in 1..n - 1 {
                    let c = mesh.idx(i, j, 0);
                    let p = mesh.cell_centroid(c);
                    let exact = 2.0 * PI * PI * u_exact(p);
                    e_fv = e_fv.max((y.get(c) - exact).abs());
                    e_old = e_old.max((y_old.get(c) - exact).abs());
                }
            }
            (e_fv, e_old)
        };
        let (fv_c, old_c) = run(32);
        let (fv_f, old_f) = run(64);
        let order_fv = (fv_c / fv_f).log2();
        let order_old = (old_c / old_f).log2();
        println!(
            "FVLAP fv_coarse={fv_c:e} fv_fine={fv_f:e} order_fv={order_fv:.3} \
             old_coarse={old_c:e} old_fine={old_f:e} order_old={order_old:.3}"
        );
        assert!(
            fv_f < fv_c && order_fv > 0.9,
            "FV form should be consistent on a stretched axis: coarse {fv_c:e}, \
             fine {fv_f:e}, order {order_fv:.3}"
        );
        assert!(
            old_f > old_c,
            "the uniform two-point form should NOT converge here (coarse {old_c:e}, \
             fine {old_f:e}); if it now does, this test has lost its point"
        );
    }
}
