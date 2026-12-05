//! The two discrete operators every cell-centred finite-volume scheme on FIELD
//! is built from — a **face divergence** and a **two-point-flux Laplacian** —
//! written against [`FvMesh::for_each_face`] and nothing else.
//!
//! # Why this is substrate and not physics
//!
//! Both operators here are pure *mesh* arithmetic. They are the
//! scatter-accumulate-and-divide-by-volume half of a finite-volume method:
//!
//! ```text
//! D_c = (1/V_c) Σ_f s_f q_f                     face divergence
//! L_c = (1/V_c) Σ_f s_f A_f (u_o − u_c) / d_f   two-point-flux Laplacian
//! ```
//!
//! with `s_f = +1` when cell `c` owns face `f` and `−1` when `c` is the face's
//! `other`. Neither knows what `q_f` *is* — a Riemann flux, a mass flux, a
//! radiative flux, a Fourier heat flux — and neither reads an equation of state,
//! a limiter or a boundary condition. The caller supplies the face flux as a
//! closure, or the cell field as a slice, and takes delivery of a per-cell
//! array. This is the same seam [`crate::operator`] draws for Krylov algebra
//! (`Vector` + `LinearOperator`): the substrate owns the mesh contraction, a
//! tier above owns the physics. (Note the two module names: `operator` is the
//! *abstract* matrix-free algebra a solver iterates on; `operators` — this
//! module — is the *concrete* mesh contraction a residual is assembled from.)
//!
//! # Who needs it
//!
//! - **`dev_field_efvm`**, the compressible CFD tier: [`face_divergence`] *is*
//!   its flux loop, with a numerical flux function in place of the closure.
//!   This is the first consumer.
//! - **`dev_field_mr`**, the conduction / material-response tier: the named
//!   second consumer. A transient conduction solve is
//!   `ρc ∂T/∂t = ∇·(κ∇T)`, which on a cell-centred mesh is exactly
//!   [`two_point_laplacian`] (constant `κ`) or [`face_divergence`] fed a
//!   two-point Fourier flux (variable `κ`) — the same arithmetic, and the same
//!   2:1-interface caveat documented below, with the thermal conductivity rather
//!   than a Riemann solver supplying `q_f`.
//! - **`dev_field_fem`** (third): assembles its own element stencils, but needs
//!   the FV divergence to post-process a flux field and to cross-check an
//!   element residual against a control-volume one.
//! - `examples/matrixfree_laplacian` and `examples/bench_conduction_transient`
//!   each hand-roll a copy of [`two_point_laplacian`] today.
//!
//! # Order of accuracy, and where it is lost
//!
//! Each operator's doc comment carries the stencil expansion that fixes its
//! expected order, and `examples/bench_mesh_operators` measures that order by
//! manufactured solution on three mesh families. **Read that bench's
//! `RESULTS.md` before trusting either operator on an adaptive mesh.** Measured
//! there, on a `field_amr::ForestMesh` with 2:1 refinement:
//!
//! | arm | observed order, `L∞` |
//! |---|---|
//! | both operators, away from a refinement jump | `+1.97` … `+1.98` |
//! | [`face_divergence`] at a 2:1 jump | **`+0.88`** — consistent, one order down |
//! | [`two_point_laplacian`] at a 2:1 jump | **`−0.94`** — *diverges* |
//!
//! Neither number is a defect in this module, and both are properties of the
//! mesh these operators are handed:
//!
//! - The divergence arm is first order because a `2×2` composite midpoint rule
//!   on a coarse cell's refined side, against a single midpoint on its opposite
//!   side, breaks the opposite-face error cancellation the box midpoint rule
//!   relies on. The split confirms it: `+0.88` on the coarse side of the jump,
//!   `+2.02` on the fine side. (Before `field_amr`'s coarse/fine face-centroid
//!   fix the same arm read `−0.01` — an `O(1)` error that refinement never
//!   removed. That is history now, but it is the reason the bench exists.)
//! - The Laplacian arm diverges because the two cell centroids across a 2:1 face
//!   are not collinear with the face normal, so an `h`-independent transverse
//!   gradient leaks into the face gradient and the `1/h` out front turns it into
//!   `O(h⁻¹)`. [`crate::verify::non_orthogonality`] measures exactly that ratio:
//!   `√2/3` at every 2:1 face, `0` elsewhere.
//!
//! A solver that needs second order across a refinement jump must add a
//! correction — a composite quadrature for the divergence, a non-orthogonal
//! gradient for the Laplacian. This module deliberately adds neither, because
//! each is a scheme choice and would silently change every existing consumer's
//! answer.

// Explicit `0..n_cells` index loops read as the cell sweep they are, and index
// the accumulator alongside a mesh accessor, which `enumerate` cannot express
// without a zip chain over a trait-object method.
#![allow(clippy::needless_range_loop)]

use crate::mesh::{Face, FvMesh, Vec3};

// ---------------------------------------------------------------------------
// 3-vector arithmetic, written out so the floating-point expression is fixed
// ---------------------------------------------------------------------------
//
// These are deliberately `pub(crate)` rather than public: a general `Vec3`
// algebra is a separate decision from these operators, and exporting three
// one-line helpers from the substrate invites a fourth, differently-rounded
// copy elsewhere. `crate::verify` uses the same three.

/// `a · b`.
#[inline]
pub(crate) fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Euclidean length of a 3-vector.
#[inline]
pub(crate) fn norm3(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

/// `a - b`, componentwise.
#[inline]
pub(crate) fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

// ---------------------------------------------------------------------------
// The face divergence
// ---------------------------------------------------------------------------

/// **The face divergence**: `D_c = (1/V_c) Σ_f s_f q_f`, accumulated over one
/// [`FvMesh::for_each_face`] pass.
///
/// `face_flux` is called **exactly once per face**, in the mesh's own emission
/// order, and must return the face's *extensive* flux `q_f` — already contracted
/// with the area-weighted normal, signed `owner → other`, so that
/// `q_f = F(x_f) · A_f n̂_f`. Everything in [`Face`] is available to it: the
/// stored centroid to sample at, the area normal to contract with, `patch` to
/// branch on a physical boundary, and `owner`/`other` to read cell state. For a
/// system of equations, call this once per conserved variable (or inline the
/// same accumulation over a component loop).
///
/// Returns one entry for **every** cell index, `0..n_cells_total()`, in the
/// mesh's full ghost-inclusive layout. A ghost cell's entry is **meaningless** —
/// it has only the faces it shares with owned cells, so its sum is not a closed
/// surface — and callers must filter with [`FvMesh::is_local_cell`]. Cells with
/// zero volume are left at their raw accumulated sum rather than dividing by
/// zero.
///
/// # Order of accuracy
///
/// For a box cell the sum is the midpoint rule applied once per side of
/// `∮ F·n dA`, and by the divergence theorem the exact value of that integral is
/// `V_c · avg_c(∇·F)`. The midpoint rule on a side of extent `(h_1, h_2)` errs by
/// `(A/24)(h_1² ∂_1² + h_2² ∂_2²)(F·n) + O(h⁴)`, so `D_c` equals the exact cell
/// average of `∇·F` to `O(h²)`; the cell average differs from the point value at
/// the centroid by `(1/24) Σ_d h_d² ∂_d²(∇·F) + O(h⁴)`, also `O(h²)`. Both terms
/// are `O(h_local²)` on *any* box mesh, graded or not, so the order is **2** on a
/// uniform and on a smoothly stretched mesh — measured `+1.98` and `+1.98`
/// (`L∞`) in `examples/bench_mesh_operators`.
///
/// Two things can take order off it, and only two. The first is a face whose
/// quadrature point is not the face's area-weighted centre — the operator trusts
/// [`Face::centroid`] completely, so a mesh that places it wrongly makes this
/// operator inconsistent, which is what a `field_amr::ForestMesh` 2:1 interface
/// did (measured `L∞` order `−0.01`) until that centroid was fixed. The second
/// survives the fix: a *single* midpoint on one side of a coarse cell against a
/// `2×2` composite midpoint on its refined side breaks the opposite-face error
/// cancellation, leaving first order on the coarse side of a jump (measured
/// `+0.88` there against `+2.02` on the fine side, `+1.97` on flat cells).
/// Closing that needs a composite quadrature in the caller's flux, not a change
/// here.
///
/// # Example
///
/// `F = [x², y², z²]`, whose divergence `2(x+y+z)` this operator reproduces
/// **exactly** on a box mesh (the integrand is constant on each side, so the
/// midpoint rule is exact, and the cell average of a linear function is its
/// centroid value):
///
/// ```
/// use field_core::operators::face_divergence;
/// use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
///
/// let mesh = UniformMesh::from_config(&UniformMeshConfig {
///     nx: 4, ny: 4, nz: 4, ng: 1,
///     bounds_lo: [0.0; 3], bounds_hi: [1.0; 3],
///     ..Default::default()
/// });
///
/// let d = face_divergence(&mesh, |f| {
///     let x = f.centroid;
///     let fv = [x[0] * x[0], x[1] * x[1], x[2] * x[2]];
///     fv[0] * f.area_normal[0] + fv[1] * f.area_normal[1] + fv[2] * f.area_normal[2]
/// });
///
/// for c in 0..mesh.n_cells_total() {
///     if !mesh.is_local_cell(c) {
///         continue;
///     }
///     let x = mesh.cell_centroid(c);
///     assert!((d[c] - 2.0 * (x[0] + x[1] + x[2])).abs() < 1e-12);
/// }
/// ```
pub fn face_divergence<F>(mesh: &dyn FvMesh, mut face_flux: F) -> Vec<f64>
where
    F: FnMut(&Face) -> f64,
{
    let n = mesh.n_cells_total();
    let mut acc = vec![0.0f64; n];
    mesh.for_each_face(&mut |f| {
        let q = face_flux(f);
        acc[f.owner] += q;
        acc[f.other] -= q;
    });
    for c in 0..n {
        let v = mesh.cell_volume(c);
        if v > 0.0 {
            acc[c] /= v;
        }
    }
    acc
}

/// Two face divergences from **one** face pass, so that a null test between two
/// flux variants is bit-exact *by construction* rather than by luck.
///
/// `face_flux` returns `(q_a, q_b)` for each face and the two values are scattered
/// into two independent accumulators in the same pass. When a face is one at which
/// the two variants are the same thing, the closure computes the flux **once** and
/// returns the identical `f64` twice; both accumulators then receive bit-identical
/// terms in bit-identical order, and `a[c] == b[c]` exactly for every cell fed only
/// by such faces — whatever the compiler does.
///
/// That last clause is the reason this function exists. Calling [`face_divergence`]
/// twice with two closures is mathematically the same thing, and
/// `examples/bench_mesh_operators` did exactly that on its first production run —
/// and measured a difference of `≈1e-14` on the rungs where the cell width is not a
/// power of two, and `0` on the rungs where it is. Two calls of one generic function
/// are two specialisations the compiler may schedule differently (FMA contraction
/// inside the flux contraction is enough), so "the two variants agree where they
/// should" was a claim about codegen. Through this entry point it is a claim about
/// the arithmetic.
///
/// Who needs it: any A/B comparison of two flux functions on one mesh where the
/// difference must be attributable to the one face class that differs — a
/// first-order against a second-order reconstruction, a corrected against an
/// uncorrected coarse/fine stencil, an entropy fix switched on and off. Returns
/// `(D_a, D_b)` with the same layout and the same ghost caveat as
/// [`face_divergence`].
pub fn face_divergence_pair<F>(mesh: &dyn FvMesh, mut face_flux: F) -> (Vec<f64>, Vec<f64>)
where
    F: FnMut(&Face) -> (f64, f64),
{
    let n = mesh.n_cells_total();
    let mut a = vec![0.0f64; n];
    let mut b = vec![0.0f64; n];
    mesh.for_each_face(&mut |f| {
        let (qa, qb) = face_flux(f);
        a[f.owner] += qa;
        a[f.other] -= qa;
        b[f.owner] += qb;
        b[f.other] -= qb;
    });
    for i in 0..n {
        let v = mesh.cell_volume(i);
        if v > 0.0 {
            a[i] /= v;
            b[i] /= v;
        }
    }
    (a, b)
}

// ---------------------------------------------------------------------------
// The two-point-flux Laplacian
// ---------------------------------------------------------------------------

/// **The two-point-flux Laplacian**: `L_c = (1/V_c) Σ_f s_f A_f (u_o − u_c) / d_f`,
/// with `d_f = n̂_f · (x_o − x_c)` the *normal* distance between the two cell
/// centroids.
///
/// `u` is one value per cell in the mesh's full ghost-inclusive layout
/// (`n_cells_total()` entries) and must already be filled everywhere the face loop
/// reads: halo cells by [`crate::halo`], physical-boundary ghosts by whatever
/// boundary rule the caller applies. **This operator applies no boundary
/// condition** — a Dirichlet or Neumann wall is imposed by what the caller writes
/// into the ghost entry, which is the one seam that keeps the operator
/// equation-agnostic.
///
/// This is the standard cell-centred diffusive flux: the viscous term of a
/// Navier–Stokes residual, the `∇·(κ∇T)` of a conduction solve at constant `κ`,
/// and the `A` of a pressure-Poisson or implicit-diffusion Krylov solve (wrap it
/// in a [`crate::LinearOperator`]). For a **variable** coefficient, use
/// [`face_divergence`] with a two-point Fourier flux
/// `q_f = −κ_f A_f (u_o − u_c)/d_f` instead; the geometry is identical and the
/// face-interpolated `κ_f` is a physics choice that does not belong here.
///
/// Note what it does **not** read: [`Face::centroid`] never appears. The operator
/// is therefore *structurally immune* to a mis-placed face centroid, and a
/// failure of this operator cannot be explained by one. What it does read is the
/// vector between the two cell centroids.
///
/// Returns one entry per cell index, with the same ghost caveat as
/// [`face_divergence`]. Panics if `u.len() < mesh.n_cells_total()`.
///
/// # Order of accuracy
///
/// On a box mesh whose two cells across a face share their transverse centroid
/// coordinates, the operator separates exactly into three one-dimensional
/// operators. Expanding about the face point with `a = h_o/2`, `b = h_c/2`,
/// `d = a + b`:
///
/// ```text
/// (u(x_f + a) − u(x_f − b)) / d = u'(x_f) + ((a − b)/2) u''(x_f) + O(h²)
/// ```
///
/// so the face gradient is second order **iff** `h_o − h_c = O(h²)`. On a uniform
/// mesh that difference is exactly zero. On a mesh generated by a fixed smooth
/// stretching map `x = φ(ξ)` with `ξ` uniform, `h_j = φ'(ξ_j)Δξ` gives
/// `h_{j+1} − h_j = φ''Δξ² + O(Δξ³) = O(h²)`, and the two neighbouring
/// first-order face errors then differ by `O(Δξ³)`, which the outer `1/h_c` turns
/// back into `O(h²)`. So the order is **2** on both — but only because the graded
/// mesh is refined by *keeping the map and raising N*. Refining at a fixed
/// per-cell ratio `q` instead gives `h_{j+1} − h_j = (q−1)h_j` and a residual
/// `((q−1)²/4q)·u''`, which is `O(1)`: that sequence tends to order **0** and
/// measures the mesh sequence rather than the operator. The approach to 0 is
/// slow for a mild `q` — the coefficient is `≈8e-4` at `q = 1.12` — so in
/// practice such a sequence reads *some* low order rather than exactly zero:
/// `fixed_per_cell_ratio_is_not_a_second_order_sequence` in
/// `tests/operators_closed_form.rs` measures `+1.016` at `n = 8 → 16`, and gates
/// the statement that matters, which is that it is not **2**.
///
/// Two consequences worth stating, both measured in
/// `examples/bench_mesh_operators`:
///
/// - **A stretched mesh's outermost cell layer is first order** if the ghost layer
///   does not continue the stretching map. [`crate::UniformMesh`] repeats the
///   outermost interior width outward, so `h_o − h_c` is `O(h)` there, not
///   `O(h²)`: measured `L∞` order `+1.02` over all cells against `+1.99` on the
///   interior alone, with the boundary layer alone reading `+1.02`. That is a
///   *ghost-geometry* limitation, not an operator one,
///   and it is why a conduction gate on a graded mesh should report the interior
///   and boundary layers separately.
/// - **At a 2:1 refinement interface the two cell centroids are not collinear with
///   the face normal.** The fine leaf's centre is offset `dc/4` transversely on two
///   axes from the coarse neighbour's, so
///   `(u_o − u_c)/d = ∂_n u + (∇_t u · Δx_t)/(n̂·Δx) + O(h)`, and with
///   `|Δx_t| = √2 dc/4` against `n̂·Δx = 3dc/4` the transverse term is an `O(1)`,
///   `h`-independent error in the gradient. Divided by `V/A = h` it becomes an
///   `O(h⁻¹)` error in the Laplacian, so a jump-adjacent **fine** cell's error
///   *grows* under refinement: order **−1**, measured `−0.94`. On the **coarse**
///   side the four sub-faces carry the four sign combinations of
///   `±∂_{t1} ± ∂_{t2}` and the `O(1)` term cancels exactly in the sum, measured
///   `+0.01`. Unlike the divergence arm this one was **not** affected by
///   `field_amr`'s face-centroid fix, and could not have been: it never reads a
///   face centroid. [`crate::verify::non_orthogonality`] reports the `√2/3` ratio
///   responsible, per face.
///
/// # Example
///
/// `u = x²`, whose Laplacian `2` this operator reproduces **exactly** on a mesh
/// uniform along x (the face gradient `(x_o² − x_c²)/(x_o − x_c) = x_o + x_c` is
/// `2x_f` when the face is the midpoint of the two centres, and the two x-faces'
/// `±h` residuals telescope):
///
/// ```
/// use field_core::operators::two_point_laplacian;
/// use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
///
/// let mesh = UniformMesh::from_config(&UniformMeshConfig {
///     nx: 4, ny: 4, nz: 4, ng: 1,
///     bounds_lo: [0.0; 3], bounds_hi: [1.0; 3],
///     ..Default::default()
/// });
///
/// // Seeded on every cell, ghosts included: the operator imposes no BC.
/// let u: Vec<f64> = (0..mesh.n_cells_total())
///     .map(|c| mesh.cell_centroid(c)[0].powi(2))
///     .collect();
/// let l = two_point_laplacian(&mesh, &u);
///
/// for c in 0..mesh.n_cells_total() {
///     if mesh.is_local_cell(c) {
///         assert!((l[c] - 2.0).abs() < 1e-11);
///     }
/// }
/// ```
pub fn two_point_laplacian(mesh: &dyn FvMesh, u: &[f64]) -> Vec<f64> {
    let n = mesh.n_cells_total();
    assert!(
        u.len() >= n,
        "two_point_laplacian: u has {} entries, mesh has {n} cells (ghosts included)",
        u.len()
    );
    let mut acc = vec![0.0f64; n];
    mesh.for_each_face(&mut |f| {
        let dx = sub3(mesh.cell_centroid(f.other), mesh.cell_centroid(f.owner));
        let a = norm3(f.area_normal);
        // `n̂ · Δx` without forming `n̂`: `(A n̂ · Δx) / A`.
        let d = dot3(f.area_normal, dx) / a;
        let g = (u[f.other] - u[f.owner]) / d;
        acc[f.owner] += a * g;
        acc[f.other] -= a * g;
    });
    for c in 0..n {
        let v = mesh.cell_volume(c);
        if v > 0.0 {
            acc[c] /= v;
        }
    }
    acc
}
