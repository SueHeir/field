//! The manufactured solution, its exact derivatives, and the two discrete
//! operators under test.
//!
//! Everything here is closed form. There is no solve, no time integration and
//! no boundary condition: the manufactured fields are analytic on all of `R^3`,
//! so a ghost cell is seeded with the exact value at its own centroid and a
//! physical-boundary face is evaluated at its own centroid like any other. That
//! is deliberate — a boundary-condition error would be a *second* source of
//! truncation error and would make the measured order a statement about two
//! things at once.

// Explicit `0..3` axis loops and `0..n_cells` index loops read as the geometry
// they are, and several of them index two or three parallel arrays at once,
// which `enumerate` cannot express without a zip chain that obscures the
// arithmetic. Same justification, and same allow, as
// `bench_mesh_identities/src/identities.rs`.
#![allow(clippy::needless_range_loop)]

use crate::identities::{dot3, norm3, sub3, CellBox, FaceRec};
use field_core::{FvMesh, Vec3};

// ---------------------------------------------------------------------------
// The manufactured fields
// ---------------------------------------------------------------------------

/// One trigonometric mode `sin|cos(k·x + p)`.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    /// Wavevector.
    pub k: Vec3,
    /// Phase.
    pub p: f64,
}

impl Mode {
    /// `k·x + p`.
    #[inline]
    fn arg(&self, x: Vec3) -> f64 {
        dot3(self.k, x) + self.p
    }
    /// `|k|^2`.
    #[inline]
    fn k2(&self) -> f64 {
        dot3(self.k, self.k)
    }
}

/// The scalar MMS field for the Laplacian arm.
///
/// `u(x) = sin(k1·x + p1) + 0.6·cos(k2·x + p2)`.
///
/// Both wavevectors are **non-axis-aligned** and mutually non-parallel, so the
/// field is not a product of one-dimensional functions. A separable field is the
/// classic way an MMS ladder accidentally passes: a tensor-product solution
/// cannot excite a cross-derivative error, and the 2:1 interface error measured
/// below is *entirely* a cross-derivative (transverse-gradient) effect.
///
/// `|k1| = 2.415`, `|k2| = 2.513`, so at the coarsest rung of every family
/// (`h = 1/8`) the resolution parameter `|k|·h` is about `0.31` and the ladder
/// starts inside the asymptotic range rather than climbing into it.
pub const U1: Mode = Mode {
    k: [1.9, 1.3, -0.8],
    p: 0.57,
};
/// Second mode of [`U1`]'s field; see there.
pub const U2: Mode = Mode {
    k: [-1.2, 1.7, 1.4],
    p: 2.71,
};
/// Amplitude of the second mode.
pub const U2_AMP: f64 = 0.6;

/// The three components of the MMS flux field for the divergence arm.
///
/// `F = [ sin(a·x + pa), cos(b·x + pb), sin(c·x + pc) ]`, with `a`, `b`, `c`
/// mutually non-parallel and none of them axis-aligned. `F` is **not**
/// solenoidal and is **not** a gradient, so the divergence arm and the Laplacian
/// arm do not secretly measure the same field.
pub const FA: Mode = Mode {
    k: [1.3, -0.9, 1.7],
    p: 0.31,
};
/// Second component's mode of [`FA`]'s field; see there.
pub const FB: Mode = Mode {
    k: [-1.1, 1.5, 0.8],
    p: 1.07,
};
/// Third component's mode of [`FA`]'s field; see there.
pub const FC: Mode = Mode {
    k: [0.7, 1.1, -1.9],
    p: 2.13,
};

/// `u(x)`.
#[inline]
pub fn u(x: Vec3) -> f64 {
    U1.arg(x).sin() + U2_AMP * U2.arg(x).cos()
}

/// `Δu(x)`, in closed form: `-|k1|² sin(k1·x+p1) - 0.6|k2|² cos(k2·x+p2)`.
#[inline]
pub fn lap_u(x: Vec3) -> f64 {
    -U1.k2() * U1.arg(x).sin() - U2_AMP * U2.k2() * U2.arg(x).cos()
}

/// `F(x)`.
#[inline]
pub fn flux(x: Vec3) -> Vec3 {
    [FA.arg(x).sin(), FB.arg(x).cos(), FC.arg(x).sin()]
}

/// `∇·F(x)`, in closed form:
/// `a_x cos(a·x+pa) − b_y sin(b·x+pb) + c_z cos(c·x+pc)`.
#[inline]
pub fn div_flux(x: Vec3) -> f64 {
    FA.k[0] * FA.arg(x).cos() - FB.k[1] * FB.arg(x).sin() + FC.k[2] * FC.arg(x).cos()
}

// ---------------------------------------------------------------------------
// Which point on a face the flux is sampled at
// ---------------------------------------------------------------------------

/// Where the face quadrature point comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sample {
    /// `Face::centroid` exactly as the mesh stores it. This is what every
    /// solver on FIELD reads today.
    Stored,
    /// `Face::centroid` on a same-level face, and at a **2:1 interface** the
    /// geometrically correct centroid instead: the side centroid of whichever of
    /// the two cells is finer, rebuilt from the analytic [`CellBox`]es, because
    /// the finer cell's side is entirely contained in the coarser cell's side
    /// and is therefore the face.
    ///
    /// Same-level faces are passed through **by construction**, not by
    /// arithmetic coincidence. On a same-level face the stored midpoint of the
    /// two cell centres already *is* the face centre — `bench_mesh_identities`
    /// measures that as exactly right (`i3_cent_flat = 0`) — but recomputing it
    /// through the `CellBox` lattice would reach the same point by a different
    /// floating-point expression and differ in the last ulp. Passing it through
    /// is what makes this variant differ from `Stored` at a refinement jump and
    /// **bit-nowhere else**, which is what turns the pair into a controlled
    /// experiment on exactly one quantity: the sampling point at a 2:1 face,
    /// which is `bench_mesh_identities`' defect 1.
    Corrected,
}

/// The quadrature point of face `f` under sampling rule `s`.
#[inline]
pub fn face_point(f: &FaceRec, s: Sample, boxes: &[Option<CellBox>]) -> Vec3 {
    match s {
        Sample::Stored => f.centroid,
        Sample::Corrected => {
            let bo = boxes[f.owner].expect("owner cell has an analytic box");
            let bt = boxes[f.other].expect("other cell has an analytic box");
            match bo.level.cmp(&bt.level) {
                std::cmp::Ordering::Equal => f.centroid,
                std::cmp::Ordering::Greater => bo.side_centroid(f.axis, f.hi),
                std::cmp::Ordering::Less => bt.side_centroid(f.axis, !f.hi),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The two discrete operators
// ---------------------------------------------------------------------------

/// **The face divergence.**
///
/// `D_c = (1/V_c) Σ_f s_f ( F(x_f) · A_f n̂_f )`, with `s_f = +1` when `c` owns
/// the face and `−1` when `c` is the face's `other`, summed over one
/// `for_each_face` pass. This is the single most common operator in a
/// finite-volume code and is exactly what `dev_field_efvm`'s flux loop does,
/// with the analytic `F` standing in for a numerical flux function.
///
/// Returns the per-cell divergence for **every** cell index; the caller filters
/// to owned cells. A ghost cell's entry is meaningless (it has only the faces it
/// shares with owned cells) and is never read.
///
/// *Stencil analysis, which fixes the pre-registered band.* For a box cell the
/// sum is the midpoint rule applied once per side of `∮F·n dA`, and by the
/// divergence theorem the exact value of that integral is `V_c · avg_c(∇·F)`.
/// The midpoint rule on a side of extent `(h_1, h_2)` errs by
/// `(A/24)(h_1² ∂_1² + h_2² ∂_2²)(F·n) + O(h⁴)`, so `D_c` equals the exact cell
/// average of `∇·F` to `O(h²)`; the cell average differs from the point value at
/// the centroid by `(1/24) Σ_d h_d² ∂_d²(∇·F) + O(h⁴)`, also `O(h²)`. Both terms
/// are `O(h_local²)` on *any* box mesh, graded or not, so the predicted order is
/// **2** for both structured families. The only way this operator loses order is
/// a face whose quadrature point is not the face's area-weighted centre — which
/// is precisely what happens at a 2:1 interface on `ForestMesh`.
pub fn face_divergence(
    mesh: &dyn FvMesh,
    faces: &[FaceRec],
    s: Sample,
    boxes: &[Option<CellBox>],
) -> Vec<f64> {
    let n = mesh.n_cells_total();
    let mut acc = vec![0.0f64; n];
    for f in faces {
        let x = face_point(f, s, boxes);
        let fv = flux(x);
        let q = dot3(fv, f.area_normal);
        acc[f.owner] += q;
        acc[f.other] -= q;
    }
    for c in 0..n {
        let v = mesh.cell_volume(c);
        if v > 0.0 {
            acc[c] /= v;
        }
    }
    acc
}

/// Both divergence variants from **one** face pass, so the null test is
/// bit-exact *by construction* rather than by luck.
///
/// Returns `(D_stored, D_corrected)`. On a same-level face the quadrature point
/// is the same point, so the flux `q` is computed **once** and the identical
/// `f64` is added to both accumulators; only a jump face evaluates `F` twice.
/// Every cell with no jump face therefore has two entries built from bit-identical
/// terms added in bit-identical order, and `PRE … div_flat_delta` is exactly `0`
/// whatever the compiler does.
///
/// That last clause is the reason this function exists at all. Calling
/// [`face_divergence`] twice is mathematically the same thing, and the first
/// production run of this bench did exactly that — and measured
/// `div_flat_delta ≈ 1e-14` on the rungs where `1/nc` is *not* a power of two,
/// zero on the rungs where it is. Two calls of one generic function are two
/// specialisations the compiler may schedule differently (FMA contraction inside
/// the dot product is enough), so "the two variants agree away from a jump" was a
/// claim about codegen. Now it is a claim about the arithmetic.
pub fn face_divergence_pair(
    mesh: &dyn FvMesh,
    faces: &[FaceRec],
    boxes: &[Option<CellBox>],
    levels: &[u8],
) -> (Vec<f64>, Vec<f64>) {
    let n = mesh.n_cells_total();
    let mut s = vec![0.0f64; n];
    let mut c = vec![0.0f64; n];
    for f in faces {
        let qs = dot3(flux(f.centroid), f.area_normal);
        let qc = if levels[f.owner] == levels[f.other] {
            qs
        } else {
            dot3(flux(face_point(f, Sample::Corrected, boxes)), f.area_normal)
        };
        s[f.owner] += qs;
        s[f.other] -= qs;
        c[f.owner] += qc;
        c[f.other] -= qc;
    }
    for i in 0..n {
        let v = mesh.cell_volume(i);
        if v > 0.0 {
            s[i] /= v;
            c[i] /= v;
        }
    }
    (s, c)
}

/// **The two-point-flux Laplacian.**
///
/// `L_c = (1/V_c) Σ_f s_f A_f (u_o − u_c) / d_f`, with
/// `d_f = n̂_f · (x_o − x_c)` the *normal* distance between the two cell
/// centroids and `u` seeded as the exact point value at each cell centroid,
/// ghosts included. This is the standard cell-centred diffusive flux and is what
/// `matrixfree_laplacian`, `bench_conduction_transient` and any FIELD
/// conduction or viscous term is built from.
///
/// Note what it does **not** read: `Face::centroid` never appears. The operator
/// is therefore *structurally immune* to `bench_mesh_identities`' defect 1, and
/// a failure of this arm cannot be explained by it. What it does read is the
/// vector between the two cell centroids, and that is where the 2:1 interface
/// bites.
///
/// *Stencil analysis, which fixes the pre-registered band.* On a box mesh whose
/// two cells across a face share their transverse centroid coordinates, the
/// operator separates exactly into three one-dimensional operators. Expanding
/// about the face point with `a = h_o/2`, `b = h_c/2`, `d = a + b`:
///
/// ```text
/// (u(x_f + a) − u(x_f − b)) / d = u'(x_f) + ((a − b)/2) u''(x_f) + O(h²)
/// ```
///
/// so the face gradient is second order **iff** `h_o − h_c = O(h²)`. On a
/// uniform mesh that difference is exactly zero. On a mesh generated by a fixed
/// smooth stretching map `x = φ(ξ)` with `ξ` uniform, `h_j = φ'(ξ_j)Δξ` gives
/// `h_{j+1} − h_j = φ''Δξ² + O(Δξ³) = O(h²)`, and the two neighbouring
/// first-order face errors then differ by `O(Δξ³)`, which the outer `1/h_c`
/// turns back into `O(h²)`. So the predicted order is **2** on both structured
/// families — but only because the graded family is refined by *keeping the map
/// and raising N*. Refining at a fixed per-cell ratio `q` instead gives
/// `h_{j+1} − h_j = (q−1)h_j` and a residual `((q−1)²/4q)·u''`, which is `O(1)`:
/// that ladder would read order **0** and would be measuring the mesh sequence,
/// not the operator. `MESH ... grade_dq` is reported at every rung precisely so a
/// reader can check which sequence was run.
///
/// At a 2:1 interface the two cell centroids are **not** collinear with the face
/// normal: the fine leaf's centre is offset `dc/4` transversely on two axes from
/// the coarse neighbour's. Then
/// `(u_o − u_c)/d = ∂_n u + (∇_t u · Δx_t)/(n̂·Δx) + O(h)`, and with
/// `|Δx_t| = √2 dc/4` against `n̂·Δx = 3dc/4` the transverse term is an `O(1)`
/// error in the gradient — `h`-independent. Divided by `V/A = h/1` it is an
/// `O(h^{-1})` error in the Laplacian, so a jump-adjacent **fine** cell's error
/// *grows* under refinement: predicted order **−1**. On the **coarse** side the
/// four sub-faces carry the four sign combinations of `±∂_{t1} ± ∂_{t2}` and the
/// `O(1)` term cancels exactly in the sum, leaving `O(1)` in the Laplacian.
pub fn two_point_laplacian(mesh: &dyn FvMesh, faces: &[FaceRec], uc: &[f64]) -> Vec<f64> {
    let n = mesh.n_cells_total();
    let mut acc = vec![0.0f64; n];
    for f in faces {
        let dx = sub3(mesh.cell_centroid(f.other), mesh.cell_centroid(f.owner));
        let a = norm3(f.area_normal);
        // `n̂ · Δx` without forming `n̂`: `(A n̂ · Δx) / A`.
        let d = dot3(f.area_normal, dx) / a;
        let g = (uc[f.other] - uc[f.owner]) / d;
        acc[f.owner] += a * g;
        acc[f.other] -= a * g;
    }
    for c in 0..n {
        let v = mesh.cell_volume(c);
        if v > 0.0 {
            acc[c] /= v;
        }
    }
    acc
}

/// Per-face **non-orthogonality**: `|Δx − n̂(n̂·Δx)| / (n̂·Δx)`, the fraction of
/// the centroid-to-centroid vector that the two-point flux ignores.
///
/// Exactly `0` on any structured box mesh. Exactly `√2/3 = 0.4714` at a 2:1
/// interface, by the geometry in [`two_point_laplacian`]. Reported per rung and
/// split jump/flat so the cause of the AMR Laplacian arm's behaviour is a
/// measured number rather than an assertion.
pub fn non_orthogonality(mesh: &dyn FvMesh, f: &FaceRec) -> f64 {
    let dx = sub3(mesh.cell_centroid(f.other), mesh.cell_centroid(f.owner));
    let a = norm3(f.area_normal);
    let dn = dot3(f.area_normal, dx) / a;
    let mut t = 0.0f64;
    for d in 0..3 {
        let nd = f.area_normal[d] / a;
        let td = dx[d] - nd * dn;
        t += td * td;
    }
    t.sqrt() / dn.abs()
}
