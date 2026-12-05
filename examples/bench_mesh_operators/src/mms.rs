//! The manufactured solution, its exact derivatives, and the **sampling rule**
//! that makes the corrected-centroid variant a controlled experiment.
//!
//! Everything here is closed form. There is no solve, no time integration and
//! no boundary condition: the manufactured fields are analytic on all of `R^3`,
//! so a ghost cell is seeded with the exact value at its own centroid and a
//! physical-boundary face is evaluated at its own centroid like any other. That
//! is deliberate — a boundary-condition error would be a *second* source of
//! truncation error and would make the measured order a statement about two
//! things at once.
//!
//! # What is *not* here any more
//!
//! The three discrete operators this bench measures — the face divergence, its
//! single-pass A/B variant, and the two-point-flux Laplacian — and the per-face
//! non-orthogonality diagnostic used to be local to this file. They are now
//! [`field_core::operators`] and [`field_core::verify::non_orthogonality`],
//! because none of them contains any physics: they are the mesh contraction
//! `(1/V_c) Σ_f s_f q_f` with the flux supplied by the caller, which is exactly
//! what `dev_field_efvm`'s flux loop and the `dev_field_mr` conduction solver
//! both need. The stencil analyses that fix this bench's pre-registered order
//! bands moved with them and are now the doc comments on those functions —
//! read them there; nothing in the arithmetic changed, and `RESULTS.md` records
//! the side-by-side re-run that proves it.
//!
//! What stays here is everything that *is* specific to this measurement: the
//! manufactured fields, their closed-form derivatives, and [`Sample`].

// The explicit `1..3` axis loop in `face_axis` reads as the geometry it is and
// compares two *different* positions of the same stored normal, which `iter()`
// cannot express without carrying the running index by hand. Same justification,
// and same allow, as `bench_mesh_identities/src/identities.rs`.
#![allow(clippy::needless_range_loop)]

use crate::identities::{dot3, CellBox};
use field_core::{Face, Vec3};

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
pub const U1: Mode = Mode { k: [1.9, 1.3, -0.8], p: 0.57 };
/// Second mode of [`U1`]'s field; see there.
pub const U2: Mode = Mode { k: [-1.2, 1.7, 1.4], p: 2.71 };
/// Amplitude of the second mode.
pub const U2_AMP: f64 = 0.6;

/// The three components of the MMS flux field for the divergence arm.
///
/// `F = [ sin(a·x + pa), cos(b·x + pb), sin(c·x + pc) ]`, with `a`, `b`, `c`
/// mutually non-parallel and none of them axis-aligned. `F` is **not**
/// solenoidal and is **not** a gradient, so the divergence arm and the Laplacian
/// arm do not secretly measure the same field.
pub const FA: Mode = Mode { k: [1.3, -0.9, 1.7], p: 0.31 };
/// Second component's mode of [`FA`]'s field; see there.
pub const FB: Mode = Mode { k: [-1.1, 1.5, 0.8], p: 1.07 };
/// Third component's mode of [`FA`]'s field; see there.
pub const FC: Mode = Mode { k: [0.7, 1.1, -1.9], p: 2.13 };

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

/// Axis the stored normal is nominally aligned with (the largest `|component|`)
/// and whether it points along `+axis` as seen from `owner`.
///
/// Recomputed from [`Face::area_normal`] by the *same* expression
/// `identities::harvest` uses, rather than read off a harvested `FaceRec`: the
/// operators in [`field_core::operators`] hand their closure a `&Face` from the
/// mesh's own `for_each_face`, which is the point of them being generic. The two
/// routes agree exactly because neither does any arithmetic — both are
/// comparisons of stored `f64`s.
#[inline]
pub fn face_axis(an: Vec3) -> (usize, bool) {
    let mut axis = 0usize;
    for d in 1..3 {
        if an[d].abs() > an[axis].abs() {
            axis = d;
        }
    }
    (axis, an[axis] > 0.0)
}

/// The quadrature point of face `f` under sampling rule `s`.
#[inline]
pub fn face_point(f: &Face, s: Sample, boxes: &[Option<CellBox>]) -> Vec3 {
    match s {
        Sample::Stored => f.centroid,
        Sample::Corrected => {
            let bo = boxes[f.owner].expect("owner cell has an analytic box");
            let bt = boxes[f.other].expect("other cell has an analytic box");
            let (axis, hi) = face_axis(f.area_normal);
            match bo.level.cmp(&bt.level) {
                std::cmp::Ordering::Equal => f.centroid,
                std::cmp::Ordering::Greater => bo.side_centroid(axis, hi),
                std::cmp::Ordering::Less => bt.side_centroid(axis, !hi),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The MMS fluxes, as the closures `field_core::operators` takes
// ---------------------------------------------------------------------------

/// The extensive MMS flux `F(x_f) · A_f n̂_f` of one face under sampling rule
/// `s`, ready to hand to [`field_core::operators::face_divergence`].
#[inline]
pub fn face_flux(f: &Face, s: Sample, boxes: &[Option<CellBox>]) -> f64 {
    dot3(flux(face_point(f, s, boxes)), f.area_normal)
}

/// Both sampling rules' extensive flux for one face, ready to hand to
/// [`field_core::operators::face_divergence_pair`].
///
/// On a same-level face the two rules are the same point, so the flux is
/// computed **once** and the identical `f64` is returned twice — which is what
/// makes `PRE … div_flat_delta` exactly `0` whatever the compiler does. See
/// `field_core::operators::face_divergence_pair` for why that matters.
#[inline]
pub fn face_flux_pair(f: &Face, boxes: &[Option<CellBox>], levels: &[u8]) -> (f64, f64) {
    let qs = dot3(flux(f.centroid), f.area_normal);
    let qc = if levels[f.owner] == levels[f.other] {
        qs
    } else {
        dot3(flux(face_point(f, Sample::Corrected, boxes)), f.area_normal)
    };
    (qs, qc)
}
