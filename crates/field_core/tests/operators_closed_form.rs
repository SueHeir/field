//! Closed-form gates for [`field_core::operators`] and
//! [`field_core::verify::non_orthogonality`], on a uniform mesh, a stretched
//! mesh and a hand-built 2:1 adaptive mesh.
//!
//! # Why closed form and not a convergence ladder
//!
//! A convergence ladder is the right instrument for *order of accuracy* and
//! `examples/bench_mesh_operators` is that instrument: eighteen cases, three
//! mesh families, bands pre-registered from a stencil analysis. What a ladder
//! cannot do is fail loudly and instantly when the sign of a scatter is wrong,
//! a sub-face area is dropped, or a volume division is skipped — a defect like
//! that shifts a fitted slope by an amount a band with any slack at all absorbs.
//!
//! So every assertion in this file is an **exact** value, derived by hand before
//! it was run, and gated at round-off rather than at a tolerance:
//!
//! - `F = [x², y², z²]` has `∇·F = 2(x+y+z)`, and [`face_divergence`] reproduces
//!   it **exactly** on any axis-aligned box mesh. Each side of a box has `F·n`
//!   *constant* over it (`x²` is constant on a face of constant `x`), so the
//!   one-point midpoint rule is exact; the divergence theorem then makes the
//!   face sum exactly `V_c · avg_c(∇·F)`, and the cell average of the linear
//!   `2(x+y+z)` is its value at the centroid. Stretching the mesh changes none
//!   of those three steps, and neither does a 2:1 interface: a coarse side
//!   covered by four sub-faces is a *composite* midpoint rule on a constant
//!   integrand, which is still exact. This single field therefore gates the
//!   face-area closure, the owner/other sign convention, the sub-face area
//!   partition and the volume division all at once.
//! - `u = x²` has `Δu = 2`, and [`two_point_laplacian`] reproduces it **exactly**
//!   on a mesh that is uniform *along x*, however stretched along y and z. The
//!   face gradient `(x_o² − x_c²)/(x_o − x_c)` is `x_o + x_c`, which is `2x_f`
//!   when the face bisects the two centres; the `±h` residuals of the two x-faces
//!   then telescope. y- and z-faces see no variation and contribute nothing, so
//!   the stretched axes are gated by the volumes and areas they contribute, not
//!   by a gradient.
//! - On the adaptive mesh neither exactness argument survives (that is the
//!   benchmark's headline finding, not a bug in this module), so the Laplacian is
//!   gated against the **hand-evaluated discrete** value — `1.75` on the coarse
//!   cell, `2.5` on a fine cell, against an exact `Δu = 2` — which pins the
//!   arithmetic far more tightly than a tolerance around `2` would.
//!
//! The order-2 behaviour itself is checked here too, but only as a two-rung
//! ratio on a trig field: enough to catch an operator that is consistent but
//! first order, and deliberately not a substitute for the bench.

// Explicit `0..3` axis loops and `0..n_cells` index loops read as the geometry
// they are, and several of them index two or three parallel arrays at once,
// which `enumerate` cannot express without a zip chain that obscures the
// arithmetic. Same justification, and same allow, as
// `examples/bench_mesh_identities/src/identities.rs`.
#![allow(clippy::needless_range_loop)]

use field_core::operators::{face_divergence, face_divergence_pair, two_point_laplacian};
use field_core::verify::non_orthogonality;
use field_core::{
    Face, FvMesh, GeometryRevision, GeometryRevisionCounter, HaloPlan, UniformMesh,
    UniformMeshConfig, Vec3,
};

// ───────────────────────────── the test fields ─────────────────────────────

/// `F = [x², y², z²]`, whose divergence the face divergence is exact for.
fn f_quad(x: Vec3) -> Vec3 {
    [x[0] * x[0], x[1] * x[1], x[2] * x[2]]
}

/// `∇·F` for [`f_quad`]: `2(x + y + z)`.
fn div_f_quad(x: Vec3) -> f64 {
    2.0 * (x[0] + x[1] + x[2])
}

/// `F = [sin(1.3x − 0.9y + 1.7z), cos(−1.1x + 1.5y + 0.8z), sin(0.7x + 1.1y − 1.9z)]`
/// — non-separable and non-solenoidal, for the order check only.
fn f_trig(x: Vec3) -> Vec3 {
    [
        (1.3 * x[0] - 0.9 * x[1] + 1.7 * x[2] + 0.31).sin(),
        (-1.1 * x[0] + 1.5 * x[1] + 0.8 * x[2] + 1.07).cos(),
        (0.7 * x[0] + 1.1 * x[1] - 1.9 * x[2] + 2.13).sin(),
    ]
}

/// `∇·F` for [`f_trig`], in closed form.
fn div_f_trig(x: Vec3) -> f64 {
    1.3 * (1.3 * x[0] - 0.9 * x[1] + 1.7 * x[2] + 0.31).cos()
        - 1.5 * (-1.1 * x[0] + 1.5 * x[1] + 0.8 * x[2] + 1.07).sin()
        - 1.9 * (0.7 * x[0] + 1.1 * x[1] - 1.9 * x[2] + 2.13).cos()
}

/// `u = sin(1.9x + 1.3y − 0.8z + 0.57)`, for the order check only.
fn u_trig(x: Vec3) -> f64 {
    (1.9 * x[0] + 1.3 * x[1] - 0.8 * x[2] + 0.57).sin()
}

/// `Δu` for [`u_trig`]: `−|k|² sin(k·x + p)` with `|k|² = 1.9² + 1.3² + 0.8²`.
fn lap_u_trig(x: Vec3) -> f64 {
    -(1.9 * 1.9 + 1.3 * 1.3 + 0.8 * 0.8) * (1.9 * x[0] + 1.3 * x[1] - 0.8 * x[2] + 0.57).sin()
}

/// `F(x_f) · A_f n̂_f` — the closure shape [`face_divergence`] takes.
fn extensive(fv: Vec3, an: Vec3) -> f64 {
    fv[0] * an[0] + fv[1] * an[1] + fv[2] * an[2]
}

// ──────────────────────────── the structured meshes ────────────────────────────

/// Per-cell ratio that makes the last cell of an `n`-cell axis `total` times the
/// first — so that **`q → 1` as `n` grows** and a sequence of these meshes is one
/// fixed smooth stretching map sampled ever more finely.
///
/// This is the whole difference between a stretched *mesh* and a stretched *mesh
/// sequence*, and [`two_point_laplacian`]'s doc comment is explicit that only the
/// former admits an order-2 claim: a sequence at fixed per-cell ratio `q` leaves
/// `h_{j+1} − h_j = (q−1)h_j`, an `O(1)` residual. `fixed_per_cell_ratio_is_not_a_
/// second_order_sequence` below gates that this is a real distinction and not a
/// cautious footnote.
fn total_to_per_cell(n: usize, total: f64) -> f64 {
    if n >= 2 {
        total.powf(1.0 / (n as f64 - 1.0))
    } else {
        1.0
    }
}

/// `n³` cells on `[0,1]³` with `ng` ghost layers; `stretch` grades **y** by a
/// fixed total expansion of 3 and **z** by a fixed total contraction of 1/3,
/// leaving **x** uniform.
///
/// Grading in both directions means a dimensionally wrong product shows up with
/// opposite signs on the two axes rather than cancelling. Leaving x uniform is
/// what makes the `u = x²` Laplacian gate exact on this mesh as well as on the
/// uniform one — the stretched axes are then gated through the areas and volumes
/// they contribute rather than through a face gradient.
fn structured(n: usize, ng: usize, stretch: bool) -> UniformMesh {
    let cfg = UniformMeshConfig {
        nx: n,
        ny: n,
        nz: n,
        ng,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        // `field_core` grew an x grading axis after this suite was written; these
        // fixtures grade y and z, and x stays uniform on purpose (it is what makes
        // the `u = x^2` Laplacian gate exact here).
        y_edges: stretch
            .then(|| UniformMeshConfig::geometric_edges(n, 0.0, 1.0, total_to_per_cell(n, 3.0))),
        z_edges: stretch.then(|| {
            UniformMeshConfig::geometric_edges(n, 0.0, 1.0, total_to_per_cell(n, 1.0 / 3.0))
        }),
        ..Default::default()
    };
    UniformMesh::from_config(&cfg)
}

/// Worst `|numeric − exact|` over owned cells, and the cell it happened on.
fn worst<M: FvMesh + ?Sized>(mesh: &M, got: &[f64], exact: impl Fn(Vec3) -> f64) -> (f64, usize) {
    let mut w = (0.0f64, usize::MAX);
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let e = (got[c] - exact(mesh.cell_centroid(c))).abs();
        if e > w.0 {
            w = (e, c);
        }
    }
    w
}

/// Observed order from two rungs: `log(e_coarse / e_fine) / log(2)`.
fn order(e_coarse: f64, e_fine: f64) -> f64 {
    (e_coarse / e_fine).log2()
}

// ═════════════════════════════ the face divergence ═════════════════════════════

#[test]
fn face_divergence_is_exact_for_a_quadratic_flux_on_a_uniform_mesh() {
    let mesh = structured(6, 2, false);
    let d = face_divergence(&mesh, |f| extensive(f_quad(f.centroid), f.area_normal));
    let (e, c) = worst(&mesh, &d, div_f_quad);
    assert!(
        e < 1e-13,
        "F = [x^2,y^2,z^2] must give exactly 2(x+y+z): worst |err| = {e:.3e} at cell {c}"
    );
}

#[test]
fn face_divergence_is_exact_for_a_quadratic_flux_on_a_stretched_mesh() {
    let mesh = structured(6, 2, true);
    // The stretching is real, not a no-op: check the widths actually vary before
    // concluding anything from the mesh passing.
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            lo = lo.min(mesh.cell_volume(c));
            hi = hi.max(mesh.cell_volume(c));
        }
    }
    assert!(
        hi / lo > 1.5,
        "the stretched mesh is not stretched: vol ratio {}",
        hi / lo
    );

    let d = face_divergence(&mesh, |f| extensive(f_quad(f.centroid), f.area_normal));
    let (e, c) = worst(&mesh, &d, div_f_quad);
    assert!(
        e < 1e-13,
        "stretching must not break the exactness: worst |err| = {e:.3e} at cell {c}"
    );
}

#[test]
fn face_divergence_is_second_order_on_both_structured_families() {
    for stretch in [false, true] {
        let mut errs = Vec::new();
        for n in [8usize, 16] {
            let mesh = structured(n, 2, stretch);
            let d = face_divergence(&mesh, |f| extensive(f_trig(f.centroid), f.area_normal));
            errs.push(worst(&mesh, &d, div_f_trig).0);
        }
        let p = order(errs[0], errs[1]);
        assert!(
            (1.8..2.2).contains(&p),
            "stretch={stretch}: observed order {p:+.3} from {:.3e} -> {:.3e}, expected 2",
            errs[0],
            errs[1]
        );
    }
}

#[test]
fn face_divergence_pair_is_bit_identical_when_the_two_fluxes_are_the_same_value() {
    let mesh = structured(5, 1, true);
    // The contract that makes a null test meaningful: when the closure computes
    // the flux once and returns it twice, both accumulators must end up
    // bit-identical — not merely close.
    let (a, b) = face_divergence_pair(&mesh, |f| {
        let q = extensive(f_trig(f.centroid), f.area_normal);
        (q, q)
    });
    assert_eq!(
        a, b,
        "one flux value scattered twice must give two identical fields"
    );

    // And it must agree, bit for bit, with the single-variant entry point: the
    // two must not be two different summation orders of the same sum.
    let one = face_divergence(&mesh, |f| extensive(f_trig(f.centroid), f.area_normal));
    assert_eq!(
        a, one,
        "face_divergence_pair's first arm must equal face_divergence"
    );
}

#[test]
fn face_divergence_pair_keeps_two_genuinely_different_fluxes_apart() {
    let mesh = structured(4, 1, false);
    let (a, b) = face_divergence_pair(&mesh, |f| {
        let qa = extensive(f_quad(f.centroid), f.area_normal);
        let qb = extensive(f_trig(f.centroid), f.area_normal);
        (qa, qb)
    });
    assert!(
        worst(&mesh, &a, div_f_quad).0 < 1e-13,
        "arm A must be the quadratic flux's exact divergence"
    );
    let (e, _) = worst(&mesh, &b, div_f_trig);
    assert!(
        e > 0.0 && e < 1e-1,
        "arm B must be the trig flux's divergence, not arm A's"
    );
}

// ════════════════════════════ the two-point Laplacian ════════════════════════════

/// `u` sampled at **every** cell centroid, ghosts included: the operator applies
/// no boundary condition, so the caller seeds the ghosts.
fn seed<M: FvMesh + ?Sized>(mesh: &M, u: impl Fn(Vec3) -> f64) -> Vec<f64> {
    (0..mesh.n_cells_total())
        .map(|c| u(mesh.cell_centroid(c)))
        .collect()
}

#[test]
fn two_point_laplacian_is_exactly_zero_for_a_linear_field() {
    for stretch in [false, true] {
        let mesh = structured(6, 2, stretch);
        let u = seed(&mesh, |x| 0.3 * x[0] - 1.1 * x[1] + 2.7 * x[2] + 5.0);
        let l = two_point_laplacian(&mesh, &u);
        let (e, c) = worst(&mesh, &l, |_| 0.0);
        // A linear field's face gradients are exact on an orthogonal stencil, so
        // what is left is `a · Σ_f s_f A_f n̂_f / V`: this gates closed-cell face
        // closure through the operator.
        assert!(
            e < 1e-12,
            "stretch={stretch}: Laplacian of a linear field must vanish; worst {e:.3e} at {c}"
        );
    }
}

#[test]
fn two_point_laplacian_is_exactly_two_for_u_equals_x_squared() {
    // Exact on both families because x is the *uniform* axis in both: the face
    // bisects the two centres, so `(x_o^2 - x_c^2)/(x_o - x_c) = 2 x_f` exactly.
    for stretch in [false, true] {
        let mesh = structured(6, 2, stretch);
        let u = seed(&mesh, |x| x[0] * x[0]);
        let l = two_point_laplacian(&mesh, &u);
        let (e, c) = worst(&mesh, &l, |_| 2.0);
        assert!(
            e < 1e-11,
            "stretch={stretch}: Laplacian of x^2 must be exactly 2; worst {e:.3e} at {c}"
        );
    }
}

#[test]
fn two_point_laplacian_is_second_order_on_a_uniform_mesh() {
    let mut errs = Vec::new();
    for n in [8usize, 16] {
        let mesh = structured(n, 2, false);
        let u = seed(&mesh, u_trig);
        let l = two_point_laplacian(&mesh, &u);
        errs.push(worst(&mesh, &l, lap_u_trig).0);
    }
    let p = order(errs[0], errs[1]);
    assert!(
        (1.8..2.2).contains(&p),
        "observed order {p:+.3} from {:.3e} -> {:.3e}, expected 2",
        errs[0],
        errs[1]
    );
}

#[test]
fn two_point_laplacian_is_second_order_in_the_interior_of_a_stretched_mesh() {
    // Over *all* cells a stretched mesh reads first order, because `UniformMesh`'s
    // ghost layer repeats the outermost interior width instead of continuing the
    // stretching map — `examples/bench_mesh_operators` measures +1.02 there. That
    // is a ghost-geometry limitation, so the operator's own order is gated on the
    // cells that do not touch a physical-boundary face.
    let mut interior = Vec::new();
    let mut everywhere = Vec::new();
    for n in [16usize, 32] {
        let mesh = structured(n, 2, true);
        let mut bdry = vec![false; mesh.n_cells_total()];
        mesh.for_each_face(&mut |f| {
            if f.patch.is_some() {
                bdry[f.owner] = true;
                bdry[f.other] = true;
            }
        });
        let u = seed(&mesh, u_trig);
        let l = two_point_laplacian(&mesh, &u);
        let mut wi = 0.0f64;
        let mut we = 0.0f64;
        for c in 0..mesh.n_cells_total() {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let e = (l[c] - lap_u_trig(mesh.cell_centroid(c))).abs();
            we = we.max(e);
            if !bdry[c] {
                wi = wi.max(e);
            }
        }
        interior.push(wi);
        everywhere.push(we);
    }
    let pi = order(interior[0], interior[1]);
    assert!(
        (1.8..2.2).contains(&pi),
        "interior order {pi:+.3} from {:.3e} -> {:.3e}, expected 2",
        interior[0],
        interior[1]
    );
    // And the documented boundary-layer limitation is real, not an excuse: the
    // all-cell order must in fact be the ~1 the doc comment claims.
    let pe = order(everywhere[0], everywhere[1]);
    assert!(
        (0.8..1.4).contains(&pe),
        "all-cell order {pe:+.3}: the documented first-order ghost layer did not appear"
    );
}

#[test]
fn fixed_per_cell_ratio_is_not_a_second_order_sequence() {
    // The caveat in `two_point_laplacian`'s doc comment, gated. A mesh sequence
    // at *fixed per-cell ratio* `q` (rather than a fixed total expansion refined)
    // never enters the asymptotic range at all: `h_max` tends to the constant
    // `(q−1)/q` as `n` grows, so the error plateaus and the fitted order against
    // the nominal `h = 1/n` is an artefact of the mesh sequence, not a property
    // of the operator.
    //
    // This is here because the distinction is invisible in the code — both
    // sequences are "a stretched mesh refined" — and a consumer that gets it
    // wrong will read a low order off a correct operator and go looking for a bug
    // in this module.
    let mut errs = Vec::new();
    for n in [8usize, 16] {
        let cfg = UniformMeshConfig {
            nx: n,
            ny: n,
            nz: n,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0; 3],
            // 1.12 *per cell*, at every resolution: the pathological sequence.
            // `field_core` grew an x grading axis after this suite was written; these
            // fixtures grade y and z, and x stays uniform on purpose (it is what makes
            // the `u = x^2` Laplacian gate exact here).
            y_edges: Some(UniformMeshConfig::geometric_edges(n, 0.0, 1.0, 1.12)),
            z_edges: Some(UniformMeshConfig::geometric_edges(n, 0.0, 1.0, 0.9)),
            ..Default::default()
        };
        let mesh = UniformMesh::from_config(&cfg);
        let u = seed(&mesh, u_trig);
        let l = two_point_laplacian(&mesh, &u);
        let mut w = 0.0f64;
        let mut bdry = vec![false; mesh.n_cells_total()];
        mesh.for_each_face(&mut |f| {
            if f.patch.is_some() {
                bdry[f.owner] = true;
                bdry[f.other] = true;
            }
        });
        for c in 0..mesh.n_cells_total() {
            if mesh.is_local_cell(c) && !bdry[c] {
                w = w.max((l[c] - lap_u_trig(mesh.cell_centroid(c))).abs());
            }
        }
        errs.push(w);
    }
    let p = order(errs[0], errs[1]);
    // Printed, not just gated: the *value* is the finding this test exists to
    // record (a correct operator reading a low order off a bad mesh sequence),
    // and a number quoted in RESULTS.md ought to come out of a run rather than
    // out of a draft nobody can re-measure. `cargo test -- --nocapture` shows it.
    println!(
        "fixed-per-cell-ratio sequence: order {p:+.3} from {:.3e} -> {:.3e}",
        errs[0], errs[1]
    );
    assert!(
        !(1.8..2.2).contains(&p),
        "a fixed-per-cell-ratio sequence must NOT read second order (it reads \
         {p:+.3} here, from {:.3e} -> {:.3e}); if it now does, the mesh sequence \
         changed and the order-2 bands derived for a graded family need \
         re-deriving",
        errs[0],
        errs[1]
    );
    assert!(p < 1.7, "and with margin: {p:+.3}");
}

#[test]
#[should_panic(expected = "two_point_laplacian: u has")]
fn two_point_laplacian_rejects_a_field_that_does_not_cover_the_ghosts() {
    let mesh = structured(4, 1, false);
    let u = vec![0.0; mesh.n_local_cells()];
    let _ = two_point_laplacian(&mesh, &u);
}

// ═══════════════════════════ non-orthogonality ═══════════════════════════

/// Largest `non_orthogonality` over every face of `mesh`, and the face count.
fn worst_non_orthogonality<M: FvMesh>(mesh: &M) -> (f64, usize) {
    let mut worst = 0.0f64;
    let mut n = 0usize;
    mesh.for_each_face(&mut |f| {
        n += 1;
        worst = worst.max(non_orthogonality(mesh, f));
    });
    (worst, n)
}

#[test]
fn non_orthogonality_is_exactly_zero_on_an_orthogonal_mesh() {
    // `== 0.0`, not `< eps`. On an axis-aligned box mesh the two centroids share
    // their transverse coordinates bit for bit, so the transverse residual is
    // identically zero — *provided* the one floating-point step in the expression
    // is also exact. That step is `|A n̂| = sqrt(A·A)`, which is exact exactly
    // when `A` is a power of two: `n³` cells on `[0,1]³` with `n` a power of two
    // gives face areas `4^-k`, hence a bit-exact `n̂` and a bit-exact zero.
    for n in [2usize, 4, 8, 16] {
        for ng in [1usize, 2] {
            let mesh = structured(n, ng, false);
            let (worst, n_faces) = worst_non_orthogonality(&mesh);
            assert!(n_faces > 0, "no faces emitted");
            assert_eq!(
                worst, 0.0,
                "n={n} ng={ng}: an orthogonal mesh must give exactly 0 over all \
                 {n_faces} faces, got {worst:.3e}"
            );
        }
    }
    // The same statement on the 2:1 fixture's same-level faces is gated in
    // `non_orthogonality_is_sqrt2_over_3_on_a_two_to_one_refinement_face`.
}

#[test]
fn non_orthogonality_is_zero_to_round_off_on_any_box_mesh() {
    // When the face area is *not* a power of two, `sqrt(A·A)` is not bit-exactly
    // `A`, so `n̂` is off by an ulp and a relative-`O(ε)` sliver of the **normal**
    // component leaks into the transverse residual. The result is a tiny non-zero
    // whose size is set by `|Δx|/|n̂·Δx| · ε`, not by any mesh skewness: it does
    // not shrink or grow under refinement and it is not a quality signal.
    //
    // `1e-15` is the band `examples/bench_mesh_operators` pre-registered for
    // `nonorth_flat` before its first production run, and it measured `2.098e-16`
    // worst over eighteen cases. This gate is that band, applied to the meshes
    // that exercise it.
    for stretch in [false, true] {
        for n in [3usize, 5, 7, 12, 24] {
            for ng in [1usize, 2] {
                let mesh = structured(n, ng, stretch);
                let (worst, n_faces) = worst_non_orthogonality(&mesh);
                assert!(n_faces > 0);
                assert!(
                    worst <= 1e-15,
                    "stretch={stretch} n={n} ng={ng}: {worst:.3e} over {n_faces} faces \
                     exceeds the 1e-15 round-off band"
                );
            }
        }
    }
}

#[test]
fn non_orthogonality_matches_a_hand_computed_value_on_a_skewed_pair() {
    // Two cells, one face, all three inputs chosen so the answer is exact in
    // binary: centroids 8 apart along x and 6 apart along y, with the face normal
    // along +x. The ignored transverse fraction is |(0,6,0)| / 8 = 0.75.
    let mesh = TwoCellMesh {
        centroids: [[0.0, 0.0, 0.0], [8.0, 6.0, 0.0]],
        area_normal: [4.0, 0.0, 0.0],
        volume: 1.0,
        halo: HaloPlan::default(),
        geom_rev: GeometryRevisionCounter::new(),
    };
    let mut got = Vec::new();
    mesh.for_each_face(&mut |f| got.push(non_orthogonality(&mesh, f)));
    assert_eq!(got, vec![0.75], "|Dx_t| / (n.Dx) = 6/8 exactly");

    // The same pair with the normal reversed: the ratio is a magnitude, so it is
    // orientation-independent and must come out identical, not negated.
    let flipped = TwoCellMesh {
        centroids: [[8.0, 6.0, 0.0], [0.0, 0.0, 0.0]],
        area_normal: [-4.0, 0.0, 0.0],
        volume: 1.0,
        halo: HaloPlan::default(),
        geom_rev: GeometryRevisionCounter::new(),
    };
    let mut got = Vec::new();
    flipped.for_each_face(&mut |f| got.push(non_orthogonality(&flipped, f)));
    assert_eq!(got, vec![0.75]);

    // Skew on *two* transverse axes at once, where a per-axis implementation that
    // forgot to accumulate would read 3/8 instead: |(0,3,4)| / 8 = 5/8.
    let two_axis = TwoCellMesh {
        centroids: [[0.0, 0.0, 0.0], [8.0, 3.0, 4.0]],
        area_normal: [4.0, 0.0, 0.0],
        volume: 1.0,
        halo: HaloPlan::default(),
        geom_rev: GeometryRevisionCounter::new(),
    };
    let mut got = Vec::new();
    two_axis.for_each_face(&mut |f| got.push(non_orthogonality(&two_axis, f)));
    assert_eq!(got, vec![0.625], "|(0,3,4)| / 8 = 5/8 exactly");
}

#[test]
fn non_orthogonality_is_sqrt2_over_3_on_a_two_to_one_refinement_face() {
    let mesh = TwoLevelMesh::new();
    let mut jump = Vec::new();
    let mut flat = 0.0f64;
    mesh.for_each_face(&mut |f| {
        let v = non_orthogonality(&mesh, f);
        if mesh.is_jump_face(f) {
            jump.push(v);
        } else {
            flat = flat.max(v);
        }
    });
    assert_eq!(jump.len(), 4, "a 2:1 face is four sub-faces");
    assert_eq!(
        flat, 0.0,
        "every same-level face must still be exactly orthogonal"
    );
    let want = 2.0f64.sqrt() / 3.0;
    for v in jump {
        assert!(
            (v - want).abs() < 1e-15,
            "2:1 face non-orthogonality {v:.17e}, hand-computed sqrt(2)/3 = {want:.17e}"
        );
    }
}

// ═════════════════════════════ the adaptive mesh ═════════════════════════════

#[test]
fn face_divergence_is_exact_for_a_quadratic_flux_across_a_two_to_one_interface() {
    let mesh = TwoLevelMesh::new();
    let d = face_divergence(&mesh, |f| extensive(f_quad(f.centroid), f.area_normal));
    let (e, c) = worst(&mesh, &d, div_f_quad);
    // Exact even at the jump: `F·n` is constant on each side, so the coarse
    // cell's four sub-faces are a composite midpoint rule on a constant — which
    // gates the sub-face area partition (4 x A/4 = A) and the two-sided scatter.
    assert!(
        e < 1e-13,
        "a 2:1 interface must not break the exactness of F = [x^2,y^2,z^2]: \
         worst |err| = {e:.3e} at cell {c}"
    );
}

#[test]
fn two_point_laplacian_matches_the_hand_evaluated_stencil_at_a_two_to_one_interface() {
    let mesh = TwoLevelMesh::new();
    let u = seed(&mesh, |x| x[0] * x[0]);
    let l = two_point_laplacian(&mesh, &u);

    // Hand evaluation, for `u = x^2` on the geometry `TwoLevelMesh::new` builds.
    //
    // Coarse cell 0: centre (0.5, 0.5, 0.5), size 1, V = 1. Its y- and z-faces
    // see no x-variation, so they contribute 0; so does its x-low boundary face
    // (ghost at x = -0.5 has u = 0.25, the same as the cell). Its x-high side is
    // four sub-faces of area 1/4 to fine centres at x = 1.25:
    //     g = (1.25^2 - 0.5^2) / (1.25 - 0.5) = 1.3125 / 0.75 = 1.75
    //     acc = 4 x (1/4) x 1.75 = 1.75,  L = 1.75 / 1 = 1.75
    assert_eq!(
        l[0], 1.75,
        "coarse cell: hand-evaluated 1.75, exact Laplacian 2"
    );

    // Fine cell at (1.25, 0.25, 0.25), size 1/2, V = 1/8. It is the `other` of one
    // jump sub-face (-(1/4) x 1.75 = -0.4375) and the owner of one same-level face
    // to (1.75, 0.25, 0.25):
    //     g = (1.75^2 - 1.25^2) / 0.5 = 1.5 / 0.5 = 3,  +(1/4) x 3 = 0.75
    //     acc = 0.3125,  L = 0.3125 / 0.125 = 2.5
    let fine = fine_index([0, 0, 0]);
    assert_eq!(
        l[fine], 2.5,
        "fine cell at the jump: hand-evaluated 2.5, exact 2"
    );

    // A fine cell one layer away from the jump, where the stencil is uniform and
    // the operator is therefore exact. (Its x-high face is a boundary face whose
    // ghost continues the fine width, so the telescoping argument holds.)
    let away = fine_index([1, 0, 0]);
    assert!(
        (l[away] - 2.0).abs() < 1e-13,
        "away from the jump the fine stencil is uniform and must give exactly 2, got {}",
        l[away]
    );
}

// ─────────────────────── the two hand-built test meshes ───────────────────────

/// Two cells and one face, with the geometry supplied verbatim.
///
/// The point of it is that [`non_orthogonality`] reads exactly three things — two
/// centroids and one `area_normal` — so a mesh that supplies those three and
/// nothing else makes the hand-computed value unambiguous. Everything else on
/// [`FvMesh`] is stubbed.
struct TwoCellMesh {
    centroids: [Vec3; 2],
    area_normal: Vec3,
    volume: f64,
    halo: HaloPlan,
    /// Immutable once built: taken once at construction, never bumped.
    geom_rev: GeometryRevisionCounter,
}

impl FvMesh for TwoCellMesh {
    fn n_local_cells(&self) -> usize {
        2
    }
    fn n_cells_total(&self) -> usize {
        2
    }
    fn is_local_cell(&self, c: usize) -> bool {
        c < 2
    }
    fn cell_volume(&self, _c: usize) -> f64 {
        self.volume
    }
    fn cell_centroid(&self, c: usize) -> Vec3 {
        self.centroids[c]
    }
    fn for_each_face(&self, f: &mut dyn FnMut(&Face)) {
        f(&Face {
            owner: 0,
            other: 1,
            area_normal: self.area_normal,
            centroid: [
                0.5 * (self.centroids[0][0] + self.centroids[1][0]),
                0.5 * (self.centroids[0][1] + self.centroids[1][1]),
                0.5 * (self.centroids[0][2] + self.centroids[1][2]),
            ],
            patch: None,
        });
    }
    fn halo_plan(&self) -> &HaloPlan {
        &self.halo
    }
    fn geometry_revision(&self) -> GeometryRevision {
        self.geom_rev.get()
    }
}

/// The smallest mesh with a real 2:1 refinement interface: **one** coarse cell of
/// width 1 on `[0,1]³`, and `2×2×2` fine cells of width 1/2 on `[1,2] × [0,1]²`.
///
/// Nine owned cells, plus one boundary ghost per physical-boundary face so that
/// every owned cell has a *closed* surface — without which the divergence
/// theorem argument the exactness gate rests on would not apply, and the gate
/// would be testing an incomplete sum. A ghost's centroid is the owner's centroid
/// reflected one full owner-width outward, which is what [`UniformMesh`] does and
/// what makes the `u = x²` arithmetic above come out exact at the boundary.
///
/// Geometry, with `dc = 1`:
///
/// ```text
///   x=0        x=1                 x=2
///    +----------+---------+---------+
///    |          |  fine   |  fine   |     the 2:1 interface at x = 1 is four
///    |  coarse  +---------+---------+     sub-faces, each 1/2 x 1/2, each
///    |  1 x 1   |  fine   |  fine   |     joining cell 0 to a fine leaf whose
///    +----------+---------+---------+     centre is offset (0, +-1/4, +-1/4)
/// ```
///
/// All coordinates are multiples of 1/4, so every centroid, area and volume is
/// exact in binary and every assertion against it can be an `==`.
struct TwoLevelMesh {
    /// `[coarse, 8 fine..., ghosts...]`.
    centroid: Vec<Vec3>,
    /// Per-cell volume, same indexing.
    volume: Vec<f64>,
    /// `(owner, other, area_normal, centroid, patch)` for every face.
    faces: Vec<Face>,
    /// Refinement level per cell, for [`TwoLevelMesh::is_jump_face`].
    level: Vec<u8>,
    /// Owned cell count (the ghosts follow them in storage).
    n_owned: usize,
    halo: HaloPlan,
    /// Immutable once built: taken once at construction, never bumped.
    geom_rev: GeometryRevisionCounter,
}

/// Storage index of the fine leaf at integer offset `[i, j, k]`, each `< 2`.
/// Cell `0` is the coarse cell, so the fine block starts at `1`.
fn fine_index(ijk: [usize; 3]) -> usize {
    1 + ijk[0] + 2 * ijk[1] + 4 * ijk[2]
}

impl TwoLevelMesh {
    /// Whether the two cells a face joins sit at different refinement levels.
    fn is_jump_face(&self, f: &Face) -> bool {
        self.level[f.owner] != self.level[f.other]
    }

    fn new() -> Self {
        let mut m = TwoLevelMesh {
            centroid: Vec::new(),
            volume: Vec::new(),
            faces: Vec::new(),
            level: Vec::new(),
            n_owned: 9,
            halo: HaloPlan::default(),
            geom_rev: GeometryRevisionCounter::new(),
        };
        // Cell 0: the coarse cell. Cells 1..9: the fine leaves, in the order
        // `fine_index` defines.
        m.centroid.push([0.5, 0.5, 0.5]);
        m.volume.push(1.0);
        m.level.push(0);
        // The eight fine leaves, pushed in the order `fine_index` defines (i
        // fastest), so that storage index and integer offset agree.
        let mut fine = [[0.0f64; 3]; 8];
        for k in 0..2usize {
            for j in 0..2usize {
                for i in 0..2usize {
                    fine[fine_index([i, j, k]) - 1] = [
                        1.25 + 0.5 * i as f64,
                        0.25 + 0.5 * j as f64,
                        0.25 + 0.5 * k as f64,
                    ];
                }
            }
        }
        for c in fine {
            m.centroid.push(c);
            m.volume.push(0.125);
            m.level.push(1);
        }

        // ---- faces ----
        //
        // A closure that appends a face and, when `patch` is set, first allocates
        // the boundary ghost it points at: centroid = owner reflected one owner
        // width outward along the face normal, volume = the owner's.
        let push = |m: &mut TwoLevelMesh,
                    owner: usize,
                    other: Option<usize>,
                    axis: usize,
                    hi: bool,
                    area: f64,
                    centroid: Vec3,
                    patch: Option<u32>| {
            let mut an = [0.0f64; 3];
            an[axis] = if hi { area } else { -area };
            let other = match other {
                Some(o) => o,
                None => {
                    // Reflect the owner's centroid through the face: the ghost
                    // sits one full owner-width outside, which is what
                    // `UniformMesh` does and what makes the `u = x^2` gate exact
                    // at a boundary.
                    let mut g = m.centroid[owner];
                    g[axis] += 2.0 * (centroid[axis] - g[axis]);
                    let idx = m.centroid.len();
                    m.centroid.push(g);
                    m.volume.push(m.volume[owner]);
                    m.level.push(m.level[owner]);
                    idx
                }
            };
            m.faces.push(Face {
                owner,
                other,
                area_normal: an,
                centroid,
                patch,
            });
        };

        // Coarse cell: five boundary faces (x-low, y-low, y-high, z-low, z-high).
        for (axis, hi) in [
            (0usize, false),
            (1, false),
            (1, true),
            (2, false),
            (2, true),
        ] {
            let mut cen = [0.5, 0.5, 0.5];
            cen[axis] = if hi { 1.0 } else { 0.0 };
            let side: u32 = (axis as u32) * 2 + u32::from(hi);
            push(&mut m, 0, None, axis, hi, 1.0, cen, Some(side));
        }
        // The 2:1 interface: four sub-faces, coarse as owner.
        for k in 0..2 {
            for j in 0..2 {
                let fi = fine_index([0, j, k]);
                let cen = [1.0, 0.25 + 0.5 * j as f64, 0.25 + 0.5 * k as f64];
                push(&mut m, 0, Some(fi), 0, true, 0.25, cen, None);
            }
        }
        // Fine-fine interior faces, and the fine block's own boundary faces.
        for k in 0..2usize {
            for j in 0..2usize {
                for i in 0..2usize {
                    let c = fine_index([i, j, k]);
                    let cc = m.centroid[c];
                    for axis in 0..3usize {
                        let idx = [i, j, k][axis];
                        // Only emit the `hi` side of each cell, so every interior
                        // face is emitted exactly once; the `lo` side is either
                        // the neighbour's `hi` face, the 2:1 interface (already
                        // emitted) or a boundary face, handled below.
                        let mut cen = cc;
                        cen[axis] += 0.25;
                        if idx == 1 {
                            let side: u32 = (axis as u32) * 2 + 1;
                            push(&mut m, c, None, axis, true, 0.25, cen, Some(side));
                        } else {
                            let mut n = [i, j, k];
                            n[axis] = 1;
                            let o = fine_index(n);
                            push(&mut m, c, Some(o), axis, true, 0.25, cen, None);
                        }
                        // The `lo` side is a boundary face only on the y/z low
                        // walls (x-low is the 2:1 interface or a fine-fine face).
                        if idx == 0 && axis != 0 {
                            let mut cen = cc;
                            cen[axis] -= 0.25;
                            let side: u32 = (axis as u32) * 2;
                            push(&mut m, c, None, axis, false, 0.25, cen, Some(side));
                        }
                    }
                }
            }
        }
        m
    }
}

impl FvMesh for TwoLevelMesh {
    fn n_local_cells(&self) -> usize {
        self.n_owned
    }
    fn n_cells_total(&self) -> usize {
        self.centroid.len()
    }
    fn is_local_cell(&self, c: usize) -> bool {
        c < self.n_owned
    }
    fn cell_volume(&self, c: usize) -> f64 {
        self.volume[c]
    }
    fn cell_centroid(&self, c: usize) -> Vec3 {
        self.centroid[c]
    }
    fn for_each_face(&self, f: &mut dyn FnMut(&Face)) {
        for face in &self.faces {
            f(face);
        }
    }
    fn halo_plan(&self) -> &HaloPlan {
        &self.halo
    }
    fn geometry_revision(&self) -> GeometryRevision {
        self.geom_rev.get()
    }
}

/// The fixture is only credible if its geometry is actually closed and actually
/// 2:1, so that is gated too rather than assumed.
#[test]
fn the_two_level_fixture_is_a_closed_two_to_one_mesh() {
    let mesh = TwoLevelMesh::new();
    assert_eq!(mesh.n_local_cells(), 9, "1 coarse + 8 fine");

    // Every owned cell's face-area vectors must sum to zero: that is what "closed
    // surface" means, and it is the premise of the divergence-theorem exactness
    // argument the gates above use.
    let mut sum = vec![[0.0f64; 3]; mesh.n_cells_total()];
    let mut n_faces = 0usize;
    let mut n_jump = 0usize;
    mesh.for_each_face(&mut |f| {
        n_faces += 1;
        if mesh.is_jump_face(f) {
            n_jump += 1;
        }
        for a in 0..3 {
            sum[f.owner][a] += f.area_normal[a];
            sum[f.other][a] -= f.area_normal[a];
        }
    });
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            for a in 0..3 {
                assert_eq!(
                    sum[c][a], 0.0,
                    "cell {c} axis {a} does not close: {}",
                    sum[c][a]
                );
            }
        }
    }
    assert_eq!(n_jump, 4, "the 2:1 interface is four sub-faces");

    // And the volumes must tile the domain exactly.
    let vol: f64 = (0..mesh.n_cells_total())
        .filter(|c| mesh.is_local_cell(*c))
        .map(|c| mesh.cell_volume(c))
        .sum();
    assert_eq!(vol, 2.0, "[0,2] x [0,1]^2 has volume 2");
    assert!(n_faces > 0);
}

/// The fixture implements **only** [`FvMesh`] — not `AdaptiveMesh`, not
/// `StructuredMesh` — and every gate above runs on it. That is the promotion's
/// actual claim: these operators need `for_each_face`, `cell_volume` and
/// `cell_centroid` and nothing else, so a tier can hand them any mesh it has,
/// including one that never announces it is adaptive. This test is here so that
/// claim breaks a build rather than a reviewer's assumption.
#[test]
fn the_operators_need_nothing_beyond_the_fv_mesh_trait_object() {
    fn through_a_trait_object(m: &dyn FvMesh) -> (usize, usize) {
        let d = face_divergence(m, |f| f.area_normal[0]);
        let l = two_point_laplacian(m, &vec![0.0; m.n_cells_total()]);
        (d.len(), l.len())
    }
    let mesh = TwoLevelMesh::new();
    let n = mesh.n_cells_total();
    assert_eq!(through_a_trait_object(&mesh), (n, n));
}
