//! `bench_conduction_transient` — FIELD's **transient** verification gate.
//!
//! # Why this exists
//!
//! Every numerical entry in `examples/VERIFICATION.md` before this one is either
//! steady (`fem_poisson`'s Poisson solve, `matrixfree_laplacian`'s operator
//! seam), an algebraic identity (transfer conservation, restriction adjointness),
//! or a reproducibility digest of an *advection* step. FIELD had **no** entry in
//! which a time-dependent diffusion problem was run on its mesh and compared to a
//! closed-form solution. The re-entry north star needs exactly that: a coupled
//! TPS material-response solve is a transient conduction problem on a stretched,
//! adaptively-refined mesh, and the substrate identities it rides on — halo
//! exchange, the stretched second-difference stencil, AMR restriction — had only
//! ever been gated in a steady or purely algebraic setting.
//!
//! # Second consumers
//!
//! The identities verified here are being built for two consumers beyond CFD, and
//! both are named in `README.md` and in `examples/VERIFICATION.md`:
//!
//! - the future **TPS material-response / conjugate-heat-transfer solver** —
//!   in-depth conduction in a charring ablator, coupled to the gas-side solution
//!   at the wall. Its interior operator *is* the operator gated here;
//! - **`dev_field_fem`**, which discretizes the same `∇·(k∇T)` operator by a
//!   different route (element/DOF-centric rather than control-volume/face-
//!   centric) and so needs the same analytic cases as its own reference.
//!
//! # What is verified, and what is only measured
//!
//! Run `mode list` for the inventory. In outline:
//!
//! | mode | tier | gate |
//! |---|---|---|
//! | `selfcheck` | *Exact identity* (closed form vs. the PDE) | each analytic form satisfies `T_t = α∇²T` + its BC/IC to the difference stencil's own truncation |
//! | `case-a` | *Analytic solution* | L2 vs. `erfc` cell averages at 3 times, fitted spatial order, explicit non-contamination check |
//! | `case-b` | *Analytic solution* | L2 vs. the eigenfunction series, with a rigorous truncation bound ≥ 100× below the band |
//! | `case-c` | *Analytic solution* | 3-D product mode on a **stretched** mesh, uniform control alongside |
//! | `time-ladder` | *Self-convergence* | temporal order at fixed grid against a 128×-smaller-`dt` reference |
//! | `maxprinciple` | *Exact identity* | no overshoot at and just inside `dt = 1/max D_c`, with a deliberately-unstable negative control |
//! | `enthalpy` | *Exact identity* | `Σ V_c T_c` conserved to round-off on the insulated variant |
//! | `amr` | *Exact identity* + *Self-convergence* | restriction of a transient field: `R(P(x)) = x`, integral behaviour, per-level L2 |
//! | `ranks` | *Decomposition invariance* | 1/2/4/8 ranks ⇒ the same field digest |
//!
//! The stepper is written **entirely inside this example** ([`stepper`]); nothing
//! was added to `field` `src/`.

mod analytic;
mod jsonout;
mod specfun;
mod stepper;

use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use field_core::prelude::*;
use field_core::uniform::{factor_decomposition, rank_position};
use field_core::{halo_exchange_forward_all, HaloTopology, MeshHierarchy};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend, SendRecvOp};

use jsonout::{fit_order, pairwise_orders, J};
use stepper::{
    copy_interior, euler_step, fill_boundary_ghosts, local_enthalpy, local_extremes, max_diagonal,
    spacing_deviation, stretched_edges, Bc, Geom,
};

/// The temperature field. One `#[forward]` column: owner → ghost, overwrite —
/// which is all a 7-point explicit stencil with `ng = 1` needs, so the face-only
/// [`HaloTopology`] is sufficient and no diagonal ghost is ever read.
#[derive(FieldData, Default)]
struct Temperature {
    #[forward]
    t: Vec<f64>,
}

// ───────────────────────── serial comm backend ─────────────────────────

/// A single-rank [`CommBackend`] so every serial mode runs under a bare
/// `cargo run` with no MPI launcher, while still going through the *same*
/// `halo_exchange_forward_all` call the multi-rank path takes. A serial
/// `UniformMesh` has an empty [`HaloPlan`], so no point-to-point method is ever
/// reached; they are `unreachable!` on purpose, so a latent assumption that this
/// backend can actually move data would abort rather than silently no-op.
struct SerialComm;

impl CommBackend for SerialComm {
    fn rank(&self) -> i32 {
        0
    }
    fn size(&self) -> i32 {
        1
    }
    fn processor_decomposition(&self) -> [i32; 3] {
        [1, 1, 1]
    }
    fn processor_position(&self) -> [i32; 3] {
        [0, 0, 0]
    }
    fn set_processor_grid(&mut self, _decomp: [i32; 3], _position: [i32; 3]) {}
    fn all_reduce_sum_f64(&self, local: f64) -> f64 {
        local
    }
    fn all_reduce_min_f64(&self, local: f64) -> f64 {
        local
    }
    fn barrier(&self) {}
    fn send_f64(&self, _dest: i32, _buf: &[f64]) {
        unreachable!("SerialComm has no peer to send to");
    }
    fn recv_f64(&self, _source: i32) -> Vec<f64> {
        unreachable!("SerialComm has no peer to receive from");
    }
    fn recv_f64_any(&self) -> Vec<f64> {
        unreachable!("SerialComm has no peer to receive from");
    }
    fn sendrecv_f64(&self, _dest: i32, _send: &[f64], _source: i32) -> Vec<f64> {
        unreachable!("SerialComm has no peer to exchange with");
    }
    fn sendrecv_f64_into(&self, _dest: i32, _send: &[f64], _source: i32, _recv: &mut [f64]) {
        unreachable!("SerialComm has no peer to exchange with");
    }
    fn sendrecv_batch_f64_into(&self, _ops: &mut [SendRecvOp<'_>]) {
        unreachable!("SerialComm has no peer to exchange with");
    }
}

// ───────────────────────── the problem definitions ─────────────────────────

/// Thermal diffusivity used by every case. Normalised to 1 so the analytic
/// solutions carry no dimensional constant; `α` enters the stepper and the
/// closed forms through the same variable, so a wrong `α` cancels nowhere.
const ALPHA: f64 = 1.0;

/// `g`'s amplitude for the stretched meshes: `A = 0.6` ⇒ cell-width ratio
/// `(1+A)/(1-A) = 4` across each stretched axis. Chosen large enough that
/// stretching is genuinely exercised rather than a perturbation.
const STRETCH_AMP: f64 = 0.6;

/// Build a config for a 1-D-in-`x` problem (`ny = nz = 1`, adiabatic in `y`/`z`).
fn cfg_1d(nx: usize, len: f64) -> UniformMeshConfig {
    UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [len, 1.0, 1.0],
        y_edges: None,
        z_edges: None,
    }
}

/// Build a cubic 3-D config, optionally stretched in `y` and `z`.
///
/// `UniformMesh` stretches `y` and `z` only — `x` carries a single `dx` — so the
/// stretched cases exercise two of three axes and the third is the built-in
/// uniform control inside the same run.
fn cfg_3d(n: usize, len: f64, amp: f64) -> UniformMeshConfig {
    let edges = if amp == 0.0 {
        None
    } else {
        Some(stretched_edges(n, 0.0, len, amp))
    };
    UniformMeshConfig {
        nx: n,
        ny: n,
        nz: n,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [len; 3],
        y_edges: edges.clone(),
        z_edges: edges,
    }
}

/// `[XLo, XHi, YLo, YHi, ZLo, ZHi]` all Dirichlet at `v`.
fn bc_all_dirichlet(v: f64) -> [Bc; 6] {
    [Bc::Dirichlet(v); 6]
}

/// All six sides insulated.
fn bc_all_adiabatic() -> [Bc; 6] {
    [Bc::Adiabatic; 6]
}

// ───────────────────────── the driver ─────────────────────────

/// Everything one serial case needs: a mesh, its geometry oracle, a registry
/// holding the temperature field, and a scratch buffer.
struct Solve {
    mesh: UniformMesh,
    geom: Geom,
    reg: FieldRegistry,
    scratch: Vec<f64>,
}

impl Solve {
    fn new_serial(cfg: &UniformMeshConfig, bc: [Bc; 6]) -> Solve {
        let mesh = UniformMesh::from_config_with(cfg, HaloTopology::FaceOnly);
        let geom = Geom::new(cfg, [0, 0, 0], bc);
        Solve::wrap(mesh, geom)
    }

    fn wrap(mesh: UniformMesh, geom: Geom) -> Solve {
        let n = mesh.n_cells_total();
        let mut reg = FieldRegistry::new();
        reg.register(Temperature { t: vec![0.0; n] });
        reg.resize_all(n);
        Solve {
            mesh,
            geom,
            reg,
            scratch: vec![0.0; n],
        }
    }

    /// Set the interior from a closure of the cell's global `(lo, hi)` box, so an
    /// initial condition can be a **cell average** rather than a point value.
    fn init<F: Fn([f64; 3], [f64; 3]) -> f64>(&self, f: F) {
        let ng = self.mesh.n_ghost();
        let dims = self.mesh.dims();
        let mut fld = self.reg.expect_mut::<Temperature>("Temperature");
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let loc = [i, j, k];
                    let mut lo = [0.0; 3];
                    let mut hi = [0.0; 3];
                    for a in 0..3 {
                        let g = self.geom.global_index(a, loc[a] + ng, ng);
                        let (l, h) = self.geom.cell_span(a, g);
                        lo[a] = l;
                        hi[a] = h;
                    }
                    fld.t[self.mesh.idx_raw(i + ng, j + ng, k + ng)] = f(lo, hi);
                }
            }
        }
    }

    /// Advance `nsteps` forward-Euler steps, calling `watch(step, &t)` after each
    /// one (used by the maximum-principle mode to see every intermediate state).
    fn advance<W: FnMut(usize, &UniformMesh, &[f64])>(
        &mut self,
        dt: f64,
        nsteps: usize,
        comm: &dyn CommBackend,
        mut watch: W,
    ) {
        for s in 0..nsteps {
            halo_exchange_forward_all(self.mesh.halo_plan(), &self.reg, comm);
            let mut fld = self.reg.expect_mut::<Temperature>("Temperature");
            fill_boundary_ghosts(&self.mesh, &self.geom, &mut fld.t);
            euler_step(&self.mesh, &self.geom, ALPHA, dt, &fld.t, &mut self.scratch);
            copy_interior(&self.mesh, &self.scratch, &mut fld.t);
            watch(s + 1, &self.mesh, &fld.t);
        }
    }

    /// Min/max of the current field over owned cells.
    fn extremes(&self) -> (f64, f64) {
        let fld = self.reg.expect::<Temperature>("Temperature");
        local_extremes(&self.mesh, &fld.t)
    }

    /// `Σ V_c T_c` of the current field over owned cells.
    fn enthalpy(&self) -> f64 {
        let fld = self.reg.expect::<Temperature>("Temperature");
        local_enthalpy(&self.mesh, &fld.t)
    }

    /// Volume-weighted L2 and L∞ of `T - reference(cell box)` over owned cells.
    fn error_norms<F: Fn([f64; 3], [f64; 3]) -> f64>(&self, reference: F) -> (f64, f64) {
        let ng = self.mesh.n_ghost();
        let dims = self.mesh.dims();
        let fld = self.reg.expect::<Temperature>("Temperature");
        let mut num = 0.0f64;
        let mut vol = 0.0f64;
        let mut linf = 0.0f64;
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let loc = [i, j, k];
                    let mut lo = [0.0; 3];
                    let mut hi = [0.0; 3];
                    for a in 0..3 {
                        let g = self.geom.global_index(a, loc[a] + ng, ng);
                        let (l, h) = self.geom.cell_span(a, g);
                        lo[a] = l;
                        hi[a] = h;
                    }
                    let c = self.mesh.idx_raw(i + ng, j + ng, k + ng);
                    let e = fld.t[c] - reference(lo, hi);
                    let v = self.mesh.cell_volume(c);
                    num += v * e * e;
                    vol += v;
                    linf = linf.max(e.abs());
                }
            }
        }
        ((num / vol).sqrt(), linf)
    }

    /// Volume-weighted L2 / L-infinity of an **interior-ordered** field (as
    /// produced by [`Solve::snapshot`]) against a cell-box reference. Used for
    /// the Richardson-extrapolated field, which does not live in the registry.
    fn error_norms_of<F: Fn([f64; 3], [f64; 3]) -> f64>(
        &self,
        field: &[f64],
        reference: F,
    ) -> (f64, f64) {
        let ng = self.mesh.n_ghost();
        let dims = self.mesh.dims();
        assert_eq!(field.len(), dims.iter().product::<usize>(), "field length");
        let mut num = 0.0f64;
        let mut vol = 0.0f64;
        let mut linf = 0.0f64;
        let mut p = 0usize;
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let loc = [i, j, k];
                    let mut lo = [0.0; 3];
                    let mut hi = [0.0; 3];
                    for a in 0..3 {
                        let g = self.geom.global_index(a, loc[a] + ng, ng);
                        let (l, h) = self.geom.cell_span(a, g);
                        lo[a] = l;
                        hi[a] = h;
                    }
                    let c = self.mesh.idx_raw(i + ng, j + ng, k + ng);
                    let e = field[p] - reference(lo, hi);
                    p += 1;
                    let v = self.mesh.cell_volume(c);
                    num += v * e * e;
                    vol += v;
                    linf = linf.max(e.abs());
                }
            }
        }
        ((num / vol).sqrt(), linf)
    }

    /// A copy of the interior field in global index order.
    fn snapshot(&self) -> Vec<f64> {
        let ng = self.mesh.n_ghost();
        let dims = self.mesh.dims();
        let fld = self.reg.expect::<Temperature>("Temperature");
        let mut out = Vec::with_capacity(dims.iter().product());
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    out.push(fld.t[self.mesh.idx_raw(i + ng, j + ng, k + ng)]);
                }
            }
        }
        out
    }
}

/// Choose `dt` so that `n` equal steps land exactly on `t_end`, with
/// `dt <= frac / max D_c`.
fn pick_dt(solve: &Solve, t_end: f64, frac: f64) -> (f64, usize) {
    let dmax = max_diagonal(&solve.mesh, &solve.geom, ALPHA);
    let dt_cap = frac / dmax;
    let n = (t_end / dt_cap).ceil().max(1.0) as usize;
    (t_end / n as f64, n)
}

/// Coefficient in the `dt <= BETA h³` rule used by the spatial ladder of case
/// (c). Chosen so the `h³` bound, not the stability bound, is the active one on
/// **every** rung of both the uniform and the stretched ladder — see `dt_bound`
/// in `data/case_c_product_3d.json`, which records which bound bound.
const TEMPORAL_BETA: f64 = 0.1;

/// Choose `dt` for a *spatial* ladder so the temporal error is provably
/// subdominant: `dt <= min(frac / max D_c, BETA h³)`.
///
/// **Why this is necessary, and it is not a convenience.** With `dt ∝ h²` (the
/// stability scaling), forward Euler's temporal error is `O(h²)` — the *same*
/// order as the spatial error — and for case (c) it has the **opposite sign**:
/// the discrete Laplacian under-estimates the eigenvalue `λ`, while forward
/// Euler's amplification `(1 - dtλ_h)^n` over-shoots `exp(-λ_h t)`. On a single
/// separable mode the two cancel systematically, and the ladder reports a
/// *fitted order of 4.53* (measured, with `dt = 0.5/max D_c`: L2 of 6.39e-5,
/// 3.67e-6, 5.71e-7, 1.11e-7 at n = 8, 16, 24, 32). That number is real but it
/// is not the spatial order of the stencil, and gating on it would be gating on
/// a cancellation.
///
/// Pushing `dt` to `O(h³)` makes the temporal term `O(h³)`, subdominant by a
/// factor `~0.1 h` relative to the spatial term, so what the fit measures is the
/// spatial order. Returns `(dt, nsteps, bound_name)`.
fn pick_dt_spatial(solve: &Solve, t_end: f64, frac: f64, h_nom: f64) -> (f64, usize, &'static str) {
    let dmax = max_diagonal(&solve.mesh, &solve.geom, ALPHA);
    let stab = frac / dmax;
    let cubic = TEMPORAL_BETA * h_nom * h_nom * h_nom;
    let (cap, which) = if cubic <= stab {
        (cubic, "h3")
    } else {
        (stab, "stability")
    };
    let n = (t_end / cap).ceil().max(1.0) as usize;
    (t_end / n as f64, n, which)
}

/// Richardson extrapolation in time: eliminate the `O(dt)` term of a
/// first-order integrator from two runs of the *same* grid.
///
/// `T(dt) = T_sd + C dt + O(dt²)` and `T(dt/4) = T_sd + C dt/4 + O(dt²)`, so
/// `(4 T(dt/4) − T(dt)) / 3 = T_sd + O(dt²)`, where `T_sd` is the solution of the
/// **semi-discrete** system — i.e. the field whose error against the analytic
/// solution is the *spatial* error alone.
///
/// This is why both the fully discrete order (at fixed `σ = dt α / h²`) and the
/// isolated spatial order can be reported from one ladder, without having to
/// push `dt` to `O(h³)` — which is affordable in 3-D at small `n` (see
/// [`pick_dt_spatial`]) and is not affordable at `nx = 1024`.
fn richardson_dt(at_dt: &[f64], at_quarter_dt: &[f64]) -> Vec<f64> {
    assert_eq!(at_dt.len(), at_quarter_dt.len());
    at_dt
        .iter()
        .zip(at_quarter_dt)
        .map(|(&a, &b)| (4.0 * b - a) / 3.0)
        .collect()
}

/// FNV-1a over the little-endian IEEE-754 bytes — the same digest
/// `bench_halo_partition` uses, so the two benches' rank ladders are comparable.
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

// ───────────────────────── mode: selfcheck ─────────────────────────

/// 4th-order central first derivative.
fn d1(f: &dyn Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

/// 4th-order central second derivative.
fn d2(f: &dyn Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 16.0 * f(x + h) - 30.0 * f(x) + 16.0 * f(x - h) - f(x - 2.0 * h))
        / (12.0 * h * h)
}

/// Verify each closed form against the PDE, its boundary conditions and its
/// initial condition, by numerical differentiation.
///
/// This is what stands in for the page citation that could not be obtained (see
/// `README.md` § "Provenance of the analytic solutions"). A misremembered
/// constant — `4/π` wrong, the even harmonics included, `2√(αt)` written as
/// `√(αt)` — produces an `O(1)` PDE residual here, so the gate is sharp against
/// exactly the failure mode "taken from memory" risks.
///
/// The band is `1e-6` relative rather than `1e-14` because the reference is a
/// *finite difference*: with step `h = 3e-3` the 4th-order stencil's own error is
/// `O(h⁴ f⁽⁶⁾) ≈ 1e-8` and its round-off is `O(ε/h²) ≈ 2e-11`. `1e-6` is two
/// decades of headroom over that and eight decades below a wrong constant.
fn mode_selfcheck() -> J {
    let h = 3.0e-3f64;
    let mut rows = Vec::new();
    let mut worst = 0.0f64;

    // (a) semi-infinite, erfc.
    {
        let (t_init, t_surf) = (0.0, 1.0);
        let samples_a: &[(f64, f64)] =
            &[(0.05, 0.002), (0.10, 0.004), (0.20, 0.008), (0.03, 0.008)];
        for &(x, t) in samples_a {
            let fx = |xx: f64| analytic::semi_infinite_point(xx, t, ALPHA, t_init, t_surf);
            let ft = |tt: f64| analytic::semi_infinite_point(x, tt, ALPHA, t_init, t_surf);
            // `t` is scaled so the time step is comparable to the x step in the
            // similarity variable; otherwise the t-difference is ill-conditioned.
            let ht = (h * h).min(t * 0.1);
            let res = d1(&ft, t, ht) - ALPHA * d2(&fx, x, h);
            let scale = (ALPHA * d2(&fx, x, h)).abs().max(1.0);
            let rel = res.abs() / scale;
            worst = worst.max(rel);
            rows.push(J::obj(vec![
                ("case", J::s("a_semi_infinite")),
                ("x", J::N(x)),
                ("t", J::N(t)),
                ("pde_residual_abs", J::N(res)),
                ("pde_residual_rel", J::N(rel)),
            ]));
        }
        // Surface condition and far field.
        let surf = analytic::semi_infinite_point(0.0, 0.004, ALPHA, t_init, t_surf);
        let far = analytic::semi_infinite_point(10.0, 0.004, ALPHA, t_init, t_surf);
        let early = analytic::semi_infinite_point(0.05, 1.0e-12, ALPHA, t_init, t_surf);
        rows.push(J::obj(vec![
            ("case", J::s("a_conditions")),
            ("surface_value", J::N(surf)),
            ("surface_target", J::N(t_surf)),
            ("far_field_value", J::N(far)),
            ("far_field_target", J::N(t_init)),
            ("t_to_zero_value", J::N(early)),
            ("t_to_zero_target", J::N(t_init)),
        ]));
        worst = worst
            .max((surf - t_surf).abs())
            .max((far - t_init).abs())
            .max((early - t_init).abs());
    }

    // (b) finite slab, eigenfunction series.
    {
        let (len, t_init, t_wall, tol) = (1.0, 1.0, 0.0, 1.0e-16);
        let samples_b: &[(f64, f64)] = &[(0.25, 0.02), (0.5, 0.02), (0.75, 0.005), (0.1, 0.05)];
        for &(x, t) in samples_b {
            let fx =
                |xx: f64| analytic::finite_slab_point(xx, t, ALPHA, len, t_init, t_wall, tol).0;
            let ft =
                |tt: f64| analytic::finite_slab_point(x, tt, ALPHA, len, t_init, t_wall, tol).0;
            let ht = (h * h).min(t * 0.1);
            let res = d1(&ft, t, ht) - ALPHA * d2(&fx, x, h);
            let scale = (ALPHA * d2(&fx, x, h)).abs().max(1.0);
            let rel = res.abs() / scale;
            worst = worst.max(rel);
            rows.push(J::obj(vec![
                ("case", J::s("b_finite_slab")),
                ("x", J::N(x)),
                ("t", J::N(t)),
                ("pde_residual_abs", J::N(res)),
                ("pde_residual_rel", J::N(rel)),
            ]));
        }
        let (w0, _) = analytic::finite_slab_point(0.0, 0.02, ALPHA, len, t_init, t_wall, tol);
        let (w1, _) = analytic::finite_slab_point(len, 0.02, ALPHA, len, t_init, t_wall, tol);
        let (mid, info) =
            analytic::finite_slab_point(0.5, 1.0e-8, ALPHA, len, t_init, t_wall, 1.0e-14);
        rows.push(J::obj(vec![
            ("case", J::s("b_conditions")),
            ("wall_lo_value", J::N(w0)),
            ("wall_hi_value", J::N(w1)),
            ("wall_target", J::N(t_wall)),
            ("t_to_zero_mid_value", J::N(mid)),
            ("t_to_zero_mid_target", J::N(t_init)),
            ("t_to_zero_n_max", J::I(info.n_max as i64)),
            ("t_to_zero_tail_bound", J::N(info.tail_bound)),
        ]));
        worst = worst.max((w0 - t_wall).abs()).max((w1 - t_wall).abs());
        // The t→0 reconstruction of a constant from a truncated sine series has a
        // Gibbs-limited rate; it is reported, and bounded separately at 1e-5.
    }

    // (c) 3-D product mode.
    {
        let l = [1.0, 1.0, 1.0];
        let samples_c: &[([f64; 3], f64)] = &[([0.3, 0.4, 0.6], 0.02), ([0.5, 0.5, 0.5], 0.01)];
        for &(p, t) in samples_c {
            let ft = |tt: f64| analytic::product_3d_point(p, tt, ALPHA, l, 1.0);
            let mut lapl = 0.0;
            for a in 0..3 {
                let fa = |v: f64| {
                    let mut q = p;
                    q[a] = v;
                    analytic::product_3d_point(q, t, ALPHA, l, 1.0)
                };
                lapl += d2(&fa, p[a], h);
            }
            let ht = (h * h).min(t * 0.1);
            let res = d1(&ft, t, ht) - ALPHA * lapl;
            let rel = res.abs() / (ALPHA * lapl).abs().max(1.0);
            worst = worst.max(rel);
            rows.push(J::obj(vec![
                ("case", J::s("c_product_3d")),
                ("x", J::N(p[0])),
                ("y", J::N(p[1])),
                ("z", J::N(p[2])),
                ("t", J::N(t)),
                ("pde_residual_abs", J::N(res)),
                ("pde_residual_rel", J::N(rel)),
            ]));
        }
        let mut faces = 0.0f64;
        for a in 0..3 {
            for &v in &[0.0, 1.0] {
                let mut q = [0.37, 0.52, 0.81];
                q[a] = v;
                faces = faces.max(analytic::product_3d_point(q, 0.02, ALPHA, l, 1.0).abs());
            }
        }
        rows.push(J::obj(vec![
            ("case", J::s("c_conditions")),
            ("max_abs_on_any_face", J::N(faces)),
            ("face_target", J::N(0.0)),
        ]));
        worst = worst.max(faces);
    }

    // The special function the case-(a) reference is built from, checked two
    // ways: `erf + erfc = 1` across the branch point of the two expansions (so a
    // discontinuity between them would show), and against the mpmath table in
    // `specfun.rs`'s unit tests.
    let mut complement_worst = 0.0f64;
    for i in 0..600 {
        let z = i as f64 * 0.02;
        complement_worst = complement_worst.max((specfun::erf(z) + specfun::erfc(z) - 1.0).abs());
    }
    rows.push(J::obj(vec![
        ("case", J::s("erf_erfc_complementarity")),
        ("z_range", J::A(vec![J::N(0.0), J::N(11.98)])),
        ("branch_point", J::N(1.224_744_871_391_589_0)),
        ("max_abs_erf_plus_erfc_minus_one", J::N(complement_worst)),
    ]));
    worst = worst.max(complement_worst);

    let band = 1.0e-6;
    J::obj(vec![
        ("mode", J::s("selfcheck")),
        (
            "tier",
            J::s("exact identity (closed form substituted into the PDE)"),
        ),
        ("diff_step_h", J::N(h)),
        ("band_rel", J::N(band)),
        ("worst_rel", J::N(worst)),
        ("pass", J::B(worst < band)),
        ("rows", J::A(rows)),
    ])
}

// ───────────────────────── mode: case-a ─────────────────────────

/// Case (a): semi-infinite slab with a step surface temperature.
///
/// The mesh is finite — length `L`, far face pinned at `T_init` — so it is only a
/// stand-in for a semi-infinite solid while the step has not reached `x = L`.
/// **That condition is checked, not assumed**, two ways at every sample time:
/// the analytic reach `erfc(L / 2√(αt))`, and the measured numerical departure of
/// the last interior cell from `T_init`.
fn mode_case_a(levels: &[usize], budget: &Budget) -> J {
    let len = 1.0;
    let (t_init, t_surf) = (0.0, 1.0);
    let times = [0.002f64, 0.004, 0.008];
    // XLo holds the step; XHi holds the initial temperature; y/z insulated so the
    // problem is genuinely 1-D on a 3-D substrate.
    let bc = [
        Bc::Dirichlet(t_surf),
        Bc::Dirichlet(t_init),
        Bc::Adiabatic,
        Bc::Adiabatic,
        Bc::Adiabatic,
        Bc::Adiabatic,
    ];

    let mut rungs = Vec::new();
    let mut hs = Vec::new();
    // Two error ladders per sample time: the fully discrete error at fixed
    // `σ = dt α / h²`, and the spatial error alone, from the time-Richardson
    // field. See `richardson_dt` for why both come out of one ladder.
    let mut l2_full: Vec<Vec<f64>> = vec![Vec::new(); times.len()];
    let mut l2_space: Vec<Vec<f64>> = vec![Vec::new(); times.len()];
    let mut withheld = Vec::new();
    let mut reach_worst = 0.0f64;
    let mut numeric_contam_worst = 0.0f64;

    for &nx in levels {
        if budget.exhausted() {
            withheld.push(J::I(nx as i64));
            continue;
        }
        let cfg = cfg_1d(nx, len);
        let mut s = Solve::new_serial(&cfg, bc);
        let (interior_dev, ghost_dev) = spacing_deviation(&s.mesh, &s.geom);
        s.init(|_lo, _hi| t_init);
        let (dt, _) = pick_dt(&s, times[0], 0.5);
        let dmax = max_diagonal(&s.mesh, &s.geom, ALPHA);

        // The companion run at dt/4, on the same grid, for the Richardson field.
        let mut sq = Solve::new_serial(&cfg, bc);
        sq.init(|_lo, _hi| t_init);
        let dtq = dt / 4.0;

        let comm = SerialComm;
        let mut t_now = 0.0;
        let mut per_time = Vec::new();
        for (ti, &t_end) in times.iter().enumerate() {
            let n = ((t_end - t_now) / dt).round() as usize;
            s.advance(dt, n, &comm, |_, _, _| {});
            sq.advance(dtq, 4 * n, &comm, |_, _, _| {});
            t_now = t_end;

            let reference = |lo: [f64; 3], hi: [f64; 3]| {
                analytic::semi_infinite_avg(lo[0], hi[0], t_end, ALPHA, t_init, t_surf)
            };
            let (l2, linf) = s.error_norms(reference);
            let (l2q, _) = sq.error_norms(reference);
            let ext = richardson_dt(&s.snapshot(), &sq.snapshot());
            let (l2x, linfx) = s.error_norms_of(&ext, reference);
            l2_full[ti].push(l2);
            l2_space[ti].push(l2x);

            // How much of the fully discrete error is temporal: with
            // `e(dt) = e_s(1 + r)` and `e(dt/4) = e_s(1 + r/4)`, the measured
            // ratio `q = e(dt/4)/e(dt)` gives `r = (q - 1)/(1/4 - q)`.
            let q = l2q / l2;
            let r_ratio = (q - 1.0) / (0.25 - q);

            let reach = analytic::semi_infinite_reach(len, t_end, ALPHA);
            // Measured contamination: the far-boundary interior cell's departure
            // from the undisturbed state, as a fraction of the step height.
            let snap = s.snapshot();
            let numeric = ((snap[snap.len() - 1] - t_init) / (t_surf - t_init)).abs();
            reach_worst = reach_worst.max(reach);
            numeric_contam_worst = numeric_contam_worst.max(numeric);

            // Sample the profile at fixed physical depths through
            // `field_transfer::gather` -- the cloud-in-cell primitive a probe, an
            // image point or a coupled wall sensor would use. This is the only
            // path by which a *point* value is read out of the mesh, so it is
            // measured here rather than assumed.
            let probe_x = [0.01f64, 0.05, 0.12];
            let probe_pos: Vec<[f64; 3]> = probe_x
                .iter()
                .map(|&x| [x, s.geom.center(1, 0), s.geom.center(2, 0)])
                .collect();
            let mut probe_got = vec![f64::NAN; probe_pos.len()];
            let stats = {
                let fld = s.reg.expect::<Temperature>("Temperature");
                field_transfer::gather(&s.mesh, &probe_pos, &fld.t, &mut probe_got, f64::NAN)
            };
            let probe_rows: Vec<J> = probe_x
                .iter()
                .zip(&probe_got)
                .map(|(&x, &got)| {
                    let want = analytic::semi_infinite_point(x, t_end, ALPHA, t_init, t_surf);
                    J::obj(vec![
                        ("x", J::N(x)),
                        ("gathered", J::N(got)),
                        ("analytic_point", J::N(want)),
                        ("abs_dev", J::N((got - want).abs())),
                    ])
                })
                .collect();

            per_time.push(J::obj(vec![
                ("t", J::N(t_end)),
                ("steps_cumulative", J::I((t_end / dt).round() as i64)),
                ("l2_fully_discrete", J::N(l2)),
                ("linf_fully_discrete", J::N(linf)),
                ("l2_at_quarter_dt", J::N(l2q)),
                ("l2_spatial_richardson", J::N(l2x)),
                ("linf_spatial_richardson", J::N(linfx)),
                ("temporal_to_spatial_error_ratio", J::N(r_ratio)),
                (
                    "diffusion_length_sqrt_alpha_t",
                    J::N((ALPHA * t_end).sqrt()),
                ),
                (
                    "cells_per_diffusion_length",
                    J::N((ALPHA * t_end).sqrt() * nx as f64 / len),
                ),
                ("analytic_reach_at_far_face", J::N(reach)),
                ("numeric_far_cell_departure", J::N(numeric)),
                ("probe_cic_applied", J::I(stats.applied as i64)),
                ("probe_cic_skipped", J::I(stats.skipped as i64)),
                ("probes", J::A(probe_rows)),
            ]));
        }
        hs.push(len / nx as f64);
        rungs.push(J::obj(vec![
            ("nx", J::I(nx as i64)),
            ("h", J::N(len / nx as f64)),
            ("dt", J::N(dt)),
            ("dt_quarter", J::N(dtq)),
            ("dt_over_limit", J::N(dt * dmax)),
            (
                "sigma_dt_alpha_over_h2",
                J::N(dt * ALPHA / ((len / nx as f64).powi(2))),
            ),
            ("interior_spacing_max_rel_dev", J::N(interior_dev)),
            ("ghost_spacing_max_rel_dev", J::N(ghost_dev)),
            ("times", J::A(per_time)),
        ]));
        eprintln!("case-a nx={nx} done ({:.1}s elapsed)", budget.elapsed());
    }

    let mut orders = Vec::new();
    let mut order_pass = true;
    for (ti, &t_end) in times.iter().enumerate() {
        if l2_full[ti].len() < 2 {
            continue;
        }
        let h_used = &hs[..l2_full[ti].len()];
        let (pf, r2f) = fit_order(h_used, &l2_full[ti]);
        let (ps, r2s) = fit_order(h_used, &l2_space[ti]);
        // The order band applies to the latest time, where the diffusion length
        // is best resolved on every rung; the earlier times are reported.
        let gated = ti + 1 == times.len();
        if gated && (!(1.85..=2.15).contains(&ps) || !(1.85..=2.15).contains(&pf)) {
            order_pass = false;
        }
        orders.push(J::obj(vec![
            ("t", J::N(t_end)),
            ("fitted_order_fully_discrete", J::N(pf)),
            ("fit_r2_fully_discrete", J::N(r2f)),
            ("fitted_order_spatial", J::N(ps)),
            ("fit_r2_spatial", J::N(r2s)),
            (
                "pairwise_orders_spatial",
                J::A(
                    pairwise_orders(h_used, &l2_space[ti])
                        .into_iter()
                        .map(J::N)
                        .collect(),
                ),
            ),
            (
                "pairwise_orders_fully_discrete",
                J::A(
                    pairwise_orders(h_used, &l2_full[ti])
                        .into_iter()
                        .map(J::N)
                        .collect(),
                ),
            ),
            (
                "l2_fully_discrete",
                J::A(l2_full[ti].iter().copied().map(J::N).collect()),
            ),
            (
                "l2_spatial_richardson",
                J::A(l2_space[ti].iter().copied().map(J::N).collect()),
            ),
            ("gated", J::B(gated)),
        ]));
    }

    let contam_band = 1.0e-10;
    let contam_pass = reach_worst < contam_band && numeric_contam_worst < contam_band;
    J::obj(vec![
        ("mode", J::s("case-a")),
        ("title", J::s("semi-infinite slab, step surface temperature, erfc profile")),
        ("tier", J::s("analytic solution (closed-form erfc, cell-averaged)")),
        ("reference", J::s("Carslaw & Jaeger, Conduction of Heat in Solids, 2nd ed. (Clarendon Press, Oxford, 1959), Ch. II \"Linear Flow of Heat: The Infinite and Semi-infinite Solid\" (chapter title verified against the publisher's table of contents; the section number, reported as 2.5 by two independent secondary sources, and the equation number could NOT be verified -- see README section 'Provenance of the analytic solutions')")),
        ("alpha", J::N(ALPHA)),
        ("length", J::N(len)),
        ("t_init", J::N(t_init)),
        ("t_surf", J::N(t_surf)),
        ("order_definition", J::s("two orders are fitted from the same ladder: 'fully_discrete' at fixed sigma = dt*alpha/h^2, and 'spatial', from the time-Richardson field (4*T(dt/4) - T(dt))/3 which removes the O(dt) term. Both are gated at the latest sample time.")),
        ("order_band", J::A(vec![J::N(1.85), J::N(2.15)])),
        ("order_pass", J::B(order_pass)),
        ("non_contamination_band", J::N(contam_band)),
        ("analytic_reach_worst", J::N(reach_worst)),
        ("numeric_far_cell_departure_worst", J::N(numeric_contam_worst)),
        ("non_contamination_pass", J::B(contam_pass)),
        ("pass", J::B(order_pass && contam_pass && withheld.is_empty())),
        ("withheld_nx", J::A(withheld)),
        ("orders", J::A(orders)),
        ("rungs", J::A(rungs)),
    ])
}

// ───────────────────────── mode: case-b ─────────────────────────

/// Case (b): finite slab, uniform initial temperature, both faces held at the
/// wall temperature — the odd-harmonic eigenfunction series.
///
/// The series is summed to a **rigorous** tail bound (sum of the absolute
/// magnitudes of every discarded term, using `|cell-averaged sin| ≤ 1`), and the
/// bound is required to be at least 100× below the finest rung's L2 error, so the
/// reference cannot be what limits the measurement.
fn mode_case_b(levels: &[usize], budget: &Budget) -> J {
    let len = 1.0;
    let (t_init, t_wall) = (1.0, 0.0);
    let t_end = 0.02;
    let series_tol = 1.0e-16;
    let bc = [
        Bc::Dirichlet(t_wall),
        Bc::Dirichlet(t_wall),
        Bc::Adiabatic,
        Bc::Adiabatic,
        Bc::Adiabatic,
        Bc::Adiabatic,
    ];
    let reference = |lo: [f64; 3], hi: [f64; 3]| {
        analytic::finite_slab_avg(lo[0], hi[0], t_end, ALPHA, len, t_init, t_wall, series_tol).0
    };

    let mut rungs = Vec::new();
    let mut hs = Vec::new();
    let mut l2_full = Vec::new();
    let mut l2_space = Vec::new();
    let mut withheld = Vec::new();
    let mut series = analytic::SeriesInfo {
        n_max: 0,
        n_terms: 0,
        tail_bound: 0.0,
    };

    for &nx in levels {
        if budget.exhausted() {
            withheld.push(J::I(nx as i64));
            continue;
        }
        let cfg = cfg_1d(nx, len);
        let mut s = Solve::new_serial(&cfg, bc);
        s.init(|_lo, _hi| t_init);
        let (dt, nsteps) = pick_dt(&s, t_end, 0.5);
        s.advance(dt, nsteps, &SerialComm, |_, _, _| {});
        // Companion run at dt/4 on the same grid, for the time-Richardson field.
        let mut sq = Solve::new_serial(&cfg, bc);
        sq.init(|_lo, _hi| t_init);
        sq.advance(dt / 4.0, 4 * nsteps, &SerialComm, |_, _, _| {});

        let (l2, linf) = s.error_norms(reference);
        let (l2q, _) = sq.error_norms(reference);
        let ext = richardson_dt(&s.snapshot(), &sq.snapshot());
        let (l2x, linfx) = s.error_norms_of(&ext, reference);
        let q = l2q / l2;
        let r_ratio = (q - 1.0) / (0.25 - q);

        let (_, info) = analytic::finite_slab_avg(
            0.0,
            len / nx as f64,
            t_end,
            ALPHA,
            len,
            t_init,
            t_wall,
            series_tol,
        );
        if info.n_max > series.n_max {
            series = info;
        }
        hs.push(len / nx as f64);
        l2_full.push(l2);
        l2_space.push(l2x);
        rungs.push(J::obj(vec![
            ("nx", J::I(nx as i64)),
            ("h", J::N(len / nx as f64)),
            ("dt", J::N(dt)),
            ("steps", J::I(nsteps as i64)),
            (
                "sigma_dt_alpha_over_h2",
                J::N(dt * ALPHA / ((len / nx as f64).powi(2))),
            ),
            ("l2_fully_discrete", J::N(l2)),
            ("linf_fully_discrete", J::N(linf)),
            ("l2_at_quarter_dt", J::N(l2q)),
            ("l2_spatial_richardson", J::N(l2x)),
            ("linf_spatial_richardson", J::N(linfx)),
            ("temporal_to_spatial_error_ratio", J::N(r_ratio)),
            ("series_n_max", J::I(info.n_max as i64)),
            ("series_tail_bound", J::N(info.tail_bound)),
        ]));
        eprintln!("case-b nx={nx} done ({:.1}s elapsed)", budget.elapsed());
    }

    let two = l2_full.len() >= 2;
    let (pf, r2f) = if two {
        fit_order(&hs, &l2_full)
    } else {
        (f64::NAN, f64::NAN)
    };
    let (ps, r2s) = if two {
        fit_order(&hs, &l2_space)
    } else {
        (f64::NAN, f64::NAN)
    };
    let order_pass = (1.85..=2.15).contains(&pf) && (1.85..=2.15).contains(&ps);
    // The truncation gate compares the series bound to the *smallest* error the
    // ladder resolves -- the spatial (Richardson) error at the finest rung,
    // which is smaller than the fully discrete one, so this is the sharper test.
    let finest = l2_space
        .last()
        .copied()
        .unwrap_or(f64::NAN)
        .min(l2_full.last().copied().unwrap_or(f64::NAN));
    let headroom = finest / series.tail_bound.max(f64::MIN_POSITIVE);
    let series_pass = headroom >= 100.0;

    J::obj(vec![
        ("mode", J::s("case-b")),
        ("title", J::s("finite slab, Dirichlet ends, eigenfunction series")),
        ("tier", J::s("analytic solution (eigenfunction series, cell-averaged)")),
        ("reference", J::s("Carslaw & Jaeger, Conduction of Heat in Solids, 2nd ed. (Clarendon Press, Oxford, 1959), Ch. III \"Linear Flow of Heat in the Solid Bounded by Two Parallel Planes\" (chapter title verified against the publisher's table of contents; section and equation numbers could NOT be verified -- see README section 'Provenance of the analytic solutions')")),
        ("alpha", J::N(ALPHA)),
        ("length", J::N(len)),
        ("t_init", J::N(t_init)),
        ("t_wall", J::N(t_wall)),
        ("t_end", J::N(t_end)),
        ("series_tol", J::N(series_tol)),
        ("series_n_max", J::I(series.n_max as i64)),
        ("series_n_terms", J::I(series.n_terms as i64)),
        ("series_tail_bound", J::N(series.tail_bound)),
        ("finest_l2", J::N(finest)),
        ("series_headroom_factor", J::N(headroom)),
        ("series_headroom_required", J::N(100.0)),
        ("series_pass", J::B(series_pass)),
        ("order_definition", J::s("two orders from the same ladder: 'fully_discrete' at fixed sigma = dt*alpha/h^2, and 'spatial', from the time-Richardson field (4*T(dt/4) - T(dt))/3. Both are gated.")),
        ("fitted_order_fully_discrete", J::N(pf)),
        ("fit_r2_fully_discrete", J::N(r2f)),
        ("fitted_order_spatial", J::N(ps)),
        ("fit_r2_spatial", J::N(r2s)),
        (
            "pairwise_orders_spatial",
            J::A(if two { pairwise_orders(&hs, &l2_space) } else { Vec::new() }
                .into_iter()
                .map(J::N)
                .collect()),
        ),
        (
            "pairwise_orders_fully_discrete",
            J::A(if two { pairwise_orders(&hs, &l2_full) } else { Vec::new() }
                .into_iter()
                .map(J::N)
                .collect()),
        ),
        ("order_band", J::A(vec![J::N(1.85), J::N(2.15)])),
        ("order_pass", J::B(order_pass)),
        ("pass", J::B(order_pass && series_pass && withheld.is_empty())),
        ("withheld_nx", J::A(withheld)),
        ("rungs", J::A(rungs)),
    ])
}

// ───────────────────────── mode: case-c ─────────────────────────

/// Case (c): the 3-D separable mode, run on a uniform mesh and on a stretched
/// one, so what stretching costs is measured side by side rather than argued.
fn mode_case_c(levels: &[usize], budget: &Budget) -> J {
    let len = 1.0;
    let t_end = 0.02;
    let l = [len, len, len];
    let bc = bc_all_dirichlet(0.0);
    let mut variants = Vec::new();
    let mut uniform_pass = false;

    for &(name, amp) in &[("uniform", 0.0), ("stretched_yz", STRETCH_AMP)] {
        let mut rungs = Vec::new();
        let mut hs = Vec::new();
        let mut l2s = Vec::new();
        let mut withheld = Vec::new();
        for &n in levels {
            if budget.exhausted() {
                withheld.push(J::I(n as i64));
                continue;
            }
            let cfg = cfg_3d(n, len, amp);
            let mut s = Solve::new_serial(&cfg, bc);
            let (interior_dev, ghost_dev) = spacing_deviation(&s.mesh, &s.geom);
            s.init(|lo, hi| analytic::product_3d_avg(lo, hi, 0.0, ALPHA, l, 1.0));
            // Nominal h: the uniform-equivalent cell width, so the uniform and
            // stretched ladders share one abscissa definition.
            let h_nom = len / n as f64;
            let (dt, nsteps, dt_bound) = pick_dt_spatial(&s, t_end, 0.5, h_nom);
            s.advance(dt, nsteps, &SerialComm, |_, _, _| {});
            let (l2, linf) =
                s.error_norms(|lo, hi| analytic::product_3d_avg(lo, hi, t_end, ALPHA, l, 1.0));
            let (h_min, h_max) = axis_width_range(&s.geom, 1);
            hs.push(h_nom);
            l2s.push(l2);
            rungs.push(J::obj(vec![
                ("n", J::I(n as i64)),
                ("h_nominal", J::N(h_nom)),
                ("h_min_stretched_axis", J::N(h_min)),
                ("h_max_stretched_axis", J::N(h_max)),
                ("stretch_ratio_max_over_min", J::N(h_max / h_min)),
                ("dt", J::N(dt)),
                ("dt_bound", J::s(dt_bound)),
                ("steps", J::I(nsteps as i64)),
                ("l2", J::N(l2)),
                ("linf", J::N(linf)),
                ("interior_spacing_max_rel_dev", J::N(interior_dev)),
                ("ghost_spacing_max_rel_dev", J::N(ghost_dev)),
            ]));
            eprintln!(
                "case-c {name} n={n} done ({:.1}s elapsed)",
                budget.elapsed()
            );
        }
        let (p, r2) = if l2s.len() >= 2 {
            fit_order(&hs, &l2s)
        } else {
            (f64::NAN, f64::NAN)
        };
        let pw = if l2s.len() >= 2 {
            pairwise_orders(&hs, &l2s)
        } else {
            Vec::new()
        };
        // Only the uniform variant carries the order-2 gate. The stretched
        // variant's order is *reported*, with a floor of 1.5 so a collapse to
        // first order would still be caught — see the README.
        let gated_band = if amp == 0.0 { (1.85, 2.15) } else { (1.5, 2.3) };
        let pass = (gated_band.0..=gated_band.1).contains(&p) && withheld.is_empty();
        if amp == 0.0 {
            uniform_pass = pass;
        }
        variants.push(J::obj(vec![
            ("variant", J::s(name)),
            ("stretch_amp", J::N(amp)),
            ("fitted_order", J::N(p)),
            ("fit_r2", J::N(r2)),
            ("pairwise_orders", J::A(pw.into_iter().map(J::N).collect())),
            (
                "order_band",
                J::A(vec![J::N(gated_band.0), J::N(gated_band.1)]),
            ),
            ("order_pass", J::B(pass)),
            ("withheld_n", J::A(withheld)),
            ("rungs", J::A(rungs)),
        ]));
    }

    let all_pass = variants.iter().all(|v| match v {
        J::O(kv) => kv
            .iter()
            .find(|(k, _)| k == "order_pass")
            .map(|(_, b)| matches!(b, J::B(true)))
            .unwrap_or(false),
        _ => false,
    });
    J::obj(vec![
        ("mode", J::s("case-c")),
        ("title", J::s("3-D product solution on a stretched mesh")),
        ("tier", J::s("analytic solution (separable mode, cell-averaged)")),
        ("reference", J::s("The product of three one-dimensional solutions solves the three-dimensional equation on a rectangular parallelepiped (Carslaw & Jaeger, 2nd ed. 1959, Ch. I \"General Theory\"; chapter title verified against the publisher's table of contents, section and equation numbers NOT verified). Verified here by substitution instead -- see mode selfcheck and the README.")),
        ("alpha", J::N(ALPHA)),
        ("t_end", J::N(t_end)),
        ("decay_factor", J::N(analytic::product_decay(t_end, ALPHA, l))),
        ("stretch_map", J::s("g(xi) = xi - (A/2pi) sin(2 pi xi), A = 0.6, applied to y and z (UniformMesh carries a single dx, so x is the built-in uniform control)")),
        ("uniform_order_pass", J::B(uniform_pass)),
        ("pass", J::B(all_pass)),
        ("variants", J::A(variants)),
    ])
}

/// Min and max interior cell width on `axis`.
fn axis_width_range(geom: &Geom, axis: usize) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for g in 0..geom.n[axis] {
        let h = geom.h_global(axis, g as i64);
        lo = lo.min(h);
        hi = hi.max(h);
    }
    (lo, hi)
}

// ───────────────────────── mode: time-ladder ─────────────────────────

/// Temporal order at **fixed grid**: the spatial error is identical on every rung
/// and therefore cancels when each run is compared to a same-grid reference
/// computed with `dt_ref = dt_0 / 128`. What remains is the time-integration
/// error, which for forward Euler must be first order.
///
/// Comparing to the *analytic* solution instead would floor the error at the
/// spatial error and show no order at all; this is why the tier here is
/// *self-convergence* rather than *analytic solution*.
fn mode_time_ladder(budget: &Budget) -> J {
    let len = 1.0;
    let n = 16;
    let t_end = 0.02;
    let l = [len, len, len];
    let bc = bc_all_dirichlet(0.0);
    let mut variants = Vec::new();
    let mut all_pass = true;

    for &(name, amp) in &[("uniform", 0.0), ("stretched_yz", STRETCH_AMP)] {
        let cfg = cfg_3d(n, len, amp);
        let probe = Solve::new_serial(&cfg, bc);
        let dmax = max_diagonal(&probe.mesh, &probe.geom, ALPHA);
        drop(probe);

        // dt_0 is the largest stable step rounded down so it divides t_end.
        let n0 = (t_end * dmax / 0.9).ceil() as usize;
        let run = |steps: usize| -> Vec<f64> {
            let mut s = Solve::new_serial(&cfg, bc);
            s.init(|lo, hi| analytic::product_3d_avg(lo, hi, 0.0, ALPHA, l, 1.0));
            s.advance(t_end / steps as f64, steps, &SerialComm, |_, _, _| {});
            s.snapshot()
        };
        if budget.exhausted() {
            variants.push(J::obj(vec![
                ("variant", J::s(name)),
                ("withheld", J::B(true)),
                ("reason", J::s("wall-clock budget exhausted")),
            ]));
            all_pass = false;
            continue;
        }
        let reference = run(n0 * 128);
        let mut dts = Vec::new();
        let mut errs = Vec::new();
        let mut rungs = Vec::new();
        for &m in &[1usize, 2, 4, 8] {
            let steps = n0 * m;
            let dt = t_end / steps as f64;
            let field = run(steps);
            let mut acc = 0.0f64;
            let mut linf = 0.0f64;
            for (a, b) in field.iter().zip(&reference) {
                acc += (a - b) * (a - b);
                linf = linf.max((a - b).abs());
            }
            let l2 = (acc / field.len() as f64).sqrt();
            dts.push(dt);
            errs.push(l2);
            rungs.push(J::obj(vec![
                ("dt", J::N(dt)),
                ("steps", J::I(steps as i64)),
                ("dt_over_limit", J::N(dt * dmax)),
                ("l2_vs_reference", J::N(l2)),
                ("linf_vs_reference", J::N(linf)),
            ]));
        }
        let (p, r2) = fit_order(&dts, &errs);
        let pw = pairwise_orders(&dts, &errs);
        let pass = (0.9..=1.15).contains(&p);
        all_pass &= pass;
        variants.push(J::obj(vec![
            ("variant", J::s(name)),
            ("withheld", J::B(false)),
            ("n", J::I(n as i64)),
            ("reference_steps", J::I((n0 * 128) as i64)),
            ("reference_dt", J::N(t_end / (n0 * 128) as f64)),
            ("fitted_order", J::N(p)),
            ("fit_r2", J::N(r2)),
            ("pairwise_orders", J::A(pw.into_iter().map(J::N).collect())),
            ("order_band", J::A(vec![J::N(0.9), J::N(1.15)])),
            ("order_pass", J::B(pass)),
            ("rungs", J::A(rungs)),
        ]));
        eprintln!("time-ladder {name} done ({:.1}s elapsed)", budget.elapsed());
    }

    J::obj(vec![
        ("mode", J::s("time-ladder")),
        ("title", J::s("temporal order at fixed grid")),
        (
            "tier",
            J::s("self-convergence (reference is the same grid at dt/128)"),
        ),
        ("scheme", J::s("forward Euler, expected first order")),
        ("t_end", J::N(t_end)),
        ("pass", J::B(all_pass)),
        ("variants", J::A(variants)),
    ])
}

// ───────────────────────── mode: maxprinciple ─────────────────────────

/// Discrete maximum principle at and around the exact threshold
/// `dt_limit = 1 / max_c D_c`.
///
/// Two initial conditions: the smooth product mode, and a **box indicator**
/// (`T = 1` inside the central third, `0` outside) whose discontinuity is the
/// state most prone to overshoot. Four step multipliers: `0.999` and `1.0`
/// (must not overshoot), `1.05` and `1.25` (negative controls that must, or the
/// gate has no teeth — which is itself reported).
fn mode_maxprinciple(budget: &Budget) -> J {
    let len = 1.0;
    let n = 16;
    let steps = 400;
    let l = [len, len, len];
    let bc = bc_all_dirichlet(0.0);
    // Tolerance for "no overshoot": a convex combination can still drift by
    // round-off accumulated over `steps` operations on values of order 1.
    let tol = 64.0 * f64::EPSILON * steps as f64;

    let mut rows = Vec::new();
    let mut gate_pass = true;
    let mut controls_have_teeth = true;

    for &(mesh_name, amp) in &[("uniform", 0.0), ("stretched_yz", STRETCH_AMP)] {
        let cfg = cfg_3d(n, len, amp);
        for ic in ["product_mode", "box_indicator"] {
            let probe = Solve::new_serial(&cfg, bc);
            let dmax = max_diagonal(&probe.mesh, &probe.geom, ALPHA);
            drop(probe);
            let dt_limit = 1.0 / dmax;
            let mut first_violation = f64::INFINITY;
            for &mult in &[0.999f64, 1.0, 1.05, 1.25, 2.0, 4.0] {
                if budget.exhausted() {
                    rows.push(J::obj(vec![
                        ("mesh", J::s(mesh_name)),
                        ("ic", J::s(ic)),
                        ("dt_multiplier", J::N(mult)),
                        ("withheld", J::B(true)),
                    ]));
                    gate_pass = false;
                    continue;
                }
                let mut s = Solve::new_serial(&cfg, bc);
                match ic {
                    "product_mode" => {
                        s.init(|lo, hi| analytic::product_3d_avg(lo, hi, 0.0, ALPHA, l, 1.0))
                    }
                    _ => s.init(|lo, hi| {
                        // Cell-averaged indicator of the central third, so the
                        // initial data is a true cell average even where the
                        // box edge cuts a cell.
                        let mut v = 1.0;
                        for a in 0..3 {
                            let (a0, a1) = (len / 3.0, 2.0 * len / 3.0);
                            let ov = (hi[a].min(a1) - lo[a].max(a0)).max(0.0);
                            v *= ov / (hi[a] - lo[a]);
                        }
                        v
                    }),
                }
                // Extremes of the initial and boundary data: the bounds the
                // maximum principle says can never be exceeded.
                let (i_lo, i_hi) = s.extremes();
                let bound_lo = i_lo.min(0.0);
                let bound_hi = i_hi.max(0.0);
                let mut run_lo = i_lo;
                let mut run_hi = i_hi;
                let dt = mult * dt_limit;
                let mut blew_up = false;
                s.advance(dt, steps, &SerialComm, |_step, mesh, t| {
                    let (a, b) = local_extremes(mesh, t);
                    run_lo = run_lo.min(a);
                    run_hi = run_hi.max(b);
                    if !a.is_finite() || !b.is_finite() {
                        blew_up = true;
                    }
                });
                let undershoot = (bound_lo - run_lo).max(0.0);
                let overshoot = (run_hi - bound_hi).max(0.0);
                let violated = undershoot > tol || overshoot > tol || blew_up;
                let expect_clean = mult <= 1.0;
                if expect_clean && violated {
                    gate_pass = false;
                }
                if violated && mult > 1.0 {
                    first_violation = first_violation.min(mult);
                }
                rows.push(J::obj(vec![
                    ("mesh", J::s(mesh_name)),
                    ("ic", J::s(ic)),
                    ("dt_multiplier", J::N(mult)),
                    ("withheld", J::B(false)),
                    ("dt_limit", J::N(dt_limit)),
                    ("dt", J::N(dt)),
                    ("steps", J::I(steps as i64)),
                    ("bound_lo", J::N(bound_lo)),
                    ("bound_hi", J::N(bound_hi)),
                    ("run_min", J::N(run_lo)),
                    ("run_max", J::N(run_hi)),
                    ("undershoot", J::N(undershoot)),
                    ("overshoot", J::N(overshoot)),
                    ("non_finite", J::B(blew_up)),
                    ("violated", J::B(violated)),
                    ("expect_clean", J::B(expect_clean)),
                ]));
            }
            // The gate at `dt <= dt_limit` only means something if *some* larger
            // step does break monotonicity. `1/max D_c` is a sufficient
            // condition, not a sharp one, so which multiplier first breaks is a
            // measurement, reported per configuration.
            if !first_violation.is_finite() {
                controls_have_teeth = false;
            }
            rows.push(J::obj(vec![
                ("mesh", J::s(mesh_name)),
                ("ic", J::s(ic)),
                ("summary", J::B(true)),
                ("first_violating_multiplier", J::N(first_violation)),
                (
                    "multipliers_probed",
                    J::A(
                        vec![0.999f64, 1.0, 1.05, 1.25, 2.0, 4.0]
                            .into_iter()
                            .map(J::N)
                            .collect(),
                    ),
                ),
            ]));
            eprintln!(
                "maxprinciple {mesh_name}/{ic} done ({:.1}s elapsed)",
                budget.elapsed()
            );
        }
    }

    J::obj(vec![
        ("mode", J::s("maxprinciple")),
        ("title", J::s("discrete maximum principle at the stability limit")),
        ("tier", J::s("exact identity (monotonicity of the explicit update)")),
        ("limit_definition", J::s("dt_limit = 1 / max_c D_c, with D_c the stencil diagonal including the Dirichlet-ghost doubling. dt*D_c <= 1 for all c makes the forward-Euler update a convex combination, hence monotone -- a SUFFICIENT condition, not a sharp one: beyond it a cell has a negative self-weight, which permits an overshoot without forcing one for a given initial state. The measured first-violating multiplier is reported per configuration.")),
        ("tolerance", J::N(tol)),
        ("gate_pass", J::B(gate_pass)),
        ("negative_controls_have_teeth", J::B(controls_have_teeth)),
        ("pass", J::B(gate_pass && controls_have_teeth)),
        ("rows", J::A(rows)),
    ])
}

// ───────────────────────── mode: enthalpy ─────────────────────────

/// Total-enthalpy conservation on the **insulated** variant: with all six sides
/// adiabatic, `Σ_c V_c T_c` is a conserved quantity of the semi-discrete system,
/// and the flux-form stencil conserves it to round-off.
///
/// Why only to round-off and not bitwise: each interior face's flux is computed
/// twice, once from each side, as the *same* floating-point expression — but it
/// then enters two different per-cell sums, and `V(a+b+c) ≠ Va+Vb+Vc` in IEEE
/// arithmetic. The cancellation is therefore exact in exact arithmetic and
/// round-off-limited in practice.
fn mode_enthalpy(budget: &Budget) -> J {
    let len = 1.0;
    let n = 16;
    let steps = 4000;
    let bc = bc_all_adiabatic();
    let mut rows = Vec::new();
    let mut pass = true;
    // Band: round-off growth of a 4000-step reduction over 4096 cells.
    let band = 1.0e-12;

    for &(name, amp) in &[("uniform", 0.0), ("stretched_yz", STRETCH_AMP)] {
        if budget.exhausted() {
            rows.push(J::obj(vec![
                ("mesh", J::s(name)),
                ("withheld", J::B(true)),
                ("reason", J::s("wall-clock budget exhausted")),
            ]));
            pass = false;
            continue;
        }
        let cfg = cfg_3d(n, len, amp);
        let mut s = Solve::new_serial(&cfg, bc);
        // A deliberately non-symmetric, non-separable smooth bump, so no accidental
        // symmetry makes the conservation trivial.
        s.init(|lo, hi| {
            let c = [
                0.5 * (lo[0] + hi[0]),
                0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]),
            ];
            let r2 = (c[0] - 0.37) * (c[0] - 0.37)
                + (c[1] - 0.61) * (c[1] - 0.61)
                + (c[2] - 0.44) * (c[2] - 0.44);
            1.0 + 2.3 * (-28.0 * r2).exp() + 0.17 * c[0] - 0.09 * c[1] * c[2]
        });
        let h0 = s.enthalpy();
        let (dt, _) = pick_dt(&s, 1.0, 0.9);
        let mut worst = 0.0f64;
        let mut trace = Vec::new();
        s.advance(dt, steps, &SerialComm, |step, mesh, t| {
            if step % 200 == 0 || step == steps {
                let h = local_enthalpy(mesh, t);
                let rel = ((h - h0) / h0).abs();
                worst = worst.max(rel);
                trace.push(J::obj(vec![
                    ("step", J::I(step as i64)),
                    ("enthalpy", J::N(h)),
                    ("rel_drift", J::N(rel)),
                ]));
            }
        });
        let hf = s.enthalpy();
        let ok = worst < band;
        pass &= ok;
        rows.push(J::obj(vec![
            ("mesh", J::s(name)),
            ("withheld", J::B(false)),
            ("n", J::I(n as i64)),
            ("dt", J::N(dt)),
            ("steps", J::I(steps as i64)),
            ("enthalpy_initial", J::N(h0)),
            ("enthalpy_final", J::N(hf)),
            ("rel_drift_final", J::N(((hf - h0) / h0).abs())),
            ("rel_drift_worst", J::N(worst)),
            ("rel_drift_worst_in_eps", J::N(worst / f64::EPSILON)),
            ("pass", J::B(ok)),
            ("trace", J::A(trace)),
        ]));
        eprintln!("enthalpy {name} done ({:.1}s elapsed)", budget.elapsed());
    }

    J::obj(vec![
        ("mode", J::s("enthalpy")),
        (
            "title",
            J::s("total-enthalpy conservation, insulated variant"),
        ),
        ("tier", J::s("exact identity (conserved to round-off)")),
        ("band_rel", J::N(band)),
        ("pass", J::B(pass)),
        ("rows", J::A(rows)),
    ])
}

// ───────────────────────── mode: amr ─────────────────────────

/// AMR restriction applied to a **transient** field, which is the thing FIELD
/// had no evidence for: every previous restriction check used a static analytic
/// field, so nothing proved the operator behaves on a field the solver actually
/// produced.
///
/// Three measurements on a 4-level `MeshHierarchy`, for a uniform and a
/// stretched mesh:
///
/// 1. `R(P(x)) = x` on the stepped field (exact identity — piecewise-constant
///    injection followed by the child mean returns the coarse field);
/// 2. per-level L2 of the restricted field against the analytic cell average on
///    that level, which must not be worse than that level's own discretization
///    error;
/// 3. the cell integral `Σ V_c T_c` before and after restriction.
///
/// (3) is gated on both meshes. It used to be the bench's honest finding:
/// `MeshHierarchy::restrict` was an **unweighted** mean of the eight children,
/// so it conserved `Σ V_c T_c` on a uniform mesh and not on a stretched one
/// (measured here at 6.4e-02 relative). `origin/main` 629ab09 made the operator
/// volume-weighted and the same measurement now reads 2.3e-14, so the finding is
/// closed and this is a live gate rather than a reported number.
fn mode_amr(budget: &Budget) -> J {
    let len = 1.0;
    let n = 32;
    let levels = 4;
    let t_end = 0.02;
    let l = [len, len, len];
    let bc = bc_all_dirichlet(0.0);
    let mut variants = Vec::new();
    let mut pass = true;

    for &(name, amp) in &[("uniform", 0.0), ("stretched_yz", STRETCH_AMP)] {
        if budget.exhausted() {
            variants.push(J::obj(vec![
                ("mesh", J::s(name)),
                ("withheld", J::B(true)),
                ("reason", J::s("wall-clock budget exhausted")),
            ]));
            pass = false;
            continue;
        }
        let cfg = cfg_3d(n, len, amp);
        let hier = MeshHierarchy::from_base(&cfg, levels);
        let mut s = Solve::new_serial(&cfg, bc);
        s.init(|lo, hi| analytic::product_3d_avg(lo, hi, 0.0, ALPHA, l, 1.0));
        let (dt, nsteps) = pick_dt(&s, t_end, 0.5);
        s.advance(dt, nsteps, &SerialComm, |_, _, _| {});

        // The stepped field on the finest level, with ghosts included (restrict
        // wants a full-length slice).
        let mut fine: Vec<f64> = {
            let f = s.reg.expect::<Temperature>("Temperature");
            f.t.clone()
        };
        drop(s);
        let mut rows = Vec::new();
        for lv in 0..levels - 1 {
            let fmesh = hier.level(lv);
            let cmesh = hier.level(lv + 1);
            let mut coarse = vec![0.0f64; cmesh.n_cells_total()];
            let integral_fine = cell_integral(fmesh, &fine);
            hier.restrict(lv, &fine, &mut coarse);
            let integral_coarse = cell_integral(cmesh, &coarse);
            let integral_rel = ((integral_coarse - integral_fine) / integral_fine).abs();

            // R(P(x)) = x on the restricted (transient) field.
            let mut up = vec![0.0f64; fmesh.n_cells_total()];
            hier.prolong(lv, &coarse, &mut up);
            let mut back = vec![0.0f64; cmesh.n_cells_total()];
            hier.restrict(lv, &up, &mut back);
            let mut rpx = 0.0f64;
            for c in 0..cmesh.n_cells_total() {
                if cmesh.is_local_cell(c) {
                    rpx = rpx.max((back[c] - coarse[c]).abs());
                }
            }

            // L2 of the restricted field against the analytic cell average on
            // the coarse level.
            let cgeom = Geom::new(&coarsen_n_times(&cfg, lv + 1), [0, 0, 0], bc);
            let l2 = level_l2(cmesh, &cgeom, &coarse, t_end, l);
            rows.push(J::obj(vec![
                ("fine_level", J::I(lv as i64)),
                (
                    "fine_dims",
                    J::A(fmesh.dims().iter().map(|&v| J::I(v as i64)).collect()),
                ),
                (
                    "coarse_dims",
                    J::A(cmesh.dims().iter().map(|&v| J::I(v as i64)).collect()),
                ),
                ("integral_fine", J::N(integral_fine)),
                ("integral_coarse", J::N(integral_coarse)),
                ("integral_rel_change", J::N(integral_rel)),
                ("rpx_max_abs", J::N(rpx)),
                ("coarse_l2_vs_analytic", J::N(l2)),
            ]));
            fine = coarse;
        }
        // Gates: R(P(x)) = x to round-off on every level; the integral change is
        // reported, and only gated on the uniform mesh where it must be exact.
        let mut rpx_worst = 0.0f64;
        let mut integral_worst = 0.0f64;
        for r in &rows {
            if let J::O(kv) = r {
                for (k, v) in kv {
                    if let J::N(x) = v {
                        if k == "rpx_max_abs" {
                            rpx_worst = rpx_worst.max(*x);
                        }
                        if k == "integral_rel_change" {
                            integral_worst = integral_worst.max(*x);
                        }
                    }
                }
            }
        }
        let rpx_pass = rpx_worst < 1.0e-14;
        // Gated on BOTH meshes. Until `origin/main` 629ab09 made
        // `MeshHierarchy::restrict` volume-weighted, the stretched variant was
        // reported-but-ungated because an unweighted child mean cannot conserve
        // `Σ V_c T_c` across unequal-volume children (measured then at 6.4e-02).
        // It now conserves to 2.3e-14, so this is a real gate and a regression
        // in that operator would turn this bench red.
        let integral_pass = integral_worst < 1.0e-13;
        pass &= rpx_pass && integral_pass;
        variants.push(J::obj(vec![
            ("mesh", J::s(name)),
            ("withheld", J::B(false)),
            ("n_base", J::I(n as i64)),
            ("levels", J::I(levels as i64)),
            ("dt", J::N(dt)),
            ("steps", J::I(nsteps as i64)),
            ("rpx_worst", J::N(rpx_worst)),
            ("rpx_band", J::N(1.0e-14)),
            ("rpx_pass", J::B(rpx_pass)),
            ("integral_rel_change_worst", J::N(integral_worst)),
            ("integral_gated", J::B(true)),
            ("integral_pass", J::B(integral_pass)),
            ("rows", J::A(rows)),
        ]));
        eprintln!("amr {name} done ({:.1}s elapsed)", budget.elapsed());
    }

    J::obj(vec![
        ("mode", J::s("amr")),
        ("title", J::s("AMR restriction of a transient field")),
        ("tier", J::s("exact identity (R(P(x)) = x, cell integral) + self-convergence (per-level L2)")),
        ("operator", J::s("field_core::MeshHierarchy::restrict / ::prolong -- the geometric-multigrid transfer pair. Note: field_transfer is the particle<->mesh (CIC) primitive, not an AMR restriction; see README.")),
        ("pass", J::B(pass)),
        ("variants", J::A(variants)),
    ])
}

/// `Σ V_c T_c` over a level's owned cells.
fn cell_integral(mesh: &UniformMesh, t: &[f64]) -> f64 {
    let mut acc = 0.0;
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            acc += mesh.cell_volume(c) * t[c];
        }
    }
    acc
}

/// Halve a config `k` times, matching `MeshHierarchy`'s own coarsening (edges
/// decimated so coarse edges are a subset of fine ones).
fn coarsen_n_times(cfg: &UniformMeshConfig, k: usize) -> UniformMeshConfig {
    let mut out = cfg.clone();
    for _ in 0..k {
        let halve = |n: usize| if n <= 1 { 1 } else { n / 2 };
        let decimate = |e: &Option<Vec<f64>>, nc: usize| -> Option<Vec<f64>> {
            e.as_ref().map(|v| (0..=nc).map(|i| v[2 * i]).collect())
        };
        let ny = halve(out.ny);
        let nz = halve(out.nz);
        let y = decimate(&out.y_edges, ny);
        let z = decimate(&out.z_edges, nz);
        out = UniformMeshConfig {
            nx: halve(out.nx),
            ny,
            nz,
            ng: out.ng,
            bounds_lo: out.bounds_lo,
            bounds_hi: out.bounds_hi,
            y_edges: y,
            z_edges: z,
        };
    }
    out
}

/// Volume-weighted L2 of a level's field against the case-(c) analytic cell
/// average on that level.
fn level_l2(mesh: &UniformMesh, geom: &Geom, t: &[f64], t_end: f64, l: [f64; 3]) -> f64 {
    let ng = mesh.n_ghost();
    let dims = mesh.dims();
    let mut num = 0.0;
    let mut vol = 0.0;
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let loc = [i, j, k];
                let mut lo = [0.0; 3];
                let mut hi = [0.0; 3];
                for a in 0..3 {
                    let g = geom.global_index(a, loc[a] + ng, ng);
                    let (p, q) = geom.cell_span(a, g);
                    lo[a] = p;
                    hi[a] = q;
                }
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let e = t[c] - analytic::product_3d_avg(lo, hi, t_end, ALPHA, l, 1.0);
                let v = mesh.cell_volume(c);
                num += v * e * e;
                vol += v;
            }
        }
    }
    (num / vol).sqrt()
}

// ───────────────────────── mode: ranks ─────────────────────────

/// Decomposition invariance: the same conduction run on 1, 2, 4 or 8 ranks must
/// produce the same global field. Launch under `mpirun`; `sweep.py` compares the
/// printed digests.
///
/// The stencil is 7-point with `ng = 1`, so a face-only [`HaloTopology`] is
/// sufficient and no diagonal ghost is read — stated here because a scheme that
/// *did* read one would silently get a stale value under the default topology.
fn mode_ranks(n: usize, steps: usize, amp: f64, forced: Option<[i32; 3]>) -> J {
    let len = 1.0;
    let l = [len, len, len];
    let bc = bc_all_dirichlet(0.0);
    let cfg = cfg_3d(n, len, amp);

    let world = get_mpi_world();
    let mut comm = MpiCommBackend::new(world);
    let size = comm.size();
    let rank = comm.rank();
    let global = [cfg.nx, cfg.ny, cfg.nz];
    let decomp = forced
        .unwrap_or_else(|| factor_decomposition(size, global).expect("rank count must decompose"));
    let pos = rank_position(rank, decomp);
    comm.set_processor_grid(decomp, pos);

    let mesh =
        UniformMesh::try_from_config_decomposed_with(&cfg, decomp, pos, HaloTopology::FaceOnly)
            .expect("halo plan must be constructible at this ng and decomposition");
    // This rank's global cell offset, from the partition arithmetic the mesh uses.
    let mut offset = [0usize; 3];
    for d in 0..3 {
        let base = global[d] / decomp[d] as usize;
        let rem = global[d] % decomp[d] as usize;
        let p = pos[d] as usize;
        offset[d] = if p < rem {
            p * (base + 1)
        } else {
            rem * (base + 1) + (p - rem) * base
        };
    }
    let dims = mesh.dims();
    let geom = Geom::new(&cfg, offset, bc);
    let (interior_dev, ghost_dev) = spacing_deviation(&mesh, &geom);
    let mut s = Solve::wrap(mesh, geom);
    s.init(|lo, hi| analytic::product_3d_avg(lo, hi, 0.0, ALPHA, l, 1.0));

    // dt must be identical on every rank: take the global max diagonal.
    let local_d = max_diagonal(&s.mesh, &s.geom, ALPHA);
    let global_d = -comm.all_reduce_min_f64(-local_d);
    let dt = 0.5 / global_d;
    s.advance(dt, steps, &comm, |_, _, _| {});

    let total_h = comm.all_reduce_sum_f64(s.enthalpy());
    let dev_i = -comm.all_reduce_min_f64(-interior_dev);
    let dev_g = -comm.all_reduce_min_f64(-ghost_dev);

    // Gather the interior field to rank 0 in global index order; the header
    // carries the sender's offset and extent so rank 0 assumes no layout.
    let mut payload: Vec<f64> = Vec::with_capacity(6 + dims.iter().product::<usize>());
    for v in offset {
        payload.push(v as f64);
    }
    for v in dims {
        payload.push(v as f64);
    }
    payload.extend(s.snapshot());

    if rank != 0 {
        comm.send_f64(0, &payload);
        comm.barrier();
        finalize_mpi();
        process::exit(0);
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

    let d = digest(&gathered);
    let l2 = {
        // L2 against the analytic cell average, recomputed globally on rank 0.
        let geom = Geom::new(&cfg, [0, 0, 0], bc);
        let mut num = 0.0;
        let mut vol = 0.0;
        for i in 0..global[0] {
            for j in 0..global[1] {
                for k in 0..global[2] {
                    let loc = [i, j, k];
                    let mut lo = [0.0; 3];
                    let mut hi = [0.0; 3];
                    let mut v = 1.0;
                    for a in 0..3 {
                        let (p, q) = geom.cell_span(a, loc[a] as i64);
                        lo[a] = p;
                        hi[a] = q;
                        v *= q - p;
                    }
                    let e = gathered[gidx(loc)]
                        - analytic::product_3d_avg(lo, hi, dt * steps as f64, ALPHA, l, 1.0);
                    num += v * e * e;
                    vol += v;
                }
            }
        }
        (num / vol).sqrt()
    };

    println!("RESULT mode=ranks ranks={size} digest={d:016x}");
    J::obj(vec![
        ("mode", J::s("ranks")),
        (
            "title",
            J::s("decomposition invariance of a transient conduction run"),
        ),
        ("tier", J::s("decomposition invariance")),
        ("ranks", J::I(size as i64)),
        (
            "decomp",
            J::A(decomp.iter().map(|&v| J::I(v as i64)).collect()),
        ),
        ("n", J::I(n as i64)),
        ("stretch_amp", J::N(amp)),
        (
            "halo_topology",
            J::s("FaceOnly (7-point stencil, ng = 1, no diagonal ghost read)"),
        ),
        ("steps", J::I(steps as i64)),
        ("dt", J::N(dt)),
        ("t_end", J::N(dt * steps as f64)),
        ("digest_hex", J::s(&format!("{d:016x}"))),
        ("total_enthalpy", J::N(total_h)),
        ("l2_vs_analytic", J::N(l2)),
        ("interior_spacing_max_rel_dev", J::N(dev_i)),
        ("ghost_spacing_max_rel_dev", J::N(dev_g)),
    ])
}

// ───────────────────────── budget / CLI ─────────────────────────

/// Wall-clock cap. Every mode checks it before starting a new rung and records
/// anything it skipped as `withheld` in its JSON, rather than silently trimming
/// the ladder.
struct Budget {
    start: Instant,
    max_secs: f64,
}

impl Budget {
    fn elapsed(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
    fn exhausted(&self) -> bool {
        self.elapsed() > self.max_secs
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: bench_conduction_transient <mode> [options]

modes (serial, bare `cargo run`):
  selfcheck      analytic forms vs. the PDE, its BCs and its IC
  case-a         semi-infinite slab, step surface temperature (erfc)
  case-b         finite slab, Dirichlet ends (eigenfunction series)
  case-c         3-D product mode, uniform and stretched
  time-ladder    temporal order at fixed grid
  maxprinciple   maximum principle at the stability limit
  enthalpy       insulated total-enthalpy conservation
  amr            AMR restriction of a transient field

mode (needs mpirun):
  ranks          1/2/4/8-rank field digest

options:
  --out PATH       write this mode's JSON here
  --max-secs S     wall-clock cap (default 900)
  --levels a,b,..  override the refinement ladder
  --ranks-n N      grid size for `ranks` (default 25; odd on purpose, see the
                   comment on `ranks_n` in main)
  --ranks-steps N  steps for `ranks` (default 300)
  --ranks-uniform  run `ranks` on a uniform mesh instead of stretched
  --decomp a,b,c   force the process grid for `ranks`"
    );
    process::exit(64)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let mode = args[1].clone();
    let mut out: Option<String> = None;
    let mut max_secs = 900.0f64;
    let mut levels: Option<Vec<usize>> = None;
    // 25, not 24, and odd on purpose. The stretch map `g` is symmetric about
    // `xi = 1/2` (`g(1-xi) = 1 - g(xi)`), so with an even `n` a two-way split
    // lands exactly on that symmetry point, adjacent cell widths there are
    // equal, and `ghost_spacing_max_rel_dev` collapses to round-off (measured:
    // 1.31e-14 at n = 24) — a measurement that looks clean for the wrong reason.
    // An odd `n` puts the split off the symmetry point.
    let mut ranks_n = 25usize;
    let mut ranks_steps = 300usize;
    let mut ranks_amp = STRETCH_AMP;
    let mut forced: Option<[i32; 3]> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                out = Some(args[i + 1].clone());
                i += 2;
            }
            "--max-secs" => {
                max_secs = args[i + 1].parse().expect("--max-secs S");
                i += 2;
            }
            "--levels" => {
                levels = Some(
                    args[i + 1]
                        .split(',')
                        .map(|t| t.trim().parse().expect("--levels a,b,c"))
                        .collect(),
                );
                i += 2;
            }
            "--ranks-n" => {
                ranks_n = args[i + 1].parse().expect("--ranks-n N");
                i += 2;
            }
            "--ranks-steps" => {
                ranks_steps = args[i + 1].parse().expect("--ranks-steps N");
                i += 2;
            }
            "--ranks-uniform" => {
                ranks_amp = 0.0;
                i += 1;
            }
            "--decomp" => {
                let v: Vec<i32> = args[i + 1]
                    .split(',')
                    .map(|t| t.trim().parse().expect("--decomp a,b,c"))
                    .collect();
                assert_eq!(v.len(), 3, "--decomp needs three integers");
                forced = Some([v[0], v[1], v[2]]);
                i += 2;
            }
            other => {
                eprintln!("unknown argument: {other}");
                usage();
            }
        }
    }

    let budget = Budget {
        start: Instant::now(),
        max_secs,
    };
    let report = match mode.as_str() {
        "selfcheck" => mode_selfcheck(),
        "case-a" => mode_case_a(
            &levels.clone().unwrap_or(vec![128, 256, 512, 1024]),
            &budget,
        ),
        "case-b" => mode_case_b(&levels.clone().unwrap_or(vec![64, 128, 256, 512]), &budget),
        "case-c" => mode_case_c(&levels.clone().unwrap_or(vec![16, 24, 32, 48]), &budget),
        "time-ladder" => mode_time_ladder(&budget),
        "maxprinciple" => mode_maxprinciple(&budget),
        "enthalpy" => mode_enthalpy(&budget),
        "amr" => mode_amr(&budget),
        "ranks" => {
            let r = mode_ranks(ranks_n, ranks_steps, ranks_amp, forced);
            finish(r, out, &budget);
            finalize_mpi();
            return;
        }
        other => {
            eprintln!("unknown mode: {other}");
            usage();
        }
    };
    finish(report, out, &budget);
}

/// Stamp the report with the host and wall time, write it, and print the one-line
/// PASS/FAIL verdict the sweep parses.
fn finish(report: J, out: Option<String>, budget: &Budget) {
    let host = env::var("MAC_RUN_HOST").unwrap_or_else(|_| {
        fs::read_to_string("/etc/hostname")
            .map(|s| s.trim().to_string())
            .unwrap_or_else(|_| "unknown".to_string())
    });
    let arch = format!("{}-{}", env::consts::ARCH, env::consts::OS);
    let (mode, pass) = match &report {
        J::O(kv) => {
            let m = kv
                .iter()
                .find(|(k, _)| k == "mode")
                .map(|(_, v)| match v {
                    J::S(s) => s.clone(),
                    _ => "?".into(),
                })
                .unwrap_or_else(|| "?".into());
            let p = kv
                .iter()
                .find(|(k, _)| k == "pass")
                .map(|(_, v)| matches!(v, J::B(true)));
            (m, p)
        }
        _ => ("?".to_string(), None),
    };
    let stamped = match report {
        J::O(mut kv) => {
            kv.push(("host".into(), J::s(&host)));
            kv.push(("arch".into(), J::s(&arch)));
            kv.push(("wall_seconds".into(), J::N(budget.elapsed())));
            kv.push(("max_secs".into(), J::N(budget.max_secs)));
            J::O(kv)
        }
        other => other,
    };
    let text = stamped.to_string_pretty();
    if let Some(p) = &out {
        fs::write(p, &text).unwrap_or_else(|e| panic!("writing {p}: {e}"));
        eprintln!("wrote {p}");
    } else {
        print!("{text}");
    }
    match pass {
        Some(true) => println!(
            "VERDICT mode={mode} PASS host={host} arch={arch} wall={:.1}s",
            budget.elapsed()
        ),
        Some(false) => {
            println!(
                "VERDICT mode={mode} FAIL host={host} arch={arch} wall={:.1}s",
                budget.elapsed()
            );
            process::exit(1);
        }
        None => println!(
            "VERDICT mode={mode} NOGATE host={host} arch={arch} wall={:.1}s",
            budget.elapsed()
        ),
    }
}
