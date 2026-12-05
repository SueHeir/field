//! `bench_amr_conservation` — does FIELD's coarse/fine AMR interface actually
//! conserve under a strong shock?
//!
//! `field_amr`'s module docs claim conservation **by construction**: rather than
//! a separate reflux pass, `ForestMesh::for_each_face` emits one face per *fine*
//! sub-interface everywhere, so the solver's two-sided scatter sums the fine
//! fluxes into the coarse owner automatically. Its own conservation test runs 5
//! steps of a 1.1x pressure pulse and checks **mass**.
//!
//! The fleet's `dev_field_efvm` Sedov benchmark measured something else: a
//! Mach-320 blast on a `ForestMesh` with one level of refinement gained
//! **3.2e-2** of total energy over 2657 steps, while the *same* `ForestMesh`
//! with nothing refined, and a `UniformMesh` at the same resolution, both held
//! energy to **1.4e-13**. This benchmark is that defect reduced to FIELD's own
//! tree, with the controls that localise it, so the substrate can be fixed and
//! the fix gated here.
//!
//! # What is measured
//!
//! A strong blast (pressure ratio 1e6, peak Mach reported per case) in a closed
//! box with slip walls on all six sides, driven across a 2:1 refinement jump.
//! The box is closed, so **total mass and total energy are exactly conserved by
//! the continuum problem and by any conservative discretisation of it**; total
//! momentum changes only by the wall impulse, which the run accumulates.
//!
//! Four legs per resolution, chosen so that a failure is *localised* rather than
//! merely detected:
//!
//! | leg | mesh | coarse/fine faces | refined cells touch a domain boundary |
//! |---|---|---|---|
//! | `ref_interior` | `ForestMesh` | yes | no |
//! | `ref_boundary` | `ForestMesh` | yes | yes (the Sedov configuration) |
//! | `noref` | `ForestMesh`, empty refine list | no | — |
//! | `uniform` | `UniformMesh` | no | — |
//!
//! `noref` and `uniform` run at the refined legs' **finest** resolution, so all
//! four legs resolve the same finest length scale.
//!
//! Three independent residuals are reported, and together they say *which*
//! piece of the AMR machinery is at fault:
//!
//! 1. **`div_resid`** — the discrete divergence identity
//!    `Δ(Σ_c V_c U_c) + Σ_t Σ_boundary F·A dt = 0`. This holds iff the face list
//!    telescopes, i.e. iff every interior face's flux is added to one cell and
//!    subtracted from exactly one other with the matching area. It is the
//!    *hanging-face flux* check.
//! 2. **`wall_leak`** — the mass and energy carried through the slip walls,
//!    `Σ_t Σ_boundary F·A dt`. A slip wall passes exactly zero of both. This is
//!    the *boundary ghost* check.
//! 3. **`mass_drift` / `energy_drift`** — the raw closed-box drift, which is the
//!    sum of the two above and is what the Sedov benchmark measured.
//!
//! Plus static, solve-free mesh audits: per-cell face-area closure, the
//! unit-flux telescoping identity, a **ghost-aliasing** audit (how many ghost
//! cells are referenced by boundary faces belonging to *different* owners — the
//! `Face` contract says a boundary face's `other` is "the ghost cell on that
//! side", which a BC plugin fills from the owner, so sharing one ghost between
//! different owners makes the boundary condition ill-posed), and the two AMR
//! transfer identities (`restrict_to_base` conserves the cell integral,
//! `restrict(prolong(x)) == x`) so the prolongation/restriction operators are
//! either implicated or exonerated by measurement rather than by argument.
//!
//! Bands and rationale: see `README.md`. `sweep.py` drives the ladder, applies
//! the bands and regenerates the committed plot.

use field_amr::{ForestConfig, ForestMesh};
use field_core::{FvMesh, UniformMesh, UniformMeshConfig, Vec3};
use std::time::Instant;

// ─── gas and flux ────────────────────────────────────────────────────────────

/// Ratio of specific heats. Air; the same value the Sedov benchmark used.
const GAMMA: f64 = 1.4;

/// Conserved state `[rho, rho*u, rho*v, rho*w, rho*E]`.
type Cons = [f64; 5];

fn pressure(u: &Cons) -> f64 {
    let ke = 0.5 * (u[1] * u[1] + u[2] * u[2] + u[3] * u[3]) / u[0];
    (GAMMA - 1.0) * (u[4] - ke)
}

fn sound_speed(u: &Cons) -> f64 {
    (GAMMA * pressure(u) / u[0]).max(0.0).sqrt()
}

fn speed(u: &Cons) -> f64 {
    ((u[1] * u[1] + u[2] * u[2] + u[3] * u[3]).sqrt()) / u[0]
}

/// Physical Euler flux projected on `n`.
fn euler_flux_normal(u: &Cons, n: Vec3) -> Cons {
    let rho = u[0];
    let vel = [u[1] / rho, u[2] / rho, u[3] / rho];
    let un = vel[0] * n[0] + vel[1] * n[1] + vel[2] * n[2];
    let p = pressure(u);
    [
        rho * un,
        u[1] * un + p * n[0],
        u[2] * un + p * n[1],
        u[3] * un + p * n[2],
        (u[4] + p) * un,
    ]
}

/// HLLC approximate Riemann flux on a face with unit normal `n` (Toro, 3rd ed.,
/// §10.4, with Davis/Einfeldt wave-speed estimates). First-order: the face
/// states are the two cell means. The scheme is conservative *by construction*
/// for any wave speeds — which is the point: nothing in this flux can create or
/// destroy a conserved quantity, so every residual this benchmark reports is a
/// property of the mesh's face list and ghost layer, not of the flux.
fn hllc(ul: &Cons, ur: &Cons, n: Vec3) -> Cons {
    let rl = ul[0];
    let rr = ur[0];
    let vl = [ul[1] / rl, ul[2] / rl, ul[3] / rl];
    let vr = [ur[1] / rr, ur[2] / rr, ur[3] / rr];
    let unl = vl[0] * n[0] + vl[1] * n[1] + vl[2] * n[2];
    let unr = vr[0] * n[0] + vr[1] * n[1] + vr[2] * n[2];
    let pl = pressure(ul);
    let pr = pressure(ur);
    let al = (GAMMA * pl / rl).max(0.0).sqrt();
    let ar = (GAMMA * pr / rr).max(0.0).sqrt();

    let sl = (unl - al).min(unr - ar);
    let sr = (unl + al).max(unr + ar);

    let fl = euler_flux_normal(ul, n);
    let fr = euler_flux_normal(ur, n);
    if sl >= 0.0 {
        return fl;
    }
    if sr <= 0.0 {
        return fr;
    }
    let denom = rl * (sl - unl) - rr * (sr - unr);
    if denom == 0.0 {
        // Degenerate: fall back to HLL.
        let mut f = [0.0; 5];
        for k in 0..5 {
            f[k] = (sr * fl[k] - sl * fr[k] + sl * sr * (ur[k] - ul[k])) / (sr - sl);
        }
        return f;
    }
    let sm = (pr - pl + rl * unl * (sl - unl) - rr * unr * (sr - unr)) / denom;

    let star = |u: &Cons, p: f64, un: f64, s: f64| -> Cons {
        let rho = u[0];
        let f = rho * (s - un) / (s - sm);
        let dv = sm - un;
        [
            f,
            f * (u[1] / rho + dv * n[0]),
            f * (u[2] / rho + dv * n[1]),
            f * (u[3] / rho + dv * n[2]),
            f * (u[4] / rho + dv * (sm + p / (rho * (s - un)))),
        ]
    };
    if sm >= 0.0 {
        let us = star(ul, pl, unl, sl);
        let mut f = [0.0; 5];
        for k in 0..5 {
            f[k] = fl[k] + sl * (us[k] - ul[k]);
        }
        f
    } else {
        let us = star(ur, pr, unr, sr);
        let mut f = [0.0; 5];
        for k in 0..5 {
            f[k] = fr[k] + sr * (us[k] - ur[k]);
        }
        f
    }
}

// ─── the run ─────────────────────────────────────────────────────────────────

/// Geometry and physics shared by every leg of the ladder, so the four legs are
/// the *same* problem on four meshes.
struct Problem {
    /// Domain bounds.
    lo: Vec3,
    hi: Vec3,
    /// Blast: uniform high pressure inside this radius of the origin.
    r_dep: f64,
    p_hi: f64,
    p_amb: f64,
    rho0: f64,
    /// Refine coarse cells whose centre is inside this radius (in x,y).
    r_refine: f64,
    t_end: f64,
    cfl: f64,
    /// Report the running residuals at these times (and at `t_end`).
    gates: Vec<f64>,
    max_secs: f64,
}

impl Problem {
    fn new(t_end: f64, cfl: f64, max_secs: f64) -> Self {
        Problem {
            lo: [-0.6, -0.6, -0.15],
            hi: [0.6, 0.6, 0.15],
            r_dep: 0.1,
            p_hi: 1.0,
            p_amb: 1.0e-6,
            rho0: 1.0,
            r_refine: 0.3,
            t_end,
            cfl,
            gates: vec![0.25 * t_end, 0.5 * t_end, 0.75 * t_end, t_end],
            max_secs,
        }
    }

    fn init(&self, x: Vec3) -> Cons {
        let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        let p = if r2 < self.r_dep * self.r_dep {
            self.p_hi
        } else {
            self.p_amb
        };
        [self.rho0, 0.0, 0.0, 0.0, p / (GAMMA - 1.0)]
    }
}

/// One gate-time sample of every residual the benchmark gates.
struct Sample {
    t: f64,
    step: u64,
    mass_drift: f64,
    energy_drift: f64,
    mom_resid: f64,
    div_resid: f64,
    wall_mass_leak: f64,
    wall_energy_leak: f64,
    max_mach: f64,
    max_mach_ambient: f64,
    min_rho: f64,
    min_p: f64,
}

struct RunResult {
    samples: Vec<Sample>,
    steps: u64,
    t_final: f64,
    timed_out: bool,
    mass0: f64,
    energy0: f64,
    n_cells_total: usize,
    n_cells_local: usize,
    wall_seconds: f64,
}

/// Neumaier-compensated accumulator.
///
/// The reductions here have to be sharper than the residuals they measure. A
/// naive sum of `V_c U_c` over `O(10^5)` cells whose values span six orders of
/// magnitude (a blast core next to a 1e-6 ambient) absorbs the small terms into
/// the large accumulator, and because the spatial distribution changes during
/// the run, that absorption error does *not* cancel between `t = 0` and `t_end`:
/// measured naively it reached **2.1e-12** at the finest rung, within a factor of
/// 5 of the 1e-11 band, which would have made the gate a measurement of the
/// diagnostic rather than of the mesh. Compensated summation puts every
/// reduction back at round-off, ~1e-15.
#[derive(Clone, Copy, Default)]
struct Kahan {
    sum: f64,
    c: f64,
}

impl Kahan {
    fn add(&mut self, v: f64) {
        let t = self.sum + v;
        if self.sum.abs() >= v.abs() {
            self.c += (self.sum - t) + v;
        } else {
            self.c += (v - t) + self.sum;
        }
        self.sum = t;
    }
    fn total(&self) -> f64 {
        self.sum + self.c
    }
}

fn totals<M: FvMesh>(mesh: &M, u: &[Cons]) -> Cons {
    let mut acc = [Kahan::default(); 5];
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let v = mesh.cell_volume(c);
        for k in 0..5 {
            acc[k].add(u[c][k] * v);
        }
    }
    let mut t = [0.0; 5];
    for k in 0..5 {
        t[k] = acc[k].total();
    }
    t
}

/// Fill every physical-boundary ghost from its owner with a slip wall: reflect
/// the wall-normal momentum, copy the rest.
///
/// This is deliberately the *exact* pattern `dev_field_efvm`'s `boundary_system`
/// uses (and the only pattern `Face`'s contract permits): one write per
/// boundary face into `Face::other`. If two boundary faces with different
/// owners share one ghost cell, the last write wins and the wall is wrong for
/// every other owner — which is what the ghost-aliasing audit counts.
fn apply_slip_walls<M: FvMesh>(mesh: &M, u: &mut [Cons]) {
    mesh.for_each_face(&mut |f| {
        if let Some(p) = f.patch {
            let axis = (p / 2) as usize;
            let mut g = u[f.owner];
            g[1 + axis] = -g[1 + axis];
            u[f.other] = g;
        }
    });
}

/// Assemble the flux divergence and the outward boundary flux integral.
fn flux_divergence<M: FvMesh>(mesh: &M, u: &[Cons], rhs: &mut [Cons]) -> Cons {
    for r in rhs.iter_mut() {
        *r = [0.0; 5];
    }
    let mut bnd = [Kahan::default(); 5];
    mesh.for_each_face(&mut |f| {
        let an = f.area_normal;
        let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
        if area == 0.0 {
            return;
        }
        let nhat = [an[0] / area, an[1] / area, an[2] / area];
        let fnorm = hllc(&u[f.owner], &u[f.other], nhat);
        let wo = area / mesh.cell_volume(f.owner);
        for k in 0..5 {
            rhs[f.owner][k] -= fnorm[k] * wo;
        }
        if f.patch.is_none() {
            if mesh.is_local_cell(f.other) {
                let wn = area / mesh.cell_volume(f.other);
                for k in 0..5 {
                    rhs[f.other][k] += fnorm[k] * wn;
                }
            }
        } else {
            for k in 0..5 {
                bnd[k].add(fnorm[k] * area);
            }
        }
    });
    let mut out = [0.0; 5];
    for k in 0..5 {
        out[k] = bnd[k].total();
    }
    out
}

fn run<M: FvMesh>(mesh: &M, prob: &Problem, h_min: f64) -> RunResult {
    let n = mesh.n_cells_total();
    let mut u: Vec<Cons> = (0..n).map(|c| prob.init(mesh.cell_centroid(c))).collect();
    apply_slip_walls(mesh, &mut u);
    let mut rhs: Vec<Cons> = vec![[0.0; 5]; n];

    let t0 = totals(mesh, &u);
    let mass0 = t0[0];
    let energy0 = t0[4];
    let c0 = (GAMMA * prob.p_hi / prob.rho0).sqrt();
    let mom_scale = mass0 * c0;

    // Running integral of the outward boundary flux: Δ(Σ V U) = −∫ Σ_b F·A dt.
    let mut impulse = [Kahan::default(); 5];
    let mut wall_mass = Kahan::default();
    let mut wall_energy = Kahan::default();
    let mut max_mach = 0.0f64;
    let mut max_speed = 0.0f64;
    let c_amb = (GAMMA * prob.p_amb / prob.rho0).sqrt();
    let mut min_rho = f64::INFINITY;
    let mut min_p = f64::INFINITY;

    let mut t = 0.0f64;
    let mut step = 0u64;
    let mut samples = Vec::new();
    let mut gate_i = 0usize;
    let clock = Instant::now();
    let mut timed_out = false;

    loop {
        // CFL from the finest cell width (the generic-mesh `cell_volume^(1/3)`
        // estimate is wrong for anisotropic cells, so the width is passed in).
        let mut lambda = 0.0f64;
        for c in 0..n {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let uc = &u[c];
            if uc[0] <= 0.0 {
                continue;
            }
            let a = sound_speed(uc);
            let s = speed(uc);
            min_rho = min_rho.min(uc[0]);
            min_p = min_p.min(pressure(uc));
            max_speed = max_speed.max(s);
            if a > 0.0 {
                max_mach = max_mach.max(s / a);
            }
            lambda = lambda.max(3.0 * (s + a) / h_min);
        }
        let mut dt = if lambda > 0.0 {
            prob.cfl / lambda
        } else {
            f64::INFINITY
        };

        let mut at_gate = false;
        if gate_i < prob.gates.len() && t + dt >= prob.gates[gate_i] - 1e-15 {
            dt = prob.gates[gate_i] - t;
            at_gate = true;
        }
        if dt <= 0.0 {
            at_gate = true;
            dt = 0.0;
        }

        if dt > 0.0 {
            let bnd = flux_divergence(mesh, &u, &mut rhs);
            for k in 0..5 {
                impulse[k].add(bnd[k] * dt);
            }
            wall_mass.add(bnd[0] * dt);
            wall_energy.add(bnd[4] * dt);
            for c in 0..n {
                if !mesh.is_local_cell(c) {
                    continue;
                }
                for k in 0..5 {
                    u[c][k] += dt * rhs[c][k];
                }
            }
            apply_slip_walls(mesh, &mut u);
            t += dt;
            step += 1;
        }

        if at_gate {
            let tt = totals(mesh, &u);
            let mut div = 0.0f64;
            let scale = [mass0, mom_scale, mom_scale, mom_scale, energy0];
            let mut mom = 0.0f64;
            for k in 0..5 {
                let r = ((tt[k] - t0[k]) + impulse[k].total()).abs() / scale[k];
                div = div.max(r);
                if (1..4).contains(&k) {
                    mom = mom.max(r);
                }
            }
            samples.push(Sample {
                t,
                step,
                mass_drift: (tt[0] - t0[0]).abs() / mass0,
                energy_drift: (tt[4] - t0[4]).abs() / energy0,
                mom_resid: mom,
                div_resid: div,
                wall_mass_leak: wall_mass.total().abs() / mass0,
                wall_energy_leak: wall_energy.total().abs() / energy0,
                max_mach,
                max_mach_ambient: max_speed / c_amb,
                min_rho,
                min_p,
            });
            gate_i += 1;
        }

        if gate_i >= prob.gates.len() || t >= prob.t_end - 1e-14 {
            break;
        }
        if clock.elapsed().as_secs_f64() > prob.max_secs {
            timed_out = true;
            break;
        }
    }

    RunResult {
        samples,
        steps: step,
        t_final: t,
        timed_out,
        mass0,
        energy0,
        n_cells_total: n,
        n_cells_local: (0..n).filter(|&c| mesh.is_local_cell(c)).count(),
        wall_seconds: clock.elapsed().as_secs_f64(),
    }
}

// ─── static mesh audits (no solve) ───────────────────────────────────────────

struct MeshAudit {
    /// Max over local cells of |Σ signed face areas| per axis (closed control
    /// volume). Nonzero means the face list is not geometrically consistent.
    area_closure: f64,
    /// Unit-flux telescoping residual: `Σ_local V_c rhs_c + Σ_boundary A` must
    /// vanish. This is the hanging-face emission identity.
    telescope: f64,
    /// Ghost cells referenced by boundary faces with two or more *distinct*
    /// owners. Each such ghost makes the owner-only boundary condition
    /// ill-posed: one ghost cannot hold the mirror state of several owners.
    aliased_ghosts: usize,
    /// Boundary faces attached to an aliased ghost.
    aliased_faces: usize,
    n_faces: usize,
    n_boundary_faces: usize,
    n_coarse_fine_faces: usize,
}

fn audit<M: FvMesh>(mesh: &M, n_cf: usize) -> MeshAudit {
    let n = mesh.n_cells_total();
    let mut net = vec![[0.0f64; 3]; n];
    let mut rhs = vec![0.0f64; n];
    let mut boundary_area_acc = Kahan::default();
    let mut n_faces = 0usize;
    let mut n_bnd = 0usize;
    // ghost cell -> (first owner seen, number of distinct owners, faces)
    let mut ghost_owner: Vec<usize> = vec![usize::MAX; n];
    let mut ghost_alias: Vec<bool> = vec![false; n];
    let mut ghost_faces: Vec<usize> = vec![0; n];

    mesh.for_each_face(&mut |f| {
        n_faces += 1;
        let an = f.area_normal;
        let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
        for d in 0..3 {
            net[f.owner][d] -= an[d];
            if f.patch.is_none() {
                net[f.other][d] += an[d];
            }
        }
        rhs[f.owner] -= area / mesh.cell_volume(f.owner);
        if f.patch.is_none() {
            if mesh.is_local_cell(f.other) {
                rhs[f.other] += area / mesh.cell_volume(f.other);
            }
        } else {
            n_bnd += 1;
            boundary_area_acc.add(area);
            ghost_faces[f.other] += 1;
            if ghost_owner[f.other] == usize::MAX {
                ghost_owner[f.other] = f.owner;
            } else if ghost_owner[f.other] != f.owner {
                ghost_alias[f.other] = true;
            }
        }
    });

    let boundary_area = boundary_area_acc.total();

    let mut area_closure = 0.0f64;
    for c in 0..n {
        if mesh.is_local_cell(c) {
            for d in 0..3 {
                area_closure = area_closure.max(net[c][d].abs());
            }
        }
    }
    // Compensated, for the same reason the run's reductions are: each
    // `rhs_c * V_c` is the *sum of the cell's face areas*, which is far larger
    // than the boundary area this residual is normalised by, and the identity
    // is pure cancellation across O(10^6) of them. Summed naively this reached
    // 1.6e-12 at the finest rung -- a measurement of the diagnostic, not of the
    // mesh. Compensated it is 1e-16 there.
    let total = {
        let mut acc = Kahan::default();
        for c in 0..n {
            if mesh.is_local_cell(c) {
                acc.add(rhs[c] * mesh.cell_volume(c));
            }
        }
        acc.total()
    };
    let scale = boundary_area.max(1.0);
    let aliased_ghosts = (0..n).filter(|&c| ghost_alias[c]).count();
    let aliased_faces: usize = (0..n)
        .filter(|&c| ghost_alias[c])
        .map(|c| ghost_faces[c])
        .sum();

    MeshAudit {
        area_closure,
        telescope: (total + boundary_area).abs() / scale,
        aliased_ghosts,
        aliased_faces,
        n_faces,
        n_boundary_faces: n_bnd,
        n_coarse_fine_faces: n_cf,
    }
}

/// The two AMR transfer identities, measured on the mesh actually being run, so
/// the prolongation/restriction operators are exonerated (or implicated) by
/// measurement rather than by argument.
struct TransferAudit {
    /// `|Σ_leaf V u − Σ_base V_base R(u)| / |Σ_leaf V u|`, ghost cells included
    /// on both levels (the operator is defined on all of them).
    restrict_integral_rel: f64,
    /// `max |R(P(x)) − x|` over base cells with any child.
    rpx_max_abs: f64,
}

fn transfer_audit(mesh: &ForestMesh, prob: &Problem) -> TransferAudit {
    let n = mesh.n_cells_total();
    let nb = mesh.n_base_cells_total();
    let field: Vec<f64> = (0..n)
        .map(|c| {
            let p = mesh.cell_centroid(c);
            1.0 + 0.7 * (3.1 * p[0]).sin() + 0.4 * (2.3 * p[1]).cos() + 0.2 * p[2]
        })
        .collect();
    let mut base = vec![0.0; nb];
    mesh.restrict_to_base(&field, &mut base);

    // Child volume per base cell, recovered the same way the operator does it.
    let mut vol = vec![0.0; nb];
    let bd = mesh.base_dims();
    let lo = prob.lo;
    // Recover each leaf's base cell from its centroid: a leaf centre is always
    // strictly inside its parent, so the floor is unambiguous.
    let dc = [
        (prob.hi[0] - lo[0]) / (bd[0] - 2) as f64,
        (prob.hi[1] - lo[1]) / (bd[1] - 2) as f64,
        (prob.hi[2] - lo[2]) / (bd[2] - 2) as f64,
    ];
    let mut leaf_acc = Kahan::default();
    for c in 0..n {
        let p = mesh.cell_centroid(c);
        let mut ci = [0usize; 3];
        for a in 0..3 {
            let f = ((p[a] - lo[a]) / dc[a]).floor() + 1.0;
            ci[a] = f.max(0.0).min((bd[a] - 1) as f64) as usize;
        }
        let b = (ci[0] * bd[1] + ci[1]) * bd[2] + ci[2];
        let v = mesh.cell_volume(c);
        vol[b] += v;
        leaf_acc.add(field[c] * v);
    }
    let leaf_sum = leaf_acc.total();
    let base_sum = {
        let mut acc = Kahan::default();
        for b in 0..nb {
            acc.add(base[b] * vol[b]);
        }
        acc.total()
    };
    let restrict_integral_rel = (base_sum - leaf_sum).abs() / leaf_sum.abs().max(1e-300);

    // An **O(1)** probe field. `R(P(x)) = x` is reported as a max *absolute*
    // difference, so the probe must not grow with the cell count or the band
    // stops meaning anything: an earlier `0.3 + 0.017 * b` reached ~1e4 at the
    // finest rung, where a 1.8e-12 absolute difference is 1.8e-16 *relative* --
    // round-off reported as a hundredfold band violation.
    let x: Vec<f64> = (0..nb)
        .map(|b| 0.3 + 0.7 * (0.0031 * b as f64).sin() - 0.25 * (0.137 * b as f64).cos())
        .collect();
    let mut p = vec![0.0; n];
    mesh.prolong_from_base(&x, &mut p);
    let mut back = vec![0.0; nb];
    mesh.restrict_to_base(&p, &mut back);
    let mut rpx = 0.0f64;
    for b in 0..nb {
        if vol[b] > 0.0 {
            rpx = rpx.max((back[b] - x[b]).abs());
        }
    }
    TransferAudit {
        restrict_integral_rel,
        rpx_max_abs: rpx,
    }
}

// ─── mesh construction ───────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Leg {
    /// `ForestMesh`, refined block strictly interior on every axis.
    RefInterior,
    /// `ForestMesh`, refined block spanning the full z extent, so refined cells
    /// touch the z walls — the `dev_field_efvm` Sedov configuration (`ncz = 1`
    /// makes *every* refined cell a boundary cell).
    RefBoundary,
    /// `ForestMesh` with an empty refine list, at the refined legs' finest h.
    NoRef,
    /// `UniformMesh` at the refined legs' finest h.
    Uniform,
}

impl Leg {
    fn parse(s: &str) -> Leg {
        match s {
            "ref_interior" => Leg::RefInterior,
            "ref_boundary" => Leg::RefBoundary,
            "noref" => Leg::NoRef,
            "uniform" => Leg::Uniform,
            o => panic!("--leg must be ref_interior|ref_boundary|noref|uniform, got {o}"),
        }
    }
    fn label(self) -> &'static str {
        match self {
            Leg::RefInterior => "ref_interior",
            Leg::RefBoundary => "ref_boundary",
            Leg::NoRef => "noref",
            Leg::Uniform => "uniform",
        }
    }
}

fn forest_config(prob: &Problem, n: usize, leg: Leg) -> ForestConfig {
    assert!(n % 4 == 0, "--n must be a multiple of 4");
    let ncz = n / 4;
    let dc = (prob.hi[0] - prob.lo[0]) / n as f64;
    let mut refine = Vec::new();
    if leg != Leg::NoRef {
        for i in 0..n {
            for j in 0..n {
                let x = prob.lo[0] + (i as f64 + 0.5) * dc;
                let y = prob.lo[1] + (j as f64 + 0.5) * dc;
                if x * x + y * y >= prob.r_refine * prob.r_refine {
                    continue;
                }
                for k in 0..ncz {
                    // `RefInterior` keeps the block off every domain boundary;
                    // `RefBoundary` spans the full z extent.
                    if leg == Leg::RefInterior && (k == 0 || k + 1 == ncz) {
                        continue;
                    }
                    refine.push([i, j, k]);
                }
            }
        }
    }
    ForestConfig {
        ncx: n,
        ncy: n,
        ncz,
        bounds_lo: prob.lo,
        bounds_hi: prob.hi,
        refine,
    }
}

// ─── JSON ────────────────────────────────────────────────────────────────────

fn f(x: f64) -> String {
    if x.is_finite() {
        format!("{x:.12e}")
    } else {
        "null".to_string()
    }
}

fn main() {
    let mut leg = Leg::RefBoundary;
    let mut n = 16usize;
    let mut t_end = 0.8f64;
    let mut cfl = 0.4f64;
    let mut max_secs = 900.0f64;
    let mut out: Option<String> = None;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].clone();
        let val = || -> String {
            args.get(i + 1)
                .cloned()
                .unwrap_or_else(|| panic!("missing value for {key}"))
        };
        match key.as_str() {
            "--leg" => leg = Leg::parse(&val()),
            "--n" => n = val().parse().expect("--n"),
            "--t-end" => t_end = val().parse().expect("--t-end"),
            "--cfl" => cfl = val().parse().expect("--cfl"),
            "--max-secs" => max_secs = val().parse().expect("--max-secs"),
            "--out" => out = Some(val()),
            o => panic!("unknown argument {o}"),
        }
        i += 2;
    }

    let prob = Problem::new(t_end, cfl, max_secs);
    // The refined legs' finest cell width; the controls run at that width.
    let dc_coarse = (prob.hi[0] - prob.lo[0]) / n as f64;
    let h_fine = dc_coarse / 2.0;

    let (res, aud, transfer, n_coarse, n_fine, mesh_name) = match leg {
        Leg::Uniform => {
            let cfg = UniformMeshConfig {
                nx: 2 * n,
                ny: 2 * n,
                nz: 2 * (n / 4),
                ng: 1,
                bounds_lo: prob.lo,
                bounds_hi: prob.hi,
                // Added when `UniformMeshConfig` grew an x grading axis; this
                // leg is a uniform mesh, so `None` is what it already did.
                x_edges: None,
                y_edges: None,
                z_edges: None,
            };
            let mesh = UniformMesh::from_config(&cfg);
            let a = audit(&mesh, 0);
            let r = run(&mesh, &prob, h_fine);
            (r, a, None, mesh.n_cells_total(), 0usize, "UniformMesh")
        }
        _ => {
            // `NoRef` runs an unrefined forest at the *fine* resolution, so all
            // four legs resolve the same finest length scale.
            let base_n = if leg == Leg::NoRef { 2 * n } else { n };
            let cfg = forest_config(&prob, base_n, leg);
            let mesh = ForestMesh::from_config(&cfg);
            let mut n_cf = 0usize;
            {
                use field_core::AdaptiveMesh;
                mesh.for_each_coarse_fine_face(&mut |_| n_cf += 1);
            }
            let a = audit(&mesh, n_cf);
            let t = transfer_audit(&mesh, &prob);
            let (nc, nf) = mesh.level_counts();
            let r = run(
                &mesh,
                &prob,
                if leg == Leg::NoRef {
                    dc_coarse / 2.0
                } else {
                    h_fine
                },
            );
            (r, a, Some(t), nc, nf, "ForestMesh")
        }
    };

    let mut s = String::new();
    s.push_str("{\n");
    s.push_str(&format!("  \"leg\": \"{}\",\n", leg.label()));
    s.push_str(&format!("  \"mesh\": \"{mesh_name}\",\n"));
    let host = std::process::Command::new("hostname")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|h| h.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    s.push_str(&format!("  \"host\": \"{host}\",\n"));
    s.push_str(&format!("  \"arch\": \"{}\",\n", std::env::consts::ARCH));
    s.push_str(&format!("  \"n_coarse_base\": {n},\n"));
    s.push_str(&format!("  \"h_fine\": {},\n", f(h_fine)));
    s.push_str(&format!("  \"gamma\": {},\n", f(GAMMA)));
    s.push_str(&format!("  \"p_ratio\": {},\n", f(prob.p_hi / prob.p_amb)));
    s.push_str(&format!("  \"p_amb\": {},\n", f(prob.p_amb)));
    s.push_str(&format!("  \"r_dep\": {},\n", f(prob.r_dep)));
    s.push_str(&format!("  \"r_refine\": {},\n", f(prob.r_refine)));
    s.push_str(&format!("  \"cfl\": {},\n", f(prob.cfl)));
    s.push_str(&format!("  \"t_end\": {},\n", f(prob.t_end)));
    s.push_str(&format!("  \"t_final\": {},\n", f(res.t_final)));
    s.push_str(&format!("  \"steps\": {},\n", res.steps));
    s.push_str(&format!("  \"timed_out\": {},\n", res.timed_out));
    s.push_str(&format!("  \"wall_seconds\": {},\n", f(res.wall_seconds)));
    s.push_str(&format!("  \"n_cells_total\": {},\n", res.n_cells_total));
    s.push_str(&format!("  \"n_cells_local\": {},\n", res.n_cells_local));
    s.push_str(&format!("  \"n_leaves_coarse\": {n_coarse},\n"));
    s.push_str(&format!("  \"n_leaves_fine\": {n_fine},\n"));
    s.push_str(&format!("  \"n_faces\": {},\n", aud.n_faces));
    s.push_str(&format!(
        "  \"n_boundary_faces\": {},\n",
        aud.n_boundary_faces
    ));
    s.push_str(&format!(
        "  \"n_coarse_fine_faces\": {},\n",
        aud.n_coarse_fine_faces
    ));
    s.push_str(&format!(
        "  \"audit_area_closure\": {},\n",
        f(aud.area_closure)
    ));
    s.push_str(&format!("  \"audit_telescope\": {},\n", f(aud.telescope)));
    s.push_str(&format!(
        "  \"audit_aliased_ghosts\": {},\n",
        aud.aliased_ghosts
    ));
    s.push_str(&format!(
        "  \"audit_aliased_boundary_faces\": {},\n",
        aud.aliased_faces
    ));
    match &transfer {
        Some(t) => {
            s.push_str(&format!(
                "  \"audit_restrict_integral_rel\": {},\n  \"audit_rpx_max_abs\": {},\n",
                f(t.restrict_integral_rel),
                f(t.rpx_max_abs)
            ));
        }
        None => {
            s.push_str("  \"audit_restrict_integral_rel\": null,\n  \"audit_rpx_max_abs\": null,\n")
        }
    }
    s.push_str(&format!("  \"mass0\": {},\n", f(res.mass0)));
    s.push_str(&format!("  \"energy0\": {},\n", f(res.energy0)));
    s.push_str("  \"samples\": [\n");
    for (i, g) in res.samples.iter().enumerate() {
        s.push_str(&format!(
            "    {{\"t\": {}, \"step\": {}, \"mass_drift\": {}, \"energy_drift\": {}, \"mom_resid\": {}, \"div_resid\": {}, \"wall_mass_leak\": {}, \"wall_energy_leak\": {}, \"max_mach\": {}, \"max_mach_ambient\": {}, \"min_rho\": {}, \"min_p\": {}}}{}\n",
            f(g.t), g.step, f(g.mass_drift), f(g.energy_drift), f(g.mom_resid), f(g.div_resid),
            f(g.wall_mass_leak), f(g.wall_energy_leak), f(g.max_mach), f(g.max_mach_ambient), f(g.min_rho), f(g.min_p),
            if i + 1 == res.samples.len() { "" } else { "," }
        ));
    }
    s.push_str("  ]\n}\n");

    match out {
        Some(p) => std::fs::write(&p, &s).unwrap_or_else(|e| panic!("write {p}: {e}")),
        None => print!("{s}"),
    }
}
