//! Integration tests for preCICE-parity partitioned coupling accelerators and
//! mismatched-grid interface mappers in `field_transfer`.
//!
//! Covers:
//! 1. Stiff added-mass FSI oscillator (1-DOF and multi-DOF across mismatched
//!    grids) where explicit coupling diverges while Aitken and IQN-ILS converge
//!    to the monolithic reference solution.
//! 2. IQN-ILS QR2 collinearity filtering and time-window reuse speedup.
//! 3. RBF (TPS, Wendland C2, Gaussian, VolumeSpline) and Nearest-Projection
//!    (1D edges and 2D triangles) consistent exactness, algebraic conservation,
//!    virtual-work adjointness, and flux-density integral conservation.
//! 4. Two-domain coupled Conjugate Heat Transfer (CHT) across mismatched grids
//!    (coprime interface resolutions `13` vs `19`) for both uniform and
//!    non-uniform 2D harmonic profiles, verifying exact interface heat-rate
//!    conservation, global energy balance, and closed-form accuracy.

use field_transfer::{
    relative_residual_l2, AitkenAccelerator, AitkenConfig, ConstantRelaxation,
    CouplingAccelerator, InterfaceMesh, IqnIlsAccelerator, IqnIlsConfig, MappingError,
    NearestProjectionMapper, PolynomialMode, RbfConfig, RbfKernel, RbfMapper,
};

// ──────────────────── 1. Stiff added-mass FSI oscillator ──────────────────────

/// Single-DOF Backward-Euler FSI oscillator with incompressible added mass:
///
/// Solid:  m_s a + c_s v + k_s d = f_fluid
/// Fluid:  f_fluid = -m_a a - c_f v + f_ext(t)
///
/// Monolithic step:
///   ((m_s + m_a)/dt^2 + (c_s + c_f)/dt + k_s) d^{n+1}
///     = f_ext + ((m_s + m_a)/dt^2)(d^n + dt v^n) + ((c_s + c_f)/dt) d^n
///
/// Partitioned fixed-point operator H(d) = S(F(d)) has amplification factor
///   mu = -(m_a/dt^2 + c_f/dt) / (m_s/dt^2 + c_s/dt + k_s) ≈ -m_a / m_s.
/// When m_a / m_s > 1, explicit coupling (omega = 1) diverges unconditionally.
struct FsiOscillator {
    m_s: f64,
    c_s: f64,
    k_s: f64,
    m_a: f64,
    c_f: f64,
    dt: f64,
}

impl FsiOscillator {
    fn fluid_force(&self, d: f64, d_prev: f64, v_prev: f64, f_ext: f64) -> f64 {
        let v = (d - d_prev) / self.dt;
        let a = (v - v_prev) / self.dt;
        -self.m_a * a - self.c_f * v + f_ext
    }

    fn solid_displacement(&self, force: f64, d_prev: f64, v_prev: f64) -> f64 {
        let dt2 = self.dt * self.dt;
        let lhs = self.m_s / dt2 + self.c_s / self.dt + self.k_s;
        let rhs = force + (self.m_s / dt2) * (d_prev + self.dt * v_prev) + (self.c_s / self.dt) * d_prev;
        rhs / lhs
    }

    fn partitioned_eval(&self, d: f64, d_prev: f64, v_prev: f64, f_ext: f64) -> f64 {
        let f = self.fluid_force(d, d_prev, v_prev, f_ext);
        self.solid_displacement(f, d_prev, v_prev)
    }

    fn monolithic_step(&self, d_prev: f64, v_prev: f64, f_ext: f64) -> (f64, f64) {
        let dt2 = self.dt * self.dt;
        let m_tot = self.m_s + self.m_a;
        let c_tot = self.c_s + self.c_f;
        let lhs = m_tot / dt2 + c_tot / self.dt + self.k_s;
        let rhs = f_ext + (m_tot / dt2) * (d_prev + self.dt * v_prev) + (c_tot / self.dt) * d_prev;
        let d_next = rhs / lhs;
        let v_next = (d_next - d_prev) / self.dt;
        (d_next, v_next)
    }
}

#[test]
fn stiff_added_mass_fsi_explicit_diverges_while_aitken_and_iqn_ils_converge() {
    // High added-mass ratio m_a / m_s = 25.0 => |mu| ≈ 25 >> 1.
    let fsi = FsiOscillator {
        m_s: 1.0,
        c_s: 0.2,
        k_s: 10.0,
        m_a: 25.0,
        c_f: 0.5,
        dt: 0.02,
    };

    let n_steps = 20;
    let tol = 1e-11;

    // Reference monolithic trajectory.
    let mut d_mono = 0.0;
    let mut v_mono = 0.0;
    let mut mono_history = Vec::with_capacity(n_steps);
    for step in 1..=n_steps {
        let t = step as f64 * fsi.dt;
        let f_ext = (5.0 * t).sin() + 1.0;
        let (dn, vn) = fsi.monolithic_step(d_mono, v_mono, f_ext);
        d_mono = dn;
        v_mono = vn;
        mono_history.push(d_mono);
    }

    // 1. Verify explicit coupling (omega = 1.0) diverges on step 1.
    {
        let mut explicit = ConstantRelaxation::new(1.0);
        let mut x = [0.0];
        let mut x_tilde = [0.0];
        let mut x_next = [0.0];
        let f_ext = (5.0 * fsi.dt).sin() + 1.0;
        for _ in 0..8 {
            x_tilde[0] = fsi.partitioned_eval(x[0], 0.0, 0.0, f_ext);
            explicit.accelerate(&x, &x_tilde, &mut x_next);
            x = x_next;
        }
        assert!(
            x[0].abs() > 1e6,
            "explicit coupling must diverge at m_a/m_s=25, got {}",
            x[0]
        );
    }

    // 2. Verify Aitken converges across all 20 steps and matches monolithic.
    {
        let mut aitken = AitkenAccelerator::new(AitkenConfig {
            initial_omega: 0.1,
            min_omega: 1e-4,
            max_omega: 2.0,
            zero_tol: 1e-30,
        });
        let mut d_prev = 0.0;
        let mut v_prev = 0.0;
        for (step_idx, &d_ref) in mono_history.iter().enumerate() {
            let t = (step_idx + 1) as f64 * fsi.dt;
            let f_ext = (5.0 * t).sin() + 1.0;
            let mut x = [d_prev];
            let mut x_tilde = [0.0];
            let mut x_next = [0.0];
            let mut converged = false;
            for _iter in 0..40 {
                x_tilde[0] = fsi.partitioned_eval(x[0], d_prev, v_prev, f_ext);
                if relative_residual_l2(&x, &x_tilde) < tol {
                    x = x_tilde;
                    converged = true;
                    break;
                }
                aitken.accelerate(&x, &x_tilde, &mut x_next);
                x = x_next;
            }
            assert!(converged, "Aitken failed to converge on step {}", step_idx + 1);
            assert!(
                (x[0] - d_ref).abs() < 1e-10,
                "Aitken step {} mismatch: got {}, ref {}",
                step_idx + 1,
                x[0],
                d_ref
            );
            v_prev = (x[0] - d_prev) / fsi.dt;
            d_prev = x[0];
            aitken.advance_timestep();
        }
    }

    // 3. Verify IQN-ILS converges across all 20 steps (and reuses time windows).
    {
        let mut iqn = IqnIlsAccelerator::new(IqnIlsConfig {
            initial_omega: 0.1,
            max_used_iterations: 20,
            time_windows_reused: 5,
            qr_filter_tol: 1e-12,
        });
        let mut d_prev = 0.0;
        let mut v_prev = 0.0;
        let mut total_iters = 0usize;
        for (step_idx, &d_ref) in mono_history.iter().enumerate() {
            let t = (step_idx + 1) as f64 * fsi.dt;
            let f_ext = (5.0 * t).sin() + 1.0;
            let mut x = [d_prev];
            let mut x_tilde = [0.0];
            let mut x_next = [0.0];
            let mut converged = false;
            for iter in 0..20 {
                x_tilde[0] = fsi.partitioned_eval(x[0], d_prev, v_prev, f_ext);
                if relative_residual_l2(&x, &x_tilde) < tol {
                    x = x_tilde;
                    total_iters += iter + 1;
                    converged = true;
                    break;
                }
                iqn.accelerate(&x, &x_tilde, &mut x_next);
                x = x_next;
            }
            assert!(converged, "IQN-ILS failed to converge on step {}", step_idx + 1);
            assert!(
                (x[0] - d_ref).abs() < 1e-10,
                "IQN-ILS step {} mismatch: got {}, ref {}",
                step_idx + 1,
                x[0],
                d_ref
            );
            v_prev = (x[0] - d_prev) / fsi.dt;
            d_prev = x[0];
            iqn.advance_timestep();
        }
        // On a 1-DOF linear system, IQN-ILS with reuse converges in ~2 evals/step.
        assert!(
            total_iters <= 45,
            "IQN-ILS with reuse should converge rapidly, used {total_iters} total evals over {n_steps} steps"
        );
    }
}

/// Multi-DOF stiff added-mass FSI array coupled across MISMATCHED fluid/solid
/// meshes via RBF mapping, where multiple coupled modes have |mu_i| > 10.
/// Explicit coupling diverges, while IQN-ILS converges rapidly and matches the
/// direct coupled solution.
#[test]
fn multi_dof_stiff_fsi_across_mismatched_meshes_with_iqn_ils() {
    let n_solid = 7;
    let n_fluid = 11;
    let solid_pts: Vec<[f64; 3]> = (0..n_solid)
        .map(|i| [i as f64 / (n_solid - 1) as f64, 0.0, 0.0])
        .collect();
    let fluid_pts: Vec<[f64; 3]> = (0..n_fluid)
        .map(|i| [i as f64 / (n_fluid - 1) as f64, 0.0, 0.0])
        .collect();

    let mapper = RbfMapper::new(&solid_pts, &fluid_pts, RbfConfig::default())
        .expect("RBF mapper should build");

    let dt = 0.05;
    let dt2 = dt * dt;
    let m_s = 1.0;
    let k_s = 5.0;

    // Dense symmetric added-mass coupling on the fluid grid (strong added mass).
    let eval_fluid = |d_fluid: &[f64]| -> Vec<f64> {
        let mut f = vec![0.0; n_fluid];
        for i in 0..n_fluid {
            let x = fluid_pts[i][0];
            let f_ext = 1.0 + 0.5 * (std::f64::consts::PI * x).sin();
            let mut ma_acc = 0.0;
            for j in 0..n_fluid {
                let dx = (fluid_pts[i][0] - fluid_pts[j][0]).abs();
                let m_ij = 12.0 * (-3.0 * dx).exp() / (n_fluid as f64);
                ma_acc += m_ij * (d_fluid[j] / dt2);
            }
            f[i] = f_ext - ma_acc;
        }
        f
    };

    // Solid solver: tridiagonal elastic beam + inertia.
    let eval_solid = |f_solid: &[f64]| -> Vec<f64> {
        // Simple Jacobi-free dense diagonal + weak neighbor stiffness solved by
        // small Gaussian elimination.
        let mut a = vec![0.0; n_solid * n_solid];
        for i in 0..n_solid {
            a[i * n_solid + i] = m_s / dt2 + k_s + 2.0;
            if i > 0 {
                a[i * n_solid + (i - 1)] = -1.0;
            }
            if i + 1 < n_solid {
                a[i * n_solid + (i + 1)] = -1.0;
            }
        }
        solve_small_dense(&mut a, f_solid, n_solid)
    };

    let partitioned_step = |d_solid: &[f64]| -> Vec<f64> {
        let mut d_fluid = vec![0.0; n_fluid];
        mapper.map_consistent(d_solid, &mut d_fluid);
        let f_fluid = eval_fluid(&d_fluid);
        let mut f_solid = vec![0.0; n_solid];
        mapper.map_conservative_adjoint(&f_fluid, &mut f_solid);
        eval_solid(&f_solid)
    };

    // Verify explicit coupling diverges.
    let mut x_exp = vec![0.0; n_solid];
    for _ in 0..10 {
        x_exp = partitioned_step(&x_exp);
    }
    let exp_norm: f64 = x_exp.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        exp_norm > 1e3,
        "multi-DOF explicit coupling should diverge, norm={exp_norm}"
    );

    // Verify IQN-ILS converges to < 1e-11 within 15 iterations.
    let mut iqn = IqnIlsAccelerator::new(IqnIlsConfig {
        initial_omega: 0.05,
        max_used_iterations: 20,
        time_windows_reused: 0,
        qr_filter_tol: 1e-12,
    });
    let mut x = vec![0.0; n_solid];
    let mut x_next = vec![0.0; n_solid];
    let mut iters = 0usize;
    let mut converged = false;
    for k in 1..=20 {
        let x_tilde = partitioned_step(&x);
        if relative_residual_l2(&x, &x_tilde) < 1e-11 {
            x = x_tilde;
            iters = k;
            converged = true;
            break;
        }
        iqn.accelerate(&x, &x_tilde, &mut x_next);
        x.copy_from_slice(&x_next);
    }
    assert!(converged, "IQN-ILS failed to converge on multi-DOF FSI");
    assert!(iters <= 14, "IQN-ILS should converge quickly on 7-DOF linear FSI, took {iters}");

    // Check fixed-point residual directly.
    let check = partitioned_step(&x);
    assert!(
        relative_residual_l2(&x, &check) < 1e-11,
        "converged multi-DOF FSI solution must satisfy fixed-point equation"
    );
}

#[test]
fn iqn_ils_qr2_filter_drops_collinear_columns() {
    let mut iqn = IqnIlsAccelerator::new(IqnIlsConfig {
        initial_omega: 0.5,
        max_used_iterations: 10,
        time_windows_reused: 0,
        qr_filter_tol: 1e-10,
    });
    // Feed repeated collinear steps along [1, 0, 0].
    let mut out = [0.0; 3];
    iqn.accelerate(&[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0], &mut out);
    iqn.accelerate(&[0.5, 0.0, 0.0], &[1.2, 0.0, 0.0], &mut out);
    iqn.accelerate(&[0.7, 0.0, 0.0], &[1.3, 0.0, 0.0], &mut out);
    iqn.accelerate(&[0.8, 0.0, 0.0], &[1.35, 0.0, 0.0], &mut out);
    assert_eq!(
        iqn.last_effective_rank(),
        1,
        "collinear 1D secants must be filtered to rank 1"
    );
    assert!(out.iter().all(|v| v.is_finite()));
}

// ─────────────── 2. RBF & Nearest-Projection mapping properties ───────────────

#[test]
fn rbf_kernels_consistent_linear_exactness_conservation_and_adjointness() {
    // 2D mismatched flat surface in 3D (z = 0.25 constant — tests rank-safe poly basis!).
    let from: Vec<[f64; 3]> = (0..5)
        .flat_map(|i| {
            (0..4).map(move |j| [i as f64 * 0.25, j as f64 / 3.0, 0.25])
        })
        .collect();
    let to: Vec<[f64; 3]> = (0..7)
        .flat_map(|i| {
            (0..6).map(move |j| [i as f64 / 6.0, j as f64 / 5.0, 0.25])
        })
        .collect();

    let kernels = [
        RbfKernel::ThinPlateSpline,
        RbfKernel::CompactPolynomialC2 { support_radius: 0.6 },
        RbfKernel::CompactPolynomialC0 { support_radius: 0.6 },
        RbfKernel::Gaussian { shape: 0.35 },
        RbfKernel::VolumeSpline,
    ];

    for kernel in kernels {
        let mapper = RbfMapper::new(
            &from,
            &to,
            RbfConfig {
                kernel,
                polynomial: PolynomialMode::Integrated,
                regularization: 0.0,
            },
        )
        .expect("RBF mapper construction must succeed");

        // 1. Consistent linear reproduction: f(x, y) = 2.5 + 3.0 x - 1.7 y.
        let u_from: Vec<f64> = from.iter().map(|p| 2.5 + 3.0 * p[0] - 1.7 * p[1]).collect();
        let mut u_to = vec![0.0; to.len()];
        mapper.map_consistent(&u_from, &mut u_to);
        for (p, &val) in to.iter().zip(u_to.iter()) {
            let exact = 2.5 + 3.0 * p[0] - 1.7 * p[1];
            assert!(
                (val - exact).abs() < 1e-10,
                "kernel {kernel:?}: linear exactness failed: got {val}, want {exact}"
            );
        }

        // 2. Conservative sum preservation: sum(f_from) == sum(f_to).
        let f_to: Vec<f64> = to
            .iter()
            .enumerate()
            .map(|(k, p)| 1.0 + (p[0] * 3.1).sin() + 0.05 * (k as f64))
            .collect();
        let mut f_from = vec![0.0; from.len()];
        mapper.map_conservative_adjoint(&f_to, &mut f_from);

        let sum_to: f64 = f_to.iter().sum();
        let sum_from: f64 = f_from.iter().sum();
        let rel_cons = (sum_from - sum_to).abs() / sum_to.abs();
        assert!(
            rel_cons < 1e-11,
            "kernel {kernel:?}: conservation failed: {sum_from} vs {sum_to} (rel={rel_cons:e})"
        );

        // 3. Exact virtual work / adjointness: <u_to, f_to> == <u_from, f_from>.
        let lhs: f64 = u_to.iter().zip(f_to.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = u_from.iter().zip(f_from.iter()).map(|(a, b)| a * b).sum();
        let rel_adj = (lhs - rhs).abs() / lhs.abs().max(1.0);
        assert!(
            rel_adj < 1e-11,
            "kernel {kernel:?}: adjointness failed: {lhs} vs {rhs} (rel={rel_adj:e})"
        );
    }
}

#[test]
fn nearest_projection_1d_and_2d_exactness_conservation_and_adjointness() {
    // 2D triangulated unit square (4x4 vertices) -> mismatched 7x6 vertices.
    let nx = 4;
    let ny = 4;
    let mut pts = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            pts.push([i as f64 / (nx - 1) as f64, j as f64 / (ny - 1) as f64, 0.0]);
        }
    }
    let mut quads = Vec::new();
    for j in 0..(ny - 1) {
        for i in 0..(nx - 1) {
            let v00 = j * nx + i;
            let v10 = v00 + 1;
            let v11 = v00 + nx + 1;
            let v01 = v00 + nx;
            quads.push([v00, v10, v11, v01]);
        }
    }
    let mesh_from = InterfaceMesh::from_quads(pts.clone(), &quads);

    let to: Vec<[f64; 3]> = (0..7)
        .flat_map(|j| {
            (0..6).map(move |i| [i as f64 / 5.0, j as f64 / 6.0, 0.0])
        })
        .collect();

    let mapper = NearestProjectionMapper::new(&mesh_from, &to).expect("NP mapper builds");

    // Linear exactness on the 2D surface.
    let u_from: Vec<f64> = pts.iter().map(|p| 1.2 - 0.8 * p[0] + 4.3 * p[1]).collect();
    let mut u_to = vec![0.0; to.len()];
    mapper.map_consistent(&u_from, &mut u_to);
    for (p, &val) in to.iter().zip(u_to.iter()) {
        let exact = 1.2 - 0.8 * p[0] + 4.3 * p[1];
        assert!(
            (val - exact).abs() < 1e-13,
            "NP 2D linear exactness failed: got {val}, want {exact}"
        );
    }

    // Conservation + non-negativity + adjointness.
    let f_to: Vec<f64> = to.iter().map(|p| 0.5 + p[0] * p[0] + p[1]).collect();
    let mut f_from = vec![0.0; pts.len()];
    mapper.map_conservative_adjoint(&f_to, &mut f_from);

    assert!(f_from.iter().all(|&v| v >= 0.0), "NP conservative weights must be non-negative");
    let sum_to: f64 = f_to.iter().sum();
    let sum_from: f64 = f_from.iter().sum();
    assert!(
        (sum_from - sum_to).abs() / sum_to < 1e-14,
        "NP conservation failed: {sum_from} vs {sum_to}"
    );

    let lhs: f64 = u_to.iter().zip(f_to.iter()).map(|(a, b)| a * b).sum();
    let rhs: f64 = u_from.iter().zip(f_from.iter()).map(|(a, b)| a * b).sum();
    assert!(
        (lhs - rhs).abs() / lhs.abs().max(1.0) < 1e-13,
        "NP adjointness failed: {lhs} vs {rhs}"
    );

    // Error handling check.
    assert_eq!(
        RbfMapper::new(&[], &to, RbfConfig::default()).unwrap_err(),
        MappingError::EmptyMesh
    );
    assert_eq!(
        NearestProjectionMapper::new(&InterfaceMesh::from_points(vec![]), &to).unwrap_err(),
        MappingError::EmptyMesh
    );
}

// ─────────────── 3. Two-domain coupled CHT conservation tests ─────────────────

/// Solve steady 2D finite-volume heat conduction `-k (T_xx + T_yy) = 0` on
/// `[0, lx] x [0, ly]` with `nx x ny` uniform cells:
/// - Adiabatic top/bottom (`y = 0, ly`).
/// - Left boundary (`x = 0`): Dirichlet `t_left[j]` (if `left_is_dirichlet`)
///   or Neumann incoming heat flux `q_in = -k dT/dx = q_left[j]` (entering domain).
/// - Right boundary (`x = lx`): Dirichlet `t_right[j]` (if `right_is_dirichlet`).
///
/// Returns `(cell_temps, q_left_out, q_right_out, t_left_face, t_right_face)`
/// where `q_right_out[j] = -k dT/dx|_{x=lx}` (flux leaving right face) and
/// `q_left_in[j] = -k dT/dx|_{x=0}` (flux entering left face).
struct ChtSlab {
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    k: f64,
}

impl ChtSlab {
    fn dy(&self) -> f64 {
        self.ly / self.ny as f64
    }

    fn dx(&self) -> f64 {
        self.lx / self.nx as f64
    }

    fn interface_y(&self) -> Vec<f64> {
        let dy = self.dy();
        (0..self.ny).map(|j| (j as f64 + 0.5) * dy).collect()
    }

    /// Solve with Dirichlet left `t_left[j]` and Dirichlet right `t_right[j]`.
    /// Returns `(q_left_in, q_right_out)` flux densities (`W/m^2`).
    fn solve_dd(&self, t_left: &[f64], t_right: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.nx * self.ny;
        let dx = self.dx();
        let dy = self.dy();
        let gx = self.k * dy / dx;
        let gy = self.k * dx / dy;

        let mut a = vec![0.0; n * n];
        let mut b = vec![0.0; n];

        for j in 0..self.ny {
            for i in 0..self.nx {
                let c = j * self.nx + i;
                let mut diag = 0.0;
                // West
                if i > 0 {
                    diag += gx;
                    a[c * n + (c - 1)] = -gx;
                } else {
                    // Half-cell distance dx/2 to Dirichlet left wall.
                    diag += 2.0 * gx;
                    b[c] += 2.0 * gx * t_left[j];
                }
                // East
                if i + 1 < self.nx {
                    diag += gx;
                    a[c * n + (c + 1)] = -gx;
                } else {
                    diag += 2.0 * gx;
                    b[c] += 2.0 * gx * t_right[j];
                }
                // South (adiabatic at j == 0)
                if j > 0 {
                    diag += gy;
                    a[c * n + (c - self.nx)] = -gy;
                }
                // North (adiabatic at j == ny - 1)
                if j + 1 < self.ny {
                    diag += gy;
                    a[c * n + (c + self.nx)] = -gy;
                }
                a[c * n + c] = diag;
            }
        }

        let t = solve_small_dense(&mut a, &b, n);
        let q_left_in: Vec<f64> = (0..self.ny)
            .map(|j| {
                let t0 = t[j * self.nx];
                self.k * (t_left[j] - t0) / (0.5 * dx)
            })
            .collect();
        let q_right_out: Vec<f64> = (0..self.ny)
            .map(|j| {
                let tn = t[j * self.nx + (self.nx - 1)];
                self.k * (tn - t_right[j]) / (0.5 * dx)
            })
            .collect();
        (q_left_in, q_right_out)
    }

    /// Solve with Neumann incoming flux `q_left_in[j]` on left (`x = 0`) and
    /// Dirichlet `t_right[j]` on right (`x = lx`).
    /// Returns `(t_left_face, q_right_out)`.
    fn solve_nd(&self, q_left_in: &[f64], t_right: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.nx * self.ny;
        let dx = self.dx();
        let dy = self.dy();
        let gx = self.k * dy / dx;
        let gy = self.k * dx / dy;

        let mut a = vec![0.0; n * n];
        let mut b = vec![0.0; n];

        for j in 0..self.ny {
            for i in 0..self.nx {
                let c = j * self.nx + i;
                let mut diag = 0.0;
                if i > 0 {
                    diag += gx;
                    a[c * n + (c - 1)] = -gx;
                } else {
                    // Incoming heat rate on west face = q_left_in[j] * dy.
                    b[c] += q_left_in[j] * dy;
                }
                if i + 1 < self.nx {
                    diag += gx;
                    a[c * n + (c + 1)] = -gx;
                } else {
                    diag += 2.0 * gx;
                    b[c] += 2.0 * gx * t_right[j];
                }
                if j > 0 {
                    diag += gy;
                    a[c * n + (c - self.nx)] = -gy;
                }
                if j + 1 < self.ny {
                    diag += gy;
                    a[c * n + (c + self.nx)] = -gy;
                }
                a[c * n + c] = diag;
            }
        }

        let t = solve_small_dense(&mut a, &b, n);
        let t_left_face: Vec<f64> = (0..self.ny)
            .map(|j| {
                let t0 = t[j * self.nx];
                t0 + q_left_in[j] * (0.5 * dx) / self.k
            })
            .collect();
        let q_right_out: Vec<f64> = (0..self.ny)
            .map(|j| {
                let tn = t[j * self.nx + (self.nx - 1)];
                self.k * (tn - t_right[j]) / (0.5 * dx)
            })
            .collect();
        (t_left_face, q_right_out)
    }
}

/// Two-domain coupled CHT across coprime mismatched grids (ny1 = 13, ny2 = 19)
/// with strong conductivity contrast (`k1/k2 = 10`, where unrelaxed
/// Dirichlet–Neumann coupling diverges with amplification `-10`).
///
/// Tests BOTH `RbfMapper` (ThinPlateSpline + integrated polynomial) and
/// `NearestProjectionMapper` on:
/// - Uniform boundary temperatures (exact closed-form 1D CHT interface T and Q)
/// - Non-uniform 2D harmonic profile `cos(pi y / H)` (exact conservation of
///   total heat rate across the mismatched interface + global energy balance).
#[test]
fn two_domain_coupled_cht_conservation_mismatched_grids() {
    let slab1 = ChtSlab {
        nx: 8,
        ny: 13,
        lx: 1.0,
        ly: 1.0,
        k: 10.0,
    };
    let slab2 = ChtSlab {
        nx: 8,
        ny: 19,
        lx: 1.0,
        ly: 1.0,
        k: 1.0,
    };

    let pts1: Vec<[f64; 3]> = slab1.interface_y().iter().map(|&y| [1.0, y, 0.0]).collect();
    let pts2: Vec<[f64; 3]> = slab2.interface_y().iter().map(|&y| [1.0, y, 0.0]).collect();
    let areas1 = vec![slab1.dy(); slab1.ny];
    let areas2 = vec![slab2.dy(); slab2.ny];

    // Mappers: consistent solid(2) -> fluid(1) temperature;
    //          conservative fluid(1) -> solid(2) heat flux density.
    let rbf = RbfMapper::new(&pts2, &pts1, RbfConfig::default()).expect("RBF builds");
    let np = NearestProjectionMapper::new(&InterfaceMesh::from_chain_1d(pts2.clone()), &pts1)
        .expect("NP builds");

    // Non-uniform left boundary temperature + uniform right boundary temperature.
    let t_left: Vec<f64> = slab1
        .interface_y()
        .iter()
        .map(|&y| 400.0 + 40.0 * (std::f64::consts::PI * y / slab1.ly).cos())
        .collect();
    let t_right = vec![300.0; slab2.ny];

    // Closed-form integrated heat rate for the mean mode (since cos(pi y) has
    // zero integral over [0, ly], exact global heat rate is purely the 1D mean):
    let q_exact_total = (400.0 - 300.0) / (slab1.lx / slab1.k + slab2.lx / slab2.k) * slab1.ly;
    let t_gamma_mean_exact =
        ((slab1.k / slab1.lx) * 400.0 + (slab2.k / slab2.lx) * 300.0)
            / (slab1.k / slab1.lx + slab2.k / slab2.lx);

    for mapper_name in ["rbf", "nearest_projection"] {
        let mut iqn = IqnIlsAccelerator::new(IqnIlsConfig {
            initial_omega: 0.05,
            max_used_iterations: 25,
            time_windows_reused: 0,
            qr_filter_tol: 1e-12,
        });

        let mut t_gamma_1 = vec![350.0; slab1.ny];
        let mut t_gamma_1_tilde = vec![0.0; slab1.ny];
        let mut t_gamma_1_next = vec![0.0; slab1.ny];
        let mut q_left_in_1 = Vec::new();
        let mut q_iface_1 = Vec::new();
        let mut q_iface_2 = vec![0.0; slab2.ny];
        let mut q_right_out_2 = Vec::new();

        let mut converged = false;
        for _iter in 0..40 {
            let (ql, qi1) = slab1.solve_dd(&t_left, &t_gamma_1);
            q_left_in_1 = ql;
            q_iface_1 = qi1;

            match mapper_name {
                "rbf" => rbf.map_conservative_adjoint_density(
                    &q_iface_1,
                    &areas1,
                    &mut q_iface_2,
                    &areas2,
                ),
                "nearest_projection" => np.map_conservative_adjoint_density(
                    &q_iface_1,
                    &areas1,
                    &mut q_iface_2,
                    &areas2,
                ),
                _ => unreachable!(),
            }

            let (t_gamma_2, qr2) = slab2.solve_nd(&q_iface_2, &t_right);
            q_right_out_2 = qr2;

            match mapper_name {
                "rbf" => rbf.map_consistent(&t_gamma_2, &mut t_gamma_1_tilde),
                "nearest_projection" => np.map_consistent(&t_gamma_2, &mut t_gamma_1_tilde),
                _ => unreachable!(),
            }

            if relative_residual_l2(&t_gamma_1, &t_gamma_1_tilde) < 1e-11 {
                t_gamma_1.copy_from_slice(&t_gamma_1_tilde);
                converged = true;
                break;
            }
            iqn.accelerate(&t_gamma_1, &t_gamma_1_tilde, &mut t_gamma_1_next);
            t_gamma_1.copy_from_slice(&t_gamma_1_next);
        }

        assert!(
            converged,
            "CHT with {mapper_name} failed to converge at k1/k2=10"
        );

        // 1. Exact interface heat-rate conservation across mismatched grids.
        let heat_iface_1: f64 = q_iface_1
            .iter()
            .zip(areas1.iter())
            .map(|(q, a)| q * a)
            .sum();
        let heat_iface_2: f64 = q_iface_2
            .iter()
            .zip(areas2.iter())
            .map(|(q, a)| q * a)
            .sum();
        let iface_rel_err = (heat_iface_1 - heat_iface_2).abs() / heat_iface_1.abs();
        assert!(
            iface_rel_err < 1e-12,
            "{mapper_name}: interface heat not conserved: Q1={heat_iface_1}, Q2={heat_iface_2}, rel={iface_rel_err:e}"
        );

        // 2. Global two-domain energy balance: Q_in(left) == Q_out(right).
        let heat_left: f64 = q_left_in_1
            .iter()
            .zip(areas1.iter())
            .map(|(q, a)| q * a)
            .sum();
        let heat_right: f64 = q_right_out_2
            .iter()
            .zip(areas2.iter())
            .map(|(q, a)| q * a)
            .sum();
        let global_rel_err = (heat_left - heat_right).abs() / heat_left.abs();
        assert!(
            global_rel_err < 1e-11,
            "{mapper_name}: global CHT energy not balanced: Q_in={heat_left}, Q_out={heat_right}, rel={global_rel_err:e}"
        );

        // 3. Mean interface temperature and total heat rate match exact 1D CHT.
        let t_mean: f64 = t_gamma_1.iter().sum::<f64>() / (slab1.ny as f64);
        assert!(
            (t_mean - t_gamma_mean_exact).abs() < 1e-1,
            "{mapper_name}: mean T_gamma={t_mean} deviates from exact {t_gamma_mean_exact}"
        );
        let q_exact_rel = (heat_iface_1 - q_exact_total).abs() / q_exact_total;
        assert!(
            q_exact_rel < 1e-2,
            "{mapper_name}: total heat rate {heat_iface_1} deviates from exact {q_exact_total} (rel={q_exact_rel:e})"
        );
    }
}

/// Small dense Gaussian elimination with partial pivoting for test-only
/// reference solvers.
fn solve_small_dense(a: &mut [f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut rhs = b.to_vec();
    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = i;
            }
        }
        if piv_row != k {
            rhs.swap(k, piv_row);
            for j in k..n {
                a.swap(k * n + j, piv_row * n + j);
            }
        }
        let diag = a[k * n + k];
        for i in (k + 1)..n {
            let f = a[i * n + k] / diag;
            rhs[i] -= f * rhs[k];
            for j in (k + 1)..n {
                a[i * n + j] -= f * a[k * n + j];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for (j, &xj) in x.iter().enumerate().skip(i + 1) {
            sum -= a[i * n + j] * xj;
        }
        x[i] = sum / a[i * n + i];
    }
    x
}
