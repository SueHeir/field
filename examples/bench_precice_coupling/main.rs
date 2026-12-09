//! Verification benchmark for preCICE-parity partitioned coupling accelerators
//! (IQN-ILS, Aitken dynamic under-relaxation) and mismatched-grid interface
//! mappers (conservative/consistent RBF and Nearest-Projection) in
//! `field_transfer`.
//!
//! Emits machine-readable `RESULT` lines consumed by `sweep.py`.

use field_transfer::{
    relative_residual_l2, AitkenAccelerator, AitkenConfig, ConstantRelaxation,
    CouplingAccelerator, InterfaceMesh, IqnIlsAccelerator, IqnIlsConfig, NearestProjectionMapper,
    PolynomialMode, RbfConfig, RbfKernel, RbfMapper,
};

struct FsiOscillator {
    m_s: f64,
    c_s: f64,
    k_s: f64,
    m_a: f64,
    c_f: f64,
    dt: f64,
}

impl FsiOscillator {
    fn partitioned_eval(&self, d: f64, d_prev: f64, v_prev: f64, f_ext: f64) -> f64 {
        let v = (d - d_prev) / self.dt;
        let a = (v - v_prev) / self.dt;
        let force = -self.m_a * a - self.c_f * v + f_ext;
        let dt2 = self.dt * self.dt;
        let lhs = self.m_s / dt2 + self.c_s / self.dt + self.k_s;
        let rhs = force
            + (self.m_s / dt2) * (d_prev + self.dt * v_prev)
            + (self.c_s / self.dt) * d_prev;
        rhs / lhs
    }

    fn monolithic_step(&self, d_prev: f64, v_prev: f64, f_ext: f64) -> (f64, f64) {
        let dt2 = self.dt * self.dt;
        let m_tot = self.m_s + self.m_a;
        let c_tot = self.c_s + self.c_f;
        let lhs = m_tot / dt2 + c_tot / self.dt + self.k_s;
        let rhs = f_ext
            + (m_tot / dt2) * (d_prev + self.dt * v_prev)
            + (c_tot / self.dt) * d_prev;
        let d_next = rhs / lhs;
        let v_next = (d_next - d_prev) / self.dt;
        (d_next, v_next)
    }
}

fn run_fsi_added_mass_ladder() {
    let ratios = [2.0, 10.0, 25.0, 100.0];
    let n_steps = 25usize;
    let dt = 0.02;
    let tol = 1e-11;

    for &ratio in &ratios {
        let fsi = FsiOscillator {
            m_s: 1.0,
            c_s: 0.2,
            k_s: 10.0,
            m_a: ratio,
            c_f: 0.5,
            dt,
        };

        // Monolithic reference.
        let mut d_mono = 0.0;
        let mut v_mono = 0.0;
        let mut mono = Vec::with_capacity(n_steps);
        for step in 1..=n_steps {
            let t = step as f64 * dt;
            let f_ext = (5.0 * t).sin() + 1.0;
            let (dn, vn) = fsi.monolithic_step(d_mono, v_mono, f_ext);
            d_mono = dn;
            v_mono = vn;
            mono.push(d_mono);
        }

        // Explicit (omega = 1.0) on step 1 for 10 iterations.
        let mut explicit = ConstantRelaxation::new(1.0);
        let mut x = [0.0];
        let mut x_tilde = [0.0];
        let mut x_next = [0.0];
        let f_ext_1 = (5.0 * dt).sin() + 1.0;
        for _ in 0..10 {
            x_tilde[0] = fsi.partitioned_eval(x[0], 0.0, 0.0, f_ext_1);
            explicit.accelerate(&x, &x_tilde, &mut x_next);
            x = x_next;
        }
        let exp_amp = x[0].abs();

        // Aitken across all steps.
        let mut aitken = AitkenAccelerator::new(AitkenConfig {
            initial_omega: 0.05,
            min_omega: 1e-4,
            max_omega: 2.0,
            zero_tol: 1e-30,
        });
        let (aitken_ok, aitken_err, aitken_avg_iters) =
            run_fsi_trajectory(&fsi, &mono, &mut aitken, tol, 60);

        // IQN-ILS with time-window reuse across all steps.
        let mut iqn = IqnIlsAccelerator::new(IqnIlsConfig {
            initial_omega: 0.05,
            max_used_iterations: 20,
            time_windows_reused: 5,
            qr_filter_tol: 1e-12,
        });
        let (iqn_ok, iqn_err, iqn_avg_iters) = run_fsi_trajectory(&fsi, &mono, &mut iqn, tol, 40);

        println!(
            "RESULT case=fsi_1dof ratio={ratio:.1} explicit_mag={exp_amp:.3e} \
             aitken_ok={aitken_ok} aitken_err={aitken_err:.3e} aitken_avg_iters={aitken_avg_iters:.2} \
             iqn_ok={iqn_ok} iqn_err={iqn_err:.3e} iqn_avg_iters={iqn_avg_iters:.2}"
        );
    }
}

fn run_fsi_trajectory<A: CouplingAccelerator>(
    fsi: &FsiOscillator,
    mono: &[f64],
    accel: &mut A,
    tol: f64,
    max_iters: usize,
) -> (bool, f64, f64) {
    let mut d_prev = 0.0;
    let mut v_prev = 0.0;
    let mut max_err = 0.0_f64;
    let mut total_iters = 0usize;
    let mut all_ok = true;

    for (idx, &d_ref) in mono.iter().enumerate() {
        let t = (idx + 1) as f64 * fsi.dt;
        let f_ext = (5.0 * t).sin() + 1.0;
        let mut x = [d_prev];
        let mut x_tilde = [0.0];
        let mut x_next = [0.0];
        let mut conv = false;
        for iter in 1..=max_iters {
            x_tilde[0] = fsi.partitioned_eval(x[0], d_prev, v_prev, f_ext);
            if relative_residual_l2(&x, &x_tilde) < tol {
                x = x_tilde;
                total_iters += iter;
                conv = true;
                break;
            }
            accel.accelerate(&x, &x_tilde, &mut x_next);
            x = x_next;
        }
        if !conv {
            all_ok = false;
            total_iters += max_iters;
        }
        max_err = max_err.max((x[0] - d_ref).abs());
        v_prev = (x[0] - d_prev) / fsi.dt;
        d_prev = x[0];
        accel.advance_timestep();
    }

    (all_ok, max_err, total_iters as f64 / mono.len() as f64)
}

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
                if i > 0 {
                    diag += gx;
                    a[c * n + (c - 1)] = -gx;
                } else {
                    diag += 2.0 * gx;
                    b[c] += 2.0 * gx * t_left[j];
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
        let t = solve_dense(&mut a, &b, n);
        let q_left: Vec<f64> = (0..self.ny)
            .map(|j| self.k * (t_left[j] - t[j * self.nx]) / (0.5 * dx))
            .collect();
        let q_right: Vec<f64> = (0..self.ny)
            .map(|j| self.k * (t[j * self.nx + (self.nx - 1)] - t_right[j]) / (0.5 * dx))
            .collect();
        (q_left, q_right)
    }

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
        let t = solve_dense(&mut a, &b, n);
        let t_left: Vec<f64> = (0..self.ny)
            .map(|j| t[j * self.nx] + q_left_in[j] * (0.5 * dx) / self.k)
            .collect();
        let q_right: Vec<f64> = (0..self.ny)
            .map(|j| self.k * (t[j * self.nx + (self.nx - 1)] - t_right[j]) / (0.5 * dx))
            .collect();
        (t_left, q_right)
    }
}

fn run_cht_conservation() {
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

    let rbf_tps = RbfMapper::new(&pts2, &pts1, RbfConfig::default()).expect("RBF TPS builds");
    let rbf_c2 = RbfMapper::new(
        &pts2,
        &pts1,
        RbfConfig {
            kernel: RbfKernel::CompactPolynomialC2 {
                support_radius: 0.35,
            },
            polynomial: PolynomialMode::Integrated,
            regularization: 0.0,
        },
    )
    .expect("RBF C2 builds");
    let np = NearestProjectionMapper::new(&InterfaceMesh::from_chain_1d(pts2), &pts1)
        .expect("NP builds");

    let t_left: Vec<f64> = slab1
        .interface_y()
        .iter()
        .map(|&y| 400.0 + 40.0 * (std::f64::consts::PI * y / slab1.ly).cos())
        .collect();
    let t_right = vec![300.0; slab2.ny];
    let q_exact_total = (400.0 - 300.0) / (slab1.lx / slab1.k + slab2.lx / slab2.k) * slab1.ly;

    for mapper_name in ["rbf_tps", "rbf_wendland_c2", "nearest_projection"] {
        let mut iqn = IqnIlsAccelerator::new(IqnIlsConfig {
            initial_omega: 0.05,
            max_used_iterations: 25,
            time_windows_reused: 0,
            qr_filter_tol: 1e-12,
        });

        let mut t1 = vec![350.0; slab1.ny];
        let mut t1_tilde = vec![0.0; slab1.ny];
        let mut t1_next = vec![0.0; slab1.ny];
        let mut q_left = Vec::new();
        let mut q1 = Vec::new();
        let mut q2 = vec![0.0; slab2.ny];
        let mut q_right = Vec::new();

        let mut converged = false;
        let mut iters = 0usize;
        for iter in 1..=40 {
            let (ql, qi1) = slab1.solve_dd(&t_left, &t1);
            q_left = ql;
            q1 = qi1;
            match mapper_name {
                "rbf_tps" => {
                    rbf_tps.map_conservative_adjoint_density(&q1, &areas1, &mut q2, &areas2)
                }
                "rbf_wendland_c2" => {
                    rbf_c2.map_conservative_adjoint_density(&q1, &areas1, &mut q2, &areas2)
                }
                "nearest_projection" => {
                    np.map_conservative_adjoint_density(&q1, &areas1, &mut q2, &areas2)
                }
                _ => unreachable!(),
            }
            let (t2, qr) = slab2.solve_nd(&q2, &t_right);
            q_right = qr;
            match mapper_name {
                "rbf_tps" => rbf_tps.map_consistent(&t2, &mut t1_tilde),
                "rbf_wendland_c2" => rbf_c2.map_consistent(&t2, &mut t1_tilde),
                "nearest_projection" => np.map_consistent(&t2, &mut t1_tilde),
                _ => unreachable!(),
            }
            if relative_residual_l2(&t1, &t1_tilde) < 1e-11 {
                t1.copy_from_slice(&t1_tilde);
                converged = true;
                iters = iter;
                break;
            }
            iqn.accelerate(&t1, &t1_tilde, &mut t1_next);
            t1.copy_from_slice(&t1_next);
        }

        let heat_1: f64 = q1.iter().zip(areas1.iter()).map(|(q, a)| q * a).sum();
        let heat_2: f64 = q2.iter().zip(areas2.iter()).map(|(q, a)| q * a).sum();
        let heat_l: f64 = q_left.iter().zip(areas1.iter()).map(|(q, a)| q * a).sum();
        let heat_r: f64 = q_right.iter().zip(areas2.iter()).map(|(q, a)| q * a).sum();

        let iface_cons_err = (heat_1 - heat_2).abs() / heat_1.abs();
        let global_bal_err = (heat_l - heat_r).abs() / heat_l.abs();
        let q_exact_err = (heat_1 - q_exact_total).abs() / q_exact_total;

        println!(
            "RESULT case=cht mapper={mapper_name} converged={converged} iters={iters} \
             iface_cons_err={iface_cons_err:.3e} global_bal_err={global_bal_err:.3e} \
             q_exact_err={q_exact_err:.3e}"
        );
    }
}

fn solve_dense(a: &mut [f64], b: &[f64], n: usize) -> Vec<f64> {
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

fn main() {
    run_fsi_added_mass_ladder();
    run_cht_conservation();
}
