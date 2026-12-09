//! # `field_incomp` — 3-D staggered-MAC incompressible Navier-Stokes capability crate
//!
//! A reusable, self-contained incompressible fluid dynamics capability built on
//! FIELD's geometry primitives (`field_core::Vec3`, `field_core::Bounds3`) for
//! multiple consumers across the stack. Its non-CFD consumer is heat-conduction /
//! porous-flow material response: [`GmgPcgSolver`] is a cell-centred Poisson
//! solver (steady conduction, Darcy pressure) and [`step_thermal`] with zero
//! velocity is a conservative explicit heat-conduction stepper; both are verified
//! flow-free in `tests/non_cfd_consumer_verification.rs`. CFD consumers
//! (low-Mach cross-checks, particle-resolved IBM) use the full solver.
//!
//! ## Capabilities
//!
//! - **3-D Staggered-MAC discretization** ([`grid`], [`solver`]): conservative
//!   2nd-order central advection and variable-viscosity stress tensor on flat SoA
//!   face/cell buffers, with native 2-D support (`nz = 1`).
//! - **Symmetric 3-level GMG-PCG pressure projection** ([`pressure`]): strictly
//!   symmetric V-cycle preconditioner (Red-Black Gauss-Seidel forward pre-smooth,
//!   adjoint 2:1 restriction/prolongation, symmetric coarsest solve, Black-Red
//!   post-smooth) inside PCG, explicitly avoiding Rayon fork-join barriers on
//!   small multigrid levels (`< 65_536` cells, [`PARALLEL_CELL_THRESHOLD`]).
//! - **LES subgrid-scale turbulence** ([`les`]): classical Smagorinsky and
//!   Wall-Adapting Local Eddy-viscosity (WALE, Nicoud & Ducros 1999).
//! - **Direct-Forcing Momentum & Thermal IBM** ([`ibm`], [`thermal`]): sub-cell
//!   volume-fraction forcing with zero empirical drag or Nusselt closures and
//!   exact (`< 1e-13`) discrete finite-volume thermal energy conservation.

#![warn(missing_docs)]

pub mod bc;
pub mod grid;
pub mod ibm;
pub mod les;
pub mod pressure;
pub mod solver;
pub mod thermal;

pub use bc::{DomainThermalBcs, DomainVelocityBcs, FaceSide, PressureBcKind, ThermalBc, VelocityBc};
pub use grid::{MacGrid, ScalarField, VelocityField};
pub use ibm::{IbmMask, SignedDistance, SphereBody};
pub use les::{cell_velocity_gradient, compute_eddy_viscosity, LesModel};
pub use pressure::{GmgPcgConfig, GmgPcgSolver, PressureSolveStats, PARALLEL_CELL_THRESHOLD};
pub use solver::{IncompConfig, IncompSolver, StepStats, TimeScheme};
pub use thermal::{step_thermal, ThermalConfig, ThermalStepStats};

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_rand(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn gmg_vcycle_preconditioner_is_symmetric_2d_and_3d() {
        // Test both singular (all-Neumann) and non-singular (Outflow Dirichlet) BCs
        let cases = [
            (
                MacGrid::new_2d(16, 16, 1.0, 1.0),
                DomainVelocityBcs::lid_driven_cavity_2d(1.0).pressure_bcs(),
            ),
            (
                MacGrid::new(16, 16, 16, 1.0, 1.0, 1.0),
                DomainVelocityBcs::external_flow(1.0).pressure_bcs(),
            ),
            (
                MacGrid::new(16, 16, 16, 2.0, 1.0, 1.0),
                DomainVelocityBcs::channel().pressure_bcs(),
            ),
        ];

        for (grid, bcs) in cases {
            let mut solver = GmgPcgSolver::new(&grid, bcs, GmgPcgConfig::default());
            assert_eq!(solver.num_levels(), 3);
            assert!(
                !solver.level_is_parallel(0),
                "small grid (< 65k cells) must stay serial to avoid rayon barriers"
            );

            let n = grid.num_cells();
            let mut x = pseudo_rand(42, n);
            let mut y = pseudo_rand(99, n);
            // Project out constant if singular
            if !bcs.contains(&PressureBcKind::DirichletZero) {
                let mx = x.iter().sum::<f64>() / n as f64;
                let my = y.iter().sum::<f64>() / n as f64;
                for v in &mut x {
                    *v -= mx;
                }
                for v in &mut y {
                    *v -= my;
                }
            }

            let mut mx_out = vec![0.0; n];
            let mut my_out = vec![0.0; n];
            solver.apply_preconditioner(&x, &mut mx_out);
            solver.apply_preconditioner(&y, &mut my_out);

            let x_my: f64 = x.iter().zip(my_out.iter()).map(|(&a, &b)| a * b).sum();
            let y_mx: f64 = y.iter().zip(mx_out.iter()).map(|(&a, &b)| a * b).sum();
            let rel_err = (x_my - y_mx).abs() / x_my.abs().max(1e-30);
            assert!(
                rel_err < 1e-13,
                "GMG preconditioner not symmetric: <x, M^-1 y>={x_my}, <y, M^-1 x>={y_mx}, rel_err={rel_err}"
            );
            assert!(x_my.is_finite());

            // Also verify operator L symmetry
            solver.apply_operator(&x, &mut mx_out);
            solver.apply_operator(&y, &mut my_out);
            let x_ly: f64 = x.iter().zip(my_out.iter()).map(|(&a, &b)| a * b).sum();
            let y_lx: f64 = y.iter().zip(mx_out.iter()).map(|(&a, &b)| a * b).sum();
            let op_rel_err = (x_ly - y_lx).abs() / x_ly.abs().max(1e-30);
            assert!(
                op_rel_err < 1e-14,
                "Laplacian operator not symmetric: rel_err={op_rel_err}"
            );
        }
    }

    #[test]
    fn gmg_pcg_converges_and_respects_parallel_threshold() {
        // 64x32x32 = 65_536 cells on level 0 (parallel), 8_192 on level 1 (serial), 1_024 on level 2 (serial)
        let grid = MacGrid::new(64, 32, 32, 2.0, 1.0, 1.0);
        let bcs = DomainVelocityBcs::external_flow(1.0).pressure_bcs();
        let mut solver = GmgPcgSolver::new(&grid, bcs, GmgPcgConfig::default());
        assert_eq!(solver.num_levels(), 3);
        assert!(solver.level_is_parallel(0), "level 0 (65536 cells) should use rayon");
        assert!(!solver.level_is_parallel(1), "level 1 (8192 cells) must avoid rayon");
        assert!(!solver.level_is_parallel(2), "level 2 (1024 cells) must avoid rayon");

        let rhs = pseudo_rand(7, grid.num_cells());
        let mut x = vec![0.0; grid.num_cells()];
        let stats = solver.solve(&rhs, &mut x);
        assert!(stats.converged, "GMG-PCG failed to converge: {stats:?}");
        assert!(
            stats.iterations <= 35,
            "3-level GMG-PCG took too many iterations: {}",
            stats.iterations
        );
    }

    #[test]
    fn wale_vanishes_in_pure_shear_while_smagorinsky_is_positive() {
        let g_shear = [[0.0, 10.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let delta = 0.05;
        let nu_wale = LesModel::WALE_DEFAULT.eddy_viscosity_from_grad(g_shear, delta);
        let nu_smag = LesModel::SMAGORINSKY_CHANNEL.eddy_viscosity_from_grad(g_shear, delta);
        assert!(
            nu_wale.abs() < 1e-15,
            "WALE must vanish in pure 2-D shear, got {nu_wale}"
        );
        let expected_smag = (0.10 * delta).powi(2) * 10.0;
        assert!(
            (nu_smag - expected_smag).abs() < 1e-15,
            "Smagorinsky mismatch: got {nu_smag}, expected {expected_smag}"
        );

        // In 3-D strained + vortical flow, WALE must be strictly positive
        let g_3d = [[1.0, 2.0, -0.5], [-1.0, -0.5, 1.5], [0.5, -1.0, -0.5]];
        let nu_wale_3d = LesModel::WALE_DEFAULT.eddy_viscosity_from_grad(g_3d, delta);
        assert!(nu_wale_3d > 0.0, "WALE must be positive in 3-D turbulence");
    }

    #[test]
    fn direct_forcing_thermal_ibm_conserves_energy_to_machine_precision() {
        let grid = MacGrid::new(24, 16, 16, 3.0, 2.0, 2.0);
        let mut cfg = IncompConfig::laminar(0.02, DomainVelocityBcs::external_flow(1.0));
        cfg.thermal = Some(ThermalConfig {
            prandtl: 0.71,
            prandtl_turb: 0.85,
            bcs: DomainThermalBcs::external_flow(0.0),
        });

        let mut solver = IncompSolver::new(grid, cfg);
        solver.vel.init_with(&grid, |_| [1.0, 0.0, 0.0]);
        let sphere = SphereBody::stationary_isothermal([1.0, 1.0, 1.0], 0.5, 1.0);
        solver.set_ibm(IbmMask::from_sphere(&grid, &sphere));

        let mut max_cons_err = 0.0_f64;
        for _ in 0..10 {
            let stats = solver.step(0.01);
            assert!(stats.pressure.converged);
            assert!(
                stats.max_divergence < 1e-9,
                "divergence too large: {}",
                stats.max_divergence
            );
            let tstats = stats.thermal.unwrap();
            max_cons_err = max_cons_err.max(tstats.conservation_error);
        }
        assert!(
            max_cons_err < 1e-13,
            "thermal conservation error {max_cons_err:.3e} exceeded 1e-13"
        );
    }

    #[test]
    fn poiseuille_channel_matches_analytic_parabola() {
        // Laminar Poiseuille flow: u(y) = (f_x / (2 nu)) * y * (H - y), H = 2, nu = 0.5, f_x = 1.0
        // => u_max = 1.0, viscous diffusion time scale (H/pi)^2 / nu = 0.81.
        let grid = MacGrid::new_2d(8, 32, 1.0, 2.0);
        let mut cfg = IncompConfig::laminar(0.5, DomainVelocityBcs::channel());
        cfg.body_force = [1.0, 0.0, 0.0];
        let mut solver = IncompSolver::new(grid, cfg);

        while solver.time < 8.0 {
            let dt = solver.suggest_dt(0.4, 0.4, 0.01);
            solver.step(dt);
        }

        let mut max_err = 0.0_f64;
        for j in 0..grid.ny {
            let y = grid.cell_center(0, j, 0)[1];
            let u_exact = (1.0 / (2.0 * 0.5)) * y * (2.0 - y);
            let u_num = solver.vel.u[grid.u_idx(0, j, 0)];
            max_err = max_err.max((u_num - u_exact).abs());
        }
        assert!(
            max_err < 1e-3,
            "Poiseuille profile max error too large: {max_err}"
        );
    }
}
