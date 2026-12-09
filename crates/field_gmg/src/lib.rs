//! # `field_gmg` — cell-centred Cartesian grid + symmetric GMG-PCG Poisson solver
//!
//! Generic mesh-substrate machinery for any solver that needs a fast elliptic
//! solve `-lap(phi) = f` on a uniform Cartesian box: steady heat conduction,
//! Darcy pore pressure in a porous medium, an electrostatic potential, or the
//! pressure projection of an incompressible flow solver. It owns no physics and
//! no physical boundary condition: only the *type* of each domain face
//! ([`PoissonBc`]) and the standard ghost-cell lifts that move a consumer's
//! own Dirichlet / Neumann data into the right-hand side ([`add_dirichlet_lift`],
//! [`add_neumann_lift`]).
//!
//! ## Contents
//!
//! - [`MacGrid`]: uniform 3-D Cartesian grid with cell-centred scalars
//!   ([`ScalarField`]) and staggered face-normal vectors ([`FaceField`] — a
//!   Darcy flux, a heat flux, a velocity) on flat SoA buffers, plus the exact
//!   discrete face divergence. Native 2-D with `nz = 1`.
//! - [`GmgPcgSolver`]: PCG preconditioned by a strictly symmetric V-cycle of up
//!   to 3 levels (Red-Black Gauss-Seidel forward pre-smooth, Black-Red post-smooth,
//!   adjoint 2:1 restriction / piecewise-constant prolongation, symmetric coarsest
//!   solve). Levels below [`PARALLEL_CELL_THRESHOLD`] (`65_536`) cells run serially
//!   so coarse levels never pay Rayon fork-join barriers.
//!
//! Verified, through the public API only, by `examples/bench_gmg_poisson`
//! (manufactured-solution order of accuracy for steady conduction / Darcy
//! pressure, exact recovery of a linear conduction profile with non-homogeneous
//! data, discrete mass balance of the reconstructed Darcy face flux, mesh-bounded
//! PCG iteration counts, and preconditioner symmetry).

#![warn(missing_docs)]

pub mod bc;
pub mod grid;
pub mod poisson;

pub use bc::{
    add_dirichlet_lift, add_neumann_lift, for_each_boundary_cell, is_singular, FaceSide, PoissonBc,
};
pub use grid::{FaceField, MacGrid, ScalarField};
pub use poisson::{GmgPcgConfig, GmgPcgSolver, SolveStats, PARALLEL_CELL_THRESHOLD};

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_rand(seed: u64, n: usize) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    #[allow(non_snake_case)]
    fn gmg_vcycle_preconditioner_is_symmetric_2d_and_3d() {
        // Singular (all-Neumann, periodic+Neumann) and non-singular (one Dirichlet face).
        let (N, D, P) = (
            PoissonBc::NeumannZero,
            PoissonBc::DirichletZero,
            PoissonBc::Periodic,
        );
        let cases = [
            (MacGrid::new_2d(16, 16, 1.0, 1.0), [N, N, N, N, P, P]),
            (MacGrid::new(16, 16, 16, 1.0, 1.0, 1.0), [N, D, N, N, N, N]),
            (MacGrid::new(16, 16, 16, 2.0, 1.0, 1.0), [P, P, N, N, P, P]),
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
            if is_singular(&bcs) {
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
        let bcs = [
            PoissonBc::NeumannZero,
            PoissonBc::DirichletZero,
            PoissonBc::NeumannZero,
            PoissonBc::NeumannZero,
            PoissonBc::NeumannZero,
            PoissonBc::NeumannZero,
        ];
        let mut solver = GmgPcgSolver::new(&grid, bcs, GmgPcgConfig::default());
        assert_eq!(solver.num_levels(), 3);
        assert!(
            solver.level_is_parallel(0),
            "level 0 (65536 cells) should use rayon"
        );
        assert!(
            !solver.level_is_parallel(1),
            "level 1 (8192 cells) must avoid rayon"
        );
        assert!(
            !solver.level_is_parallel(2),
            "level 2 (1024 cells) must avoid rayon"
        );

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
    fn dirichlet_and_neumann_lifts_recover_a_linear_profile_exactly() {
        // phi = 1 - x on [0, 2]: Dirichlet phi = 1 at x = 0; at x = 2 the outward
        // normal is +x so dphi/dn = -1. y and z faces are homogeneous Neumann.
        // The two-point stencil and both lifts are exact for a linear field.
        let grid = MacGrid::new(16, 8, 8, 2.0, 1.0, 1.0);
        let (n, d) = (PoissonBc::NeumannZero, PoissonBc::DirichletZero);
        let bcs = [d, n, n, n, n, n];
        let mut rhs = vec![0.0; grid.num_cells()];
        add_dirichlet_lift(&grid, FaceSide::XMin, |_| 1.0, &mut rhs);
        add_neumann_lift(&grid, FaceSide::XMax, |_| -1.0, &mut rhs);
        let cfg = GmgPcgConfig {
            rtol: 1e-14,
            atol: 1e-15,
            ..GmgPcgConfig::default()
        };
        let mut solver = GmgPcgSolver::new(&grid, bcs, cfg);
        let mut x = vec![0.0; grid.num_cells()];
        let st = solver.solve(&rhs, &mut x);
        assert!(st.converged, "{st:?}");
        let mut err = 0.0_f64;
        for k in 0..grid.nz {
            for j in 0..grid.ny {
                for i in 0..grid.nx {
                    let xc = grid.cell_center(i, j, k)[0];
                    err = err.max((x[grid.c_idx(i, j, k)] - (1.0 - xc)).abs());
                }
            }
        }
        assert!(err < 1e-10, "linear profile not recovered: max err {err:e}");
    }
}
