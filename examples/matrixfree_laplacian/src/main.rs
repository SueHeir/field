//! Worked example for FIELD's matrix-free [`LinearOperator`] seam.
//!
//! The operators themselves now live in this package's library
//! (`src/lib.rs`), so a solver example can depend on them: see
//! `examples/bench_multigrid_vcycle`, which drives a geometric-multigrid
//! V-cycle with `FvNegativeLaplacian` as its operator. This binary is unchanged
//! in what it computes and prints -- the hand-computed stencil case that
//! `examples/VALIDATION.md` records.

use field_core::{CellVector, LinearOperator, StructuredMesh, UniformMesh, UniformMeshConfig};
use matrixfree_laplacian::NegativeLaplacian;

fn main() {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 3,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [3.0, 1.0, 1.0],
        x_edges: None,
        y_edges: None,
        z_edges: None,
    });

    // Fill every cell, including ghosts, with u(raw_i) = raw_i^3. The y/z
    // differences vanish, and the negative x second difference is exactly
    // [-6, -12, -18] on the three owned cells.
    let mut u = CellVector::from_mesh(&mesh);
    let total = mesh.total_dims();
    for ir in 0..total[0] {
        for jr in 0..total[1] {
            for kr in 0..total[2] {
                u.set(mesh.idx_raw(ir, jr, kr), (ir as f64).powi(3));
            }
        }
    }

    let operator = NegativeLaplacian { mesh: &mesh };
    let mut y = CellVector::zeros_like(&u);
    operator.apply(&u, &mut y);

    let got = [
        y.get(mesh.idx(0, 0, 0)),
        y.get(mesh.idx(1, 0, 0)),
        y.get(mesh.idx(2, 0, 0)),
    ];
    let want = [-6.0, -12.0, -18.0];

    for (g, w) in got.iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-12, "got {got:?}, want {want:?}");
    }

    println!("matrix-free negative Laplacian apply: {got:?}");
}
