//! The explicit heat-equation stepper — written **entirely inside this example**.
//!
//! Nothing here is added to `field` `src/`. What FIELD supplies, and what this
//! bench therefore verifies, is exactly:
//!
//! - [`field_core::StructuredMesh`] indexing (`idx`, `idx_raw`, `total_dims`,
//!   `n_ghost`) — the directional access a 7-point stencil needs and that the
//!   unordered `for_each_face` view cannot give;
//! - [`field_core::FvMesh`] geometry (`cell_volume`, `cell_centroid`,
//!   `is_local_cell`) for the enthalpy reduction;
//! - [`field_core::halo_exchange_forward_all`] and the mesh's `HaloPlan` for the
//!   ghost band each step;
//! - `UniformMesh`'s **stretched** `y`/`z` spacing arrays, through
//!   `StructuredMesh::spacing`, which the stencil cross-checks against its own
//!   global edge table.
//!
//! # The scheme
//!
//! Conservative cell-centred second difference in flux form, forward Euler in
//! time. For cell `i` along one axis, with widths `h` and centre distances
//! `d_± = ½(h_i + h_{i±1})`:
//!
//! ```text
//! (∂T/∂t)_i  =  α / h_i · [ (T_{i+1} - T_i)/d_+  -  (T_i - T_{i-1})/d_- ]
//! ```
//!
//! summed over the three axes. On a uniform axis this collapses to the textbook
//! `(T_{i-1} - 2T_i + T_{i+1})/h²`. On a stretched axis it is the *conservative*
//! non-uniform form (a genuine divergence of face fluxes, `A_f/V_c` with the
//! Cartesian areas cancelling into `1/h_i`), which is why total enthalpy is
//! conserved on the insulated variant to round-off even though the mesh is
//! stretched — but it is only **formally first-order consistent** pointwise on a
//! non-uniform mesh. What that costs in practice is measured, not assumed; see
//! the README.
//!
//! # Why spacings come from a global edge table, not from the mesh's ghost band
//!
//! `UniformMesh` *extrapolates* the ghost-band spacing from a rank's own local
//! edges, so on a stretched mesh under MPI rank `r`'s ghost width is not bitwise
//! (nor even approximately) the width the owning rank has. Taking the stencil's
//! spacings from the mesh's ghost arrays would therefore make the answer depend
//! on the decomposition, and the rank ladder would be measuring that rather than
//! the halo exchange. [`Geom`] supplies every width as a function of the cell's
//! **global** index, so the stencil is decomposition-independent by construction;
//! the deviation between it and `StructuredMesh::spacing` is then reported as a
//! measurement (`ghost_spacing_max_rel_dev`), which is the same discipline
//! `bench_halo_partition` uses for its advection stencil.

use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

/// A smooth, monotone stretching map `ξ ↦ g(ξ)` on `[0,1]`,
/// `g(ξ) = ξ - (A/2π) sin(2πξ)`, with `g(0) = 0`, `g(1) = 1` and
/// `g'(ξ) = 1 - A cos(2πξ) ∈ [1-A, 1+A]`.
///
/// So `A = 0` is uniform and `A = 0.6` gives a max/min cell-width ratio of
/// `1.6/0.4 = 4`, with the fine cells in the middle of the axis and the coarse
/// cells at both ends. Being a *fixed map* sampled at `ξ = i/n` is what makes the
/// 4-level ladder a refinement of one mesh family, so a fitted order means
/// something.
pub fn stretch_map(xi: f64, amp: f64) -> f64 {
    xi - (amp / (2.0 * std::f64::consts::PI)) * (2.0 * std::f64::consts::PI * xi).sin()
}

/// Global cell edges on `[lo, hi]` from [`stretch_map`].
pub fn stretched_edges(n: usize, lo: f64, hi: f64, amp: f64) -> Vec<f64> {
    (0..=n)
        .map(|i| lo + (hi - lo) * stretch_map(i as f64 / n as f64, amp))
        .collect()
}

/// Boundary condition on one of the six sides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bc {
    /// Face temperature held at this value (second-order, via the ghost).
    Dirichlet(f64),
    /// Zero flux through the face (`ghost = interior`).
    Adiabatic,
}

/// Global geometry oracle: per-axis global cell edges plus this rank's global
/// cell offset. Every width the stencil uses is a function of a **global** index.
pub struct Geom {
    /// Global interior cell counts.
    pub n: [usize; 3],
    /// Global cell edges per axis, length `n[a] + 1`.
    pub edges: [Vec<f64>; 3],
    /// This rank's global cell offset per axis.
    pub offset: [usize; 3],
    /// Boundary condition per side, indexed `axis * 2 + hi`.
    pub bc: [Bc; 6],
}

impl Geom {
    /// Build the global geometry for a config whose `y`/`z` edges may be
    /// stretched, asserting the config and this table describe the same mesh.
    pub fn new(cfg: &UniformMeshConfig, offset: [usize; 3], bc: [Bc; 6]) -> Self {
        let n = [cfg.nx, cfg.ny, cfg.nz];
        let mk = |a: usize, user: &Option<Vec<f64>>| -> Vec<f64> {
            match user {
                Some(e) => {
                    assert_eq!(e.len(), n[a] + 1, "axis {a} edge table length");
                    e.clone()
                }
                None => (0..=n[a])
                    .map(|i| {
                        cfg.bounds_lo[a]
                            + (i as f64) * (cfg.bounds_hi[a] - cfg.bounds_lo[a]) / (n[a] as f64)
                    })
                    .collect(),
            }
        };
        Geom {
            n,
            edges: [mk(0, &None), mk(1, &cfg.y_edges), mk(2, &cfg.z_edges)],
            offset,
            bc,
        }
    }

    /// Width of the cell at **global** index `g` on `axis`. Outside the global
    /// interior (a physical-boundary ghost) the nearest interior width is
    /// mirrored — a function of the global index alone, so every rank agrees.
    #[inline]
    pub fn h_global(&self, axis: usize, g: i64) -> f64 {
        let e = &self.edges[axis];
        let n = self.n[axis] as i64;
        let gi = g.clamp(0, n - 1) as usize;
        e[gi + 1] - e[gi]
    }

    /// Lower/upper edge of the cell at global index `g` (extrapolated outside).
    #[inline]
    pub fn cell_span(&self, axis: usize, g: i64) -> (f64, f64) {
        let e = &self.edges[axis];
        let n = self.n[axis] as i64;
        if g < 0 {
            let h = e[1] - e[0];
            let lo = e[0] + (g as f64) * h;
            (lo, lo + h)
        } else if g >= n {
            let h = e[n as usize] - e[n as usize - 1];
            let lo = e[n as usize] + ((g - n) as f64) * h;
            (lo, lo + h)
        } else {
            (e[g as usize], e[g as usize + 1])
        }
    }

    /// Centre coordinate of the cell at global index `g`.
    #[inline]
    pub fn center(&self, axis: usize, g: i64) -> f64 {
        let (a, b) = self.cell_span(axis, g);
        0.5 * (a + b)
    }

    /// Global index on `axis` of the cell whose **raw** local index is `r`.
    #[inline]
    pub fn global_index(&self, axis: usize, r: usize, ng: usize) -> i64 {
        self.offset[axis] as i64 + r as i64 - ng as i64
    }

    /// Whether this rank owns the physical boundary on `side` (`axis*2 + hi`).
    pub fn owns_side(&self, side: usize, local: [usize; 3]) -> bool {
        let a = side / 2;
        if side % 2 == 0 {
            self.offset[a] == 0
        } else {
            self.offset[a] + local[a] == self.n[a]
        }
    }
}

/// Flat per-axis strides of a `UniformMesh`'s storage (`x` outermost, `z`
/// innermost), recovered from the public trait surface.
pub fn strides(mesh: &UniformMesh) -> [usize; 3] {
    let td = mesh.total_dims();
    [td[1] * td[2], td[2], 1]
}

/// The stencil's per-cell diagonal `D_c`, i.e. the coefficient on `T_c` itself:
///
/// ```text
/// D_c = α Σ_a ( c_a^- + c_a^+ ) / h_a
/// ```
///
/// with `c^± = 1/d_±` for an interior/halo neighbour, `2/h_a` where the face is a
/// Dirichlet physical boundary (the ghost is slaved to the wall, which doubles
/// the coefficient), and `0` where it is adiabatic.
///
/// Forward Euler with this operator satisfies a discrete maximum principle
/// exactly when `dt · max_c D_c ≤ 1`: the update is then a convex combination of
/// `T_c`, its neighbours and the wall values, because every off-diagonal
/// coefficient is non-negative and they sum to `D_c`. So `dt_limit = 1/max D_c`
/// is not a heuristic CFL-like estimate — it is the exact threshold the gate in
/// `mode maxprinciple` probes from both sides.
pub fn max_diagonal(mesh: &UniformMesh, geom: &Geom, alpha: f64) -> f64 {
    let ng = mesh.n_ghost();
    let dims = mesh.dims();
    let mut worst = 0.0f64;
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let loc = [i, j, k];
                let mut d = 0.0;
                for a in 0..3 {
                    let g = geom.global_index(a, loc[a] + ng, ng);
                    let h = geom.h_global(a, g);
                    for hi in 0..2 {
                        let side = a * 2 + hi;
                        let at_boundary = if hi == 0 {
                            g == 0
                        } else {
                            g == geom.n[a] as i64 - 1
                        };
                        let gn = if hi == 0 { g - 1 } else { g + 1 };
                        let c = if at_boundary && geom.owns_side(side, dims) {
                            match geom.bc[side] {
                                Bc::Dirichlet(_) => 2.0 / h,
                                Bc::Adiabatic => 0.0,
                            }
                        } else {
                            1.0 / (0.5 * (h + geom.h_global(a, gn)))
                        };
                        d += c / h;
                    }
                }
                worst = worst.max(alpha * d);
            }
        }
    }
    worst
}

/// Fill the **physical-boundary** ghost layer (one layer; the stencil is
/// 7-point). Halo ghosts must already have been exchanged — this only touches
/// sides this rank owns.
///
/// Dirichlet is imposed at the *face*, not at the ghost centre: with the ghost
/// centre a distance `d = ½(h + h_ghost)` from the interior centre and the face
/// at `h/2`, the value `G = T_i + (T_b - T_i)·d/(h/2)` makes the stencil's flux
/// `(G - T_i)/d` equal the exact wall flux `(T_b - T_i)/(h/2)`. That is what
/// keeps the boundary second-order on a stretched mesh too, where `h_ghost ≠ h`.
pub fn fill_boundary_ghosts(mesh: &UniformMesh, geom: &Geom, t: &mut [f64]) {
    let ng = mesh.n_ghost();
    let dims = mesh.dims();
    let st = strides(mesh);
    for side in 0..6 {
        if !geom.owns_side(side, dims) {
            continue;
        }
        let a = side / 2;
        let hi = side % 2 == 1;
        // Raw index of the outermost interior layer on this side, and the step
        // outward into the ghost.
        let (r_int, step): (usize, isize) = if hi {
            (ng + dims[a] - 1, st[a] as isize)
        } else {
            (ng, -(st[a] as isize))
        };
        let g = geom.global_index(a, r_int, ng);
        let h = geom.h_global(a, g);
        let h_ghost = geom.h_global(a, if hi { g + 1 } else { g - 1 });
        let d = 0.5 * (h + h_ghost);
        let (b0, b1) = ((a + 1) % 3, (a + 2) % 3);
        for u in 0..dims[b0] {
            for v in 0..dims[b1] {
                let mut raw = [0usize; 3];
                raw[a] = r_int;
                raw[b0] = u + ng;
                raw[b1] = v + ng;
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let ghost = (c as isize + step) as usize;
                t[ghost] = match geom.bc[side] {
                    Bc::Dirichlet(tb) => t[c] + (tb - t[c]) * d / (0.5 * h),
                    Bc::Adiabatic => t[c],
                };
            }
        }
    }
}

/// One forward-Euler step of the 7-point conservative second difference, from
/// `t_old` (interior + filled ghosts) into `t_new`.
///
/// `t_new`'s interior cells are overwritten; its ghosts are left alone.
pub fn euler_step(
    mesh: &UniformMesh,
    geom: &Geom,
    alpha: f64,
    dt: f64,
    t_old: &[f64],
    t_new: &mut [f64],
) {
    let ng = mesh.n_ghost();
    let dims = mesh.dims();
    let st = strides(mesh);
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let tc = t_old[c];
                let loc = [i, j, k];
                let mut lap = 0.0f64;
                for a in 0..3 {
                    let g = geom.global_index(a, loc[a] + ng, ng);
                    let h = geom.h_global(a, g);
                    let dm = 0.5 * (h + geom.h_global(a, g - 1));
                    let dp = 0.5 * (h + geom.h_global(a, g + 1));
                    let tm = t_old[c - st[a]];
                    let tp = t_old[c + st[a]];
                    lap += ((tp - tc) / dp - (tc - tm) / dm) / h;
                }
                t_new[c] = tc + dt * alpha * lap;
            }
        }
    }
}

/// Copy the interior cells of `src` into `dst` (ghosts untouched).
pub fn copy_interior(mesh: &UniformMesh, src: &[f64], dst: &mut [f64]) {
    let ng = mesh.n_ghost();
    let dims = mesh.dims();
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                dst[c] = src[c];
            }
        }
    }
}

/// Largest relative deviation between [`Geom::h_global`] and the mesh's own
/// `StructuredMesh::spacing`, over the **interior** cells (where they must agree
/// exactly) and over the **ghost band** (where `UniformMesh` extrapolates and
/// they need not).
///
/// Returned as `(interior_max_rel, ghost_max_rel)`. The interior figure is a
/// gate — a non-zero value would mean this bench's geometry table and FIELD's
/// mesh disagree about the mesh being run. The ghost figure is a measurement.
pub fn spacing_deviation(mesh: &UniformMesh, geom: &Geom) -> (f64, f64) {
    let ng = mesh.n_ghost();
    let dims = mesh.dims();
    let td = mesh.total_dims();
    let mut interior = 0.0f64;
    let mut ghost = 0.0f64;
    for a in 0..3 {
        // The mesh's own width for every raw index on this axis. `spacing` only
        // takes *interior* indices, so the ghost widths are recovered exactly
        // from consecutive `cell_centroid` values: for adjacent raw cells,
        // `c(r+1) - c(r) = ½(h_r + h_{r+1})`, which inverts for the outer one
        // once the inner one is known.
        let centre = |r: usize| -> f64 {
            let mut raw = [ng, ng, ng];
            raw[a] = r;
            mesh.cell_centroid(mesh.idx_raw(raw[0], raw[1], raw[2]))[a]
        };
        let mut h_mesh = vec![0.0f64; td[a]];
        for r in ng..ng + dims[a] {
            h_mesh[r] = mesh.spacing(a, r - ng);
        }
        for r in (0..ng).rev() {
            h_mesh[r] = 2.0 * (centre(r + 1) - centre(r)) - h_mesh[r + 1];
        }
        for r in ng + dims[a]..td[a] {
            h_mesh[r] = 2.0 * (centre(r) - centre(r - 1)) - h_mesh[r - 1];
        }
        for r in 0..td[a] {
            let want = geom.h_global(a, geom.global_index(a, r, ng));
            let rel = ((h_mesh[r] - want) / want).abs();
            if r >= ng && r < ng + dims[a] {
                interior = interior.max(rel);
            } else {
                ghost = ghost.max(rel);
            }
        }
    }
    (interior, ghost)
}

/// `Σ_c V_c T_c` over this rank's **owned** cells — the discrete total enthalpy
/// divided by `ρ c_p`. Uses `FvMesh::is_local_cell` rather than an index test,
/// as the trait requires, so halo copies are never double-counted.
pub fn local_enthalpy(mesh: &UniformMesh, t: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            acc += mesh.cell_volume(c) * t[c];
        }
    }
    acc
}

/// Min and max over this rank's owned cells.
pub fn local_extremes(mesh: &UniformMesh, t: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            lo = lo.min(t[c]);
            hi = hi.max(t[c]);
        }
    }
    (lo, hi)
}
