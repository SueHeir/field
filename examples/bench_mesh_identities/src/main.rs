//! `bench_mesh_identities` — exact geometric-metric identities for FIELD's
//! finite-volume mesh substrate, on three mesh families, serial and under MPI.
//!
//! **Identity checks only.** There is no convergence ladder here and no
//! manufactured solution: every number this binary prints is a residual in an
//! identity that holds in closed form, so the gate is a fixed round-off band and
//! never a fitted order. Measuring the *order of accuracy* of the operators built
//! on these metrics is the next rung and is deliberately out of scope — see
//! README.md, "The follow-on rung".
//!
//! ```text
//! bench_mesh_identities serial                 # all three families, all variants
//! mpirun -np 4 bench_mesh_identities mpi       # the two structured families, decomposed
//! mpirun -np 4 bench_mesh_identities mpi 2,2,1 # ... at a forced process grid
//! ```
//!
//! Each run prints one `IDENT`/`XFORM`/`GHOSTANTI` line per case; `sweep.py`
//! parses them, gates them against the pre-registered bands, writes the JSON
//! under `results/` and regenerates `plots/mesh_identities.svg`.

#![warn(missing_docs)]

mod identities;

use field_amr::{ForestConfig, ForestMesh};
use field_core::mesh::{AdaptiveMesh, StructuredMesh};
use field_core::uniform::{factor_decomposition, rank_position};
use field_core::{FvMesh, UniformMesh, UniformMeshConfig, Vec3};
use grass_mpi::{finalize_mpi, get_mpi_world, CommBackend, MpiCommBackend};
use identities::{
    closure_and_volume, coarse_fine, harvest, norm3, pair_orientation, rel, stored_vs_analytic,
    sub3, transform_check, CellBox, Red, Report,
};
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// The transform under test in I5, and the pre-registered variants
// ---------------------------------------------------------------------------

/// `x -> s·x + t`, the map every metric must respond to by an exact power of `s`.
#[derive(Clone, Copy, Debug)]
struct Xform {
    /// Case label.
    name: &'static str,
    /// Uniform dilation factor.
    s: f64,
    /// Uniform translation.
    t: Vec3,
}

/// The variants every family is built at.
///
/// `base` is the identity map. `translate` moves the domain well away from the
/// origin, and deliberately mixes an exactly representable offset (`-1.25`,
/// `2.5`) with one that is not (`0.37`), so the run cannot pass by accident on
/// dyadic arithmetic alone. `dilate2` is the exactly representable dilation and
/// `dilate1p3` the one that is not. `shrink` checks the small-`s` direction,
/// where a dimensionally wrong product would show up with the opposite sign.
const VARIANTS: &[Xform] = &[
    Xform { name: "base", s: 1.0, t: [0.0, 0.0, 0.0] },
    Xform { name: "translate", s: 1.0, t: [0.37, -1.25, 2.5] },
    Xform { name: "dilate2", s: 2.0, t: [0.0, 0.0, 0.0] },
    Xform { name: "dilate1p3", s: 1.3, t: [0.0, 0.0, 0.0] },
    Xform { name: "shrink", s: 0.0625, t: [0.0, 0.0, 0.0] },
];

// ---------------------------------------------------------------------------
// Family 1 and 2 — structured, uniform and geometrically stretched
// ---------------------------------------------------------------------------

/// A `UniformMesh` specification, plus the analytic geometry it implies.
#[derive(Clone, Debug)]
struct StructuredSpec {
    /// Global interior cell counts.
    n: [usize; 3],
    /// Ghost layers per side.
    ng: usize,
    /// Domain bounds.
    lo: Vec3,
    /// Domain bounds.
    hi: Vec3,
    /// Geometric stretch ratio per axis (`1.0` = uniform). x is always uniform:
    /// `UniformMesh` only carries explicit edges in y and z.
    ratio: [f64; 3],
}

/// Geometric cell edges: `n` cells spanning `lo..hi` with each cell `q` times the
/// previous one. `q == 1` gives the uniform edges, by the same formula.
fn geometric_edges(n: usize, lo: f64, hi: f64, q: f64) -> Vec<f64> {
    // Closed form, not a running product: e_j = lo + (hi - lo) * S_j / S_n with
    // S_j the partial sum of q^i. A recurrence would accumulate its own drift
    // into the "exact" edges and quietly widen every residual below.
    let mut partial = Vec::with_capacity(n + 1);
    let mut acc = 0.0f64;
    let mut qp = 1.0f64;
    partial.push(0.0);
    for _ in 0..n {
        acc += qp;
        partial.push(acc);
        qp *= q;
    }
    let total = partial[n];
    let mut e: Vec<f64> = (0..=n)
        .map(|j| lo + (hi - lo) * (partial[j] / total))
        .collect();
    // Pin the ends exactly on the bounds; a division must not decide where the
    // domain starts or stops.
    e[0] = lo;
    e[n] = hi;
    e
}

impl StructuredSpec {
    /// The same mesh under `x -> s·x + t`.
    fn apply(&self, x: &Xform) -> StructuredSpec {
        let m = |v: Vec3| -> Vec3 {
            [
                x.s * v[0] + x.t[0],
                x.s * v[1] + x.t[1],
                x.s * v[2] + x.t[2],
            ]
        };
        StructuredSpec { n: self.n, ng: self.ng, lo: m(self.lo), hi: m(self.hi), ratio: self.ratio }
    }

    /// Global cell edges along `axis`.
    fn edges(&self, axis: usize) -> Vec<f64> {
        geometric_edges(self.n[axis], self.lo[axis], self.hi[axis], self.ratio[axis])
    }

    /// The `UniformMeshConfig` FIELD is handed.
    fn config(&self) -> UniformMeshConfig {
        UniformMeshConfig {
            nx: self.n[0],
            ny: self.n[1],
            nz: self.n[2],
            ng: self.ng,
            bounds_lo: self.lo,
            bounds_hi: self.hi,
            // Compile-only addition for field_core's new x grading axis; this
            // bench's ratio[0] stays 1.0, so every case it runs is unchanged.
            x_edges: None,
            y_edges: (self.ratio[1] != 1.0).then(|| self.edges(1)),
            z_edges: (self.ratio[2] != 1.0).then(|| self.edges(2)),
        }
    }

    /// Domain diagonal, the length scale for centroid residuals.
    fn diagonal(&self) -> f64 {
        norm3(sub3(self.hi, self.lo))
    }

    /// This rank's local interior extent and global cell offset, reproducing the
    /// documented block-partition rule (`n/np` cells per rank, the first
    /// `n % np` ranks taking one extra) from the *specification* rather than
    /// asking the mesh.
    fn extent_offset(&self, decomp: [i32; 3], pos: [i32; 3]) -> ([usize; 3], [usize; 3]) {
        let mut ext = [0usize; 3];
        let mut off = [0usize; 3];
        for d in 0..3 {
            let base = self.n[d] / decomp[d] as usize;
            let rem = self.n[d] % decomp[d] as usize;
            let p = pos[d] as usize;
            if p < rem {
                ext[d] = base + 1;
                off[d] = p * (base + 1);
            } else {
                ext[d] = base;
                off[d] = rem * (base + 1) + (p - rem) * base;
            }
        }
        (ext, off)
    }

    /// Analytic boxes for every cell of this rank's partition, ghosts included.
    ///
    /// **Every edge comes out of the global edge array wherever that array has
    /// one** — interior cells and in-domain ghosts alike. An in-domain ghost is a
    /// cell some *other* rank owns, so the truth about it is the owner's own
    /// geometry, and the owner reads that straight out of the global edges; the
    /// global edges are therefore the independent reference, not a restated rule.
    ///
    /// Only the band *outside* the physical domain has no global edge to slice
    /// and no owner anywhere. There the edge continues linearly from the
    /// **global** end spacing, which is the documented `UniformMesh` choice and
    /// the only possible definition of the truth out there; for that band alone
    /// I3 is self-consistency rather than an independent check — see README.md,
    /// "Where this is weak", item 1.
    fn boxes(&self, mesh: &UniformMesh, decomp: [i32; 3], pos: [i32; 3]) -> Vec<Option<CellBox>> {
        let (ext, off) = self.extent_offset(decomp, pos);
        let ng = self.ng;
        // Per-axis raw (ghost-inclusive) centre and width arrays.
        let mut centers: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut widths: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for d in 0..3 {
            let ge = self.edges(d);
            let n_global = self.n[d];
            let n_g = n_global as i64;
            let d_first = ge[1] - ge[0];
            let d_last = ge[n_global] - ge[n_global - 1];
            // Global edge `g`, with `g` allowed to run outside `[0, n_global]`.
            // This is verbatim `UniformMesh`'s own rule since `629ab09` ("make
            // stretched-mesh ghost geometry partition-invariant"): the same
            // expression over the same two `f64`s, so an in-domain ghost's
            // analytic box and the mesh's `cell_volume` / `cell_centroid` agree
            // *bitwise*, stretched or not, and so do two ranks that both see it.
            //
            // This loop used to extrapolate the whole ghost band off the
            // *rank-local* end spacing (`interior[0] - k·d_left`), which is the
            // rule `field_core` abandoned in `629ab09`. On a uniform axis the
            // two agree to within a rounding step; on a geometric one the
            // extrapolation is linear while the grid is not, so the `k`-th
            // ghost got the end cell's own width where the truth is that width
            // graded `k` cells further on. The relative width error is
            // therefore a clean power of the ratio — `r^k - 1` on the low side,
            // `r^-k - 1` on the high side — and relative *volume* errors
            // multiply across axes. At `ng = 2` that is the measured
            // `1.15² − 1 = 0.3225` on the `2,2,1` grid (a y-low ghost) and
            // `1.15²/0.9² − 1 = 0.632716` on `1,2,2` (y-low and z-high at
            // once). 20 red `i3_vol` / `i3_cellcent` rows, and it was the
            // *oracle* that was stale, not the substrate.
            let edge_at = |g: i64| -> f64 {
                if (0..=n_g).contains(&g) {
                    // In range: slice it. The owner slices the identical f64.
                    ge[g as usize]
                } else if g < 0 {
                    ge[0] + (g as f64) * d_first
                } else {
                    ge[n_global] + ((g - n_g) as f64) * d_last
                }
            };
            let g_lo = off[d] as i64 - ng as i64;
            for j in 0..ext[d] + 2 * ng {
                let e_lo = edge_at(g_lo + j as i64);
                let e_hi = edge_at(g_lo + j as i64 + 1);
                widths[d].push(e_hi - e_lo);
                centers[d].push(0.5 * (e_lo + e_hi));
            }
        }

        let total = mesh.total_dims();
        let mut out = vec![None; mesh.n_cells_total()];
        for ir in 0..total[0] {
            for jr in 0..total[1] {
                for kr in 0..total[2] {
                    let raw = [ir, jr, kr];
                    let ghost = (0..3).any(|d| raw[d] < ng || raw[d] >= ng + ext[d]);
                    out[mesh.idx_raw(ir, jr, kr)] = Some(CellBox {
                        center: [centers[0][ir], centers[1][jr], centers[2][kr]],
                        size: [widths[0][ir], widths[1][jr], widths[2][kr]],
                        level: 0,
                        ghost,
                    });
                }
            }
        }
        out
    }

    /// `StructuredMesh::spacing` against the analytic widths. Interior only:
    /// `spacing` is documented to take an *interior* index.
    fn spacing_check(&self, mesh: &UniformMesh, boxes: &[Option<CellBox>]) -> Report {
        let dims = mesh.dims();
        let mut worst = 0.0f64;
        for i in 0..dims[0] {
            for j in 0..dims[1] {
                for k in 0..dims[2] {
                    let b = boxes[mesh.idx(i, j, k)].expect("interior cell has a box");
                    for (axis, n) in [(0, i), (1, j), (2, k)] {
                        worst = worst.max(rel(
                            mesh.spacing(axis, n) - b.size[axis],
                            b.size[axis],
                        ));
                    }
                }
            }
        }
        let mut r = Report::new();
        r.max("i3_spacing", worst);
        r
    }
}

// ---------------------------------------------------------------------------
// Family 3 — a 2:1 refined block forest
// ---------------------------------------------------------------------------

/// A `ForestMesh` specification, plus the analytic geometry it implies.
#[derive(Clone, Debug)]
struct ForestSpec {
    /// Coarse base cell counts.
    nc: [usize; 3],
    /// Domain bounds.
    lo: Vec3,
    /// Domain bounds.
    hi: Vec3,
    /// Interior coarse cells split `2x2x2`.
    refine: Vec<[usize; 3]>,
}

impl ForestSpec {
    /// The same mesh under `x -> s·x + t`.
    fn apply(&self, x: &Xform) -> ForestSpec {
        let m = |v: Vec3| -> Vec3 {
            [
                x.s * v[0] + x.t[0],
                x.s * v[1] + x.t[1],
                x.s * v[2] + x.t[2],
            ]
        };
        ForestSpec { nc: self.nc, lo: m(self.lo), hi: m(self.hi), refine: self.refine.clone() }
    }

    /// The `ForestConfig` FIELD is handed.
    fn config(&self) -> ForestConfig {
        ForestConfig {
            ncx: self.nc[0],
            ncy: self.nc[1],
            ncz: self.nc[2],
            bounds_lo: self.lo,
            bounds_hi: self.hi,
            refine: self.refine.clone(),
        }
    }

    /// Domain diagonal.
    fn diagonal(&self) -> f64 {
        norm3(sub3(self.hi, self.lo))
    }

    /// Coarse cell size.
    fn dc(&self) -> Vec3 {
        [
            (self.hi[0] - self.lo[0]) / self.nc[0] as f64,
            (self.hi[1] - self.lo[1]) / self.nc[1] as f64,
            (self.hi[2] - self.lo[2]) / self.nc[2] as f64,
        ]
    }

    /// Analytic boxes, matched to mesh cells through a **quarter-cell integer
    /// lattice**.
    ///
    /// A two-level 2:1 forest on a Cartesian base grid can only place leaf
    /// centres on the lattice `lo + k·(dc/4)`, and the parity of `k` says which
    /// level the leaf is: a coarse centre lands on an even `k`, a fine centre on
    /// an odd one. So the integer lattice coordinate of a reported centroid
    /// determines the whole analytic box — size, level and ghost status — with no
    /// reference to the mesh's own `cell_volume` or `cell_level`, and the
    /// *residual* from the integer is itself the centroid-exactness measurement.
    ///
    /// Returns the boxes plus a report of how well the match went: the worst
    /// lattice residual (in units of `dc/4`), cells whose centroid is not on the
    /// lattice or not in the analytic set, analytic boxes no cell claimed, cells
    /// whose `is_local_cell` disagrees with the analytic ghost status, and cells
    /// whose `cell_level` disagrees with the analytic level.
    #[allow(clippy::needless_range_loop)]
    fn boxes(&self, mesh: &ForestMesh) -> (Vec<Option<CellBox>>, Report) {
        let dc = self.dc();
        let q = [dc[0] / 4.0, dc[1] / 4.0, dc[2] / 4.0];
        let ng = 1i64; // ForestMesh uses one coarse ghost layer
        let nc = [self.nc[0] as i64, self.nc[1] as i64, self.nc[2] as i64];

        let refined: std::collections::HashSet<[i64; 3]> = self
            .refine
            .iter()
            .map(|r| [r[0] as i64, r[1] as i64, r[2] as i64])
            .collect();

        // Expected boxes, keyed by integer lattice coordinate.
        let mut expect: HashMap<[i64; 3], CellBox> = HashMap::new();
        for ci in -ng..nc[0] + ng {
            for cj in -ng..nc[1] + ng {
                for ck in -ng..nc[2] + ng {
                    let c = [ci, cj, ck];
                    let ghost = (0..3).any(|d| c[d] < 0 || c[d] >= nc[d]);
                    let base_lo = [
                        self.lo[0] + ci as f64 * dc[0],
                        self.lo[1] + cj as f64 * dc[1],
                        self.lo[2] + ck as f64 * dc[2],
                    ];
                    if !ghost && refined.contains(&c) {
                        for sx in 0..2i64 {
                            for sy in 0..2i64 {
                                for sz in 0..2i64 {
                                    let s = [sx, sy, sz];
                                    let key = [
                                        4 * c[0] + 2 * s[0] + 1,
                                        4 * c[1] + 2 * s[1] + 1,
                                        4 * c[2] + 2 * s[2] + 1,
                                    ];
                                    let half = [dc[0] / 2.0, dc[1] / 2.0, dc[2] / 2.0];
                                    let center = [
                                        base_lo[0] + (sx as f64 + 0.5) * half[0],
                                        base_lo[1] + (sy as f64 + 0.5) * half[1],
                                        base_lo[2] + (sz as f64 + 0.5) * half[2],
                                    ];
                                    expect.insert(
                                        key,
                                        CellBox { center, size: half, level: 1, ghost: false },
                                    );
                                }
                            }
                        }
                    } else {
                        let key = [4 * c[0] + 2, 4 * c[1] + 2, 4 * c[2] + 2];
                        let center = [
                            base_lo[0] + 0.5 * dc[0],
                            base_lo[1] + 0.5 * dc[1],
                            base_lo[2] + 0.5 * dc[2],
                        ];
                        expect.insert(key, CellBox { center, size: dc, level: 0, ghost });
                    }
                }
            }
        }
        let n_expect = expect.len();

        let mut out = vec![None; mesh.n_cells_total()];
        let mut lattice = 0.0f64;
        let mut unmatched = 0usize;
        let mut ghost_bad = 0usize;
        let mut level_bad = 0usize;
        let mut claimed: std::collections::HashSet<[i64; 3]> = std::collections::HashSet::new();
        for c in 0..mesh.n_cells_total() {
            let cc = mesh.cell_centroid(c);
            let mut key = [0i64; 3];
            let mut res = 0.0f64;
            for d in 0..3 {
                let f = (cc[d] - self.lo[d]) / q[d];
                key[d] = f.round() as i64;
                res = res.max((f - f.round()).abs());
            }
            lattice = lattice.max(res);
            match expect.get(&key) {
                Some(b) if res < 1e-9 => {
                    out[c] = Some(*b);
                    claimed.insert(key);
                    if mesh.is_local_cell(c) == b.ghost {
                        ghost_bad += 1;
                    }
                    if mesh.cell_level(c) != b.level {
                        level_bad += 1;
                    }
                }
                _ => unmatched += 1,
            }
        }

        let mut r = Report::new();
        r.max("i3_lattice", lattice);
        r.count("i3_cells_unmatched", unmatched);
        r.count("i3_boxes_unclaimed", n_expect - claimed.len());
        r.count("i3_ghostflag_bad", ghost_bad);
        r.count("i3_level_bad", level_bad);
        (out, r)
    }
}

// ---------------------------------------------------------------------------
// Case drivers
// ---------------------------------------------------------------------------

/// Everything the identity checks need about one built mesh.
struct Built {
    mesh: Box<dyn FvMesh>,
    boxes: Vec<Option<CellBox>>,
    levels: Vec<u8>,
    faces: Vec<identities::FaceRec>,
    extra: Report,
    length: f64,
    /// Global interior index of every cell, for the cross-rank face key. Empty
    /// for a mesh family that has no global structured index (the forest).
    gmap: Vec<Option<[i64; 3]>>,
}

fn build_structured(spec: &StructuredSpec, decomp: [i32; 3], pos: [i32; 3]) -> Built {
    let mesh = UniformMesh::from_config_decomposed(&spec.config(), decomp, pos);
    let boxes = spec.boxes(&mesh, decomp, pos);
    let extra = spec.spacing_check(&mesh, &boxes);
    let faces = harvest(&mesh);
    let levels = vec![0u8; mesh.n_cells_total()];
    let gmap = global_index_map(&mesh, spec, decomp, pos);
    Built { length: spec.diagonal(), mesh: Box::new(mesh), boxes, levels, faces, extra, gmap }
}

fn build_forest(spec: &ForestSpec) -> (Built, Vec<(usize, usize, Vec3, Vec3)>) {
    let mesh = ForestMesh::from_config(&spec.config());
    let (boxes, extra) = spec.boxes(&mesh);
    let levels: Vec<u8> = (0..mesh.n_cells_total())
        .map(|c| mesh.cell_level(c))
        .collect();
    let mut reflux = Vec::new();
    mesh.for_each_coarse_fine_face(&mut |cf| {
        reflux.push((cf.coarse, cf.fine, cf.area_normal, cf.centroid));
    });
    let faces = harvest(&mesh);
    (
        Built {
            length: spec.diagonal(),
            mesh: Box::new(mesh),
            boxes,
            levels,
            faces,
            extra,
            gmap: Vec::new(),
        },
        reflux,
    )
}

/// Run I1, I2, I3 and I4's within-rank half on one built mesh.
fn run_identities(b: &Built, reflux: Option<&[(usize, usize, Vec3, Vec3)]>) -> Report {
    let m: &dyn FvMesh = b.mesh.as_ref();
    let mut r = closure_and_volume(m, &b.faces);
    r.extend(stored_vs_analytic(m, &b.faces, &b.boxes, &b.levels, b.length));
    r.extend(pair_orientation(m, &b.faces));
    r.extend(b.extra.clone());
    r.extend(coarse_fine(
        &b.faces,
        &b.boxes,
        &b.levels,
        reflux.unwrap_or(&[]),
    ));
    r
}

// ---------------------------------------------------------------------------
// The three families, pre-registered
// ---------------------------------------------------------------------------

/// Uniform: every edge length a power of two, so every analytic value is exactly
/// representable and the identities can be expected to come out at *exactly*
/// zero rather than merely inside the round-off band.
fn spec_uniform() -> StructuredSpec {
    StructuredSpec {
        n: [16, 16, 16],
        ng: 2,
        lo: [0.0, 0.0, 0.0],
        hi: [1.0, 1.0, 1.0],
        ratio: [1.0, 1.0, 1.0],
    }
}

/// Geometrically stretched through `y_edges` / `z_edges`: y expands by 1.15 per
/// cell and z *contracts* by 0.9, and the domain is not a cube, so neither the
/// cell widths nor the areas are exactly representable and the round-off band
/// has to do real work. x stays uniform because `UniformMesh` carries explicit
/// edges only in y and z.
fn spec_stretched() -> StructuredSpec {
    StructuredSpec {
        n: [16, 16, 16],
        ng: 2,
        lo: [0.0, 0.0, 0.0],
        hi: [1.0, 2.0, 3.0],
        ratio: [1.0, 1.15, 0.9],
    }
}

/// A 2:1 refined block forest. `dc = 0.25` is a power of two. The refinement list
/// is two **adjacent** coarse cells plus one **isolated** one, which is what makes
/// the case cover all three interface kinds in one mesh: coarse/coarse,
/// fine/fine (inside the two-cell patch), and 2:1 coarse/fine (all six sides of
/// the isolated cell and the outer sides of the patch). `ForestConfig` forbids
/// refining a boundary coarse cell, so every index is in `1..nc-1`.
fn spec_forest() -> ForestSpec {
    ForestSpec {
        nc: [6, 6, 6],
        lo: [0.0, 0.0, 0.0],
        hi: [1.5, 1.5, 1.5],
        refine: vec![[1, 1, 1], [2, 1, 1], [4, 4, 4]],
    }
}

// ---------------------------------------------------------------------------
// Serial driver
// ---------------------------------------------------------------------------

fn run_serial() {
    println!("HOST host={} arch={}", host_label(), std::env::consts::ARCH);

    for (family, structured) in [("uniform", true), ("stretched", true), ("forest", false)] {
        let mut base: Option<Built> = None;
        for v in VARIANTS {
            let (built, reflux) = if structured {
                let spec = if family == "uniform" { spec_uniform() } else { spec_stretched() };
                (build_structured(&spec.apply(v), [1, 1, 1], [0, 0, 0]), Vec::new())
            } else {
                let (b, rf) = build_forest(&spec_forest().apply(v));
                (b, rf)
            };
            let rep = run_identities(&built, Some(&reflux));
            println!(
                "{}",
                rep.line(
                    "IDENT",
                    &format!("family={family} variant={} ranks=1 decomp=1,1,1", v.name),
                )
            );

            if v.name == "base" {
                base = Some(built);
            } else {
                let b0 = base.as_ref().expect("base variant runs first");
                let rep = transform_check(
                    b0.mesh.as_ref(),
                    &b0.faces,
                    built.mesh.as_ref(),
                    &built.faces,
                    v.s,
                    v.t,
                    b0.length,
                );
                println!(
                    "{}",
                    rep.line(
                        "XFORM",
                        &format!(
                            "family={family} variant={} ranks=1 s={:.6e} tx={:.6e} ty={:.6e} tz={:.6e}",
                            v.name, v.s, v.t[0], v.t[1], v.t[2]
                        ),
                    )
                );
            }
        }
    }
    println!("DONE mode=serial");
}

// ---------------------------------------------------------------------------
// MPI driver — I4 across the ghost layer
// ---------------------------------------------------------------------------

/// Reduce a report across the communicator: `Red::Max` by max, `Red::Sum` by sum.
fn reduce(comm: &dyn CommBackend, r: &Report) -> Report {
    let mut out = Report::new();
    for (k, v, red) in &r.rows {
        let g = match red {
            Red::Max | Red::MaxInt => -comm.all_reduce_min_f64(-v),
            Red::Sum => comm.all_reduce_sum_f64(*v),
        };
        out.rows.push((k.clone(), g, *red));
    }
    out
}

/// Global interior index of every cell of this rank's partition, raw-index
/// addressed, derived through the public `idx_raw` so no storage layout is
/// assumed. `None` for a cell outside the global domain (an outer ghost at a
/// physical boundary).
fn global_index_map(
    mesh: &dyn StructuredMesh,
    spec: &StructuredSpec,
    decomp: [i32; 3],
    pos: [i32; 3],
) -> Vec<Option<[i64; 3]>> {
    let (_, off) = spec.extent_offset(decomp, pos);
    let total = mesh.total_dims();
    let ng = spec.ng as i64;
    let mut out = vec![None; mesh.n_cells_total()];
    for ir in 0..total[0] {
        for jr in 0..total[1] {
            for kr in 0..total[2] {
                let raw = [ir as i64, jr as i64, kr as i64];
                let g = [
                    off[0] as i64 + raw[0] - ng,
                    off[1] as i64 + raw[1] - ng,
                    off[2] as i64 + raw[2] - ng,
                ];
                let inside = (0..3).all(|d| g[d] >= 0 && g[d] < spec.n[d] as i64);
                out[mesh.idx_raw(ir, jr, kr)] = inside.then_some(g);
            }
        }
    }
    out
}

/// **I4 across the ghost layer.** A subdomain-boundary face is emitted by *both*
/// ranks that share it: rank A sees its owned cell and a halo copy of B's cell,
/// rank B sees the mirror. The two ranks run independent arithmetic on
/// independent coordinate arrays, so the claim "the normals the two cells see are
/// exact negations" stops being structural here and becomes a real measurement —
/// which is the whole reason this gate needs more than one rank.
///
/// Every such face is keyed by its **global** geometric identity (the axis, the
/// global cell-edge plane index along that axis, and the two global transverse
/// cell indices), gathered to rank 0, and required to appear exactly twice, from
/// two different ranks, with:
/// - the signed normal component an exact bitwise negation (`n_a + n_b == 0.0`),
/// - the stored face area bitwise equal,
/// - the stored face centroids agreeing to the round-off band.
///
/// The centroid is *not* required to be bitwise equal: the two ranks reach the
/// same plane by different index arithmetic (`x_c + dx/2` from the low side,
/// `x_c - dx/2` from the high side), which is an ulp-level difference in the
/// identity, not in the mesh.
#[allow(clippy::needless_range_loop)] // explicit axis indexing reads clearest
fn ghost_antisymmetry(
    comm: &dyn CommBackend,
    built: &Built,
    spec: &StructuredSpec,
    decomp: [i32; 3],
) -> Report {
    let rank = comm.rank();
    let size = comm.size();
    let mesh: &dyn FvMesh = built.mesh.as_ref();
    let gmap = &built.gmap;
    let faces = &built.faces;

    // Local payload: one 9-tuple per cross-rank face.
    let mut payload: Vec<f64> = Vec::new();
    let mut local_faces = 0usize;
    let mut no_key = 0usize;
    for f in faces {
        if f.patch.is_some() || mesh.is_local_cell(f.other) {
            continue;
        }
        local_faces += 1;
        let Some(g) = gmap[f.owner] else {
            no_key += 1;
            continue;
        };
        let plane = g[f.axis] + i64::from(f.hi);
        let o1 = (f.axis + 1) % 3;
        let o2 = (f.axis + 2) % 3;
        payload.extend_from_slice(&[
            f.axis as f64,
            plane as f64,
            g[o1] as f64,
            g[o2] as f64,
            f.area_normal[f.axis],
            f.centroid[0],
            f.centroid[1],
            f.centroid[2],
            f64::from(rank),
        ]);
    }

    // Expected count, from the process grid alone: each internal plane of a split
    // axis carries one face per transverse cell pair, and every one of them is
    // emitted by both of its two ranks.
    let mut expected = 0usize;
    for a in 0..3 {
        let o1 = (a + 1) % 3;
        let o2 = (a + 2) % 3;
        expected += (decomp[a] as usize - 1) * spec.n[o1] * spec.n[o2];
    }
    let expected_records = 2 * expected;

    let total_nokey = comm.all_reduce_sum_f64(no_key as f64) as usize;
    let _ = local_faces;

    let mut r = Report::new();
    if rank != 0 {
        comm.send_f64(0, &payload);
        comm.barrier();
        // Only rank 0 holds the verdict; the others report the same shape with
        // zeroed residuals so the reduced line below is well defined.
        r.count("g_records", 0);
        r.count("g_expected", 0);
        r.count("g_pairs", 0);
        r.count("g_not_two", 0);
        r.count("g_same_rank", 0);
        r.count("g_nokey", 0);
        r.count("g_sign_bad", 0);
        r.count("g_area_bad", 0);
        r.max("g_cent", 0.0);
        return r;
    }

    let mut all = payload;
    for _ in 1..size {
        all.extend(comm.recv_f64_any());
    }
    comm.barrier();

    let mut by_key: HashMap<(i64, i64, i64, i64), Vec<[f64; 5]>> = HashMap::new();
    let mut p = 0usize;
    while p < all.len() {
        let key = (
            all[p] as i64,
            all[p + 1] as i64,
            all[p + 2] as i64,
            all[p + 3] as i64,
        );
        by_key.entry(key).or_default().push([
            all[p + 4],
            all[p + 5],
            all[p + 6],
            all[p + 7],
            all[p + 8],
        ]);
        p += 9;
    }

    let mut not_two = 0usize;
    let mut same_rank = 0usize;
    let mut sign_bad = 0usize;
    let mut area_bad = 0usize;
    let mut cent = identities::Acc::default();
    let diag = spec.diagonal();
    for v in by_key.values() {
        if v.len() != 2 {
            not_two += 1;
            continue;
        }
        if v[0][4] == v[1][4] {
            same_rank += 1;
        }
        // Exact antisymmetry: no tolerance.
        if v[0][0] + v[1][0] != 0.0 {
            sign_bad += 1;
        }
        if v[0][0].abs() != v[1][0].abs() {
            area_bad += 1;
        }
        let c0 = [v[0][1], v[0][2], v[0][3]];
        let c1 = [v[1][1], v[1][2], v[1][3]];
        cent.add(rel(norm3(sub3(c0, c1)), diag));
    }

    r.count("g_records", all.len() / 9);
    r.count("g_expected", expected_records);
    r.count("g_pairs", by_key.len());
    r.count("g_not_two", not_two);
    r.count("g_same_rank", same_rank);
    r.count("g_nokey", total_nokey);
    r.count("g_sign_bad", sign_bad);
    r.count("g_area_bad", area_bad);
    r.max("g_cent", cent.max);
    r
}

fn run_mpi(forced: Option<[i32; 3]>) {
    let world = get_mpi_world();
    let backend = MpiCommBackend::new(world);
    let comm: &dyn CommBackend = &backend;
    let rank = comm.rank();
    let size = comm.size();

    if rank == 0 {
        println!("HOST host={} arch={}", host_label(), std::env::consts::ARCH);
    }

    for family in ["uniform", "stretched"] {
        let spec0 = if family == "uniform" { spec_uniform() } else { spec_stretched() };
        let decomp = forced.unwrap_or_else(|| {
            factor_decomposition(size, [spec0.n[0], spec0.n[1], spec0.n[2]])
                .expect("rank count must decompose")
        });
        assert_eq!(
            decomp[0] * decomp[1] * decomp[2],
            size,
            "forced decomposition must multiply to the rank count"
        );
        let pos = rank_position(rank, decomp);
        let dtag = format!("{},{},{}", decomp[0], decomp[1], decomp[2]);

        let mut base: Option<Built> = None;
        for v in VARIANTS {
            let spec = spec0.apply(v);
            let built = build_structured(&spec, decomp, pos);
            let mut rep = reduce(comm, &run_identities(&built, None));
            let g = ghost_antisymmetry(comm, &built, &spec, decomp);
            rep.extend(reduce(comm, &g));
            if rank == 0 {
                println!(
                    "{}",
                    rep.line(
                        "IDENT",
                        &format!(
                            "family={family} variant={} ranks={size} decomp={dtag}",
                            v.name
                        ),
                    )
                );
            }

            if v.name == "base" {
                base = Some(built);
            } else {
                let b0 = base.as_ref().expect("base variant runs first");
                let rep = reduce(
                    comm,
                    &transform_check(
                        b0.mesh.as_ref(),
                        &b0.faces,
                        built.mesh.as_ref(),
                        &built.faces,
                        v.s,
                        v.t,
                        b0.length,
                    ),
                );
                if rank == 0 {
                    println!(
                        "{}",
                        rep.line(
                            "XFORM",
                            &format!(
                                "family={family} variant={} ranks={size} decomp={dtag} s={:.6e} tx={:.6e} ty={:.6e} tz={:.6e}",
                                v.name, v.s, v.t[0], v.t[1], v.t[2]
                            ),
                        )
                    );
                }
            }
        }
    }
    comm.barrier();
    if rank == 0 {
        println!("DONE mode=mpi ranks={size}");
    }
    finalize_mpi();
}

fn host_label() -> String {
    // `MAC_RUN_HOST` is what `mac-run` sets on the Macs; the batch queue on
    // elizabeth-hpc exports neither it nor `HOSTNAME`, so fall back to the
    // kernel's own name. Every reported residual has to say which host produced
    // it: f64 results can differ in the last bits between aarch64 and x86-64.
    std::env::var("MAC_RUN_HOST")
        .ok()
        .or_else(|| std::env::var("HOSTNAME").ok())
        .or_else(|| {
            std::fs::read_to_string("/proc/sys/kernel/hostname")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "unknown".to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None | Some("serial") => run_serial(),
        Some("mpi") => {
            let forced = args.get(2).map(|s| {
                let v: Vec<i32> = s
                    .split(',')
                    .map(|x| x.parse().expect("decomposition must be i,j,k"))
                    .collect();
                assert_eq!(v.len(), 3, "decomposition must be i,j,k");
                [v[0], v[1], v[2]]
            });
            run_mpi(forced);
        }
        Some(other) => {
            eprintln!("unknown mode {other:?}; expected `serial` or `mpi [i,j,k]`");
            std::process::exit(64);
        }
    }
}
