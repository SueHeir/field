//! `bench_forest_multilevel_faces` — the face list of a **multi-level**
//! `field_amr::ForestMesh`, against an independent geometric oracle.
//!
//! `examples/bench_mesh_identities` gates FIELD's exact geometric-metric
//! identities on three mesh families, one of which is a **two-level**
//! `ForestMesh`. This bench is the deeper rung: the same identities on a
//! three-level forest, a four-level one, and on deliberately **unbalanced**
//! jumps (4:1 and 8:1), none of which any FIELD test reached before.
//!
//! Why that mattered. `ForestMesh`'s emit-once rule — which of the slot pairs
//! covering a face is allowed to emit it — was written as "skip unless both
//! leaves are level 0 and both transverse slot indices are even". That is the
//! correct predicate exactly when the deepest refinement in the mesh is level 1,
//! which was all `ForestMesh` could build, so it passed by accident. At three
//! levels it drops ¾ of every level-0/level-0 face and emits every
//! level-1/level-1 face four times over.
//!
//! The oracle is the point. Every number below is compared against geometry
//! re-derived from the mesh **specification**, by a different algorithm from the
//! one the mesh uses:
//!
//! - **leaf boxes** from the spec's base grid and per-cell depth, by direct
//!   arithmetic (`lo + (s + ½)·dc/2^d`);
//! - **the face list** from those boxes by an O(N²) *geometric adjacency* pass —
//!   for every unordered leaf pair, do the boxes touch on one axis with positive
//!   overlap on the other two, and if so what is the contact rectangle. A box
//!   pair touches on at most one axis with at most one rectangle, so "one oracle
//!   entry per adjacent pair" *is* the emit-once statement;
//! - **a closed-form hand count** for the `jump41` case (342 records, 54 of them
//!   on the domain boundary; the derivation is in README.md), so the O(N²) pass
//!   is itself checked against arithmetic done on paper rather than in code;
//! - **a closed-form area balance** on every case: each interior leaf's full
//!   surface is covered exactly once by records, so
//!   `2·ΣA_f − ΣA_boundary = Σ_interior surface(c)` with the right-hand side
//!   computed from leaf extents alone. This one needs no pair enumeration at
//!   all, so it cannot share a bug with the adjacency pass.
//!
//! Output is one `RESULT case=<name> k=v …` line per case; `sweep.py` parses it
//! and gates every key against the bands pre-registered in README.md.

use field_amr::{ForestConfig, ForestMesh, ForestSpec};
use field_core::{AdaptiveMesh, FvMesh, Vec3};
use std::collections::{BTreeSet, HashMap};

// ───────────────────────────── small vector helpers ─────────────────────────

fn norm3(a: Vec3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// `|v| / d`, or `|v|` when `d` is not positive.
fn rel(v: f64, d: f64) -> f64 {
    if d > 0.0 {
        v.abs() / d
    } else {
        v.abs()
    }
}

/// Running maximum of a residual.
#[derive(Clone, Copy, Default)]
struct Acc {
    n: usize,
    max: f64,
}

impl Acc {
    fn add(&mut self, v: f64) {
        self.n += 1;
        if v > self.max {
            self.max = v;
        }
    }
}

/// Compensated (Kahan–Babuška–Neumaier) summation.
///
/// The area and volume balances below sum tens of thousands of terms, and naive
/// summation's relative error bound is `n·eps` — at `n = 4·10⁴` that is `9e-12`,
/// which would force a band three orders of magnitude looser than the identity
/// deserves purely as an artefact of how the sum was taken. Compensated
/// summation brings the floor back to a few `eps` so the band can be stated
/// against the *identity* instead of against the loop length.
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
    fn of(it: impl Iterator<Item = f64>) -> f64 {
        let mut k = Kahan::default();
        for v in it {
            k.add(v);
        }
        k.total()
    }
}

// ───────────────────────────── the analytic oracle ──────────────────────────

/// One analytic leaf box, derived from the spec with no help from the mesh.
#[derive(Clone, Copy, Debug)]
struct OracleLeaf {
    center: Vec3,
    size: Vec3,
    level: u8,
    ghost: bool,
}

impl OracleLeaf {
    fn surface(&self) -> f64 {
        2.0 * (self.size[0] * self.size[1]
            + self.size[1] * self.size[2]
            + self.size[2] * self.size[0])
    }
}

/// Every leaf the spec implies. Walked in the same *order* the mesh builds them
/// (ghost-inclusive base grid, then the `2^d` block inside each base cell), so
/// leaf indices line up and a per-cell comparison is possible — but every
/// coordinate here is computed from the spec, not read from the mesh.
fn oracle_leaves(spec: &ForestSpec) -> Vec<OracleLeaf> {
    let nc = [spec.ncx, spec.ncy, spec.ncz];
    let dc = [
        (spec.bounds_hi[0] - spec.bounds_lo[0]) / nc[0] as f64,
        (spec.bounds_hi[1] - spec.bounds_lo[1]) / nc[1] as f64,
        (spec.bounds_hi[2] - spec.bounds_lo[2]) / nc[2] as f64,
    ];
    let mut depth: HashMap<[usize; 3], u8> = HashMap::new();
    for &(r, d) in &spec.depth {
        let e = depth.entry([r[0] + 1, r[1] + 1, r[2] + 1]).or_insert(0);
        *e = (*e).max(d);
    }
    // Mirror interior refinement into face-adjacent ghost base cells, matching
    // ForestMesh's one-ghost-per-boundary-face contract.
    let nct = [nc[0] + 2, nc[1] + 2, nc[2] + 2];
    let mirrored: Vec<([usize; 3], u8)> = depth
        .iter()
        .filter(|&(_, &d)| d > 0)
        .flat_map(|(&c, &d)| {
            (0..3).flat_map(move |axis| {
                [-1i64, 1].into_iter().filter_map(move |dir| {
                    let v = c[axis] as i64 + dir;
                    if v < 0 || v >= nct[axis] as i64 {
                        return None;
                    }
                    let mut n = c;
                    n[axis] = v as usize;
                    ((0..3).any(|a| n[a] == 0 || n[a] == nc[a] + 1)).then_some((n, d))
                })
            })
        })
        .collect();
    for (n, d) in mirrored {
        let e = depth.entry(n).or_insert(0);
        *e = (*e).max(d);
    }
    let mut out = Vec::new();
    for ci in 0..nc[0] + 2 {
        for cj in 0..nc[1] + 2 {
            for ck in 0..nc[2] + 2 {
                let cc = [ci, cj, ck];
                let ghost = (0..3).any(|a| cc[a] == 0 || cc[a] == nc[a] + 1);
                let d = depth.get(&cc).copied().unwrap_or(0);
                let nk = 1usize << d;
                let h = [dc[0] / nk as f64, dc[1] / nk as f64, dc[2] / nk as f64];
                let lo = [
                    spec.bounds_lo[0] + (ci as f64 - 1.0) * dc[0],
                    spec.bounds_lo[1] + (cj as f64 - 1.0) * dc[1],
                    spec.bounds_lo[2] + (ck as f64 - 1.0) * dc[2],
                ];
                for sx in 0..nk {
                    for sy in 0..nk {
                        for sz in 0..nk {
                            out.push(OracleLeaf {
                                center: [
                                    lo[0] + (sx as f64 + 0.5) * h[0],
                                    lo[1] + (sy as f64 + 0.5) * h[1],
                                    lo[2] + (sz as f64 + 0.5) * h[2],
                                ],
                                size: h,
                                level: d,
                                ghost,
                            });
                        }
                    }
                }
            }
        }
    }
    out
}

/// One analytic physical face: the maximal planar contact rectangle between two
/// adjacent leaf boxes, keyed by geometry alone.
#[derive(Clone, Copy, Debug)]
struct OracleFace {
    axis: usize,
    centroid: Vec3,
    area: f64,
    /// Number of the two leaves that are interior (1 ⇒ a domain-boundary face).
    interior: usize,
}

/// Physical faces by **geometric adjacency** over the analytic leaf boxes: an
/// O(N²) pass that is a different algorithm from the mesh's slot walk.
///
/// Two boxes share a face when their centres are separated along one axis by
/// exactly half the sum of their extents on that axis *and* their footprints
/// overlap with positive area on the other two. Edge and corner contacts have
/// zero area and are excluded, which is the same convention `ForestMesh` uses.
fn oracle_faces(leaves: &[OracleLeaf]) -> Vec<OracleFace> {
    let tol = 1e-12;
    let mut out = Vec::new();
    for (i, a) in leaves.iter().enumerate() {
        for b in leaves.iter().skip(i + 1) {
            if a.ghost && b.ghost {
                continue; // ghost/ghost: not part of any control volume
            }
            for axis in 0..3 {
                let o1 = (axis + 1) % 3;
                let o2 = (axis + 2) % 3;
                let gap =
                    (b.center[axis] - a.center[axis]).abs() - 0.5 * (a.size[axis] + b.size[axis]);
                if gap.abs() > tol * (a.size[axis] + b.size[axis]) {
                    continue;
                }
                let mut ok = true;
                let mut lo = [0.0f64; 3];
                let mut hi = [0.0f64; 3];
                for &t in &[o1, o2] {
                    lo[t] = (a.center[t] - 0.5 * a.size[t]).max(b.center[t] - 0.5 * b.size[t]);
                    hi[t] = (a.center[t] + 0.5 * a.size[t]).min(b.center[t] + 0.5 * b.size[t]);
                    if hi[t] - lo[t] <= tol * a.size[t] {
                        ok = false;
                    }
                }
                if !ok {
                    continue;
                }
                let plane = if b.center[axis] > a.center[axis] {
                    a.center[axis] + 0.5 * a.size[axis]
                } else {
                    a.center[axis] - 0.5 * a.size[axis]
                };
                let mut c = [0.0f64; 3];
                c[axis] = plane;
                c[o1] = 0.5 * (lo[o1] + hi[o1]);
                c[o2] = 0.5 * (lo[o2] + hi[o2]);
                out.push(OracleFace {
                    axis,
                    centroid: c,
                    area: (hi[o1] - lo[o1]) * (hi[o2] - lo[o2]),
                    interior: usize::from(!a.ghost) + usize::from(!b.ghost),
                });
            }
        }
    }
    out
}

/// Sortable key for matching two face lists without depending on either side's
/// enumeration order. Quantised at `1e-9` of the domain scale — far coarser than
/// the round-off these coordinates carry, far finer than any geometric
/// distinction in these meshes. The residual comparison below is what measures
/// the coordinates; this only decides *which* face matches which.
fn face_key(axis: usize, c: Vec3, area: f64, scale: f64) -> (usize, i64, i64, i64, i64) {
    let q = |v: f64| (v / (1e-9 * scale)).round() as i64;
    (axis, q(c[0]), q(c[1]), q(c[2]), q(area / scale))
}

// ───────────────────────────── the report ───────────────────────────────────

/// An ordered bag of named scalars, printed as one `k=v` line.
#[derive(Default)]
struct Report {
    rows: Vec<(String, f64, bool)>,
}

impl Report {
    /// A residual, printed in exponent form.
    fn max(&mut self, k: &str, v: f64) {
        self.rows.push((k.to_string(), v, false));
    }
    /// A count or an integer bound, printed as an integer.
    fn count(&mut self, k: &str, v: usize) {
        self.rows.push((k.to_string(), v as f64, true));
    }
    fn line(&self, case: &str) -> String {
        let mut s = format!("RESULT case={case}");
        for (k, v, int) in &self.rows {
            if *int {
                s.push_str(&format!(" {k}={v:.0}"));
            } else {
                s.push_str(&format!(" {k}={v:.12e}"));
            }
        }
        s
    }
}

// ───────────────────────────── the cases ────────────────────────────────────

/// A named case: a spec, plus the closed-form expectations known on paper.
struct Case {
    name: &'static str,
    spec: ForestSpec,
    /// Hand-derived record count, where one exists (see README.md).
    faces_closed_form: Option<usize>,
    /// Hand-derived boundary record count, where one exists.
    boundary_closed_form: Option<usize>,
    /// Level ratios the mesh is built to carry across its jumps (2 for a
    /// 2:1-balanced mesh, 4 for a 4:1 jump, …).
    want_ratios: &'static [usize],
    /// Number of distinct refinement levels the mesh must present.
    want_levels: usize,
}

/// Concentric depth shells in a `n³` interior base grid: depth
/// `max_depth - chebyshev_radius`, clamped at 0. That is 2:1-balanced by
/// construction, because adjacent base cells differ by at most one shell.
fn shells(n: usize, max_depth: u8) -> Vec<([usize; 3], u8)> {
    let c = (n - 1) as i64 / 2;
    let mut out = Vec::new();
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let r = [
                    (i as i64 - c).abs(),
                    (j as i64 - c).abs(),
                    (k as i64 - c).abs(),
                ]
                .into_iter()
                .max()
                .unwrap();
                let d = max_depth as i64 - r;
                if d > 0 {
                    out.push(([i, j, k], d as u8));
                }
            }
        }
    }
    out
}

fn cases() -> Vec<Case> {
    // The two-level control: the mesh `bench_mesh_identities` already gates,
    // built here through the generalised path. Its job is to go red if the
    // generalisation changed the two-level answer.
    let two_level = ForestSpec::from(&ForestConfig {
        ncx: 4,
        ncy: 4,
        ncz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0, 1.0, 0.25],
        refine: vec![[1, 1, 0], [2, 1, 0], [1, 2, 0], [2, 2, 0]],
    });

    vec![
        Case {
            name: "two_level",
            spec: two_level,
            faces_closed_form: None,
            boundary_closed_form: None,
            want_ratios: &[2],
            want_levels: 2,
        },
        Case {
            // Three levels, 2:1-balanced, on translated non-dyadic bounds. The
            // level-1/level-2 jump is one whose *coarse* side is not the base
            // level — the case that broke the old `level == 0` tests.
            name: "three_level",
            spec: ForestSpec {
                ncx: 5,
                ncy: 5,
                ncz: 5,
                bounds_lo: [-0.75, 0.5, 2.25],
                bounds_hi: [1.75, 3.0, 4.75],
                depth: shells(5, 2),
            },
            faces_closed_form: None,
            boundary_closed_form: None,
            want_ratios: &[2],
            want_levels: 3,
        },
        Case {
            // Four levels, 2:1-balanced: the ladder does not stop at three.
            name: "four_level",
            spec: ForestSpec {
                ncx: 7,
                ncy: 7,
                ncz: 7,
                bounds_lo: [0.0; 3],
                bounds_hi: [7.0; 3],
                depth: shells(7, 3),
            },
            faces_closed_form: None,
            boundary_closed_form: None,
            want_ratios: &[2],
            want_levels: 4,
        },
        Case {
            // The deliberate 4:1 jump: one depth-2 base cell, depth-0
            // neighbours on all six sides. 2:1 balance violated on purpose.
            // This is the case with a closed-form count (README.md).
            name: "jump41",
            spec: ForestSpec {
                ncx: 3,
                ncy: 3,
                ncz: 3,
                bounds_lo: [0.0; 3],
                bounds_hi: [3.0; 3],
                depth: vec![([1, 1, 1], 2)],
            },
            faces_closed_form: Some(342),
            boundary_closed_form: Some(54),
            want_ratios: &[4],
            want_levels: 2,
        },
        Case {
            // Two adjacent 4:1 patches on translated non-dyadic bounds, so the
            // mesh also carries a level-2/level-2 interface.
            name: "jump41_pair",
            spec: ForestSpec {
                ncx: 5,
                ncy: 4,
                ncz: 4,
                bounds_lo: [0.37, -1.25, 2.5],
                bounds_hi: [1.87, 0.25, 4.0],
                depth: vec![([1, 1, 1], 2), ([2, 1, 1], 2)],
            },
            faces_closed_form: None,
            boundary_closed_form: None,
            want_ratios: &[4],
            want_levels: 2,
        },
        Case {
            // 8:1. The rule is general, not tuned to 4.
            name: "jump81",
            spec: ForestSpec {
                ncx: 3,
                ncy: 3,
                ncz: 3,
                bounds_lo: [0.0; 3],
                bounds_hi: [3.0; 3],
                depth: vec![([1, 1, 1], 3)],
            },
            faces_closed_form: None,
            boundary_closed_form: None,
            want_ratios: &[8],
            want_levels: 2,
        },
    ]
}

// ───────────────────────────── the checks ───────────────────────────────────

#[allow(clippy::needless_range_loop)]
fn run(case: &Case) -> Report {
    let spec = &case.spec;
    let m = ForestMesh::from_spec(spec);
    let n = m.n_cells_total();
    let want_leaves = oracle_leaves(spec);
    let oracle = oracle_faces(&want_leaves);
    let domain: f64 = norm3([
        spec.bounds_hi[0] - spec.bounds_lo[0],
        spec.bounds_hi[1] - spec.bounds_lo[1],
        spec.bounds_hi[2] - spec.bounds_lo[2],
    ]);
    let scale: f64 = (0..3)
        .map(|d| spec.bounds_hi[d] - spec.bounds_lo[d])
        .fold(0.0f64, f64::max);

    let mut r = Report::default();
    r.count("cells_total", n);
    r.count(
        "cells_owned",
        (0..n).filter(|&c| m.is_local_cell(c)).count(),
    );
    r.count("cells_oracle_delta", n.abs_diff(want_leaves.len()));
    let hist = m.leaves_per_level();
    r.count("levels", hist.iter().filter(|&&c| c > 0).count());
    r.count("level_max", hist.len() - 1);

    // ── leaf geometry against the analytic boxes ──
    let mut lvl_bad = 0usize;
    let mut ghost_bad = 0usize;
    let mut vol = Acc::default();
    let mut cellcent = Acc::default();
    let mut size_dev = Acc::default();
    if n == want_leaves.len() {
        for c in 0..n {
            let w = want_leaves[c];
            if m.cell_level(c) != w.level {
                lvl_bad += 1;
            }
            if m.is_local_cell(c) == w.ghost {
                ghost_bad += 1;
            }
            let v = w.size[0] * w.size[1] * w.size[2];
            vol.add(rel(m.cell_volume(c) - v, v));
            cellcent.add(rel(norm3(sub3(m.cell_centroid(c), w.center)), domain));
            for d in 0..3 {
                size_dev.add(rel(m.cell_size_at(c)[d] - w.size[d], w.size[d]));
            }
        }
    }
    r.count("leaf_level_bad", lvl_bad);
    r.count("leaf_ghost_bad", ghost_bad);
    r.max("leaf_vol", vol.max);
    r.max("leaf_size", size_dev.max);
    r.max("leaf_cent", cellcent.max);

    // ── harvest the face list once ──
    struct Rec {
        owner: usize,
        other: usize,
        axis: usize,
        hi: bool,
        area: f64,
        off_axis: f64,
        centroid: Vec3,
        area_normal: Vec3,
        patch: Option<u32>,
    }
    let mut recs: Vec<Rec> = Vec::new();
    m.for_each_face(&mut |f| {
        let mut axis = 0usize;
        for d in 1..3 {
            if f.area_normal[d].abs() > f.area_normal[axis].abs() {
                axis = d;
            }
        }
        let mut off = 0.0f64;
        for d in 0..3 {
            if d != axis {
                off = off.max(f.area_normal[d].abs());
            }
        }
        recs.push(Rec {
            owner: f.owner,
            other: f.other,
            axis,
            hi: f.area_normal[axis] > 0.0,
            area: f.area_normal[axis].abs(),
            off_axis: off,
            centroid: f.centroid,
            area_normal: f.area_normal,
            patch: f.patch,
        });
    });
    let n_bnd = recs.iter().filter(|f| f.patch.is_some()).count();
    r.count("faces", recs.len());
    r.count("faces_oracle", oracle.len());
    r.count("faces_boundary", n_bnd);
    r.count(
        "faces_boundary_oracle",
        oracle.iter().filter(|f| f.interior == 1).count(),
    );

    // ── EMIT-ONCE: the emitted multiset equals the oracle's ──
    let mut got: Vec<_> = recs
        .iter()
        .map(|f| face_key(f.axis, f.centroid, f.area, scale))
        .collect();
    let mut want: Vec<_> = oracle
        .iter()
        .map(|f| face_key(f.axis, f.centroid, f.area, scale))
        .collect();
    got.sort_unstable();
    want.sort_unstable();
    let mut mismatch = 0usize;
    let (mut i, mut j) = (0usize, 0usize);
    while i < got.len() || j < want.len() {
        match (got.get(i), want.get(j)) {
            (Some(a), Some(b)) if a == b => {
                i += 1;
                j += 1;
            }
            (Some(a), Some(b)) if a < b => {
                mismatch += 1;
                i += 1;
            }
            (Some(_), Some(_)) => {
                mismatch += 1;
                j += 1;
            }
            (Some(_), None) => {
                mismatch += 1;
                i += 1;
            }
            (None, Some(_)) => {
                mismatch += 1;
                j += 1;
            }
            (None, None) => unreachable!(),
        }
    }
    r.count("emit_mismatch", mismatch);
    r.count(
        "faces_closed_form_delta",
        case.faces_closed_form
            .map(|e| recs.len().abs_diff(e))
            .unwrap_or(0),
    );
    r.count(
        "faces_boundary_closed_form_delta",
        case.boundary_closed_form
            .map(|e| n_bnd.abs_diff(e))
            .unwrap_or(0),
    );

    // Residuals of the matched geometry: having established the multisets are
    // the same at 1e-9·scale, measure how close each matched pair really is.
    let mut face_area = Acc::default();
    let mut face_cent = Acc::default();
    {
        let mut by_key: HashMap<(usize, i64, i64, i64, i64), Vec<&OracleFace>> = HashMap::new();
        for f in &oracle {
            by_key
                .entry(face_key(f.axis, f.centroid, f.area, scale))
                .or_default()
                .push(f);
        }
        for f in &recs {
            let k = face_key(f.axis, f.centroid, f.area, scale);
            if let Some(w) = by_key.get(&k).and_then(|v| v.first()) {
                face_area.add(rel(f.area - w.area, w.area));
                face_cent.add(rel(norm3(sub3(f.centroid, w.centroid)), domain));
            }
        }
    }
    r.max("face_area", face_area.max);
    r.max("face_cent", face_cent.max);

    // ── pair structure: multiplicity, reversal, non-local owners ──
    let mut mult: HashMap<(usize, usize), usize> = HashMap::new();
    let mut nonlocal = 0usize;
    let mut orient_bad = 0usize;
    let mut offaxis = Acc::default();
    for f in &recs {
        *mult.entry((f.owner, f.other)).or_insert(0) += 1;
        if !m.is_local_cell(f.owner) {
            nonlocal += 1;
        }
        let d = sub3(m.cell_centroid(f.other), m.cell_centroid(f.owner));
        if f.area_normal[0] * d[0] + f.area_normal[1] * d[1] + f.area_normal[2] * d[2] <= 0.0 {
            orient_bad += 1;
        }
        offaxis.add(rel(f.off_axis, f.area));
    }
    let pair_mult_max = mult.values().copied().max().unwrap_or(0);
    let reversed = mult
        .keys()
        .filter(|&&(o, t)| o < t && mult.contains_key(&(t, o)))
        .count();
    r.count("pair_mult_max", pair_mult_max);
    r.count("pair_reversed", reversed);
    r.count("nonlocal_owners", nonlocal);
    r.count("orientation_bad", orient_bad);
    r.max("offaxis", offaxis.max);

    // ── I1 closure, I2 divergence-theorem volume, per-side area ──
    let mut sum = vec![[0.0f64; 3]; n];
    let mut atot = vec![0.0f64; n];
    let mut vdiv = vec![0.0f64; n];
    let mut vmag = vec![0.0f64; n];
    let mut side = vec![0.0f64; 6 * n];
    let mut side_wc = vec![[0.0f64; 3]; 6 * n];
    let mut side_jump = vec![false; 6 * n];
    let mut side_recs = vec![0usize; 6 * n];
    for f in &recs {
        let a = norm3(f.area_normal);
        let xn: f64 = (0..3).map(|d| f.centroid[d] * f.area_normal[d]).sum();
        for d in 0..3 {
            sum[f.owner][d] += f.area_normal[d];
            sum[f.other][d] -= f.area_normal[d];
        }
        atot[f.owner] += a;
        atot[f.other] += a;
        vdiv[f.owner] += xn;
        vdiv[f.other] -= xn;
        vmag[f.owner] += xn.abs();
        vmag[f.other] += xn.abs();
        let jump = f.patch.is_none() && m.cell_level(f.owner) != m.cell_level(f.other);
        for (cell, hi) in [(f.owner, f.hi), (f.other, !f.hi)] {
            let s = 6 * cell + 2 * f.axis + usize::from(hi);
            side[s] += f.area;
            for d in 0..3 {
                side_wc[s][d] += f.area * f.centroid[d];
            }
            side_recs[s] += 1;
            side_jump[s] |= jump;
        }
    }
    let mut i1 = Acc::default();
    let mut i2_cond = Acc::default();
    let mut i2_rel = Acc::default();
    let mut area_side = Acc::default();
    let mut cent_flat = Acc::default();
    let mut cent_jump = Acc::default();
    let mut missing = 0usize;
    let mut jump_sides = 0usize;
    for c in 0..n {
        if !m.is_local_cell(c) {
            continue;
        }
        i1.add(rel(norm3(sum[c]), atot[c]));
        let v = m.cell_volume(c);
        let err = (vdiv[c] / 3.0 - v).abs();
        i2_cond.add(rel(err, vmag[c] / 3.0));
        i2_rel.add(rel(err, v));
        let sz = m.cell_size_at(c);
        let diag = norm3(sz);
        for axis in 0..3 {
            let exact = sz[(axis + 1) % 3] * sz[(axis + 2) % 3];
            for hi in [false, true] {
                let s = 6 * c + 2 * axis + usize::from(hi);
                if side_recs[s] == 0 {
                    missing += 1;
                    continue;
                }
                area_side.add(rel(side[s] - exact, exact));
                let mean = [
                    side_wc[s][0] / side[s],
                    side_wc[s][1] / side[s],
                    side_wc[s][2] / side[s],
                ];
                let mut want_c = m.cell_centroid(c);
                want_c[axis] += if hi { 0.5 } else { -0.5 } * sz[axis];
                let dev = rel(norm3(sub3(mean, want_c)), diag);
                if side_jump[s] {
                    jump_sides += 1;
                    cent_jump.add(dev);
                } else {
                    cent_flat.add(dev);
                }
            }
        }
    }
    r.max("i1_closure", i1.max);
    r.max("i2_cond", i2_cond.max);
    r.max("i2_rel", i2_rel.max);
    r.max("i3_side_area", area_side.max);
    r.max("i3_side_cent_flat", cent_flat.max);
    r.max("i3_side_cent_jump", cent_jump.max);
    r.count("i3_jump_sides", jump_sides);
    r.count("i3_missing_sides", missing);

    // ── closed-form area balance: no pair enumeration involved ──
    let a_tot = Kahan::of(recs.iter().map(|f| norm3(f.area_normal)));
    let a_bnd = Kahan::of(
        recs.iter()
            .filter(|f| f.patch.is_some())
            .map(|f| norm3(f.area_normal)),
    );
    let surface = Kahan::of((0..n).filter(|&c| m.is_local_cell(c)).map(|c| {
        let s = m.cell_size_at(c);
        2.0 * (s[0] * s[1] + s[1] * s[2] + s[2] * s[0])
    }));
    r.max("area_balance", rel(2.0 * a_tot - a_bnd - surface, surface));
    // And the same from the oracle's side, which never reads the mesh at all.
    let surf_oracle = Kahan::of(want_leaves.iter().filter(|l| !l.ghost).map(|l| l.surface()));
    r.max(
        "area_balance_oracle",
        rel(surface - surf_oracle, surf_oracle),
    );

    // ── interior volume tiles the domain ──
    let dom: f64 = (0..3)
        .map(|d| spec.bounds_hi[d] - spec.bounds_lo[d])
        .product();
    let got_v = Kahan::of(
        (0..n)
            .filter(|&c| m.is_local_cell(c))
            .map(|c| m.cell_volume(c)),
    );
    r.max("volume_tiling", rel(got_v - dom, dom));

    // ── I4, coarse/fine: antisymmetry, telescoping, sub-face count ──
    //
    // Every jump record counts here, including the ones whose coarse side is a
    // boundary ghost. That is deliberate and it is what makes the comparison
    // against `for_each_coarse_fine_face` below meaningful: that iterator
    // reports a jump wherever the two levels differ, ghost or not, so filtering
    // boundary records out of only one of the two populations would compare two
    // different sets and call the difference a defect. On a mesh whose refined
    // cells all sit in the interior the two filters agree by accident; on
    // `two_level` (a `4×4×1` base grid, so every refined cell abuts the z ghost
    // layer) the 32 fine/ghost-coarse records are exactly the discrepancy.
    // Telescoping and the sub-face count hold on a ghost coarse side too — a
    // ghost base cell has the same extents as an interior one — so including
    // them strengthens those gates rather than weakening them.
    type Key = (usize, usize, bool);
    let mut groups: HashMap<Key, ([f64; 3], [f64; 3], usize, usize)> = HashMap::new();
    let mut from_faces: HashMap<(usize, usize), usize> = HashMap::new();
    let mut n_jump_faces = 0usize;
    for f in &recs {
        if m.cell_level(f.owner) == m.cell_level(f.other) {
            continue;
        }
        n_jump_faces += 1;
        let (coarse, fine) = if m.cell_level(f.owner) < m.cell_level(f.other) {
            (f.owner, f.other)
        } else {
            (f.other, f.owner)
        };
        let hi_coarse = if coarse == f.owner { f.hi } else { !f.hi };
        let e = groups
            .entry((coarse, f.axis, hi_coarse))
            .or_insert(([0.0; 3], [0.0; 3], 0, fine));
        let sgn = if coarse == f.owner { 1.0 } else { -1.0 };
        for d in 0..3 {
            e.0[d] += sgn * f.area_normal[d];
            e.1[d] -= sgn * f.area_normal[d];
        }
        e.2 += 1;
        *from_faces.entry((coarse, fine)).or_insert(0) += 1;
    }
    let mut cf_antisym = 0usize;
    let mut telescope = Acc::default();
    let mut antisym_oracle = Acc::default();
    let mut subf_min = usize::MAX;
    let mut subf_max = 0usize;
    let mut ratio_bad = 0usize;
    let mut ratios: BTreeSet<usize> = BTreeSet::new();
    for (&(coarse, axis, hi), &(cv, fv, nrec, fine)) in &groups {
        if (0..3).any(|d| cv[d] + fv[d] != 0.0) {
            cf_antisym += 1;
        }
        // The *measured* antisymmetry: `cv` is the sum of this side's fine
        // sub-face area-normals, accumulated with the sign that points out of
        // the coarse leaf. The statement a streaming or refluxing consumer needs
        // is that this vector is the exact negation of the inward normal the
        // coarse leaf itself would compute — i.e. it equals `+A·ê_out` with `A`
        // and `ê_out` taken from the coarse leaf's ANALYTIC box, not from the
        // mesh. Sign, axis and magnitude in one residual, against an
        // independent instrument; `cf_antisym` above only re-states that one
        // record serves both sides, which is true by construction.
        if let Some(wl) = want_leaves.get(coarse) {
            let a_exact = wl.size[(axis + 1) % 3] * wl.size[(axis + 2) % 3];
            let mut want = [0.0f64; 3];
            want[axis] = if hi { a_exact } else { -a_exact };
            let d = [cv[0] - want[0], cv[1] - want[1], cv[2] - want[2]];
            antisym_oracle.add(rel(norm3(d), a_exact));
        }
        let sc = m.cell_size_at(coarse);
        let exact = sc[(axis + 1) % 3] * sc[(axis + 2) % 3];
        telescope.add(rel(norm3(cv) - exact, exact));
        let sf = m.cell_size_at(fine);
        let q = (sc[(axis + 1) % 3] / sf[(axis + 1) % 3]).round() as usize;
        ratios.insert(q);
        if nrec != q * q {
            ratio_bad += 1;
        }
        subf_min = subf_min.min(nrec);
        subf_max = subf_max.max(nrec);
    }
    // Within-rank pair antisymmetry, aggregated over every record of an
    // unordered pair: exact negation makes the sum 0.0 bit for bit.
    //
    // Be clear about what this does and does not prove. `ForestMesh` stores ONE
    // record per physical face and a consumer reads it from both sides with
    // opposite signs, so "the other side's view is the negation" is `-x` — true
    // by construction in IEEE, for any value whatsoever. This key is therefore a
    // regression guard on that *contract* (one record per pair, read two-sided),
    // not a measurement of the geometry: it would go red only if the mesh began
    // emitting both orientations with values that are not exact negations. The
    // measured antisymmetry content is in `cf_antisym_oracle` (sign and
    // magnitude of a jump side against the analytic coarse box), `i1_closure`
    // (`Σ ± A n̂ = 0` around each closed leaf, which is where the two signs
    // actually have to cancel against *different* records) and
    // `orientation_bad` (the stored sign points owner→other).
    let mut pair_sum: HashMap<(usize, usize), ([f64; 3], [f64; 3])> = HashMap::new();
    for f in &recs {
        let lo = f.owner.min(f.other);
        let e = pair_sum
            .entry((lo, f.owner.max(f.other)))
            .or_insert(([0.0; 3], [0.0; 3]));
        for d in 0..3 {
            if f.owner == lo {
                e.0[d] += f.area_normal[d];
                e.1[d] -= f.area_normal[d];
            } else {
                e.0[d] -= f.area_normal[d];
                e.1[d] += f.area_normal[d];
            }
        }
    }
    let pair_antisym = pair_sum
        .values()
        .filter(|(a, b)| (0..3).any(|d| a[d] + b[d] != 0.0))
        .count();

    // Both read paths onto the jump interfaces must be the same multiset.
    let mut from_reflux: HashMap<(usize, usize), usize> = HashMap::new();
    let mut reflux_level_bad = 0usize;
    m.for_each_coarse_fine_face(&mut |cf| {
        if m.cell_level(cf.coarse) >= m.cell_level(cf.fine) {
            reflux_level_bad += 1;
        }
        *from_reflux.entry((cf.coarse, cf.fine)).or_insert(0) += 1;
    });
    let mut reflux_missing = 0usize;
    for (k, &c) in &from_faces {
        reflux_missing += c.saturating_sub(from_reflux.get(k).copied().unwrap_or(0));
    }
    let mut reflux_extra = 0usize;
    for (k, &c) in &from_reflux {
        reflux_extra += c.saturating_sub(from_faces.get(k).copied().unwrap_or(0));
    }

    r.count("cf_jump_faces", n_jump_faces);
    r.count("cf_jump_sides", groups.len());
    r.count("cf_subfaces_min", if subf_max == 0 { 0 } else { subf_min });
    r.count("cf_subfaces_max", subf_max);
    r.count("cf_ratio_max", ratios.iter().copied().max().unwrap_or(0));
    r.count("cf_ratio_bad", ratio_bad);
    r.count("cf_antisym", cf_antisym);
    r.max("cf_antisym_oracle", antisym_oracle.max);
    r.max("cf_telescope", telescope.max);
    r.count("pair_antisym", pair_antisym);
    r.count("cf_reflux_faces", from_reflux.values().sum::<usize>());
    r.count("cf_reflux_missing", reflux_missing);
    r.count("cf_reflux_extra", reflux_extra);
    r.count("cf_reflux_level_bad", reflux_level_bad);

    // Did the mesh carry the jump ratios it was built for?
    let want_missing = case
        .want_ratios
        .iter()
        .filter(|w| !ratios.contains(w))
        .count();
    r.count("want_ratio_missing", want_missing);
    r.count(
        "want_levels_bad",
        usize::from(hist.iter().filter(|&&c| c > 0).count() != case.want_levels),
    );

    // ── restriction/prolongation still round-trip ──
    let base: Vec<f64> = (0..m.n_base_cells_total())
        .map(|i| (0.25 * i as f64).sin() + 0.1 * i as f64)
        .collect();
    let mut amr = vec![0.0; n];
    m.prolong_from_base(&base, &mut amr);
    let mut back = vec![0.0; m.n_base_cells_total()];
    m.restrict_to_base(&amr, &mut back);
    let bmax = base.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    let rp = base
        .iter()
        .zip(&back)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    r.max("transfer_rp", rel(rp, bmax));

    r
}

fn main() {
    println!("# bench_forest_multilevel_faces");
    println!("# field_amr::ForestMesh face list vs an independent geometric oracle");
    for case in cases() {
        let r = run(&case);
        println!("{}", r.line(case.name));
    }
    println!("DONE");
}
