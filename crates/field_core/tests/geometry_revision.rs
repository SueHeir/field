//! Gate for [`field_core::geometry`]: the geometry-revision contract and the
//! derived-array cache keyed on it.
//!
//! The deliverable here is correctness, not speed. Four claims are checked:
//!
//! 1. **Every mutating path bumps.** `mutating_paths_are_all_covered` enumerates,
//!    by scanning this repository's own sources, every `&mut self` method on
//!    every type that implements `FvMesh`, and fails if one appears that this
//!    suite does not cover. The behavioural half of that claim — mutate it,
//!    assert the bump — is here for the meshes that build without p4est and in
//!    `field_p4est/tests/geometry_revision.rs` for the forest mesh, which is the
//!    only FIELD mesh with in-place geometry mutation at all.
//! 2. **A stale cache is never read.** `try_columns` refuses, and
//!    `columns_with` recomputes rather than hand back the old block.
//! 3. **An identical rebuild still invalidates.** Numerically equal geometry is
//!    not the same geometry generation.
//! 4. **The derived values are right**, against `StructuredMesh::spacing` as an
//!    independent reference on a stretched grid.
//!
//! The no-allocation claim for the warm path is a separate binary
//! (`geometry_cache_alloc.rs`) because it needs its own `#[global_allocator]`.

use std::collections::BTreeSet;

use field_core::{
    AxisCellSizes, CachedGeometry, Face, FvMesh, GeometryRevision, GeometryRevisionCounter,
    HaloPlan, StructuredMesh, UniformMesh, UniformMeshConfig, Vec3,
};

fn cfg(n: usize, ng: usize) -> UniformMeshConfig {
    let mut c = UniformMeshConfig::default();
    c.nx = n;
    c.ny = n;
    c.nz = n;
    c.ng = ng;
    c.bounds_lo = [0.0, 0.0, 0.0];
    c.bounds_hi = [1.0, 1.0, 1.0];
    c
}

// ───────────────────────── the revision itself ─────────────────────────

#[test]
fn the_dispenser_is_monotonic_and_never_repeats() {
    let mut seen = BTreeSet::new();
    let mut last = GeometryRevision::next();
    seen.insert(last.raw());
    for _ in 0..1000 {
        let r = GeometryRevision::next();
        assert!(r > last, "revision {r:?} did not increase past {last:?}");
        assert!(seen.insert(r.raw()), "revision {r:?} handed out twice");
        last = r;
    }
    assert!(last.is_tracked());
    assert!(!GeometryRevision::UNTRACKED.is_tracked());
}

#[test]
fn a_counter_reads_back_stably_and_moves_only_on_bump() {
    let mut ctr = GeometryRevisionCounter::new();
    let a = ctr.get();
    assert_eq!(a, ctr.get(), "reading the revision must not change it");
    ctr.bump();
    let b = ctr.get();
    assert!(b > a, "bump must advance: {a:?} -> {b:?}");
    assert_eq!(b, ctr.get());
}

#[test]
fn a_clone_shares_the_generation_and_diverges_on_mutation() {
    // A clone's geometry *is* the original's geometry, so a cache valid for one
    // is valid for the other; mutating either takes a fresh token for that one.
    let mut a = GeometryRevisionCounter::new();
    let b = a.clone();
    assert_eq!(a.get(), b.get());
    a.bump();
    assert_ne!(a.get(), b.get());
}

// ──────────────────── construction is a new generation ────────────────────

#[test]
fn two_identically_configured_meshes_have_different_revisions() {
    let c = cfg(4, 1);
    let m1 = UniformMesh::from_config(&c);
    let m2 = UniformMesh::from_config(&c);
    // Same geometry, numerically. Deliberately *not* the same revision: a
    // cached pointer into m1's derived arrays is not valid for m2.
    assert_eq!(m1.n_cells_total(), m2.n_cells_total());
    for cc in 0..m1.n_cells_total() {
        assert_eq!(m1.cell_volume(cc), m2.cell_volume(cc));
    }
    assert_ne!(m1.geometry_revision(), m2.geometry_revision());
}

#[test]
fn a_mesh_rebuilt_identically_invalidates_rather_than_matching() {
    let c = cfg(4, 1);
    let mut mesh = UniformMesh::from_config(&c);
    let mut h = AxisCellSizes::new();
    let first: Vec<f64> = h.refresh(&mesh).as_flat().to_vec();
    assert_eq!(h.recomputes(), 1);

    // Exactly what `plugin::decompose_mesh` does to the mesh resource: assign a
    // freshly built mesh over it. Here the new mesh is bit-for-bit identical.
    mesh = UniformMesh::from_config(&c);

    assert!(h.try_sizes(&mesh).is_none(), "an identical rebuild must still invalidate");
    let second: Vec<f64> = h.refresh(&mesh).as_flat().to_vec();
    assert_eq!(h.recomputes(), 2, "the rebuild must have forced a recompute");
    assert_eq!(first, second, "and the recomputed values must be the same numbers");
}

#[test]
fn changing_the_ghost_band_invalidates() {
    // The ghost band is part of the geometry a derived array depends on: it
    // changes n_cells_total and therefore every column's length.
    let m1 = UniformMesh::from_config(&cfg(4, 1));
    let m2 = UniformMesh::from_config(&cfg(4, 2));
    assert_ne!(m1.n_cells_total(), m2.n_cells_total());
    assert_ne!(m1.geometry_revision(), m2.geometry_revision());

    let mut h = AxisCellSizes::new();
    let n1 = h.refresh(&m1).n_rows();
    assert!(h.try_sizes(&m2).is_none());
    let n2 = h.refresh(&m2).n_rows();
    assert_ne!(n1, n2);
    assert_eq!(h.recomputes(), 2);
}

#[test]
fn a_decomposed_partition_is_a_new_generation() {
    // The other replacement path: same config, different rank extent.
    let c = cfg(4, 1);
    let serial = UniformMesh::from_config(&c);
    let part = UniformMesh::from_config_decomposed(&c, [2, 1, 1], [0, 0, 0]);
    assert_ne!(serial.geometry_revision(), part.geometry_revision());
    let mut h = AxisCellSizes::new();
    h.refresh(&serial);
    assert!(h.try_sizes(&part).is_none());
}

// ───────────────────────── staleness is not readable ─────────────────────────

#[test]
fn a_stale_cache_is_never_read() {
    let m1 = UniformMesh::from_config(&cfg(4, 1));
    let mut cache: CachedGeometry<f64> = CachedGeometry::new(1);

    let filled: Vec<f64> = cache
        .cells_with(&m1, |m, mut cols| {
            let col = cols.column_mut(0);
            for c in 0..col.len() {
                col[c] = m.cell_volume(c);
            }
        })
        .column(0)
        .to_vec();
    assert!(cache.is_valid_for(&m1));
    assert_eq!(cache.try_columns(&m1).unwrap().column(0), &filled[..]);

    // A different mesh of the *same shape*: the only thing that can tell them
    // apart is the revision.
    let mut c2 = cfg(4, 1);
    c2.bounds_hi = [2.0, 1.0, 1.0];
    let m2 = UniformMesh::from_config(&c2);
    assert_eq!(m1.n_cells_total(), m2.n_cells_total());

    assert!(!cache.is_valid_for(&m2));
    assert!(cache.try_columns(&m2).is_none(), "the stale block must not be readable");

    // And the refresh path recomputes rather than returning it.
    let refreshed: Vec<f64> = cache
        .cells_with(&m2, |m, mut cols| {
            let col = cols.column_mut(0);
            for c in 0..col.len() {
                col[c] = m.cell_volume(c);
            }
        })
        .column(0)
        .to_vec();
    assert_eq!(cache.recomputes(), 2);
    let direct: Vec<f64> = (0..m2.n_cells_total()).map(|c| m2.cell_volume(c)).collect();
    assert_eq!(refreshed, direct);
    assert_ne!(refreshed, filled, "the test is vacuous unless the two meshes differ");
}

#[test]
fn explicit_invalidation_forces_a_recompute_without_losing_the_allocation() {
    let m = UniformMesh::from_config(&cfg(4, 1));
    let mut h = AxisCellSizes::new();
    h.refresh(&m);
    assert_eq!(h.recomputes(), 1);
    h.refresh(&m);
    assert_eq!(h.recomputes(), 1);
    assert_eq!(h.hits(), 1);

    let mut cache: CachedGeometry<f64> = CachedGeometry::new(2);
    cache.cells_with(&m, |_, _| {});
    assert!(cache.is_valid_for(&m));
    cache.invalidate();
    assert!(!cache.is_valid_for(&m));
    assert!(cache.try_columns(&m).is_none());
    cache.cells_with(&m, |_, _| {});
    assert_eq!(cache.recomputes(), 2);
}

#[test]
fn a_panic_inside_the_fill_leaves_the_cache_invalid() {
    // Otherwise a half-filled block would be published under a valid revision
    // and read as if it were complete.
    let m = UniformMesh::from_config(&cfg(4, 1));
    let mut cache: CachedGeometry<f64> = CachedGeometry::new(1);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cache.cells_with(&m, |_, mut cols| {
            cols.column_mut(0)[0] = 1.0;
            panic!("fill failed halfway");
        });
    }));
    assert!(r.is_err());
    assert!(!cache.is_valid_for(&m), "a panicking fill must not publish its revision");
    assert!(cache.try_columns(&m).is_none());
}

// ───────────────────── an untracked mesh is never cached ─────────────────────

/// A mesh that declines to track generations. The contract says it must stay
/// *correct* — never cached — rather than silently cacheable.
struct UntrackedMesh {
    n: usize,
    halo: HaloPlan,
}

impl FvMesh for UntrackedMesh {
    fn n_local_cells(&self) -> usize {
        self.n
    }
    fn n_cells_total(&self) -> usize {
        self.n
    }
    fn is_local_cell(&self, _c: usize) -> bool {
        true
    }
    fn cell_volume(&self, _c: usize) -> f64 {
        1.0
    }
    fn cell_centroid(&self, c: usize) -> Vec3 {
        [c as f64, 0.0, 0.0]
    }
    fn for_each_face(&self, _f: &mut dyn FnMut(&Face)) {}
    fn halo_plan(&self) -> &HaloPlan {
        &self.halo
    }
    fn geometry_revision(&self) -> GeometryRevision {
        GeometryRevision::UNTRACKED
    }
}

#[test]
fn an_untracked_mesh_recomputes_every_time_and_is_never_readable_stale() {
    let m = UntrackedMesh { n: 8, halo: HaloPlan::empty() };
    let mut cache: CachedGeometry<f64> = CachedGeometry::new(1);
    for expect in 1..=4u64 {
        cache.cells_with(&m, |_, mut cols| cols.column_mut(0)[0] = 1.0);
        assert_eq!(cache.recomputes(), expect, "untracked must never hit the warm path");
        assert_eq!(cache.hits(), 0);
        assert!(cache.try_columns(&m).is_none());
        assert!(!cache.is_valid_for(&m));
    }
}

// ───────────────────── the derived values are correct ─────────────────────

#[test]
fn axis_cell_sizes_reproduce_structured_spacing_on_a_stretched_grid() {
    // Independent reference: `StructuredMesh::spacing`, which reads the edge
    // arrays directly and knows nothing about the face loop `AxisCellSizes` uses.
    let mut c = cfg(6, 1);
    c = c.geometric_y_edges(1.3).geometric_z_edges(0.8);
    let mesh = UniformMesh::from_config(&c);
    let mut h = AxisCellSizes::new();
    let sizes = h.refresh(&mesh);
    let [ni, nj, nk] = mesh.dims();

    let mut worst = 0.0f64;
    for i in 0..ni {
        for j in 0..nj {
            for k in 0..nk {
                let cell = mesh.idx(i, j, k);
                let want = [mesh.spacing(0, i), mesh.spacing(1, j), mesh.spacing(2, k)];
                for axis in 0..3 {
                    let got = sizes.column(axis)[cell];
                    let rel = ((got - want[axis]) / want[axis]).abs();
                    worst = worst.max(rel);
                }
            }
        }
    }
    // h_i = V/S_i is an exact algebraic identity on an axis-aligned cell; the
    // only error is the f64 round-off of one multiply and one divide.
    assert!(worst < 1e-14, "worst relative h_i error {worst:e} exceeds round-off");

    // And the stretching is real, so the check is not vacuous.
    let spread = (1..nj)
        .map(|j| (mesh.spacing(1, j) / mesh.spacing(1, 0)).abs())
        .fold(1.0f64, f64::max);
    assert!(spread > 1.5, "y stretching ratio {spread} too weak to test anything");
}

#[test]
fn the_columns_are_soa_and_flat_in_column_major_order() {
    // The GPU-shape claim: one contiguous buffer, columns back to back, so a
    // device path uploads `as_flat()` once per revision.
    let mesh = UniformMesh::from_config(&cfg(3, 1));
    let mut h = AxisCellSizes::new();
    let sizes = h.refresh(&mesh);
    let n = sizes.n_rows();
    assert_eq!(sizes.n_cols(), 3);
    assert_eq!(sizes.as_flat().len(), 3 * n);
    for axis in 0..3 {
        assert_eq!(sizes.column(axis), &sizes.as_flat()[axis * n..(axis + 1) * n]);
    }
}

#[test]
fn the_flat_block_is_trimmed_after_a_refill_onto_a_smaller_mesh() {
    // The backing store is never shrunk, so a naive warm path would return the
    // whole `Vec` and hand a device upload trailing values from the previous,
    // larger generation. Checked on the *warm* path specifically, which is the
    // one that could get it wrong.
    let big = UniformMesh::from_config(&cfg(6, 1));
    let small = UniformMesh::from_config(&cfg(3, 1));
    let mut h = AxisCellSizes::new();
    h.refresh(&big);
    let n_small = small.n_cells_total();
    assert!(n_small < big.n_cells_total());

    let cold_len = h.refresh(&small).as_flat().len();
    assert_eq!(cold_len, 3 * n_small);
    {
        let warm = h.refresh(&small);
        assert_eq!(warm.as_flat().len(), 3 * n_small, "warm path returned an untrimmed block");
        for axis in 0..3 {
            assert_eq!(warm.column(axis), &warm.as_flat()[axis * n_small..(axis + 1) * n_small]);
        }
    }
    assert_eq!(h.hits(), 1, "the second refresh must be the warm path");
    assert_eq!(h.try_sizes(&small).unwrap().as_flat().len(), 3 * n_small);
}

#[test]
fn a_cell_with_no_face_on_an_axis_reports_an_infinite_size() {
    // The neutral element for a `max` over 1/h, not a zero that would read as
    // an infinite wave speed. `UntrackedMesh` emits no faces at all.
    let m = UntrackedMesh { n: 4, halo: HaloPlan::empty() };
    let mut h = AxisCellSizes::new();
    let sizes = h.refresh(&m);
    for axis in 0..3 {
        for &v in sizes.column(axis) {
            assert!(v.is_infinite() && v > 0.0, "expected +inf, got {v}");
        }
    }
}

// ──────────────── no mutating path is missed (source enumeration) ────────────

/// Every `&mut self` method on an `FvMesh` implementor in this repository, and
/// how its bump is covered. A method that appears in the sources and not here
/// fails the test below — which is the mechanism that makes "none is missed" a
/// claim rather than a hope.
///
/// `(file, method)`:
const COVERED_MUTATORS: &[(&str, &str)] = &[
    // field_p4est::ForestMesh — the only in-place geometry mutation in FIELD.
    // All three funnel through `rebuild`, which is the bump site; the
    // behavioural assertions are in `field_p4est/tests/geometry_revision.rs`
    // (that crate links the p4est C library, so it cannot be asserted here).
    ("crates/field_p4est/src/mesh.rs", "refine"),
    ("crates/field_p4est/src/mesh.rs", "coarsen"),
    ("crates/field_p4est/src/mesh.rs", "rebuild"),
];

#[test]
fn mutating_paths_are_all_covered() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("crates/field_core -> repo root")
        .to_path_buf();
    if !root.join("crates").is_dir() {
        // Packaged crate, not a checkout: nothing to scan.
        eprintln!("skipping source scan: {} has no crates/", root.display());
        return;
    }

    let mut found: BTreeSet<(String, String)> = BTreeSet::new();
    let mut missing_override: Vec<String> = Vec::new();
    let mut mesh_files = 0usize;
    for entry in walk(&root.join("crates")) {
        let text = match std::fs::read_to_string(&entry) {
            Ok(t) => t,
            Err(_) => continue,
        };
        // Only files that actually define an `FvMesh` implementation can hold a
        // mesh mutator. (`impl FvMesh for` and the fully-qualified spelling a
        // downstream crate uses.)
        if !(text.contains("impl FvMesh for") || text.contains("impl field_core::FvMesh for")) {
            continue;
        }
        mesh_files += 1;
        let rel = entry
            .strip_prefix(&root)
            .unwrap_or(&entry)
            .to_string_lossy()
            .replace('\\', "/");
        if !text.contains("fn geometry_revision") {
            missing_override.push(rel.clone());
        }
        for line in text.lines() {
            let t = line.trim_start();
            if !t.starts_with("fn ") && !t.starts_with("pub fn ") {
                continue;
            }
            if !t.contains("&mut self") {
                continue;
            }
            let after = t.split_once("fn ").map(|(_, a)| a).unwrap_or("");
            let name: String = after
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if name.is_empty() {
                continue;
            }
            found.insert((rel.clone(), name));
        }
    }

    assert!(
        mesh_files >= 4,
        "expected at least the four FvMesh implementations in this repo, scanned {mesh_files} \
         files — the scan is broken, not the code"
    );

    // `FvMesh::geometry_revision` has a conservative default (UNTRACKED, i.e.
    // never cached) so that implementors outside this repository are not broken
    // by it. FIELD's own meshes must not take that default: an uncached FIELD
    // mesh is a silent performance regression nobody would notice. Every file
    // that implements `FvMesh` here must therefore also implement the method.
    assert!(
        missing_override.is_empty(),
        "FvMesh implementation(s) in this repository that do not override \
         geometry_revision(): {missing_override:?}\n\
         They would silently fall back to UNTRACKED and never be cached. Store a \
         GeometryRevisionCounter and return its get()."
    );

    let covered: BTreeSet<(String, String)> = COVERED_MUTATORS
        .iter()
        .map(|(f, m)| ((*f).to_string(), (*m).to_string()))
        .collect();

    let missing: Vec<_> = found.difference(&covered).collect();
    assert!(
        missing.is_empty(),
        "new `&mut self` method(s) on an FvMesh implementor that this suite does not cover: \
         {missing:?}\n\
         Every one of them must bump the mesh's GeometryRevisionCounter (directly or via a \
         method that does), and must be added to COVERED_MUTATORS with a test that mutates it \
         and asserts the bump."
    );
    let stale: Vec<_> = covered.difference(&found).collect();
    assert!(
        stale.is_empty(),
        "COVERED_MUTATORS names method(s) that no longer exist: {stale:?} — \
         remove them so the list stays a real inventory"
    );
}

fn walk(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let rd = match std::fs::read_dir(&d) {
            Ok(r) => r,
            Err(_) => continue,
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n == "target") {
                    continue;
                }
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    out
}
