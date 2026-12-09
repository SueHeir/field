//! The behavioural half of the geometry-revision gate, for the **only** FIELD
//! mesh with in-place geometry mutation.
//!
//! `field_core/tests/geometry_revision.rs` enumerates every `&mut self` method
//! on every `FvMesh` implementor in the repository and fails if one is not
//! covered. The three it names — `ForestMesh::refine`, `coarsen` and `rebuild` —
//! live in this crate, which links the p4est C library, so the assertions that
//! each of them actually moves the revision have to live here.
//!
//! One test process, because constructing a forest calls `MPI_Init`, which a
//! process may do only once. The three mutators are therefore exercised in
//! sequence inside one test rather than as three `#[test]`s.

use field_core::{AxisCellSizes, CachedGeometry, FvMesh, GeometryRevision};
use field_p4est::{ForestGrid, ForestLayout, ForestMesh};

fn layout() -> ForestLayout {
    ForestLayout {
        trees_x: 4,
        trees_y: 4,
        trees_z: 1,
        xmin: 0.0,
        xmax: 1.0,
        ymin: 0.0,
        ymax: 1.0,
        zmin: 0.0,
        zmax: 0.25,
        min_level: 0,
    }
}

#[test]
fn every_mutating_path_bumps_the_geometry_revision() {
    let mut grid = ForestGrid::new(layout()).expect("forest creation");
    // One refine before wrapping, so the p4est `mesh` exists (ForestMesh::new's
    // documented precondition).
    grid.refine(1, |cx, cy, _cz, _h| {
        ((cx - 0.5).powi(2) + (cy - 0.5).powi(2)).sqrt() < 0.22
    });
    let mut mesh = ForestMesh::new(grid);

    let r0 = mesh.geometry_revision();
    assert!(r0.is_tracked(), "a forest mesh must track its geometry generation");
    assert_eq!(r0, mesh.geometry_revision(), "reading must not move the revision");

    // ── path 1: rebuild (no regrid at all) ──────────────────────────────────
    // A rebuild that reproduces the same topology is still a new generation:
    // the cell list, face list, axis-neighbour table, ghost block and halo plan
    // are all freshly allocated, so no cached pointer or index may survive it.
    let n_before = mesh.n_cells_total();
    mesh.rebuild();
    let r1 = mesh.geometry_revision();
    assert!(r1 > r0, "rebuild() must bump: {r0:?} -> {r1:?}");
    assert_eq!(mesh.n_cells_total(), n_before, "this rebuild should not regrid");

    // ── path 2: refine ──────────────────────────────────────────────────────
    mesh.refine(2, |cx, cy, _cz, _h| {
        ((cx - 0.5).powi(2) + (cy - 0.5).powi(2)).sqrt() < 0.12
    });
    let r2 = mesh.geometry_revision();
    assert!(r2 > r1, "refine() must bump: {r1:?} -> {r2:?}");
    let n_refined = mesh.n_cells_total();
    assert!(n_refined > n_before, "refine should have added cells ({n_before} -> {n_refined})");

    // ── path 3: coarsen ─────────────────────────────────────────────────────
    mesh.coarsen(0, |_cx, _cy, _cz, _h| true);
    let r3 = mesh.geometry_revision();
    assert!(r3 > r2, "coarsen() must bump: {r2:?} -> {r3:?}");

    // Monotonic across the whole sequence, and every token distinct.
    let revs = [r0, r1, r2, r3];
    for w in revs.windows(2) {
        assert!(w[1] > w[0], "revisions must increase monotonically: {revs:?}");
    }
}

#[test]
fn a_cache_across_a_refine_is_invalidated_and_recomputed() {
    let mut grid = ForestGrid::new(layout()).expect("forest creation");
    grid.refine(1, |cx, cy, _cz, _h| {
        ((cx - 0.5).powi(2) + (cy - 0.5).powi(2)).sqrt() < 0.22
    });
    let mut mesh = ForestMesh::new(grid);

    let mut h = AxisCellSizes::new();
    let before: Vec<f64> = h.refresh(&mesh).as_flat().to_vec();
    assert_eq!(h.recomputes(), 1);
    // Warm: no face sweep.
    let _ = h.refresh(&mesh);
    assert_eq!(h.recomputes(), 1);
    assert_eq!(h.hits(), 1);
    assert!(h.try_sizes(&mesh).is_some());

    // The finest cell size present now, as an independent check that the
    // recomputed array really is different geometry rather than the old one.
    let min_before = before
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);

    mesh.refine(2, |cx, cy, _cz, _h| {
        ((cx - 0.5).powi(2) + (cy - 0.5).powi(2)).sqrt() < 0.12
    });

    assert!(h.try_sizes(&mesh).is_none(), "the pre-refine array must not be readable");
    let after: Vec<f64> = h.refresh(&mesh).as_flat().to_vec();
    assert_eq!(h.recomputes(), 2, "the refine must have forced a face sweep");
    assert_ne!(after.len(), before.len(), "the cell count should have changed");

    let min_after = after
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_after < min_before * 0.75,
        "refining to level 2 should roughly halve the finest h: {min_before} -> {min_after}"
    );

    // h_i = V/S_i on an axis-aligned octree cell is the cell's own extent: an
    // exact identity, checked against `cell_size_at`, which reads the leaf
    // geometry directly and never touches the face list.
    let sizes = h.refresh(&mesh);
    let mut worst = 0.0f64;
    for c in 0..mesh.n_local_cells() {
        let want = mesh.cell_size_at(c);
        for (axis, w) in want.iter().enumerate() {
            let got = sizes.column(axis)[c];
            worst = worst.max(((got - w) / w).abs());
        }
    }
    assert!(worst < 1e-14, "worst relative h_i error {worst:e} on the forest exceeds round-off");
}

#[test]
fn a_cache_keyed_on_one_forest_is_not_valid_for_another() {
    // Two forests built from the same layout and the same refinement criterion
    // are numerically the same mesh and must still not share a cache.
    let make = || {
        let mut grid = ForestGrid::new(layout()).expect("forest creation");
        grid.refine(1, |cx, cy, _cz, _h| {
            ((cx - 0.5).powi(2) + (cy - 0.5).powi(2)).sqrt() < 0.22
        });
        ForestMesh::new(grid)
    };
    let a = make();
    let b = make();
    assert_eq!(a.n_cells_total(), b.n_cells_total());
    assert_ne!(a.geometry_revision(), b.geometry_revision());
    assert_ne!(a.geometry_revision(), GeometryRevision::UNTRACKED);

    let mut cache: CachedGeometry<f64> = CachedGeometry::new(1);
    cache.cells_with(&a, |m, mut cols| {
        for (c, slot) in cols.column_mut(0).iter_mut().enumerate() {
            *slot = m.cell_volume(c);
        }
    });
    assert!(cache.is_valid_for(&a));
    assert!(!cache.is_valid_for(&b), "an identically built forest must still invalidate");
    assert!(cache.try_columns(&b).is_none());
}
