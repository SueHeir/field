//! The warm path of [`field_core::CachedGeometry`] must not allocate.
//!
//! This is its own test binary because the proof is a counting
//! `#[global_allocator]`, which is per-process. The claim is strict: across
//! thousands of warm refreshes the process performs **zero** allocations.
//!
//! Why it matters: the whole point of the cache is to be cheap enough to call
//! unconditionally from inside a per-step loop. A helper that allocated — even a
//! 24-byte `Vec` of column pointers — would put a global-allocator round trip
//! back on the hot path and would be unusable from a device-upload path that
//! wants a stable buffer address.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use field_core::{AxisCellSizes, CachedGeometry, FvMesh, UniformMesh, UniformMeshConfig};

// Counted **per thread**, not per process: libtest runs these tests
// concurrently in one process, so a global counter would also see the other
// test threads' allocations and the measurement would be noise. `const`-init
// thread-locals of a `Cell<usize>` have no destructor and no lazy allocation,
// so counting from inside the allocator cannot recurse.
thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn allocs() -> usize {
    ALLOCS.with(|c| c.get())
}

fn reallocs() -> usize {
    REALLOCS.with(|c| c.get())
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let _ = REALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn mesh(n: usize) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx: n,
        ny: n,
        nz: n,
        ng: 1,
        ..Default::default()
    })
}

#[test]
fn the_warm_path_allocates_nothing() {
    let m = mesh(8);
    let mut h = AxisCellSizes::new();
    h.refresh(&m); // cold: this one is allowed to allocate the block
    assert_eq!(h.recomputes(), 1);

    let a0 = allocs();
    let r0 = reallocs();
    let mut checksum = 0.0f64;
    for _ in 0..5000 {
        let s = h.refresh(&m);
        checksum += s.column(0)[0];
    }
    let a1 = allocs();
    let r1 = reallocs();

    assert!(checksum > 0.0, "keep the loop from being optimised away");
    assert_eq!(h.recomputes(), 1, "warm refreshes must not recompute");
    assert_eq!(h.hits(), 5000);
    assert_eq!(a1 - a0, 0, "warm path allocated {} time(s)", a1 - a0);
    assert_eq!(r1 - r0, 0, "warm path reallocated {} time(s)", r1 - r0);
}

#[test]
fn a_reserved_cache_does_not_allocate_even_on_the_first_fill() {
    let m = mesh(6);
    let n = m.n_cells_total();
    let mut cache: CachedGeometry<f64> = CachedGeometry::new(3);
    cache.reserve(n); // pre-pay the one allocation

    let a0 = allocs();
    let r0 = reallocs();
    cache.cells_with(&m, |mesh, mut cols| {
        for axis in 0..3 {
            for (c, slot) in cols.column_mut(axis).iter_mut().enumerate() {
                *slot = mesh.cell_centroid(c)[axis];
            }
        }
    });
    let a1 = allocs();
    let r1 = reallocs();
    assert_eq!(cache.recomputes(), 1);
    assert_eq!(a1 - a0, 0, "reserved cold fill allocated {} time(s)", a1 - a0);
    assert_eq!(r1 - r0, 0, "reserved cold fill reallocated {} time(s)", r1 - r0);
}

#[test]
fn a_shrinking_mesh_reuses_the_allocation() {
    // The cache must keep its buffer when the next mesh is smaller, so an
    // adapt-coarsen-adapt cycle does not allocate on every regrid.
    let big = mesh(8);
    let small = mesh(4);
    let mut h = AxisCellSizes::new();
    h.refresh(&big);

    let a0 = allocs();
    let r0 = reallocs();
    let s = h.refresh(&small);
    assert_eq!(s.n_rows(), small.n_cells_total());
    let a1 = allocs();
    let r1 = reallocs();
    assert_eq!(h.recomputes(), 2);
    assert_eq!(a1 - a0, 0, "refill onto a smaller mesh allocated {} time(s)", a1 - a0);
    assert_eq!(r1 - r0, 0, "refill onto a smaller mesh reallocated {} time(s)", r1 - r0);
}
