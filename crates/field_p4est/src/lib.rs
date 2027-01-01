//! # `field_p4est` — p4est-backed AMR for the FIELD substrate
//!
//! Wraps the [p4est](https://www.p4est.org/) forest-of-octrees C library (via a
//! small C shim, FFI in `src/forest.rs`) and exposes [`ForestMesh`], which implements
//! `field_core`'s `FvMesh + AdaptiveMesh`. Unlike the pure-Rust `field_amr`
//! demonstration mesh, this is real, dynamically-refinable, 2:1-balanced
//! arbitrary-depth AMR — the same machinery toy-cfd's `cfd_p4est_solver` uses.
//!
//! ```rust,ignore
//! use field_p4est::{ForestGrid, ForestLayout, ForestMesh};
//!
//! let mut grid = ForestGrid::new(ForestLayout { /* brick + box + min_level */ })?;
//! grid.refine(max_level, |cx, cy, cz, h| near_body(cx, cy, cz)); // build mesh
//! let mesh = ForestMesh::new(grid); // implements FvMesh + AdaptiveMesh
//! ```
//!
//! Build: links p4est + `sc` from an install discovered by `build.rs`, which
//! tries, in order, `P4EST_PREFIX`, `pkg-config p4est`, the standard prefixes
//! (`/usr/local`, `/usr`, `$HOME/.local`, `/opt/homebrew`, `/opt/local`),
//! `brew --prefix`, and finally a `toy-cfd` sibling checkout. `apt install
//! libp4est-dev` or `brew install p4est` therefore needs no environment
//! variable; see `build.rs` for the full rules. Multi-rank forests expose
//! p4est's ghost layer as FIELD ghost cells and a `HaloPlan`.
//!
//! ## Spatial queries: go through the brick map
//!
//! Every physical-point query here — [`ForestGrid::owner_rank_at`],
//! [`ForestGrid::find_leaf_at`], [`ForestGrid::tree_at_point`] — reduces the
//! point once, in the C shim, to a brick cell and a tree-local integer
//! coordinate, and then indexes [`BrickTreeMap`], built at construction from
//! p4est's own vertex query. Read [`BrickTreeMap`] before deriving a root-tree
//! index any other way: `p8est_connectivity_new_brick`'s numbering is
//! bit-interleaved over a power-of-two padded box, and the lexicographic guess
//! `cx + Tx*(cy + Ty*cz)` has already shipped here as a cross-rank routing
//! defect once.

#![warn(missing_docs)]

mod brick;
mod forest;
mod mesh;
mod partition;

pub use brick::BrickTreeMap;
pub use forest::{
    finalize, init, Error, Face, FinerSet, ForestGrid, ForestLayout, LeafInfo, NeighborSet,
};
pub use mesh::{locate_in, transfer_recursive, ForestMesh, IndexedGeometry, TransferGeometry};
pub use partition::ForestPartitionDirectory;
