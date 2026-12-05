//! # `field_core` — the FIELD substrate
//!
//! FIELD is to mesh/Eulerian methods what SOIL is to particle/Lagrangian methods:
//! a **physics-agnostic substrate** riding the GRASS framework. SOIL owns atoms,
//! domain decomposition, neighbor lists, and halo comm, and knows nothing about
//! contact forces; FIELD owns meshes, per-cell fields, and halo comm, and knows
//! nothing about fluxes, equations of state, or boundary conditions.
//!
//! ```text
//! GRASS    framework: App + Plugin + Scheduler, IO, MPI coupling
//!   └─ FIELD   substrate: Mesh, FieldData, halo exchange      (this crate)
//!        └─ test-cfd   physics: fluxes, EOS, BCs, integrators
//! ```
//!
//! ## What FIELD is *not* a copy of
//!
//! FIELD was designed from the contracts, not transcribed from toy-cfd:
//!
//! - **The mesh is abstracted, not hardcoded.** [`FvMesh`] is a trait (the
//!   cell-centered finite-volume view), with [`StructuredMesh`] / [`AdaptiveMesh`]
//!   extensions, so structured grids, octree-AMR forests, and unstructured meshes
//!   all satisfy the same physics. toy-cfd hardcoded one `UniformGrid`. (Non-FV
//!   discretizations — FEM/DG — are out of scope; they would be a sibling trait on
//!   the same substrate, not a change to `FvMesh`.)
//! - **No physics leaks into the substrate.** toy-cfd's grid `use`d `ConsVar` and
//!   its ghost exchange hardcoded five `f64`s per cell. Here [`halo`] moves
//!   whatever [`FieldData`] the registry holds — the state vector is just another
//!   registered field.
//! - **The field contract is smaller than `AtomData`.** Cells never migrate or
//!   reorder, so FIELD's [`FieldData`] drops `pack`/`unpack`/`truncate`/
//!   `swap_remove`/`apply_permutation` and keeps only resize + forward/reverse/zero.
//!
//! ## Layers in this crate
//!
//! | Module | Role | FV-specific? |
//! |--------|------|--------------|
//! | [`mesh`] | the [`FvMesh`] trait family — the finite-volume topology + geometry | **yes** |
//! | [`field_data`] | [`FieldData`] + [`FieldRegistry`] — per-cell extension state | no (method-agnostic) |
//! | [`component`] | [`Component`] — f64-serializable column element types | no (method-agnostic) |
//! | [`geometry`] | [`GeometryRevision`] + [`CachedGeometry`] — geometry-derived arrays that invalidate | no (method-agnostic) |
//! | [`halo`] | static halo plan + generic forward/reverse exchange | no (method-agnostic) |
//! | [`uniform`] | [`UniformMesh`] — the structured Cartesian implementation | yes |
//! | [`schedule`] | [`MeshScheduleSet`] — explicit-step phase ordering | no |
//! | [`plugin`] | GRASS plugins that install the mesh and registry | — |
//! | [`invariance`] | gather-to-root + bitwise digest: is the answer partition-independent? | no |
//! | [`operators`] | [`face_divergence`] + [`two_point_laplacian`] — the mesh contraction a FV residual is assembled from, with the flux supplied by the caller | **yes** |
//! | [`operator`] | [`Vector`] + [`LinearOperator`] — the matrix-free algebra a Krylov solve iterates on | no (method-agnostic) |
//! | [`hierarchy`] | [`MeshHierarchy`] — the coarsen/refine ladder and its transfer pair | yes |
//! | [`verify`] | verification harness: halo oracle + poison prefill + ghost classification, interior-only volume reductions + the closed-form multilinear field, and [`non_orthogonality`], the two-point-stencil quality diagnostic | no |
//!
//! The "method-agnostic" rows are the substrate a future non-FV topology (FEM/DG)
//! would reuse unchanged; only [`mesh`], [`uniform`] and [`operators`] assume
//! finite volume. Note that [`operator`] and [`operators`] are deliberately
//! different things: the singular is the *abstract* vector/operator algebra a
//! solver iterates on, the plural is the *concrete* per-face mesh contraction a
//! residual is built from.

#![warn(missing_docs)]

pub mod component;
pub mod field_data;
pub mod geometry;
pub mod halo;
pub mod hierarchy;
pub mod invariance;
pub mod mesh;
pub mod operator;
pub mod operators;
pub mod partition;
pub mod plugin;
pub mod schedule;
pub mod uniform;
pub mod verify;

pub use component::Component;
pub use field_data::{FieldData, FieldRegistry, FieldRegistryError};
/// `#[derive(FieldData)]` — generates the trait impl from `#[forward]` /
/// `#[reverse]` / `#[zero]`-tagged `Vec<C: Component>` columns. (Same name as the
/// [`FieldData`] trait, different namespace — like `serde::Serialize`.)
pub use field_mesh_derive::FieldData;
pub use geometry::{
    AxisCellSizes, CachedGeometry, GeometryColumns, GeometryColumnsMut, GeometryRevision,
    GeometryRevisionCounter,
};
pub use halo::{
    halo_exchange_forward, halo_exchange_forward_all, halo_exchange_reverse_all, HaloLink,
    HaloLocalCopy, HaloPeriodicity, HaloPlan, HaloPlanError, HaloTopology,
};
pub use hierarchy::MeshHierarchy;
pub use invariance::{
    digest_f64, gather_cells_to_root, global_index, partition_digest, GlobalFieldSummary,
};
pub use mesh::{
    AdaptiveMesh, BoundarySide, CartesianMesh, CoarseFineFace, Face, FvMesh, PatchId,
    StructuredMesh, Vec3,
};
pub use operator::{CellVector, LinearOperator, Vector};
pub use operators::{face_divergence, face_divergence_pair, two_point_laplacian};
pub use partition::{Bounds3, PartitionDirectory, PartitionExtent};
pub use plugin::{
    resize_fields, CommPlugin, FieldDefaultPlugins, FieldRegistryPlugin, UniformMeshPlugin,
};
pub use schedule::MeshScheduleSet;
pub use uniform::{
    extent_offset, DecompositionError, EdgeArrayError, FaceSnap, UniformMesh, UniformMeshConfig,
};
pub use verify::{
    analytic_multilinear, analytic_multilinear_box_integral, analytic_scalar, analytic_vec3,
    ghost_centroid_deviation, interior_max_abs, interior_spacing_deviation, non_orthogonality,
    prefill_interior_and_poison, tally_ghosts, volume_dot, volume_integral, CellOracle, GhostClass,
    GhostComparison, GhostTally, GhostTallyCounts, HaloGeometry, POISON,
};

/// Commonly used FIELD imports.
pub mod prelude {
    pub use crate::{
        register_field_data, try_register_field_data, AxisCellSizes, BoundarySide, Bounds3,
        CachedGeometry, CommPlugin, Component, DecompositionError, EdgeArrayError, Face, FaceSnap,
        FieldData, FieldDefaultPlugins, FieldRegistry, FieldRegistryError, FieldRegistryPlugin,
        FvMesh, GeometryRevision, GeometryRevisionCounter, HaloPeriodicity, HaloPlanError,
        HaloTopology,
        MeshScheduleSet, PartitionDirectory, PartitionExtent, StructuredMesh, UniformMesh,
        UniformMeshConfig, UniformMeshPlugin, Vec3,
    };
}
