//! # `field_geom` — Pure-Rust STL loader, BVH, and watertight SDF evaluator
//!
//! `field_geom` is a zero-dependency, pure-Rust geometry capability crate in
//! FIELD providing:
//!
//! - **Binary & ASCII STL I/O** ([`stl`]): automatic format detection (including
//!   binary STL files whose 80-byte header starts with `"solid "`), strict
//!   validation, and binary/ASCII writers.
//! - **Indexed triangle mesh & watertightness diagnostics** ([`mesh`]): vertex
//!   welding (exact bit-match or spatial tolerance), manifold/orientation/area/
//!   volume checks ([`TopologyReport`]), and precomputed angle-weighted
//!   pseudonormals.
//! - **SAH AABB BVH & exact SDF / closest-point evaluation** ([`bvh`]):
//!   allocation-free iterative stack traversal, Ericson §5.1.5 point-to-triangle
//!   projection, Bærentzen & Aanæs (2005) angle-weighted pseudonormal sign
//!   classification, generalized winding numbers (Van Oosterom & Strackee 1983 /
//!   Jacobson et al. 2013), and batch evaluation APIs.
//! - **Analytic primitives & watertight mesh generators** ([`primitives`]):
//!   [`Box3`], [`Sphere`], [`Cylinder`], and [`ConicalHopper`] implementing the
//!   same [`SignedDistanceField`] trait as [`MeshSdf`].
//!
//! ## Reusable across the stack
//!
//! Because `field_geom` has **zero external dependencies** (no `field_core`,
//! `grass_mpi`, or OpenMPI) and uses plain `[f64; 3]` coordinates with the
//! shared sign convention (`< 0` inside solid, `> 0` outside), it can be
//! consumed directly by:
//!
//! - `field` / `dev_field_efvm` immersed-boundary (`cfd_ibm`) & cut-cell geometry,
//! - `dirt_wall` complex STL wall contact boundaries,
//! - `soil_sph` complex boundary/solid geometry, and
//! - future FEM, LBM, conduction, or material-response solvers.

#![warn(missing_docs)]

pub mod bvh;
pub mod mesh;
pub mod primitives;
pub mod stl;
pub mod vec3;

pub use bvh::{
    closest_point_on_triangle, triangle_solid_angle, ClosestPoint, MeshSdf, MeshSdfError,
    SdfQuery, SignMethod, SignedDistanceField, TriangleFeature, TriangleProjection,
};
pub use mesh::{TopologyReport, TriangleMesh};
pub use primitives::{
    box_mesh, conical_hopper_mesh, cylinder_mesh, icosphere_mesh, Box3, ConicalHopper, Cylinder,
    Sphere,
};
pub use stl::{
    detect_stl_format, read_ascii_stl, read_binary_stl, read_stl_bytes, read_stl_file,
    read_stl_reader, to_ascii_stl, to_binary_stl, write_ascii_stl, write_binary_stl, StlError,
    StlFormat,
};
pub use vec3::{Aabb, Vec3};
