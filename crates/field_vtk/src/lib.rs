//! # `field_vtk` — Pure-Rust Zero-Dependency VTK XML & OpenFOAM-Style Diagnostics
//!
//! `field_vtk` provides ParaView-native binary XML VTK output, a pure-Rust
//! round-trip XML/binary reader, and OpenFOAM-style probe & function-object
//! diagnostics with **zero runtime dependencies** (`std` only).
//!
//! Because it has no dependency on `field_core`, `soil_core`, or any C library,
//! it is directly reusable across both Eulerian mesh solvers (`field`,
//! `dev_field_efvm`, `dev_field_fem`, `dev_field_lbm`) and Lagrangian particle
//! solvers (`dirt`, `dev_soil_sph`, `dev_soil_peri`).
//!
//! ## Capabilities
//!
//! | Module | Purpose |
//! |--------|---------|
//! | [`array`](mod@array) | Typed [`DataArray`] (`Float64`, `Float32`, `Int32`, `Int64`, `UInt8`, `UInt32`, `UInt64`), raw appended binary and inline Base64 encoding |
//! | [`vti`] | `.vti` structured Cartesian grids (`ImageData`) and `.pvti` parallel master files |
//! | [`vtp`] | `.vtp` particle clouds and bond/contact polylines (`PolyData`) and `.pvtp` parallel master files |
//! | [`pvd`] | `.pvd` ParaView time-series collection manifests |
//! | [`mpi_layout`] | Rank-aware [`ParallelWriter`] for serial and MPI multi-rank time series |
//! | [`reader`] | Pure-Rust round-trip XML/binary parser for `.vti`, `.vtp`, `.pvti`, `.pvtp`, and `.pvd` |
//! | [`probe`] | OpenFOAM-style point probes ([`PointProbeSet`]) and line probes ([`LineProbe`]) on structured grids and particle clouds |
//! | [`function_objects`] | [`FieldMinMax`], [`VolumeIntegral`], [`SurfaceForce`], [`ForceCoeffs`], [`ResidualTracker`], and [`TimeSeriesLogger`] |

#![warn(missing_docs)]

pub mod array;
pub mod error;
pub mod function_objects;
pub mod mpi_layout;
pub mod probe;
pub mod pvd;
pub mod reader;
pub mod vti;
pub mod vtp;

pub use array::{ArrayDescriptor, BinaryEncoding, DataArray, DataType, DataValues};
pub use error::{Result, VtkError};
pub use function_objects::{
    FieldMinMax, ForceCoeffs, ForceCoeffsConfig, ResidualNorms, ResidualTracker, SurfaceForce,
    TimeSeriesLogger, VolumeIntegral,
};
pub use mpi_layout::ParallelWriter;
pub use probe::{
    InterpolationMode, LineProbe, LineSample, ParticleCloudView, PointProbeSet, PointProbeSpec,
    StructuredGridView,
};
pub use pvd::{PvdCollection, PvdEntry};
pub use reader::{
    read_pvd_file, read_pvd_str, read_pvti_file, read_pvti_str, read_pvtp_file, read_pvtp_str,
    read_vti_bytes, read_vti_file, read_vtp_bytes, read_vtp_file,
};
pub use vti::{vtk_index, Extent3D, PvtiFile, PvtiPiece, VtiGrid};
pub use vtp::{PvtpFile, VtpCloud};

/// Commonly used `field_vtk` imports.
pub mod prelude {
    pub use crate::{
        BinaryEncoding, DataArray, Extent3D, FieldMinMax, ForceCoeffs, ForceCoeffsConfig,
        InterpolationMode, LineProbe, ParallelWriter, ParticleCloudView, PointProbeSet,
        PointProbeSpec, PvdCollection, ResidualTracker, StructuredGridView, SurfaceForce,
        TimeSeriesLogger, VolumeIntegral, VtiGrid, VtpCloud,
    };
}
