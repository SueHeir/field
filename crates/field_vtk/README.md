# `field_vtk`

Pure-Rust, **zero runtime dependency** (`std` only) binary XML VTK writer,
round-trip XML/binary parser, and OpenFOAM-style probe & function-object
diagnostics crate.

Because `field_vtk` has no dependency on `field_core`, `soil_core`, or any C
library, it is directly reusable across both Eulerian mesh solvers (`field`,
`dev_field_efvm`, `dev_field_fem`, `dev_field_lbm`) and Lagrangian particle
solvers (`dirt`, `dev_soil_sph`, `dev_soil_peri`).

## Features

- **Structured grids (`.vti` / `.pvti`)**: `VtiGrid` and `PvtiFile` with
  cell-centered, point-centered, and `FieldData` (`TimeValue`) arrays.
- **Particle clouds & bond/contact networks (`.vtp` / `.pvtp`)**: `VtpCloud`
  and `PvtpFile` supporting pure point clouds (with `<Verts>` so ParaView
  renders points directly) and 2-point `<Lines>` segments (e.g. peridynamic
  bonds or DEM contact chains).
- **Binary encodings**:
  - `BinaryEncoding::RawAppended` (default): `<AppendedData encoding="raw">_`
    with little-endian `UInt64` byte-length headers — fastest, zero-overhead
    ParaView binary format.
  - `BinaryEncoding::Base64Inline`: `format="binary"` inline Base64 — strictly
    valid UTF-8 XML.
- **Time-series collections (`.pvd`)**: `PvdCollection` for ParaView time
  playback.
- **Zero-dep MPI / multi-rank layout**: `ParallelWriter` coordinates per-rank
  piece files (`<stem>_<step:06>_r<rank:04>.vti`/`.vtp`), rank-0 parallel
  masters (`.pvti`/`.pvtp`), and `<stem>.pvd`.
- **Round-trip XML/binary reader**: `read_vti_*`, `read_vtp_*`, `read_pvti_*`,
  `read_pvtp_*`, and `read_pvd_*`.
- **OpenFOAM-style probes**:
  - `PointProbeSet` (`probes` equivalent) with OpenFOAM table output.
  - `LineProbe` (`singleGraph` equivalent) with trilinear / nearest structured
    sampling, Wendland C2 Shepard particle sampling, `LineSample::merge_mpi`,
    CSV export, and `.vtp` polyline export.
- **OpenFOAM-style function objects**:
  - `FieldMinMax` (`fieldMinMax`), `VolumeIntegral` (`volFieldValue`),
    `SurfaceForce` & `ForceCoeffs` (`forces` / `forceCoeffs`),
    `ResidualTracker` (`residuals`), and `TimeSeriesLogger`, all with
    MPI-combinable `merge` operations.
