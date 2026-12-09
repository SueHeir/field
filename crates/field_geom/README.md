# `field_geom`

Pure-Rust, zero-dependency binary/ASCII STL triangle-mesh loader, flat-array SAH
AABB BVH, and watertight signed-distance-field (SDF) & closest-point evaluator
for the FIELD ecosystem.

## Why zero external dependencies?

`field_geom` uses only the Rust standard library and plain `[f64; 3]`
coordinates with the stack-wide sign convention (`< 0` inside solid, `> 0`
outside). Downstream crates across the stack can depend on it directly without
pulling in `field_core`, `grass_mpi`, or OpenMPI:

- **`field` / `dev_field_efvm`**: immersed-boundary (`cfd_ibm`) and cut-cell
  volume/area fraction queries on arbitrary STL geometries.
- **`dirt_wall`**: complex triangulated DEM wall contact boundaries (hoppers,
  chutes, drums).
- **`soil_sph`**: complex boundary / solid wall geometry for SPH simulations.
- Future FEM, LBM, conduction, or material-response solvers.

## Capabilities

- **STL I/O (`field_geom::stl`)**:
  - Auto-detects binary vs ASCII STL (`read_stl_file`, `read_stl_bytes`,
    `read_stl_reader`), including binary files whose 80-byte header begins with
    `"solid "`.
  - Validates finite coordinates, exact binary byte lengths, and strict ASCII
    syntax; provides binary and ASCII writers (`to_binary_stl`, `to_ascii_stl`).
- **Indexed Mesh & Topology (`field_geom::mesh`)**:
  - Exact or tolerance-based vertex welding (`TriangleMesh::from_triangles`,
    `TriangleMesh::from_triangles_welded`).
  - Watertightness and manifold diagnostics (`TopologyReport`: boundary edges,
    non-manifold edges, flipped edges, degenerate triangles, surface area,
    signed volume).
- **BVH & Exact SDF (`field_geom::bvh`)**:
  - Flat-array binary AABB BVH with 12-bin SAH splitting across all 3 axes.
  - Allocation-free iterative stack traversal (`closest_point_info`, `query`,
    `signed_distance`, `query_batch`, `signed_distance_batch`).
  - Exact point-to-triangle projection (Ericson 2005, §5.1.5).
  - Angle-weighted pseudonormals (Bærentzen & Aanæs 2005, IEEE TVCG) for
    provably exact inside/outside sign classification on watertight orientable
    meshes, plus generalized winding numbers (Van Oosterom & Strackee 1983 /
    Jacobson et al. 2013) for open or non-watertight meshes.
- **Analytic Primitives & Watertight Generators (`field_geom::primitives`)**:
  - `Box3`, `Sphere`, `Cylinder`, and `ConicalHopper` implementing
    `SignedDistanceField`, paired with watertight mesh generators (`box_mesh`,
    `icosphere_mesh`, `cylinder_mesh`, `conical_hopper_mesh`).

## Quick Example

```rust
use field_geom::{read_stl_file, MeshSdf, SignedDistanceField};

let mesh = read_stl_file("hopper.stl")?;
assert!(mesh.is_watertight());

let sdf = MeshSdf::from_mesh(&mesh)?;
let q = sdf.query([0.1, 0.2, 0.5]);
println!("phi = {}, closest = {:?}, n = {:?}", q.signed_distance, q.closest_point, q.normal);
```

## Measured Benchmarks (`cargo bench -p field_geom`)

Measured on `elizabeth-hpc` (`x86_64`, `linux`, `--release`):

| Mesh | Triangles | BVH Nodes | Build (ms) | BVH (ns/query) | Brute-Force (ns/query) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `box_12` | 12 | 9 | 0.010 | 111.8 | 124.4 | 1.1x |
| `cylinder_256` | 256 | 135 | 0.107 | 356.4 | 1808.6 | 5.1x |
| `hopper_256` | 256 | 159 | 0.134 | 561.1 | 1888.4 | 3.4x |
| `sphere_320` | 320 | 205 | 0.170 | 785.4 | 3946.9 | 5.0x |
| `sphere_1280` | 1,280 | 807 | 0.710 | 1531.9 | 14028.4 | 9.2x |
| `sphere_5120` | 5,120 | 3,397 | 3.147 | 2942.7 | 66238.0 | 22.5x |
| `sphere_20480` | 20,480 | 13,261 | 14.681 | 5933.0 | 306620.6 | 51.7x |

STL parse throughput on `sphere_5120` (5,120 triangles):
- Binary STL: `0.200 ms` (~25.6M tris/s)
- ASCII STL: `2.908 ms` (~1.76M tris/s)
