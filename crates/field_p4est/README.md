# field_p4est

p4est-backed AMR crate for the FIELD substrate.

## Role

`field_p4est` wraps the p4est forest-of-octrees library through a small C shim
and exposes a dynamically refinable `ForestMesh` implementing
`field_core::FvMesh + field_core::AdaptiveMesh`. It is the production-oriented
AMR backend, while `field_amr` remains the pure-Rust demonstration mesh.

## Contract

This crate owns p4est integration, forest layout, leaf/neighbor queries, and the
FIELD mesh adapter. It remains substrate-level code: refinement criteria,
equation systems, fluxes, and boundary-condition policies belong in physics
crates layered above FIELD.

`ForestPartitionDirectory` provides coupling-facing point-owner and
finite-support overlap queries against the current adaptive partition. It uses
p4est's replicated global partition markers directly, so lookups neither copy
the global leaf set nor communicate over MPI. Create the borrowed view after a
regrid when constructing the next set of coupling routes.

## Example

```rust,ignore
use field_p4est::{ForestGrid, ForestLayout, ForestMesh};

let mut grid = ForestGrid::new(ForestLayout {
    trees_x: 1,
    trees_y: 1,
    trees_z: 1,
    xmin: 0.0,
    xmax: 1.0,
    ymin: 0.0,
    ymax: 1.0,
    zmin: 0.0,
    zmax: 1.0,
    min_level: 0,
})?;
grid.refine(2, |cx, cy, cz, _h| cx * cx + cy * cy + cz * cz < 0.25);
let mesh = ForestMesh::new(grid);
```

Builds require the p4est and `sc` libraries. `build.rs` finds them without any
environment variable from a distro package (`libp4est-dev`), a Homebrew keg, or
anything on `pkg-config`'s path; `P4EST_PREFIX=<prefix>` overrides the search
and `PKG_CONFIG_PATH=<prefix>/lib/pkgconfig` covers a private source build. The
build fails with the full list of locations tried when p4est is absent.

## License

MIT OR Apache-2.0
