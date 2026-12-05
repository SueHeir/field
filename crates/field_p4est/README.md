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

## Build dependencies

Two C libraries this crate cannot provision: **p4est** (with `sc`), and **MPI**,
because `csrc/shim.c` includes `<mpi.h>`. `build.rs` discovers both, echoes what
it chose as a `cargo:warning`, and — when a probe chain comes up empty — fails
with the ordered list of everything it tried and the variable to set, rather
than leaving the shim compile or the link to fail obscurely later.

### p4est

Searched in order: `P4EST_PREFIX`, `pkg-config p4est`, the standard prefixes
(`/usr/local`, `/usr`, `$HOME/.local`, `/opt/homebrew`, `/opt/local`),
`brew --prefix p4est` / `brew --prefix` (by absolute path, since Homebrew is
routinely installed but not on `PATH`), then a `toy-cfd` sibling checkout.
`apt-get install libp4est-dev` or `brew install p4est` therefore needs no
environment variable at all.

- `P4EST_PREFIX=<prefix>` — an explicit install holding `include/p8est_bits.h`
  and `lib/libp4est.*`. Set but not usable is **fatal**, never a fall-through:
  linking a different p4est than the one asked for is worse than not building.
- `PKG_CONFIG_PATH=<prefix>/lib/pkgconfig` — a private source build.

### MPI

Searched in order:

1. **`$MPICC`, then `$MPI_HOME`** — each read every way it can be:
   `mpicc --showme:incdirs` / `--showme:libdirs`, then `mpicc -show`, then the
   prefix itself (`<prefix>/include` + `<prefix>/lib`; `$MPICC`'s prefix is its
   grandparent). The prefix form is what covers MPICH, whose wrapper has no
   `--showme:`. If either variable is set and nothing usable comes out of it the
   build **panics**, naming the variable — the same policy as `P4EST_PREFIX`,
   and for a sharper reason: an `mpi.h` that disagrees with the `libmpi` the
   process links surfaces as a corrupt run, not a build error.
2. **`mpicc` on `PATH`** — the same two questions. This is the no-configuration
   case, and the one that holds on every host the fleet builds on.
3. **`pkg-config ompi`**.
4. **`/opt/homebrew/Cellar/open-mpi/5.0.9`** — a historical hard-coded path,
   last so a box that used to build still builds.

A probe's answer is accepted only when `mpi.h` is genuinely reachable through
one of the include directories it reported (or, if it reported none, through
`/usr/include`, where a system package puts it). Nothing needs to be set when
`mpicc` is on `PATH`; for an MPI in a private directory, use
`MPI_HOME=<prefix>` or `MPICC=<prefix>/bin/mpicc`.

That acceptance check is the point of the ordering. The script used to probe
`pkg-config ompi` and then fall back to the Cellar path unconditionally, so on a
host with no `pkg-config` — both Mac minis — discovery "succeeded" with an
include directory that does not exist and the build died at `csrc/shim.c:7` with
`'mpi.h' file not found`. Those machines keep their Open MPI under
`~/compute/opt/openmpi-5.0.11`, which `mpicc --showme:*` reports correctly and
no hard-coded path ever will.

MPI is probed **before** p4est deliberately: p4est is the dependency more often
missing, so probing MPI first means a host without p4est still prints a verified
MPI line before the p4est failure, and one build tells you about both halves.

## License

MIT OR Apache-2.0
