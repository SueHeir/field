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
- `PKG_CONFIG_PATH=<prefix>/lib/pkgconfig` — a private source build, **on a host
  that has a `pkg-config` binary**. Neither Mac mini does, so there it is inert.

#### On the fleet's Mac minis: `P4EST_PREFIX` comes from `~/compute/env.sh`

Both minis carry a source-built p4est 2.8.7 under `~/compute/opt/p4est-2.8.7`,
reached through a `~/compute/opt/p4est` symlink, and the fleet's
`~/compute/env.sh` — which `mac-run` sources before every job — exports
`P4EST_PREFIX="${P4EST_PREFIX:-$HOME/compute/opt/p4est}"` for it. **Nothing has
to be named in a `mac-run` command line**; a job that exports its own value
still wins. The alternative was to add `$HOME/compute/opt/*` to
`standard_prefixes()` here; `env.sh` was chosen because `~/compute/opt` is a
convention of *this fleet*, not of the platform, and every other consumer of
this crate would otherwise pay for — and could be captured by — the extra probe.
`P4EST_PREFIX` is also probe 1 and fatal when unusable, so a pinned fleet
install cannot be silently shadowed. The reasoning in full is in the repository
README under "p4est on the Mac minis".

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

## Tests, and the multi-rank gate

`cargo test -p field_p4est` runs four libtest tests: 1 in the lib, 2 in
`tests/forest_mesh.rs` and 1 in `tests/partition_directory.rs`. That is this
crate's **serial** coverage and it is all of it.

The multi-rank gate is not here. It used to be: `tests/mpi_two_rank.rs`, a
`harness = false` target, with `tests/mpi_two_rank_gate.py` next to it to gate
the real result under `mpirun`. On **2026-12-05** both moved to
`examples/bench_p4est_mpi/`, because the script was run by nothing — FIELD's CI
discovers gates from the `[gate]` block of each `examples/*/bench.toml` (one
step, `python3 tools/registry.py gates`), and a crate test has no fragment, so
the gate could not be discovered and the defect it closes could come back
silently.

The `harness = false` reason still applies and is why the replacement is a
`[[bin]]` rather than a test: `ForestGrid::new` calls `MPI_Init` when nothing
else has, and `field_p4est::finalize()` owns the matching `MPI_Finalize` — but
libtest owns `main` and ends the process itself, so no `#[test]` function can be
the last thing to run. A libtest binary from this crate under `mpirun -np 2`
therefore passes on every rank and still makes `mpirun` exit **1** (`prterun`:
"this process called init, but exited without calling finalize"), which silently
turns any exit-code gate into a false failure. On a *failed* check the
replacement exits 101 **without** finalising, because `MPI_Finalize` is
collective and finalising after an abandoned check can deadlock instead of
failing.

Run the gate with

```sh
python3 tools/registry.py gates --only bench_p4est_mpi   # exactly as CI does
python3 examples/bench_p4est_mpi/sweep.py                # or directly
```

which runs that binary at `np = 1, 2, 3, 4, 6, 8` and checks `mpirun`'s exit
code, every rank's own `status=`, the rank-summed quantities (leaf volumes
against the domain volume, leaf counts against p4est's global count, halo
recv/send against p4est's per-peer ghost/mirror counts, the global leaf count
identical at every rung) **and** that `halo_exchange_forward`,
`halo_exchange_forward_all` and `halo_exchange_reverse_all` move the owner's
values — every received ghost bit-identical to its owner, every reverse
accumulation equal to its own value plus one contribution per mirroring link.
Bands, measured numbers and honest weaknesses:
`examples/bench_p4est_mpi/README.md` and `examples/VERIFICATION.md`, "The
multi-rank p4est gate, in CI, over a rank ladder, with values".

## License

MIT OR Apache-2.0
