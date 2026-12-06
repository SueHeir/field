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

Point ownership is **half-open on every axis**: a point on a shared cell face
belongs to the upper cell, and a point on the domain's *upper* boundary belongs
to no cell and has no owner. That is the same rule `find_leaf_at` uses, which
buys a coupling consumer the invariant `owner_rank_at(p) == Some(r)` **iff**
rank `r`'s `find_leaf_at(p)` is `Some(_)` — so "route the point to its owner,
then resolve it to a cell there" cannot half-succeed. Note it differs from
`field_core::PartitionDirectory`, which keeps the global upper boundary inside
the domain; see the doc comment on `ForestGrid::owner_rank_at` for why, and
`examples/VERIFICATION.md` for the measurements behind the choice.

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

1. **`$MPICC`, then `$MPI_HOME`, then `$OMPI_HOME`** — each read every way it
   can be: `mpicc --showme:incdirs` / `--showme:libdirs`, then `mpicc -show`
   (the `-I` and `-L` are parsed out of the compiler line it prints), then the
   prefix itself (`<prefix>/include` + `<prefix>/lib`; `$MPICC`'s prefix is its
   grandparent). The prefix form is what covers MPICH, whose wrapper has no
   `--showme:`. `OMPI_HOME` is accepted alongside `MPI_HOME` because it is the
   spelling Open MPI's own documentation and the Lmod/Spack `openmpi`
   modulefiles export; a host that sets only that one would otherwise look to
   this script exactly like a host with no MPI. If any of the three is set and
   nothing usable comes out of them the build **panics**, naming the variable —
   the same policy as `P4EST_PREFIX`, and for a sharper reason: an `mpi.h` that
   disagrees with the `libmpi` the process links surfaces as a corrupt run, not
   a build error.
2. **`mpicc` on `PATH`** — the same two questions. This is the no-configuration
   case, and the one that holds on every host the fleet builds on.
3. **`pkg-config ompi`**.
4. **`/opt/homebrew/Cellar/open-mpi/5.0.9`** — a historical hard-coded path,
   last so a box that used to build still builds.

A probe's answer is accepted only when `mpi.h` is genuinely reachable through
one of the include directories it reported (or, if it reported none, through
`/usr/include`, where a system package puts it). Nothing needs to be set when
`mpicc` is on `PATH`; for an MPI in a private directory, use
`MPI_HOME=<prefix>`, `OMPI_HOME=<prefix>` or `MPICC=<prefix>/bin/mpicc`.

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

#### Measured, on both Mac minis, 2026-12-05

`auto/cfd-field-p4est-mpi-prefix-discovery-retry`, rebased on `95e7e9d`; the
whole arm set was re-run on that base. Every arm below ran through
`mac-run` with **no `CFLAGS`, `CPPFLAGS`, `CXXFLAGS`, `LDFLAGS`, `LIBRARY_PATH`
or `C_INCLUDE_PATH` set** (each echoed `<unset>` at the top of the job) and with
`pkg-config` reporting `command not found` on both hosts, so nothing in this
chain can have come from pkg-config or a hand-set flag. Exit codes were captured
into shell variables and echoed, never through a pipe.

| arm | mini-1 (`Elizabeths-Mac-Mini`) | mini-2 (`Elizabeths-Mac-Mini-2`) |
|---|---|---|
| `cargo test --release --workspace --features mpi_backend` | exit **0**, 191 passed / 0 failed | exit **0**, 191 passed / 0 failed |
| gate `p4est_crossrank_halo` (`examples/p4est_crossrank_halo/sweep.py`) | exit **0**, `1 passed, 0 failed, 0 skipped of 1` | exit **0**, same |
| gate `mpi_two_rank_gate.py` (np = 1, 2, 4) | exit **0**, `np1_leaves=2256 np1_ghosts=0 np2_leaves=2256 np2_ghosts=296 np4_leaves=2256 np4_ghosts=624 checks_failed=0 status=PASS` | exit **0**, byte-identical RESULT line |
| `OMPI_HOME=~/compute/opt/openmpi`, `MPI_HOME` unset | exit **0**, chose `$OMPI_HOME/bin/mpicc --showme:*` | exit **0**, same |
| `OMPI_HOME=/nonexistent/ompi`, `MPI_HOME` unset | exit **101**, panics `$OMPI_HOME is set, but no usable MPI install can be derived` | exit **101**, same |
| `MPICC` = a wrapper supporting only `-show`, no `--showme:` | exit **0**, chose `-show` and parsed `-I`/`-L` out of its `gcc …` line | exit **0**, same |
| default env (`MPI_HOME` from `~/compute/env.sh`) | exit **0**, `$MPI_HOME/bin/mpicc --showme:*` → `~/compute/opt/openmpi-5.0.11/{include,lib}` | exit **0**, same |

Both minis resolve p4est as `P4EST_PREFIX=/Users/suehr/compute/opt/p4est`
(`P4EST_PACKAGE_VERSION "2.8.7"`) and link `static=p4est, static=sc`.

Two honest limits on that table. **`--features mpi_backend` selected no
different code than a plain `--workspace` run would have**: `field_core`'s
`mpi_backend` forwards to `grass_mpi/mpi_backend`, which `grass_mpi` already
enables by default, so the flag is a no-op here and the run proves the real
backend builds, not that the feature flag switches anything. And the toolchain
is the Macs' own stable (1.100.1), not elizabeth-hpc's 1.96.1 — see the
elizabeth-hpc row in `examples/VERIFICATION.md` for the Linux arm.

The `-show` arm needs a stand-in: every fleet host runs Open MPI, whose wrapper
answers `--showme:` and so never reaches `-show`. It was exercised by pointing
`$MPICC` at a throwaway shell script that exits 1 on `--showme:*` and echoes the
host's own `mpicc -show` line on `-show` — a compiler name followed by `-I`,
`-L` and `-l` flags, which is the shape of MPICH's wrapper. That is a stand-in
for MPICH, not MPICH itself; no MPICH install exists on any fleet host to test
against. The same arm passes on elizabeth-hpc; see `examples/VERIFICATION.md`,
which also records the earlier version of this stand-in being **rejected**
there for naming an include directory with no `mpi.h` in it.

## Spatial queries: go through the brick map, never arithmetic

`p8est_connectivity_new_brick` pads `(Tx, Ty, Tz)` up to powers of two and
numbers its root trees by walking that padded box in a **bit-interleaved**
order. The tree index of brick cell `(cx, cy, cz)` is therefore *not*
`cx + Tx*(cy + Ty*cz)`: on a 3x5x2 brick, **27 of the 30** trees land
elsewhere, and on a 4x4x4 brick 56 of 64 do -- all-powers-of-two is no
protection, because Morton order is not row-major order either.
Assuming otherwise is a defect this crate has already shipped once — it routed
strictly interior coupling points to a rank that did not hold their cell from
np = 4 up.

So the crate does that arithmetic exactly **once**, at construction, against
p4est's own answer (`p8est_qcoord_to_vertex(conn, t, 0, 0, 0)` *is* tree `t`'s
integer brick cell), refuses to build a forest whose table is not a bijection
onto the brick's cells, and indexes that table from every query. Before you
derive a root-tree index any other way, use:

| you have | you want | call |
|---|---|---|
| a physical point | its owner rank | [`ForestGrid::owner_rank_at`] — one table index + a binary search over `mpisize`, **O(log P)** |
| a physical point | the local leaf holding it | `ForestGrid::find_leaf_at` |
| a physical point | its brick cell / root tree | `ForestGrid::brick_cell_at` / `ForestGrid::tree_at_point` |
| a brick cell | its root tree | `BrickTreeMap::tree_at_cell` |
| a root tree (e.g. a `LeafInfo::tree_id`) | its brick cell | `BrickTreeMap::cell_of_tree` |

`ForestGrid::owner_rank_at_by_partition_walk` and
`ForestGrid::find_leaf_at_by_vertex_bbox` are the pre-map implementations, kept
and exported because they share no code with the fast paths and are therefore
usable oracles. They are O(root trees) per point; do not use them in production.
`cargo run --release -p field_p4est --example point_query_cost` times all four.

The site-by-site audit that closed the class — all 50 places in the crate that
could infer a tree index, a brick cell or a containment decision from
coordinates, each with a verdict — is
[`BRICK-TREE-MAP-AUDIT.md`](BRICK-TREE-MAP-AUDIT.md).

## Tests, and the multi-rank one

`cargo test -p field_p4est` runs ten libtest tests (1 lib + 5 in
`tests/brick_tree_map.rs` + 2 in `tests/forest_mesh.rs` + 2 in
`tests/partition_directory.rs`) and one custom-harness target,
`tests/mpi_two_rank.rs`, which libtest does not count.

That target is `harness = false` on purpose. `ForestGrid::new` calls `MPI_Init`
when nothing else has, and `field_p4est::finalize()` owns the matching
`MPI_Finalize` — but libtest owns `main` and ends the process itself, so no
`#[test]` function can be the last thing to run. A libtest binary from this
crate under `mpirun -np 2` therefore passes on every rank and still makes
`mpirun` exit **1** (`prterun`: "this process called init, but exited without
calling finalize"), which silently turns any exit-code gate into a false
failure. `tests/mpi_two_rank.rs` owns its own `main` so it can finalize; on a
*failed* check it exits 101 **without** finalising, because `MPI_Finalize` is
collective and finalising after an abandoned check can deadlock instead of
failing.

Gate it on its real multi-rank result with

```sh
python3 crates/field_p4est/tests/mpi_two_rank_gate.py
```

which runs that binary at `np = 1`, `2` and `4` and checks `mpirun`'s exit code,
every rank's own `status=`, and the rank-summed quantities (leaf volumes against
the domain volume, leaf counts against p4est's global count, halo recv/send
against p4est's ghost/mirror counts, and the global leaf count identical at both
rank counts). Evidence and bands: `examples/VERIFICATION.md`, "The multi-rank
p4est gate".

## License

MIT OR Apache-2.0
