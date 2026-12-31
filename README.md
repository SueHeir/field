# FIELD

<!-- disclaimer-banner -->
> This code was fully written via **Claude 4.6,4.8 and Fable 5**, and stands as a proof of concept for a **bevy-like** ecosystem for physics simulation research, with the goal of testing if one scheduler/framework (**GRASS**) works for most scientific codes. **SOIL** and **FIELD** are particle- and mesh-based substrates for physics such as **DIRT** (DEM) or **dev_field_efvm**. Note that all other physics based repos I have start with **dev_**, as I do **NOT** know these methods. Please read, evaluate, use with a grain of salt, I have not personally read or reviewed everything here.
<!-- /disclaimer-banner -->


**F**ramework for **I**ndexed **E**ulerian **L**attice **D**iscretization — the
mesh/Eulerian substrate, sibling to [SOIL](https://github.com/SueHeir/soil) (the
particle/Lagrangian substrate), both riding the
[GRASS](https://github.com/SueHeir/grass) framework.

```
GRASS    framework: App + Plugin + Scheduler, IO, MPI coupling   (no particles/mesh/physics)
  ├─ SOIL    particle substrate: Atom, domain decomp, neighbors ── DIRT           (DEM physics)
  └─ FIELD   mesh substrate:     Mesh, FieldData, halo exchange ── dev_field_efvm (CFD physics)
```

FIELD owns meshes, per-cell field storage, and halo communication. It knows
nothing about fluxes, equations of state, or boundary conditions — those live in
the physics crate on top, exactly as DIRT layers granular physics onto SOIL.

## Building

FIELD builds from a clone of this repository alone — no sibling checkouts. The
GRASS framework is a git dependency on
[SueHeir/grass](https://github.com/SueHeir/grass) (branch `main`, exact commit
pinned in `Cargo.lock`), exactly as DIRT and SOIL depend on it.

```sh
git clone https://github.com/SueHeir/field.git
cd field
cargo build
cargo test
```

One system dependency: `grass_mpi`'s default `mpi_backend` feature links
libmpi, so an MPI development install is required (`libopenmpi-dev openmpi-bin`
on Debian/Ubuntu).

### The p4est forest mesh

[`field_p4est`](crates/field_p4est) wraps the p4est C library through a build
script, so it needs a p4est install that the build cannot provision itself. It
and `examples/p4est_crossrank_halo` are therefore outside the workspace's
`default-members` — the commands above skip them. Install p4est and opt in by
name; no environment variable is needed:

```sh
sudo apt-get install -y libp4est-dev   # or: brew install p4est
cargo build --workspace
cargo test --workspace
```

The build script searches, in order, `P4EST_PREFIX`, `pkg-config p4est`, the
standard prefixes (`/usr/local`, `/usr`, `$HOME/.local`, `/opt/homebrew`,
`/opt/local`), `brew --prefix`, and a `toy-cfd` sibling checkout; it reports
which one it used and, if none match, names every location it tried. Point
`P4EST_PREFIX` at a prefix (holding `include/` and `lib/`) to override that, or
set `PKG_CONFIG_PATH=<prefix>/lib/pkgconfig` for a source build in a private
directory.

`brew` is looked for by absolute path (`$HOMEBREW_PREFIX/bin/brew`,
`/opt/homebrew/bin/brew`, `/usr/local/bin/brew`, then `PATH`), because a
Homebrew that is installed but not on `PATH` is common in non-login shells and
used to be indistinguishable from no Homebrew at all.

It also discovers MPI, which `csrc/shim.c` needs for `<mpi.h>`. In order:
`$MPICC` then `$MPI_HOME` (each read as a wrapper to interrogate — `mpicc
--showme:incdirs` / `--showme:libdirs`, then `mpicc -show` — and then as a bare
`<prefix>/include` + `<prefix>/lib`), then `mpicc` on `PATH` the same two ways,
then `pkg-config ompi`, then `/opt/homebrew/Cellar/open-mpi/5.0.9`. A candidate
is accepted only if `mpi.h` is really reachable through the include directories
it reports. Nothing needs to be set when `mpicc` is on `PATH`; for an MPI in a
private directory set `MPI_HOME=<prefix>` or `MPICC=<prefix>/bin/mpicc`. Either
variable set to something unusable is **fatal**, naming the variable, exactly as
`P4EST_PREFIX` is — falling through would compile the shim against a different
MPI than the one named, which surfaces as a corrupt run rather than a build
error. See [`crates/field_p4est/README.md`](crates/field_p4est/README.md) for
the full policy.

They are still full workspace members sharing the one `Cargo.lock`, and CI
builds and tests them with `--workspace`. (`ci.yml` also sets an explicit
`P4EST_PREFIX=/usr`, which exercises the override branch; the
`docs-coverage.yml` job sets nothing and so gates the search itself.)

#### `P4EST_PREFIX=/usr` is a CI-only value

`.github/workflows/ci.yml` sets `P4EST_PREFIX=/usr` because it has just run
`apt-get install -y libp4est-dev` on `ubuntu-24.04`, which puts the headers in
`/usr/include`. **Do not copy that into a local or cluster build.** On
`linux-x86_64` there is no `libp4est-dev`, so `P4EST_PREFIX=/usr` fails, by
design, with

```
P4EST_PREFIX is set to /usr but that is not a usable p4est install:
no /usr/include/p8est_bits.h.
```

(measured 2026-12-05, `cargo build -p field_p4est`, exit status 101). The
usable prefix on that box is a source build at `$HOME/.local/p4est-validation`:

```sh
P4EST_PREFIX=$HOME/.local/p4est-validation cargo test --workspace
```

#### p4est on the Mac minis: `P4EST_PREFIX` comes from `~/compute/env.sh`

Both Mac minis carry a source-built p4est 2.8.7 under `~/compute/opt/p4est-2.8.7`
(installed 2026-12-04), reached through a `~/compute/opt/p4est` symlink. **Nothing
has to be set in a `mac-run` command line**: the fleet's `~/compute/env.sh`,
which `mac-run` sources before every job, now exports

```sh
if [ -d "$HOME/compute/opt/p4est/include" ]; then
  export P4EST_PREFIX="${P4EST_PREFIX:-$HOME/compute/opt/p4est}"
fi
```

so `mac-run -- cargo test --release --workspace` builds and tests `field_p4est`
with no environment variable in the command. A job that exports its own
`P4EST_PREFIX` still wins.

**Why there, and not in the build script's prefix list.** Something has to name
this install, because none of the build script's other probes can reach it:
neither mini has a `pkg-config` binary at all, so `PKG_CONFIG_PATH` is inert
there, and `~/compute/opt` is not one of the standard prefixes. The two places
to put it were `~/compute/env.sh` (fleet-side, no code change) and
`$HOME/compute/opt/*` added to `standard_prefixes()` in
`crates/field_p4est/build.rs`. **`env.sh` was chosen**, for three reasons:

1. `~/compute/opt` is a convention of *this fleet*, not a standard prefix. Every
   other consumer of this crate — a laptop, a CI runner, a cluster — would pay
   for the extra probe and could, on an unlucky machine, be captured by it.
   `/usr/local`, `/usr`, `$HOME/.local`, `/opt/homebrew` and `/opt/local` are
   conventions of the *platform*; this one is not.
2. `env.sh` is already exactly where the fleet names its other hand-built
   dependency: `MPI_HOME=$HOME/compute/opt/openmpi` is set there for the same
   reason, by the same symlink idiom.
3. `P4EST_PREFIX` is probe **1** and is **fatal** when it names an unusable
   install, so a pinned fleet install can never be silently shadowed by a
   different p4est; a seventh entry on the standard-prefix list would be a
   silent fall-through instead.

MPI needs nothing set either, for the same reason: `~/compute/env.sh` exports
`MPI_HOME=~/compute/opt/openmpi`, whose wrapper reports
`~/compute/opt/openmpi-5.0.11/include`, and with `MPI_HOME` and `MPICC` both
unset the `mpicc`-on-`PATH` probe reports the same two directories. That is
exactly the case the old `pkg-config`-then-Cellar order got wrong.

### Rust toolchain pin

CI builds, tests and lints with an **explicit** Rust version, set once per
workflow as `RUST_TOOLCHAIN` in `.github/workflows/ci.yml` and
`.github/workflows/docs-coverage.yml` (currently **1.100.1**, clippy 0.1.100).
It is not `@stable`, on purpose.

Why: with a floating `@stable`, CI silently moved to clippy 0.1.100 while
linux-x86_64 still ran 1.96.1 / clippy 0.1.96. The newer clippy flags
`needless_range_loop` on a loop in `crates/field_geom/src/bvh.rs` that 0.1.96
does not, so the cold-cache `cargo clippy --workspace --all-targets -D warnings`
step went red on `main` with every local gate green. A pinned version makes the
lint set a reviewed change instead of something that drifts under you.

Which version: the pin must **match or be newer than** every local gate's
toolchain, so a lint that fires locally also fires in CI. As of 2026-12-09:

| host | toolchain |
|---|---|
| linux-x86_64 (x86_64 Linux) | rustc 1.96.1 / clippy 0.1.96 (default `stable`) |
| macos-arm64-a, macos-arm64-b (aarch64 macOS, via `mac-run`, `RUSTUP_TOOLCHAIN=stable`) | rustc 1.100.1 / clippy 0.1.100 |
| CI (`ubuntu-24.04`) | **1.100.1**, pinned |

1.100.1 is the version the Macs run, which is where `mac-run` sends the
release builds and test suites, so CI and the Mac gates lint identically.
linux-x86_64 is older; code that is clippy-clean on 1.100.1 can still warn
there only for lints removed or narrowed since, so run clippy for a merge gate
on a Mac (or with `cargo +1.100.1 clippy`) rather than on linux-x86_64's
default toolchain.

To bump it: change `RUST_TOOLCHAIN` in both workflow files in one PR, run the
cold-cache clippy command from `ci.yml` with the new version, and fix whatever
new lints it reports in that same PR.

The pin is CI-only. There is deliberately no `rust-toolchain.toml`: one would
force every local build and every `mac-run` job (which honours a repo's own
toolchain file) to download that exact version.

### Developing against a local GRASS checkout

To build against a sibling `../grass` instead of the pinned commit, add a
`[patch]` to `.cargo/config.toml`, which is git-ignored:

```toml
# .cargo/config.toml
[patch."https://github.com/SueHeir/grass.git"]
grass_app       = { path = "../grass/crates/grass_app" }
grass_scheduler = { path = "../grass/crates/grass_scheduler" }
grass_derive    = { path = "../grass/crates/grass_derive" }
grass_mpi       = { path = "../grass/crates/grass_mpi" }
grass_io        = { path = "../grass/crates/grass_io" }
```

Please keep the override there rather than editing `Cargo.toml`: a committed
path dependency builds for whoever has the sibling checkout and for nobody
else, which is how the standalone build broke before.

While the patch is active `cargo` drops the pinned GRASS entries from
`Cargo.lock`. That edit must not be committed — it would unpin GRASS for
everyone. `git checkout -- Cargo.lock` after removing the override.

## Examples and benchmarks

[`examples/INDEX.md`](examples/INDEX.md) is a generated index of every example
directory: its gate, whether a bare `cargo build` includes it, and a link to its
write-up in [`examples/VALIDATION.md`](examples/VALIDATION.md) or
[`examples/VERIFICATION.md`](examples/VERIFICATION.md).

Adding one touches only its own `examples/<name>/` directory — the workspace
member lists are globs, CI discovers the gates, and the index is generated.
[`examples/ADDING-AN-EXAMPLE.md`](examples/ADDING-AN-EXAMPLE.md) is the
procedure; `.github/scripts/registry.py` is the tool:

```sh
python3 .github/scripts/registry.py gates    # run every committed gate, as CI does
python3 .github/scripts/registry.py check    # registry invariants + index freshness
```

## What a FIELD App looks like

FIELD defines the mesh and field resource types; GRASS holds their instances in
an `App` and schedules the plugins that operate on them. GRASS does not define
or interpret a cell, face, halo, or partition. That separation is visible in
[`field_core`](crates/field_core/src/lib.rs), while the runnable CFD consumer is
[`dev_field_efvm`](https://github.com/SueHeir/dev_field_efvm).

For coupled runs, FIELD's [`PartitionDirectory`](crates/field_core/src/partition.rs)
answers the scientific ownership question (which mesh rank owns a point or
overlap). GRASS only transports the coupling plugin's addressed records. The
live 3-DEM/2-CFD example is
[`routed_3x2.rs`](https://github.com/SueHeir/dev_couple_dem_cfd/blob/main/crates/dem_cfd/tests/routed_3x2.rs).

## Design decisions (and why they differ from toy-cfd)

FIELD is designed from the contracts, not transcribed from the `toy-cfd`
prototype it replaces. Three deliberate departures:

1. **The mesh is a trait family, not a struct.** Coming from particles, this is
   the new problem: a particle is always a point, but a "mesh" can be structured
   Cartesian, stretched, octree-AMR, or unstructured polyhedral. The unifying
   view (OpenFOAM's) is that a finite-volume update only needs *cells with
   volumes* and *faces connecting owner→other with an area-normal*. That is the
   object-safe `FvMesh` core trait. Capabilities that resist the universal face
   view live in extensions required only by solvers that need them:
   - `StructuredMesh` — `(i,j,k)` indexing for wide/directional stencils.
   - `AdaptiveMesh` — refinement levels + coarse/fine face pairs for AMR reflux.

   `UniformMesh` implements `FvMesh + StructuredMesh`; a future `ForestMesh`
   (p4est) implements `FvMesh + AdaptiveMesh`; an unstructured mesh implements
   `FvMesh` alone. **New mesh = implement the traits; physics is untouched.**

   **Scope: this is finite volume.** `FvMesh`'s primitives (cell volumes, faces)
   are the FV data model. FDM and lattice-Boltzmann ride the same grids via
   `StructuredMesh` and just don't use the face methods. FEM/DG/spectral are
   element/DOF-centric, not control-volume/face-centric, and are deliberately out
   of scope — if ever wanted they would be a *sibling* topology trait on the same
   method-agnostic substrate (`FieldData` + `HaloPlan` + partition, none of which
   depend on `FvMesh`), not a change to `FvMesh`.

2. **No physics leaks into the substrate.** toy-cfd's `cfd_grid` depended on
   `cfd_state::ConsVar` and its ghost exchange hardcoded `FIELDS_PER_CELL = 5` —
   the substrate depended on the physics. In FIELD the halo plan is pure index
   lists and the exchange moves whatever `FieldData` the registry holds; the
   state vector is just another registered field.

3. **`FieldData` is smaller than SOIL's `AtomData`.** Particles migrate between
   ranks and get reordered, so `AtomData` carries
   `pack`/`unpack`/`truncate`/`swap_remove`/`apply_permutation`. Cells never
   move. FIELD's `FieldData` keeps only `resize` + forward/reverse/zero. (It does
   keep SOIL's `#[forward]`/`#[reverse]` split that toy-cfd had collapsed into one
   `#[exchange]` — reverse accumulate is needed for AMR reflux and FEM assembly.)

## Status

- **`field_core`** — `FvMesh`/`StructuredMesh`/`AdaptiveMesh` traits, `FieldData` +
  `FieldRegistry`, the `Component` column trait, static `HaloPlan` + generic
  forward/reverse exchange, `UniformMesh` (physics-free port of toy-cfd's
  `UniformGrid`), `MeshScheduleSet`, and GRASS plugins.
- **`field_mesh_derive`** — `#[derive(FieldData)]` generating resize + forward/reverse/
  zero from `#[forward]`/`#[reverse]`/`#[zero]`-tagged `Vec<C: Component>` columns.
  Uniform over `f64`, `[f64; N]`, `bool`, and physics structs (anything `Component`).
- **`field_core::invariance` + `field_core::verify`** — the substrate's own
  *verification* machinery, promoted out of `examples/bench_halo_partition` once
  three other mesh tiers needed it. `invariance` reduces any distributed cell
  field to a **partition-independent 64-bit digest** (gather to rank 0 in global
  index order, then a digest over the raw IEEE-754 bytes) via
  `partition_digest`; `verify` is the halo verification harness (`CellOracle`
  for global-index-exact cell centres, two non-symmetric analytic fields, the
  `POISON` prefill, and the ghost classifier that labels a ghost face/edge/corner
  by how many axes it lies outside the interior on). Both are physics-free and
  their inputs are closures.

  **Second consumers**, which is why they are in the substrate and not in the
  bench: **`dev_field_lbm`** and **`dev_field_fem`**, whose `VALIDATION.md`
  records multi-rank agreement as hand-rolled checksums agreeing to 14 digits —
  `partition_digest` turns those into bitwise gates, and `dev_field_lbm`'s D3Q27
  stream specifically needs the edge/corner columns of `GhostTally`;
  **`dev_soil_mpm`**, which runs the same `UniformMesh` halo for its background
  grid and today has **no halo gate of its own at all**; and `dev_field_efvm`,
  via the bench.
- **`field_transfer::identity`** — the four AMR grid-transfer identities
  (`R` conserves the cell integral, `P` conserves it the other way,
  `R(P(x)) == x`, and `R` is `P`'s volume-weighted adjoint) plus the geometric
  leaf→parent recovery and its `restrict(1) == 1` and volume-tiling self-checks.
  Generic over the operator pair, so the **second consumers** are `field_amr`'s
  own `ForestMesh` across a real refinement jump, `field_core::MeshHierarchy`'s
  uniform multigrid ladder (including the stretched case FIELD records as *not*
  conservative), and a future conduction / material-response solver's own level
  transfer; `dev_field_fem`'s element-level restriction is the third.
- **MPI decomposition** — `CommPlugin` (serial no-op or real MPI backend),
  `FieldDefaultPlugins` bundle, and a `PreSetup` system that factors the rank count
  into a process grid, records it on the comm, and rebuilds the local partition
  (so serial and MPI use the same call site). `mpi_backend` feature compiles.

Builds and tests green (20 tests); `--features mpi_backend` compiles.

The substrate is feature-complete for milestone **M1** (explicit, structured,
serial + MPI). Remaining FIELD work belongs to later milestones:

### Next

- `field_amr` — `ForestMesh` on p4est: `AdaptiveMesh`, refluxing, transfer (M2).
- `field_print` — VTK / dump / restart for the generic field registry.
- `dev_field_efvm` — port the compressible physics onto `FvMesh` (`ConsVar: Component`).
