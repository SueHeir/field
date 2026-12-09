# `.github/scripts/check_efvm_downstream.sh`

Stages isolated scratch copies of FIELD, GRASS, a downstream consumer, and any
explicitly supplied sibling dependencies, unifies their Cargo dependencies to
the staged copies, verifies via `cargo metadata` that resolved crates point to
the staged candidates, and runs `cargo build`. Original source checkouts are
never modified.

## Backward-compatible EFVM usage

Legacy EFVM invocations continue to default to `--features mpi_backend`:

```sh
# Positional arguments: <field_path> <efvm_path> <grass_path>
.github/scripts/check_efvm_downstream.sh /path/to/field /path/to/dev_field_efvm /path/to/grass

# Named flags
.github/scripts/check_efvm_downstream.sh \
  --field /path/to/field \
  --efvm /path/to/dev_field_efvm \
  --grass /path/to/grass

# Environment variable fallbacks
FIELD_DIR=/path/to/field EFVM_DIR=/path/to/dev_field_efvm GRASS_DIR=/path/to/grass \
  .github/scripts/check_efvm_downstream.sh
```

Pass `--no-features` or explicit `--features <list>` to override the default
`mpi_backend` feature in legacy EFVM mode.

## Public downstream consumers (DEM-CFD, SPH-CFD, etc.)

Use `--consumer <path>` (or `CONSUMER_DIR`) to check an arbitrary public
downstream consumer, and pass any extra local sibling checkouts explicitly with
repeatable `--dep <path>` (or `--sibling <path>`) flags. Unlike `--efvm`,
`--consumer` does not inject `--features mpi_backend` unless requested.

### DEM-CFD example

```sh
.github/scripts/check_efvm_downstream.sh \
  --field /path/to/field \
  --grass /path/to/grass \
  --consumer /path/to/dem-cfd \
  --dep /path/to/soil \
  --dep /path/to/dev_field_efvm \
  --workspace
```

### SPH-CFD example

```sh
.github/scripts/check_efvm_downstream.sh \
  --field /path/to/field \
  --grass /path/to/grass \
  --consumer /path/to/sph-cfd \
  --dep /path/to/soil \
  --dep /path/to/sph \
  --dep /path/to/dev_field_efvm \
  --workspace
```

## Key options

| Option | Description |
| --- | --- |
| `--field <path>` | FIELD checkout (env: `FIELD_DIR`) |
| `--grass <path>` | GRASS checkout (env: `GRASS_DIR`) |
| `--efvm <path>` | Legacy EFVM consumer; defaults to `--features mpi_backend` (env: `EFVM_DIR`) |
| `--consumer <path>` | General downstream consumer checkout (env: `CONSUMER_DIR`) |
| `--consumer-name <label>` | Display label for log output |
| `--dep`, `--sibling <path>` | Additional sibling dependency checkout to stage, unify, and verify (repeatable) |
| `--scratch-root <path>` | Base directory for the temporary staging root (default: `${TMPDIR:-/tmp}`; env: `STAGE_ROOT_BASE`) |
| `--features <list>` | Features passed to `cargo metadata` and `cargo build` (repeatable) |
| `--all-features` / `--no-default-features` | Passed to `cargo metadata` and `cargo build` |
| `--no-features` | Suppress default `--features mpi_backend` in legacy EFVM mode |
| `--workspace` | Passed to `cargo build` |
| `-p`, `--package <spec>` | Passed to `cargo build` (repeatable) |
| `--cargo-arg <arg>` | Extra verbatim argument for `cargo build` (repeatable) |

## Staging safety checks

Before creating a scratch directory or editing any staged file, the script
validates and rejects unsafe layouts:

- **No nested scratch roots:** `--scratch-root` / `STAGE_ROOT_BASE` / `TMPDIR`
  is rejected if it is equal to or nested inside any input repository tree
  (checked on both logical and canonical paths).
- **No symlink writes to original trees:** Rejects symlinked `.cargo`
  directories or entries inside `.cargo`, symlinked `Cargo.toml` or
  `Cargo.lock` files, absolute symlinks, symlinks escaping a repository root,
  and symlinked directories containing Cargo manifests or `.cargo`.
- **Safe staged writes:** Staged removals and writes re-verify every path
  component stays within the staging root (disjoint from all input trees) and
  open files with `O_NOFOLLOW`.

## Verified build baseline (mini-2, 2026-12-05)

Compilation only, not runtime validation. EFVM with mpi_backend: exit 0. DEM-CFD workspace: exit 101, E0063 at crates/dem_cfd/src/config.rs:63 (missing x_edges in UniformMeshConfig). SPH-CFD workspace: exit 101, sph_atom has 15 private-member access errors (11 push, 2 natoms, 2 nlocal). No downstream source was modified to obtain these results.

Input revisions:
- field: 10ba19e56abb8189d3c573917108a909058b5e10
- grass: becbc61ec714c1923986815d22b2779a46a9507f
- dev_field_efvm: 16c93021fbc43d47873cafacb708375fc26f1d01
- soil: 3c274b6802428a50611eb1b6e366b6b21088bfb2
- dev_soil_sph: b4997642678bf8072baa4d98be60429a4dfc59a9
- dev_couple_dem_cfd: 6b35fc4430648a6d72d498d0c53be8f790d81324
- dev_couple_sph_cfd: b6a489f5bcee3f8dd46e944dba77b0f4d7c88cd9
