# FIELD Downstream Consumer Build Gate (`.github/scripts/`)

Two scripts under `.github/scripts/` (relocated from top-level `tools/` by the
strict DIRT-layout cleanup) make downstream consumer build verification against
a candidate FIELD branch reproducible in isolated scratch trees without
modifying any source checkout:

1. **`.github/scripts/check_downstream_matrix.sh`** — per-consumer-arm matrix
   runner that tests a candidate FIELD worktree or git branch (`--branch <ref>`)
   across `dev_field_efvm`, `dev_field_fem`, `dev_couple_dem_cfd`,
   `dev_couple_sph_cfd`, and records `dev_field_mr` as `WITHHELD` (private repo).
   Any dependency checkout not supplied locally is shallow-cloned from GitHub
   `main` into the scratch tree.
2. **`.github/scripts/check_efvm_downstream.sh`** — single-consumer isolation
   engine used by the matrix runner (and directly callable). Stages scratch
   copies of FIELD, GRASS, the consumer, and any sibling dependencies, unifies
   all Cargo path and git dependencies (preventing duplicate-GRASS
   0.1.0-vs-0.1.1/0.1.2 resolution failures), verifies via `cargo metadata` that
   every resolved crate points to a single staged candidate, and runs
   `cargo build`.

## Matrix usage (`.github/scripts/check_downstream_matrix.sh`)

```sh
# Run all arms against the current FIELD working tree
.github/scripts/check_downstream_matrix.sh --log .github/scripts/downstream_gate_baseline.log

# Test a specific candidate FIELD branch/commit via `git archive`
.github/scripts/check_downstream_matrix.sh --branch auto/my-field-pr --arm efvm --arm sph_cfd

# Supply local checkouts (e.g. on a host with credentials for private dev_field_fem)
.github/scripts/check_downstream_matrix.sh --arm fem --fem /path/to/dev_field_fem

# Run on a Mac mini via mac-run (pass FIELD_REV since mac-run omits .git)
FIELD_REV="$(git rev-parse HEAD)"
~/projects/fleet/bin/mac-run --pull .github/scripts/downstream_gate_baseline.log -- \
  "FIELD_REV=${FIELD_REV} ./.github/scripts/check_downstream_matrix.sh --log .github/scripts/downstream_gate_baseline.log"
```

### Arms

| Arm | Consumer | Build flags | Notes |
| --- | --- | --- | --- |
| `efvm` | `dev_field_efvm` | `--workspace --features mpi_backend` | Exercises `field_core`, `field_amr`, `field_p4est`, `field_mesh_derive`, and all 18 EFVM crates with unified GRASS |
| `fem` | `dev_field_fem` | `--workspace --features mpi_backend` | Currently a private GitHub repo; recorded as `WITHHELD` only when `dev_field_fem` itself cannot be cloned (unless `--fem <path>` is supplied); public `grass` clone failures record `FAIL` |
| `dem_cfd` | `dev_couple_dem_cfd` | `--workspace` | Stages `--dep soil --dep dev_field_efvm` |
| `sph_cfd` | `dev_couple_sph_cfd` | `--workspace` | Stages `--dep soil --dep dev_soil_sph --dep dev_field_efvm --dep dev_couple_peri_cfd` |
| `mr` | `dev_field_mr` | — | Always `WITHHELD` (private material-response repo; never fetched or built by the public gate) |

Clone failures for any public dependency (`grass`, `soil`, `dev_field_efvm`,
`dev_soil_sph`, `dev_couple_peri_cfd`, `dev_couple_dem_cfd`,
`dev_couple_sph_cfd`) record `FAIL` and cause the script to exit non-zero so an
offline host or network outage cannot produce a false green run.

### Key options (`.github/scripts/check_downstream_matrix.sh`)

| Option | Description |
| --- | --- |
| `--field <path>` | Candidate FIELD checkout (default: repo root; env: `FIELD_DIR`) |
| `--branch`, `--field-ref <ref>` | Export a specific git ref from `--field` via `git archive` into scratch |
| `--field-rev <sha>` | Commit SHA label when `.git` is absent, e.g. under `mac-run` (env: `FIELD_REV`) |
| `--arm <name>` | `efvm`, `fem`, `dem_cfd`, `sph_cfd`, `mr`, or `all` (repeatable; default: `all`) |
| `--grass`, `--soil`, `--efvm`, `--fem`, `--dem-cfd`, `--sph-cfd`, `--sph`, `--peri-cfd` | Optional local checkout overrides (otherwise shallow-cloned from GitHub `main`) |
| `--scratch-root <path>` | Base directory for scratch clones and staging (default: `${STAGE_ROOT_BASE:-${TMPDIR:-/tmp}}`) |
| `--log <path>` | Tee plain-text output (`CARGO_TERM_COLOR=never`) to `<path>` |
| `--fail-fast` | Stop after the first failing arm (default: run all selected arms) |

## Single-consumer usage (`.github/scripts/check_efvm_downstream.sh`)

### Backward-compatible EFVM usage

Legacy EFVM invocations default to `--workspace --features mpi_backend`
(`--workspace` is required because `dev_field_efvm`'s root package has no
`src/` and `autoexamples = false`, so omitting it builds zero crates):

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
`mpi_backend` feature, and `-p <pkg>` to override the default `--workspace`
scope in legacy EFVM mode.

### General consumer mode

Use `--consumer <path>` (or `CONSUMER_DIR`) to check an arbitrary downstream
consumer, and pass any extra local sibling checkouts explicitly with repeatable
`--dep <path>` (or `--sibling <path>`) flags. Unlike `--efvm`, `--consumer`
does not inject `--features mpi_backend` or `--workspace` unless requested.

| Option | Description |
| --- | --- |
| `--field <path>` | FIELD checkout (env: `FIELD_DIR`) |
| `--grass <path>` | GRASS checkout (env: `GRASS_DIR`) |
| `--efvm <path>` | Legacy EFVM consumer; defaults to `--workspace --features mpi_backend` (env: `EFVM_DIR`) |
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

Before creating a scratch directory or editing any staged file,
`.github/scripts/check_efvm_downstream.sh` validates and rejects unsafe layouts:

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

## Current gate baseline (2026-12-09)

Compilation only, not runtime validation. No downstream source or GRASS source
was modified to obtain these results. Full Mac mini run log:
`.github/scripts/downstream_gate_baseline.log`.

### Primary Mac mini run (`Elizabeths-Mac-Mini`, `Darwin arm64`, `rustc 1.100.1` / `cargo 1.100.1`)

| Arm | Consumer | Status | Exit | Wall | Observed result |
| --- | --- | --- | --- | --- | --- |
| `efvm` | `dev_field_efvm` | **PASS** | `0` | 7s | `--workspace --features mpi_backend` unified GRASS v0.1.2 + FIELD v0.1.0 (`field_p4est` linked OpenMPI 5.0.11 + p4est) and compiled all 18 workspace crates cleanly. |
| `fem` | `dev_field_fem` | **WITHHELD** | — | 0s | `dev_field_fem` is currently a private GitHub repository; HTTPS and SSH clone both fail on unauthenticated Mac mini runners (`grass` cloned cleanly). Measured separately on `elizabeth-hpc` below. |
| `dem_cfd` | `dev_couple_dem_cfd` | **FAIL** | `101` | 4s | Fails at `cargo metadata`: `no matching package named 'cfd_boundary' found` in `dev_field_efvm` `main`. `dev_couple_dem_cfd` `6b35fc44` still references pre-v0.1.0 `cfd_*` crate names (renamed to `field_efvm_*` in `dev_field_efvm` `5a0d0155`). |
| `sph_cfd` | `dev_couple_sph_cfd` | **PASS** | `0` | 12s | `--workspace` unified all 26 staged crates across FIELD, GRASS, SOIL, `dev_soil_sph`, `dev_field_efvm`, and `dev_couple_peri_cfd` and compiled cleanly. |
| `mr` | `dev_field_mr` | **WITHHELD** | — | 0s | Private material-response repository; excluded from the public FIELD downstream gate by policy. |

### Supplemental `dev_field_fem` check (`elizabeth-hpc`, `Linux x86_64`, `rustc 1.96.1`, `qsub` job `11029`)

Run via `./.github/scripts/check_downstream_matrix.sh --arm fem --fem <local-clone>` on a
host with GitHub credentials for `dev_field_fem`:

- **`fem` (`dev_field_fem` @ `163890042e6501296a421f740f78aa5573bf9d87`): FAIL (exit `101`, 1s)** —
  fails at `cargo metadata`: `no matching package named 'grass_linalg' found` in
  `https://github.com/SueHeir/grass.git?branch=main` (`required by package fem_q1 v0.1.0`).
  Pre-existing GRASS/FEM drift (`grass` `3e00781a` does not provide `grass_linalg`),
  not a FIELD regression.

### Status of previously reported GRASS schedule API drift

The earlier `dev-field-efvm-grass-schedule-api-drift` finding (15
`MeshScheduleSet`/`ScheduleSet` errors in `cfd_solver` plus `cfd_ibm` at
`dev_field_efvm` `da60f9e`) **does not reproduce** at current `main` revisions
(`field` `38503642`, `grass` `7eab1a6f` v0.1.2, `dev_field_efvm` `5a0d0155`):
both `field_efvm_solver` and `field_efvm_ibm` compile cleanly under
`--workspace --features mpi_backend`.

### Exact input revisions (2026-12-09)

- `field`: `385036427ab548872075613d5e056d1cb75e8749` (rebased onto `main`; `crates/` identical to `main` `38503642`)
- `grass`: `7eab1a6fba9e029e031ccebb324a19b23ab39b71`
- `soil`: `7316cc8bd9f1ad3573a7ac89b972689e46bd0bc0`
- `dev_field_efvm`: `5a0d015508938525adbb3b83981644dd7baddd37`
- `dev_field_fem`: `163890042e6501296a421f740f78aa5573bf9d87` (measured on `elizabeth-hpc`; `WITHHELD` on unauthenticated `mini-1`)
- `dev_soil_sph`: `ec462758ca5ead1b1373b8892662b0cdfb8f8187`
- `dev_couple_peri_cfd`: `8690a09d3859942ffe4a66ed8baac69e0a58cd07`
- `dev_couple_dem_cfd`: `6b35fc4430648a6d72d498d0c53be8f790d81324`
- `dev_couple_sph_cfd`: `099cce31408d92587d1f819d6167309a4e28501a`
- `dev_field_mr`: `WITHHELD` (private repo)
