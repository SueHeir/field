# Migrating to `UniformMeshConfig::x_edges`

`UniformMeshConfig` gained a public field, `x_edges: Option<Vec<f64>>`, on
2026-12-05 (see `crates/field_core/src/uniform.rs`). This file exists for one
reason: **a new public field breaks every exhaustive struct literal**, in this
repo and in every sibling repo that builds a `UniformMeshConfig` without
`..Default::default()`. The fix is one edit per site and changes nothing.

> **Updated 2026-12-05.** Of the 41 `UniformMeshConfig` literals in this repo,
> 36 now end with `..Default::default()` and 3 more with another base
> (`..cfg()`, `..base.clone()`), so a *further* axis or knob added to this struct
> is no longer a source-breaking change inside `field`. The recommended
> downstream migration changed with them: use `..Default::default()`, not a
> per-axis `x_edges: None,`. The pre-generated `DOWNSTREAM-x_edges.patch` that
> did the latter has been deleted — it encoded the version of the fix that
> breaks again next time, and it was a diff against another repository's source
> carried inside this one.
>
> Section "Why the field could not be added without breaking them" below is kept
> for the record and is the thing that is now *fixed*: it could not be added
> without breaking them **because the literals were exhaustive**, which is no
> longer true here.

## What to do

**Use `..Default::default()`.** `UniformMeshConfig` implements `Default`, so a
literal that ends with the functional-update syntax is immune to this breakage
and to the next one:

```rust
let cfg = UniformMeshConfig {
    nx, ny, nz, ng,
    bounds_lo: [0.0; 3],
    bounds_hi: [1.0; 3],
    ..Default::default()      // <- not `x_edges: None, y_edges: None, z_edges: None,`
};
```

Grading one axis is the same shape — name the axis you grade, default the rest:

```rust
let cfg = UniformMeshConfig {
    nx, ny, nz, ng,
    bounds_lo: [0.0; 3],
    bounds_hi: [1.0; 3],
    y_edges: Some(UniformMeshConfig::geometric_edges(ny, 0.0, 1.0, 1.12)),
    ..Default::default()
};
```

The default is exactly the old behaviour on every axis it covers: the axis is
uniform, `spacing(a, i)` returns the same scalar for every `i`, and
`cell_centroid` / `cell_volume` on a non-graded x axis are **bitwise** what they
were before the field existed (`field_core`'s
`a_non_graded_x_axis_is_bitwise_what_it_was_before_x_edges_existed` asserts that
with `==`, across four decompositions). There is nothing to re-validate.

Note the two fields the default *does* set to something other than zero —
`ng: 2` and `bounds_hi: [1.0; 3]`, with `nx = ny = nz = 1`. Those are a
plausible starting grid, not a neutral element, so keep every field your mesh
actually depends on explicit and let `..Default::default()` cover only the ones
you were passing `None` to. That is what the literals in this repo do.

**Two literals are deliberately still exhaustive**, and should stay that way:
`coarsen_config` in `crates/field_core/src/hierarchy.rs` and `coarsen_n_times`
in `examples/bench_conduction_transient/main.rs`. Both *transform* a config into
a coarser one, so every axis has to be decimated explicitly; defaulting a field
there would silently drop a grading on the new axis instead of coarsening it,
and the `E0063` is exactly the review the next axis deserves. The rule is:
**update syntax where a field means "I do not use this", exhaustive where
leaving a field out would be a bug.**

### The mechanical edit

Every in-repo literal was migrated on 2026-12-05 by deleting the `None` edge
lines and appending the update syntax. For a sibling repo that has not got
`x_edges` in its literals yet, the whole migration is:

```sh
# from the repo root; collapses the two-line `y_edges: None, z_edges: None,`
# tail that predates x_edges into `..Default::default()`
python3 - <<'EOF'
import re, pathlib
pat = re.compile(r"^([ \t]*)y_edges: None,\n[ \t]*z_edges: None,\n", re.M)
for p in pathlib.Path(".").rglob("*.rs"):
    if "target" in p.parts: continue
    s = p.read_text(); s2, n = pat.subn(r"\1..Default::default()\n", s)
    if n: p.write_text(s2); print(p, n)
EOF
cargo check --workspace --all-targets
```

Adding `x_edges: None,` instead also compiles, and that is what
`DOWNSTREAM-x_edges.patch` (deleted 2026-12-05) did. Do not do that: it leaves
the literal exhaustive, so the *next* field added to `UniformMeshConfig` breaks
it again, which is the whole defect this file exists to describe.

## Who needs it

Counted with `grep -rn '^\s*y_edges:' --include='*.rs'` on 2026-12-05, in the
sibling checkouts under `~/projects`:

| repo | exhaustive literals | state on 2026-12-05 |
|---|---|---|
| `dev_field_efvm` | 14 | **not migrated** — see below |
| `dev_couple_dem_cfd` | 4 | not migrated |
| `dev_couple_sph_cfd` | 2 | not migrated |
| `dev_field_fem` | 1 | not migrated |
| `dev_couple_matrix` | 1 | not migrated |

`dev_field_efvm` path-depends on this tree (`field_core = { path =
"../field/crates/field_core" }`), so its build is **red against `field` `main`
until that repo lands its own 14-line commit**. Measured on `linux-x86_64` on
2026-12-05, `dev_field_efvm` `da60f9e` against `field` `dbff790` in a scratch
graft: `cargo check --workspace --all-targets` exits **101**, three `E0063`s
reported (`crates/cfd_output/src/lib.rs:169`, `crates/cfd_solver/src/tests.rs:14`
and `:263`) before cargo stopped. With the `..Default::default()` migration above
applied to all 14 sites and nothing else changed, the same command exits **0**.

**Update 2026-12-09.** `dev_field_efvm` `main` (`5a0d015`) has since landed
its own migration, in the per-axis `x_edges: None,` form. Measured on
`linux-x86_64` (queue job **11244**, `P4EST_PREFIX=$HOME/.local/p4est-validation`,
GRASS `3e00781`): a pristine `git archive` of `dev_field_efvm` `5a0d015` against
this tree, with `DOWNSTREAM-x_edges.patch` absent, through
`.github/scripts/check_efvm_downstream.sh --workspace --cargo-arg --all-targets`,
exits **0** (`Downstream EFVM check passed`). So it builds today with no patch;
its literals are still exhaustive, so the *next* field will break them again
until they move to `..Default::default()` (FOLLOWUP in that repo).

That migration is a `dev_field_efvm` pull request, not this repo's: `field`
carrying a diff against another repository's source was the workaround, and it
is what `DOWNSTREAM-x_edges.patch` was. The recipe above replaces it.

## Why the field could not be added without breaking them

`UniformMeshConfig` is `#[derive(Deserialize)]` with `#[serde(default)]`, so TOML
users were never affected — only Rust struct literals. Marking the struct
`#[non_exhaustive]` would break those same literals (and more loudly), and
leaving x uniform was the thing being fixed: x is the axis a plume impinging
normal to a surface grades on, and before this change such a case had to be set
up transposed onto y or z.

## Verifying downstream yourself

The two sibling repos pull GRASS differently — `field` takes it by git
(`branch = "main"`), `dev_field_efvm` by `path = "../grass/..."` — so a naive
scratch graft puts **two copies of `grass_scheduler`** in the dependency graph
and every `impl ScheduleSet` fails to match with errors that have nothing to do
with this change. Repoint `field`'s `[workspace.dependencies]` grass entries at
the sibling path (the recipe `field/Cargo.toml` already documents for local
GRASS development) so only one copy is in the graph.

## What was proved before this landed

Everything below was run on 2026-12-05 on the commit that introduced `x_edges`,
side by side with the same command on its parent (`origin/main` at `2d9e56c`,
extracted with `git archive` into a scratch tree so both halves ran on the same
host with the same toolchain).

**Host A:** linux-x86_64, x86_64 Linux, `cargo 1.96.1`.
**Host B:** macos-arm64-a, Apple M6, `aarch64-apple-darwin`, current stable.

### Nothing that existed moved

| check (Host A) | `origin/main` | with `x_edges` |
|---|---|---|
| `cargo test --release` | 143 passed, 0 failed | 156 passed, 0 failed |
| test names present | 130 | 141 — a superset; **none removed** |
| all printed numbers from the suite (`-- --nocapture`) | 37 numeric lines | 40 — the same 37, plus 2 `XGRADED` lines from a new test and 1 new doctest |
| `cargo clippy --all-targets -- -D warnings` | 27 errors | 27 errors, same classes, same sites (all pre-existing, all in `examples/bench_conduction_transient`) |
| `python3 tools/registry.py check` | OK | OK (12 dirs, 12 fragments, 11 gates, INDEX.md fresh) |

The printed-number comparison normalises two things that are not results: the
pid and `line:col` in `#[should_panic]` panic locations, and doctest line numbers
— both shift because the file grew. Nothing else was normalised.

Example binaries, run from both trees on Host A, stdout compared byte for byte:

| binary | result |
|---|---|
| `bench_hierarchy_restrict` | identical, 97 lines |
| `bench_mesh_identities serial` | identical, 29 lines |
| `bench_mesh_operators {uniform,graded,forest} 16`, `{uniform,graded} 32` | every number identical; only `build_secs=` and `DONE … secs=` differ |
| `matrixfree_laplacian` | identical |
| `bench_stretched_ghost_geometry geom config.toml` | identical, 10 `GEOM` rows (y/z-graded ghost band at `ng` = 1, 2, 3 × three grading ratios) |
| `bench_halo_partition {halo,amr,advect} --stretch-y` | identical |

Under `mpirun`, same host, after dropping OpenMPI's `btl_tcp_proc` interface
warnings (which carry the job id):

| run | ranks | result |
|---|---|---|
| `bench_stretched_ghost_geometry geom` | 1, 2, 4 | identical |
| `bench_stretched_ghost_geometry geom --decomp 2,1,1` and `1,2,1` | 2 | identical |
| `bench_mesh_identities mpi` | 1, 2 | identical |
| `bench_halo_partition halo --stretch-y` | 2 | identical |

`2,1,1` is the one that matters most: it splits **x**, so it is the ghost band
reading the new per-cell `dx_arr`/`x_arr` on a *non-graded* x axis.

### The new axis is gated

In `field_core`, with the bands stated in each test:

- `a_non_graded_x_axis_is_bitwise_what_it_was_before_x_edges_existed` — the
  pre-change closed form, asserted with `==`, over three grids × four
  decompositions × every raw index including ghosts.
- `a_graded_x_axis_reproduces_the_closed_form_grading_law` — widths sum to the
  extent, every interior width ratio is the requested `r`, and `w_0` matches
  `L(r-1)/(r^n-1)`.
- `a_graded_x_cells_volume_and_centroid_come_from_the_edge_array` and
  `a_graded_x_mesh_closes_the_two_face_identities_cell_by_cell` — per-cell
  volume against the edge array, and the two face closures (`Σ n = 0`,
  `Σ x_a n_a = V`) cell by cell, plus the six boundary-plane areas.
- `an_x_graded_ghost_band_is_bitwise_the_owners_geometry` and
  `an_x_graded_ghost_equals_its_owner_bitwise_at_one_and_two_ranks` — a ghost
  with an owner is `==` the owner's value, at 1, 2 and 4 ranks.
- `an_x_graded_periodic_run_is_bitwise_partition_invariant` — 12 steps of a
  fully periodic 27-point relaxation give the same 64-bit digest at every shape
  as serially, with a non-vacuity check that grading x changed the field at all.
- `locate_brackets_a_graded_x_axis`,
  `coarsening_decimates_x_edges_so_coarse_x_faces_are_a_subset_of_fine_ones`,
  `the_transfer_pair_is_conservative_and_adjoint_on_an_x_graded_ladder`.

### Downstream

Scratch graft, Host A, `dev_field_efvm`:

| | control (field `2d9e56c`, unpatched) | branch (field + `x_edges`, patch applied) |
|---|---|---|
| `cargo check --workspace --all-targets` | exit 0 | exit 0 |
| `cargo test --release --workspace` | 41 passed, 0 failed | 41 passed, 0 failed, **same 41 names** |
| printed numbers (`--nocapture --test-threads=1`) | 55 lines | identical |

That includes its two convergence suites (16.8 s and 36.9 s in release).

### Where this is weak

1. **`--workspace` is WITHHELD.** `cargo build/test --workspace` pulls in
   `field_p4est`, and there is no p4est install on linux-x86_64 or on either
   Mac, so the build script panics by design. `field_p4est` contains no
   `UniformMeshConfig` literal at all (`grep -rn UniformMeshConfig crates/field_p4est`
   is empty), so it cannot be source-broken by this field — but that is an
   argument, not a run. CI, which does provision p4est, is the gate.
2. **`cargo fmt --check` is red, before and after.** There is no `rustfmt.toml`
   in this repo and no fmt step in CI; `cargo fmt --check` reports 266 hunks
   across 30 files on `main` and 290 across the same 30 files here. The lines
   added by this change follow the surrounding ~100-column style rather than
   default rustfmt's narrower call-argument heuristic, as the rest of each file
   does. No new file became red.
3. **One extra clippy lint on the Macs only.** `cargo clippy --all-targets -D
   warnings` on macos-arm64-a/macos-arm64-b (Rust 1.100) fails on
   `clippy::manual_slice_fill` at `crates/field_core/src/operator.rs:191`. That
   code is byte-identical on `origin/main` and the lint does not exist in
   1.96.1, so it is a toolchain difference, not a regression — and it is not
   fixed here because it is outside this change.
4. **No monotonicity validation on any axis.** A hand-built `x_edges` that is
   non-monotone, or has a zero-width cell, produces negative or zero volumes
   with no error raised. This is pre-existing for `y_edges`/`z_edges` and is
   carried as a follow-on, not fixed here.
5. **No physics runs on an x-graded mesh yet.** Every check above is geometric
   or a transfer identity. A graded x axis changes the truncation error of every
   flux stencil above it; the order-of-accuracy study for that belongs in
   `dev_field_efvm` and does not exist. The claim here is "the geometry is
   right", not "a solver is right on it".
