# Migrating to `UniformMeshConfig::x_edges`

`UniformMeshConfig` gained a public field, `x_edges: Option<Vec<f64>>`, on
2026-12-05 (see `crates/field_core/src/uniform.rs`). This file exists for one
reason: **a new public field breaks every exhaustive struct literal**, in this
repo and in every sibling repo that builds a `UniformMeshConfig` without
`..Default::default()`. The fix is one line per site and changes nothing.

## What to do

Add `x_edges: None,` to the literal:

```rust
let cfg = UniformMeshConfig {
    nx, ny, nz, ng,
    bounds_lo: [0.0; 3],
    bounds_hi: [1.0; 3],
    x_edges: None,   // <- add this
    y_edges: None,
    z_edges: None,
};
```

`None` is exactly the old behaviour: x is uniform, `spacing(0, i)` returns the
same scalar for every `i`, and `cell_centroid` / `cell_volume` on a non-graded x
axis are **bitwise** what they were before the field existed (`field_core`'s
`a_non_graded_x_axis_is_bitwise_what_it_was_before_x_edges_existed` asserts that
with `==`, across four decompositions). There is nothing to re-validate.

Literals that already use `..Default::default()` need no change at all.

## Who needs it

Counted with `grep -rn '^\s*y_edges:' --include='*.rs'` on 2026-12-05, in the
sibling checkouts under `~/projects`:

| repo | exhaustive literals |
|---|---|
| `dev_field_efvm` | 14 |
| `dev_couple_dem_cfd` | 4 |
| `dev_couple_sph_cfd` | 2 |
| `dev_field_fem` | 1 |
| `dev_couple_matrix` | 1 |

`DOWNSTREAM-x_edges.patch`, next to this file, is the mechanical patch for
`dev_field_efvm` (14 hunks, 14 added lines, nothing else). It was generated from
the scratch tree used to prove that tier still builds, so it is the patch that
was actually tested, not a sketch. Apply with:

```sh
cd ~/projects/dev_field_efvm
patch -p1 < ~/projects/field/crates/field_core/DOWNSTREAM-x_edges.patch
```

The other four repos are a `grep` away and are carried as follow-on goals,
because they are other repositories' PRs rather than this one's.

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
