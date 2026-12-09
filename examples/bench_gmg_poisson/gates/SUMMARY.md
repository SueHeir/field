# Downstream gate for `field_gmg`: base vs candidate

Measured 2026-12-09 with [`../downstream_gates.sh`](../downstream_gates.sh) on
Apple M6 Mac minis (`mac-run`, rustc 1.100.1). Both runs used `dev_field_efvm`
`ac0886d` (its `main`) with **every `field_*` git dependency patched to the
staged FIELD**. The script checks the redirect with `cargo tree -i field_core`
and finds exactly one `grass_mpi` in the graph. A downstream failure counts
against this branch only if the base does not have it too.

| step | base `a83887d` (origin/main), mini-1 | candidate (this branch's tree, variable-coefficient `field_gmg`), mini-2 | attributable? |
|---|---|---|---|
| FIELD `cargo test --release` (workspace default-members) | exit 0, **276** passed, 0 failed | exit 0, **281** passed, 0 failed (+5 = `field_gmg` unit tests) | — (green) |
| `dev_field_efvm` `cargo build --workspace --release` | exit 0 | exit 0 | — (green) |
| `dev_field_efvm` `cargo test --workspace --release` | exit 101: **499** passed, **1** failed (`test_cfd::tests::cylinder_in_flow_is_stable_with_stagnation`, `crates/test_cfd/src/lib.rs:432`) | exit 101: **499** passed, **1** failed, same test, same line | **No**: the base fails identically |

`dev_field_efvm`'s graph contains `field_amr`, `field_core`, `field_geom`,
`field_mesh_derive` and `field_p4est`. It does not contain `field_gmg`. This
branch adds `field_gmg` as a new leaf crate and changes no other FIELD crate, so
the identical result is what you would expect. The run confirms it.

Logs: `base/` and `cand/` (`field_test.log`, `efvm_update.log`, `efvm_build.log`,
`efvm_test.log`).
