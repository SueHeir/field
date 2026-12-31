# Downstream gate for `field_gmg`: base vs candidate

Measured 2026-12-09 with [`../downstream_gates.sh`](../downstream_gates.sh).
Every run used `dev_field_efvm` `ac0886d` (its `main`) with **every `field_*`
git dependency patched to the staged FIELD**. The script checks the redirect with
`cargo tree -i field_core` and finds exactly one `grass_mpi` in the graph. A
downstream failure counts against this branch only if the base does not have it
too, **on the same host**.

The candidate is the landing tree of branch `auto/cfd-field-gmg-poisson-substrate`
(identical to `auto/cfd-field-incomp-ns-gmg-les-crate@0d0446d`); the base is
`a83887d` (origin/main when this branch was cut and when it was gated).

## aarch64-apple-darwin (Apple M6 Mac minis, `mac-run`, rustc 1.100.1)

| step | base `a83887d`, macos-arm64-a | candidate, macos-arm64-b | attributable? |
|---|---|---|---|
| FIELD `cargo test --release` (workspace default-members) | exit 0, **276** passed, 0 failed | exit 0, **281** passed, 0 failed (+5 = `field_gmg` unit tests) | — (green) |
| `dev_field_efvm` `cargo build --workspace --release` | exit 0 | exit 0 | — (green) |
| `dev_field_efvm` `cargo test --workspace --release` | exit 101: **499** passed, **1** failed (`test_cfd::tests::cylinder_in_flow_is_stable_with_stagnation`, `crates/test_cfd/src/lib.rs:432`) | exit 101: **499** passed, **1** failed, same test, same line | **No**: the base fails identically |

## x86_64-unknown-linux-gnu (`linux-x86_64`, `qsub`, rustc 1.96.1)

| step | base `a83887d` | candidate | attributable? |
|---|---|---|---|
| FIELD `cargo test --release` (workspace default-members) | exit 0, **276** passed, 0 failed | exit 0, **281** passed, 0 failed | — (green) |
| `dev_field_efvm` `cargo build --workspace --release` | exit 0 | exit 0 | — (green) |
| `dev_field_efvm` `cargo test --workspace --release` | exit 101: **239** passed, **1** failed (`field_efvm_noneq::tests::axisym_sphere_freestream_and_short_shock_positivity`, `crates/field_efvm_noneq/src/lib.rs:628`, "src N drift: 1.04e-12") | exit 101: **239** passed, **1** failed, same test, same line, same drift value | **No**: the base fails identically |

On x86_64, `cargo test` stops at the first failing crate (`field_efvm_noneq`),
so only 239 of the tests ran there, on base and candidate alike. That is a
pre-existing x86_64-only `dev_field_efvm` failure: a conservation tolerance
tripped by roundoff. It passes on aarch64. FIELD does not cause it.

`dev_field_efvm`'s graph contains `field_amr`, `field_core`, `field_geom`,
`field_mesh_derive` and `field_p4est`. It does not contain `field_gmg`. This
branch adds `field_gmg` as a new leaf crate and changes no other FIELD crate, so
identical results are expected, and both hosts show them.

Logs: `base/` (aarch64, macos-arm64-a), `cand/` (aarch64, macos-arm64-b), `base_x86/` and
`cand_x86/` (linux-x86_64). Each holds `field_test.log`, `efvm_update.log`,
`efvm_build.log` and `efvm_test.log`. The re-run directories also hold
`gate.log`, the script's own summary output.
