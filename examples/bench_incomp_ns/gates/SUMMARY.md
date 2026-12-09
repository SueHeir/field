# Downstream gates for `field_incomp` (base vs candidate)

Measured 2026-12-09. Every gate was run twice, once at the base this branch
merges onto (`origin/main` `a83887d`) and once at the candidate. A failure
counts against this branch only if it is missing at the base.

| Gate | Host | Base `a83887d` | Candidate | Attributable to this branch? |
|---|---|---|---|---|
| FIELD `cargo test --release` (workspace default-members) | mini-1 / mini-2 (arm64, rustc 1.100.1) | exit 0, **276** passed, 0 failed | `c8aaac5`: exit 0, **283** passed, 0 failed (+7 = `field_incomp`'s 5 unit + 2 consumer tests) | — (green) |
| `dev_field_efvm` `ac0886d` `cargo test --workspace --release`, field_* **patched to the staged FIELD** (checked with `cargo tree -i field_core`; one `grass_mpi` in the graph) | mini-1 (base) / mini-2 (candidate) | exit 101: **458** passed, **1** failed (`test_cfd::tests::cylinder_in_flow_is_stable_with_stagnation`, `crates/test_cfd/src/lib.rs:432`) | `c8aaac5`: exit 101: **458** passed, **1** failed, the same test at the same line | **No**: identical at base |
| `dev_field_fem` `65a4b2b` `cargo test --workspace --release` (`fem_gate.sh`, GRASS branch `claude/project-thread-9mkpim` for `grass_linalg`) | elizabeth-hpc (x86_64, rustc 1.96.1) | exit 101: `fem_q1` E0308, two `grass_mpi` copies in the staged graph | `2fd29af`: exit 101, the same `^error` lines | **No**: identical at base. This is a staging limit: dev_field_fem needs a GRASS branch that FIELD's pinned GRASS rev does not match |

Logs: `efvm_base_a83887d.log`, `efvm_cand_c8aaac5.log`, `fem_base_a83887d.log`,
`fem_cand_2fd29af.log`. `2fd29af` and `c8aaac5` differ only in
`examples/bench_incomp_ns/downstream_gates.sh`, which the fem gate does not use.

`field_incomp` is a new leaf crate. It adds no API to, and changes no code in,
any existing FIELD crate, so no downstream build can resolve differently
because of it. The A/B above confirms that.
