# `bench_coupling_mpi`

Multi-rank MPI parity gate for the **reduced** partitioned-coupling
accelerators in `field_transfer::coupling`:
`CouplingAccelerator::accelerate_reduced(&dyn IdentityReduction, ..)` on
`AitkenAccelerator` and `IqnIlsAccelerator`, plus `residual_l2_reduced` /
`relative_residual_l2_reduced`.

**Evidence tier:** verification (code-to-code parity against the serial
algorithm, plus code-to-closed-form). No physics is validated here.

## The defect

On a coupling interface that is itself partitioned across MPI ranks, each rank
holds only its slice of `x_k` / `x_tilde`. Before this change Aitken's secant
ratio `-omega r_{k-1}^T dr / dr^T dr` and every inner product inside IQN-ILS's
QR2-filtered Gram–Schmidt and least-squares solve were formed from the rank's
own slice. Each rank therefore stepped a **different** fixed-point map: the
coupled iterate was not the serial one, and ranks could disagree on QR filter
decisions or on convergence (which, in a loop whose control flow feeds the
next collective, is a deadlock). `accelerate_reduced` all-reduces every inner
product before it is used; `accelerate` is now exactly
`accelerate_reduced(&SerialReduction, ..)`.

## The problem

Interface of `N = 4096` DOFs, split into contiguous slices of deliberately
unequal size (rank `r` of `p` owns a share weighted `r + 1`). Fixed-point map

    H(x) = D x + u (v^T x) + b(t)

with `D_i = -2 - 0.5 sin(0.7 i)` (all eigenvalues of the diagonal part in
`[-2.6, -1.4]`, so unrelaxed iteration diverges — the strong added-mass FSI
regime), plus a rank-one term `u v^T` that couples every DOF to every other, so
evaluating `H` needs an all-reduce, as a real distributed interface does.
Three time windows with different `b(t)` exercise IQN-ILS's time-window reuse.
Converged when `relative_residual_l2_reduced < 1e-10`, cap 200 iterations.

## References (independent of the code under test)

1. **The serial algorithm** — every rank also runs the whole interface
   in-process with `SerialReduction` (bit-identical to the pre-change
   `accelerate`, verified below) and compares its own slice.
2. **The closed-form fixed point** `x = (I - D - u v^T)^{-1} b` by
   Sherman–Morrison.

## Pass bands (stated in `sweep.py`) and results

Run: `python3 examples/bench_coupling_mpi/sweep.py` on `mini-2`
(Apple M6, arm64-Darwin, OpenMPI 5.0.11), 2026-12-09, at 1, 2, 3, 4 ranks.
All quantities relative to `max |x_exact|`.

| quantity | band | measured (1 / 2 / 3 / 4 ranks) |
|---|---|---|
| Aitken `parity_rel` (vs serial) | ≤ 1e-12; `== 0` at 1 rank | 0 / 2.3e-15 / 1.7e-15 / 3.4e-15 |
| IQN-ILS `parity_rel` | ≤ 1e-12; `== 0` at 1 rank | 0 / 2.1e-13 / 1.5e-13 / 2.1e-13 |
| Aitken `exact_rel` (vs closed form) | ≤ 1e-8 | 8.4e-11 at every rank count |
| IQN-ILS `exact_rel` | ≤ 1e-8 | 1.6e-11 at every rank count |
| iterations per window | == serial | Aitken 18,19,19; IQN-ILS 13,11,12 — all ranks |
| IQN-ILS QR rank, every iteration | == serial | match at every rank count |
| Aitken first-secant `omega` per window (rel) | ≤ 1e-12 | 0 / 2.0e-15 / 2.0e-15 / 2.9e-15 |
| ranks' reduced verdicts (`spread`) | == 0 | 0 |
| **negative control**: unreduced `accelerate` on > 1 rank | must differ (parity > 1e-9 **or** iteration counts differ) | caught at 2, 3, 4 ranks (table below) |

Negative control, the pre-change behaviour (each rank's own inner products):

| ranks | Aitken iters | Aitken first-`omega` dev | IQN-ILS iters | IQN-ILS parity_rel |
|---|---|---|---|---|
| 2 | 75,179,153 | 1.0 | 15,22,**200 (cap)** | 2.2e-4 |
| 3 | 70,136,170 | 1.5 | 17,**200,200** | 1.8e-4 |
| 4 | 23,94,102 | 2.8 | 16,**200,200** | 1.1e-5 |

The unreduced IQN-ILS fails to converge in two of three windows. The unreduced
Aitken does still converge (to the same fixed point, since `H` and the
convergence test are reduced), but takes 1.3–9.4× the iterations, with an O(1)
wrong `omega`.

![parity plot](plots/coupling_mpi.svg)

## Serial path is unchanged, bit for bit

A throwaway harness (not committed) ran Aitken and IQN-ILS
(`time_windows_reused = 2`, `max_used_iterations = 15`, so time-window reuse and the cap are both
exercised) for 4 windows × 40 iterations on a 40-DOF version of this map through
`accelerate` and `relative_residual_l2`, FNV-hashing the bits of every iterate
and residual. Built from `origin/main` `67b8701` and from this branch on
`elizabeth-hpc` (x86_64), both printed `HASH a6c78d6a05938be6`.

## Also gated without a launcher

`crates/field_transfer/tests/coupling_reduction.rs` runs the same parity
checks on 1–4 in-process "ranks" (threads sharing a deterministic
`IdentityReduction`), including a rank that owns **zero** interface DOFs,
IQN-ILS QR-rank history equality, the negative control, and the refusal of the
default `accelerate_reduced` on more than one rank. It runs under plain
`cargo test`.

## Clippy and downstream consumers (2026-12-09)

- **Cold-cache** `cargo clippy --workspace --all-targets --keep-going -- -D warnings`
  on `elizabeth-hpc` (x86_64, clippy 0.1.96, fresh `CARGO_TARGET_DIR`, no
  sccache): this branch's **only** error is
  `crates/field_core/tests/face_accumulation_order.rs:670`
  (`needless_range_loop`). The same cold run on an `origin/main` `67b8701`
  export fails with that exact error, so it is pre-existing and this branch adds
  no lints. (A first run did catch two lints in this branch's new code; both
  are fixed.)
- `mini-2` (arm64, clippy 0.1.100): the workspace run stops on a
  separate, pre-existing `crates/field_geom/src/bvh.rs:568` lint (`field_geom`
  is untouched here), which blocks the crates that depend on it.
  `cargo clippy -p field_transfer -p bench_coupling_mpi --all-targets --no-deps
  -- -D warnings` there: exit 0.
- `cargo test --release --workspace` (`elizabeth-hpc`): exit 0.
- `.github/scripts/check_downstream_matrix.sh` on `mini-1` against this branch:
  `dev_field_efvm` (`--workspace --features mpi_backend`), `dev_couple_dem_cfd`,
  `dev_couple_sph_cfd` build **PASS**; `dev_field_fem` WITHHELD (clone failed
  on the Mac), `dev_field_mr` WITHHELD (private). `dev_field_efvm`'s
  `Cargo.lock` contains no `field_transfer`, and this branch leaves every crate
  it does compile (`field_core`, `field_amr`, `field_p4est`, `field_geom`,
  `field_mesh_derive`) byte-identical to `origin/main`, so its gates cannot change.

## Where this test is weak

- **One synthetic linear map.** `H` is linear with a diagonal-plus-rank-one
  Jacobian. A nonlinear map or a real partitioned FSI/CHT pair would exercise
  the same reductions, but this bench does not.
- **The band on Aitken's `omega` was revised after the first run.** The band
  first stated was "whole `omega` history ≤ 1e-10 relative to serial". It
  failed: measured 1.8e-5 – 2.9e-5 at 2–4 ranks while the iterates agreed to
  3e-15. Aitken's `omega` is a recursive product of secant ratios whose
  round-off grows like `|x| / |r|` as the residual falls, so late in a window it
  depends on summation order even in serial, and it multiplies a residual of
  size ~`TOL` there. Gating only iterations with residual > 1e-6 still
  measured 4e-8 – 9e-8. The band was therefore moved to the **first secant
  update of each window**, computed from O(1) residuals, at 1e-12 (measured
  ≤ 2.9e-15; the unreduced control misses by 1.0–2.8). The whole history is
  still printed as `omega_dev_all` but not gated. The iterate parity band
  (1e-12) was not changed.
- **Iteration-count equality** relies on no residual landing within round-off
  of `TOL`. True here; a different problem could, legitimately, differ by one
  iteration.
- **Collective count.** The reduced IQN-ILS uses one scalar all-reduce per
  Gram–Schmidt coefficient — `O(m^2)` per iteration for `m` retained columns,
  as the serial MGS forms them. That is correct but not latency-optimal; a
  batched (vector all-reduce) classical Gram–Schmidt would need a vector
  reduction in `IdentityReduction` and would change serial round-off. No
  timing is claimed (the `wall_s` field is informational, on `mini-2`).
- Contiguous slices only. Interface ownership in a real consumer is arbitrary;
  the reductions do not depend on ordering, but no permuted layout is run.
- Up to 4 ranks, oversubscription-free on a 12-core Mac.

## Running

```sh
python3 examples/bench_coupling_mpi/sweep.py
mpirun -np 4 target/release/bench_coupling_mpi --n 4096
```
