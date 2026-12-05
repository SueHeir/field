# `bench_multigrid_vcycle` — measured results

The design, the citation chain and the honest weaknesses are in
[`README.md`](README.md). This file is what was actually run, on what, and what
came out.

**Verdict in one line: the rank-invariance gate PASSES bitwise; the convergence
factor MISSES its pre-registered band on all 48 cases of the main matrix, but
MEETS it on 6 of the 24 cases of the Jacobi-weight arm — every uniform + bilinear
case at Briggs' own two-dimensional weight — and the shape of what passes and what
does not identifies `MeshHierarchy::prolong` as the cause.**

The two sentences that matter:

1. **FIELD's V-cycle machinery can reach a published convergence factor.** With
   the control prolongation and Briggs' two-dimensional Jacobi weight (`ω = 4/5`,
   his Exercise 8(c), p. 70), the uniform ladder meets Table 4.2 outright:
   `rho_table = 0.3087` against a band of `0.35` at V(1,1) and `0.1844` against
   `0.24` at V(2,1), at **all three level counts**. So the cycle, the
   restriction, the halo exchange, the coarse solve and the recursion are right.
2. **`MeshHierarchy::prolong` is the limit, and the relaxation weight is not the
   excuse.** With the substrate's piecewise-constant prolongation the same cycle
   misses at *both* of the text's weights, diverges with damped Jacobi, and keeps
   degrading with every level added at both weights.

No band was widened. The Briggs bands in `src/main.rs` are exactly the four
numbers transcribed from Table 4.2 (p. 67) and the asymptotic ceiling is exactly
`1.75 ×` them, with `1.75 = 0.07/0.04` from the text's own two numbers for the
same scheme. Each missed case is instead held at a **two-sided post-hoc pin**
(`KNOWN_MISSES` in `sweep.py`, ±20%) so that this directory's gate goes red on a
regression *and* on a fix rather than being permanently red.

## Provenance

| | |
|---|---|
| hosts | `elizabeth-hpc` (x86-64, Linux, `build` queue) and both Mac minis (aarch64, macOS, via `mac-run`). The committed `results_aarch64/` is **`Elizabeths-Mac-Mini-2`** (`mini-2`), measured on the merged tree; `Elizabeths-Mac-Mini` (`mini-1`) ran the same matrix pre-merge and agreed on every field but `host` and `wall_secs`. Three machines, two architectures — see *Re-verification on the merged tree*. |
| toolchain | cargo 1.96.1 / rustc 1.96.1 (31fca3adb 2026-06-26) on elizabeth-hpc; current stable on the Macs |
| date | 2026-12-05 |
| branch | `auto/cfd-field-multigrid-vcycle-gate`, merged with `origin/main` `80dbaaf` (re-verified on that merge: see *Re-verification on the merged tree* below) |
| command | `bash examples/bench_multigrid_vcycle/run_all.sh` on each host |
| resolution | 64 × 64 × 1, `ng = 1`, `HaloTopology::Full26`, `HaloPeriodicity::NONE` |
| stretched ladder | y axis geometric, fixed total `h_max/h_min = 4` |
| coarse solve | 200 relaxation sweeps (fixed, not residual-triggered) |
| cycle cap | 40 V-cycles, 120 s wall clock; **no case hit either** |
| cases | 48 factor + 24 Jacobi-weight + 24 rank (8 arms × 1/2/4 ranks), one JSON each in `results/` (x86-64) and `results_aarch64/` (aarch64) |
| Jacobi weight | `ω = 2/3` (Briggs p. 21, the 1-D optimum) over the main matrix; `ω = 4/5` (his Exercise 8(c), p. 70, the 2-D optimum) over the Jacobi part of it |

Unit tests, same run: `bench_multigrid_vcycle` **11 passed, 0 failed**;
`matrixfree_laplacian` **4 passed, 0 failed**.

### Re-verification on the merged tree

`origin/main` moved to `80dbaaf` after the matrix above was measured, adding a
public `UniformMeshConfig::x_edges` field. Every `UniformMeshConfig` literal in
this benchmark and in `matrixfree_laplacian` gained `x_edges: None` — which
`field_core`'s own
`a_non_graded_x_axis_is_bitwise_what_it_was_before_x_edges_existed` asserts is
bitwise the previous behaviour — and the whole x86-64 matrix was then re-run on
`elizabeth-hpc` (queue job 8097):

* `run_all.sh` exit 0; 11 + 4 unit tests, 0 failed;
* `CHECKS PASSED WITH 66 PINNED BAND MISSES: 48 factor cases, 24 omega-arm cases,
  8 rank arms, 96 cross-host comparisons`;
* `at omega = 4/5: 6 of 24 Jacobi cases met the band (at omega = 2/3: 0 of 24)`;
* the four committed SVGs **byte-identical**; exactly one key — `wall_secs` —
  changed in all 96 committed `results/*.json`;
* and the cross-host gate against the committed `results_aarch64/` still passes
  at `CROSS_HOST_RTOL = 0.0`, which is itself the proof that the merge moved no
  number: the post-merge x86-64 run reproduces the pre-merge aarch64 set exactly.

**The aarch64 set was then re-measured post-merge too, on a third machine.**
Both Macs were at or over their 4-slot limit with other fleet jobs for most of
this window; `mac-run --host auto --wait 3600` held the request and took the
first slot that opened, which was on **`Elizabeths-Mac-Mini-2`** (`mini-2`):
`run_all.sh` exit 0, 10 s wall, same 11 + 4 unit tests, same 66 pinned misses,
same 6 band passes, same 8 rank arms. The committed `results_aarch64/` is now
that run, and it differs from the pre-merge `mini-1` set it replaced in exactly
**two** keys — `host` and `wall_secs`. Every residual history, every
`partition_digest`, every iterate sum, every factor, every window boundary,
every verdict and every model-problem error is byte-for-byte what `mini-1`
produced before the merge.

So the agreement now spans **three machines and two architectures**:
`elizabeth-hpc` (x86-64, post-merge), `mini-1` (aarch64, pre-merge) and `mini-2`
(aarch64, post-merge), all identical on every physical field. The committed
cross-host gate compares the first and the last:

```
CROSS-HOST AGREEMENT  (results/ x86-64 vs results_aarch64/ aarch64; every field but host, arch and wall_secs)
========================================================================
  results/ (this machine) vs results_aarch64/ (the other architecture)
  96 cases compared: elizabeth-hpc (x86_64) vs Elizabeths-Mac-Mini-2 (aarch64)
  worst relative disagreement on any numeric field: 0.000e+00 (exact equality everywhere)
```

Also on the merged tree, `elizabeth-hpc`: `cargo test --release` over field's
default members **181 passed, 0 failed, 9 ignored** (job 8125); clippy with
`-D warnings` over `bench_multigrid_vcycle`, `matrixfree_laplacian` and
`field_core` exit 0 (job 8120); `dev_field_efvm` built against this worktree
`BUILD_EXIT=0` with `validation/run.sh smoke` → `ALL VALIDATIONS PASSED`
`SMOKE_EXIT=0` (job 8106). `cargo test --release` did **not** compile on
`origin/main` `80dbaaf` itself — four exhaustive `UniformMeshConfig` literals
were left unmigrated there, proved with a clean `git archive origin/main` tree in
scratch (job 8107, exit 101) — and this branch adds the one prescribed
`x_edges: None` line to each.

### Second host

The whole matrix was rerun on both Apple-silicon Mac minis (aarch64, macOS,
current stable rust) via `mac-run`, exit 0 each time, 7–10 s wall, with the same
15 unit tests passing, the same 66 pinned misses, the same 6 band passes and the
same 8 rank arms.

**Three machines, two architectures.** `Elizabeths-Mac-Mini` (`mini-1`) ran the
matrix before this branch was merged with `origin/main` `80dbaaf`;
`Elizabeths-Mac-Mini-2` (`mini-2`) ran it after. The committed
`results_aarch64/` is **mini-2's post-merge run**, and it differs from the
mini-1 set it replaced in exactly two keys, `host` and `wall_secs` — so all
three machines agree on every physical field. The agreement statement below is
between `elizabeth-hpc` and `mini-2`, both on the merged tree.

**The two architectures agree to all 17 printed digits on every field.** Not
"within tolerance" — the committed JSON for a case differs between
`results/` (x86-64) and `results_aarch64/` (aarch64) in exactly three keys:
`host`, `arch` and `wall_secs`. Every residual history, every
`partition_digest`, every iterate sum, every factor, every window boundary,
every verdict and every model-problem error is identical. `sweep.py` gates this
(`gate_cross_host`) at `CROSS_HOST_RTOL = 0.0`, and prints what it compared so
the comparison cannot be misread:

```
CROSS-HOST AGREEMENT  (results/ x86-64 vs results_aarch64/ aarch64; every field but host, arch and wall_secs)
========================================================================
  results_aarch64/ (this machine) vs results/ (the other architecture)
  96 cases compared: Elizabeths-Mac-Mini (aarch64) vs elizabeth-hpc (x86_64)
  worst relative disagreement on any numeric field: 0.000e+00 (exact equality everywhere)
```

`sweep.py` chooses its *output* directory from `platform.machine()`, so an
aarch64 run writes `results_aarch64/` and cannot touch the x86-64 set. That
guard exists because the absence of it produced a false pass during development:
a `mac-run --pull .../results` put the Mac's JSONs into `results/`, and the next
comparison was aarch64-against-aarch64 — a determinism check wearing a
cross-host check's name. It passed, and it meant nothing. The numbers above are
from a run where the printed host names are different machines.

That is the expected outcome rather than a lucky one — the cycle is `+ - * /` on
f64 with no transcendental in the hot loop and rustc does not contract to FMA —
but it is worth gating, because it is also the cheapest possible detector for an
uninitialised read or an iteration-order dependence that happens to be stable on
one platform.

`mini-1` had been unusable earlier in this work (wedged launcher: every
non-system binary hung at `_dyld_start`, `mac-run --status` reported `BAD cargo
-V failed/hung`). It recovered, ran the matrix, and its numbers are what the
post-merge `mini-2` run reproduces exactly. That history is worth writing down
rather than quietly fixing the host name: an earlier version of this file said
there was no third host, and there is.

Which Mac ran the committed set was not chosen. Both minis were at or over their
4-slot limit with other fleet jobs for most of the merge-verification window, so
`mac-run --host auto --wait 3600` simply took the first slot that opened. That
is why the committed aarch64 host name changed between the pre- and post-merge
runs, and it is also why the `host` field is in `CROSS_HOST_EXEMPT`: the gate has
to be indifferent to which machine of a class produced the data, and the *other*
95 fields per case are what it actually compares.

## 1. Rank invariance — PASS

Gate: the same case at 1, 2 and 4 ranks reproduces the 1-rank iterate history to
round-off, compared on the per-cycle global iterate sum and the residual norm,
relative tolerance `1e-11`, over **every** cycle (not just the last). 4 levels,
V(1,1). The 4-rank grid `[2,2,1]` cuts the stretched y axis as well as x.

| geometry | smoother | prolongation | ranks | process grid | max rel diff, iterate sum | max rel diff, residual | all digests bitwise equal |
|---|---|---|---|---|---|---|---|
| stretched | jacobi | bilinear | 2 | 2x1x1 | 0.000e+00 | 1.821e-15 | yes |
| stretched | jacobi | bilinear | 4 | 2x2x1 | 0.000e+00 | 1.691e-15 | yes |
| stretched | jacobi | injection | 2 | 2x1x1 | 0.000e+00 | 2.393e-15 | yes |
| stretched | jacobi | injection | 4 | 2x2x1 | 0.000e+00 | 1.906e-15 | yes |
| stretched | rbgs | bilinear | 2 | 2x1x1 | 0.000e+00 | 1.680e-15 | yes |
| stretched | rbgs | bilinear | 4 | 2x2x1 | 0.000e+00 | 1.493e-15 | yes |
| stretched | rbgs | injection | 2 | 2x1x1 | 0.000e+00 | 2.537e-15 | yes |
| stretched | rbgs | injection | 4 | 2x2x1 | 0.000e+00 | 2.537e-15 | yes |
| uniform | jacobi | bilinear | 2 | 2x1x1 | 0.000e+00 | 2.528e-15 | yes |
| uniform | jacobi | bilinear | 4 | 2x2x1 | 0.000e+00 | 2.528e-15 | yes |
| uniform | jacobi | injection | 2 | 2x1x1 | 0.000e+00 | 1.793e-15 | yes |
| uniform | jacobi | injection | 4 | 2x2x1 | 0.000e+00 | 1.655e-15 | yes |
| uniform | rbgs | bilinear | 2 | 2x1x1 | 0.000e+00 | 2.108e-15 | yes |
| uniform | rbgs | bilinear | 4 | 2x2x1 | 0.000e+00 | 1.687e-15 | yes |
| uniform | rbgs | injection | 2 | 2x1x1 | 0.000e+00 | 1.339e-15 | yes |
| uniform | rbgs | injection | 4 | 2x2x1 | 0.000e+00 | 1.519e-15 | yes |

Every arm is exactly zero on the iterate sum and a few ULP on the residual norm
(MPI reorders the reduction), and **all 16 multi-rank arms also agreed bitwise on
every `partition_digest` iterate digest** — strictly stronger than the gate asks
for, and reported rather than required for exactly that reason.

This is the gate that matters most for the substrate: both smoothers are designed
to be exactly decomposition-independent (Jacobi reads only the previous iterate;
red-black Gauss–Seidel exchanges between colours and colours by *global* index
parity), and the result says the design holds in practice, including through the
bilinear control's Dirichlet ghost mirror, which is the one path that reads a
*diagonal* ghost and so depends on `Full26`.

## 2. Convergence factor — MISS on all 48 cases

#### `--prolong injection`

| geometry | levels | schedule | smoother | `rho_table` | band | `rho_asym` | band | window | model-problem L2 error | cycles to 1e-10 |
|---|---|---|---|---|---|---|---|---|---|---|
| stretched | 3 | V(1,1) | jacobi | **0.9208** | 0.35 | **1.6331** | 0.6125 | 9–40 | 9.997e+06 | >40 |
| stretched | 4 | V(1,1) | jacobi | **1.4534** | 0.35 | **2.6291** | 0.6125 | 5–40 | 2.334e+15 | >40 |
| stretched | 5 | V(1,1) | jacobi | **1.8507** | 0.35 | **3.1443** | 0.6125 | 4–40 | 4.823e+18 | >40 |
| uniform | 3 | V(1,1) | jacobi | **0.6929** | 0.35 | **1.0209** | 0.6125 | 7–40 | 1.538e-01 | >40 |
| uniform | 4 | V(1,1) | jacobi | **1.0613** | 0.35 | **1.5883** | 0.6125 | 6–40 | 7.799e+06 | >40 |
| uniform | 5 | V(1,1) | jacobi | **1.4150** | 0.35 | **2.1582** | 0.6125 | 7–40 | 1.400e+12 | >40 |
| stretched | 3 | V(2,1) | jacobi | **0.7398** | 0.24 | **1.2891** | 0.4200 | 9–40 | 6.082e+02 | >40 |
| stretched | 4 | V(2,1) | jacobi | **1.0702** | 0.24 | **1.9019** | 0.4200 | 5–40 | 4.457e+09 | >40 |
| stretched | 5 | V(2,1) | jacobi | **1.2832** | 0.24 | **2.1794** | 0.4200 | 4–40 | 1.467e+12 | >40 |
| uniform | 3 | V(2,1) | jacobi | **0.4401** | 0.24 | **0.6468** | 0.4200 | 5–40 | 2.565e-05 | >40 |
| uniform | 4 | V(2,1) | jacobi | **0.5990** | 0.24 | **0.9061** | 0.4200 | 5–40 | 9.108e-04 | >40 |
| uniform | 5 | V(2,1) | jacobi | **0.7135** | 0.24 | **1.1116** | 0.4200 | 7–40 | 2.896e+00 | >40 |
| stretched | 3 | V(1,1) | rbgs | **0.5206** | 0.06 | **0.8556** | 0.1050 | 6–40 | 9.258e-05 | >40 |
| stretched | 4 | V(1,1) | rbgs | **0.7021** | 0.06 | **1.1396** | 0.1050 | 5–40 | 1.354e+01 | >40 |
| stretched | 5 | V(1,1) | rbgs | **0.7855** | 0.06 | **1.2590** | 0.1050 | 4–40 | 8.982e+02 | >40 |
| uniform | 3 | V(1,1) | rbgs | **0.2040** | 0.06 | **0.2839** | 0.1050 | 5–26 | 2.565e-05 | 16 |
| uniform | 4 | V(1,1) | rbgs | **0.2535** | 0.06 | **0.3603** | 0.1050 | 4–32 | 2.565e-05 | 19 |
| uniform | 5 | V(1,1) | rbgs | **0.2806** | 0.06 | **0.4081** | 0.1050 | 4–36 | 2.565e-05 | 22 |
| stretched | 3 | V(2,1) | rbgs | **0.2784** | 0.04 | **0.4534** | 0.0700 | 6–39 | 4.417e-05 | 23 |
| stretched | 4 | V(2,1) | rbgs | **0.3392** | 0.04 | **0.5520** | 0.0700 | 5–40 | 4.417e-05 | 30 |
| stretched | 5 | V(2,1) | rbgs | **0.3604** | 0.04 | **0.5851** | 0.0700 | 5–40 | 4.417e-05 | 33 |
| uniform | 3 | V(2,1) | rbgs | **0.0798** | 0.04 | **0.1120** | 0.0700 | 5–15 | 2.565e-05 | 9 |
| uniform | 4 | V(2,1) | rbgs | **0.0941** | 0.04 | **0.1358** | 0.0700 | 4–16 | 2.565e-05 | 10 |
| uniform | 5 | V(2,1) | rbgs | **0.1012** | 0.04 | **0.1483** | 0.0700 | 4–17 | 2.565e-05 | 10 |

#### `--prolong bilinear`

| geometry | levels | schedule | smoother | `rho_table` | band | `rho_asym` | band | window | model-problem L2 error | cycles to 1e-10 |
|---|---|---|---|---|---|---|---|---|---|---|
| stretched | 3 | V(1,1) | jacobi | **0.5038** | 0.35 | **0.6957** | 0.6125 | 7–40 | 4.417e-05 | >40 |
| stretched | 4 | V(1,1) | jacobi | **0.5047** | 0.35 | **0.6956** | 0.6125 | 7–40 | 4.417e-05 | >40 |
| stretched | 5 | V(1,1) | jacobi | **0.5047** | 0.35 | **0.6956** | 0.6125 | 7–40 | 4.417e-05 | >40 |
| uniform | 3 | V(1,1) | jacobi | **0.3590** | 0.35 | **0.4269** | 0.6125 | 5–40 | 2.565e-05 | 25 |
| uniform | 4 | V(1,1) | jacobi | **0.3597** | 0.35 | **0.4272** | 0.6125 | 5–40 | 2.565e-05 | 25 |
| uniform | 5 | V(1,1) | jacobi | **0.3597** | 0.35 | **0.4275** | 0.6125 | 5–40 | 2.565e-05 | 25 |
| stretched | 3 | V(2,1) | jacobi | **0.4363** | 0.24 | **0.5890** | 0.4200 | 6–40 | 4.417e-05 | 37 |
| stretched | 4 | V(2,1) | jacobi | **0.4369** | 0.24 | **0.5889** | 0.4200 | 6–40 | 4.417e-05 | 37 |
| stretched | 5 | V(2,1) | jacobi | **0.4369** | 0.24 | **0.5889** | 0.4200 | 6–40 | 4.417e-05 | 37 |
| uniform | 3 | V(2,1) | jacobi | **0.2470** | 0.24 | **0.2825** | 0.4200 | 4–27 | 2.565e-05 | 17 |
| uniform | 4 | V(2,1) | jacobi | **0.2474** | 0.24 | **0.2836** | 0.4200 | 4–27 | 2.565e-05 | 17 |
| uniform | 5 | V(2,1) | jacobi | **0.2474** | 0.24 | **0.2848** | 0.4200 | 5–27 | 2.565e-05 | 17 |
| stretched | 3 | V(1,1) | rbgs | **0.2674** | 0.06 | **0.3316** | 0.1050 | 4–30 | 4.417e-05 | 18 |
| stretched | 4 | V(1,1) | rbgs | **0.2677** | 0.06 | **0.3317** | 0.1050 | 4–30 | 4.417e-05 | 18 |
| stretched | 5 | V(1,1) | rbgs | **0.2677** | 0.06 | **0.3317** | 0.1050 | 4–30 | 4.417e-05 | 18 |
| uniform | 3 | V(1,1) | rbgs | **0.0896** | 0.06 | **0.1428** | 0.1050 | 8–16 | 2.565e-05 | 10 |
| uniform | 4 | V(1,1) | rbgs | **0.0907** | 0.06 | **0.1471** | 0.1050 | 8–16 | 2.565e-05 | 10 |
| uniform | 5 | V(1,1) | rbgs | **0.0907** | 0.06 | **0.1471** | 0.1050 | 8–16 | 2.565e-05 | 10 |
| stretched | 3 | V(2,1) | rbgs | **0.1701** | 0.04 | **0.1944** | 0.0700 | 3–20 | 4.417e-05 | 13 |
| stretched | 4 | V(2,1) | rbgs | **0.1702** | 0.04 | **0.1945** | 0.0700 | 3–20 | 4.417e-05 | 13 |
| stretched | 5 | V(2,1) | rbgs | **0.1702** | 0.04 | **0.1945** | 0.0700 | 3–20 | 4.417e-05 | 13 |
| uniform | 3 | V(2,1) | rbgs | **0.0655** | 0.04 | **0.0960** | 0.0700 | 6–13 | 2.565e-05 | 8 |
| uniform | 4 | V(2,1) | rbgs | **0.0663** | 0.04 | **0.1001** | 0.0700 | 7–13 | 2.565e-05 | 8 |
| uniform | 5 | V(2,1) | rbgs | **0.0663** | 0.04 | **0.1001** | 0.0700 | 7–13 | 2.565e-05 | 8 |

### What the two tables say

**`MeshHierarchy::prolong` cannot carry a V-cycle on this operator.** It is
piecewise-constant injection, and Briggs' Table 4.2 has no column for an
interpolation that low — linear is the lowest he tabulates. Measured
consequences, not predictions:

* With **damped Jacobi** the cycle **diverges** (`rho_asym > 1`) at 4 and 5 levels
  on the uniform ladder and at *every* level count on the stretched one. The
  model-problem solve does not merely converge slowly, it blows up: the discrete
  L2 error reaches 1.5e−01, 7.8e+06, 1.4e+12 (uniform, 3/4/5 levels, V(1,1)) and
  1.0e+07, 2.3e+15, 4.8e+18 (stretched).
* With **red-black Gauss–Seidel** it survives on the uniform ladder but at 3–7×
  its band, and diverges on the stretched ladder at 4 and 5 levels.
* This is the same order of degradation the book's own **Injection *restriction***
  column shows — Jacobi 0.94 at V(1,1), 0.46 at V(2,1), RBGS divergent at all
  three schedules ("The dashes indicate divergent schemes"). FIELD has the dual
  defect (full-weighting restriction, injection prolongation) and gets a
  comparable penalty with the Jacobi/RBGS roles swapped.

**The cycle itself is right; the prolongation is the limit.** This is the
diagnostic, and it is why the control arm exists. With the bilinear control
prolongation, every arm's factor is **independent of the level count** to three
decimals:

| arm | 3 levels | 4 levels | 5 levels |
|---|---|---|---|
| uniform, Jacobi, V(1,1) | 0.4269 | 0.4272 | 0.4275 |
| uniform, RBGS, V(1,1) | 0.1428 | 0.1471 | 0.1471 |
| stretched, Jacobi, V(1,1) | 0.6957 | 0.6956 | 0.6956 |
| stretched, RBGS, V(1,1) | 0.3316 | 0.3317 | 0.3317 |

Level-count independence is the defining signature of a correct multigrid cycle:
adding a coarser level must not cost anything. With injection the factor instead
grows monotonically with every level added (uniform RBGS V(1,1): 0.284 → 0.360 →
0.408; uniform Jacobi V(1,1): 1.021 → 1.588 → 2.158). So the restriction, the
halo exchange, the smoothers, the coarse solve and the recursion are doing their
job, and the coarse-grid correction is being destroyed on the way back up.

**The bilinear arm's Jacobi near-miss was the relaxation weight, and §2b
settles it.** At `ω = 2/3` the uniform bilinear Jacobi cases miss `rho_table` by
2–3% (0.3590–0.3597 against 0.35; 0.2470–0.2474 against 0.24) while *passing* the
asymptotic ceiling. That 2–3% is exactly the size of gap a wrong smoothing weight
would open, and it is: at `ω = 4/5` — Briggs' own two-dimensional optimum — the
same six cases come in at 0.3087–0.3088 and 0.1844, **inside** the band. See §2b.

**The RBGS bilinear miss is still ambiguous, and that part does not have a
weight to blame.** RBGS has no relaxation parameter, and it misses by ~40% on the
uniform ladder (0.1428–0.1471 against 0.1050) and more on the stretched one. The
irreducible reason is in README weakness 5: Briggs' operators are
**vertex-centred** and `MeshHierarchy` is **cell-centred**, so the Full-Weighting
+ Linear column is the nearest reference and not an exact one. This benchmark
cannot separate "FIELD's cycle is worse than the book's" from "a cell-centred
discretisation of the same scheme is worse than a vertex-centred one"; closing
that needs a published cell-centred factor and is a FOLLOWUP. The Jacobi result
above makes the second reading more likely — a cell-centred cycle that reaches a
vertex-centred Jacobi band is not a broken cycle — but it does not prove it.

**The operator and the boundary condition are solving the right problem.** On
every arm that converges, the model-problem discrete L2 error is
`2.565e−05` (uniform) or `4.417e−05` (stretched), **independent of the smoother,
the schedule, the level count and the prolongation** — which is what it must be,
since all of them are solving the same discrete system. For reference, Briggs'
Table 4.1 reaches `6.44e−06` at n = 64; the factor ≈ 4 between that and
`2.565e−05` is consistent with the cell-centred-versus-vertex-centred
discretisation difference, and is *not* gated here because no like-for-like
published cell-centred number was available to gate it against.

## 2b. The Jacobi weight the text leaves open — 6 of 24 MEET the band

Briggs derives `ω = 2/3` on p. 21, for the **one-dimensional** model problem. His
Chapter 4 **Exercise 8(c), p. 70** redoes the same calculation in **two**
dimensions and gets `ω = 4/5` (*"the optimal smoothing factor is obtained with
ω = 4/5 and ... its value is μ = |G(±π, ±π)| = 0.6"*). Model problem (4.8) is
two-dimensional, and **the text never says which weight Table 4.2's Jacobi rows
used** — the only ω named near that experiment is the 2/3 of the 1-D illustration
on p. 61.

That is an input to the Jacobi band this benchmark cannot resolve from the
primary source, so it does not choose: the whole Jacobi matrix is run at both of
the text's own weights, against the same band, unwidened.

#### `--prolong bilinear`, damped Jacobi, both of the text's weights

| geometry | levels | schedule | `rho_table` ω=2/3 | `rho_table` ω=4/5 | band | `rho_asym` ω=2/3 | `rho_asym` ω=4/5 | band | ω=4/5 verdict |
|---|---|---|---|---|---|---|---|---|---|
| stretched | 3 | V(1,1) | 0.5038 | **0.4127** | 0.35 | 0.6957 | **0.6469** | 0.6125 | MISS |
| stretched | 4 | V(1,1) | 0.5047 | **0.4135** | 0.35 | 0.6956 | **0.6468** | 0.6125 | MISS |
| stretched | 5 | V(1,1) | 0.5047 | **0.4135** | 0.35 | 0.6956 | **0.6468** | 0.6125 | MISS |
| uniform | 3 | V(1,1) | 0.3590 | **0.3087** | 0.35 | 0.4269 | **0.3449** | 0.6125 | **PASS** |
| uniform | 4 | V(1,1) | 0.3597 | **0.3088** | 0.35 | 0.4272 | **0.3450** | 0.6125 | **PASS** |
| uniform | 5 | V(1,1) | 0.3597 | **0.3088** | 0.35 | 0.4275 | **0.3451** | 0.6125 | **PASS** |
| stretched | 3 | V(2,1) | 0.4363 | **0.3492** | 0.24 | 0.5890 | **0.5272** | 0.4200 | MISS |
| stretched | 4 | V(2,1) | 0.4369 | **0.3495** | 0.24 | 0.5889 | **0.5271** | 0.4200 | MISS |
| stretched | 5 | V(2,1) | 0.4369 | **0.3495** | 0.24 | 0.5889 | **0.5271** | 0.4200 | MISS |
| uniform | 3 | V(2,1) | 0.2470 | **0.1844** | 0.24 | 0.2825 | **0.2054** | 0.4200 | **PASS** |
| uniform | 4 | V(2,1) | 0.2474 | **0.1844** | 0.24 | 0.2836 | **0.2070** | 0.4200 | **PASS** |
| uniform | 5 | V(2,1) | 0.2474 | **0.1844** | 0.24 | 0.2848 | **0.2072** | 0.4200 | **PASS** |

#### `--prolong injection`, damped Jacobi, both of the text's weights

| geometry | levels | schedule | `rho_table` ω=2/3 | `rho_table` ω=4/5 | band | `rho_asym` ω=2/3 | `rho_asym` ω=4/5 | band | ω=4/5 verdict |
|---|---|---|---|---|---|---|---|---|---|
| stretched | 3 | V(1,1) | 0.9208 | **0.7392** | 0.35 | 1.6331 | **1.4674** | 0.6125 | MISS |
| stretched | 4 | V(1,1) | 1.4534 | **1.1287** | 0.35 | 2.6291 | **2.2507** | 0.6125 | MISS |
| stretched | 5 | V(1,1) | 1.8507 | **1.3874** | 0.35 | 3.1443 | **2.6153** | 0.6125 | MISS |
| uniform | 3 | V(1,1) | 0.6929 | **0.4653** | 0.35 | 1.0209 | **0.7840** | 0.6125 | MISS |
| uniform | 4 | V(1,1) | 1.0613 | **0.6632** | 0.35 | 1.5883 | **1.1374** | 0.6125 | MISS |
| uniform | 5 | V(1,1) | 1.4150 | **0.8199** | 0.35 | 2.1582 | **1.4457** | 0.6125 | MISS |
| stretched | 3 | V(2,1) | 0.7398 | **0.5770** | 0.24 | 1.2891 | **1.0973** | 0.4200 | MISS |
| stretched | 4 | V(2,1) | 1.0702 | **0.7860** | 0.24 | 1.9019 | **1.5478** | 0.4200 | MISS |
| stretched | 5 | V(2,1) | 1.2832 | **0.9111** | 0.24 | 2.1794 | **1.7435** | 0.4200 | MISS |
| uniform | 3 | V(2,1) | 0.4401 | **0.2775** | 0.24 | 0.6468 | **0.4554** | 0.4200 | MISS |
| uniform | 4 | V(2,1) | 0.5990 | **0.3521** | 0.24 | 0.9061 | **0.5974** | 0.4200 | MISS |
| uniform | 5 | V(2,1) | 0.7135 | **0.3967** | 0.24 | 1.1116 | **0.6964** | 0.4200 | MISS |

### What the weight arm says

* **The uniform + bilinear Jacobi cases MEET the band at `ω = 4/5`, 6 of 6** —
  both schedules, all three level counts, both verdicts (`rho_table` *and*
  `rho_asym`). This is the first arm of this benchmark to reach a published
  convergence factor, and it is the evidence that the 2–3% miss of those same
  cases at `ω = 2/3` was the weight rather than FIELD.
* **`ω = 4/5` is better on every one of the 24 cases**, with no exception —
  ratios 0.63 to 0.93 of the `ω = 2/3` factor. That is what the 2-D derivation
  predicts, so the arm is also a consistency check on the smoother itself.
* **The injection arm misses at both weights**, and misses by more as levels are
  added at both: uniform V(1,1), 3/4/5 levels, goes 0.784 → 1.137 → 1.446 at
  `ω = 4/5` just as it goes 1.021 → 1.588 → 2.158 at `ω = 2/3`. The weight moves
  the whole curve down and does not change its slope, so **the relaxation weight
  is excluded as the explanation for the injection miss.** The transfer pair is
  the cause either way.
* **The stretched ladder still misses with bilinear at `ω = 4/5`** — 0.6469
  against 0.6125 at V(1,1) (a 5.6% miss) and 0.5272 against 0.4200 at V(2,1)
  (26%). Recorded, not explained: there is no published factor for a
  cell-centred V-cycle on a graded mesh, which is README weakness 4.

The 18 misses in this arm are pinned exactly like the 48 in the main matrix
(`OMEGA_MISSES`, two-sided, ±20%), with the same caveat that a pin taken from the
run that produced it is weaker evidence than a pre-registered band. The 6 passes
are **not** pinned; they pass the pre-registered band on its own terms.

## 3. The measurement itself was gated too

`rho_asym` is measured over a window that has actually settled, not over the
first cycles. That rule is tested against the book rather than asserted:
`briggs_table_4_1_reproduces_his_own_quoted_asymptotic_factor` feeds the picker
Briggs' own n = 64 residual column from Table 4.1 (p. 65) and requires it to
return the **0.07** that p. 66 calls the asymptotic convergence factor. It
returns **0.06963** over the window `7–12`. Not the 0.04 of Table 4.2, and not
the 0.01 of the first cycle.

That test earned its place: it caught two defects in the first version of the
window picker, both of which would have silently produced wrong factors —

1. a machine-precision floor of `1e-12` relative to `res[0]`, which **discards the
   very cycles the book calls asymptotic** (Briggs' plateau lives between
   relative 1e−13 and 1e−17), and
2. a window that was only allowed to run to the end of the eligible data, so a
   single round-off-contaminated ratio in the tail made every candidate fail the
   flatness test and **no window was ever found at all**.

Both are fixed, and the fix is `WINDOW_FLOOR = 1e-16` plus a genuine sliding
window (latest end, longest at that end).

## Reproducibility of the committed artifacts

Re-running `run_all.sh` on `elizabeth-hpc` leaves the four committed SVGs
**byte-identical** (`git status` shows no change under `plots/`), so a figure in
this directory can be reviewed as a function of the committed data.

The committed `results/*.json` are *not* byte-reproducible, and exactly one field
is responsible: `wall_secs`. Verified rather than assumed — after a full re-run,
`git diff --unified=0 results/ results_aarch64/` touches every case file and the
set of changed keys, extracted mechanically from the diff, is exactly
`{wall_secs}`. That check was repeated on the merged tree after `origin/main`
moved 40-odd commits under this branch, and again after the `ω = 4/5` arm was
added. Every physical number, every digest and every verdict is
bit-stable across re-runs on one host and across the two architectures. The
timing field is kept rather than dropped because the fleet requires a host and a
wall time recorded with any performance number; it is in `CROSS_HOST_EXEMPT`
alongside `host` and `arch` for the same reason.

## Figures

| file | what it shows |
|---|---|
| `plots/convergence_factor.svg` | every case against its band, log axis, grouped by (smoother, schedule); amber ring = missed and pinned |
| `plots/residual_history.svg` | the 4-level V(1,1) residual histories with the measured window shaded — the evidence that the factor is a plateau and not a transient |
| `plots/omega_sensitivity.svg` | every Jacobi case at both of the text's weights, paired, against the same band — hollow = ω 2/3, filled = ω 4/5, green ring = met the band |
| `plots/rank_invariance.svg` | the 2- and 4-rank deviation from serial against the `1e-11` tolerance |

Regenerate with `python3 examples/bench_multigrid_vcycle/sweep.py` (or
`--reuse` to redraw from the committed `results/*.json` without recomputing).
