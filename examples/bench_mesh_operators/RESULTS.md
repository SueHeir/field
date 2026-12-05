# bench_mesh_operators — measured results

> **Superseded in part — 2026-12-05 (later the same day), by
> `auto/cfd-field-amr-face-geometry-defects`.** Everything below describes the
> run made *before* `field_amr`'s coarse/fine face-centroid defect was fixed, and
> it is kept unedited because it is the `before` half of that fix's before/after
> and the record of what the bands were pre-registered against. What changed:
> the four `forest / div / stored` bands were re-registered at the `corrected`
> arm's band (a tightening, order 0–1 → order 2) because the `stored` sampling
> rule is now the corrected one, and the ladder was re-run and re-recorded into
> `results/operators.json` and `plots/mesh_operators.svg` on **`elizabeth-hpc`**
> (x86-64 Linux; both Macs were saturated). The new headline is
> `CHECKS PASSED WITH 8 PINNED BAND MISSES (22/30 pre-registered bands met)`,
> exit **0**, nothing withheld. `forest/div/stored/all/linf` moved `−0.014 →
> +0.884`, `all/l2` `+0.500 → +1.589`, `all/l1` `+1.035 → +1.997`,
> `jump/linf` `−0.014 → +0.884`; every `lap` row and both structured families
> are unchanged to the printed digit. The derivation and the full before/after
> are in README.md, *What happened to the stored arm's bands*.
>
> This also answers the x86-64 caveat below: the `corrected` arm, untouched by
> that fix, reads `+0.884` / `+1.589` / `+1.997` / `+0.884` on **both**
> `aarch64-apple-darwin` and `x86_64-linux`, to every printed digit.
>
> **Added later the same day, by `auto/cfd-field-mesh-operators-mac-run-fallback`.**
> The gate's dispatch carried a defect that could make it print `n/a` orders and
> exit 1 for a harness fault; it is fixed, and the full 18-case ladder was then
> re-run **both** ways — forced local on `elizabeth-hpc` and through `mac-run`
> on `Elizabeths-Mac-Mini-2` — with the same verdict and the same orders to nine
> significant figures. Nothing about the mesh, the operators, the bands or the
> fit window changed. Start at [The ladder re-run both
> ways](#the-ladder-re-run-both-ways--2026-12-05) for the current numbers and
> [The harness fault this gate used to report as a numerical
> failure](#the-harness-fault-this-gate-used-to-report-as-a-numerical-failure)
> for the defect.

**Run on 2026-12-05** on `Elizabeths-Mac-Mini-2` (Apple M6, `aarch64-apple-darwin`,
macOS), through `~/projects/fleet/bin/mac-run --host auto`, five to six
concurrent `mac-run` jobs, one process per `(family, resolution)` case, each
with `--max-secs 240`. 18 of 18 cases completed; **nothing withheld**.

The first run of the ladder spread across both Macs (`Elizabeths-Mac-Mini` and
`Elizabeths-Mac-Mini-2`) and produced the same numbers as the runs that landed
entirely on `-2`; by the final run `mac-run --status` was reporting `mini-1` in
the documented wedged-launcher state (`cargo -V failed/hung: timeout`), so the
table below records `-2`. Nothing here is a timing, so the single-host result is
not a limitation of the measurement — but `aarch64-apple-darwin` is the only
architecture these residuals were produced on, and the last bits could differ on
x86-64 Linux.

```
python3 examples/bench_mesh_operators/sweep.py --jobs 6                 (mini-2, aarch64)
  -> CHECKS PASSED WITH 5 PINNED BAND MISSES (25/30 pre-registered bands met)
cargo test --release                                                    (mini-2, aarch64)
  -> TEST_EXIT=0; 130 unit/integration tests + 6 doc-tests, 0 failed
cargo clippy -p bench_mesh_operators --all-targets -- -D warnings       (elizabeth-hpc, x86_64)
  -> exit 0 (rustc 1.96.1)
python3 tools/registry.py index                                         (elizabeth-hpc)
  -> wrote examples/INDEX.md; `registry.py check` then reports exactly one
     problem, and it is pre-existing on origin/main and not this bench's:
     examples/bench_mesh_identities/bench.toml is missing
```

**Byte-reproducibility.** The sweep was run **four** times end to end. Every
residual, every fitted order and `plots/mesh_operators.svg` came out identical
each time; the only thing that moved was the per-case `build_secs`, which is
why it is no longer in the committed JSON. After the final run
`git status --porcelain` is empty for every committed file in this directory.

## Pre-registration provenance

| what | commit | when |
|---|---|---|
| the 30 order bands, the 8 precondition gates, the stencil derivations | **`3a6549e`** | before any case had been run |
| one precondition corrected (`div_flat_delta` made bit-exact by construction rather than by tolerance) and the `grade_dq` fit window fixed to the same finest-four window as every band | **`0b23b2d`** | before any case had been run — the first sweep was killed while still waiting for a Mac slot, with no case having produced a number |
| the four post-hoc diagnostic cell sets (`interior`, `bdry`, `jumpcoarse`, `jumpfine`) and the five pins | **`851d730` and later** | **after** the first production run. Labelled post-hoc everywhere they appear |

No band in `BANDS` was edited at any point after `0b23b2d`. `git log -p
examples/bench_mesh_operators/sweep.py` is the audit trail.

## The ladder as run

| family | `n` | owned cells | face records | `h_max` | `h_min` | `grade_dq` | build+run (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | 8 | 512 | 1 728 | 1.250e-1 | 1.250e-1 | 0 | 0.000 |
| `uniform` | 16 | 4 096 | 13 056 | 6.250e-2 | 6.250e-2 | 0 | 0.000 |
| `uniform` | 24 | 13 824 | 43 200 | 4.167e-2 | 4.167e-2 | 0 | 0.001 |
| `uniform` | 32 | 32 768 | 101 376 | 3.125e-2 | 3.125e-2 | 0 | 0.003 |
| `uniform` | 48 | 110 592 | 338 688 | 2.083e-2 | 2.083e-2 | 0 | 0.010 |
| `uniform` | 64 | 262 144 | 798 720 | 1.563e-2 | 1.563e-2 | 0 | 0.017 |
| `graded` | 8 | 512 | 1 728 | 1.728e-1 | 8.306e-2 | 1.699e-1 | 0.000 |
| `graded` | 16 | 4 096 | 13 056 | 8.682e-2 | 4.174e-2 | 7.599e-2 | 0.000 |
| `graded` | 24 | 13 824 | 43 200 | 5.797e-2 | 2.787e-2 | 4.892e-2 | 0.001 |
| `graded` | 32 | 32 768 | 101 376 | 4.351e-2 | 2.092e-2 | 3.607e-2 | 0.003 |
| `graded` | 48 | 110 592 | 338 688 | 2.903e-2 | 1.395e-2 | 2.365e-2 | 0.015 |
| `graded` | 64 | 262 144 | 798 720 | 2.178e-2 | 1.047e-2 | 1.759e-2 | 0.019 |
| `forest` | 8 | 848 | 7 488 | 1.250e-1 | 6.250e-2 | 0 | 0.000 |
| `forest` | 12 | 2 834 | 24 360 | 8.333e-2 | 4.167e-2 | 0 | 0.001 |
| `forest` | 16 | 6 763 | 56 796 | 6.250e-2 | 3.125e-2 | 0 | 0.002 |
| `forest` | 24 | 22 742 | 188 088 | 4.167e-2 | 2.083e-2 | 0 | 0.006 |
| `forest` | 32 | 53 775 | 441 516 | 3.125e-2 | 1.563e-2 | 0 | 0.013 |
| `forest` | 40 | 105 132 | 857 712 | 2.500e-2 | 1.250e-2 | 0 | 0.027 |

`grade_dq` on the graded family decays as `1.699e-1 → 1.759e-2` over `n = 8 → 64`,
a fitted slope of **+1.043** against `h` over the finest four rungs (derived
`1 + h/(1−h) ≈ 1.03`), which is the evidence that this ladder is **one fixed
smooth stretching map refined** and not a fixed per-cell ratio. The forest's
cell count is not `nc³`: the ball refines about 9% of the coarse cells into eight
leaves each, and the face-record count is roughly 8× the structured one at the
same `nc` because `ForestMesh` emits a same-level coarse face as its four fine
sub-slots (`bench_mesh_identities`' defect 2).

**Every case ran in well under a second.** The wall-clock cost of this benchmark
is entirely `mac-run`'s rsync and the slot queue, not arithmetic. The hard cap is
in place because the goal called for it and because a rung that will not fit must
be recorded rather than silently dropped — not because any rung came close.

## Preconditions (fixed, not fitted) — all PASS

| row | required | worst measured | where |
|---|---|---|---|
| `cells_nofaces` | `= 0` | `0` | every case |
| `nonorth_flat` | `≤ 1e-15` | `2.098e-16` | `graded n=48` |
| `nonorth_jump` | `\|x − √2/3\| ≤ 1e-12` | `4.714045207910e-1` | every `forest` case |
| `grade_dq` (uniform) | `= 0` | `0` | every case |
| `grade_dq` slope (graded) | `[0.90, 1.10]` | `+1.043` | finest 4 rungs |
| `lattice_res` | `≤ 1e-9` | `2.842e-14` | `forest n=40` |
| `parity_bad`, `level_bad`, `ghostflag_bad` | `= 0` | `0` | every `forest` case |
| `vol_rel` | `≤ 1e-14` | `0` (exactly) | every `forest` case |
| `cellcent_rel` | `≤ 1e-14` | `2.220e-16` | `forest n=12` |
| `div_flat_delta` | `= 0` exactly | `0` (exactly) | every `forest` case |

`nonorth_jump` is `0.4714045207910` at **every** forest rung, against the derived
`√2/3 = 0.4714045207910317`. That is the quantity the AMR Laplacian's behaviour
was attributed to in advance, measured rather than asserted.

## Observed orders against the pre-registered bands

Least-squares slope of `log|e|` vs `log h` over the **finest four rungs**;
`h = 1/n` nominal. 25 of 30 met.

| # | arm | norm | predicted | band | observed | |
|---|---|---|---:|---|---:|---|
| 1 | `uniform div stored all` | L∞ / L2 / L1 | 2 | `[1.85, 2.15]` | **+1.984** / +2.000 / +2.000 | PASS |
| 2 | `uniform lap stored all` | L∞ / L2 / L1 | 2 | `[1.85, 2.15]` | **+1.989** / +2.000 / +2.000 | PASS |
| 3 | `graded div stored all` | L∞ / L2 / L1 | 2 | `[1.80, 2.20]` | **+1.981** / +2.018 / +2.015 | PASS |
| 4 | `graded lap stored all` | L∞ / L2 | 2 | `[1.80, 2.20]` | **+1.018** / +1.552 | **MISSED**, pinned |
| 4 | `graded lap stored all` | L1 | 2 | `[1.80, 2.20]` | +1.972 | PASS |
| 5 | `forest div stored all` | L∞ | 0 | `[−0.25, 0.25]` | **−0.014** | PASS |
| 6 | `forest div stored all` | L2 | 1/2 | `[0.25, 0.75]` | **+0.500** | PASS |
| 7 | `forest div stored all` | L1 | 1 | `[0.75, 1.25]` | **+1.035** | PASS |
| 8 | `forest div stored jump` | L∞ | 0 | `[−0.25, 0.25]` | **−0.014** | PASS |
| 9 | `forest div stored flat` | L∞ / L2 / L1 | 2 | `[1.70, 2.30]` | **+1.974** / +2.019 / +2.027 | PASS |
| 10 | `forest div corrected all` | L∞ / L2 | 2 | `[1.70, 2.30]` | **+0.884** / +1.589 | **MISSED**, pinned |
| 10 | `forest div corrected all` | L1 | 2 | `[1.70, 2.30]` | +1.997 | PASS |
| 11 | `forest div corrected jump` | L∞ | 2 | `[1.70, 2.30]` | **+0.884** | **MISSED**, pinned |
| 12 | `forest lap stored all` | L∞ | −1 | `[−1.25, −0.75]` | **−0.940** | PASS |
| 13 | `forest lap stored all` | L2 | −1/2 | `[−0.75, −0.25]` | **−0.420** | PASS |
| 14 | `forest lap stored all` | L1 | 0 | `[−0.25, 0.25]` | **+0.073** | PASS |
| 15 | `forest lap stored jump` | L∞ | −1 | `[−1.25, −0.75]` | **−0.940** | PASS |
| 16 | `forest lap stored flat` | L∞ / L2 / L1 | 2 | `[1.70, 2.30]` | **+1.982** / +2.010 / +2.010 | PASS |

**Overall: `PASS` with 5 pinned misses, which is to say 25 of 30 pre-registered
bands were met and three arms were not predicted correctly.** The five misses are
derived in closed form in
[README.md, "What the three missed bands turned out to be"](README.md#what-the-three-missed-bands-turned-out-to-be),
pinned two-sided at the derived order ±0.25 (observed `+1.018`, `+1.552`,
`+0.884`, `+1.589`, `+0.884` against derived `1`, `1.5`, `1`, `1.5`, `1`), and
carried as a FOLLOWUP to be re-registered against an independent run. The pins
are two-sided, so this gate goes red if any of them moves — including if the
underlying defect is *fixed*, which is the signal.

## The three headline numbers

**1. FIELD's face divergence does not converge at a 2:1 refinement interface.**
`forest div stored`, `L∞`, over the ladder:

| `nc` | 8 | 12 | 16 | 24 | 32 | 40 |
|---|---|---|---|---|---|---|
| max \|error\| | 1.145 | 1.219 | 1.258 | 1.332 | 1.271 | 1.290 |

An `O(1)` error, flat across a factor 5 in `h`. Fitted order **−0.014**. This is
`bench_mesh_identities`' defect 1 seen through an operator instead of an
identity, and it is what a `dev_field_efvm` flux divergence on a `ForestMesh`
gets today. Away from the interface the same operator on the same mesh is clean:
`forest div stored flat` reads **+1.974**.

**2. FIELD's two-point Laplacian *diverges* at a 2:1 interface.**
`forest lap stored jump`, `L∞`:

| `nc` | 8 | 12 | 16 | 24 | 32 | 40 |
|---|---|---|---|---|---|---|
| max \|error\| | 39.6 | 56.2 | 75.9 | 110.1 | 144.3 | 180.0 |

The error **grows** by 4.5× while `h` shrinks by 5×. Fitted order **−0.940**
against the pre-registered **−1**. The post-hoc split says why, and confirms the
mechanism the band table claimed in advance: `jumpfine` = **−0.940**, while
`jumpcoarse` = **+0.011** because the four sub-faces' `O(1)` transverse errors
cancel on the coarse side. `flat` = **+1.982**. The cause is **not** defect 1 —
this operator never reads a face centroid — it is the `√2/3` centroid
non-collinearity, measured at every rung.

**3. Fixing the coarse/fine face centroid is necessary and not sufficient.**
Re-sampling at the geometrically correct sub-face centroid, with nothing else
changed (`div_flat_delta = 0` bit-exactly), takes the divergence arm from order
**−0.014** to order **+0.884**: from inconsistent to consistent, not to second
order. The post-hoc split localises the remaining first order entirely to the
**coarse** side (`jumpcoarse` **+0.884**, `jumpfine` **+2.024**), and the cause
is that a 2×2 composite midpoint rule on the jump side against a single midpoint
on the opposite side breaks the opposite-face error cancellation that makes the
box midpoint rule second order at all.

## The harness fault this gate used to report as a numerical failure

> Found and fixed **2026-12-05**, on `auto/cfd-field-mesh-operators-mac-run-fallback`.
> Nothing about the mesh, the operators or the bands changed; what changed is
> that a broken *dispatch* can no longer masquerade as a broken *operator*.

### The defect

`sweep.py` decided to use the Macs with

```python
def have_mac_run() -> bool:
    return os.access(MAC_RUN, os.X_OK)
```

— the file **exists**, therefore dispatch to it. But `mac-run` ships the current
git worktree, and so begins with

```sh
ROOT=$(git rev-parse --show-toplevel 2>/dev/null) || die "not inside a git worktree"
```

whose `die` exits **64**. Run this gate from a tree that is not inside a
worktree — a staging copy, an unpacked tarball, a vendored or archived tree, a
CI checkout with the `.git` stripped — and `mac-run` is present, executable, and
unusable. Every case dies in it before any Rust runs.

### Reproduced, verbatim

A copy of this worktree with `.git` and `target/` removed, nothing else changed,
with the **pre-fix** `sweep.py`:

```
$ rsync -a --exclude .git --exclude target <worktree>/ $TMPDIR/nogit-repo/
$ cd $TMPDIR/nogit-repo && python3 examples/bench_mesh_operators/sweep.py --only uniform --jobs 6
+ prebuild on mini-1 and mini-2 (concurrently)
  prebuild mini-1 rc=64
mac-run: not inside a git worktree
  prebuild mini-2 rc=64
mac-run: not inside a git worktree

running 6 cases, 6 at a time, through mac-run
...
uniform  n=48  rc=64  FAILED
uniform  n=24  rc=64  FAILED
uniform  n=64  rc=64  FAILED
uniform  n=32  rc=64  FAILED
uniform  n=16  rc=64  FAILED
uniform  n=8   rc=64  FAILED

--- preconditions (fixed, not fitted) ---
  cells_nofaces    MISSING
  nonorth_flat     MISSING
  grade_dq         MISSING

--- observed order, least squares over the finest 4 rungs ---
  uniform/div/stored/all/linf                   n/a  band [+1.85,+2.15]  pred +2  FAIL
  uniform/div/stored/all/l2                     n/a  band [+1.85,+2.15]  pred +2  FAIL
  uniform/div/stored/all/l1                     n/a  band [+1.85,+2.15]  pred +2  FAIL
  uniform/lap/stored/all/linf                   n/a  band [+1.85,+2.15]  pred +2  FAIL
  uniform/lap/stored/all/l2                     n/a  band [+1.85,+2.15]  pred +2  FAIL
  uniform/lap/stored/all/l1                     n/a  band [+1.85,+2.15]  pred +2  FAIL
...
CHECKS FAILED:
 - precondition cells_nofaces: not reported by any case
 - uniform/div/stored/all/linf: observed order undefined, pre-registered band [+1.85, +2.15] (predicted +2)
 ...
$ echo $?
1
```

`--only uniform` is 6 of the 18 cases; the full ladder gives the same result on
all 30 bands, because the fault is upstream of every case.

Read that output without knowing about `mac-run` and FIELD's face divergence has
stopped converging on a *uniform box mesh* — the one arm this bench treats as
beyond doubt. Exit 1, every band undefined, `MISSING` preconditions: the shape
of a catastrophic regression, produced by a wrong working directory.

### The fix

`have_mac_run()` is gone. `probe_mac_run()` asks whether `mac-run` is
**usable** — executable, at least one Mac `OK` in `mac-run --status`, and a
trivial `mac-run -- true` job that actually exits 0 — and an unusable `mac-run`
falls back to `--local`. `mac-run`'s own exit codes are named rather than
treated as results: **64** usage/environment (the case above), **75** no usable
Mac or no free slot, **255** ssh. Every run, local or remote, prints a
`--- dispatch ---` block; the same two fields go into
`results/operators.json` under `dispatch` and onto the committed SVG. Full
description in [README.md, *Local or remote, and how you can tell*](README.md#local-or-remote-and-how-you-can-tell).

The same copy, same command, with the fixed `sweep.py`:

```
+ probe: /home/suehr/projects/fleet/bin/mac-run --host auto --wait 300 -- true
--- dispatch ---
  path     LOCAL (this host)
  why      probe job exited 64: usage/environment fault -- this is what `mac-run`
           exits when the working directory is not inside a git worktree, which it
           must be because it ships the worktree [mac-run: not inside a git worktree]
  mac-run  /home/suehr/projects/fleet/bin/mac-run
  probe rc 64
  NOTE     this is a HARNESS fault, not a numerical result. The ladder below ran locally;
           the orders it reports are real and are gated exactly as a remote run's are.
```

…and then, in the same non-worktree directory that the pre-fix gate reported as
`n/a` / exit 1, the ladder actually ran and produced real numbers:

```
running 6 cases, 1 at a time, locally
uniform  n=8   rc=0  host=elizabeth-hpc cells=512    faces=1728   secs=0.002
uniform  n=16  rc=0  host=elizabeth-hpc cells=4096   faces=13056  secs=0.006
uniform  n=24  rc=0  host=elizabeth-hpc cells=13824  faces=43200  secs=0.014
uniform  n=32  rc=0  host=elizabeth-hpc cells=32768  faces=101376 secs=0.026
uniform  n=48  rc=0  host=elizabeth-hpc cells=110592 faces=338688 secs=0.106
uniform  n=64  rc=0  host=elizabeth-hpc cells=262144 faces=798720 secs=0.259

--- preconditions (fixed, not fitted) ---
  cells_nofaces    worst=0.000000e+00 (uniform n=8)   OK
  nonorth_flat     worst=1.665335e-16 (uniform n=24)  OK
  grade_dq         worst=0.000000e+00 (uniform n=8)   OK

--- observed order, least squares over the finest 4 rungs ---
  uniform/div/stored/all/linf                +1.984  band [+1.85,+2.15]  pred +2  OK
  uniform/div/stored/all/l2                  +2.000  band [+1.85,+2.15]  pred +2  OK
  uniform/div/stored/all/l1                  +2.000  band [+1.85,+2.15]  pred +2  OK
  uniform/lap/stored/all/linf                +1.989  band [+1.85,+2.15]  pred +2  OK
  uniform/lap/stored/all/l2                  +2.000  band [+1.85,+2.15]  pred +2  OK
  uniform/lap/stored/all/l1                  +2.000  band [+1.85,+2.15]  pred +2  OK

ALL CHECKS PASSED
$ echo $?
0
```

Same directory, same command, same `mac-run`: **exit 1 with six `n/a` rows
before, exit 0 with six real orders after**, and the six orders are the ones
this bench measures everywhere else (`+1.984` / `+2.000` / `+2.000` / `+1.989` /
`+2.000` / `+2.000`). That is the whole fix: the gate now reports the mesh, not
the plumbing.


### The five ways `mac-run` can be unusable, each exercised

`BENCH_MAC_RUN` points the gate at a stub, so the fallback is tested rather than
asserted. All five shapes, run on this branch, with the reason the gate printed:

| stub behaviour | gate's dispatch reason | probe rc |
|---|---|---|
| no such file | `no executable mac-run at <path>` | — |
| `--status` reports `mini-1 BAD`, `mini-2 DOWN` | `no Mac reports OK (mini-1 BAD: ... cargo -V failed/hung: timeout; mini-2 DOWN: ... ssh refused)` | — |
| healthy `--status`, job exits 64 | `probe job exited 64: usage/environment fault -- this is what mac-run exits when the working directory is not inside a git worktree...` | 64 |
| healthy `--status`, job exits 75 | `probe job exited 75: no usable Mac: both unreachable/unhealthy, or no free slot in the 300s the probe waits` | 75 |
| healthy `--status`, job exits 255 | `probe job exited 255: ssh connection failed or dropped [ssh: connect to host ... No route to host]` | 255 |

Each one ran the ladder locally and printed the `NOTE` line distinguishing a
harness fault from a numerical result; the 64 stub was carried all the way
through to `ALL CHECKS PASSED` on the `uniform` family. The second row matters
on its own: a `BAD`/`DOWN` status is caught without even attempting a job, which
is the cheap half of the probe. The third row is why the cheap half is not
enough — a `mac-run` whose working directory is wrong reports a **perfectly
healthy fleet** right up until a job is tried.

### Scope: every other `examples/` gate in `field`

Checked by grepping the whole repository for `mac-run` / `MAC_RUN`:
`examples/bench_mesh_operators/sweep.py` is the **only** gate in `field` that
shells out to `mac-run` at all, and so the only one that could carry this
defect. The other hits are documentation or help text and dispatch nothing:

| file | what the reference is |
|---|---|
| `examples/bench_conduction_transient/sweep.py:61` | a help string telling the reader to `mac-run -- cargo build --release -p ...`; the sweep itself runs `mpirun` locally |
| `examples/bench_mesh_identities/src/main.rs`, `examples/bench_mesh_operators/src/main.rs` | read `MAC_RUN_HOST` to *record* the host in the `HOST` line — the right thing to do, and not a dispatch |
| `examples/bench_halo_partition/README.md`, `examples/bench_conduction_transient/{README,RESULTS}.md`, `examples/VERIFICATION.md`, root `README.md` | prose |
| `crates/field_p4est/build.rs`, `crates/field_p4est/README.md`, `tools/registry.py`, `tools/minitoml.py`, `.github/workflows/ci.yml` | comments about the Macs' environment |

The two sweeps that *do* guard an external tool guard it correctly for what
they need: `bench_mesh_identities/sweep.py:286` and
`bench_stretched_ghost_geometry/sweep.py:178` test `shutil.which("mpirun")`,
and an `mpirun` on `PATH` really is usable, because unlike `mac-run` it has no
precondition on the working directory. A usability probe there would be
belt-and-braces, not a fix, and both are outside this bench — carried as a
FOLLOWUP rather than changed here.

## The ladder re-run both ways — 2026-12-05

The fix changes *which host the cases run on*, so the obligation is to show the
gate gives the same verdict either way. The full 18-case ladder was re-run twice
on `auto/cfd-field-mesh-operators-mac-run-fallback`, once forced local and once
through `mac-run`, with no band, precondition or fit window touched between them.

### Arm 1 — forced local

```
$ python3 examples/bench_mesh_operators/sweep.py --local
--- dispatch ---
  path     LOCAL (this host)
  why      --local given on the command line
  mac-run  /home/suehr/projects/fleet/bin/mac-run
...
CHECKS PASSED WITH 8 PINNED BAND MISSES (22/30 pre-registered bands met)
$ echo $?
0
```

`elizabeth-hpc`, `x86_64-unknown-linux-gnu`, rustc 1.96.1, 18 of 18 cases
`rc=0`, **nothing withheld**, all 11 preconditions `OK` and the `grade_dq`
slope `+1.043` inside `(0.90, 1.10)`. Every observed order:

| arm | norm | band | observed | |
|---|---|---|---:|---|
| `uniform div stored all` | L∞ / L2 / L1 | `[1.85, 2.15]` | **+1.984** / +2.000 / +2.000 | PASS |
| `uniform lap stored all` | L∞ / L2 / L1 | `[1.85, 2.15]` | **+1.989** / +2.000 / +2.000 | PASS |
| `graded div stored all` | L∞ / L2 / L1 | `[1.80, 2.20]` | **+1.981** / +2.018 / +2.015 | PASS |
| `graded lap stored all` | L∞ / L2 | `[1.80, 2.20]` | **+1.018** / +1.552 | MISSED, pinned |
| `graded lap stored all` | L1 | `[1.80, 2.20]` | +1.972 | PASS |
| `forest div stored all` | L∞ / L2 | `[1.70, 2.30]` | **+0.884** / +1.589 | MISSED, pinned |
| `forest div stored all` | L1 | `[1.70, 2.30]` | +1.997 | PASS |
| `forest div stored jump` | L∞ | `[1.70, 2.30]` | **+0.884** | MISSED, pinned |
| `forest div stored flat` | L∞ / L2 / L1 | `[1.70, 2.30]` | **+1.974** / +2.019 / +2.027 | PASS |
| `forest div corrected all` | L∞ / L2 | `[1.70, 2.30]` | **+0.884** / +1.589 | MISSED, pinned |
| `forest div corrected all` | L1 | `[1.70, 2.30]` | +1.997 | PASS |
| `forest div corrected jump` | L∞ | `[1.70, 2.30]` | **+0.884** | MISSED, pinned |
| `forest lap stored all` | L∞ | `[−1.25, −0.75]` | **−0.940** | PASS |
| `forest lap stored all` | L2 | `[−0.75, −0.25]` | **−0.420** | PASS |
| `forest lap stored all` | L1 | `[−0.25, 0.25]` | **+0.073** | PASS |
| `forest lap stored jump` | L∞ | `[−1.25, −0.75]` | **−0.940** | PASS |
| `forest lap stored flat` | L∞ / L2 / L1 | `[1.70, 2.30]` | **+1.982** / +2.010 / +2.010 | PASS |

**This is byte-identical to the artefact committed before this branch.** `git
diff examples/bench_mesh_operators/results/operators.json` after the run is the
new `dispatch` block and nothing else — every residual, every fitted order,
every precondition value unchanged. That is the strongest statement available
that the dispatch fix did not touch the measurement.

### Arm 2 — through `mac-run`, on a Mac mini

```
$ python3 examples/bench_mesh_operators/sweep.py --jobs 4
+ probe: /home/suehr/projects/fleet/bin/mac-run --host auto --wait 1500 -- true
--- dispatch ---
  path     REMOTE (mac-run --host auto)
  why      probe job ran (mac-run --status: OK on mini-2)
  mac-run  /home/suehr/projects/fleet/bin/mac-run
  probe rc 0

+ prebuild on mini-1 and mini-2 (concurrently)
  prebuild mini-1 rc=75
[mac-run] mini-1 unusable: BAD - cargo -V failed/hung: timeout
...
forest   n=40  rc=0  host=Elizabeths-Mac-Mini-2 cells=105132 faces=323718 secs=0.030
...
CHECKS PASSED WITH 8 PINNED BAND MISSES (22/30 pre-registered bands met)
$ echo $?
0
```

`Elizabeths-Mac-Mini-2` (Apple M6, `aarch64-apple-darwin`), four concurrent
`mac-run --host auto` jobs, 18 of 18 cases `rc=0`, **nothing withheld**. All 18
landed on `mini-2`: `mini-1` was in the documented wedged-launcher state
(`cargo -V failed/hung: timeout`) throughout, which is why its prebuild returned
75 — and note that the per-host *prebuild* returning 75 is survivable by design,
because each case's own command begins with `cargo build`.

That mixed outcome is worth stating plainly, because it is the case the old
existence check could not express: `mac-run` was **usable** (the probe's trivial
job ran, exit 0) while one of the two Macs was **unusable**. The probe asks the
question that matters — can a job run at all — rather than the question that
cannot be answered from the filesystem.

### The two arms agree

Both arms: exit **0**, `22/30` pre-registered bands met, the same 8 pinned
misses, 0 failures, 0 withheld, all 11 preconditions `OK`, `grade_dq` slope
`+1.043`. Quantified, from `results/crosscheck_mac.json`:

| compared | n | worst difference, x86-64 Linux vs aarch64 macOS |
|---|---:|---|
| residual values (`linf`/`l2`/`l1`, every case × every cell set) | 594 | **2.01e-9** relative, at `uniform/64 lap/stored/interior linf` |
| gated fitted orders | 30 | **1.68e-9** absolute, at `uniform/lap/stored/all/linf` |
| post-hoc diagnostic orders | 69 | **1.79e-9** absolute, at `uniform/lap/stored/interior/linf` |
| gate verdicts that differ | 30 | **none** |

Every band in this directory has at least seven orders of magnitude of slack
against a 2e-9 disagreement, so the architecture is not a limitation of any
number here. This also finally closes the x86-64 caveat the top of this file
carried: the whole ladder — not just the `corrected` arm — now reads the same on
both architectures, to nine significant figures in the fitted orders.

**What is committed, and why.** `results/operators.json` and
`plots/mesh_operators.svg` are **arm 1**, the forced-local run, because it is
byte-identical to what was already committed and so its diff is the new
`dispatch` block and nothing else — which is the evidence that the dispatch fix
did not perturb the measurement. Arm 2's full artefact would have added 1388
diff lines of last-bit cross-architecture churn and no information; it is
recorded instead in **`results/crosscheck_mac.json`**, which carries arm 2's
host, arch, dispatch, verdict, all 30 gated orders, all 69 diagnostics, its
precondition values and the agreement table above. Regenerate either arm with
the two commands under *Reproducing*.


### What was run, on what base

Rebased onto `origin/main` at **`2d9e56c`** (`fleet:
cfd-field-hierarchy-restrict-volume-weighting`) and re-verified there, because
that base added 108 lines to `crates/field_core/src/hierarchy.rs` after the two
arms above were measured:

```
cargo test --release                                  (mini-2, aarch64-apple-darwin)
  -> TEST_EXIT=0; 22 test binaries, 143 passed, 0 failed, 0 ignored-as-failure
python3 examples/bench_mesh_operators/sweep.py --local (elizabeth-hpc, x86_64)
  -> CHECKS PASSED WITH 8 PINNED BAND MISSES (22/30 pre-registered bands met), exit 0
     git status --porcelain examples/bench_mesh_operators/  ->  empty
python3 tools/registry.py check                        (elizabeth-hpc)
  -> registry check OK: 12 example directories, 12 fragments, 11 gates, INDEX.md fresh
```

The last two lines together are the reproducibility claim: on the rebased base
the gate regenerates both committed artefacts **byte for byte**, so nothing in
this directory is stale with respect to the code it measures. The change itself
contains no Rust and touches no `src/`, so `dev_field_efvm`, which depends on
`field`'s crates and not on its examples, cannot be affected by it.

### The finding

**Eight of the 30 pre-registered bands are missed, and the bands were not
moved.** They are the eight already derived and pinned in README.md — three
mechanisms, two of them FIELD defects and one a `UniformMesh` ghost-layer
limitation:

| missed arm | observed | pre-registered band | derived post-hoc | pin |
|---|---:|---|---:|---|
| `graded lap stored all` L∞ | +1.018 | `[1.80, 2.20]` | 1 | `[0.75, 1.25]` |
| `graded lap stored all` L2 | +1.552 | `[1.80, 2.20]` | 1.5 | `[1.25, 1.75]` |
| `forest div stored all` L∞ | +0.884 | `[1.70, 2.30]` | 1 | `[0.75, 1.25]` |
| `forest div stored all` L2 | +1.589 | `[1.70, 2.30]` | 1.5 | `[1.25, 1.75]` |
| `forest div stored jump` L∞ | +0.884 | `[1.70, 2.30]` | 1 | `[0.75, 1.25]` |
| `forest div corrected all` L∞ | +0.884 | `[1.70, 2.30]` | 1 | `[0.75, 1.25]` |
| `forest div corrected all` L2 | +1.589 | `[1.70, 2.30]` | 1.5 | `[1.25, 1.75]` |
| `forest div corrected jump` L∞ | +0.884 | `[1.70, 2.30]` | 1 | `[0.75, 1.25]` |

Every one of them lands inside its derived pin, so the gate exits 0 — but
`CHECKS PASSED WITH 8 PINNED BAND MISSES` is not the same claim as "FIELD's
operators are second order", and this branch did not make it one. The two
substantive findings restated: **FIELD's face divergence is first order on the
coarse side of a 2:1 refinement interface even with the face centroid sampled
correctly**, and **FIELD's two-point Laplacian diverges there** (order −0.940,
error growing 4.5× while `h` shrinks 5×). Both are unchanged by this branch,
both are derived in closed form in README.md, and both are carried as existing
FOLLOWUPs — the one *new* thing recorded here is that neither of them was ever
in doubt because of where the cases ran.

## Re-run after the operators moved into `field_core`

The three operators and the non-orthogonality diagnostic were promoted out of
`src/mms.rs` into `field_core::operators` and `field_core::verify`
(see [README.md, "What moved into the substrate"](README.md#what-moved-into-the-substrate)).
Everything else in this file was produced **before** that move, so the move had
to be *shown* arithmetic-neutral rather than asserted to be. **Nothing has been
re-baselined; no band, no pin and no committed number was touched.**

### The reproduction, old against new

The record this branch has to reproduce is the one committed on `main` at
**`3f42048`** (`fleet: cfd-plugin-field-example-harness-comparators`), which is
the base this
branch is rebased onto: `results/operators.json` and
`plots/mesh_operators.svg` exactly as they sit there, 18 of 18 cases, nothing
withheld. Those artefacts were recorded on **`elizabeth-hpc`**
(x86_64-unknown-linux-gnu, rustc 1.96.1), so the comparison runs there too — one
host for the cases *and* the fit, which is the tightest form this bench's
reproducibility claim can take.

Two full 18-case ladders through `sweep.py --local`, the first from a pristine
`git archive` directory copy so that it cannot inherit a stale artefact. (The
same pair was run against `caf0e40`, the previous base, with the same three
hashes; `main` moved twice under this branch and the comparison was redone each
time rather than carried over.)

| run | tree | `results/operators.json` | `plots/mesh_operators.svg` |
|---|---|---|---|
| **old** — the committed record | `origin/main` at `3f42048`, as committed | `dcc3d6a8…329ac` | `130c2e56…cdb6` |
| **old, re-measured** | pristine `git archive` copy of that commit | `dcc3d6a8…329ac` | `130c2e56…cdb6` |
| **new** — the promotion | this worktree, in place | `dcc3d6a8…329ac` | `130c2e56…cdb6` |

```
sha256  results/operators.json     dcc3d6a8f3c054582adf27b2822a7a5ec740c2758021b783ef4b6c2c3de329ac
sha256  plots/mesh_operators.svg   130c2e560cb1f0277249229e0aa0cfb07727772469a0f586d54610a46dc3cdb6
old arm   OLD_SWEEP_EXIT=0   CHECKS PASSED WITH 8 PINNED BAND MISSES (22/30 pre-registered bands met)
new arm   NEW_SWEEP_EXIT=0   CHECKS PASSED WITH 8 PINNED BAND MISSES (22/30 pre-registered bands met)
cmp results/operators.json    old vs new -> IDENTICAL
cmp plots/mesh_operators.svg  old vs new -> IDENTICAL
git status --porcelain examples/bench_mesh_operators/   ->  empty
```

**No digit moved.** The same `PASS`, the same `22/30`, the same eight pins, the
same empty `failures` and `withheld` lists, and every one of the 5 106 scalars in
the JSON — every residual at every rung, every fitted order, every
successive-pair order, every precondition — bit-identical. Every number in every
table in this file and in README.md re-prints as written. The new arm overwrote
both committed artefacts *in place* and git saw no change, which is the strongest
single statement available here.

The middle row is what makes the bottom row mean something: it shows the
committed artefact is reproducible *at all* on this host before the promotion is
introduced, so the bottom row's agreement is evidence about the refactor rather
than about the environment. And because both the cases and the fit ran on one
machine, nothing is left to a cross-host or cross-architecture explanation: the
arithmetic moved verbatim, summation order included, which is the part a refactor
of a face loop is most likely to disturb.

Two details of the old arm worth recording, because they are the sort of thing
that quietly invalidates a comparison. The pristine copy is **not** a git
worktree (`git rev-parse --show-toplevel` → `fatal: not a git repository`), which
is exactly the condition that used to make this gate dispatch to a `mac-run` that
could not work — see *The harness fault this gate used to report as a numerical
failure* above. Passing `--local` explicitly keeps both arms on the same dispatch
path, and the committed record's own `dispatch` block says which one that is:
`{"path": "local", "probe_rc": null, "reason": "--local given on the command
line"}`. Had the arms differed there, the JSON would not have matched, because
that block is *in* the hashed file.

### The rest of the gates, at the commit under review

Everything below was measured at the branch tip after every edit in this branch.
`main` moved **three times** under this branch (`caf0e40` → `80dbaaf` →
`3f42048`) and the comparison was redone on each, rather than carried over; the
three hashes never changed. Each line says which base it was measured on,
because one of them was not re-run on the last one.

```
cargo test --workspace && cargo test --release --workspace
                                 (mini-2, aarch64-apple-darwin, via mac-run)
  -> V4_MAC_EXIT=0; 60 suites, 386 passed, 0 failed, 20 ignored
     (the two runs concatenated: 30 suites / 193 passed each, debug and release,
      the same counts the x86_64 arm below reports)
     tests/operators_closed_form.rs: 19 tests, 19 passed, in both
     *Measured on base `80dbaaf`, not `3f42048`: both Macs were saturated
     (`active=5/4` and `4/4`) for the rest of this sitting. `3f42048` changes
     nothing under `crates/` and nothing in this bench — its diff against
     `80dbaaf` is other benches' `sweep.py`, `tools/benchcompare.py` and a new
     `proof/` directory — and the x86_64 `--workspace` arm below *was* re-run on
     `3f42048` and reports the same 30/193/0/10. That is the honest state: the
     aarch64 arm is one base behind, and nothing in between touches the code it
     compiles.*
P4EST_PREFIX=~/.local/p4est-validation cargo test --workspace
                                 (elizabeth-hpc, x86_64, rustc 1.96.1, build queue)
  -> V4_LOCAL_WS_EXIT=0; 30 suites, 193 passed, 0 failed, 10 ignored
     tests/operators_closed_form.rs: 19 tests, 19 passed
python3 examples/bench_mesh_operators/sweep.py --local   (elizabeth-hpc, x86_64)
  -> V4_SWEEP_EXIT=0; CHECKS PASSED WITH 8 PINNED BAND MISSES
     (22/30 pre-registered bands met)
     results/operators.json    -> dcc3d6a8…329ac   (the committed value)
     plots/mesh_operators.svg  -> 130c2e56…cdb6   (the committed value)
     git status --porcelain (whole worktree, after the in-place overwrite) -> empty
cargo clippy -p field_core -p bench_mesh_operators --all-targets -- -D warnings
  -> V4_CLIPPY_EXIT=0
cargo fmt -p field_core -p bench_mesh_operators -- --check
  -> exit 1, 139 sites — identical file-for-file *and* count-for-count to
     `origin/main`'s 139; only line numbers shift. This branch adds none.
cargo doc -p field_core --no-deps
  -> exit 0, 4 rustdoc warnings, all four pre-existing on `origin/main`
     (hierarchy.rs:60, invariance.rs:82, verify.rs:722, field_data.rs:317).
     The new `operators.rs` and the added `verify.rs` docs raise none.
python3 tools/registry.py check
  -> V4_REGISTRY_EXIT=0; 14 example directories, 14 fragments, 13 gates, INDEX.md fresh
```

All `mac-run` exit codes were read directly from `$?` with no pipe in between.

`--workspace` includes `field_p4est` and `examples/p4est_crossrank_halo`, which
are outside the default members because they link p4est; both Macs have p4est and
so does this box, at `~/.local/p4est-validation`. Without `P4EST_PREFIX` the
local run exits **101** in `field_p4est`'s build script, by that crate's design,
which is an environment statement rather than a test result.

**One red of this branch's, two that are not.**

- **This branch's, and fixed:** the new `tests/operators_closed_form.rs` added 12
  `cargo fmt --check` sites to a file set that is already repo-red. Formatted, so
  the complaint sets above are identical. `crates/field_core/src/operators.rs`
  was rustfmt-clean from the start, and the lines added to `verify.rs` and
  `lib.rs` add no site to either file's pre-existing count.
- **Not this branch's, and fixed anyway because it blocked the proof
  obligation:** `origin/main` at `3f42048` does not compile `cargo test
  --workspace` at all. `cfd-field-x-axis-grading-retry` added a required
  `x_edges` field to `UniformMeshConfig` and missed four call sites — two in
  `#[cfg(test)]` modules in `field_core` (`hierarchy.rs:844`, `verify.rs:1117`)
  that a plain `cargo build` never compiles, and two in example binaries outside
  the default members (`bench_amr_conservation/main.rs:797`,
  `bench_ghost_band_bc_order/src/main.rs:175`), the second of them the bench the
  immediately preceding goal had just added. Measured in a pristine `git archive`
  of `origin/main`: `cargo check --tests -p field_core` → **`CHECK_EXIT=101`**, so
  it is not an artefact of this branch. `x_edges: None` restores exactly the prior
  behaviour at all four, in **one separable commit**. It is also why the local
  suite count is 30/193 here against 29/180 earlier in this branch's history: the
  new bench's own tests could not be compiled before.
- **Not this branch's, and left alone:** `cargo clippy --all-targets -- -D
  warnings` on a Mac exits **101** on `clippy::manual_slice_fill` at
  `crates/field_core/src/operator.rs:191` (`CellVector::fill`), a line this
  branch does not touch, last modified by `3dac777`. The lint is new in clippy
  1.100, which is what the Macs run; the 1.96.1 on `elizabeth-hpc` that the gates
  are specified against does not have it. Carried as a FOLLOWUP.


### What the closed-form unit tests add that the ladder cannot

`crates/field_core/tests/operators_closed_form.rs` — 19 gates, every assertion an
exact value derived by hand *before* it was run. The reason they exist alongside
an 18-case MMS ladder is that a ladder cannot fail loudly on a dropped sub-face
area, a flipped scatter sign or a skipped volume division: any of those shifts a
fitted slope by less than the slack in any band here. An `assert_eq!` against a
closed form does fail loudly.

| gate | exact value, and why it is exact |
|---|---|
| `face_divergence`, uniform / stretched / 2:1 mesh | `F = [x², y², z²]` → exactly `2(x+y+z)`. `F·n` is *constant* on each side of a box, so the midpoint rule is exact; the divergence theorem makes the face sum exactly `V_c·avg_c(∇·F)`; the cell average of a linear function is its centroid value. A coarse side covered by four sub-faces is then a composite midpoint rule on a constant — still exact, which is what gates the sub-face area partition |
| `two_point_laplacian`, uniform / stretched | `u = x²` → exactly `2`; `u` linear → exactly `0` (which gates closed-cell face closure *through* the operator) |
| `two_point_laplacian` at a 2:1 interface | the hand-evaluated discrete values **1.75** (coarse cell) and **2.5** (jump-adjacent fine cell) against an exact `Δu = 2`, and exactly `2` one layer away. Gating the discrete value rather than a tolerance around `2` pins the arithmetic far tighter |
| `non_orthogonality`, orthogonal mesh | exactly `0` — see the caveat below |
| `non_orthogonality`, skewed pair | `6/8 = 0.75` and `|(0,3,4)|/8 = 0.625` by hand, and `√2/3` on all four sub-faces of a 2:1 interface |
| the 2:1 fixture itself | the face-area vectors sum to **exactly** zero on every owned cell, the volumes tile `[0,2]×[0,1]²` to exactly `2`, and there are exactly four jump faces — so the exactness arguments above rest on measured geometry rather than on the fixture being assumed correct |

Two findings came out of writing them, both recorded rather than smoothed over:

1. **`non_orthogonality` is bit-exactly `0` on an orthogonal mesh only when the
   face areas are dyadic.** `|A n̂| = sqrt(A·A)` is not bit-exactly `A` otherwise,
   so the unit normal is off by an ulp and a relative-`O(ε)` sliver of the
   *normal* component leaks into the transverse residual. This is why this bench
   pre-registered `nonorth_flat ≤ 1e-15` rather than `== 0`, and measured
   `2.098e-16`. The arithmetic is unchanged and the precondition is untouched;
   what changed is that the docs and the two gates now say which claim is which
   (`== 0` for `n` a power of two, `≤ 1e-15` otherwise).
2. **A stretched *mesh sequence* at fixed per-cell ratio is not second order.**
   `h_max` tends to a constant, so the error plateaus and a *correct* operator
   reads a low order off it. That is now gated rather than footnoted:
   `fixed_per_cell_ratio_is_not_a_second_order_sequence` builds the pathological
   sequence (1.12 per cell in y, 0.9 in z, at every `n`), runs
   `two_point_laplacian` on it over interior cells only, and requires the fitted
   order to be **outside** `[1.80, 2.20)` and below `1.70`. It prints what it
   measures, so the number is a run and not a recollection:

   ```
   fixed-per-cell-ratio sequence: order +1.016 from 2.331e-2 -> 1.153e-2
                             (elizabeth-hpc, x86_64, rustc 1.96.1, n = 8 -> 16)
   ```

   The caveat was already in the stencil analysis — it is the difference between
   this bench's `graded` family, which refines a *fixed* total expansion, and a
   naive one — and it is now a test, because the distinction is invisible in the
   code and anyone who gets it wrong will come looking for a bug in
   `field_core`.


## Reproducing

```sh
python3 examples/bench_mesh_operators/sweep.py --jobs 4     # through mac-run if usable
python3 examples/bench_mesh_operators/sweep.py --local      # here, unconditionally
cargo run --release -p bench_mesh_operators -- forest 16    # one case
```

The first form uses `mac-run` only if a trivial job through it exits 0, and says
which path it took either way; see
[README.md, *Local or remote, and how you can tell*](README.md#local-or-remote-and-how-you-can-tell).
To exercise the fallback without breaking anything:

```sh
cat > "$TMPDIR/stub-mac-run" <<'EOF'
#!/bin/sh
# answers --status like a healthy fleet, then fails every real job with 64
[ "$1" = "--status" ] && { echo "mini-1   OK    active=0/4"; exit 0; }
echo "mac-run: not inside a git worktree" >&2
exit 64
EOF
chmod +x "$TMPDIR/stub-mac-run"
BENCH_MAC_RUN="$TMPDIR/stub-mac-run" python3 examples/bench_mesh_operators/sweep.py --only uniform
```

The stub answers `--status` like a healthy fleet, so the probe gets past host
health and has to find out the hard way — which is the point: a `BAD` status is
only one of the ways `mac-run` can be unusable, and the 64 case shows up as
healthy right until a job is tried.

Nothing in the binary is random, threaded or timed, so the residuals are
reproducible bit-for-bit on the same host and toolchain. Across architectures the
last bits may differ (FMA contraction, libm); every band here has at least two
orders of magnitude of slack against that.