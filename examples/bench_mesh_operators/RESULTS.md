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

PLACEHOLDER_E2E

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

## Reproducing

```sh
python3 examples/bench_mesh_operators/sweep.py --jobs 6     # through mac-run
python3 examples/bench_mesh_operators/sweep.py --local      # here
cargo run --release -p bench_mesh_operators -- forest 16    # one case
```

Nothing in the binary is random, threaded or timed, so the residuals are
reproducible bit-for-bit on the same host and toolchain. Across architectures the
last bits may differ (FMA contraction, libm); every band here has at least two
orders of magnitude of slack against that.
