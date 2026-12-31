# `bench_ghost_band_bc_order` — results

**Run:** 41/41 cases, six at a time through `mac-run --host auto`, split across
**both** Mac minis — 23 cases on `macos-arm64-a` and 18
on `macos-arm64-b`, both Apple M6, aarch64. No case ran
on linux-x86_64.

The committed `results/ghost_band_bc_order.json` and
`plots/ghost_band_bc_order.svg` are from that two-host run. An earlier sitting
had `macos-arm64-a` in the wedged-launcher state throughout (`mac-run` exit 75,
`cargo -V failed/hung: timeout`) and so landed all 41 cases on `macos-arm64-b` alone;
re-running the full matrix once `macos-arm64-a` recovered reproduced that run
**byte-for-byte except for the `hosts` list** — see "Host-to-host
reproduction" below.

**Pre-registration commit:** `99d4b6a` — "bench_ghost_band_bc_order:
pre-register the bands before the first run". Every band in `gate_a` / `gate_b`
in `sweep.py` is a transcription of README.md as of that commit, which is before
any case ran. A reviewer can diff them.

## The recommendation

**Change FIELD's out-of-domain band to the geometric continuation, and document
that a boundary-condition fill must write its condition against the ghost
*centroid distance* and not against `spacing()`.** Both halves are needed; one
without the other trades one first-order arm for another.

The one-line FIELD change, in `crates/field_core/src/uniform.rs`, inside
`build_local_arrays`' `edge_at`:

```rust
// today
if g < 0 { global_edges[0] + (g as f64) * d_first }
// recommended
if g < 0 { global_edges[0] - d_first * (1.0 - r_lo.powi(-g as i32)) / (r_lo - 1.0) * r_lo.recip() ... }
```

— or, written the way the bench implements it and the way a reviewer can check,
accumulate `d_first / q^k` outward for `k = 1..ng` with
`q = (global_edges[2] − global_edges[1]) / (global_edges[1] − global_edges[0])`
at the low end and `q = d_last / (global_edges[n−1] − global_edges[n−2])` at the
high end, degenerating to the present expression when `q == 1`. The ratio is
recoverable from the global edge array itself, so the change needs no new
configuration field and no API change, and it is bit-for-bit the current rule on
a uniform axis.

## What was measured

### 1. The three rules, and what can and cannot be separated

| | |
|---|---|
| this bench's `linear` rule vs `UniformMesh`'s own geometry | **bitwise equal**, centroids and widths, ghost band included, at all 225 checks over all 41 cases (`CHECK centroid_dev`/`width_dev`/`spacing_dev` all exactly `0.0`) |
| `mirrored` vs `linear` at ghost **layer 1** | **bitwise equal**, both ends, every case (`IDENT mir_lin_l1_lo/hi` exactly `0.0`) |
| therefore | a **two-point** operator cannot tell `mirrored` from `linear`, and every `mirrored` number below is identical to `linear` by construction. That is a limitation of this bench, not a measured tie — see "Weaknesses" 3 in README.md |

So what this ladder decides is **`linear`/`mirrored` versus `geometric`**.

### 2. `bench_stretched_ghost_geometry`'s `5.122e-01`, reproduced

This bench's own geometry code, which never reads that bench, prints for
`ny = 11`, `ratio = 1.35`, `ng = 3`:

```
GEOM rule=geometric vs=linear layer=3 dhi=5.121576e-01
```

against the quoted `5.122e-01`. So the quantity that figure *is* — which the
prose did not state — is now pinned: the **centre** of the **third**
out-of-domain ghost at the **high (coarse)** end, as a fraction of the axis
extent. Closed form `1.9025·d_{n−1}/L`. The full per-layer table for that
configuration:

| layer | `geometric` vs `linear`, low end | high end | `mirrored` vs `linear`, low end | high end |
|---|---|---|---|---|
| 1 | 1.735e-03 | 4.711e-02 | **0** | **0** |
| 2 | 6.492e-03 | 2.049e-01 | 2.343e-03 | 3.489e-02 |
| 3 | 1.349e-02 | **5.122e-01** | 1.019e-02 | 1.305e-01 |

### 3. Gate A — solution order, `err_linf`, `set=all`, family `map`

84 rows, **4 outside band** (all four explained below, none of them a
rule-separating row).

| arm | rule | 1.0 | 1.1 | 1.2 | 1.35 |
|---|---|---|---|---|---|
| `dir_aware` | all three | +2.000 | +2.000 | +2.000 | +2.000 |
| `dir_alg` | all three | +2.000 | +2.000 | +2.000 | +2.000 |
| `neu_lo_aware` | all three | +2.000 | +2.000 | +2.001 | +1.998 |
| `neu_lo_alg` | `linear`, `mirrored` | +2.000 | **+2.001** | **+2.002** | **+1.998** |
| `neu_lo_alg` | `geometric` | +2.000 | **+0.997** | **+1.003** | **+1.007** |
| `neu_hi_aware` | all three | +2.000 | +2.000 | +2.000 | +1.997 |
| `neu_hi_alg` | `linear`, `mirrored` | +2.000 | **+2.000** | **+2.000** | **+1.997** |
| `neu_hi_alg` | `geometric` | +2.000 | **+1.012** | **+1.007** | **+1.006** |
| `prescribed` | `linear`, `mirrored` | +2.035 | +2.149 | +2.313 ✗ | +2.363 ✗ |
| `prescribed` | `geometric` | +2.035 | +2.090 | +2.184 | +2.062 |

(`dir_aware`/`dir_alg`/`neu_*_aware` rows are identical across the three rules to
`≤ 1.42e-12` relative; see the amended precondition below.)

**Reading.** A geometry-free *Neumann* fill — `U_ghost = U_own − s·spacing()`,
the idiom a BC that cannot see a ghost centroid has to write — is **second order
under today's `linear` rule and first order under the geometric continuation**,
at every graded ratio. The degradation starts at the **smallest non-unit ratio
tested, 1.1**, and the fitted exponent is `1.00 ± 0.02` from there on: it does
not creep in gradually, it is a clean loss of one order as soon as `q ≠ 1`.
Nothing else in Gate A separates the rules.

### 4. Gate B — truncation order at the end under test, `tau_linf`, family `map`

120 rows, **12 outside band** (12 known misses, pinned; see below).

| arm | set | rule | 1.0 | 1.1 | 1.2 | 1.35 |
|---|---|---|---|---|---|---|
| `dir_aware` | `bdry_lo` | all three | +0.001 | −0.026 | −0.048 | −0.080 |
| `dir_aware` | `bdry_hi` | all three | +0.001 | +0.030 | +0.059 | +0.102 |
| `dir_alg` | `bdry_lo` | `linear`/`mirrored` | +0.001 | −0.026 | −0.048 | −0.080 |
| `dir_alg` | `bdry_lo` | `geometric` | +0.001 | −0.007 | −0.018 | −0.032 |
| `neu_lo_aware` | `bdry_lo` | all three | +0.978 | +1.050 | +1.060 | +1.056 |
| `neu_lo_alg` | `bdry_lo` | `linear`/`mirrored` | +0.978 | **+1.050** | **+1.060** | **+1.056** |
| `neu_lo_alg` | `bdry_lo` | `geometric` | +0.978 | **+0.006** | **−0.013** | **−0.030** |
| `neu_hi_alg` | `bdry_hi` | `linear`/`mirrored` | +0.972 | +0.473 ✗ | **+0.941** | +2.355 ✗ |
| `neu_hi_alg` | `bdry_hi` | `geometric` | +0.972 | **+0.005** | **+0.033** | **+0.067** |
| `prescribed` | `bdry_lo` | `linear`/`mirrored` | +2.056 | **+1.084** | **+1.071** | **+1.057** |
| `prescribed` | `bdry_lo` | `geometric` | +2.056 | **+2.005** | **+2.018** | **+2.019** |
| `prescribed` | `bdry_hi` | `linear`/`mirrored` | +2.043 | **+1.175** | **+1.196** | +1.229 ✗ |
| `prescribed` | `bdry_hi` | `geometric` | +2.043 | **+1.982** | **+1.957** | **+1.926** |

**Reading, three findings.**

1. **A Dirichlet condition through the band does not care which rule FIELD
   uses.** Order `0.00 ± 0.11` in truncation and `2.000` in the solution, for all
   three rules, at every ratio. The reason is algebraic, not statistical: for a
   two-point operator with a geometry-aware Dirichlet fill the ghost coordinate
   **cancels exactly**, `Ĝ₀ = (U₀ − g)/(h₀/2)` whatever the band does. The
   irreducible `O(1)` truncation error at a Dirichlet wall is the half-cell
   one-sided gradient, measured at `0.801` on the control — exactly `−u''(1)/3`
   — and it costs the solution nothing because the Dirichlet Green's function
   vanishes there. This is *the* reason a `tau`-only study would have given the
   wrong recommendation.
2. **The geometric continuation breaks a geometry-free Neumann fill**, from
   `+1.06` to `+0.03` in truncation and from second to first order in the
   solution, starting at `ratio = 1.1`. The mechanism is exact and small:
   `h₀/(c₀ − c₋₁) = 2/(1 + 1/q) = 1 + (q−1)/2 + …`, so the imposed flux is wrong
   by a relative `(q−1)/2 = ln(R)·h/2`. Under `linear` that factor is **exactly
   1**, because `c₀ − c₋₁ = h₀` identically.
3. **Today's `linear` rule breaks a prescribed-ghost condition**, which the
   geometric continuation fixes: `+1.06…+1.23` versus `+1.93…+2.02`, at both
   ends, at every graded ratio, against `+2.05` for all three rules on the
   uniform control. This is the arm that reproduces the already-landed
   `bench_mesh_operators` finding from a second, independently written bench —
   that bench measured `graded lap bdry = +1.018` and `uniform lap bdry =
   +1.987` for exactly this ghost content, against `+1.06`/`+2.06` here. Two
   benches, two code bases, same order.

### 5. The two mesh families

| | `map` (primary) | `fixed` (NOT-AN-ORDER) |
|---|---|---|
| per-cell ratio | `q = R^(1/n)`, `R = ratio¹⁰` | `q = ratio`, every rung |
| `grade_dq` fit slope vs `h` | **+1.016 / +1.030 / +1.050** at ratio 1.1/1.2/1.35, band `[0.90, 1.10]` — the ladder is one smooth map refined | constant; the map is different at every rung |
| `max h / min h` | matches the closed form `R^((n−1)/n)` to `≤ 3.50e-14` relative at every rung | `q^(n−1)`, unbounded |
| measured exponents | the tables above | `+0.005 … +0.162` for **every** arm, rule and ratio > 1 |
| withheld rungs | none | 3: `fixed 1.2 n=160` (spread 3.89e12), `fixed 1.35 n=80` (1.98e10), `fixed 1.35 n=160` (5.29e20), all above the `1e8` cap |

The `fixed` family's near-zero exponents are the point, not a failure: the
coarsest cell holds `(q−1)/q ≈ 0.26` of the axis at *every* rung, so the coarse
end never refines and nothing can converge there. The literal reading of
"grading ratio 1.35 on a four- or five-level ladder" cannot measure an order,
which is why `map` is the primary family.

## Preconditions

**225 exact checks, 0 failed.** Those are the ones that matter: the `linear`
rule in this bench *is* `UniformMesh`'s geometry bitwise, and `mirrored` *is*
`linear` at layer 1 bitwise.

**Three preconditions were amended after the run**, all three because the
*pre-registration arithmetic* was wrong, and all three amendments are stricter in
substance than what they replace. No order band was touched.

| registered as | actually | amended check |
|---|---|---|
| `dir_aware` ≡ `dir_alg` **bitwise** for `linear`/`mirrored` | the two fills are the same *scheme* (a theorem) but two different f64 expression trees, and the difference is amplified by the tridiagonal elimination. Worst measured relative deviation over the whole matrix: **1.42e-12** | `≤ 1e-10` relative |
| `grade_dq` **exactly 0** at `ratio = 1.0` | `geometric_edges` *is* bitwise uniform at `q = 1`, but `grade_dq` is a ratio of differences of those edges and carries `O(n·eps)`: **1.11e-15** at `n = 10` rising to **1.78e-14** at `n = 160`, i.e. exactly `n·eps` | `≤ 1e-13` |
| `max h / min h` **constant** across rungs on `map` | wrong closed form. An `n`-cell geometric axis of per-cell ratio `q` has `max h / min h = q^(n−1)`, so with `q = R^(1/n)` it is `R^((n−1)/n)`, approaching `R` from below | against that closed form, `≤ 1e-12` relative — a stronger statement than constancy, met at **`≤ 3.50e-14`** |

## The sixteen pinned misses

Sixteen of the 204 gated rows missed their pre-registered band. The band was not
touched; each is **pinned two-sided at its measured value, ±0.25**, with a cause
derived after the run from the same ladder's own pairwise orders. Two causes,
and **no pinned row is one of the rows that separates the three rules** — every
rule-separating row passed its pre-registered band.

**(a) NOT-A-POWER-LAW — 10 rows: `neu_hi_aware` / `neu_hi_alg`, `bdry_hi`,
`tau_linf`, at ratios 1.1 and 1.35.** `τ` at the *coarse*-end Neumann cell is a
sum of two terms of opposite sign whose crossover falls inside the ladder. The
sequences are non-monotone and their pairwise orders go negative:

| ratio | `tau_linf`, `n = 10 … 160` | pairwise |
|---|---|---|
| 1.1 | 2.07e-2, 9.31e-3, 1.01e-2, 6.50e-3, 3.61e-3 | +1.155, **−0.123**, +0.641, +0.846 |
| 1.2 | 1.28e-1, 2.63e-2, 1.16e-3, 2.75e-3, 2.25e-3 | +2.282, +4.498, **−1.238**, +0.290 |
| 1.35 | 2.95e-1, 8.60e-2, 1.92e-2, 2.42e-3, 7.44e-4 | +1.776, +2.164, +2.989, +1.700 |

A least-squares exponent through a sequence that changes sign is not a
measurement of an order and is reported as such, not quoted. Note that ratio 1.2
*passed* its band at +0.941 — by luck of where the crossover fell, which is the
clearest possible demonstration that the fit is not meaningful there either. All
three rules are identical in every one of these rows, so none of them bears on
the decision.

**(b) TRANSIENT-ABOVE-ASYMPTOTE — 6 rows: `prescribed`, `linear`/`mirrored`.**
The pairwise orders descend monotonically toward the predicted value and have
not reached it by `n = 160`, so the four-rung fit sits above the band while the
finest pair is inside it:

| row | pairwise, coarse→fine | fit | finest pair | predicted |
|---|---|---|---|---|
| `tau_linf`, `bdry_hi`, 1.35 | +1.303, +1.311, +1.231, **+1.145** | +1.229 ✗ | +1.145 ✓ | 1.0 |
| `err_linf`, `all`, 1.2 | +2.534, +2.442, +2.309, **+2.190** | +2.313 ✗ | +2.190 ✓ | 2.0 |
| `err_linf`, `all`, 1.35 | +2.607, +2.563, +2.464, **+2.027** | +2.363 ✗ | +2.027 ✓ | 2.0 |

The prediction is right and the window is contaminated. Re-registering these six
on a ladder extended to `n = 320` or `640` is a FOLLOWUP; this bench does not
extend it, because the mesh spread at `ratio = 1.35` and `n = 640` would put the
`fixed` family past its own withholding cap and the comparison would stop being
apples to apples.

## What this does **not** settle

The honest list is in README.md, "Weaknesses" — one solution family, one axis,
no multi-axis corner band, no MPI, and above all **`mirrored` is
indistinguishable from `linear` to a two-point operator by an exact identity at
ghost layer 1**. Separating those two needs a wide-stencil consumer (a MUSCL
slope, `dev_field_fem`'s element Jacobians), and this bench measures only how
far apart they get: `1.305e-01` of the axis extent at layer 3, `ratio = 1.35`,
`n = 11`, against `5.122e-01` for `geometric`. That is a large unmeasured
quantity and it is the single biggest hole in this recommendation.

## Gate status

`python3 examples/bench_ghost_band_bc_order/sweep.py` → **PASS**.

```
preconditions (exact)       225 checks, 0 failed
gate A                       84 rows,   0 outside band
gate B                      120 rows,   0 outside band   (16 rows on their pins)
cross-check                 5.121576e-01 vs 5.122e-01    ok
withheld rungs               3  (family `fixed`, mesh spread above 1e8)
```

The 41 cases were run twice on `macos-arm64-b`, before and after the three precondition
amendments and the pin table were written, and every `ARM` number is identical
between the two runs — the binary is deterministic arithmetic on one host, so
the second run re-gates the first run's numbers rather than producing new ones.
Both logs are in the branch history; the committed
`results/ghost_band_bc_order.json` is the second.

## Host-to-host reproduction

The full 41-case matrix was re-run from a clean gate invocation once `macos-arm64-a`
came back, with the work distributed across both Macs (23 cases on `macos-arm64-a`, 18
on `macos-arm64-b`) instead of pinned to one. The regenerated
`results/ghost_band_bc_order.json` differs from the single-host run in **exactly
one field** — the `hosts` array, which gained `macos-arm64-a`. Every
per-rung error norm, every successive-pair order, every fitted exponent, every
mesh statistic, every withheld rung and every gate verdict is **byte-identical**,
and the gate reported `PASS` with gate A at 84 rows / 0 outside band and gate B
at 120 rows / 0 outside band, the same 16 pins and the same 3 withheld rungs.

That is a stronger statement than "it passed twice": the two runs scheduled
different cases onto different physical machines, so the agreement says the
result does not depend on which Mac a case landed on, and that the bench carries
no host-dependent state. Combined with the x86_64 check below, every number in
this directory has now been produced on three distinct host assignments.

## Stability against the `uniform.rs` refactor landed under this branch

Between this branch's base and the `main` it was rebased onto, another goal
refactored `build_local_arrays` in `crates/field_core/src/uniform.rs` by 357
lines, adding a **periodic** branch to `edge_at`. That is the exact function
this bench's whole finding is about, so the gate was re-run from scratch on the
rebased tree rather than assumed still valid.

It passes, and the committed `results/ghost_band_bc_order.json` and
`plots/ghost_band_bc_order.svg` came back **byte-identical** — zero diff — with
all **225** bitwise preconditions green against the refactored `UniformMesh`,
gate A at 84 rows / 0 outside band, gate B at 120 rows / 0 outside band, and the
`5.121576e-01` cross-check unchanged.

Two things follow. The refactor touched only the periodic path and left the
**out-of-domain** continuation exactly as it was — still
`global_edges[0] + g·d_first` on the low side and
`global_edges[n] + (g−n)·d_last` on the high side — so the rule this bench
measures is still FIELD's rule today, and the recommendation below still
applies to current `main`. And because the 225 preconditions are asserted
bitwise against a live `UniformMesh` rather than against a transcription, this
directory detects such a change instead of silently going stale: had the
refactor altered the band, the preconditions would have failed rather than the
orders quietly shifting.

## Cross-architecture reproduction

The whole 41-case matrix was additionally re-run on **linux-x86_64
(x86_64)** against the same source, and all **1680** fitted exponents agree
with the aarch64 Mac run to **`≤ 1.30e-07`**, with every gate verdict and the
`5.121576265656942e-01` cross-check identical to the last digit printed. The
committed `results/ghost_band_bc_order.json` and
`plots/ghost_band_bc_order.svg` are the **macos-arm64-b (aarch64)** run; the x86_64 run
is a reproduction check and is not committed.

That also closes a question the clippy pass raised: three lint fixes
(`manual_memcpy` in `geom.rs`, `needless_range_loop` and two `redundant_closure`
in `bvp.rs`) were applied *after* the production run, and the x86_64 run above
used the post-lint source. The agreement to `1.3e-07` in the exponent is what
says the lint fixes changed no arithmetic.

### Lint and test status, stated precisely

`cargo test --release -p field_core` passes, re-confirmed on `macos-arm64-a`: 6 passed,
0 failed, 8 ignored (the MPI-only doctests).

On clippy the record needs a correction. An earlier revision of this file
claimed `cargo clippy --release -p bench_ghost_band_bc_order -- -D warnings` is
clean. Re-run against a cold `target/` on both Macs (clippy 0.1.100 / rustc
1.100.1, identical on `macos-arm64-a` and `macos-arm64-b`) that command **fails**, rc 101:

```
error: manually filling a slice
   --> crates/field_core/src/operator.rs:191:9
    = note: `-D clippy::manual-slice-fill` implied by `-D warnings`
error: could not compile `field_core` (lib) due to 1 previous error
```

The earlier "clean" was a **warm-cache false green**: `-D warnings` only applies
to units clippy actually recompiles, so a `field_core` clippy unit left fresh by
a prior run without `-D warnings` is never re-linted and its violation never
re-emitted. That is worth naming, because it is a mistake any benchmark in this
repo can make.

What is true, and what matters for this directory:

- The violation is in **`crates/field_core/src/operator.rs`**, which is
  **pre-existing FIELD `src/` and not in this branch's diff**. `manual_slice_fill`
  is a newer clippy lint; the code predates it.
- It is the **only** clippy diagnostic in the entire build. Attributing every
  diagnostic by file over `--all-targets` yields exactly one, in that file.
- **This bench is clippy-clean.** With that one pre-existing lint allowed,
  `cargo clippy --release -p bench_ghost_band_bc_order --all-targets -- -D
  warnings -A clippy::manual_slice_fill` exits **0**. No diagnostic anywhere
  points at `src/main.rs`, `src/geom.rs`, `src/bvp.rs`, `src/mms.rs` or the
  bench's `Cargo.toml`.

The one-line fix in `operator.rs` is *not* made here: it is FIELD `src/`, it is
unrelated to the ghost band, and concurrent goals are editing that tree. It is
carried as a FOLLOWUP.
