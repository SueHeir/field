# `bench_multigrid_vcycle` — what a V-cycle on FIELD's `MeshHierarchy` actually converges at

**Evidence tier: *Analytical*.** The reference is a published convergence factor
for a named scheme on a named model problem, taken from a primary text by page
and equation, not from FIELD and not from another FIELD code path.

**Status: see [`RESULTS.md`](RESULTS.md)** for the measured table, the host it
was measured on, and the PASS/FAIL per ladder. This file is the design: what is
claimed, what it is judged against, how the factor is measured, and where the
test is weak.

**In one line:** the cycle is bitwise rank-invariant at 1, 2 and 4 ranks; with a
proper prolongation and Briggs' two-dimensional Jacobi weight it **meets** his
Table 4.2 factor on the uniform ladder at 3, 4 and 5 levels; and with the
substrate's own `MeshHierarchy::prolong` it **misses on every case and diverges
with damped Jacobi**, which is a result about FIELD's prolongation and is
recorded as one. In numbers: 0 of the 48 cases of the main matrix and 6 of the 24
cases of the Jacobi-weight arm meet the band. The sweep exits 0 because every miss
is held at a recorded pin, not because the band is met.

---

## The gap this closes

Both `examples/VERIFICATION.md` entries that name `MeshHierarchy` gate its
**transfer pair**: `restrict` and `prolong` are exact to round-off on four
levels, and the coarse-fine transfer conserves what it should. Nothing in FIELD
drove the ladder from a *solver*, so there was no convergence-rate claim for it
anywhere — and a transfer pair that is individually exact tells you nothing about
the rate of the cycle built on it. This benchmark is that claim.

It adds no physics to the substrate. Everything grid-shaped comes from
`field_core`:

| piece | where it comes from |
|---|---|
| the levels, and the 2:1 relation between them | `field_core::MeshHierarchy` |
| coarse-grid right-hand side | `MeshHierarchy::restrict` (cell-centred full weighting = volume-weighted child mean) |
| coarse-grid correction transfer | `MeshHierarchy::prolong` (piecewise-constant injection, `--prolong injection`) or `MeshHierarchy::prolong_multilinear` (cell-centred multilinear, `--prolong bilinear`) |
| the ghost exchange the smoother rides on | each level's `field_core::HaloPlan` + `halo_exchange_forward` |
| the operator `A` | `examples/matrixfree_laplacian::FvNegativeLaplacian` |
| the partition-independent iterate digest | `field_core::partition_digest` |

The example contributes the cycle (`src/vcycle.rs`) and the two relaxation
schemes. It originally also carried a *control* prolongation; that has since been
promoted into `field_core` as `MeshHierarchy::prolong_multilinear` (see
[*Promotion of the control into `field_core`*](RESULTS.md#promotion-of-the-control-into-field_core)
in `RESULTS.md`). One substrate addition was needed and is in this
PR: `MeshHierarchy::try_from_base_decomposed`, which builds this rank's partition
of every level with the same process grid throughout, so each level carries a
halo plan whose links address the same neighbours the fine level's do. The
pre-existing `from_base` builds serial levels with empty halo plans — enough to
gate the transfer operators, not enough to carry a smoother. See **Second
consumers** below for why that belongs in `field` rather than here.

## The band, and where every number in it comes from

Primary source: **W. L. Briggs, V. E. Henson and S. F. McCormick, *A Multigrid
Tutorial*, 2nd edition, SIAM, 2000.** Read for this benchmark (the corrected
printing hosted for CU Boulder APPM 6640), not recalled. The transcription and
the full page/equation citations are in the header comment of
[`src/main.rs`](src/main.rs); the short version:

* **The problem** is Briggs' equation **(4.8)**, p. 64:

  ```
  -u_xx - u_yy = 2[(1 - 6x²)y²(1 - y²) + (1 - 6y²)x²(1 - x²)]   in Ω
  u = 0                                                          on ∂Ω
  Ω = { (x,y) : 0 < x < 1, 0 < y < 1 }
  ```

  with analytic solution `u(x,y) = (x² - x⁴)(y⁴ - y²)`. Both are transcribed into
  `mms_source` and `mms_exact`.

* **The table** is **Table 4.2, p. 67**: *"Average convergence factors over five
  V-cycles on model problem (4.8) for various combinations of relaxation,
  restriction, and interpolation operators."* The column used is **Full
  Weighting restriction + Linear interpolation**, the nearest pair to FIELD's:

  | (ν₁,ν₂) | Jacobi | GS | RBGS |
  |---|---|---|---|
  | (1,0) | 0.49 | 0.33 | 0.21 |
  | (1,1) | **0.35** | 0.14 | **0.06** |
  | (2,1) | **0.24** | 0.08 | **0.04** |

  The four bold entries are the bands. `ω = 2/3` for damped Jacobi is from
  **p. 21** (*"Solving this equation for ω leads to the optimal value ω = 2/3"*),
  as is the smoothing factor 1/3.

* **Table 4.2 is not an asymptotic factor, and the book says so.** Its entries
  are averages over five V-cycles, so they include the transient. Table 4.1
  (p. 65) is the *same* scheme as the Table 4.2 entry `0.04` — V(2,1), RBGS, full
  weighting, linear, problem (4.8) — and p. 66 reads: *"This constant value is a
  good estimate of the asymptotic convergence factor of the scheme (approximately
  0.07) for this problem."* For the one cell where the text gives both, the
  asymptotic factor is **0.07** and the five-cycle average is **0.04**.

  So gating a measured asymptotic factor straight against Table 4.2 would demand
  something stricter than the book's own asymptotic number, on the book's own
  problem. **Two quantities are measured and gated separately**, both fixed
  before the first production run:

  | reported | what it is | band |
  |---|---|---|
  | `rho_table` | Briggs' quantity, run as he states it: six V-cycles on problem (4.8) from a pseudo-random initial guess, averaged over the last five | the Table 4.2 entry, **exactly, with no widening** |
  | `rho_asym` | the asymptotic factor, over a residual-history window that has actually settled | `1.75 ×` that entry, where `1.75 = 0.07/0.04` is the text's own ratio of its own two numbers |

  The uniform 1.75 is itself an assumption: the book measures it for one cell and
  nowhere else. That is listed under **weaknesses**, not buried in a constant.

  A case PASSes only if **both** verdicts pass.

### Why the random initial guess is Briggs' and not a choice

Table 4.1's cycle-0 error norms are 5.45e−01, 5.61e−01, 5.72e−01 and 5.74e−01
for n = 16, 32, 64, 128 — converging on 1/√3 = 5.7735e−01, the rms of a uniform
draw on [−1, 1]. A zero initial guess would have put that column at the norm of
the exact solution, about 5e−03. So the initial guess here is pseudo-random too:
splitmix64 keyed on the **global** cell index, so it is a function of the index
and nothing else and the rank-invariance arm is comparing the same problem.

### The Jacobi weight is the one number the text does not pin down

This matters enough to be a separate arm of the benchmark, because it turned out
to decide whether the Jacobi band is reachable at all.

Briggs derives `ω = 2/3` on **p. 21**, and the derivation is for the
**one-dimensional** model problem of Chapter 2. His Chapter 4 **Exercise 8(c),
p. 70** redoes exactly that calculation in **two** dimensions for the same
weighted Jacobi scheme and gets a different answer: *"Show that the optimal
smoothing factor is obtained with ω = 4/5 and that its value is
μ = |G(±π, ±π)| = 0.6."*

Model problem (4.8) **is** two-dimensional. And the text never states which
weight the Jacobi rows of Table 4.2 were run at — the only ω named anywhere near
that experiment is the `2/3` of the one-dimensional illustration on p. 61. So the
Jacobi band has an input this benchmark cannot resolve from the primary source,
and both candidate values are the source's own.

**It is not resolved by choosing.** The whole Jacobi matrix is run at both
weights, against the same band, unwidened:

```sh
--omega 2_3    # Briggs p. 21, the 1-D optimum        (the default; the 48-case matrix)
--omega 4_5    # Briggs Exercise 8(c) p. 70, the 2-D optimum   (24 extra cases)
```

`--omega` takes only those two tags, not a free float, deliberately: a tunable
weight would make the band's citation a fiction. The flag is a choice between two
transcribed numbers.

That arm is what resolved the two closest misses in this benchmark — see
[`RESULTS.md`](RESULTS.md) §2. At `ω = 2/3` the uniform bilinear Jacobi cases
missed `rho_table` by 2–3% (0.359 against 0.35); at `ω = 4/5` they **meet the
band** (0.309 against 0.35), on both schedules and at all three level counts. The
near-miss was the weight. The injection arm, by contrast, misses at **both**
weights and keeps degrading with every level added at both, which is what
excludes the weight as the explanation for *that* miss.

## Measuring a factor over a window that is actually asymptotic

`rho_asym` is **not** the first cycles, and not the whole history. A ratio index
`i` (cycle `i` → `i+1`) is eligible when `i ≥ 1`, when `res[i+1]` is still above
`res[0]·1e-16` (below that a relative residual carries no precision), and when
the ratio is finite and positive. Among contiguous eligible runs, the window is
the one that **ends latest**, and among windows with that end the **longest**,
subject to holding at least **5** ratios whose max/min is within **1.10**. The
factor is the geometric mean over it. If no such window exists the case reports
`window_settled: false` and the sweep **fails** it rather than quoting a tail
estimate as a rate.

Two things about that rule were learned from the book rather than asserted, and
both are now gates on the measurement itself:

* `briggs_table_4_1_reproduces_his_own_quoted_asymptotic_factor` feeds the
  measurement Briggs' own n = 64 residual column and requires it to land on the
  0.07 that p. 66 calls asymptotic — not the 0.04 of Table 4.2, and not the 0.01
  of the first cycle.
* That test is what caught two defects in the first version of the picker: a
  machine-precision floor of `1e-12` (which discards the very cycles the book
  calls asymptotic, since his plateau lives between relative 1e-13 and 1e-17),
  and a window that was only ever allowed to run to the end of the data (so one
  round-off ratio in the tail made every candidate fail the spread test and no
  window was ever found at all).

The factor arm itself is measured on the **homogeneous** problem `A u = 0` from
the same random guess, which is the standard way to get a cycle's own
amplification factor: there is no discretisation-error floor for the residual to
stall on — Briggs' Table 4.1 hits one at 1e−6 and marks the rest with `*` — so
the window is long and the rate is the operator's rather than the right-hand
side's. Problem (4.8) is then solved separately, both for `rho_table` and as the
check that the cycle is solving the problem the band was measured on rather than
converging quickly to the wrong thing (`mms_discrete_l2_error`).

## Rank invariance: the cycle, not just the transfer

The smoother rides on the halo exchange, so a decomposition-dependent ghost value
is a decomposition-dependent *solver*. The gate: the same case at **1, 2 and 4
ranks** must produce the same iterate history **to round-off** — compared on the
per-cycle global iterate sum and on the residual norm, at a relative tolerance of
`1e-11`, over every cycle and not only the last. Process grids are `[1,1,1]`,
`[2,1,1]` and `[2,2,1]`, chosen rather than factored so the 4-rank case cuts the
**stretched** y axis as well as x, which is where a ghost-geometry defect on a
stretched mesh shows up.

Both smoothers are designed to make this exact, which is why only these two are
offered:

* **Damped Jacobi** reads only the previous iterate, so each cell's update is the
  same arithmetic on the same values under any decomposition. One exchange per
  sweep.
* **Red-black Gauss–Seidel** updates one colour from the other colour only, with
  an exchange **between** the colours, so every cell — owned or ghost — holds the
  value a serial run would have. The colouring is by **global** index parity; a
  local-parity colouring would flip colours at a rank seam and silently become a
  different operator. Two exchanges per sweep.
* **Lexicographic Gauss–Seidel is deliberately absent.** Distributed lexicographic
  GS is not the serial operator — it degenerates to block-Jacobi-over-GS, whose
  iterate history depends on the partition by construction. Briggs' `GS` row
  (0.14 at V(1,1), 0.08 at V(2,1)) is therefore **not** a band anything here is
  measured against.

The sweep also records whether each multi-rank arm agreed **bitwise** on every
`iterate_digest`. That is strictly stronger than the gate asks for and is
reported as an observation, not required: MPI changes the summation order of the
gathered field, so exact equality is not the right requirement even where it
holds.

## The control prolongation, and what it is for

`MeshHierarchy::prolong` is piecewise-constant injection. Table 4.2 has **no
column** for a piecewise-constant interpolation — linear is the lowest order the
book tabulates — so the prediction, recorded before the first run, is that the
substrate's prolongation misses the band. What the same table *does* show is what
happens when the **restriction** is degraded to injection: RBGS diverges at all
three schedules and Jacobi diverges at (1,0) (*"The dashes indicate divergent
schemes"*). The text's own evidence is therefore that a cycle's fate is decided
by the quality of its transfer pair rather than by its smoother.

So the whole matrix is run twice: once with `--prolong injection` (the substrate
operator, the thing under test) and once with `--prolong bilinear`, a cell-centred
multilinear interpolation — originally implemented in `src/vcycle.rs`, now
`field_core`'s `MeshHierarchy::prolong_multilinear`, moved there verbatim once
this benchmark showed `prolong` diverging. If injection misses and
bilinear hits, the limit is the substrate's prolongation; if both miss, the cycle
or the operator is wrong. Which of the two it is changes what a consumer should
do, so the benchmark measures it instead of arguing it.

**Measured outcome: injection misses, bilinear hits.** With the control
prolongation, damped Jacobi on the uniform ladder reaches
`rho_table = 0.309 / 0.184` against bands of `0.35 / 0.24` at V(1,1) / V(2,1) —
inside the band, at all three level counts, at Briggs' two-dimensional weight.
With the substrate's injection the same cycle diverges. The cycle, the
restriction, the halo exchange, the coarse solve and the recursion are therefore
not the limit; `MeshHierarchy::prolong` is.

## The matrix

`nx = ny = 64`, `nz = 1` (a genuinely two-dimensional problem: an axis whose
global cell count is 1 is inactive in the operator), `ng = 1`, `HaloTopology::Full26`.

| axis | values |
|---|---|
| geometry | `uniform`, `stretched` |
| levels | 3, 4, 5 |
| schedule | V(1,1), V(2,1) |
| smoother | damped Jacobi, red-black Gauss–Seidel |
| Jacobi weight | ω = 2/3 (p. 21, 1-D optimum) over the whole matrix; ω = 4/5 (Ex. 8(c) p. 70, 2-D optimum) over the Jacobi part of it |
| prolongation | `injection` (`MeshHierarchy::prolong`, the conservative transfer under test), `bilinear` (`MeshHierarchy::prolong_multilinear`, the control, now also a substrate operator) |
| ranks (invariance arm) | 1, 2, 4 |

48 factor cases, 24 Jacobi-weight sensitivity cases and 24 rank-arm cases. 64 is the smallest resolution that
divides by `decomp[axis]·2^(levels−1)` for every pair in the matrix:
5 levels over a 2×2 grid leaves 2 local cells per axis on the coarsest level,
which is `ng = 1` plus one interior cell. `try_from_base_decomposed` refuses a
ladder that does not nest, so a smaller choice would turn into a refused case
rather than a quiet wrong answer — but it would also leave the 5-level arm
unmeasured.

The **stretched** ladder grades the y axis geometrically at a *fixed total*
stretch `h_max/h_min = 4`, held constant across level counts on purpose: a fixed
*per-cell* ratio would make the ladders different geometries rather than one
geometry resolved several ways, and no statement across them would mean anything.

## Running it

```sh
python3 examples/bench_multigrid_vcycle/sweep.py          # build, run the matrix, gate, redraw
python3 examples/bench_multigrid_vcycle/sweep.py --reuse   # consume results/*.json instead
python3 examples/bench_multigrid_vcycle/sweep.py --only omega   # just the Jacobi-weight arm
bash    examples/bench_multigrid_vcycle/run_all.sh         # + the unit tests, as every host ran it
```

`--only` takes `factor` (the 48-case matrix at ω = 2/3), `omega` (the 24 Jacobi
cases again at ω = 4/5) or `rank` (the 24 rank-invariance cases). The three arms
write disjoint case names, so one can be re-run without disturbing the others —
the omega arm's JSONs carry a `-w4_5` suffix and the default-weight names are
unchanged.

One case per process group; each writes its own JSON to `results/` **the moment
it finishes**, so a killed sweep loses only the case in flight:

```sh
mpirun -n 2 target/release/bench_multigrid_vcycle \
    --geometry stretched --nx 64 --levels 4 --schedule 2_1 \
    --smoother rbgs --prolong injection --out results/case.json --max-secs 120
```

`--omega` selects the damped-Jacobi weight and accepts only `2_3` or `4_5`, the
two values the primary text gives (see *The Jacobi weight …* above); anything else
is a hard error rather than a silently tunable parameter.

Figures, regenerated by `sweep.py` and committed: `plots/convergence_factor.svg`,
`plots/residual_history.svg`, `plots/omega_sensitivity.svg`,
`plots/rank_invariance.svg`.

Two committed datasets, one per architecture: `results/` (x86-64) and
`results_aarch64/` (aarch64). **`sweep.py` picks its output directory from
`platform.machine()`**, so a run on the Mac writes `results_aarch64/` and
physically cannot touch the x86-64 set. That is the fix for a footgun this
benchmark actually hit during development: a `mac-run --pull .../results` dropped
the Mac's JSONs on top of the committed x86-64 ones, and the next cross-host
comparison was then aarch64-against-aarch64 — a determinism check wearing a
cross-host check's name, which of course passed.

`sweep.py` compares the two sets field by field at `CROSS_HOST_RTOL = 0.0`,
excluding only `host`, `arch` and `wall_secs`. The two agree on every other
field to all 17 printed digits, so equality is the honest gate rather than a
tolerance. A clone with only one architecture's data skips the comparison with a
printed note rather than failing.

The committed figures are drawn from whichever set the run produced and name the
host in their footer, so the committed ones are the x86-64 ones; regenerating
them on the Mac changes that footer string and nothing else.

## Second consumers (the FIELD rule)

`MeshHierarchy::try_from_base_decomposed` is generic mesh-substrate machinery —
"this rank's partition of every level of a ladder, with a halo plan per level" —
with no Laplacian, no boundary condition and no solver in it. Named consumers
beyond this benchmark, both of which need a convergence-rate claim before they
can choose a smoother:

* **`dev_field_fem`'s multigrid setup.** It needs the same object: a decomposed
  ladder whose per-level halo plans line up, so a smoother can run on every
  level. Without this it would either reimplement the constructor or restrict its
  multigrid to one rank.
* **a downstream implicit conduction solve.** An implicit conduction step is a
  Helmholtz solve `(I/Δt − ∇·k∇)u = b` on the same structured ladder; the
  smoother choice and the expected factor are the open question there, and this
  benchmark is the only measurement of either on FIELD.

CFD-specific physics stays out of `field`: the Laplacian itself lives in
`examples/matrixfree_laplacian`, and the cycle and both smoothers live in this
example.

## Where this test is weak

Stated before the numbers, and not softened by them.

0. **Every one of the 48 main-matrix cases misses its band; 6 of the 24
   weight-arm cases meet it.** That is the headline result, not a caveat, and it
   is written up in [`RESULTS.md`](RESULTS.md). The substrate's
   piecewise-constant prolongation is too weak to carry a V-cycle on this
   operator, and with damped Jacobi it makes the cycle *diverge*; the arm that
   does reach a published factor is the **control** prolongation at Briggs'
   two-dimensional Jacobi weight, on the **uniform** ladder only. The bands were
   not touched anywhere; each miss is held at a two-sided post-hoc pin so the
   gate catches both a regression and a fix. A post-hoc pin is weaker evidence
   than a pre-registered band, and re-deriving the expected cell-centred factors
   from a local Fourier analysis — which would turn the pins back into
   predictions — is a FOLLOWUP.

   **On what "stated before running" is worth here.** The four bands are
   transcriptions of Briggs' Table 4.2 and the `1.75` is his own `0.07/0.04`, so
   any reader can check them against the text without trusting this directory's
   history — that is stronger than a pre-registration commit, because it is
   checkable after the fact. But unlike `bench_ghost_band_bc_order`, whose bands
   were committed in a named earlier commit (`99d4b6a`) before its first run,
   this benchmark's code and its first results landed in **one** commit
   (`6c0190d`), so the claim that the bands were fixed before the run is prose
   rather than git history. The `KNOWN_MISSES`/`OMEGA_MISSES` pins are
   unambiguously post-hoc and are labelled as such everywhere they appear.

   Read the 6 passes narrowly. They say the *cycle* is right and that the Jacobi
   band is reachable on this ladder. They do **not** say FIELD has a working
   multigrid solver: the prolongation that passes is implemented in this example,
   not in the substrate, and the cases that pass are one geometry out of two.
1. **One operator.** A constant-coefficient negative Laplacian, and nothing else.
   Briggs' bands are for that operator, so the comparison is fair — but a
   convergence factor is a property of the operator *and* the cycle, and nothing
   here says what happens to an advection–diffusion operator, a Helmholtz shift,
   or an anisotropic one. An implicit conduction solve is a Helmholtz shift,
   so this is the first thing a consumer needs beyond this benchmark.
2. **One geometry family.** Cartesian boxes on the unit square, uniform or
   geometrically graded on one axis. No curvilinear mesh, no AMR ladder, no
   `ForestMesh`. `MeshHierarchy` is structured by construction, so this is the
   whole family it has — but it is not the family a real CFD mesh is in.
3. **No variable coefficients.** `k ≡ 1`. Variable-coefficient and jump
   coefficients are where geometric multigrid's factor degrades most, and where
   the choice between a point smoother and a line smoother is actually made.
   Untested here.
4. **The stretched ladder's degradation is measured, not predicted.** There is no
   published factor for a cell-centred V-cycle on a geometrically graded mesh
   with these transfer operators, so the stretched arm is gated against the
   *same* band as the uniform one and whatever it does is recorded. A number
   outside the band on the stretched ladder is a real result about FIELD, not a
   band to widen — see `RESULTS.md`. It does miss, at both Jacobi weights and
   with the control prolongation (0.647 against 0.613 at V(1,1), 0.527 against
   0.420 at V(2,1), at ω = 4/5), and **nothing here says how much of that gap is
   legitimate.** A graded mesh *should* cost a point smoother something; how much
   is exactly what is not predicted. Do not read the stretched miss as a defect
   on the strength of this benchmark alone.
5. **Cell-centred against vertex-centred.** This is the sharpest mismatch, and it
   is not fixable from here. Briggs' model problem is discretised
   **vertex-centred** (n points per direction, (n−1)² interior unknowns, `u = 0`
   *on* boundary grid points), and his full weighting and linear interpolation are
   the vertex-centred operators. `MeshHierarchy` is **cell-centred**: the
   restriction is the volume-weighted child mean and the Dirichlet condition sits
   on a face half a cell outside the last centre. Cell-centred full weighting and
   cell-centred linear interpolation are *not* the same operators as Briggs', and
   the classical result is that cell-centred transfers of this order do worse. So
   the Full-Weighting + Linear column is the *nearest* reference, not an exact
   one, and a miss against it is ambiguous between "FIELD's cycle is worse than
   the book's" and "a cell-centred discretisation of the same scheme is worse than
   a vertex-centred one". The `bilinear` control narrows that but does not close
   it; closing it needs a published cell-centred factor, which is a FOLLOWUP.

   There is a second, smaller mismatch inside the control itself: the restriction
   stays `MeshHierarchy::restrict` (the volume-weighted child mean, which is
   `1/4` of the transpose of piecewise-constant injection in 2-D) while the
   prolongation becomes bilinear, so the control's transfer pair is **not**
   adjoint and its coarse-grid correction is not variational. Briggs' pair is.
   That is enough for a cycle whose factor does not grow with the level count —
   and the measurement confirms it does not — but it is another reason the
   control's factor need not equal the book's, and it is not separated here
   either.
6. **The Jacobi weight is a two-valued ambiguity in the source, not a settled
   number.** Briggs gives `ω = 2/3` for the 1-D problem (p. 21) and `ω = 4/5` for
   the 2-D one (Exercise 8(c), p. 70), and never says which Table 4.2's Jacobi
   rows used. The benchmark runs both rather than guessing, which is the honest
   response — but it means the Jacobi band is being compared against with an
   input the primary source leaves open, and the arm that passes is the one at the
   weight the benchmark *infers* is right from the fact that (4.8) is
   two-dimensional. That inference is sound and it is still an inference. A
   published cell-centred factor with its weight stated would remove it;
   FOLLOWUP. RBGS has no weight and is unaffected.
7. **The 1.75 asymptotic-to-average ratio is one data point.** Derived from the
   text's own two numbers for RBGS V(2,1) and applied uniformly to all four
   cells. It is the only such pair the book gives. A smoother whose transient is
   shaped differently would want a different ratio, and `rho_table` — gated
   against the table with no widening at all — is the arm that does not depend
   on it.
8. **One resolution.** 64². The whole point of multigrid is an *h*-independent
   factor, and **that independence is not tested here** — only *level-count*
   independence is, which is a different and weaker statement. A resolution
   ladder was cut to fit the level/schedule/rank matrix into the session's time
   budget. Briggs tests it (Table 4.1, n = 16…128). FOLLOWUP.
9. **The coarsest level is relaxed, not solved.** A fixed number of relaxation
   sweeps stands in for an exact coarse solve, fixed rather than
   residual-triggered on purpose: a data-dependent sweep count would make the
   cycle's arithmetic depend on a global reduction, and the rank-invariance gate
   would then be measuring the reduction rather than the cycle. On a 4×4 coarsest
   grid 200 sweeps is far past convergence, but it is not an exact solve and a
   coarse-grid solve that is too weak inflates the factor.
10. **No cross-rank coarsening.** Every level is split by the same process grid,
   and `try_from_base_decomposed` asserts that each rank's block nests 2:1
   exactly. Real deep ladders agglomerate onto fewer ranks near the coarse limit;
   FIELD cannot, and this benchmark therefore cannot test it.
11. **Rank invariance is checked at one level count and one schedule.** 4 levels,
    V(1,1), across both geometries, both smoothers and both prolongations. The
    halo code is the same at 3 and 5 levels, but "the same code" is an argument,
    not a measurement.
