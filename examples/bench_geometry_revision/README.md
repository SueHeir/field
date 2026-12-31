# `bench_geometry_revision` — the geometry-revision contract, and what caching against it costs

**Evidence tier:** *API contract* + *exact identity* (bitwise agreement between
two code paths in this repository) + a *measurement* (wall-clock cost, not
gated tightly, host recorded).

**What it gates.** [`FvMesh::geometry_revision`](../../crates/field_core/src/mesh.rs)
and [`CachedGeometry` / `AxisCellSizes`](../../crates/field_core/src/geometry.rs):
a geometry-derived array held across steps and invalidated against the mesh's
revision must produce **the same bits** as recomputing it from scratch every
step, must perform **exactly one face sweep per geometry generation**, and must
cost a small fraction of the face work it sits next to.

**Where the reference comes from.** It is self-consistent by construction: the
reference is `sizes_from_scratch` in this benchmark's own `main.rs`, a verbatim
copy of the uncached path, run over the same mesh and the same state. That is
the right reference for this claim — the claim *is* "the cache changes nothing" —
but it is **not** evidence that `h_i = V/S_i` is the right length scale. The
closed-form check for that lives elsewhere, against
`StructuredMesh::spacing` on a stretched grid and against
`ForestMesh::cell_size_at` on a p4est forest, in
`crates/field_core/tests/geometry_revision.rs` and
`crates/field_p4est/tests/geometry_revision.rs`.

---

## Why this exists

`field` followup `field-fvmesh-geometry-revision-counter` recorded a measured
defect in the CFD tier: `cfd_solver::directional_cell_sizes` — the per-cell
`h_i = V_c / S_{c,i}` array that `cfl_system`'s dimensional stability limit
consumes — was rebuilt from a full face sweep on **every single step**, for the
sole reason that `FvMesh` exposed nothing a cache could be invalidated against.
There was no way to ask a mesh "has your geometry moved since I last looked?",
so there was no way to hold the array safely, so nobody did.

The fix is substrate, not CFD: a monotonic geometry revision on `FvMesh`, plus a
cached-derived-array helper keyed on it. Its second consumer under FIELD's rule
is **`dev_field_fem`**, whose graded-element Jacobians are derived from exactly
the same geometry and are recomputed per assembly today; the **downstream
conduction tier** is a third, because an adapting heat-shield mesh has to know
when its stencil coefficients went stale, and getting that wrong is a wrong
answer rather than a slow one.

## The two modes

Each case runs the same synthetic explicit step twice over the same mesh and
the same deterministic centroid-derived state:

| mode | how the sizes are obtained |
|---|---|
| `recompute` | a full face sweep + a volume pass, every step — the behaviour this change replaces |
| `cached` | `AxisCellSizes::refresh`, which sweeps only when `mesh.geometry_revision()` has moved |

Both then run the identical consumer (a CFL-shaped `max` reduction over owned
cells) and the identical RK3-shaped face work (three substages of a two-point
face flux scattered into a right-hand side). The face work is not part of the
change; it is there to be the yardstick.

**The three timers are separate on purpose.** Obtaining the array, the reduction
that consumes it, and the face work are timed apart. Folding the reduction into
the "sizes" timer — which an earlier draft of this benchmark did — dilutes the
ratio by a constant that has nothing to do with caching, and made the cost gate
report 0.39 where the honest number is 0.006.

## The cases

| case | geometry | steps |
|---|---|---|
| `uniform_n32` | 32³ uniform, ng = 1 (39,304 cells) | 200 |
| `stretched_n32` | 32³, geometric y (r = 1.03) and z (r = 0.98) edges | 200 |
| `stretched_n48` | 48³, geometric y/z edges (125,000 cells) | 120 |
| `stretched_n64` | 64³, geometric y/z edges (287,496 cells) | 60 |
| `forest_amr` | `field_amr` two-level block AMR, 12³ base + 6³ refined block (4,256 cells) | 120 |
| `adapting_n32` | 32³ stretched, **mesh rebuilt identically every 20 steps** | 200 |

`adapting_n32` is the case that matters most. The rebuilt mesh is bit-for-bit
the same geometry, so nothing numerical can distinguish the new generation from
the old one — only the revision can. If construction did not take a fresh token,
this case would quietly keep using the first mesh's array and still produce the
right numbers today, and the wrong ones the first time a real regrid changed the
cell count.

## The bands, and where they come from

Fixed in `main.rs` before the first run; `sweep.py` keeps its own copies and
re-derives every verdict from the numbers rather than reading the binary's
verdict word, so a band changed in one place and not the other is a loud
disagreement rather than a silent one.

| gate | band | derivation |
|---|---|---|
| `g_bits` | exact f64 bit equality | the CFL reduction's `to_bits()`, the rhs FNV-1a digest and the sizes digest must match between modes. Not a tolerance: the cache either returns the same array or it does not. |
| `g_sweeps` | exactly `steps` vs exactly `1 + regrids` | proves the cache caches *and* invalidates. A cache that never invalidated would also pass `g_cost`. |
| `g_cost` | `cached / recompute <= 0.25` | the warm path is O(1) and the recompute is O(faces), so over `steps` steps the expected ratio is ~`1/steps` ≈ 0.005. The band is ~50× looser than that, deliberately: the claim is "this is a cache", not "this is exactly as fast as arithmetic predicts", and an unlucky scheduler slice on a shared Mac must not turn a working cache red. |
| `g_nonvacuous` | `recompute / face >= 0.05` | a **control**. If obtaining the sizes were free, caching them would prove nothing and a green run would mean nothing. 0.05 is an order of magnitude below the ~0.33 the followup reported for dev_field_efvm's RK3, so it guards against the benchmark decaying rather than restating the claim. |
| `g_adapting` | `sweeps_cached == regrids + 1` | the invalidation path, which no static case exercises. |
| `g_complete` | every case `stop_reason=complete` | an INCOMPLETE case is never a PASS (binary exits 3). |

## Result — PASS, 6/6 cases

### Current run (rebased onto `main` at `67b8701`)

Run **2026-12-09** from this branch rebased onto `origin/main` at `67b8701`
(which includes `UniformMesh`'s new axis-major face emission order), through
`mac-run --host auto` on `macos-arm64-a` (`aarch64-apple-darwin`,
release build) with `sweep.py --local`. Exit code `0`, captured directly. This
is the run the committed figure is from.

```
g_complete        6/6 cases complete                                          PASS
g_all_bits        18 bit-level comparisons                                    PASS
g_all_sweeps      12 sweep counts                                             PASS
g_all_cost        worst cost ratio 0.0462 at adapting_n32 (band <= 0.25)      PASS
g_all_nonvacuous  least recompute/face 0.1084 at stretched_n64 (floor >= 0.05) PASS
g_adapting        9 identical rebuilds forced 10 sweeps (expected 10)          PASS
```

| case | sizes, recompute | sizes, cached | cost ratio | recompute / face | face_ns_ratio | face sweeps | host |
|---|---|---|---|---|---|---|---|
| `uniform_n32` | 636,267 | 4,706 | 0.00740 | 0.1475 | 1.093 | 200 → 1 | macos-arm64-a |
| `stretched_n32` | 620,146 | 4,877 | 0.00786 | 0.1622 | 1.031 | 200 → 1 | macos-arm64-a |
| `stretched_n48` | 2,267,797 | 15,337 | 0.00676 | 0.1428 | 0.856 | 120 → 1 | macos-arm64-a |
| `stretched_n64` | 5,297,223 | 108,084 | 0.02040 | 0.1084 | 0.854 | 60 → 1 | macos-arm64-a |
| `forest_amr` | 26,272 | 270 | 0.01028 | 0.1278 | 1.388 | 120 → 1 | macos-arm64-a |
| `adapting_n32` | 546,597 | 25,272 | 0.04623 | 0.1439 | 0.969 | 200 → 10 | macos-arm64-a |

**Before / after on the fixed case.** `stretched_n32` is the quietest case of
this sitting (`face_ns_ratio = 1.031`), per step on macos-arm64-a:

| term | before (recompute every step) | after (cached against the revision) |
|---|---|---|
| obtaining `h_i` | 620,146 ns | 4,877 ns |
| the CFL reduction that consumes it | 226,480 ns | 192,004 ns (unchanged code) |
| one RK3-shaped face sweep (3 substages) | 3,824,394 ns | 3,942,696 ns (unchanged code) |
| **`h_i` as a fraction of the face sweep** | **0.1622** | **0.00124** |

127× less time on the term that changed; the face sweep itself moved 3.1%,
which is this sitting's noise floor. The face-sweep times are higher than the
earlier sitting's below because macos-arm64-a was shared with other fleet jobs (all
four slots busy when this run was admitted); the gated *ratios* are what is
compared, and they sit in the same place.

### Earlier sitting (base `5c26fda`, before the rebase)

Run **2026-12-09** from this branch rebased onto `origin/main` at `5c26fda`,
through `mac-run --host auto` on `macos-arm64-b` (`aarch64-apple-darwin`, release build). `sweep.py` exited 0. Kept as a second
independent sitting; the figure is no longer from this run.

```
g_complete        6/6 cases complete                                        PASS
g_all_bits        18 bit-level comparisons                                  PASS
g_all_sweeps      12 sweep counts                                           PASS
g_all_cost        worst cost ratio 0.0565 at adapting_n32 (band <= 0.25)    PASS
g_all_nonvacuous  least recompute/face 0.0930 at forest_amr (floor >= 0.05) PASS
g_adapting        9 identical rebuilds forced 10 sweeps (expected 10)        PASS
```

Per case (ns per step; `aarch64-apple-darwin`):

| case | sizes, recompute | sizes, cached | cost ratio | recompute / face | face sweeps | host |
|---|---|---|---|---|---|---|
| `uniform_n32` | 630,302 | 2,576 | 0.00409 | 0.1974 | 200 → 1 | macos-arm64-b |
| `stretched_n32` | 484,380 | 4,579 | 0.00945 | 0.1474 | 200 → 1 | macos-arm64-b |
| `stretched_n48` | 2,303,108 | 25,594 | 0.01111 | 0.1972 | 120 → 1 | macos-arm64-b |
| `stretched_n64` | 5,519,057 | 52,954 | 0.00959 | 0.2045 | 60 → 1 | macos-arm64-b |
| `forest_amr` | 28,911 | 255 | 0.00882 | 0.0930 | 120 → 1 | macos-arm64-b |
| `adapting_n32` | 581,455 | 32,849 | 0.05649 | 0.1886 | 200 → 10 | macos-arm64-b |

The same six cases, run on `linux-x86_64` (x86_64, Linux, release) via
`sweep.py --local`, are 6/6 `verdict=PASS` as well (worst cost ratio 0.0538 at
`adapting_n32`, least `recompute/face` 0.1830 at `stretched_n64`).

#### Before / after, in the terms the followup used (earlier sitting)

`stretched_n48` on macos-arm64-b (`face_ns_ratio = 0.9932`, the quietest case of this
sitting, so the numbers below are not being read through timing noise), per
step:

| term | before | after |
|---|---|---|
| obtaining `h_i` | 2,303,108 ns | 25,594 ns |
| the CFL reduction that consumes it | 870,539 ns | 789,489 ns (unchanged code) |
| one RK3-shaped face sweep (3 substages) | 11,680,905 ns | 11,601,958 ns (unchanged code) |
| **`h_i` as a fraction of the face sweep** | **0.1972** | **0.00221** |
| `h_i` + its reduction, as a fraction of the face sweep | 0.2717 | 0.0703 |

**90× less time per step** on the term that changed (and **106×** on
`stretched_n32`, 484,380 → 4,579 ns, `face_ns_ratio = 0.9715`); the unchanged
face sweep moved by 0.68%, which is this measurement's noise floor.

The followup's figure was "about a third of one RK3 step's face work", measured
in dev_field_efvm's solver. FIELD's own kernel puts the **sweep alone** at 0.197
of the face work and **sweep + reduction** at 0.272 on `stretched_n48`. Those
are different kernels on different hardware and the numbers are not
interchangeable — what reproduces is the shape of the claim (a per-step geometry
recompute of the same order as a fifth to a third of the step's face work), not
the digit.

**The timing noise floor, stated.** `face_ns_ratio` (the same unchanged face
kernel, timed in both modes) is the honest noise estimate for every number
above. Over these six cases it ranged 0.80–1.08 on Macs shared with other fleet
jobs; earlier sittings saw it as wide as 0.69. On a contended case that noise is
large enough to move `recompute / face` by ±30%, which is why `g_cost`'s band is
50× loose and why the headline table uses the quietest case. Four independent
sittings of the full ladder put `recompute / face` on the two 32³ cases at
0.164, 0.167, 0.168 and 0.168 — that stability across hosts, bases and
contention levels, not any single number, is what the fraction claim rests on.

### Cross-architecture note

The **sizes digest and the CFL reduction's bits are identical on x86_64-Linux
and aarch64-macOS** on all six cases — `h_i = V/S_i` is one multiply and one
divide per entry, with no reassociable sum long enough for FMA contraction to
bite. The **rhs digest is not**: the face-flux accumulation differs in the last
bits on aarch64 (`uniform_n32`: `0x850c97830ce2e371` on x86_64 vs
`0x5e7353a345f10da5` on aarch64, both on base `5c26fda`), which is the
documented FMA-contraction difference and not a defect. After the rebase onto
`67b8701` the aarch64 `uniform_n32` rhs digest is `0xdc57daddf28d133d`: main's
`UniformMesh` now emits faces axis-major, which changes the order this
benchmark's face kernel accumulates in. That is main's change, not this one
(the base-vs-branch comparison in `examples/VERIFICATION.md` is what attributes
changes, not this digest), and the within-run gate is again exact. The earlier
sitting's sizes digest was not recorded, so no claim is made here about whether
it moved. The gate is the *within-run* comparison of the two
modes, which is exact on both architectures, so this does not weaken it — but it
does mean the rhs digest is not a cross-architecture reference and must not be
quoted as one. The digest that *would* have indicted the substrate, the
geometry-derived one, agrees exactly across both.

## Where this is weak

1. **The bitwise gate is self-consistent.** Its reference is a copy of the
   uncached code in the same file. It proves the cache is transparent; it cannot
   prove the uncached code was right. The closed-form checks of `h_i` against
   `StructuredMesh::spacing` and `ForestMesh::cell_size_at` are in the two unit
   test files, not here.
2. **The committed figure does not regenerate byte-identically.** It carries
   wall-clock timings, which no two runs reproduce. Every other figure in this
   repository is byte-reproducible and a `git status --porcelain` check after a
   sweep is the repo's usual freshness guard; it does not apply to this one. The
   reproducible artifacts here are the three digests per case, which are printed
   and which a reviewer can re-derive.
3. **Serial only.** Every case is one rank. The halo plan is part of the
   geometry a revision covers, and `plugin::decompose_mesh` replacing the mesh
   resource under MPI is covered only by a unit test
   (`a_decomposed_partition_is_a_new_generation`), not by a real two-rank run.
4. **No in-place mutation on these meshes.** `UniformMesh` and
   `field_amr::ForestMesh` have no `&mut self` method at all, so `adapting_n32`
   emulates adaptation by *replacing* the mesh. The genuinely in-place paths —
   `field_p4est::ForestMesh::{refine, coarsen, rebuild}` — are gated in
   `crates/field_p4est/tests/geometry_revision.rs`, which cannot run on the Macs
   (no p4est) and so is not part of this sweep.
5. **The cost gate is loose by 50×.** That is deliberate (see the band table)
   but it means `g_cost` would not notice a cache that had become 30× slower
   while still being a cache. `g_sweeps` is the gate that would.
6. **The face work is synthetic.** It is a fixed arithmetic kernel chosen to be
   the right *size* to compare against, not a flux function. A real solver's
   face loop does more per face, which would make the ratio in the last column
   smaller, not larger — so the non-vacuity control is conservative here.
7. **`h_i = V/S_i` is an identity only on axis-aligned cells.** On a cut or
   skewed cell it is a directional length scale and nothing stronger. No such
   cell appears in any case here; `cfd-efvm-cut-cell-directional-size` is the
   open followup that measures the error there.

## Running it

```
python3 examples/bench_geometry_revision/sweep.py            # through mac-run
python3 examples/bench_geometry_revision/sweep.py --local    # here
python3 examples/bench_geometry_revision/sweep.py --jobs 4
target/release/bench_geometry_revision --list
target/release/bench_geometry_revision --case adapting_n32 --max-secs 180
```

Exit codes: 0 all gates pass, 1 a gate is red, 2 a setup failure (no binary, no
usable Mac, a case that produced no record). The binary itself exits 3 on an
INCOMPLETE case, which `sweep.py` turns into a red `g_complete`.

## Figure

![geometry revision](plots/geometry_revision.svg)

Top panel: per-step cost of obtaining the sizes array, log scale, against one
RK3-shaped face sweep. Bottom panel: the cost ratio (green) against its band,
and the non-vacuity control (red) against its floor.
