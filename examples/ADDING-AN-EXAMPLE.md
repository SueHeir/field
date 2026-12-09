# Adding an example or benchmark to FIELD

**The rule: a new benchmark touches only its own `examples/<name>/` directory.**

That is a throughput rule, not a style rule. Several agents add benchmarks to
this repo concurrently, and before this layout each new one had to edit four
shared files — the root `Cargo.toml` twice (`members` and `default-members`),
one hand-written gate step per sweep in `.github/workflows/ci.yml`, and a
section plus a summary-table row in `examples/VALIDATION.md` or
`examples/VERIFICATION.md`. Each of those is a merge conflict when two
benchmarks land at once, and a conflict in a hand-written list has to be
resolved by hand, by someone who has to understand both sides.

## What to create

```
examples/bench_<name>/
    Cargo.toml        # package named bench_<name>, [[bin]] path = "main.rs"
    main.rs
    config.toml       # if the binary is config-driven
    bench.toml        # the registry fragment — see below
    README.md         # the problem, the reference, the band, the weaknesses
    sweep.py          # the gate: runs it, parses its own output, PASS/FAIL
                      #   -- import the scaffolding from .github/scripts/sweeplib.py
    plots/            # committed figures that sweep.py regenerates
    .gitignore        # this example's own scratch output (sweep/, out/, __pycache__/)
```

Use the `bench_<name>` prefix. It is the DIRT layout, and it is also what the
`default-members` globs in the root `Cargo.toml` match, so the prefix is what
makes a new benchmark part of the default build with no edit to that file. The
one exception is a benchmark that links p4est, which must *not* be a default
member: name it `bench_p4est_<thing>` and the same globs keep it out, again with
no edit — see "The three things that are still shared" below.

## `bench.toml` — the registry fragment

```toml
[bench]
name    = "bench_<name>"          # must equal the package name
summary = "One line, for the generated index."
default_member = true             # false only if it links a C library

[[entry]]                         # zero or more; where its write-up lives
doc     = "VERIFICATION.md"       # or "VALIDATION.md"
heading = "### Exact heading line, copied verbatim"

[gate]                            # omit entirely if there is no sweep.py
script = "sweep.py"
timeout_minutes = 15
needs_p4est = false

[gate.env]                        # environment this gate needs, if any
OMPI_MCA_mpi_yield_when_idle = "1"
```

`examples/bench_halo_partition/bench.toml` is the worked example, with every
field commented.

Keep a fragment to that shape. `.github/scripts/registry.py` reads it with `tomllib`
where the interpreter has it (Python 3.11+) and with `.github/scripts/minitoml.py` where
it does not — the fleet's Mac minis have only Apple's `/usr/bin/python3` 3.9.6
— and `minitoml` covers tables, arrays of tables, strings, numbers, booleans
and arrays, and *refuses* the rest of TOML rather than guess at it. So an
inline table (`a = { b = 1 }`), a triple-quoted string or a date in a fragment
will pass CI and fail on a Mac, with a message saying so. If you genuinely need
one, extend `.github/scripts/minitoml.py` and `.github/scripts/test_minitoml.py` together; the test
parses every committed fragment with both readers and asserts they agree.

## Then run the generator, and nothing else

```sh
python3 .github/scripts/registry.py index     # regenerates examples/INDEX.md
python3 .github/scripts/registry.py check     # the same invariants CI checks
python3 .github/scripts/registry.py gates --only bench_<name>
```

`examples/INDEX.md` is **generated**. Do not edit it by hand, and if you hit a
merge conflict in it, do not resolve the conflict by hand either: take either
side and re-run `.github/scripts/registry.py index`. Its rows are sorted by example name,
so two agents adding unrelated benchmarks usually produce non-overlapping hunks
that git merges without help.

## What the shared files now derive instead of listing

| Shared file | Before | Now |
|---|---|---|
| root `Cargo.toml` `members` | one line per example | `examples/*` glob — no edit |
| root `Cargo.toml` `default-members` | one line per example | `examples/bench_[!p]*` + `examples/bench_p[!4]*` globs — no edit, including for a p4est benchmark named `bench_p4est_<thing>` |
| `.github/workflows/ci.yml` | one step per `sweep.py` | one step: `.github/scripts/registry.py gates`, which discovers them |
| root `.gitignore` | would collect every example's scratch dirs | each example ignores its own |
| `examples/INDEX.md` | did not exist | generated from the fragments, freshness-checked in CI |

## The three things that are still shared

Be honest about these; they are the remaining conflict surface.

1. **Your write-up.** `examples/VALIDATION.md` and `examples/VERIFICATION.md`
   are still hand-written prose: the evidence tier, the independent reference,
   the pass band, the measured result, and where the check is weak. That prose
   is the product (see DIRT's `examples/VALIDATION.md` for the standard), and
   generating it would mean generating scientific claims, so it stays written by
   hand. Keep your edit to **your own entry**, append it at the end of its
   section rather than reordering anything, and fetch and rebase on
   `origin/main` immediately before pushing. Your `[[entry]]` heading then makes
   `INDEX.md` link to it, and `.github/scripts/registry.py check` fails if the heading
   stops matching — a renamed section can no longer leave a dead anchor.

2. **A benchmark that links a hand-provisioned C library.** Today that means
   p4est. `default-members` is exactly "everything that builds in a fresh clone
   with no C library beyond OpenMPI", so such a benchmark must stay out of it.
   Set `default_member = false` in your fragment; `.github/scripts/registry.py check`
   fails if a default member depends on `field_p4est`, so the trap is loud
   instead of surfacing as a red "bare clone" CI step whose cause is unobvious.

   **Name it `bench_p4est_<thing>` and there is no root `Cargo.toml` edit.**
   Cargo cannot subtract a name from a glob — this section used to say the
   benchmark "must be removed from `default-members` by name", which is not
   something cargo can do — but it *can* take two globs, so the entry there is
   now the pair `examples/bench_[!p]*` + `examples/bench_p[!4]*`: every `bench_`
   example except those starting `bench_p4`. Measured 2026-12-05 when
   `examples/bench_p4est_mpi/` was added. `bench_periodic_halo` stays in,
   `bench_p4est_mpi` stays out, and no future non-p4est benchmark needs an edit
   either. The one name the pattern cannot express is a directory called exactly
   `examples/bench_p`.

3. **`Cargo.lock`.** Cargo owns it, and adding a package adds a block to it.
   That block is mechanical, so a conflict there is resolved mechanically too:
   take either side whole and let cargo re-add what is missing —

   ```sh
   git checkout --theirs Cargo.lock && cargo metadata --offline >/dev/null
   ```

   Never hand-edit the conflict markers in a lock file.

## One constraint the globs impose

Cargo's member globs skip plain files (so `examples/VALIDATION.md` is fine) but
**error on a matched directory that has no `Cargo.toml`**. So every directory
directly under `examples/` must be a cargo package. Shared helper code does not
go in `examples/shared/`; it goes in a crate, or — if it is generic mesh
machinery a second mesh tier would also use — gets promoted into `field` itself.
`.github/scripts/registry.py check` asserts this with a readable message rather than
leaving a bare cargo manifest error.

## Do not copy the sweep scaffolding — import it

`.github/scripts/sweeplib.py` (stdlib only, like `.github/scripts/registry.py`, because the CI job
installs no python packages) holds the parts of a `sweep.py` that are not about
your benchmark:

| from `sweeplib` | what it is |
|---|---|
| `sh(cmd)` | echo a command, run it from the repo root, raise on failure |
| `build_release(pkg)` | `cargo build --release -q -p <pkg>`, then return the binary's path or exit 2 |
| `mpirun(n, argv, ...)` | run under `mpirun -np n`, retrying the over-subscribe spelling each OpenMPI generation wants |
| `kv(line)` | split a `k=v k=v` result line into a dict |
| `esc`, `txt`, the palette | the hand-built-SVG text primitives (no matplotlib in a gate) |
| `document`, `panel_box`, `panel`, `footer`, `write_svg` | the multi-panel page layout the bench figures share |
| `sx`, `sy`, `polyline_points` | linear data→pixel mapping for a single-axes figure |

It lives in `.github/scripts/` and **not** under `examples/` for the reason in the
section above: a helper directory there would be matched by the `examples/*`
member glob and break `cargo metadata` for the whole workspace.

Import it by putting the repo's `.github/scripts/` on `sys.path`, which every sweep can
do from its own location:

```python
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))
from sweeplib import build_release, mpirun, kv, txt, document, panel, write_svg
```

What the *gates* are, and what the figure draws, stays in your `sweep.py`: that
is the part that states your benchmark's claim, and it is not shareable.
