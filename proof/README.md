# Refactor-neutrality proof for the benchcompare switch-over

Regenerate: `bash proof/run_sweeps.sh <tag>` from the repo root, through
`qsub -q build`. It builds the three binaries once, then runs each sweep twice
against those same binaries -- once from `git show caf0e40:examples/<b>/sweep.py`,
once from this branch. `proof/normalize.sh` strips the only two sources of
per-run noise (OpenMPI's TCP-interface complaint, cargo's "Finished in 0.03s").

Jobs: 7979 (pass A, before the records were committed), 7989 (pass B), 8008
(pass C, with `results_arm64/` present), 8015 (pass D, final tree on base
`caf0e40`), **8063** (pass E, after the rebase onto `80dbaaf`, with
`BASE_REV=origin/main`). The raw transcripts are not committed --
`bench_periodic_halo` alone is 5 700 lines of interleaved launcher stderr. The
normalized diff below is the whole result.

Pass E matters because `80dbaaf` is 12 commits newer and carries `+501/-52` in
`crates/field_core/src/uniform.rs` (the `x_edges` grading work) -- the mesh
geometry all three benchmarks measure. Its normalized diff is
**character-identical** to the blocks below, checked by extracting them and
diffing against the fresh transcripts rather than by reading them:

    diff <(fenced blocks of this file) <(pass-E normalized diffs)   # no output

and all 27 963 recorded fields still compared identical to records committed
before the rebase. Only the three `crosscheck.json` `run_id` stamps moved.

## bench_mesh_identities

    base sweep.py exit 1   branch sweep.py exit 1

Complete normalized difference (`<` base, `>` this branch):

```
136a137,142
> comparing 6 record(s) in examples/bench_mesh_identities/results/
> recorded baseline (examples/bench_mesh_identities/results/ at HEAD): 6 cases, 3980 fields, 6 case pairs, each agreeing on 'case', 'mode', 'ranks', 'decomp'
>   identical to the recorded baseline (3980 fields)
>   citable as of run elizabeth-hpc/x86_64/COMMIT: identical to the recorded baseline over 6 cases, 3980 fields
> cross-architecture reproduction (examples/bench_mesh_identities/results_arm64/, NOT gated): 6/6 cases, 4343 fields, Elizabeths-Mac-Mini/aarch64 vs elizabeth-hpc/x86_64
>   bit-identical (4343 fields)
```

## bench_periodic_halo

    base sweep.py exit 0   branch sweep.py exit 0

Complete normalized difference (`<` base, `>` this branch):

```
568a569,574
> wrote 3 record(s) to examples/bench_periodic_halo/results/
> recorded baseline (examples/bench_periodic_halo/results/ at HEAD): 3 cases, 9727 fields, 3 case pairs, each agreeing on 'bench', 'gate', 'rungs'
>   identical to the recorded baseline (9727 fields)
>   citable as of run elizabeth-hpc/x86_64/COMMIT: identical to the recorded baseline over 3 cases, 9727 fields
> cross-architecture reproduction (examples/bench_periodic_halo/results_arm64/, NOT gated): 3/3 cases, 9736 fields, unrecorded vs unrecorded
>   worst difference structural at control/rows[0]/nowrap_digest ('c458a0413aab1b2a' vs '7758f9c1e85dc92b')   [28 differing fields]
```

## bench_stretched_ghost_geometry

    base sweep.py exit 0   branch sweep.py exit 0

Complete normalized difference (`<` base, `>` this branch):

```
50a51,56
> wrote 1 record(s) to examples/bench_stretched_ghost_geometry/results/
> recorded baseline (examples/bench_stretched_ghost_geometry/results/ at HEAD): 1 cases, 14256 fields, target ('bench_stretched_ghost_geometry', 'geom', 8)
>   identical to the recorded baseline (14256 fields)
>   citable as of run elizabeth-hpc/x86_64/COMMIT: identical to the recorded baseline over 1 cases, 14256 fields
> cross-architecture reproduction (examples/bench_stretched_ghost_geometry/results_arm64/, NOT gated): 1/1 cases, 14259 fields, unrecorded vs unrecorded
>   bit-identical (14259 fields)
```

