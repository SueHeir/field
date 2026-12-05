#!/usr/bin/env bash
# Produce the second architecture's copy of the three benches' records.
# The mac-run copy of a worktree is NOT a git repository, so the recorded-
# baseline arm cannot run here and reports itself skipped; this job exists only
# to write records/ that the x86-64 side is then diffed against.
set -u
cd "$(dirname "$0")/.."
BENCHES="bench_mesh_identities bench_periodic_halo bench_stretched_ghost_geometry"
mkdir -p proof
echo "HOST=${MAC_RUN_HOST:-?} ARCH=$(uname -m)-$(uname -s)"
cargo build --release $(for b in $BENCHES; do echo -n "-p $b "; done) \
  > proof/build.arm64.log 2>&1
rc=$?; echo "build rc=$rc" >> proof/build.arm64.log
[ $rc -eq 0 ] || { tail -30 proof/build.arm64.log; exit 90; }
for b in $BENCHES; do
  ( cd "examples/$b" && python3 sweep.py ) > "proof/$b.arm64.log" 2>&1
  echo "EXITCODE=$?" >> "proof/$b.arm64.log"
  rm -rf "examples/$b/results_arm64"
  cp -R "examples/$b/results" "examples/$b/results_arm64"
  echo "$b: $(ls examples/$b/results_arm64 | tr '\n' ' ')"
done
echo DONE
