#!/usr/bin/env bash
# Build the three switched benches, then run each bench's sweep TWICE in the
# same build: once from the committed base revision's sweep.py, once from this
# branch's. Same binaries, same host, same run -- so every difference in the
# two transcripts is this branch's and nothing else's.
set -u
cd "$(dirname "$0")/.."
BASE="${BASE_REV:-caf0e40}"
BENCHES="bench_mesh_identities bench_periodic_halo bench_stretched_ghost_geometry"
TAG="${1:-a}"
mkdir -p proof

cargo build --release $(for b in $BENCHES; do echo -n "-p $b "; done) \
  > "proof/build.${TAG}.log" 2>&1
echo "build rc=$?" >> "proof/build.${TAG}.log"

for b in $BENCHES; do
  git show "${BASE}:examples/$b/sweep.py" > "examples/$b/sweep_base.py" || exit 9
  ( cd "examples/$b" && python3 sweep_base.py ) > "proof/$b.old.${TAG}.log" 2>&1
  echo "EXITCODE=$?" >> "proof/$b.old.${TAG}.log"
  ( cd "examples/$b" && python3 sweep.py ) > "proof/$b.new.${TAG}.log" 2>&1
  echo "EXITCODE=$?" >> "proof/$b.new.${TAG}.log"
  rm -f "examples/$b/sweep_base.py"
done
echo DONE
