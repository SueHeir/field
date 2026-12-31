#!/usr/bin/env bash
# Build, unit-test and sweep this benchmark end to end, in the order a reviewer
# needs the evidence in: the crate's own tests first (they gate the band
# transcription and the window picker against Briggs' own Table 4.1 column), then
# the production matrix.
#
# Used by `mac-run -- bash examples/bench_multigrid_vcycle/run_all.sh` and by the
# local `qsub` arm, so both hosts run byte-identical commands. Exits non-zero on
# the first failure; `set -o pipefail` so a `| tee` cannot mask it.
set -euo pipefail

cd "$(dirname "$0")/../.."
echo "### host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -m) pwd=$(pwd)"
echo "### $(cargo -V)  $(rustc -V)"

echo
echo "=== 1/3  release build ==="
cargo build --release -p bench_multigrid_vcycle -p matrixfree_laplacian

echo
echo "=== 2/3  unit tests (band transcription, window picker, transfer exactness) ==="
cargo test --release -p bench_multigrid_vcycle -p matrixfree_laplacian -- --nocapture
# The multilinear prolongation's exactness/boundedness/conservation tests live
# in field_core beside MeshHierarchy::prolong since it was promoted there.
cargo test --release -p field_core --lib multilinear_prolongation -- --nocapture

echo
echo "=== 3/3  the level/schedule/rank matrix ==="
python3 examples/bench_multigrid_vcycle/sweep.py --no-build "$@"
