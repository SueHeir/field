#!/usr/bin/env bash
# dev_field_fem runtime gate for a candidate FIELD revision (elizabeth-hpc only:
# dev_field_fem is a private GitHub repo the Mac minis cannot clone).
#
# dev_field_fem `main` depends on `grass_linalg`, which exists only on the GRASS
# branch `claude/project-thread-9mkpim` (not yet on GRASS `main`), so the
# compile-only matrix arm fails at `cargo metadata` before touching FIELD. This
# script stages GRASS at that branch so FIELD is actually exercised:
#
#   cargo test --workspace --release     in dev_field_fem, against FIELD@<rev>
#
# Usage: fem_gate.sh <field-git-ref> <field-repo-path> <fem-repo-path> <stage-dir>
set -uo pipefail
REF="${1:?}"; FIELD_SRC="${2:?}"; FEM_SRC="${3:?}"; STAGE="${4:?}"
GRASS_BRANCH="${GRASS_BRANCH:-claude/project-thread-9mkpim}"
rm -rf "$STAGE" && mkdir -p "$STAGE" && cd "$STAGE" || exit 2
echo "=== dev_field_fem runtime gate: field@${REF} host=$(hostname) arch=$(uname -sm) $(rustc -V)"
git clone -q "$FIELD_SRC" field && git -C field checkout -q "$REF" || exit 2
git clone -q --branch "$GRASS_BRANCH" https://github.com/SueHeir/grass.git grass || exit 2
git clone -q "$FEM_SRC" dev_field_fem || exit 2
git -C dev_field_fem fetch -q https://github.com/SueHeir/dev_field_fem.git main && git -C dev_field_fem checkout -q FETCH_HEAD || echo "(using local dev_field_fem HEAD)"
for r in field grass dev_field_fem; do echo "rev $r: $(git -C $r rev-parse HEAD)"; done

# Unify every FIELD/GRASS git source onto the staged sibling checkouts.
mkdir -p dev_field_fem/.cargo
{
  echo '[patch."https://github.com/SueHeir/grass.git"]'
  for c in grass_app grass_scheduler grass_derive grass_mpi grass_io grass_linalg; do
    echo "$c = { path = \"../grass/crates/$c\" }"
  done
  echo '[patch."https://github.com/SueHeir/field.git"]'
  echo 'field_core = { path = "../field/crates/field_core" }'
} > dev_field_fem/.cargo/config.toml

export CARGO_TARGET_DIR="$STAGE/target"
cd dev_field_fem
cargo update -q -p field_core 2>/dev/null || true
t0=$SECONDS
cargo test --workspace --release > ../fem_test.log 2>&1; rc=$?
echo "dev_field_fem cargo test --workspace --release: exit $rc ($((SECONDS-t0)) s)"
grep -E '^test result:' ../fem_test.log | awk '{p+=$4; f+=$6} END {print "  fem test totals: passed="p" failed="f}'
cargo tree -i field_core --depth 0 2>/dev/null | head -n 1 | sed 's/^/  resolved field_core: /'
grep -E '^test .* FAILED|panicked|^error' ../fem_test.log | head -n 20
echo "=== SUMMARY field@${REF}: fem_test=$rc"
exit $rc
