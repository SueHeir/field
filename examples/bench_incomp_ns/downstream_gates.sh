#!/usr/bin/env bash
# Runtime downstream gate for a candidate FIELD revision.
#
# Unlike .github/scripts/check_downstream_matrix.sh (compile-only), this stages
# FIELD@<rev> + GRASS main + dev_field_efvm main as sibling checkouts and runs
# dev_field_efvm's own *test* and *validation* gates against that FIELD:
#
#   1. cargo test --workspace --release          (all efvm unit + integration tests)
#   2. ./validation/run.sh full                  (efvm maintained validation set)
#
# plus, for the FIELD side,
#
#   0. cargo test --workspace --release          (all FIELD tests at <rev>)
#
# Usage:  downstream_gates.sh <field-git-ref> [stage-dir]
# Sources are cloned from public GitHub; nothing outside the stage dir is touched.
# Exit code: 0 only if every step passed; the per-step exit codes are printed.
set -uo pipefail

REF="${1:?usage: downstream_gates.sh <field-git-ref> [stage-dir]}"
STAGE="${2:-${MAC_RUN_WORKDIR:-$PWD}/_downstream_gate_${REF}}"
GH=https://github.com/SueHeir

rm -rf "$STAGE" && mkdir -p "$STAGE" && cd "$STAGE" || exit 2
echo "=== downstream runtime gate: field@${REF} host=${MAC_RUN_HOST:-$(hostname)} arch=$(uname -sm)"
echo "=== $(rustc -V) / $(cargo -V)"

git clone -q "$GH/field.git" field && git -C field checkout -q "$REF" || exit 2
git clone -q --depth 1 "$GH/grass.git" grass || exit 2
git clone -q --depth 1 "$GH/dev_field_efvm.git" dev_field_efvm || exit 2
for r in field grass dev_field_efvm; do echo "rev $r: $(git -C $r rev-parse HEAD)"; done

# FIELD pins GRASS by git rev; dev_field_efvm uses ../grass by path. Unify both
# onto the staged sibling checkout so there is exactly one grass_* in the graph.
mkdir -p dev_field_efvm/.cargo
{
  echo '[patch."https://github.com/SueHeir/grass.git"]'
  for c in grass_app grass_scheduler grass_derive grass_mpi grass_io; do
    echo "$c = { path = \"../grass/crates/$c\" }"
  done
} > dev_field_efvm/.cargo/config.toml

export CARGO_TARGET_DIR="$STAGE/target"
declare -A RC
t0=$SECONDS
( cd field && cargo test --workspace --release 2>&1 | tail -n 400 ; exit "${PIPESTATUS[0]}" ) > field_test.log; RC[field_test]=$?
echo "field cargo test --workspace --release: exit ${RC[field_test]} ($((SECONDS-t0)) s)"
grep -E '^test result:' field_test.log | awk '{p+=$4; f+=$6} END {print "  field test totals: passed="p" failed="f}'

t0=$SECONDS
( cd dev_field_efvm && cargo test --workspace --release 2>&1 | tail -n 400 ; exit "${PIPESTATUS[0]}" ) > efvm_test.log; RC[efvm_test]=$?
echo "efvm cargo test --workspace --release: exit ${RC[efvm_test]} ($((SECONDS-t0)) s)"
grep -E '^test result:' efvm_test.log | awk '{p+=$4; f+=$6} END {print "  efvm test totals: passed="p" failed="f}'

t0=$SECONDS
( cd dev_field_efvm && ./validation/run.sh full ) > efvm_validation.log 2>&1; RC[efvm_validation]=$?
echo "efvm ./validation/run.sh full: exit ${RC[efvm_validation]} ($((SECONDS-t0)) s)"
grep -E 'test result:|ALL VALIDATIONS|PASS|FAIL|order|Cd|error' efvm_validation.log | grep -v '^warning' | tail -n 40

for f in field_test efvm_test; do
  echo "--- $f failures (if any):"; grep -E '^test .* FAILED|panicked|^error' "$f.log" | head -n 20
done
echo "=== SUMMARY field@${REF}: field_test=${RC[field_test]} efvm_test=${RC[efvm_test]} efvm_validation=${RC[efvm_validation]}"
[[ ${RC[field_test]} -eq 0 && ${RC[efvm_test]} -eq 0 && ${RC[efvm_validation]} -eq 0 ]]
