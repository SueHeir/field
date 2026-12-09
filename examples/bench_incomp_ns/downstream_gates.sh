#!/usr/bin/env bash
# Runtime downstream gate for a candidate FIELD revision.
#
# Unlike .github/scripts/check_downstream_matrix.sh (compile-only), this stages
# FIELD@<ref> and dev_field_efvm `main` as sibling checkouts, *redirects
# dev_field_efvm's FIELD git dependency onto the staged FIELD* with a
# `[patch]` table, proves the redirect took (`cargo tree -i field_core`), and
# runs both test suites:
#
#   0. FIELD:          cargo test --release           (workspace default-members;
#                                                      field_p4est needs a p4est
#                                                      install and is excluded
#                                                      there by design)
#   1. dev_field_efvm: cargo test --workspace --release, against FIELD@<ref>
#
# Run it twice -- once for the base (origin/main) and once for the candidate --
# and compare: a downstream failure is attributable to the candidate only if it
# is absent at the base.
#
# GRASS needs no patch: FIELD and dev_field_efvm pin the same GRASS git rev, so
# the graph has exactly one grass_* either way (checked below).
#
# Usage:  downstream_gates.sh <field-git-ref> [stage-dir] [field-repo-url]
# Exit code: 0 only if both steps passed; the per-step exit codes are printed.
set -uo pipefail

REF="${1:?usage: downstream_gates.sh <field-git-ref> [stage-dir] [field-repo-url]}"
STAGE="${2:-${MAC_RUN_WORKDIR:-$PWD}/_downstream_gate_${REF//\//_}}"
FIELD_URL="${3:-https://github.com/SueHeir/field.git}"
GH=https://github.com/SueHeir

rm -rf "$STAGE" && mkdir -p "$STAGE" && cd "$STAGE" || exit 2
STAGE=$(pwd -P)   # canonical, so the cargo-tree path check below compares like with like
echo "=== downstream runtime gate: field@${REF} host=${MAC_RUN_HOST:-$(hostname)} arch=$(uname -sm)"
echo "=== $(rustc -V) / $(cargo -V)"

git clone -q "$FIELD_URL" field && git -C field checkout -q "$REF" || exit 2
git clone -q --depth 1 "$GH/dev_field_efvm.git" dev_field_efvm || exit 2
for r in field dev_field_efvm; do echo "rev $r: $(git -C $r rev-parse HEAD)"; done

mkdir -p dev_field_efvm/.cargo
{
  echo '[patch."https://github.com/SueHeir/field.git"]'
  for c in field_core field_amr field_p4est; do
    echo "$c = { path = \"../field/crates/$c\" }"
  done
} > dev_field_efvm/.cargo/config.toml

export CARGO_TARGET_DIR="$STAGE/target"
# plain variables, not an associative array: macOS ships bash 3.2
t0=$SECONDS
( cd field && cargo test --release 2>&1 | tail -n 600 ; exit "${PIPESTATUS[0]}" ) > field_test.log; RC_field_test=$?
echo "field cargo test --release (default-members): exit ${RC_field_test} ($((SECONDS-t0)) s)"
grep -E '^test result:' field_test.log | awk '{p+=$4; f+=$6} END {print "  field test totals: passed="p" failed="f}'

( cd dev_field_efvm && cargo update -q -p field_core -p field_amr -p field_p4est ) > efvm_update.log 2>&1
echo "efvm cargo update (field_*): exit $?"
RESOLVED=$(cd dev_field_efvm && cargo tree -i field_core --depth 0 2>/dev/null | head -n 1)
echo "  efvm resolves field_core as: ${RESOLVED}"
if [[ "$RESOLVED" != *"$STAGE/field/crates/field_core"* ]]; then
  echo "  REDIRECT FAILED: dev_field_efvm is not using the staged FIELD"; exit 3
fi
echo "  grass_mpi copies in efvm graph: $(cd dev_field_efvm && cargo tree -p grass_mpi --depth 0 2>/dev/null | grep -c '^grass_mpi')"

t0=$SECONDS
( cd dev_field_efvm && cargo test --workspace --release 2>&1 | tail -n 600 ; exit "${PIPESTATUS[0]}" ) > efvm_test.log; RC_efvm_test=$?
echo "efvm cargo test --workspace --release: exit ${RC_efvm_test} ($((SECONDS-t0)) s)"
grep -E '^test result:' efvm_test.log | awk '{p+=$4; f+=$6} END {print "  efvm test totals: passed="p" failed="f}'

for f in field_test efvm_test; do
  echo "--- $f failures (if any):"; grep -E '^test .* FAILED|panicked at|^error' "$f.log" | head -n 20
done
echo "=== SUMMARY field@${REF}: field_test=${RC_field_test} efvm_test=${RC_efvm_test}"
[[ ${RC_field_test} -eq 0 && ${RC_efvm_test} -eq 0 ]]
