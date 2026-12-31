#!/usr/bin/env bash
# Runtime downstream gate: does dev_field_efvm still build and pass its tests
# against a given FIELD tree?
#
# FIELD is taken either from a local directory (the candidate: the worktree that
# mac-run shipped) or from a git ref of the public FIELD repo (the base). The
# script stages dev_field_efvm `main` next to it, redirects every FIELD git
# dependency of dev_field_efvm onto the staged FIELD with a `[patch]` table,
# proves the redirect took (`cargo tree -i field_core`), and runs
#
#   0. FIELD:          cargo test --release            (workspace default-members)
#   1. dev_field_efvm: cargo build --workspace --release
#   2. dev_field_efvm: cargo test  --workspace --release
#
# Run it for the base and the candidate and compare: a downstream failure is
# attributable to the candidate only if it is absent at the base.
#
# Usage:  downstream_gates.sh <field-dir | field-git-ref> <stage-dir>
# Exit 0 only if all three steps passed.
set -uo pipefail

SRC="${1:?usage: downstream_gates.sh <field-dir|field-git-ref> <stage-dir>}"
STAGE="${2:?usage: downstream_gates.sh <field-dir|field-git-ref> <stage-dir>}"
GH=https://github.com/SueHeir

rm -rf "$STAGE" && mkdir -p "$STAGE" || exit 2
STAGE=$(cd "$STAGE" && pwd -P)

# The logs and this script's own output are committed (gates/): no home paths.
hide() { sed -e "s#$STAGE#<stage>#g" -e "s#$(cd && pwd -P)#~#g" -e "s#$HOME#~#g"; }
{
echo "=== downstream runtime gate: field=${SRC} host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -sm)"
echo "=== $(rustc -V) / $(cargo -V)"

if [[ -d "$SRC" ]]; then
  # candidate: copy the tree (no target/), so the patch path is inside STAGE
  mkdir -p "$STAGE/field"
  (cd "$SRC" && tar --exclude=./target --exclude=./_gate_* -cf - .) | (cd "$STAGE/field" && tar -xf -) || exit 2
  echo "field: local tree ${SRC} ($(ls "$STAGE/field/crates" | tr '\n' ' '))"
else
  git clone -q "$GH/field.git" "$STAGE/field" && git -C "$STAGE/field" checkout -q "$SRC" || exit 2
  echo "field: rev $(git -C "$STAGE/field" rev-parse HEAD)"
fi
cd "$STAGE" || exit 2
git clone -q --depth 1 "$GH/dev_field_efvm.git" dev_field_efvm || exit 2
echo "dev_field_efvm: rev $(git -C dev_field_efvm rev-parse HEAD)"

mkdir -p dev_field_efvm/.cargo
{
  echo '[patch."https://github.com/SueHeir/field.git"]'
  for d in field/crates/*/; do
    c=$(basename "$d"); [[ -f "$d/Cargo.toml" ]] || continue
    echo "$c = { path = \"../field/crates/$c\" }"
  done
} > dev_field_efvm/.cargo/config.toml
cat dev_field_efvm/.cargo/config.toml

export CARGO_TARGET_DIR="$STAGE/target"
t0=$SECONDS
( cd field && cargo test --release 2>&1 | tail -n 800 | hide ; exit "${PIPESTATUS[0]}" ) > field_test.log; RC_field_test=$?
echo "field cargo test --release (default-members): exit ${RC_field_test} ($((SECONDS-t0)) s)"
grep -E '^test result:' field_test.log | awk '{p+=$4; f+=$6} END {print "  field test totals: passed="p" failed="f}'

# one package at a time: crates efvm does not use are simply not in its graph
( cd dev_field_efvm && for d in ../field/crates/*/; do
    c=$(basename "$d")
    if cargo update -q -p "$c" 2>/dev/null; then echo "updated $c"; else echo "not in graph: $c"; fi
  done ) 2>&1 | hide > efvm_update.log
echo "efvm cargo update (field_*): $(grep -c '^updated' efvm_update.log) FIELD crates in efvm's graph: $(grep '^updated' efvm_update.log | cut -d' ' -f2 | tr '\n' ' ')"
RESOLVED=$(cd dev_field_efvm && cargo tree -i field_core --depth 0 2>/dev/null | head -n 1)
echo "  efvm resolves field_core as: ${RESOLVED}"
if [[ "$RESOLVED" != *"$STAGE/field/crates/field_core"* ]]; then
  echo "  REDIRECT FAILED: dev_field_efvm is not using the staged FIELD"; exit 3
fi
echo "  grass_mpi copies in efvm graph: $(cd dev_field_efvm && cargo tree -p grass_mpi --depth 0 2>/dev/null | grep -c '^grass_mpi')"

t0=$SECONDS
( cd dev_field_efvm && cargo build --workspace --release 2>&1 | tail -n 200 | hide ; exit "${PIPESTATUS[0]}" ) > efvm_build.log; RC_efvm_build=$?
echo "efvm cargo build --workspace --release: exit ${RC_efvm_build} ($((SECONDS-t0)) s)"
t0=$SECONDS
( cd dev_field_efvm && cargo test --workspace --release 2>&1 | tail -n 800 | hide ; exit "${PIPESTATUS[0]}" ) > efvm_test.log; RC_efvm_test=$?
echo "efvm cargo test --workspace --release: exit ${RC_efvm_test} ($((SECONDS-t0)) s)"
grep -E '^test result:' efvm_test.log | awk '{p+=$4; f+=$6} END {print "  efvm test totals: passed="p" failed="f}'

for f in field_test efvm_build efvm_test; do
  echo "--- $f failures (if any):"; grep -E '^test .* FAILED|panicked at|^error' "$f.log" | head -n 20
done
echo "=== SUMMARY field=${SRC}: field_test=${RC_field_test} efvm_build=${RC_efvm_build} efvm_test=${RC_efvm_test}"
[[ ${RC_field_test} -eq 0 && ${RC_efvm_build} -eq 0 && ${RC_efvm_test} -eq 0 ]]
} 2>&1 | hide
exit "${PIPESTATUS[0]}"
