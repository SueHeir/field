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
# The screen shows everything. In <stage-dir>:
#
#   gate.log       this script's own summary, cargo's "test result:" lines and
#                  the names of failed tests. This is the file to commit.
#   *.full.log     everything cargo printed. It can hold home paths, addresses
#                  and names, so git ignores it. Do not commit it, or the screen.
#
# git ignores everything in <stage-dir>, gate.log too: copy gate.log to
# gates/<name>/ before adding it.
#
# Usage:  downstream_gates.sh <field-dir | field-git-ref> <stage-dir>
# Exit 0 only if all three steps passed.
set -uo pipefail

SRC="${1:?usage: downstream_gates.sh <field-dir|field-git-ref> <stage-dir>}"
STAGE="${2:?usage: downstream_gates.sh <field-dir|field-git-ref> <stage-dir>}"
GH=https://github.com/SueHeir

rm -rf "$STAGE" && mkdir -p "$STAGE" || exit 2
STAGE=$(cd "$STAGE" && pwd -P)
echo '*' > "$STAGE/.gitignore"
say() { printf '%s\n' "$*" | tee -a "$STAGE/gate.log"; }
# grep -a below: one stray byte in cargo's output would make grep treat the log as
# binary and print none of its lines.
#
# Failed tests by name, if the name is a plain Rust path; any other line, such as
# a doc test with its file, is only counted.
failed() {
  local id='[A-Za-z_][A-Za-z0-9_]*'
  grep -aE '^test .* \.\.\. FAILED$' "$1" |
    awk -v plain="^test $id(::$id)*( - should panic)? [.][.][.] FAILED\$" '
      $0 ~ plain {print "  " $0; next} {n++}
      END {if (n) print "  " n " more failed, named in the full log only"}' |
    tee -a "$STAGE/gate.log"
}
totals() { # totals <name> <log>: the "test result:" lines and their sum, for gate.log
  grep -aE '^test result: (ok|FAILED)\. [0-9]+ passed; [0-9]+ failed;[0-9a-z ;.]*$' "$2" |
    awk -v name="$1" '{print "  " $0; p+=$4; f+=$6} END {print "  " name " test totals: passed="p" failed="f}' |
    tee -a "$STAGE/gate.log"
  failed "$2"
}
# what the log calls the FIELD tree: never the argument, which can be a private path
SHOWN="git ref"; [[ -d "$SRC" ]] && SHOWN="local tree"

say "=== downstream runtime gate: field=${SHOWN} host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -sm)"
say "=== $(rustc -V) / $(cargo -V)"

if [[ -d "$SRC" ]]; then
  # candidate: copy the tree (no target/), so the patch path is inside STAGE
  mkdir -p "$STAGE/field"
  (cd "$SRC" && tar --exclude=./target --exclude=./_gate_* -cf - .) | (cd "$STAGE/field" && tar -xf -) || exit 2
  say "field: local tree ($(ls "$STAGE/field/crates" | tr '\n' ' '))"
else
  git clone -q "$GH/field.git" "$STAGE/field" && git -C "$STAGE/field" checkout -q "$SRC" || exit 2
  SHOWN="rev $(git -C "$STAGE/field" rev-parse HEAD)"
  say "field: $SHOWN"
fi
cd "$STAGE" || exit 2
git clone -q --depth 1 "$GH/dev_field_efvm.git" dev_field_efvm || exit 2
say "dev_field_efvm: rev $(git -C dev_field_efvm rev-parse HEAD)"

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
( cd field && cargo test --release 2>&1 | tee "$STAGE/field_test.full.log" ; exit "${PIPESTATUS[0]}" ); RC_field_test=$?
say "field cargo test --release (default-members): exit ${RC_field_test} ($((SECONDS-t0)) s)"
totals field field_test.full.log

# one package at a time: crates efvm does not use are simply not in its graph
( cd dev_field_efvm && for d in ../field/crates/*/; do
    c=$(basename "$d")
    if cargo update -q -p "$c" 2>/dev/null; then echo "updated $c"; else echo "not in graph: $c"; fi
  done ) 2>&1 | tee efvm_update.full.log
say "efvm cargo update (field_*): $(grep -ac '^updated' efvm_update.full.log) FIELD crates in efvm's graph: $(grep -a '^updated' efvm_update.full.log | cut -d' ' -f2 | tr '\n' ' ')"
RESOLVED=$(cd dev_field_efvm && cargo tree -i field_core --depth 0 2>/dev/null | head -n 1)
echo "  efvm resolves field_core as: ${RESOLVED}"
if [[ "$RESOLVED" != *"$STAGE/field/crates/field_core"* ]]; then
  say "  REDIRECT FAILED: dev_field_efvm is not using the staged FIELD"; exit 3
fi
say "  efvm resolves field_core to the staged FIELD"
say "  grass_mpi copies in efvm graph: $(cd dev_field_efvm && cargo tree -p grass_mpi --depth 0 2>/dev/null | grep -c '^grass_mpi')"

t0=$SECONDS
( cd dev_field_efvm && cargo build --workspace --release 2>&1 | tee "$STAGE/efvm_build.full.log" ; exit "${PIPESTATUS[0]}" ); RC_efvm_build=$?
say "efvm cargo build --workspace --release: exit ${RC_efvm_build} ($((SECONDS-t0)) s)"
t0=$SECONDS
( cd dev_field_efvm && cargo test --workspace --release 2>&1 | tee "$STAGE/efvm_test.full.log" ; exit "${PIPESTATUS[0]}" ); RC_efvm_test=$?
say "efvm cargo test --workspace --release: exit ${RC_efvm_test} ($((SECONDS-t0)) s)"
totals efvm efvm_test.full.log

for f in field_test efvm_build efvm_test; do
  echo "--- $f failures (if any), on the screen only:"; grep -aE '^test .* FAILED|panicked at|^error' "$f.full.log" | head -n 20
done
say "=== SUMMARY field=${SHOWN}: field_test=${RC_field_test} efvm_build=${RC_efvm_build} efvm_test=${RC_efvm_test}"
[[ ${RC_field_test} -eq 0 && ${RC_efvm_build} -eq 0 && ${RC_efvm_test} -eq 0 ]]
