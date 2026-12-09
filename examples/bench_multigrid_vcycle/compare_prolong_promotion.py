#!/usr/bin/env python3
"""Old-against-new record for the promotion of `prolong_multilinear` into
`field_core` (`MeshHierarchy::prolong_multilinear`).

The benchmark's `bilinear` arm used to call a local copy of the operator in
`src/vcycle.rs`; it now calls the crate's. This script answers the two questions
that promotion has to answer, from the committed JSON alone:

  1. **Did any committed number move?** Every case of every family in the
     committed result set at `--old-ref` is re-printed beside the freshly
     measured one: `rho_table`, `rho_asym`, the model-problem L2 error and the
     verdict, plus a full-record comparison of every other field except
     `host`/`arch`/`wall_secs`. A number that moves is printed as `MOVED` and is
     the finding; nothing here widens or re-pins a band.

  2. **Do the cycles that diverged with `MeshHierarchy::prolong` converge with
     the crate operator?** For each damped-Jacobi case where the substrate's
     piecewise-constant prolongation gives `rho_asym > 1`, the same case
     (geometry, levels, schedule, weight) through `prolong_multilinear` is
     printed beside it.

Stdlib only. Needs `git` (reads the old set with `git show <ref>:<path>`), so it
runs on elizabeth-hpc against JSON pulled back from a Mac, not on the Mac.

    python3 compare_prolong_promotion.py --old-ref 0a022ff [--results results_aarch64] [--strict]

`--strict` exits 1 if any committed number moved.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOP = subprocess.check_output(
    ["git", "rev-parse", "--show-toplevel"], cwd=SCRIPT_DIR, text=True).strip()
REL = os.path.relpath(SCRIPT_DIR, TOP)
EXEMPT = {"host", "arch", "wall_secs"}


def old_files(ref: str, sub: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "ls-tree", "--name-only", f"{ref}:{REL}/{sub}"], cwd=TOP, text=True)
    return sorted(n for n in out.split() if n.endswith(".json"))


def old_json(ref: str, sub: str, name: str) -> dict:
    return json.loads(subprocess.check_output(
        ["git", "show", f"{ref}:{REL}/{sub}/{name}"], cwd=TOP, text=True))


def fmt(x) -> str:
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-ref", required=True, help="git ref holding the pre-promotion results")
    ap.add_argument("--results", default="results", help="results dir (results or results_aarch64)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any committed number moved")
    a = ap.parse_args()

    names = old_files(a.old_ref, a.results)
    moved_cases, moved_fields, missing = [], 0, []
    new_by_name = {}
    print(f"OLD ({a.old_ref}) vs NEW (working tree) -- {a.results}/, {len(names)} committed cases")
    print("=" * 118)
    hdr = f"{'case':58s} {'rho_table old':>13s} {'new':>11s} {'rho_asym old':>13s} {'new':>11s} {'L2 err old':>11s} {'new':>11s}  same?"
    print(hdr)
    for n in names:
        o = old_json(a.old_ref, a.results, n)
        p = os.path.join(SCRIPT_DIR, a.results, n)
        if not os.path.exists(p):
            missing.append(n)
            print(f"{n[:-5]:58s} NEW RESULT MISSING")
            continue
        with open(p) as fh:
            w = json.load(fh)
        new_by_name[n] = w
        # Compare canonical JSON text, not Python values: the binary writes
        # `jacobi_omega: NaN` for RBGS cases, and NaN != NaN would report a
        # move that is not one.
        diffs = sorted(k for k in set(o) | set(w) if k not in EXEMPT
                       and json.dumps(o.get(k)) != json.dumps(w.get(k)))
        same = "yes" if not diffs else "MOVED: " + ",".join(diffs)
        if diffs:
            moved_cases.append(n)
            moved_fields += len(diffs)
        print(f"{n[:-5]:58s} {fmt(o.get('rho_table')):>13s} {fmt(w.get('rho_table')):>11s} "
              f"{fmt(o.get('rho_asym')):>13s} {fmt(w.get('rho_asym')):>11s} "
              f"{o.get('mms_discrete_l2_error', float('nan')):11.3e} "
              f"{w.get('mms_discrete_l2_error', float('nan')):11.3e}  {same}")
    print("=" * 118)
    print(f"{len(names)} cases compared on every field but {sorted(EXEMPT)}: "
          f"{len(moved_cases)} moved ({moved_fields} fields), {len(missing)} missing")

    # Question 2: the divergent injection cases against the crate operator.
    print()
    print("DIVERGED WITH MeshHierarchy::prolong  vs  SAME CASE WITH MeshHierarchy::prolong_multilinear (new run)")
    print("=" * 118)
    print(f"{'case (jacobi)':44s} {'prolong rho_asym':>17s} {'L2 err':>11s}   "
          f"{'multilinear rho_asym':>20s} {'L2 err':>11s} converges?")
    n_div, n_fixed = 0, 0
    for n, w in sorted(new_by_name.items()):
        if w.get("prolongation") != "injection" or w.get("smoother") != "jacobi" or w.get("ranks") != 1:
            continue
        if not (w["rho_asym"] > 1.0):
            continue
        twin = n.replace("-injection-", "-bilinear-")
        b = new_by_name.get(twin)
        n_div += 1
        if b is None:
            print(f"{n[:-5]:44s} twin {twin} MISSING")
            continue
        ok = b["rho_asym"] < 1.0 and b["mms_discrete_l2_error"] < 1e-3
        n_fixed += ok
        key = n[:-5].replace("-injection", "").replace("-jacobi", "")
        print(f"{key:44s} {w['rho_asym']:17.4f} {w['mms_discrete_l2_error']:11.3e}   "
              f"{b['rho_asym']:20.4f} {b['mms_discrete_l2_error']:11.3e}  "
              f"{'yes' if ok else 'NO'}")
    print("=" * 118)
    print(f"{n_div} single-rank damped-Jacobi cases diverge (rho_asym > 1) with prolong; "
          f"{n_fixed} of them converge with prolong_multilinear")

    if missing or not names:
        return 2
    if a.strict and moved_cases:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
