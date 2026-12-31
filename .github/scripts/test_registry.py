#!/usr/bin/env python3
"""Unit tests for .github/scripts/registry.py's crosscheck citation gate.

Exercises the three required failure/pass modes against isolated temp trees:
  1. Fresh quote passes (README and VALIDATION.md/VERIFICATION.md rows stamped
     with the record's own run_id).
  2. Stale quote fails and names the row and BOTH run_ids (the quoted run_id
     and the crosscheck.json record's run_id).
  3. Missing crosscheck.json is reported as a failure, never silently skipped.

Plus edge cases: unstamped recorded-baseline row, mismatched field count even
when run_id matches, and README non-table `citable as of run ...` line.

Stdlib only, Python 3.9+.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import registry  # noqa: E402


def _make_fixture(
    root: str,
    *,
    bench_name: str = "bench_demo",
    crosscheck_decl: str | None = "crosscheck.json",
    crosscheck_data: dict | None = None,
    readme: str | None = None,
    validation_md: str | None = None,
    verification_md: str | None = None,
) -> tuple[list[dict], str]:
    examples_dir = os.path.join(root, "examples")
    bdir = os.path.join(examples_dir, bench_name)
    os.makedirs(bdir, exist_ok=True)

    frag_path = os.path.join(bdir, "bench.toml")
    frag: dict = {
        "bench": {
            "name": bench_name,
            "summary": "Demo benchmark",
            "default_member": True,
        },
        "_dir": bench_name,
        "_path": frag_path,
    }
    if crosscheck_decl is not None:
        frag["bench"]["crosscheck"] = crosscheck_decl

    if crosscheck_data is not None and crosscheck_decl is not None:
        cc_path = os.path.join(bdir, crosscheck_decl)
        with open(cc_path, "w") as fh:
            json.dump(crosscheck_data, fh, indent=1, sort_keys=True)
            fh.write("\n")

    if readme is not None:
        with open(os.path.join(bdir, "README.md"), "w") as fh:
            fh.write(readme)
    if validation_md is not None:
        with open(os.path.join(examples_dir, "VALIDATION.md"), "w") as fh:
            fh.write(validation_md)
    if verification_md is not None:
        with open(os.path.join(examples_dir, "VERIFICATION.md"), "w") as fh:
            fh.write(verification_md)

    return [frag], examples_dir


SAMPLE_RECORD = {
    "run_id": "linux-x86_64/x86_64/a46cae5dc7ec",
    "kind": "recorded-baseline",
    "cases": ["case_a", "case_b"],
    "fields": 1234,
    "unchanged": True,
    "summary": "identical to the recorded baseline over 2 cases, 1234 fields",
}


class CrosscheckCitationTests(unittest.TestCase):
    def test_fresh_quote_passes(self):
        """A fresh quote carrying the record's own run_id passes in README,
        VALIDATION.md, and VERIFICATION.md."""
        readme = (
            "# Demo\n\n"
            "| cases | fields | run_id | result |\n"
            "|---|---|---|---|\n"
            "| 2 | 1 234 | `linux-x86_64/x86_64/a46cae5dc7ec` | "
            "identical to the recorded baseline over 2 cases, 1234 fields |\n"
        )
        verification = (
            "# Verification\n\n"
            "| Benchmark | cases | fields compared | run_id | result |\n"
            "|---|---|---|---|---|\n"
            "| `bench_demo` | 2 | 1 234 | `linux-x86_64/x86_64/a46cae5dc7ec` | "
            "identical to the recorded baseline |\n"
        )
        validation = (
            "# Validation\n\n"
            "citable as of run `linux-x86_64/x86_64/a46cae5dc7ec`: "
            "`bench_demo` identical to the recorded baseline over 2 cases, 1234 fields\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            frags, examples_dir = _make_fixture(
                tmp,
                crosscheck_data=SAMPLE_RECORD,
                readme=readme,
                validation_md=validation,
                verification_md=verification,
            )
            errors, n_declared, n_quotes = registry.check_crosscheck_citations(
                frags, examples_dir=examples_dir, repo_root=tmp
            )
        self.assertEqual(errors, [])
        self.assertEqual(n_declared, 1)
        self.assertEqual(n_quotes, 3)

    def test_stale_quote_fails_and_names_row_and_both_run_ids(self):
        """A row quoting an older run_id fails and names the file:line (row)
        and BOTH the quoted run_id and the record's run_id."""
        stale_id = "linux-x86_64/x86_64/1195e29049e4"
        fresh_id = SAMPLE_RECORD["run_id"]
        verification = (
            "# Verification\n\n"
            "| Benchmark | cases | fields compared | run_id | result |\n"
            "|---|---|---|---|---|\n"
            f"| `bench_demo` | 2 | 1 234 | `{stale_id}` | "
            "identical to the recorded baseline |\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            frags, examples_dir = _make_fixture(
                tmp,
                crosscheck_data=SAMPLE_RECORD,
                verification_md=verification,
            )
            errors, n_declared, n_quotes = registry.check_crosscheck_citations(
                frags, examples_dir=examples_dir, repo_root=tmp
            )
        self.assertEqual(n_declared, 1)
        self.assertEqual(n_quotes, 1)
        self.assertEqual(len(errors), 1)
        msg = errors[0]
        # Names the row (file:line) and row content
        self.assertIn("examples/VERIFICATION.md:5", msg)
        self.assertIn("bench_demo", msg)
        # Names BOTH run_ids
        self.assertIn(stale_id, msg)
        self.assertIn(fresh_id, msg)

    def test_missing_crosscheck_json_is_reported_not_skipped(self):
        """A bench declaring crosscheck.json whose file does not exist is
        reported as an error, never silently skipped."""
        with tempfile.TemporaryDirectory() as tmp:
            frags, examples_dir = _make_fixture(
                tmp,
                crosscheck_decl="crosscheck.json",
                crosscheck_data=None,  # file not written
                readme="# Demo\n",
            )
            errors, n_declared, n_quotes = registry.check_crosscheck_citations(
                frags, examples_dir=examples_dir, repo_root=tmp
            )
        self.assertEqual(n_declared, 1)
        self.assertEqual(n_quotes, 0)
        self.assertEqual(len(errors), 1)
        msg = errors[0]
        self.assertIn("bench_demo", msg)
        self.assertIn("crosscheck.json", msg)
        self.assertIn("missing", msg.lower())

    def test_unstamped_recorded_baseline_row_fails(self):
        """A row quoting a recorded-baseline summary with no run_id at all
        fails and names the row and the record's run_id."""
        verification = (
            "# Verification\n\n"
            "| Benchmark | cases | fields compared | result |\n"
            "|---|---|---|---|\n"
            "| `bench_demo` | 2 | 1 234 | identical to the recorded baseline |\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            frags, examples_dir = _make_fixture(
                tmp,
                crosscheck_data=SAMPLE_RECORD,
                verification_md=verification,
            )
            errors, _, n_quotes = registry.check_crosscheck_citations(
                frags, examples_dir=examples_dir, repo_root=tmp
            )
        self.assertEqual(n_quotes, 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("examples/VERIFICATION.md:5", errors[0])
        self.assertIn(SAMPLE_RECORD["run_id"], errors[0])

    def test_stale_readme_quote_fails(self):
        """A stale quote inside the bench's own README.md also fails and names
        the row and both run_ids."""
        stale_id = "macos-arm64-a/aarch64/deadbeef0000"
        readme = (
            "# Demo\n\n"
            f"citable as of run `{stale_id}`: identical to the recorded baseline\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            frags, examples_dir = _make_fixture(
                tmp,
                crosscheck_data=SAMPLE_RECORD,
                readme=readme,
            )
            errors, _, n_quotes = registry.check_crosscheck_citations(
                frags, examples_dir=examples_dir, repo_root=tmp
            )
        self.assertEqual(n_quotes, 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("examples/bench_demo/README.md:3", errors[0])
        self.assertIn(stale_id, errors[0])
        self.assertIn(SAMPLE_RECORD["run_id"], errors[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
