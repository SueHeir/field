#!/usr/bin/env python3
"""Unit tests for `.github/scripts/benchcompare.py`. Stdlib `unittest` only.

    python3 -m unittest discover -s .github/scripts -p 'test_*.py' -v
    python3 .github/scripts/test_benchcompare.py

The six fixtures the comparators were commissioned against, each with its own
test case below:

  identical records   `TestArchIdentical`      -> "bit-identical"
  one changed value   `TestArchChangedValue`   -> worst field, with both values
  an added field      `TestArchAddedField`     -> detected (the harvested copy
                                                  walked `a`'s keys only and
                                                  compared this clean)
  a dropped field     `TestArchDroppedField`   -> detected
  a cross-target pair `TestBaselineTarget`     -> refused
  a stale baseline    `TestCitation`           -> refused

Plus the properties that make those six mean something: the volatile set is the
*only* thing ignored, key-set disagreement is a refusal rather than an
intersection, and the worst field reported is deterministic.
"""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import benchcompare as bc
import sweeplib
from benchcompare import (KeySetDisagreement, StaleRecord, TargetMismatch,
                          compare_arch, compare_baseline, cite_comparison)


# ───────────────────────────── fixtures ─────────────────────────────

def record(case="ref_boundary_n64", ranks=1, energy=1.0984e-12):
    """A record shaped like FIELD's: declared target keys, provenance keys that
    are *supposed* to differ between hosts, scalars, and a nested array of
    per-sample objects, so the walk is exercised over real nesting."""
    return {
        "case": case,
        "mode": "forest",
        "ranks": ranks,
        "decomp": "auto",
        # provenance: the declared volatile set, which must be ignored
        "host": "macos-arm64-b",
        "arch": "arm64-Darwin",
        "wall_seconds": 41.7,
        # scalars
        "steps": 318,
        "n_cells_total": 274625,
        "timed_out": False,
        "audit_aliased_ghosts": 0,
        "audit_rpx_max_abs": None,
        "samples": [
            {"t": 0.0, "energy_drift": 0.0, "min_rho": 0.125, "label": "init"},
            {"t": 0.4, "energy_drift": 6.1e-13, "min_rho": 0.124, "label": "mid"},
            {"t": 0.8, "energy_drift": energy, "min_rho": 0.121, "label": "end"},
        ],
    }


def pair(**kw):
    """`(a, b)` record sets over one case, b a deep copy of a."""
    a = {"c0": record(**kw)}
    return a, copy.deepcopy(a)


TARGET = ("case", "mode", "ranks", "decomp")


# ───────────────── fixture 1: identical records ─────────────────

class TestArchIdentical(unittest.TestCase):
    def test_bit_identical(self):
        a, b = pair()
        r = compare_arch(a, b)
        self.assertTrue(r.bit_identical)
        self.assertEqual(r.diffs, [])
        self.assertIn("bit-identical", r.report())
        self.assertNotIn("worst", r.report())

    def test_every_leaf_is_actually_compared(self):
        """A comparator that walks nothing also reports bit-identical. The leaf
        count is the evidence that it walked: 8 top-level non-volatile, non-
        container leaves plus 3 samples x 4 fields."""
        a, b = pair()
        r = compare_arch(a, b)
        self.assertEqual(r.leaves, 9 + 3 * 4)
        self.assertEqual(r.compared, ["c0"])
        self.assertEqual(r.missing, [])

    def test_volatile_keys_are_the_only_thing_ignored(self):
        a, b = pair()
        b["c0"]["host"] = "macos-arm64-a"
        b["c0"]["arch"] = "x86_64-Linux"
        b["c0"]["wall_seconds"] = 103.4
        self.assertTrue(compare_arch(a, b).bit_identical)
        # ...and a key that merely looks like provenance is not ignored.
        b["c0"]["hostname"] = "macos-arm64-a"
        self.assertFalse(compare_arch(a, b).bit_identical)

    def test_a_narrowed_volatile_set_sees_the_host(self):
        a, b = pair()
        b["c0"]["host"] = "macos-arm64-a"
        r = compare_arch(a, b, volatile=("wall_seconds",))
        self.assertFalse(r.bit_identical)
        self.assertEqual(r.worst.path, "c0/host")


# ───────────────── fixture 2: one changed value ─────────────────

class TestArchChangedValue(unittest.TestCase):
    def test_reports_worst_field_with_both_values(self):
        a, b = pair()
        b["c0"]["samples"][2]["energy_drift"] = 1.0984e-12 * (1 + 3e-16)
        r = compare_arch(a, b)
        self.assertFalse(r.bit_identical)
        self.assertEqual(r.worst.path, "c0/samples[2]/energy_drift")
        # both values, at full precision: a relative difference alone cannot be
        # judged last-bit or real.
        d = r.worst.describe()
        self.assertIn(repr(a["c0"]["samples"][2]["energy_drift"]), d)
        self.assertIn(repr(b["c0"]["samples"][2]["energy_drift"]), d)
        self.assertIn("worst difference", r.report())

    def test_list_index_is_in_the_path(self):
        """The harvested copy reused the parent path when descending into a
        list, so the worst field named `samples` and not which sample."""
        a, b = pair()
        b["c0"]["samples"][1]["min_rho"] = 0.999
        self.assertEqual(compare_arch(a, b).worst.path, "c0/samples[1]/min_rho")

    def test_worst_is_the_largest_not_the_first(self):
        a, b = pair()
        b["c0"]["samples"][0]["min_rho"] = 0.126        # ~1.6e-2 relative
        b["c0"]["samples"][2]["min_rho"] = 0.1210000001  # ~8e-10 relative
        r = compare_arch(a, b)
        self.assertEqual(r.worst.path, "c0/samples[0]/min_rho")
        self.assertEqual(len(r.diffs), 2)

    def test_structural_outranks_any_numeric_drift(self):
        a, b = pair()
        b["c0"]["samples"][0]["min_rho"] = 0.9     # large, but numeric
        del b["c0"]["steps"]                        # structural
        self.assertEqual(compare_arch(a, b).worst.path, "c0/steps")

    def test_worst_field_is_deterministic_under_a_tie(self):
        a, b = pair()
        b["c0"]["samples"][0]["min_rho"] = 0.25     # exactly 2x -> rel 0.5
        b["c0"]["samples"][1]["min_rho"] = 0.248    # exactly 2x -> rel 0.5
        seen = {compare_arch(a, b).worst.path for _ in range(5)}
        self.assertEqual(seen, {"c0/samples[0]/min_rho"})

    def test_a_number_replaced_by_a_bool_is_a_difference(self):
        """`isinstance(True, int)` is true in Python and `True == 1`, so a
        comparator that tests `a != b` on numbers alone would miss this."""
        a, b = pair()
        a["c0"]["steps"] = 1
        b["c0"]["steps"] = True
        r = compare_arch(a, b)
        self.assertFalse(r.bit_identical)
        self.assertTrue(r.worst.structural)
        self.assertIn("number vs bool", r.worst.why)

    def test_zero_against_zero_is_identical_not_a_division(self):
        a, b = pair()
        self.assertEqual(bc.rel_diff(0.0, 0.0), 0.0)
        self.assertTrue(compare_arch(a, b).bit_identical)

    def test_nan_does_not_compare_clean_against_itself(self):
        a, b = pair()
        a["c0"]["samples"][0]["energy_drift"] = float("nan")
        b["c0"]["samples"][0]["energy_drift"] = float("nan")
        r = compare_arch(a, b)
        self.assertFalse(r.bit_identical)
        self.assertEqual(r.worst.path, "c0/samples[0]/energy_drift")


# ───────────────── fixture 3: an added field ─────────────────

class TestArchAddedField(unittest.TestCase):
    def test_a_field_added_on_the_second_side_is_detected(self):
        """The defect in the harvested copy: it iterated `a`'s keys only, so a
        record written by a *newer* binary compared clean."""
        a, b = pair()
        b["c0"]["audit_new_quantity"] = 1.5e-16
        r = compare_arch(a, b)
        self.assertFalse(r.bit_identical)
        self.assertEqual(r.worst.path, "c0/audit_new_quantity")
        self.assertIn("added on the second side", r.worst.why)

    def test_added_deep_in_a_list_element(self):
        a, b = pair()
        b["c0"]["samples"][1]["max_mach_ambient"] = 403.0
        r = compare_arch(a, b)
        self.assertEqual(r.worst.path, "c0/samples[1]/max_mach_ambient")

    def test_an_extra_case_is_named_not_ignored(self):
        a, b = pair()
        b["c1"] = record(case="ref_interior_n64")
        r = compare_arch(a, b)
        self.assertEqual(r.extra, ["c1"])
        self.assertEqual(r.compared, ["c0"])
        self.assertIn("present only on the second side", r.report())


# ───────────────── fixture 4: a dropped field ─────────────────

class TestArchDroppedField(unittest.TestCase):
    def test_a_field_dropped_on_the_second_side_is_detected(self):
        a, b = pair()
        del b["c0"]["audit_aliased_ghosts"]
        r = compare_arch(a, b)
        self.assertFalse(r.bit_identical)
        self.assertEqual(r.worst.path, "c0/audit_aliased_ghosts")
        self.assertIn("absent on the second side", r.worst.why)

    def test_a_dropped_list_element_is_a_length_difference(self):
        a, b = pair()
        b["c0"]["samples"].pop()
        r = compare_arch(a, b)
        self.assertEqual(r.worst.path, "c0/samples")
        self.assertIn("3 vs 2 elements", r.worst.why)

    def test_an_absent_case_scopes_the_bit_identical_claim(self):
        """A half-populated second side must not read as a clean reproduction."""
        a, b = pair()
        a["c1"] = record(case="ref_interior_n64")
        r = compare_arch(a, b)
        self.assertTrue(r.bit_identical)       # over what was compared
        self.assertEqual(r.missing, ["c1"])
        self.assertIn("over the 1 present", r.report())
        self.assertIn("1 case(s) absent", r.report())
        self.assertIn("1/2 cases", r.report())

    def test_nothing_in_common_compares_nothing_and_says_so(self):
        a, _ = pair()
        r = compare_arch(a, {"other": record()})
        self.assertIn("nothing was compared", r.report())

    def test_a_structural_break_reports_rather_than_raises(self):
        """A stale second-arch directory written by an older binary must show up
        as a difference a gate run can print, not as a traceback."""
        a, b = pair()
        b["c0"]["samples"] = {"t": 0.0}         # object where an array was
        r = compare_arch(a, b)                   # must not raise
        self.assertEqual(r.worst.path, "c0/samples")
        self.assertIn("array vs object", r.worst.why)

    def test_gate_false_is_ok_and_gate_true_is_not(self):
        a, b = pair()
        b["c0"]["steps"] = 319
        self.assertTrue(compare_arch(a, b, gate=False).ok)
        self.assertFalse(compare_arch(a, b, gate=True).ok)
        self.assertIn("NOT gated", compare_arch(a, b).report())
        self.assertIn("GATED", compare_arch(a, b, gate=True).report())


# ───────────────── fixture 5: a cross-target pair ─────────────────

class TestBaselineTarget(unittest.TestCase):
    def test_identical_run_against_its_baseline(self):
        a, b = pair()
        r = compare_baseline(a, b, target_keys=TARGET)
        self.assertTrue(r.unchanged)
        self.assertIn("identical to the recorded baseline", r.report())

    def test_refuses_two_different_targets(self):
        """A 4-rank record against a 1-rank one produces a number, and that
        number means nothing."""
        a = {"c0": record(ranks=4)}
        b = {"c0": record(ranks=1)}
        with self.assertRaises(TargetMismatch) as cm:
            compare_baseline(a, b, target_keys=TARGET)
        self.assertIn("two different targets", str(cm.exception))
        self.assertIn("4", str(cm.exception))
        self.assertIn("1", str(cm.exception))

    def test_a_set_spanning_many_cases_is_fine_when_each_pair_agrees(self):
        """A benchmark's record set deliberately spans cases; what must not
        differ is what a *pair* measured."""
        a = {"c0": record(ranks=1), "c1": record(case="x", ranks=4)}
        b = copy.deepcopy(a)
        r = compare_baseline(a, b, target_keys=("mode", "ranks"))
        self.assertTrue(r.unchanged)
        self.assertEqual(r.cases, ["c0", "c1"])
        # A set spanning several targets names the keys each pair agreed on,
        # rather than inventing a single target it does not have.
        self.assertIsNone(r.target)
        self.assertIn("2 case pairs, each agreeing on 'mode', 'ranks'",
                      r.report())

    def test_a_single_target_set_names_the_target_itself(self):
        a, b = pair()
        r = compare_baseline(a, b, target_keys=TARGET)
        self.assertEqual(r.target, ("ref_boundary_n64", "forest", 1, "auto"))
        self.assertIn("target ('ref_boundary_n64', 'forest', 1, 'auto')",
                      r.report())

    def test_refuses_a_case_re_decomposed_since_the_baseline(self):
        """The file stems still line up, which is exactly the trap: the pair is
        a 4-rank run against a 1-rank one."""
        a = {"c0": record(ranks=1), "c1": record(case="x", ranks=4)}
        b = copy.deepcopy(a)
        b["c1"]["ranks"] = 2
        with self.assertRaises(TargetMismatch) as cm:
            compare_baseline(a, b, target_keys=("mode", "ranks"))
        self.assertIn("'c1'", str(cm.exception))
        self.assertIn("two different targets", str(cm.exception))

    def test_refuses_two_different_set_targets(self):
        a, b = pair()
        with self.assertRaises(TargetMismatch) as cm:
            compare_baseline(a, b, target_keys=TARGET,
                             set_target="bench_periodic_halo",
                             baseline_set_target="bench_mesh_identities")
        self.assertIn("two different targets", str(cm.exception))
        self.assertIn("bench_mesh_identities", str(cm.exception))

    def test_matching_set_targets_pass_through(self):
        a, b = pair()
        r = compare_baseline(a, b, target_keys=TARGET, set_target="x",
                             baseline_set_target="x")
        self.assertTrue(r.unchanged)

    def test_refuses_a_record_that_declares_no_target(self):
        a, b = pair()
        del b["c0"]["decomp"]
        with self.assertRaises(TargetMismatch) as cm:
            compare_baseline(a, b, target_keys=TARGET)
        self.assertIn("declares no target", str(cm.exception))

    def test_target_difference_is_checked_before_any_value(self):
        """Values agreeing must not excuse a target mismatch."""
        a = {"c0": record(ranks=4)}
        b = {"c0": record(ranks=2)}
        with self.assertRaises(TargetMismatch):
            compare_baseline(a, b, target_keys=TARGET)

    # key-set disagreement: a refusal, never an intersection
    def test_refuses_a_missing_case_rather_than_comparing_the_rest(self):
        a = {"c0": record(), "c1": record(case="other")}
        b = {"c0": record()}
        with self.assertRaises(KeySetDisagreement) as cm:
            compare_baseline(a, b, target_keys=TARGET)
        self.assertIn("case key sets disagree", str(cm.exception))
        self.assertIn("c1", str(cm.exception))

    def test_refuses_an_extra_case_too(self):
        a = {"c0": record()}
        b = {"c0": record(), "c9": record(case="other")}
        with self.assertRaises(KeySetDisagreement) as cm:
            compare_baseline(a, b, target_keys=TARGET)
        self.assertIn("only in the baseline: c9", str(cm.exception))

    def test_refuses_a_dropped_field(self):
        a, b = pair()
        del b["c0"]["audit_aliased_ghosts"]
        with self.assertRaises(KeySetDisagreement) as cm:
            compare_baseline(a, b, target_keys=TARGET)
        self.assertIn("field key sets disagree", str(cm.exception))
        self.assertIn("audit_aliased_ghosts", str(cm.exception))

    def test_refuses_an_added_field(self):
        a, b = pair()
        b["c0"]["samples"][0]["new_probe"] = 0.0
        with self.assertRaises(KeySetDisagreement) as cm:
            compare_baseline(a, b, target_keys=TARGET)
        self.assertIn("c0/samples[0]/new_probe", str(cm.exception))

    def test_refuses_a_changed_sample_count(self):
        a, b = pair()
        b["c0"]["samples"].pop()
        with self.assertRaises(KeySetDisagreement):
            compare_baseline(a, b, target_keys=TARGET)

    def test_refuses_an_empty_side(self):
        a, _ = pair()
        with self.assertRaises(KeySetDisagreement):
            compare_baseline(a, {}, target_keys=TARGET)
        with self.assertRaises(KeySetDisagreement):
            compare_baseline({}, a, target_keys=TARGET)

    def test_a_changed_value_is_a_report_not_a_refusal(self):
        """Key sets agreeing, a moved number is exactly what the comparison is
        for: it is reported with both values, not raised."""
        a, b = pair()
        b["c0"]["samples"][2]["energy_drift"] = 4.2e-9
        r = compare_baseline(a, b, target_keys=TARGET)
        self.assertFalse(r.unchanged)
        self.assertEqual(r.worst.path, "c0/samples[2]/energy_drift")
        self.assertIn("4.2e-09", r.report())

    def test_target_keys_are_excluded_from_the_walk(self):
        """They are the comparison's premise, already checked, so they must not
        also be counted as compared fields."""
        a, b = pair()
        r = compare_baseline(a, b, target_keys=TARGET)
        self.assertEqual(r.leaves, compare_arch(a, b).leaves - len(TARGET))


# ───────────────── fixture 6: a stale baseline ─────────────────

class TestCitation(unittest.TestCase):
    def setUp(self):
        a, b = pair()
        self.rep = compare_baseline(a, b, target_keys=TARGET)
        self.rec = self.rep.as_record("macos-arm64-b/arm64/caf0e4057")

    def test_cites_a_record_from_this_run(self):
        line = cite_comparison(self.rec, "macos-arm64-b/arm64/caf0e4057")
        self.assertIn("identical to the recorded baseline", line)
        self.assertEqual(line, self.rep.summary_line())

    def test_refuses_a_stale_record(self):
        """The defect: the record was rewritten by a later run and the document
        beside it still quotes the earlier one's numbers."""
        with self.assertRaises(StaleRecord) as cm:
            cite_comparison(self.rec, "macos-arm64-a/arm64/deadbeef0000")
        msg = str(cm.exception)
        self.assertIn("stale", msg)
        self.assertIn("caf0e4057", msg)          # the run that made the record
        self.assertIn("deadbeef0000", msg)       # the run writing the document
        self.assertIn("Re-run the sweep", msg)

    def test_refuses_a_record_with_no_run_identity(self):
        rec = dict(self.rec)
        del rec["run_id"]
        with self.assertRaises(StaleRecord) as cm:
            cite_comparison(rec, "macos-arm64-b/arm64/caf0e4057")
        self.assertIn("no run identity", str(cm.exception))

    def test_refuses_an_empty_or_blank_stamp(self):
        for bad in ({}, {"run_id": ""}, {"run_id": None}):
            with self.assertRaises(StaleRecord):
                cite_comparison(bad, "r")

    def test_cites_from_a_path_and_refuses_a_stale_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "crosscheck.json")
            with open(p, "w") as fh:
                json.dump(self.rec, fh)
            self.assertTrue(cite_comparison(p, "macos-arm64-b/arm64/caf0e4057"))
            with self.assertRaises(StaleRecord):
                cite_comparison(p, "another/run/0000")

    def test_refuses_a_missing_file_rather_than_quoting_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(StaleRecord) as cm:
                cite_comparison(os.path.join(d, "absent.json"), "r")
            self.assertIn("does not exist", str(cm.exception))

    def test_the_record_carries_what_a_reviewer_needs(self):
        for k in ("run_id", "kind", "current", "baseline", "target",
                  "target_keys", "cases", "fields", "volatile", "unchanged",
                  "summary"):
            self.assertIn(k, self.rec)
        self.assertEqual(self.rec["volatile"], list(bc.VOLATILE))
        self.assertTrue(self.rec["unchanged"])
        json.dumps(self.rec)                      # must be committable as-is

    def test_run_id_is_overridable_for_reproducibility(self):
        old = os.environ.get("FIELD_RUN_ID")
        os.environ["FIELD_RUN_ID"] = "pinned/for/ci"
        try:
            self.assertEqual(bc.current_run_id(), "pinned/for/ci")
        finally:
            if old is None:
                del os.environ["FIELD_RUN_ID"]
            else:
                os.environ["FIELD_RUN_ID"] = old

    def test_run_id_without_the_override_names_host_arch_and_commit(self):
        old = os.environ.pop("FIELD_RUN_ID", None)
        try:
            rid = bc.current_run_id(cwd=os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            self.assertEqual(rid.count("/"), 2)
            self.assertTrue(all(rid.split("/")))
        finally:
            if old is not None:
                os.environ["FIELD_RUN_ID"] = old


class TestRunHost(unittest.TestCase):
    """The run id must not name the machine, and must still tell two apart."""

    def host(self, seed, label=""):
        with mock.patch.dict(os.environ, {"MAC_RUN_HOST": label}), \
                mock.patch.object(bc, "_machine_seed", return_value=seed):
            return bc.run_host()

    def test_two_machines_of_one_platform_differ(self):
        self.assertNotEqual(self.host("seed-1"), self.host("seed-2"))
        self.assertEqual(self.host("seed-1"), self.host("seed-1"))

    def test_the_seed_and_the_network_name_are_not_in_it(self):
        with mock.patch("platform.node", return_value="private-name"):
            host = self.host("seed-1")
        self.assertRegex(host, r"^[a-z]+-\w+-[0-9a-f]{6}$")
        self.assertNotIn("private-name", host)
        self.assertNotIn("seed-1", host)

    def test_a_given_label_is_used_as_it_is(self):
        self.assertEqual(self.host("seed-1", "node-a"), "node-a")

    def test_the_bare_platform_name_is_not_a_label(self):
        # `mac-run` gives it to every machine it has no label for.
        bare = sweeplib.host_label()
        self.assertNotEqual(self.host("seed-1", bare), self.host("seed-2", bare))

    def test_a_record_from_another_machine_is_refused(self):
        rec = {"run_id": self.host("seed-1") + "/x86_64/abc", "summary": "s"}
        with self.assertRaises(StaleRecord):
            cite_comparison(rec, self.host("seed-2") + "/x86_64/abc")


# ───────────────── loading records off disk ─────────────────

class TestLoadRecords(unittest.TestCase):
    def test_absent_directory_is_an_empty_set_not_an_error(self):
        self.assertEqual(bc.load_records("/nonexistent/dir/xyz"), {})

    def test_loads_stems_sorted_and_ignores_non_json(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("b.json", "a.json", "notes.md"):
                with open(os.path.join(d, name), "w") as fh:
                    fh.write("{}" if name.endswith(".json") else "x")
            self.assertEqual(list(bc.load_records(d)), ["a", "b"])

    def test_round_trips_a_real_record_through_json(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "c0.json"), "w") as fh:
                json.dump(record(), fh, indent=1, sort_keys=True)
            got = bc.load_records(d)
            self.assertTrue(compare_arch({"c0": record()}, got).bit_identical)


# ───────────────── the glue: records on disk, and in git ─────────────────

def _git(repo, *args):
    return subprocess.run(("git",) + args, cwd=repo, capture_output=True,
                          text=True, check=True).stdout


class TestGlue(unittest.TestCase):
    """`compare_and_report` against a throwaway git repo, so the committed
    baseline is a real `git show` and not a mock of one."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = self.tmp.name
        self.rec_dir = os.path.join(self.repo, "examples", "b", "results")
        _git(self.repo, "init", "-q", "-b", "main")
        _git(self.repo, "config", "user.email", "t@t")
        _git(self.repo, "config", "user.name", "t")
        self.records = {"c0": record(), "c1": record(case="other")}
        bc.write_records(self.rec_dir, self.records)
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "records")
        self.addCleanup(self.tmp.cleanup)

    def run_it(self, records, **kw):
        lines = []
        f = bc.compare_and_report(
            records, self.rec_dir, target_keys=TARGET, repo_root=self.repo,
            run_id="test/run/0", out=lines.append, **kw)
        return f, "\n".join(str(x) for x in lines)

    def test_write_records_round_trips_and_is_diff_stable(self):
        before = bc.load_records(self.rec_dir)
        bc.write_records(self.rec_dir, self.records)
        self.assertEqual(_git(self.repo, "status", "--porcelain"), "")
        self.assertEqual(sorted(before), ["c0", "c1"])

    def test_committed_records_reads_the_commit_not_the_worktree(self):
        mutated = copy.deepcopy(self.records)
        mutated["c0"]["steps"] = 999
        bc.write_records(self.rec_dir, mutated)
        committed = bc.committed_records(self.rec_dir, self.repo)
        self.assertEqual(committed["c0"]["steps"], 318)
        self.assertEqual(bc.load_records(self.rec_dir)["c0"]["steps"], 999)

    def test_committed_records_is_empty_for_an_uncommitted_directory(self):
        self.assertEqual(
            bc.committed_records(os.path.join(self.repo, "nope"), self.repo), {})

    def test_an_unchanged_rerun_reports_identical_and_fails_nothing(self):
        f, text = self.run_it(copy.deepcopy(self.records))
        self.assertEqual(f, [])
        self.assertIn("identical to the recorded baseline", text)

    def test_a_moved_number_is_reported_with_both_values(self):
        r = copy.deepcopy(self.records)
        r["c0"]["samples"][2]["energy_drift"] = 9.9e-12
        f, text = self.run_it(r)
        self.assertEqual(f, [])          # reported, not gated
        self.assertIn("c0/samples[2]/energy_drift", text)
        self.assertIn("9.9e-12", text)

    def test_a_refusal_is_a_failure_not_a_quieter_pass(self):
        r = copy.deepcopy(self.records)
        del r["c1"]
        f, text = self.run_it(r)
        self.assertEqual(len(f), 1)
        self.assertIn("REFUSED", f[0])
        self.assertIn("case key sets disagree", f[0])

    def test_a_re_decomposed_case_is_refused_through_the_glue(self):
        r = copy.deepcopy(self.records)
        r["c1"]["ranks"] = 4
        f, _ = self.run_it(r)
        self.assertEqual(len(f), 1)
        self.assertIn("two different targets", f[0])

    def test_the_crosscheck_record_is_written_stamped_and_cited(self):
        cc = os.path.join(self.repo, "examples", "b", "crosscheck.json")
        f, text = self.run_it(copy.deepcopy(self.records), crosscheck=cc)
        self.assertEqual(f, [])
        with open(cc) as fh:
            rec = json.load(fh)
        self.assertEqual(rec["run_id"], "test/run/0")
        self.assertIn("citable as of run test/run/0", text)
        # ...and the same file is refused to a later run, which is the defect.
        with self.assertRaises(StaleRecord):
            cite_comparison(cc, "test/run/1")

    def test_a_stale_crosscheck_left_by_an_earlier_run_is_refused(self):
        cc = os.path.join(self.repo, "examples", "b", "crosscheck.json")
        with open(cc, "w") as fh:
            json.dump({"run_id": "an/earlier/run", "summary": "all good"}, fh)
        # The glue rewrites it, so the refusal has to come from a run that
        # cannot rewrite it -- the document-writing side.
        with self.assertRaises(StaleRecord) as cm:
            cite_comparison(cc, "test/run/0")
        self.assertIn("an/earlier/run", str(cm.exception))

    def test_write_false_leaves_the_record_directory_alone(self):
        """A sweep with its own committed schema must keep writing it."""
        r = copy.deepcopy(self.records)
        r["c0"]["steps"] = 777
        f, text = self.run_it(r, write=False)
        self.assertIn("comparing 2 record(s)", text)
        self.assertEqual(bc.load_records(self.rec_dir)["c0"]["steps"], 318)
        self.assertIn("c0/steps", text)              # still compared

    def test_transform_is_applied_to_both_sides(self):
        r = copy.deepcopy(self.records)
        r["c0"]["steps"] = "318"                     # a string, as stdout gives
        f, text = self.run_it(r, write=False, transform=bc.numify)
        self.assertEqual(f, [])
        self.assertIn("identical to the recorded baseline", text)
        # ...and without the transform the same pair is a difference
        f2, text2 = self.run_it(copy.deepcopy(r), write=False)
        self.assertIn("c0/steps", text2)

    def test_an_absent_arch_dir_is_a_skip_with_a_reason(self):
        f, text = self.run_it(copy.deepcopy(self.records),
                              arch_dir=os.path.join(self.repo, "x86"))
        self.assertEqual(f, [])
        self.assertIn("cross-architecture comparison is skipped", text)

    def test_the_header_falls_back_to_host_then_says_unrecorded(self):
        a, b = pair()
        del a["c0"]["arch"]
        a["c0"]["host"] = "linux-x86_64/x86_64"
        self.assertIn("linux-x86_64/x86_64", compare_arch(a, b).report())
        del a["c0"]["host"]
        self.assertIn("unrecorded", compare_arch(a, b).report())
        self.assertNotIn("? vs ?", compare_arch(a, b).report())

    def test_a_present_arch_dir_is_compared_and_reported(self):
        arch = os.path.join(self.repo, "examples", "b", "results_x86")
        other = copy.deepcopy(self.records)
        other["c0"]["host"] = "linux-x86_64"
        other["c0"]["arch"] = "x86_64-Linux"
        other["c0"]["samples"][1]["energy_drift"] = 6.1e-13 * (1 + 2.2e-16)
        bc.write_records(arch, other)
        f, text = self.run_it(copy.deepcopy(self.records), arch_dir=arch)
        self.assertEqual(f, [])
        self.assertIn("x86_64-Linux", text)
        self.assertIn("c0/samples[1]/energy_drift", text)
        # gate=True turns the same difference into a failure
        f2, _ = self.run_it(copy.deepcopy(self.records), arch_dir=arch, gate=True)
        self.assertEqual(len(f2), 1)
        self.assertIn("cross-architecture reproduction moved", f2[0])


class TestNumify(unittest.TestCase):
    """`numify` is what gives a stdout-parsed record access to the numeric
    path; without it every moved digit is a structural mismatch."""

    def test_converts_numbers_and_leaves_everything_else(self):
        got = bc.numify({"a": "318", "b": "1.0984e-12", "c": "-0.5",
                         "decomp": "1,2,1", "periodic": "all",
                         "status": "PASS", "flag": True, "n": None,
                         "rows": [{"x": "0"}, {"x": "2"}]})
        self.assertEqual(got["a"], 318)
        self.assertIsInstance(got["a"], int)
        self.assertEqual(got["b"], 1.0984e-12)
        self.assertEqual(got["c"], -0.5)
        self.assertEqual(got["decomp"], "1,2,1")
        self.assertEqual(got["periodic"], "all")
        self.assertEqual(got["status"], "PASS")
        self.assertIs(got["flag"], True)
        self.assertIsNone(got["n"])
        self.assertEqual(got["rows"], [{"x": 0}, {"x": 2}])

    def test_a_last_bit_difference_becomes_relative_not_structural(self):
        a = {"c0": {"target": "t", "rows": [{"v": "0.12500000000000003"}]}}
        b = {"c0": {"target": "t", "rows": [{"v": "0.125"}]}}
        raw = compare_arch(a, b)
        self.assertTrue(raw.worst.structural)        # strings: equality only
        num = compare_arch(bc.numify(a), bc.numify(b))
        self.assertFalse(num.worst.structural)
        self.assertLess(num.worst.rel, 1e-15)
        self.assertEqual(num.worst.path, "c0/rows[0]/v")


if __name__ == "__main__":
    unittest.main(verbosity=2)
