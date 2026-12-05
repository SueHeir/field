#!/usr/bin/env python3
"""Unit tests for `tools/benchcompare.py`. Stdlib `unittest` only.

    python3 -m unittest discover -s tools -p 'test_*.py' -v
    python3 tools/test_benchcompare.py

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
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import benchcompare as bc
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
        "host": "mini-2",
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
        b["c0"]["host"] = "mini-1"
        b["c0"]["arch"] = "x86_64-Linux"
        b["c0"]["wall_seconds"] = 103.4
        self.assertTrue(compare_arch(a, b).bit_identical)
        # ...and a key that merely looks like provenance is not ignored.
        b["c0"]["hostname"] = "mini-1"
        self.assertFalse(compare_arch(a, b).bit_identical)

    def test_a_narrowed_volatile_set_sees_the_host(self):
        a, b = pair()
        b["c0"]["host"] = "mini-1"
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

    def test_refuses_a_record_set_spanning_two_targets(self):
        a = {"c0": record(ranks=1), "c1": record(case="x", ranks=4)}
        b = copy.deepcopy(a)
        with self.assertRaises(TargetMismatch) as cm:
            compare_baseline(a, b, target_keys=("mode", "ranks"))
        self.assertIn("more than one target", str(cm.exception))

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
        self.rec = self.rep.as_record("mini-2/arm64/caf0e4057")

    def test_cites_a_record_from_this_run(self):
        line = cite_comparison(self.rec, "mini-2/arm64/caf0e4057")
        self.assertIn("identical to the recorded baseline", line)
        self.assertEqual(line, self.rep.summary_line())

    def test_refuses_a_stale_record(self):
        """The defect: the record was rewritten by a later run and the document
        beside it still quotes the earlier one's numbers."""
        with self.assertRaises(StaleRecord) as cm:
            cite_comparison(self.rec, "mini-1/arm64/deadbeef0000")
        msg = str(cm.exception)
        self.assertIn("stale", msg)
        self.assertIn("caf0e4057", msg)          # the run that made the record
        self.assertIn("deadbeef0000", msg)       # the run writing the document
        self.assertIn("Re-run the sweep", msg)

    def test_refuses_a_record_with_no_run_identity(self):
        rec = dict(self.rec)
        del rec["run_id"]
        with self.assertRaises(StaleRecord) as cm:
            cite_comparison(rec, "mini-2/arm64/caf0e4057")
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
            self.assertTrue(cite_comparison(p, "mini-2/arm64/caf0e4057"))
            with self.assertRaises(StaleRecord):
                cite_comparison(p, "another/run/0000")

    def test_refuses_a_missing_file_rather_than_quoting_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(StaleRecord) as cm:
                cite_comparison(os.path.join(d, "absent.json"), "r")
            self.assertIn("does not exist", str(cm.exception))

    def test_the_record_carries_what_a_reviewer_needs(self):
        for k in ("run_id", "kind", "current", "baseline", "target", "cases",
                  "fields", "volatile", "unchanged", "summary"):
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
                os.path.dirname(os.path.abspath(__file__))))
            self.assertEqual(rid.count("/"), 2)
            self.assertTrue(all(rid.split("/")))
        finally:
            if old is not None:
                os.environ["FIELD_RUN_ID"] = old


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
