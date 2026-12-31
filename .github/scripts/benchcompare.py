#!/usr/bin/env python3
"""Record comparators shared by FIELD's `examples/*/sweep.py` gates. Stdlib only.

Two comparators, both operating on *records* — the committed per-case JSON a
benchmark writes — and both walking them field by field over arbitrary nesting
rather than over a hand-listed set of gate quantities:

  `compare_arch()`      the cross-architecture reproduction. Diffs a run's
                        records against a second architecture's copy of the
                        same cases, ignoring only a declared volatile set, and
                        reports either "bit-identical" or the worst-differing
                        field **with both values**. Reported, never gated.

  `compare_baseline()`  the recorded-baseline comparison. Diffs a run's records
                        against a committed "before" set and **refuses** rather
                        than reports when the two sets are not comparable.

  `cite_comparison()`   the one that is not a diff at all: it refuses to quote a
                        *committed* comparison record into a document unless the
                        run identity stamped on the record is the run writing
                        the document.

Where this came from
--------------------
`examples/bench_amr_conservation/sweep.py` carried the best-developed version of
the first comparator and a `PROMOTE:` note saying so: it walks every numeric key
of every sample rather than the gate quantities, it reports a structural
mismatch as an infinite difference instead of raising (a stale second-arch
directory must not crash a gate run), and it refuses to say "bit-identical" over
a half-populated directory. `examples/bench_conduction_transient/sweep.py` had
an independent second copy of the same idea that could *fail* the sweep rather
than only report. This module is the single implementation, with `gate=` making
that difference a parameter instead of a fork.

Four defects the harvested copies carried, fixed here
-----------------------------------------------------
1. **A field added on the other side was invisible.** The walk iterated the
   keys of `a` only, so a key present in `b` and absent from `a` — a record
   written by a *newer* binary than the one being compared to — compared clean.
   Both directions are walked now (`added in` / `absent in`).
2. **A list index was dropped from the path.** Descending into a list reused the
   parent's path, so "the worst-differing field" named `…/samples` and not which
   sample. Paths now carry `[i]`.
3. **The worst numeric difference printed its path but not its values.** A
   relative difference with no numbers beside it cannot be judged last-bit or
   real. Both values are printed.
4. **The recorded-baseline comparison silently compared the intersection.** A
   case or field missing from one side narrowed the comparison instead of
   failing it, so dropping a case from a baseline made the comparison *pass*
   more easily. `compare_baseline()` refuses on any key-set disagreement.

Where it lives, and why not `examples/_harness/`
------------------------------------------------
`.github/scripts/`, beside `sweeplib.py`, for the reason `examples/ADDING-AN-EXAMPLE.md`
states: the root `Cargo.toml` declares workspace members with an `examples/*`
glob, and cargo's member globs *error* on a matched directory with no
`Cargo.toml`. An `examples/_harness/` directory breaks `cargo metadata` for the
whole workspace — measured, not assumed:

    error: failed to load manifest for workspace member `…/examples/_harness`
    referenced via `examples/*` by workspace at `…/Cargo.toml`
    cargo metadata rc=101

Using it from a sweep
---------------------
    import os, sys
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
    sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))
    import benchcompare

    cur = benchcompare.load_records("results")
    rep = benchcompare.compare_arch(cur, benchcompare.load_records("results_x86"))
    print(rep.report("results/", "results_x86/"))
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import subprocess

import sweeplib

# The only keys a cross-architecture comparison is allowed to ignore. Everything
# else in the record is compared, which is the point: a comparator that skips
# whatever happens to differ proves nothing. Keep this list short and declared,
# never computed from the data.
VOLATILE = ("host", "arch", "wall_seconds")

INF = float("inf")


# ───────────────────────────── refusals ─────────────────────────────

class ComparatorRefusal(Exception):
    """Base: the comparison was not performed, because performing it would
    have produced a number that does not mean what it appears to mean."""


class KeySetDisagreement(ComparatorRefusal):
    """The two record sets are not over the same keys. Comparing the
    intersection would silently narrow the comparison."""


class TargetMismatch(ComparatorRefusal):
    """The two records describe different targets, so their fields are not
    the same measurement and a difference between them is meaningless."""


class StaleRecord(ComparatorRefusal):
    """A committed comparison record cannot be cited: the run identity stamped
    on it is not the run writing the document the citation goes into."""


# ───────────────────────────── diffs ─────────────────────────────

class Diff:
    """One differing leaf: where, both values, and how badly.

    `rel` is a relative difference for two finite numbers and `inf` for every
    structural or type or non-numeric mismatch, so "worst" orders structural
    breakage above any numeric drift without a second code path.
    """

    __slots__ = ("path", "a", "b", "rel", "why")

    def __init__(self, path, a, b, rel, why):
        self.path, self.a, self.b, self.rel, self.why = path, a, b, rel, why

    @property
    def structural(self) -> bool:
        return self.rel == INF

    def __repr__(self):
        return f"Diff({self.path!r}, rel={self.rel!r}, {self.why})"

    def describe(self) -> str:
        """`path: a vs b` — the worst-differing field *with both values*, which
        is the whole reason to report a worst field rather than a bare number."""
        if self.structural:
            return f"{self.path} ({self.why})"
        return f"{self.path}: {_num(self.a)} vs {_num(self.b)}"


def _num(v):
    """Full precision, so a last-bit difference is visible in the report."""
    return repr(v) if isinstance(v, float) else repr(v)


def _kind(v):
    """The type class the walk compares on. `bool` is separated from `int`
    deliberately: in Python `isinstance(True, int)` is true and `True == 1`, so
    a number silently replaced by a boolean would otherwise compare equal."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, dict):
        return "object"
    if isinstance(v, (list, tuple)):
        return "array"
    return type(v).__name__


def rel_diff(a, b) -> float:
    """Relative difference normalised by the larger magnitude.

    Two exact zeros are identical, not `0/0`. A non-finite on either side is
    `inf` unless both are the *same* non-finite, because `nan != nan` would
    otherwise make a NaN-poisoned record compare clean against itself.
    """
    if a == b:
        return 0.0
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return INF
    den = max(abs(a), abs(b))
    return abs(a - b) / den if den > 0.0 else 0.0


def walk(a, b, path="", volatile=VOLATILE, _out=None, _count=None):
    """Diff two nested JSON values field by field. Returns `(diffs, n_leaves)`.

    Both sides' keys are walked, so a field *added* on either side is a diff
    and not a silence. Nothing is raised: a structurally broken record must show
    up as a difference a gate run can report, not as a traceback that loses the
    numbers already computed.

    Key iteration is sorted and list indices are explicit, so the worst field
    reported for a given pair of records is deterministic.
    """
    diffs = [] if _out is None else _out
    count = [0] if _count is None else _count

    def add(p, x, y, rel, why):
        diffs.append(Diff(p, x, y, rel, why))

    ka, kb = _kind(a), _kind(b)
    if ka != kb:
        count[0] += 1
        add(path, a, b, INF, f"{ka} vs {kb}")
        return diffs, count[0]

    if ka == "object":
        for k in sorted(set(a) | set(b)):
            if k in volatile:
                continue
            p = f"{path}/{k}" if path else k
            if k not in b:
                count[0] += 1
                add(p, a[k], None, INF, "absent on the second side")
            elif k not in a:
                count[0] += 1
                add(p, None, b[k], INF, "added on the second side")
            else:
                walk(a[k], b[k], p, volatile, diffs, count)
    elif ka == "array":
        if len(a) != len(b):
            count[0] += 1
            add(path, len(a), len(b), INF, f"{len(a)} vs {len(b)} elements")
        for i in range(min(len(a), len(b))):
            walk(a[i], b[i], f"{path}[{i}]", volatile, diffs, count)
    elif ka == "number":
        count[0] += 1
        r = rel_diff(a, b)
        if r > 0.0:
            add(path, a, b, r, "numeric")
    else:
        count[0] += 1
        if a != b:
            add(path, a, b, INF, f"{a!r} vs {b!r}")

    return diffs, count[0]


def worst_diff(diffs):
    """The worst difference, deterministically: largest `rel`, then first path.

    Ties are broken by path so the same pair of records always names the same
    field — a report that moves between runs cannot be diffed in review.
    """
    if not diffs:
        return None
    return min(diffs, key=lambda d: (-d.rel, d.path))


# ───────────────────────────── records ─────────────────────────────

def load_records(directory, suffix=".json"):
    """Load `<directory>/*.json` into `{stem: parsed}`. `{}` if absent.

    Absent and empty are deliberately the same thing to the caller: both mean
    "there is nothing to compare against", which is a skip, not a failure.
    """
    if not os.path.isdir(directory):
        return {}
    out = {}
    for name in sorted(os.listdir(directory)):
        if name.endswith(suffix):
            with open(os.path.join(directory, name)) as fh:
                out[name[: -len(suffix)]] = json.load(fh)
    return out


def target_of(record, target_keys):
    """The tuple of `target_keys` identifying what a record measured.

    A missing target key is a refusal, not a `None`: a record that does not say
    what it measured cannot be shown to measure the same thing as another one.
    """
    missing = [k for k in target_keys if k not in record]
    if missing:
        raise TargetMismatch(
            "record declares no target: missing key(s) "
            + ", ".join(repr(k) for k in missing)
            + f"; target keys are {', '.join(repr(k) for k in target_keys)}"
        )
    return tuple(record[k] for k in target_keys)


# ───────────────────── 1. cross-architecture ─────────────────────

class ArchReport:
    """The cross-architecture reproduction: reported, never gated by default.

    A last-bit difference from FMA contraction or a different libm is a
    legitimate platform difference, not a regression, and hard-gating it makes a
    new host a red build. `gate=True` is available because
    `bench_conduction_transient` deliberately *does* fail its sweep on one — the
    single difference between the two harvested copies, now a parameter.
    """

    def __init__(self, compared, missing, extra, leaves, diffs, archs, gate):
        self.compared = compared      # case names diffed, sorted
        self.missing = missing        # in the first set, absent from the second
        self.extra = extra            # in the second set, absent from the first
        self.leaves = leaves          # scalar leaves actually compared
        self.diffs = diffs
        self.archs = archs            # (first-side archs, second-side archs)
        self.gate = gate
        self.worst = worst_diff(diffs)

    @property
    def bit_identical(self) -> bool:
        """True only when every compared leaf agreed exactly. Says nothing
        about the cases that were absent — see `report()`, which scopes the
        claim so a half-populated directory cannot read as a clean run."""
        return self.worst is None

    @property
    def ok(self) -> bool:
        return self.bit_identical or not self.gate

    def report(self, label_a="out/", label_b="out_x86/") -> str:
        a_arch = "/".join(self.archs[0]) or "?"
        b_arch = "/".join(self.archs[1]) or "?"
        n = len(self.compared)
        head = (
            f"cross-architecture reproduction ({label_b}, "
            f"{'GATED' if self.gate else 'NOT gated'}): "
            f"{n}/{n + len(self.missing)} cases, {self.leaves} fields, "
            f"{b_arch} vs {a_arch}"
        )
        if not self.compared:
            return head + "\n  nothing was compared: no case is present on both sides"
        # "bit-identical" is claimed only over the cases actually compared.
        scope = "" if not self.missing else f" over the {n} present"
        if self.bit_identical:
            body = f"  bit-identical{scope} ({self.leaves} fields)"
        else:
            w = self.worst
            rel = "structural" if w.structural else f"{w.rel:.3e}"
            body = f"  worst difference {rel} at {w.describe()}"
            if len(self.diffs) > 1:
                body += f"   [{len(self.diffs)} differing fields]"
        tail = ""
        if self.missing:
            tail += f"\n  {len(self.missing)} case(s) absent on the second side: " \
                    + ", ".join(self.missing)
        if self.extra:
            tail += f"\n  {len(self.extra)} case(s) present only on the second side: " \
                    + ", ".join(self.extra)
        return head + "\n" + body + tail


def _archs(records):
    """The architectures a record set claims, for the report's header.

    Falls back to `host` because not every bench splits the two: FIELD's
    `bench_mesh_identities` records a single `"<host>/<arch>"` string. A set
    that declares neither reports `unrecorded`, which is honest — a
    cross-architecture claim whose header says `? vs ?` reads as a bug in the
    comparator rather than as a gap in the record.
    """
    out = set()
    for r in records.values():
        v = r.get("arch") or r.get("host")
        out.add(str(v) if v else "unrecorded")
    return tuple(sorted(out))


def compare_arch(a, b, volatile=VOLATILE, gate=False):
    """Diff two architectures' copies of the same cases, field by field.

    `a`, `b`: `{case_name: record}` (see `load_records`). Every scalar leaf of
    every record is compared except the declared `volatile` keys. A case absent
    on one side is reported as absent, not quietly dropped from the denominator.

    Returns an `ArchReport`. Raises nothing — this comparison exists to make a
    perturbation *visible*, and a traceback would hide the numbers beside it.
    """
    compared = sorted(set(a) & set(b))
    missing = sorted(set(a) - set(b))
    extra = sorted(set(b) - set(a))
    diffs, leaves = [], 0
    for k in compared:
        d, n = walk(a[k], b[k], k, volatile)
        diffs.extend(d)
        leaves += n
    return ArchReport(compared, missing, extra, leaves, diffs,
                      (_archs(a), _archs(b)), gate)


# ───────────────────── 2. recorded baseline ─────────────────────

class BaselineReport:
    """A run against a recorded "before" set, over a key set proven equal."""

    def __init__(self, cases, leaves, diffs, target, volatile, target_keys=()):
        self.cases = cases
        self.leaves = leaves
        self.diffs = diffs
        # The single target every pair agreed on, or `None` when the set spans
        # several -- which is normal: a benchmark's cases are different
        # measurements by design, and what was checked is that each *pair*
        # agreed. `target_keys` is then what to report instead.
        self.target = target
        self.target_keys = tuple(target_keys)
        self.volatile = volatile
        self.worst = worst_diff(diffs)

    def target_text(self):
        if self.target is not None:
            return "target (" + ", ".join(repr(v) for v in self.target) + ")"
        return (f"{len(self.cases)} case pairs, each agreeing on "
                + ", ".join(repr(k) for k in self.target_keys))

    @property
    def unchanged(self) -> bool:
        return self.worst is None

    def report(self, label_a="results/", label_b="out_prefix/") -> str:
        head = (f"recorded baseline ({label_b}): {len(self.cases)} cases, "
                f"{self.leaves} fields, {self.target_text()}")
        if self.unchanged:
            return head + f"\n  identical to the recorded baseline ({self.leaves} fields)"
        w = self.worst
        rel = "structural" if w.structural else f"{w.rel:.3e}"
        return (head + f"\n  worst difference {rel} at {w.describe()}"
                + (f"   [{len(self.diffs)} differing fields]" if len(self.diffs) > 1 else ""))

    def summary_line(self) -> str:
        """The one line a document may quote — see `cite_comparison`."""
        if self.unchanged:
            return (f"identical to the recorded baseline over {len(self.cases)} cases, "
                    f"{self.leaves} fields")
        w = self.worst
        rel = "structural" if w.structural else f"{w.rel:.3e}"
        return f"worst difference {rel} at {w.describe()} over {len(self.cases)} cases"

    def as_record(self, run_id, label_a="results/", label_b="out_prefix/"):
        """The committable form of this comparison, stamped with the run that
        performed it so `cite_comparison` can refuse it once it goes stale."""
        return {
            "run_id": run_id,
            "kind": "recorded-baseline",
            "current": label_a,
            "baseline": label_b,
            "target": list(self.target) if self.target is not None else None,
            "target_keys": list(self.target_keys),
            "cases": list(self.cases),
            "fields": self.leaves,
            "volatile": list(self.volatile),
            "unchanged": self.unchanged,
            "summary": self.summary_line(),
        }


def compare_baseline(current, baseline, target_keys=("target",),
                     volatile=VOLATILE, set_target=None, baseline_set_target=None):
    """Diff a run against a recorded baseline, or refuse.

    Unlike `compare_arch`, this one **raises**. It is a regression check against
    a committed "before", and every way of making it weaker is a way of making
    it pass:

    * **Key-set disagreement is a refusal, not a narrower comparison.** If the
      two sets are not over the same case names, or a record differs in which
      fields it carries, the comparison is refused. Comparing the intersection
      means deleting a case from the baseline makes the check easier, which is
      the opposite of what a baseline is for.
    * **Two different targets cannot be compared.** Every record must declare
      `target_keys`, and the whole of each side must agree on one target value.
      Diffing a 4-rank record against a 1-rank one produces a number, and that
      number means nothing.

    `target_keys` names the record fields that identify what was measured, e.g.
    `("case", "mode", "ranks", "decomp")`. They are compared **per case pair**
    -- the current record for a case against the baseline record for that same
    case -- because a benchmark's record set deliberately spans many cases, and
    what must not differ is what a *pair* measured. A case renamed or
    re-decomposed between the baseline and now still lines its file stems up,
    and that is precisely the pair whose difference means nothing.

    `set_target` / `baseline_set_target` are an optional second, coarser
    identity for the whole comparison -- a benchmark name, a mesh family -- and
    are refused when they disagree. Pass them when the two record *directories*
    could plausibly be about different things.

    Target keys are checked before the walk and excluded from it, since they are
    the comparison's premise rather than part of its result.
    """
    if not current or not baseline:
        raise KeySetDisagreement(
            "refusing to compare: "
            + ("the current record set is empty; " if not current else "")
            + ("the baseline record set is empty" if not baseline else "")
        )

    # 1. the case key set, before anything is diffed
    only_cur = sorted(set(current) - set(baseline))
    only_base = sorted(set(baseline) - set(current))
    if only_cur or only_base:
        raise KeySetDisagreement(
            "refusing to compare an intersection: case key sets disagree"
            + (f"; only in the current set: {', '.join(only_cur)}" if only_cur else "")
            + (f"; only in the baseline: {', '.join(only_base)}" if only_base else "")
        )
    cases = sorted(current)

    # 2. the coarse set-level identity, when the caller declared one
    if set_target is not None or baseline_set_target is not None:
        if set_target != baseline_set_target:
            raise TargetMismatch(
                "refusing to compare two different targets: current "
                f"{set_target!r} vs baseline {baseline_set_target!r}")

    # 3. every case pair must describe the same target, checked before any
    #    value of that pair is judged
    targets = []
    for k in cases:
        t_cur = target_of(current[k], target_keys)
        t_base = target_of(baseline[k], target_keys)
        if t_cur != t_base:
            raise TargetMismatch(
                f"refusing to compare records from two different targets: case "
                f"{k!r} is {t_cur} now and {t_base} in the baseline "
                f"(target keys {', '.join(repr(x) for x in target_keys)})")
        targets.append(t_cur)
    t_cur = targets[0] if len(set(targets)) == 1 else None

    # 4. the field key set of every record, before its values are judged
    skip = tuple(volatile) + tuple(target_keys)
    diffs, leaves = [], 0
    structural = []
    for k in cases:
        d, n = walk(current[k], baseline[k], k, skip)
        leaves += n
        diffs.extend(d)
        structural.extend(
            x for x in d
            if x.why in ("absent on the second side", "added on the second side")
            or x.why.endswith(" elements")
        )
    if structural:
        w = structural[0]
        raise KeySetDisagreement(
            "refusing to compare an intersection: field key sets disagree in "
            f"{len(structural)} place(s), first at {w.path} ({w.why})"
        )

    return BaselineReport(cases, leaves, diffs, t_cur, tuple(volatile),
                          target_keys)


# ───────────────────── 3. citing a committed comparison ─────────────────────

def _machine_seed():
    """The operating system's random machine identifier, or "" if there is none."""
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        try:
            with open(path) as fh:
                seed = fh.read().strip()
        except OSError:
            continue
        if seed:
            return seed
    try:
        out = subprocess.run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"],
                             capture_output=True, text=True).stdout
    except OSError:
        return ""
    m = re.search(r'"IOPlatformUUID" = "([^"]+)"', out)
    return m.group(1) if m else ""


def run_host():
    """The host part of a run id: neutral, but different on different machines.

    `sweeplib.host_label()` alone is the same on every machine of one platform,
    and then a comparison made on one of them could be cited by a run on
    another at the same commit. So an unlabelled machine, or one whose label is
    only the platform name, which is what `mac-run` gives a machine it has no
    label for, also gets six hex
    digits of a hash of its random machine identifier. They tell machines apart
    and say nothing about which machine it is.
    """
    label = sweeplib.host_label()
    if label != sweeplib.platform_label():
        return label
    seed = _machine_seed()
    if not seed:
        return label
    tag = hashlib.sha256(f"field-run-id:{seed}".encode()).hexdigest()[:6]
    return f"{label}-{tag}"


def current_run_id(cwd=None):
    """An identity for *this* run: `run_host()`, arch and the commit it is running from.

    `FIELD_RUN_ID` overrides it, which is what makes a sweep's citation check
    reproducible in a test and in CI.
    """
    env = os.environ.get("FIELD_RUN_ID")
    if env:
        return env
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=cwd,
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "nogit"
    return f"{run_host()}/{platform.machine()}/{commit}"


def cite_comparison(comparison, run_id, what="comparison"):
    """Return the one line a document may quote from a *committed* comparison,
    or refuse because that line would be stale.

    This is the check the rest of the module cannot do for you. A comparison
    record and the document that quotes it are two files committed side by side,
    and nothing in either one makes them agree: re-running the sweep rewrites
    the record and leaves the document's quoted numbers behind, and editing the
    document leaves the record behind. Either way the repository then contains a
    sentence whose evidence is a different run from the one that wrote it.

    So the record is stamped with the run that produced it (`as_record`), and
    quoting it requires passing the identity of the run writing the document.
    A mismatch, or a record with no stamp at all, is a refusal.

    `comparison` may be the record dict or a path to its JSON.
    """
    if isinstance(comparison, str):
        path = comparison
        if not os.path.exists(path):
            raise StaleRecord(
                f"refusing to cite a {what}: {path} does not exist, so the "
                "document would quote numbers with no record behind them")
        with open(path) as fh:
            comparison = json.load(fh)
    stamped = (comparison or {}).get("run_id")
    if not stamped:
        raise StaleRecord(
            f"refusing to cite a {what} that carries no run identity: there is "
            "no way to tell whether it was produced by the run writing this "
            "document or by an older one")
    if stamped != run_id:
        raise StaleRecord(
            f"refusing to cite a stale {what}: it was produced by run "
            f"{stamped!r}, and the run writing this document is {run_id!r}. "
            "Re-run the sweep so the record and the document come from one run.")
    return comparison.get("summary", "")


def numify(value):
    """Recursively turn numeric-looking strings into `int`/`float`.

    FIELD's sweeps parse their binaries' `k=v k=v` result lines, so every field
    arrives as a *string*. A comparator that can only test strings for equality
    cannot tell a last-bit difference from a real one: it reports "0.1250000001
    vs 0.1250000002" as a structural mismatch of equal weight to a dropped
    field, and it can never say "bit-identical to within 2.2e-16". Applied to
    both sides of a comparison, this makes the numeric path available to records
    that came from stdout rather than from `serde_json`.

    Non-numeric strings are left alone, so `decomp="1,2,1"`, `periodic="all"`
    and `status="PASS"` keep comparing as strings. `True`/`False` are left as
    booleans rather than collapsed to 1/0 — see `_kind`.
    """
    if isinstance(value, dict):
        return {k: numify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [numify(v) for v in value]
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
        try:
            return float(value)
        except ValueError:
            return value
    return value


# ───────────────── 4. the glue every sweep would otherwise copy ─────────────────
#
# The comparators above are the product; this section is what stops the *calling*
# code from becoming the fifth copy of the same twenty lines. A sweep that wants
# both comparators needs `write_records` + `compare_and_report` and nothing else.

def write_records(directory, records, indent=1):
    """Persist `{stem: record}` as `<directory>/<stem>.json`.

    `sort_keys` and a trailing newline on purpose: these files are committed and
    diffed in review, so a re-run that changed no number must produce no diff.
    """
    os.makedirs(directory, exist_ok=True)
    for stem, rec in sorted(records.items()):
        with open(os.path.join(directory, f"{stem}.json"), "w") as fh:
            json.dump(rec, fh, indent=indent, sort_keys=True)
            fh.write("\n")


def committed_records(directory, repo_root=None, rev="HEAD", suffix=".json"):
    """Load the **committed** copy of `<directory>/*.json` at `rev`.

    This is the recorded baseline that needs no second committed directory. A
    benchmark whose sweep rewrites its own record directory already has a
    recorded "before" in git, and the useful regression check is the fresh run
    against it. Without this, adopting the baseline comparator means committing
    a duplicate copy of every record, which then goes stale on its own.

    `{}` when the path is not in `rev` at all (a benchmark whose records are
    new on this branch) — that is a skip, not a failure.
    """
    repo_root = repo_root or REPO_ROOT
    rel = os.path.relpath(os.path.abspath(directory), repo_root)
    try:
        listing = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", rev, "--", rel],
            cwd=repo_root, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {}
    out = {}
    for path in listing.split():
        if not path.endswith(suffix):
            continue
        blob = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=repo_root,
                              capture_output=True, text=True, check=True).stdout
        out[os.path.basename(path)[: -len(suffix)]] = json.loads(blob)
    return out


def compare_and_report(records, record_dir, target_keys, repo_root=None,
                       arch_dir=None, rev="HEAD", gate=False, run_id=None,
                       crosscheck=None, set_target=None, out=print,
                       write=True, transform=None):
    """Write a run's records, run both comparators, print both reports.

    Returns a list of failure strings — empty unless a comparison *refused*, or
    unless `gate=True` and the cross-architecture reproduction moved. A refusal
    is always a failure: it means a check the sweep claims to perform was not
    performed, which must never be quieter than a check that ran and passed.

    `crosscheck`, when given, is a path the stamped baseline comparison record
    is written to and then immediately cited back through `cite_comparison`, so
    the sweep proves on every run that the record beside its document belongs to
    the run that wrote it.

    `write=False` for a sweep that already persists its own records in its own
    committed schema — it must keep writing them itself, byte for byte, or
    adopting this module would rewrite every committed record.

    `transform` is applied to both sides before comparing and to neither side
    before writing; pass `numify` for records parsed out of a `k=v` stdout line.
    """
    repo_root = repo_root or REPO_ROOT
    run_id = run_id or current_run_id(repo_root)
    failures = []
    name = os.path.relpath(record_dir, repo_root)

    if write:
        write_records(record_dir, records)
        out(f"\nwrote {len(records)} record(s) to {name}/")
    else:
        out(f"\ncomparing {len(records)} record(s) in {name}/")

    xf = transform or (lambda v: v)
    cur = xf(records)

    # ── recorded baseline: this run against the committed copy of itself ──
    base = xf(committed_records(record_dir, repo_root, rev))
    if not base:
        out(f"recorded baseline: {name}/ is not committed at {rev} yet, "
            "so there is no recorded 'before' to compare against")
    else:
        try:
            rep = compare_baseline(cur, base, target_keys=target_keys,
                                   set_target=set_target,
                                   baseline_set_target=set_target)
        except ComparatorRefusal as e:
            failures.append(f"recorded baseline REFUSED: {e}")
            out(f"REFUSED recorded baseline ({name}/ at {rev}): {e}")
        else:
            out(rep.report(f"{name}/ (this run)", f"{name}/ at {rev}"))
            if crosscheck:
                rec = rep.as_record(run_id, f"{name}/ (this run)",
                                    f"{name}/ at {rev}")
                os.makedirs(os.path.dirname(crosscheck) or ".", exist_ok=True)
                with open(crosscheck, "w") as fh:
                    json.dump(rec, fh, indent=1, sort_keys=True)
                    fh.write("\n")
                try:
                    line = cite_comparison(crosscheck, run_id,
                                           "recorded-baseline comparison")
                except StaleRecord as e:
                    failures.append(f"citation REFUSED: {e}")
                    out(f"REFUSED citation: {e}")
                else:
                    out(f"  citable as of run {run_id}: {line}")

    # ── cross-architecture reproduction ──
    if arch_dir is None:
        pass
    elif not os.path.isdir(arch_dir):
        out(f"no {os.path.relpath(arch_dir, repo_root)}/ present: the "
            "cross-architecture comparison is skipped")
    else:
        rep = compare_arch(cur, xf(load_records(arch_dir)), gate=gate)
        out(rep.report(f"{name}/", f"{os.path.relpath(arch_dir, repo_root)}/"))
        if not rep.ok:
            failures.append(
                "cross-architecture reproduction moved: "
                + (rep.worst.describe() if rep.worst else "?"))
    return failures
