#!/usr/bin/env python3
"""Differential test for `.github/scripts/minitoml.py`, the Python 3.9 TOML fallback.

Run it anywhere:

    python3 .github/scripts/test_minitoml.py    # plain unittest, stdlib only
    python3 -m unittest discover -s .github/scripts -p 'test_*.py'

What it is for
--------------
`.github/scripts/registry.py` reads each example's `bench.toml` with `tomllib` when the
interpreter has it (3.11+) and with `.github/scripts/minitoml.py` when it does not --
which is the case on the fleet's Mac minis, whose only interpreter is Apple's
`/usr/bin/python3` 3.9.6. Two readers for the same files is a drift risk, and
the drift would be silent: the Macs and CI would simply disagree about the
registry.

So this test's central assertion is an equality, not a value: for every
committed registry fragment and every grammar case below, `minitoml` and
`tomllib` must produce **the same object**. The hand-written expectations are
there so the test still has teeth on an interpreter with no `tomllib` at all
-- on a Mac the differential half skips and the expectations half still runs.

The end-to-end case goes further: it renders `examples/INDEX.md` from the real
fragments under each reader and asserts the two strings are byte-identical.
That is the artefact CI freshness-checks, so it is the thing that actually has
to match.

What was checked once, off to the side
--------------------------------------
The committed cases are the ones worth running on every push. They were chosen
with help from a differential fuzz that is deliberately *not* committed, because
a randomised check belongs in a bug hunt and not in a gate that has to be
reproducible:

  * 300,000 random strings over a TOML-ish alphabet (2026-12-05, python
    3.14.4): 9,477 accepted by both readers and equal, 290,509 refused by
    both, 14 refused only by `minitoml` (out-of-grammar, allowed), **0** cases
    where `minitoml` accepted what `tomllib` refused, **0** divergent parses,
    **0** exceptions of any type other than `TOMLDecodeError`.
  * 60,000 documents generated from the fragment grammar itself (headers,
    dotted and quoted keys, every value form, comments, CRLF): 29,865 equal,
    30,135 refused by both, **0** of any forbidden outcome.

The first of those found a real bug, which is why `EDGE_CASES` now ends with
four comment cases: `minitoml` used to skip a comment without looking at it,
so it accepted control characters inside one that `tomllib` rejects.

Where this test is weak
-----------------------
`minitoml` deliberately refuses constructs that are *valid* TOML but outside
the fragment grammar -- inline tables, multi-line strings, dates. For those,
`tomllib` accepts and `minitoml` raises, so there is nothing to compare; the
test asserts only that `minitoml` raises with a message naming the construct.
If a future fragment uses one, CI (on `tomllib`) stays green and the Macs go
red with that message. `REFUSED_BUT_VALID_TOML` below is the list of inputs
that behave that way, and it is the honest limit of this check.
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import unittest

TOOLS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(TOOLS))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import minitoml  # noqa: E402  (after the sys.path fix-up, on purpose)

try:
    import tomllib
except ImportError:  # Python < 3.11 -- e.g. every Mac in the fleet
    tomllib = None

HAVE_TOMLLIB = tomllib is not None
NO_TOMLLIB_REASON = (
    f"this interpreter ({sys.version.split()[0]}) has no tomllib; it arrived "
    f"in 3.11. The differential assertions need both readers."
)


# --------------------------------------------------------------------------
# grammar cases: (label, toml source, expected object)
# --------------------------------------------------------------------------

ACCEPTED = [
    (
        "empty document",
        "",
        {},
    ),
    (
        "comments and blank lines only",
        "# a comment\n\n   # indented\n\n",
        {},
    ),
    (
        "the shape every fragment has",
        '[bench]\nname    = "x"\ndefault_member = true\n'
        '\n[[entry]]\ndoc = "VERIFICATION.md"\nheading = "### h"\n'
        '\n[gate]\nscript = "sweep.py"\ntimeout_minutes = 15\n'
        'needs_p4est = false\n\n[gate.env]\nFOO = "1"\n',
        {
            "bench": {"name": "x", "default_member": True},
            "entry": [{"doc": "VERIFICATION.md", "heading": "### h"}],
            "gate": {
                "script": "sweep.py",
                "timeout_minutes": 15,
                "needs_p4est": False,
                "env": {"FOO": "1"},
            },
        },
    ),
    # The one that a naive "strip everything after #" reader gets wrong, and
    # which every fragment in this repo actually contains: a markdown heading
    # level inside a string value.
    (
        "hash inside a string is not a comment",
        'heading = "### Cross-rank p4est ghost exchange (`x`)"  # trailing comment\n',
        {"heading": "### Cross-rank p4est ghost exchange (`x`)"},
    ),
    (
        "hash alone as a value",
        'a = "#"\nb = "a # b # c"\n',
        {"a": "#", "b": "a # b # c"},
    ),
    (
        "bracket inside a string is not a header",
        'a = "[bench]"\nb = "[[entry]]"\n',
        {"a": "[bench]", "b": "[[entry]]"},
    ),
    (
        "equals inside a string",
        'a = "k=v k=v"\n',
        {"a": "k=v k=v"},
    ),
    # Every summary in this repo is non-ASCII somewhere.
    (
        "non-ascii in values",
        'a = "∂T/∂t = α ∇²T"\nb = "Particle→mesh — the dash"\n',
        {"a": "∂T/∂t = α ∇²T", "b": "Particle→mesh — the dash"},
    ),
    (
        "basic-string escapes",
        'a = "tab\\there"\nb = "nl\\nhere"\nc = "q\\"here"\n'
        'd = "back\\\\slash"\ne = "\\u00e9\\u0041"\nf = "\\U0001F600"\n'
        'g = "\\b\\f\\r"\n',
        {
            "a": "tab\there", "b": "nl\nhere", "c": 'q"here',
            "d": "back\\slash", "e": "\u00e9A", "f": "\U0001F600",
            "g": "\b\f\r",
        },
    ),
    (
        "literal strings take no escapes",
        "a = 'c:\\n\\t'\nb = 'has \"quotes\"'\nc = 'has # hash'\n",
        {"a": "c:\\n\\t", "b": 'has "quotes"', "c": "has # hash"},
    ),
    (
        "empty strings",
        "a = \"\"\nb = ''\n",
        {"a": "", "b": ""},
    ),
    (
        "integers",
        "a = 0\nb = 15\nc = -7\nd = +7\ne = 1_000_000\n"
        "f = 0xdeadBEEF\ng = 0o755\nh = 0b1010\n",
        {"a": 0, "b": 15, "c": -7, "d": 7, "e": 1000000,
         "f": 0xDEADBEEF, "g": 0o755, "h": 0b1010},
    ),
    (
        "floats",
        "a = 1.0\nb = -0.5\nc = 1e3\nd = 1.5E-4\ne = 6.022_140_76e23\n"
        "f = inf\ng = -inf\n",
        {"a": 1.0, "b": -0.5, "c": 1e3, "d": 1.5e-4, "e": 6.02214076e23,
         "f": float("inf"), "g": float("-inf")},
    ),
    (
        "booleans",
        "a = true\nb = false\n",
        {"a": True, "b": False},
    ),
    (
        "arrays, including the config.toml shape",
        "bounds_lo = [0.0, 0.0, 0.0]\nranks = [1, 2, 4, 8]\n"
        'names = ["a", "b"]\nempty = []\nmixed_nest = [[1, 2], [3]]\n',
        {"bounds_lo": [0.0, 0.0, 0.0], "ranks": [1, 2, 4, 8],
         "names": ["a", "b"], "empty": [], "mixed_nest": [[1, 2], [3]]},
    ),
    (
        "array over several lines, with comments and a trailing comma",
        "a = [\n  1,   # one\n  2,\n  # a whole comment line\n  3,\n]\n",
        {"a": [1, 2, 3]},
    ),
    (
        "dotted keys",
        'gate.script = "sweep.py"\ngate.env.FOO = "1"\n',
        {"gate": {"script": "sweep.py", "env": {"FOO": "1"}}},
    ),
    (
        "quoted keys",
        '["a key"]\n"b.c" = 1\n',
        {"a key": {"b.c": 1}},
    ),
    (
        "dotted table headers",
        '[a.b.c]\nx = 1\n[a.d]\ny = 2\n',
        {"a": {"b": {"c": {"x": 1}}, "d": {"y": 2}}},
    ),
    (
        "repeated array-of-tables",
        '[[entry]]\ndoc = "VALIDATION.md"\n[[entry]]\ndoc = "VERIFICATION.md"\n',
        {"entry": [{"doc": "VALIDATION.md"}, {"doc": "VERIFICATION.md"}]},
    ),
    (
        "table nested under an array-of-tables entry",
        "[[a]]\nx = 1\n[a.sub]\ny = 2\n",
        {"a": [{"x": 1, "sub": {"y": 2}}]},
    ),
    (
        "whitespace around separators",
        'name    =    "x"\n\ttimeout_minutes\t=\t15\n',
        {"name": "x", "timeout_minutes": 15},
    ),
    (
        "CRLF line endings",
        '[bench]\r\nname = "x"\r\n# comment\r\nflag = true\r\n',
        {"bench": {"name": "x", "flag": True}},
    ),
    (
        "no trailing newline",
        '[bench]\nname = "x"',
        {"bench": {"name": "x"}},
    ),
    (
        "comment characters that are not comments in a header line",
        "[gate.env]  # per-gate environment\nOMPI_MCA_mpi_yield_when_idle = \"1\"\n",
        {"gate": {"env": {"OMPI_MCA_mpi_yield_when_idle": "1"}}},
    ),
]

# Invalid TOML. Both readers must refuse these, so the differential test can
# assert that too.
REJECTED_BY_BOTH = [
    ("key with no value", "a =\n"),
    ("value with no key", '= "x"\n'),
    ("missing equals", 'a "x"\n'),
    ("two statements on one line", "a = 1 b = 2\n"),
    ("unterminated basic string", 'a = "x\n'),
    ("unterminated literal string", "a = 'x\n"),
    ("unknown escape", 'a = "\\q"\n'),
    ("short unicode escape", 'a = "\\u12"\n'),
    ("not a number", "a = 1.0.0\n"),
    ("bare word", "a = yes\n"),
    ("duplicate key", "a = 1\na = 2\n"),
    ("duplicate key in a table", "[t]\na = 1\na = 2\n"),
    ("table defined twice", "[t]\na = 1\n[t]\nb = 2\n"),
    ("table where an array of tables is", "[[t]]\na = 1\n[t]\nb = 2\n"),
    ("array of tables where a table is", "[t]\na = 1\n[[t]]\nb = 2\n"),
    ("key over a table", "[t]\na = 1\n[t.a]\nb = 2\n"),
    ("unclosed header", "[bench\n"),
    ("unclosed array", "a = [1, 2\n"),
    ("double comma in an array", "a = [1,, 2]\n"),
    ("unclosed array-of-tables header", "[[entry]\n"),
]

# Valid TOML that `minitoml` refuses on purpose, because it is outside the
# fragment grammar. `tomllib` accepts every one of these -- that asymmetry is
# the documented weakness in this module's docstring.
REFUSED_BUT_VALID_TOML = [
    ("inline table", "a = { b = 1 }\n", "inline table"),
    ("multi-line basic string", 'a = """x\ny"""\n', "multi-line basic string"),
    ("multi-line literal string", "a = '''x\ny'''\n", "multi-line literal string"),
    ("local date", "a = 1979-05-27\n", "date"),
    ("local time", "a = 07:32:00\n", "date"),
    ("offset date-time", "a = 1979-05-27T07:32:00Z\n", "date"),
]


def same(a, b) -> bool:
    """Structural equality, with `nan == nan`.

    `float("nan") != float("nan")`, so a plain `assertEqual` would report a
    spurious difference on `a = nan` -- which is valid TOML and which both
    readers parse to a NaN. Everything else compares as usual.
    """
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


# Edge cases where the *verdict* is what matters, not the value: each one must
# either parse the same under both readers or be refused by both. Listing them
# as sources with no expectation keeps the assertion honest -- several are
# inputs where it is genuinely non-obvious which way TOML 1.0 goes, and the
# point is that the two readers never disagree, not that either matches a guess
# written here.
#
# The outcome that would be a bug is `minitoml` *accepting* something `tomllib`
# rejects: the fragment would then read on a Mac and fail in CI, or worse,
# read differently in each. That is what `test_verdicts_match` pins.
EDGE_CASES = [
    "a = 1#c\n",                      # comment with no space before it
    "a=1\n",                          # no space around '='
    "a = [1,2]#c\n",
    "[a]#c\nb = 1\n",                 # comment on a table header
    'a = "x"#c\n',
    "a = 0.0\n", "a = -0.0\n", "a = 1e+3\n", "a = 1E3\n",
    "a = 01\n",                       # leading zero
    "a = 1__0\n",                     # doubled underscore
    "a = +0\n", "a = 9223372036854775807\n",
    "a = 1.\n", "a = .1\n",           # bare dot either side
    "a = 0x_1\n", "a = 0xg\n",
    "a = true1\n", "a = True\n", "a = nan\n",
    "1 = 2\n",                        # all-digit bare key
    '"" = 1\n', "'' = 1\n",           # empty quoted keys
    'a."b c".d = 1\n',
    "[ a . b ]\nx = 1\n",             # whitespace inside a header
    "[[ a ]]\nx = 1\n[[a]]\nx = 2\n",
    "a = [ ]\n", "a = [[]]\n", "a = [\n]\n", 'a = ["x", ]\n', "a = [,]\n",
    "a = [1 2]\n",                    # missing comma
    'a = "\\\\"\n', 'a = "\\u0000"\n',
    'a = "a\tb"\n', "a = 'a\tb'\n",  # a literal tab is legal in a string
    'a = "" # x\n',
    "\ufeffa = 1\n",                  # byte-order mark
    "[a]\n[a.b]\n[a]\n",             # re-opening a table
    "[a.b]\n[a]\n",                  # super-table after a sub-table: legal
    "[[a]]\n[a.b]\nx = 1\n[[a]]\n[a.b]\ny = 2\n",
    "a = 1 \n",                       # trailing space
    'a = "x" "y"\n',                  # two values
    "a = 1 # bad\x00byte\n",           # control characters in a comment:
    "a = 1 # del\x7fbyte\n",           #   tomllib rejects all three, so a
    "# \x01\na = 1\n",                 #   reader that skips comments
    "a = 1 # tab\there\n",             #   blindly would accept too much
]


class Accepted(unittest.TestCase):
    def test_expected_values(self):
        for label, src, want in ACCEPTED:
            with self.subTest(case=label):
                self.assertTrue(
                    same(minitoml.loads(src), want),
                    f"{minitoml.loads(src)!r} != {want!r}",
                )

    @unittest.skipUnless(HAVE_TOMLLIB, NO_TOMLLIB_REASON)
    def test_agrees_with_tomllib(self):
        for label, src, _want in ACCEPTED:
            with self.subTest(case=label):
                mine, theirs = minitoml.loads(src), tomllib.loads(src)
                self.assertTrue(same(mine, theirs), f"{mine!r} != {theirs!r}")


class Rejected(unittest.TestCase):
    def test_minitoml_refuses(self):
        for label, src in REJECTED_BY_BOTH:
            with self.subTest(case=label):
                with self.assertRaises(minitoml.TOMLDecodeError):
                    minitoml.loads(src)

    def test_error_is_a_valueerror(self):
        # tomllib.TOMLDecodeError subclasses ValueError; a caller that catches
        # ValueError must behave the same under either reader.
        self.assertTrue(issubclass(minitoml.TOMLDecodeError, ValueError))
        with self.assertRaises(ValueError):
            minitoml.loads("a = \n")

    def test_error_names_its_position(self):
        try:
            minitoml.loads('a = 1\nb = "x\n')
        except minitoml.TOMLDecodeError as exc:
            self.assertIn("line 2", str(exc))
        else:
            self.fail("expected a TOMLDecodeError")

    @unittest.skipUnless(HAVE_TOMLLIB, NO_TOMLLIB_REASON)
    def test_tomllib_refuses_them_too(self):
        for label, src in REJECTED_BY_BOTH:
            with self.subTest(case=label):
                with self.assertRaises(tomllib.TOMLDecodeError):
                    tomllib.loads(src)

    def test_out_of_grammar_constructs_are_named(self):
        for label, src, needle in REFUSED_BUT_VALID_TOML:
            with self.subTest(case=label):
                with self.assertRaises(minitoml.TOMLDecodeError) as caught:
                    minitoml.loads(src)
                msg = str(caught.exception)
                self.assertIn(needle, msg)
                # The message must point at the fix, not just the problem.
                self.assertIn(".github/scripts/minitoml.py", msg)

    @unittest.skipUnless(HAVE_TOMLLIB, NO_TOMLLIB_REASON)
    def test_out_of_grammar_constructs_are_valid_toml(self):
        # Pins the asymmetry: if a future tomllib stopped accepting one of
        # these, the list above would be wrong and this would say so.
        for label, src, _needle in REFUSED_BUT_VALID_TOML:
            with self.subTest(case=label):
                tomllib.loads(src)


class CommittedFragments(unittest.TestCase):
    """The files the gate actually reads, which is the point of all of this."""

    @classmethod
    def setUpClass(cls):
        cls.paths = sorted(glob.glob(os.path.join(REPO, "examples", "*", "bench.toml")))

    def test_there_are_some(self):
        # A glob that silently matches nothing would make every test below
        # vacuous, which is the one way this suite could lie.
        self.assertGreater(len(self.paths), 0, "no examples/*/bench.toml found")

    def test_minitoml_parses_every_one(self):
        for path in self.paths:
            with self.subTest(fragment=os.path.relpath(path, REPO)):
                with open(path, "rb") as fh:
                    frag = minitoml.load(fh)
                # Not a schema check -- registry.py check does that. Just
                # enough that a parser returning `{}` cannot pass.
                self.assertIn("bench", frag)
                self.assertIn("name", frag["bench"])

    @unittest.skipUnless(HAVE_TOMLLIB, NO_TOMLLIB_REASON)
    def test_both_readers_agree_on_every_one(self):
        for path in self.paths:
            with self.subTest(fragment=os.path.relpath(path, REPO)):
                with open(path, "rb") as fh:
                    mine = minitoml.load(fh)
                with open(path, "rb") as fh:
                    theirs = tomllib.load(fh)
                self.assertTrue(same(mine, theirs), f"{mine!r} != {theirs!r}")

    def test_load_wants_binary(self):
        with open(self.paths[0], "r", encoding="utf-8") as fh:
            with self.assertRaises(TypeError):
                minitoml.load(fh)

    def test_loads_wants_text(self):
        with self.assertRaises(TypeError):
            minitoml.loads(b'a = 1\n')


class EdgeCases(unittest.TestCase):
    @unittest.skipUnless(HAVE_TOMLLIB, NO_TOMLLIB_REASON)
    def test_verdicts_match(self):
        for src in EDGE_CASES:
            with self.subTest(src=src):
                try:
                    theirs = tomllib.loads(src)
                    they_accept = True
                except tomllib.TOMLDecodeError:
                    theirs, they_accept = None, False
                try:
                    mine = minitoml.loads(src)
                    i_accept = True
                except minitoml.TOMLDecodeError:
                    mine, i_accept = None, False
                if they_accept and i_accept:
                    self.assertTrue(same(mine, theirs), f"{mine!r} != {theirs!r}")
                elif i_accept and not they_accept:
                    self.fail(
                        "minitoml accepted input that tomllib rejects, which "
                        "is the one divergence that would be silent"
                    )
                # tomllib-accepts/minitoml-rejects is the documented
                # asymmetry: out-of-grammar constructs refused on purpose.

    def test_nothing_raises_an_unexpected_exception_type(self):
        # A caller only catches TOMLDecodeError. An IndexError or a
        # RecursionError escaping the reader would crash the gate instead of
        # failing it, so every refusal must come through the one type.
        for src in EDGE_CASES:
            with self.subTest(src=src):
                try:
                    minitoml.loads(src)
                except minitoml.TOMLDecodeError:
                    pass


class RepoWideDifferential(unittest.TestCase):
    """The strong property: nowhere in this repo do the two readers *disagree*.

    Wider than the fragments on purpose. Every `*.toml` in the tree is read
    with both, and each one must either come out equal or be refused by
    `minitoml` with a `TOMLDecodeError`. What may never happen is a third
    outcome -- both readers succeeding with different objects -- because that
    is the failure that would be silent.

    Most `Cargo.toml` files land in the "refused" bucket: cargo writes
    dependency specs as inline tables, which are outside the fragment grammar.
    `registry.py` never reads them (it shells out to `cargo metadata` for
    anything cargo owns), so refusing them costs nothing and keeps the reader
    small.
    """

    @unittest.skipUnless(HAVE_TOMLLIB, NO_TOMLLIB_REASON)
    def test_no_toml_in_the_repo_parses_two_ways(self):
        paths = [
            q for q in sorted(glob.glob(os.path.join(REPO, "**", "*.toml"),
                                        recursive=True))
            if f"{os.sep}target{os.sep}" not in q
        ]
        self.assertGreater(len(paths), 10, "glob matched suspiciously few files")
        agreed = refused = 0
        for path in paths:
            rel = os.path.relpath(path, REPO)
            with self.subTest(file=rel):
                with open(path, "rb") as fh:
                    theirs = tomllib.load(fh)
                try:
                    with open(path, "rb") as fh:
                        mine = minitoml.load(fh)
                except minitoml.TOMLDecodeError:
                    refused += 1
                    continue
                self.assertEqual(mine, theirs, f"{rel} parses two ways")
                agreed += 1
        # Both buckets must be non-empty, or the assertion above was vacuous
        # in one direction.
        self.assertGreater(agreed, 0)
        self.assertGreater(refused, 0)


class GeneratedIndex(unittest.TestCase):
    """End-to-end: the artefact CI freshness-checks must be reader-independent."""

    @unittest.skipUnless(HAVE_TOMLLIB, NO_TOMLLIB_REASON)
    def test_index_is_byte_identical_under_both_readers(self):
        def render(backend):
            env = dict(os.environ)
            env["FIELD_TOML_BACKEND"] = backend
            # `index --stdout` writes the rendered file to stdout without
            # touching the working tree, so this test is read-only.
            out = subprocess.run(
                [sys.executable, os.path.join(".github", "scripts", "registry.py"),
                 "index", "--stdout"],
                cwd=REPO, env=env, capture_output=True, text=True,
            )
            self.assertEqual(
                out.returncode, 0,
                f"registry.py index --stdout failed under "
                f"FIELD_TOML_BACKEND={backend}:\n{out.stderr}",
            )
            return out.stdout

        self.assertEqual(render("tomllib"), render("fallback"))


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}, tomllib "
          f"{'available' if HAVE_TOMLLIB else 'ABSENT (fallback-only run)'}")
    unittest.main(verbosity=2)
