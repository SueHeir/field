#!/usr/bin/env python3
"""A strict, small TOML reader for FIELD's registry fragments, for Python 3.9.

Why this exists
---------------
`.github/scripts/registry.py` is the gate that keeps `examples/INDEX.md` fresh and the
root `Cargo.toml` globs honest. It read its `bench.toml` fragments with
`tomllib`, which is **Python 3.11+**. The fleet's two Mac minis have exactly
one interpreter -- `/usr/bin/python3`, Apple's 3.9.6, with no Homebrew python
-- so on a Mac the gate died at import:

    $ mac-run -- python3 .github/scripts/registry.py check
    ModuleNotFoundError: No module named 'tomllib'

It never ran there once. This module is the fallback that makes it run, and
`registry.py` prefers `tomllib` whenever the interpreter has it.

Why not vendor `tomli`
----------------------
`tomli` is the obvious answer, and it would work: it is MIT, pure Python,
`Requires-Python >=3.8`, and CPython's `tomllib` was derived from it, so a
vendored copy and `tomllib` would agree essentially by construction. It was
not chosen for two reasons, both about what the repo then owns:

  * It is **938 lines of third-party parser** (tomli 2.5.0: `_parser.py` 801,
    `_re.py` 119, plus `__init__`/`_types`) implementing all of TOML 1.0 --
    multi-line strings, inline tables, offset date-times, the lot. The
    registry fragments use tables, arrays of tables, strings, integers and
    booleans. Vendoring buys conformance for a grammar nothing here writes,
    and the repo has no vendoring convention, no `third_party/`, and no
    process for noticing that the copy has gone stale against upstream.
  * The thing that actually protects the gate is not the parser's pedigree,
    it is `.github/scripts/test_minitoml.py`: it parses every committed fragment with
    *both* readers and asserts they agree, on every CI run. That test is what
    a vendored copy would also have needed, and with it in place the reader
    can be small enough to read in one sitting.

So: own code, kept deliberately small, differentially tested against the
standard library. If the fragment grammar ever genuinely needs the rest of
TOML, vendoring `tomli` is the right move and this docstring is the note
saying so.

The allowlist, and why it is strict
-----------------------------------
The failure mode to design against is not "the fallback rejects something" --
that is a loud, legible error on one machine. It is "the fallback *accepts*
something and parses it differently from `tomllib`", because then the Macs and
CI disagree about the registry silently.

This reader therefore has no permissive paths. It accepts exactly:

  * comments (`#` to end of line) and blank lines, CRLF or LF;
  * `[table]` and `[[array.of.tables]]` headers, dotted, with bare or quoted
    key parts;
  * `key = value`, with dotted keys;
  * basic strings `"..."` with TOML's escape set, and literal strings `'...'`;
  * integers (decimal with `_` separators, and `0x`/`0o`/`0b`);
  * floats (decimal, exponent, `inf`/`nan`, signed);
  * booleans `true`/`false`;
  * arrays `[...]` of any of the above, nested, multi-line, trailing comma
    allowed.

Everything else -- inline tables `{}`, multi-line strings (triple-quoted,
in either quote), dates
and times -- raises `TOMLDecodeError` naming the construct and pointing at
this docstring. A future fragment that reaches for one of those fails on the
Macs with a message that says what to do, instead of parsing into something
subtly different from what CI saw.

Duplicate keys, re-opened tables and `[a]` after `[[a]]` are errors too, as
they are in `tomllib`.

Interface
---------
Mirrors the two functions `registry.py` needs, with `tomllib`'s signatures:

    minitoml.load(binary_file_object) -> dict
    minitoml.loads(text) -> dict
    minitoml.TOMLDecodeError            # subclasses ValueError, as tomllib's does
"""

from __future__ import annotations

import re

__all__ = ("load", "loads", "TOMLDecodeError")


class TOMLDecodeError(ValueError):
    """Raised on anything this reader does not accept. Mirrors tomllib's."""


# ───────────────────────────── token shapes ─────────────────────────────

# A bare key part. TOML 1.0 allows letters, digits, `_` and `-`.
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")

# An unquoted value token: everything up to whitespace or a structural
# character. Interpreted afterwards, so that `1.0.0` is rejected rather than
# silently read as `1.0`.
_BARE_VALUE = re.compile(r"[^\s,\]}#]+")

_INT_DEC = re.compile(r"[+-]?(?:0|[1-9](?:_?[0-9])*)\Z")
_INT_HEX = re.compile(r"0x[0-9A-Fa-f](?:_?[0-9A-Fa-f])*\Z")
_INT_OCT = re.compile(r"0o[0-7](?:_?[0-7])*\Z")
_INT_BIN = re.compile(r"0b[01](?:_?[01])*\Z")

# A float needs a fraction or an exponent; without one it is an integer.
_FLOAT = re.compile(
    r"[+-]?(?:0|[1-9](?:_?[0-9])*)"
    r"(?:\.[0-9](?:_?[0-9])*)?"
    r"(?:[eE][+-]?[0-9](?:_?[0-9])*)?\Z"
)
_FLOAT_SPECIAL = {
    "inf": float("inf"), "+inf": float("inf"), "-inf": float("-inf"),
    "nan": float("nan"), "+nan": float("nan"), "-nan": float("nan"),
}

# Enough of a date/time shape to recognise one and refuse it by name, rather
# than letting it fall through to "not a valid value".
_DATETIME_ISH = re.compile(r"\d{4}-\d{2}-\d{2}|\d{2}:\d{2}:\d{2}")

# TOML's basic-string escapes, minus the \u/\U forms, which take an argument.
_ESCAPES = {
    "b": "\b", "t": "\t", "n": "\n", "f": "\f", "r": "\r",
    '"': '"', "\\": "\\",
}

# Control characters a string may not contain literally. TOML allows tab.
_BAD_IN_STRING = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")

# ... and the same for a comment, where tab is allowed and `\n` terminates.
# TOML 1.0's `non-eol` is %x09 / %x20-7E / %x80-10FFFF, so DEL is out too.
# Checked rather than ignored because `tomllib` rejects these: skipping a
# comment without looking at it would make this reader *accept* a document
# the standard library refuses, which is the one asymmetry this module is not
# allowed to have.
_BAD_IN_COMMENT = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

_WS = " \t"


# ───────────────────────────── the parser ─────────────────────────────

class _Reader:
    def __init__(self, text: str) -> None:
        # Normalise line endings first: the Macs and CI both check out LF, but
        # a CRLF fragment should not change how a value parses.
        self.s = text.replace("\r\n", "\n")
        self.i = 0
        self.n = len(self.s)

        self.root: dict = {}
        self.cur: dict = self.root          # table that `key = value` lands in
        self.cur_path: tuple = ()
        self.explicit: set = set()          # paths opened by a `[table]` header
        self.dotted_parents: set = set()    # tables created by a dotted key

    # ---------------------------------------------------------------- errors

    def _where(self, at: int | None = None) -> str:
        at = self.i if at is None else at
        line = self.s.count("\n", 0, at) + 1
        col = at - (self.s.rfind("\n", 0, at) + 1) + 1
        return f"line {line}, column {col}"

    def fail(self, msg: str, at: int | None = None) -> "TOMLDecodeError":
        return TOMLDecodeError(f"{msg} ({self._where(at)})")

    def unsupported(self, construct: str, at: int | None = None) -> "TOMLDecodeError":
        return self.fail(
            f"{construct} is valid TOML but is not part of FIELD's registry "
            f"fragment grammar, so .github/scripts/minitoml.py (the Python 3.9 fallback "
            f"for tomllib) refuses it rather than risk parsing it differently "
            f"from CI. Either express the fragment without it, or extend "
            f".github/scripts/minitoml.py and .github/scripts/test_minitoml.py together",
            at,
        )

    # ------------------------------------------------------------- scanning

    def peek(self, k: int = 0) -> str:
        j = self.i + k
        return self.s[j] if j < self.n else ""

    def starts(self, lit: str) -> bool:
        return self.s.startswith(lit, self.i)

    def skip_inline_ws(self) -> None:
        while self.i < self.n and self.s[self.i] in _WS:
            self.i += 1

    def skip_comment(self) -> None:
        if self.peek() != "#":
            return
        nl = self.s.find("\n", self.i)
        end = self.n if nl < 0 else nl
        bad = _BAD_IN_COMMENT.search(self.s, self.i, end)
        if bad:
            raise self.fail(
                f"literal control character {ord(bad.group(0)):#04x} in a comment",
                bad.start(),
            )
        self.i = end

    def skip_blanks(self) -> None:
        """Whitespace, newlines and comments: the gaps between statements, and
        also what may appear inside a multi-line array."""
        while self.i < self.n:
            c = self.s[self.i]
            if c in _WS or c == "\n":
                self.i += 1
            elif c == "#":
                self.skip_comment()
            else:
                return

    def expect_eol(self) -> None:
        """After a header or a key/value: optional trailing comment, then the
        end of the line. Catches `a = 1 b = 2`, which tomllib also rejects."""
        self.skip_inline_ws()
        self.skip_comment()
        if self.i >= self.n:
            return
        if self.s[self.i] != "\n":
            raise self.fail(
                f"unexpected {self.s[self.i]!r} after the end of a statement"
            )
        self.i += 1

    # ------------------------------------------------------------------ keys

    def parse_key(self) -> tuple:
        """A dotted key path: `a`, `a.b`, `"a b".c`."""
        parts = []
        while True:
            self.skip_inline_ws()
            c = self.peek()
            if c == '"':
                parts.append(self.parse_basic_string())
            elif c == "'":
                parts.append(self.parse_literal_string())
            else:
                m = _BARE_KEY.match(self.s, self.i)
                if not m:
                    raise self.fail("expected a key")
                parts.append(m.group(0))
                self.i = m.end()
            self.skip_inline_ws()
            if self.peek() == ".":
                self.i += 1
                continue
            return tuple(parts)

    # --------------------------------------------------------------- strings

    def parse_basic_string(self) -> str:
        start = self.i
        if self.starts('"""'):
            raise self.unsupported("a multi-line basic string", start)
        self.i += 1  # opening quote
        out = []
        while True:
            if self.i >= self.n:
                raise self.fail("unterminated basic string", start)
            c = self.s[self.i]
            if c == '"':
                self.i += 1
                return "".join(out)
            if c == "\n":
                raise self.fail("unterminated basic string", start)
            if c == "\\":
                self.i += 1
                e = self.peek()
                if e in _ESCAPES:
                    out.append(_ESCAPES[e])
                    self.i += 1
                elif e in ("u", "U"):
                    width = 4 if e == "u" else 8
                    hexs = self.s[self.i + 1 : self.i + 1 + width]
                    if len(hexs) < width or not re.fullmatch(r"[0-9A-Fa-f]+", hexs):
                        raise self.fail(f"\\{e} needs {width} hex digits")
                    cp = int(hexs, 16)
                    if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
                        raise self.fail(f"\\{e}{hexs} is not a Unicode scalar value")
                    out.append(chr(cp))
                    self.i += 1 + width
                else:
                    raise self.fail(f"unknown string escape \\{e}")
                continue
            if _BAD_IN_STRING.match(c):
                raise self.fail(
                    f"literal control character {ord(c):#04x} in a string"
                )
            out.append(c)
            self.i += 1

    def parse_literal_string(self) -> str:
        start = self.i
        if self.starts("'''"):
            raise self.unsupported("a multi-line literal string", start)
        self.i += 1
        end = self.s.find("'", self.i)
        nl = self.s.find("\n", self.i)
        if end < 0 or (0 <= nl < end):
            raise self.fail("unterminated literal string", start)
        body = self.s[self.i : end]
        bad = _BAD_IN_STRING.search(body)
        if bad:
            raise self.fail(
                f"literal control character {ord(bad.group(0)):#04x} in a string",
                start,
            )
        self.i = end + 1
        return body

    # ---------------------------------------------------------------- values

    def parse_value(self):
        c = self.peek()
        if c == '"':
            return self.parse_basic_string()
        if c == "'":
            return self.parse_literal_string()
        if c == "[":
            return self.parse_array()
        if c == "{":
            raise self.unsupported("an inline table ({ ... })")
        if c == "":
            raise self.fail("expected a value, found end of file")
        start = self.i
        m = _BARE_VALUE.match(self.s, self.i)
        if not m:
            raise self.fail("expected a value")
        tok = m.group(0)
        self.i = m.end()
        return self.interpret(tok, start)

    def interpret(self, tok: str, at: int):
        if tok == "true":
            return True
        if tok == "false":
            return False
        if tok in _FLOAT_SPECIAL:
            return _FLOAT_SPECIAL[tok]
        if _DATETIME_ISH.search(tok):
            raise self.unsupported("a date, time or date-time value", at)
        if _INT_DEC.match(tok):
            return int(tok.replace("_", ""), 10)
        for pat, base in ((_INT_HEX, 16), (_INT_OCT, 8), (_INT_BIN, 2)):
            if pat.match(tok):
                return int(tok.replace("_", "")[2:], base)
        if _FLOAT.match(tok) and ("." in tok or "e" in tok or "E" in tok):
            return float(tok.replace("_", ""))
        raise self.fail(f"{tok!r} is not a value this reader accepts", at)

    def parse_array(self) -> list:
        start = self.i
        self.i += 1  # '['
        out: list = []
        expecting = True   # True = a value or `]` may come next
        while True:
            self.skip_blanks()
            if self.i >= self.n:
                raise self.fail("unterminated array", start)
            c = self.s[self.i]
            if c == "]":
                self.i += 1
                return out
            if c == ",":
                if expecting:
                    raise self.fail("empty array element")
                self.i += 1
                expecting = True
                continue
            if not expecting:
                raise self.fail("expected ',' or ']' in array")
            out.append(self.parse_value())
            expecting = False

    # ---------------------------------------------------------- the document

    def parse(self) -> dict:
        while True:
            self.skip_blanks()
            if self.i >= self.n:
                return self.root
            if self.s[self.i] == "[":
                self.parse_header()
            else:
                self.parse_keyvalue()

    def parse_header(self) -> None:
        start = self.i
        self.i += 1
        aot = False
        if self.peek() == "[":
            aot = True
            self.i += 1
        path = self.parse_key()
        self.skip_inline_ws()
        closing = "]]" if aot else "]"
        if not self.starts(closing):
            raise self.fail(f"expected {closing!r} to close the table header", start)
        self.i += len(closing)
        self.expect_eol()
        self.cur = self.open_table(path, aot, start)
        self.cur_path = path

    def open_table(self, path: tuple, aot: bool, at: int) -> dict:
        d = self.root
        for depth, k in enumerate(path[:-1]):
            nxt = d.get(k)
            if nxt is None:
                nxt = d[k] = {}
            elif isinstance(nxt, list):
                # Walking through an array of tables addresses its last entry.
                if not nxt or not isinstance(nxt[-1], dict):
                    raise self.fail(
                        f"cannot define a table inside {'.'.join(path[:depth + 1])}", at
                    )
                nxt = nxt[-1]
            elif not isinstance(nxt, dict):
                raise self.fail(
                    f"{'.'.join(path[:depth + 1])} is already a value, "
                    f"not a table", at
                )
            d = nxt
        last = path[-1]
        existing = d.get(last)
        dotted = ".".join(path)
        if aot:
            if existing is None:
                existing = d[last] = []
            elif not isinstance(existing, list):
                raise self.fail(
                    f"[[{dotted}]] but {dotted} is already a table or value", at
                )
            tbl: dict = {}
            existing.append(tbl)
            return tbl
        if existing is None:
            # Recorded as explicit even though it is new: that is what makes a
            # second `[t]` header for the same path an error rather than a
            # silent merge, as it is in tomllib.
            self.explicit.add(path)
            return d.setdefault(last, {})
        if isinstance(existing, list):
            raise self.fail(
                f"[{dotted}] but {dotted} is an array of tables; "
                f"did you mean [[{dotted}]]?", at
            )
        if not isinstance(existing, dict):
            raise self.fail(f"{dotted} is already a value, not a table", at)
        if path in self.explicit or path in self.dotted_parents:
            raise self.fail(f"table [{dotted}] is defined twice", at)
        self.explicit.add(path)
        return existing

    def parse_keyvalue(self) -> None:
        at = self.i
        path = self.parse_key()
        self.skip_inline_ws()
        if self.peek() != "=":
            raise self.fail("expected '=' after a key")
        self.i += 1
        self.skip_inline_ws()
        value = self.parse_value()
        self.expect_eol()

        d = self.cur
        for depth, k in enumerate(path[:-1]):
            nxt = d.get(k)
            if nxt is None:
                nxt = d[k] = {}
                self.dotted_parents.add(self.cur_path + path[: depth + 1])
            elif not isinstance(nxt, dict):
                raise self.fail(
                    f"cannot extend {'.'.join(path[:depth + 1])}: it is not a table",
                    at,
                )
            elif self.cur_path + path[: depth + 1] in self.explicit:
                raise self.fail(
                    f"cannot add keys to [{'.'.join(self.cur_path + path[:depth + 1])}] "
                    f"from here: it already has its own header", at
                )
            d = nxt
        if path[-1] in d:
            raise self.fail(f"duplicate key {'.'.join(path)!r}", at)
        d[path[-1]] = value


# ───────────────────────────── public API ─────────────────────────────

def loads(text: str) -> dict:
    """Parse a TOML document from `str`. Mirrors `tomllib.loads`."""
    if not isinstance(text, str):
        raise TypeError(
            f"loads() takes str, not {type(text).__name__}; use load() for a "
            f"binary file object"
        )
    return _Reader(text).parse()


def load(fh) -> dict:
    """Parse a TOML document from a file opened in binary mode.

    Binary, like `tomllib.load`, and for the same reason: TOML is defined as
    UTF-8, so the file's encoding is not the caller's to choose.
    """
    raw = fh.read()
    if not isinstance(raw, bytes):
        raise TypeError(
            "load() takes a file opened in binary mode ('rb'), as tomllib does"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TOMLDecodeError(f"file is not valid UTF-8: {exc}") from None
    return loads(text)
