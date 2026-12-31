#!/usr/bin/env python3
"""Shared scaffolding for FIELD's `examples/*/sweep.py` gates. Stdlib only.

Why this exists
---------------
Every benchmark in this repo ships a `sweep.py` that builds its binary, runs
it (sometimes under `mpirun`), parses its own stdout, gates the numbers, and
draws a hand-built SVG. The *gate* part is the product and is different in
every one of them. The *scaffolding* part was not: by the time the fourth
benchmark landed, these were byte-for-byte copies across four to six sweeps —

  * `sh()`                 — echo a command, run it, raise on failure  (6 copies)
  * `build()`              — `cargo build --release -q -p <pkg>`, then assert
                             the binary exists                         (5 copies)
  * `mpirun()`             — the OpenMPI over-subscribe retry ladder: plain,
                             then `--oversubscribe`, then
                             `--map-by :OVERSUBSCRIBE`, because the spelling
                             the launcher accepts depends on its major
                             version                                   (3 copies)
  * `kv()`                 — split a `k=v k=v` result line             (2 copies)
  * `esc()` / `txt()`      — the two SVG text primitives               (3 copies)
  * the SVG page scaffold  — white page, bold title at (24, 34), PASS/FAIL
                             badge at (W-24, 34), muted subtitle at (24, 54),
                             then N panels of `x0 = 60, x1 = W - 250` each with
                             a bold 13px title at (24, y0 - 14) above a
                             `#f8fafc` frame, and a muted footnote at
                             (24, H - 10)                              (7 panels
                             across 2 sweeps)

Copies drift. The three `mpirun()` copies had already drifted: each decided
"the launcher could not place the ranks, retry with the next spelling" from a
*different* substring of a *different* stream, so the same OpenMPI complaint
retried in one sweep and gave up in another. That divergence is the actual
defect this module retires — see `launch_complaint()`.

Where it lives, and why not `examples/`
---------------------------------------
`.github/scripts/`, not `examples/shared/`. The root `Cargo.toml` declares workspace
members with an `examples/*` glob, and cargo's member globs *error* on a
matched directory that has no `Cargo.toml` — so a non-package helper directory
under `examples/` breaks `cargo metadata` for the whole workspace, which in
turn breaks `.github/scripts/registry.py check`, which shells out to it.
`examples/ADDING-AN-EXAMPLE.md` states the rule; this module is where the
shared python it points at actually goes.

Stdlib only, on purpose: the CI gates install no python packages.

Using it from a sweep
---------------------
    import os, sys
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
    sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))
    import sweeplib
    from sweeplib import GREEN, RED, esc, txt

`REPO_ROOT` below is derived from this file's own location, so the default
`cwd` of every command is the repo root whatever directory the sweep was
invoked from.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ────────────────────────── running things ──────────────────────────

def sh(cmd, cwd=None, **kwargs):
    """Echo a command, run it from the repo root, raise on a non-zero exit.

    The echo is the transcript's record of exactly what produced the numbers
    below it, so it is not optional and it is flushed: these gates interleave
    their own stdout with a subprocess's.
    """
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(
        cmd, cwd=cwd or REPO_ROOT, check=True, **kwargs
    )


def build_release(package, cwd=None, bin_name=None):
    """`cargo build --release -q -p <package>`; return the binary's path.

    Exits 2 with a readable message if the binary is not where it should be
    afterwards, which is what a sweep wants: a missing binary is a setup
    problem, not a failed gate, and the two should not be confused.
    """
    root = cwd or REPO_ROOT
    sh(["cargo", "build", "--release", "-q", "-p", package], cwd=root)
    exe = os.path.join(root, "target", "release", bin_name or package)
    if not os.path.exists(exe):
        print(f"CHECKS FAILED: binary not found at {exe}")
        sys.exit(2)
    return exe


# Substrings by which each OpenMPI generation says "I cannot place that many
# ranks". The union of what the three hand-written copies of `mpirun()` each
# tested for separately:
#
#   "not enough slots"  OpenMPI 4.x/5.x, on stderr, as part of
#                       "There are not enough slots available in the system"
#   "slots"             the loose test one copy used; kept because 5.x also
#                       emits "requested ... slots than ... allocated"
#   "oversubscribe"     what PRRTE (5.x) says when it declines to oversubscribe
#
#   "rmaps-base:alloc-error"
#                       PRRTE's *help topic* for "cannot place these ranks",
#                       which is all you get when the install is missing its
#                       help-text files. Measured on linux-x86_64, build-queue
#                       job 8393, 2026-12-05: with a 2-slot default hostfile,
#                       `mpirun -np 8 /bin/true` exits 1 having printed only
#
#                           Sorry!  You were supposed to get help about:
#                               prte-rmaps-base:alloc-error
#                           But I couldn't open the help file:
#                               .../prrte3/share/prte/help-prte-rmaps-base.txt:
#                               No such file or directory.
#
#                       -- the words "slots" and "oversubscribe" live in that
#                       unopenable file, so none of the three tests above
#                       matched and `launch_complaint` said False. The
#                       consequences were not subtle: `mpirun` was run **once**,
#                       plainly, the over-subscribe retry ladder below never
#                       fired at all, and every rank-ladder gate in this repo
#                       reported a launcher refusal as a *benchmark failure* --
#                       `bench_p4est_mpi` blamed it on the MPI_Finalize defect
#                       the gate exists to catch, and recorded FAIL where its
#                       own documented contract says WITHHELD. A gate whose
#                       WITHHELD path cannot be reached does not have one.
#                       Matched on the topic name rather than the prose because
#                       the prose is exactly what is missing.
#
# Testing the union in one place is the point: before this, the same launcher
# message made one sweep retry and another give up on its first attempt.
LAUNCH_COMPLAINTS = (
    "not enough slots",
    "slots",
    "oversubscribe",
    "rmaps-base:alloc-error",
)

# The over-subscribe spellings, in the order to try them. Plain first, so a
# machine with enough real slots never sees an over-subscribe flag at all.
#   []                          enough slots; nothing to ask for
#   --oversubscribe             OpenMPI 4.x
#   --map-by :OVERSUBSCRIBE     OpenMPI 5.x / PRRTE, which dropped the above
OVERSUBSCRIBE_ATTEMPTS = ([], ["--oversubscribe"], ["--map-by", ":OVERSUBSCRIBE"])

# OpenMPI's TCP-interface chatter on linux-x86_64. Noise, every run, on every
# rank -- but only ever dropped from the transcript by name, never by a blanket
# "hide stderr", so a real diagnostic is still impossible to miss.
LAUNCHER_NOISE = ("btl_tcp", "Unable to find reachable pairing")


def launch_complaint(proc) -> bool:
    """Did the launcher refuse to place the ranks (as opposed to the program
    failing)? Looks at both streams, because which one carries the complaint
    differs between OpenMPI 4.x and 5.x."""
    if proc.returncode == 0:
        return False
    combined = ((proc.stdout or "") + (proc.stderr or "")).lower()
    return any(c in combined for c in LAUNCH_COMPLAINTS)


def mpirun(
    nranks,
    argv,
    cwd=None,
    echo_command=True,
    echo_stdout=True,
    stderr="filtered",
    missing_message="CHECKS FAILED: mpirun not on PATH",
):
    """Run `argv` under `mpirun -np nranks`, retrying with the over-subscribe
    spelling this OpenMPI wants if the launcher complains about slots.

    Returns the `CompletedProcess` of the last attempt. Never raises on a
    non-zero exit: a rank-ladder gate wants to report the failure itself.

      echo_command   print `+ mpirun ...` for each attempt
      echo_stdout    print the captured stdout (gates that parse it and print
                     their own summary pass False)
      stderr         "filtered" drops LAUNCHER_NOISE lines and prints the rest
                     to stderr; "all" prints it verbatim; "none" leaves it to
                     the caller
    """
    if shutil.which("mpirun") is None:
        print(missing_message)
        sys.exit(2)
    last = None
    for extra in OVERSUBSCRIBE_ATTEMPTS:
        cmd = ["mpirun", *extra, "-np", str(nranks), *(str(a) for a in argv)]
        if echo_command:
            print("+", " ".join(cmd), flush=True)
        last = subprocess.run(
            cmd, cwd=cwd or REPO_ROOT, check=False, capture_output=True, text=True
        )
        if not launch_complaint(last):
            break
    if echo_stdout:
        print(last.stdout, end="")
    if stderr == "all":
        if last.stderr:
            sys.stderr.write(last.stderr)
    elif stderr == "filtered":
        for line in (last.stderr or "").splitlines():
            if any(n in line for n in LAUNCHER_NOISE):
                continue
            print(line, file=sys.stderr)
    return last


# ────────────────────────── parsing output ──────────────────────────

def platform_label():
    """`<os>-<arch>`, for example `linux-x86_64` or `macos-arm64`."""
    system = platform.system().lower()
    return f"{'macos' if system == 'darwin' else system}-{platform.machine()}"


def host_label():
    """The label a record gives the machine it was made on.

    `MAC_RUN_HOST` if it is set and not empty, else `<os>-<arch>`, for example
    `linux-x86_64` or `macos-arm64`. The machine's own network name is never
    read, so it cannot end up in a committed record.
    """
    label = os.environ.get("MAC_RUN_HOST", "").strip()
    if label:
        return label
    return platform_label()


def mac_run_hosts():
    """The hosts a sweep addresses by name through `mac-run`.

    Read from `MAC_RUN_HOSTS` (space separated), the variable `mac-run` itself
    takes its host list from. Without it the answer is `["auto"]`, which leaves
    the choice of host to `mac-run`.
    """
    return os.environ.get("MAC_RUN_HOSTS", "").split() or ["auto"]


# Why a Mac is not usable: the only reasons that go into a record. The text after
# the columns of `mac-run --status` can hold addresses, logins, paths and names.
_MAC_REASONS = (
    ("login refused", r"permission denied|host key verification failed|authentication fail"),
    ("cargo check failed", r"cargo -V failed"),
    ("not reachable", r"no route to host|connection (refused|timed out|closed|reset)"
                      r"|could not resolve|no response|unreachable"),
)


def mac_run_status(text):
    """Read `mac-run --status`: a list of `(label, state, reason)`, one per Mac.

    `state` is `OK`, `BAD` or `DOWN`. If the first line is a header with a
    `STATE` column, the state is read there. Otherwise it is the first `OK`,
    `BAD` or `DOWN` before `active=`, so a word in the message is not taken for
    it, and a line that has none there is left out. `label` is `macos-arm64-a`
    or the like, or `macos-arm64` when none is shown.

    All three go into committed records, so none is free text from the output:
    `reason` is empty for `OK` and otherwise one of `_MAC_REASONS` or "not usable".
    """
    states = ("OK", "BAD", "DOWN")
    lines = [line.split() for line in text.splitlines() if line.strip()]
    header = [w.upper() for w in lines[0]] if lines else []
    at = header.index("STATE") if "STATE" in header else None
    out = []
    for words in lines if at is None else lines[1:]:
        if at is None:
            end = next((i for i, w in enumerate(words) if w.startswith("active=")), 0)
            i = next((i for i in range(1, end) if words[i] in states), None)
        else:
            i = at
        if i is None or i >= len(words) or words[i] not in states:
            continue
        label = next((w for w in words[1:i] if re.fullmatch(r"macos-arm64(-[a-z])?", w)),
                     "macos-arm64")
        rest = " ".join(words[i + 1:])
        reason = "" if words[i] == "OK" else next(
            (name for name, seen in _MAC_REASONS if re.search(seen, rest, re.I)), "not usable")
        out.append((label, words[i], reason))
    return out


def kv(line):
    """Parse a `key=value key=value ...` result line into a dict of strings.

    Values stay strings: the caller knows which are floats, which are ints and
    which are hex digests, and a sweep that guesses wrong silently is worse
    than one that converts explicitly at the point of use.
    """
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


# ────────────────── hand-built SVG: palette and primitives ──────────────────
#
# Hand-built because the gates must run with the standard library alone, so
# matplotlib is not available to them. These are the primitives the figures are
# assembled from; the figures themselves stay in each sweep, because what to
# draw is part of what the benchmark claims.

INK = "#334155"
GRID = "#e2e8f0"
BLUE = "#2563eb"
GREEN = "#16a34a"
AMBER = "#d97706"
RED = "#dc2626"
PURPLE = "#7c3aed"
MUTED = "#64748b"
PAGE = "#ffffff"
PANEL_FILL = "#f8fafc"

FONT = "DejaVu Sans,Helvetica,Arial,sans-serif"


def esc(s):
    """XML-escape for text content. `&` first, or the other two double-escape."""
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def txt(x, y, s, size=11, color=INK, anchor="start", weight="normal"):
    """One `<text>` element, with the escaping already done."""
    return (
        f'<text x="{x}" y="{y}" font-family="{FONT}" '
        f'font-size="{size}" fill="{color}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{esc(s)}</text>'
    )


# ────────────────────────── SVG page scaffold ──────────────────────────
#
# The layout both multi-panel bench figures use. Geometry lives here so the two
# figures cannot drift apart by a few pixels, and so a third one inherits it.

PANEL_LEFT = 60          # left edge of every panel frame
PANEL_RIGHT_MARGIN = 250 # space kept to the page's right for each panel's legend
PANEL_TITLE_RISE = 14    # how far the panel title sits above its frame
FOOTER_RISE = 10         # how far the footnote sits above the page's bottom


def document(W, H, title, subtitle, failed):
    """Open the page: canvas, white background, title, PASS/FAIL badge, subtitle.

    Returns the list of element strings to start the figure's parts list with.
    `failed` drives only the badge; the panels colour themselves.
    """
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="{PAGE}"/>',
        txt(24, 34, title, size=19, weight="bold"),
        txt(W - 24, 34, "FAIL" if failed else "PASS", size=19,
            color=RED if failed else GREEN, anchor="end", weight="bold"),
        txt(24, 54, subtitle, size=11, color=MUTED),
    ]


def panel_box(W, y0, y1):
    """The `(x0, y0, x1, y1)` of a panel frame on a page `W` wide."""
    return PANEL_LEFT, y0, W - PANEL_RIGHT_MARGIN, y1


def panel(x0, y0, x1, y1, title):
    """A panel's bold title line and its frame, in the order to emit them."""
    return [
        txt(24, y0 - PANEL_TITLE_RISE, title, size=13, weight="bold"),
        f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" '
        f'fill="{PANEL_FILL}" stroke="{GRID}"/>',
    ]


def footer(H, text):
    """The muted footnote along the bottom of the page."""
    return txt(24, H - FOOTER_RISE, text, size=9, color=MUTED)


def write_svg(path, parts, cwd=None):
    """Join the parts one per line, close the document, write it, say where.

    One element per line is deliberate: it makes `git diff` on a committed
    figure readable, which is how a sweep's plot change gets reviewed at all.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join([*parts, "</svg>"]) + "\n")
    print(f"wrote {os.path.relpath(path, cwd or REPO_ROOT)}")


# ────────────────────────── linear axis mapping ──────────────────────────
#
# For the single-axes figures (lbm_poiseuille's profile). The multi-panel bench
# figures scale inline against their own panel boxes.

def sx(value, xmin, xmax, left, width):
    """Data x -> pixel x, left-to-right."""
    return left + (value - xmin) / (xmax - xmin) * width


def sy(value, ymin, ymax, top, height):
    """Data y -> pixel y, bottom-to-top (SVG's y grows downward)."""
    return top + (ymax - value) / (ymax - ymin) * height


def polyline_points(points, xmin, xmax, ymin, ymax, left, top, width, height):
    """`points="x,y x,y ..."` for a `<polyline>`/`<polygon>`, 2 decimals."""
    return " ".join(
        f"{sx(x, xmin, xmax, left, width):.2f},{sy(y, ymin, ymax, top, height):.2f}"
        for x, y in points
    )
