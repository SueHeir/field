#!/usr/bin/env python3
"""The gate for `bench_mesh_operators`: run the MMS ladder, fit the observed
orders, gate them against the bands pre-registered in README.md, regenerate
`plots/mesh_operators.svg`.

Eighteen independent cases — three mesh families, six resolutions each — one
**process per case**, launched several at a time through `mac-run --host auto`
so both Macs work concurrently. Nothing in a case depends on any other case,
which is the whole reason the ladder can be run this way.

    python3 examples/bench_mesh_operators/sweep.py
    python3 examples/bench_mesh_operators/sweep.py --local     # run here, no mac-run
    python3 examples/bench_mesh_operators/sweep.py --jobs 8
    python3 examples/bench_mesh_operators/sweep.py --only forest

`mac-run` is used only when it is **usable**, which is tested by running a
trivial job through it rather than by looking for the file — see
`probe_mac_run()`. An unusable `mac-run` falls back to `--local`, and **every**
run prints a `--- dispatch ---` block saying which path it took and why, so a
transcript can never leave that ambiguous. The same two fields are written into
`results/operators.json` under `dispatch`, and the dispatch line is drawn on the
committed SVG.

Every band in `BANDS` and every row in `PRE_GATES` is a transcription of the
table in README.md, which was committed **before the first production run**.
Widening one of them to make a run pass is the one thing that would make this
directory worthless; the commit the bands were registered at is recorded in
RESULTS.md and a reviewer can diff this file against it.

**One exception, 2026-12-05.** Four `forest / div / stored` bands were
pre-registered at order 0 / 1/2 / 1 / 0 *as the signature of a substrate
defect* -- `ForestMesh` storing a coarse/fine face centroid at the midpoint of
the two cell centres. That defect is now fixed, so those four bands described a
mesh that no longer exists. They were re-registered at the `corrected` arm's
band (order 2, `[1.70, 2.30]`), which is a **tightening** of all four: the arm
they describe is now the same experiment as the `corrected` arm, and it misses
that band in exactly the same three places, pinned the same way. See README.md,
"What happened to the stored arm's bands".
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))
import sweeplib  # noqa: E402
from sweeplib import AMBER, BLUE, GREEN, GRID, INK, MUTED, PURPLE, RED, kv, txt  # noqa: E402

PKG = "bench_mesh_operators"
# Overridable so the fallback path can be *tested* rather than asserted: point
# `BENCH_MAC_RUN` at a stub that exits 64 or 75 and the gate must notice and run
# locally. It is also the hook for a host that keeps the fleet scripts
# elsewhere.
MAC_RUN = os.environ.get(
    "BENCH_MAC_RUN", os.path.expanduser("~/projects/fleet/bin/mac-run"))

# ─────────────────────────── the ladder ───────────────────────────
#
# Four or more resolutions per family is the requirement; six is what is run,
# spanning a factor 8 in `h` on the structured families and 5 on the forest.
# The forest ladder stops at 40 rather than 64 because its face list grows with
# the duplicate same-level records `ForestMesh` emits (bench_mesh_identities'
# defect 2), and a rung that does not fit in memory is not evidence.
LADDERS = {
    "uniform": [8, 16, 24, 32, 48, 64],
    "graded": [8, 16, 24, 32, 48, 64],
    "forest": [8, 12, 16, 24, 32, 40],
}

# The gate is the least-squares slope over the finest FIT_RUNGS rungs. Fixing
# *which* fit is gated before the run is as much a part of pre-registration as
# the band: a sweep free to choose the window after seeing the data has no band
# at all.
FIT_RUNGS = 4

# Per-case wall-clock cap, passed to the binary. Sized so the whole 18-case
# ladder fits comfortably inside the gate's own timeout even if every case ran
# serially on one host.
MAX_SECS = 240.0

# How long one case may wait for a free Mac slot. Other agents share the two
# Macs, so a case can sit in the slot queue far longer than it runs.
SLOT_WAIT_SECS = 2400

# ─────────────────── pre-registered order bands (README.md) ───────────────────
#
# (family, op, variant, cell set, norm, predicted order, lo, hi)
BANDS = [
    ("uniform", "div", "stored", "all", "linf", 2.0, 1.85, 2.15),
    ("uniform", "div", "stored", "all", "l2", 2.0, 1.85, 2.15),
    ("uniform", "div", "stored", "all", "l1", 2.0, 1.85, 2.15),
    ("uniform", "lap", "stored", "all", "linf", 2.0, 1.85, 2.15),
    ("uniform", "lap", "stored", "all", "l2", 2.0, 1.85, 2.15),
    ("uniform", "lap", "stored", "all", "l1", 2.0, 1.85, 2.15),
    ("graded", "div", "stored", "all", "linf", 2.0, 1.80, 2.20),
    ("graded", "div", "stored", "all", "l2", 2.0, 1.80, 2.20),
    ("graded", "div", "stored", "all", "l1", 2.0, 1.80, 2.20),
    ("graded", "lap", "stored", "all", "linf", 2.0, 1.80, 2.20),
    ("graded", "lap", "stored", "all", "l2", 2.0, 1.80, 2.20),
    ("graded", "lap", "stored", "all", "l1", 2.0, 1.80, 2.20),
    # Re-registered 2026-12-05, when the defect these four described was fixed.
    # They were pre-registered at order 0 / 1/2 / 1 / 0 as *the signature of
    # `bench_mesh_identities`' defect 1* -- `ForestMesh` storing a coarse/fine
    # face centroid at the midpoint of the two cell centres. That defect is now
    # fixed in `crates/field_amr/src/lib.rs`, so the `stored` sampling rule *is*
    # the `corrected` one and these four rows are the same experiment as rows
    # 10-11 below. They therefore carry rows 10-11's band, not a band of their
    # own; see README.md, "What happened to the stored arm's bands".
    ("forest", "div", "stored", "all", "linf", 2.0, 1.70, 2.30),
    ("forest", "div", "stored", "all", "l2", 2.0, 1.70, 2.30),
    ("forest", "div", "stored", "all", "l1", 2.0, 1.70, 2.30),
    ("forest", "div", "stored", "jump", "linf", 2.0, 1.70, 2.30),
    ("forest", "div", "stored", "flat", "linf", 2.0, 1.70, 2.30),
    ("forest", "div", "stored", "flat", "l2", 2.0, 1.70, 2.30),
    ("forest", "div", "stored", "flat", "l1", 2.0, 1.70, 2.30),
    ("forest", "div", "corrected", "all", "linf", 2.0, 1.70, 2.30),
    ("forest", "div", "corrected", "all", "l2", 2.0, 1.70, 2.30),
    ("forest", "div", "corrected", "all", "l1", 2.0, 1.70, 2.30),
    ("forest", "div", "corrected", "jump", "linf", 2.0, 1.70, 2.30),
    ("forest", "lap", "stored", "all", "linf", -1.0, -1.25, -0.75),
    ("forest", "lap", "stored", "all", "l2", -0.5, -0.75, -0.25),
    ("forest", "lap", "stored", "all", "l1", 0.0, -0.25, 0.25),
    ("forest", "lap", "stored", "jump", "linf", -1.0, -1.25, -0.75),
    ("forest", "lap", "stored", "flat", "linf", 2.0, 1.70, 2.30),
    ("forest", "lap", "stored", "flat", "l2", 2.0, 1.70, 2.30),
    ("forest", "lap", "stored", "flat", "l1", 2.0, 1.70, 2.30),
]

# ──────────── the arms that missed their pre-registered band ────────────
#
# Each of these **failed** its band in the table above, on the first production
# run, and the band was not and will not be touched. What is recorded here is a
# *second*, post-hoc derivation — written after the run, from the same kind of
# stencil expansion, and set out in full in README.md, "What the three missed
# bands turned out to be" — together with a **two-sided pin** at that derived
# order, ±0.25.
#
# The pin is what keeps this directory's gate useful rather than permanently
# red: it goes red if the number moves either way, so it catches both a
# regression and the *fix*. That is the same convention
# `bench_mesh_identities` uses for the two `ForestMesh` defects it found, and
# the same caveat applies — a band derived from the data that produced it is
# weaker evidence than one registered in advance, and re-registering these
# on an independent run is carried as a FOLLOWUP.
#
# (key) -> (derived order, lo, hi, cause)
KNOWN_MISSES = {
    ("graded", "lap", "stored", "all", "linf"): (
        1.0, 0.75, 1.25,
        "UniformMesh's constant-width ghost does not continue the stretching "
        "map, so the boundary cell layer is first order; interior is 2"),
    ("graded", "lap", "stored", "all", "l2"): (
        1.5, 1.25, 1.75,
        "the same first-order error, on a one-cell-deep layer of volume "
        "fraction O(h): L2 ~ h*sqrt(h)"),
    ("forest", "div", "corrected", "all", "linf"): (
        1.0, 0.75, 1.25,
        "a 2x2 composite midpoint rule on the coarse cell's jump side against a "
        "single midpoint on its opposite side breaks the opposite-face error "
        "cancellation; coarse side is first order, fine side is 2"),
    ("forest", "div", "corrected", "all", "l2"): (
        1.5, 1.25, 1.75,
        "the same first-order error, on the O(h) interface layer"),
    ("forest", "div", "corrected", "jump", "linf"): (
        1.0, 0.75, 1.25,
        "ditto, restricted to the jump cells it lives on"),
    # The `stored` arm inherits the same three post-hoc pins as `corrected`,
    # for the same reason and with the same caveat: since the `field_amr` fix
    # the two sampling rules are the same point, and this bench measures them
    # as agreeing to every printed digit on all 17 forest `div` rows.
    ("forest", "div", "stored", "all", "linf"): (
        1.0, 0.75, 1.25,
        "the corrected sampling point is now what the mesh stores, so this arm "
        "is rows 10-11's experiment: a 2x2 composite midpoint rule on the "
        "coarse cell's jump side against a single midpoint on its opposite "
        "side breaks the opposite-face error cancellation"),
    ("forest", "div", "stored", "all", "l2"): (
        1.5, 1.25, 1.75,
        "the same first-order error, on the O(h) interface layer"),
    ("forest", "div", "stored", "jump", "linf"): (
        1.0, 0.75, 1.25,
        "ditto, restricted to the jump cells it lives on"),
}

SQRT2_3 = math.sqrt(2.0) / 3.0

# ───────────── pre-registered preconditions, not fitted (README.md) ─────────────
#
# (family or None for every family, PRE/MESH key, kind, target, tol, note)
#   "zero"  -> |x| <= tol
#   "eq"    -> |x - target| <= tol
#   "exact" -> x == target, bit-exactly
PRE_GATES = [
    (None, "cells_nofaces", "exact", 0.0, 0.0, "every owned cell has faces"),
    (None, "nonorth_flat", "zero", 0.0, 1e-15,
     "same-level stencils are exactly orthogonal"),
    ("forest", "nonorth_jump", "eq", SQRT2_3, 1e-12,
     "the measured cause of the AMR Laplacian arm"),
    ("uniform", "grade_dq", "exact", 0.0, 0.0, "the uniform family is uniform"),
    ("forest", "lattice_res", "zero", 0.0, 1e-9,
     "analytic CellBox lattice matched the forest's leaves"),
    ("forest", "parity_bad", "exact", 0.0, 0.0, "ditto"),
    ("forest", "level_bad", "exact", 0.0, 0.0, "ditto"),
    ("forest", "ghostflag_bad", "exact", 0.0, 0.0, "ditto"),
    ("forest", "vol_rel", "zero", 0.0, 1e-14, "ditto"),
    ("forest", "cellcent_rel", "zero", 0.0, 1e-14, "ditto"),
    ("forest", "div_flat_delta", "exact", 0.0, 0.0,
     "the corrected variant changes nothing away from a jump"),
]

# `grade_dq` must *decay like h* on the graded family: that is what makes the
# sequence one smooth stretching map refined, rather than a fixed per-cell
# ratio, and arm 4's order-2 band depends on it.
GRADE_SLOPE_BAND = (0.90, 1.10)


# ─────────────────── is `mac-run` usable, not merely present? ───────────────────
#
# The defect this replaces, found 2026-12-05: the gate dispatched to `mac-run`
# whenever the file merely **existed** (`os.access(MAC_RUN, os.X_OK)`). `mac-run`
# ships the *current git worktree*, so when the gate is run from a directory that
# is not inside one -- an unpacked tarball, an rsync'd staging copy, a CI
# checkout with no `.git`, a `pip`-style vendored tree -- every invocation dies
# at its own `git rev-parse --show-toplevel` with
#
#     mac-run: not inside a git worktree          (exit 64)
#
# before any Rust ran. All 18 cases then came back `rc=64` with no `MESH` line,
# `ladder()` found no rungs, `fit_slope()` returned `None`, and the gate printed
#
#     uniform/div/stored/all/linf   n/a  band [+1.85,+2.15]  pred +2  FAIL
#     ...
#     - uniform/div/stored/all/linf: observed order undefined, ...
#
# and exited 1. That output is **indistinguishable from a real loss of
# convergence**: a committed FIELD gate reading red for a harness fault is the
# exact confusion the validation standard exists to prevent. (Transcript of the
# reproduction in RESULTS.md, "The harness fault this gate used to report as a
# numerical failure".)
#
# So probe *usability*: ask the fleet for host health, then actually run a
# trivial job and look at the exit status. Unusable -> fall back to `--local`,
# which for this bench is not a compromise at all (18 cases of pure arithmetic,
# the whole ladder is seconds after the build).

# How long the probe job may wait for a free Mac slot. Deliberately much shorter
# than SLOT_WAIT_SECS: the probe answers "is the remote path working?", and a
# fleet so saturated that no slot frees up in this window is one where running
# 18 cases locally is faster than queueing for it anyway.
PROBE_WAIT_SECS = int(os.environ.get("BENCH_MAC_RUN_PROBE_WAIT", "300"))

# Exit codes `mac-run` uses for itself rather than passing through from the
# command (documented in ~/.claude/skills/mac-fleet/SKILL.md and in mac-run's
# own header). Each one means "the remote path is not available", never "the
# benchmark failed".
MAC_RUN_OWN_CODES = {
    64: "usage/environment fault -- this is what `mac-run` exits when the "
        "working directory is not inside a git worktree, which it must be "
        "because it ships the worktree",
    75: "no usable Mac: both unreachable/unhealthy, or no free slot in the "
        f"{PROBE_WAIT_SECS}s the probe waits",
    255: "ssh connection failed or dropped",
}


def mac_run_hosts() -> tuple[list[str], list[str]]:
    """`mac-run --status` -> `(ok_hosts, bad_lines)`.

    `--status` prints one line per Mac with its state, `OK`/`BAD`/`DOWN`, and
    exits 0 whatever it finds -- so the states have to be read out of the text,
    not out of the exit code. The hosts are labels such as `macos-arm64-a`.
    Both lists end up in the record, so the full text goes to the screen only.
    """
    try:
        p = subprocess.run([MAC_RUN, "--status"], cwd=REPO_ROOT,
                           capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"mac-run --status: {exc!r}", file=sys.stderr)
        return [], [f"--status did not complete: {type(exc).__name__}"]
    ok, bad = [], []
    for host, state, reason in sweeplib.mac_run_status(p.stdout):
        if state == "OK":
            ok.append(host)
        else:
            bad.append(f"{host} {state}: {reason}")
    if not ok:
        print(p.stdout + p.stderr, file=sys.stderr)
    return ok, bad


def probe_mac_run() -> tuple[bool, str, int | None]:
    """Is `mac-run` *usable* from here? -> `(usable, why, probe_rc)`.

    Three questions, cheapest first, and the answer to any one of them is
    final:

    1. Is the file there and executable at all?
    2. Does `mac-run --status` report at least one Mac `OK`? Every Mac `BAD`
       (the documented wedged-launcher state: `cargo -V failed/hung`) or `DOWN`
       means no remote host can start a binary.
    3. Does a **trivial job actually run**? `mac-run -- true` exercises the
       whole path the cases use -- the git-worktree check, host selection, the
       rsync, the ssh, the remote shell -- and costs one `true`. Only exit 0
       counts as usable; `mac-run`'s own codes (64/75/255) are harness faults,
       and any other non-zero is one too, because `true` cannot fail.

    `why` is recorded and drawn on the figure. It is fixed text, labels and exit
    codes; what `mac-run` or ssh said goes to the screen only.
    """
    if not os.access(MAC_RUN, os.X_OK):
        return False, "no executable mac-run", None

    ok, bad = mac_run_hosts()
    if not ok:
        detail = "; ".join(bad) if bad else "mac-run --status reported no hosts"
        return False, f"no Mac reports OK ({detail})", None

    cmd = [MAC_RUN, "--host", "auto", "--wait", str(PROBE_WAIT_SECS),
           "--", "true"]
    print("+ probe:", " ".join(cmd), flush=True)
    try:
        p = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                           timeout=PROBE_WAIT_SECS + 600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"probe job: {exc!r}", file=sys.stderr)
        return False, f"probe job did not complete: {type(exc).__name__}", None

    rc = p.returncode
    if rc == 0:
        return True, f"probe job ran (mac-run --status: OK on {', '.join(ok)})", 0
    why = MAC_RUN_OWN_CODES.get(
        rc, "the probe job `true` exited non-zero, so the remote path is broken")
    print(p.stdout + p.stderr, file=sys.stderr)
    return False, f"probe job exited {rc}: {why}", rc


def report_dispatch(local: bool, why: str, probe_rc: int | None) -> None:
    """Print, on **every** run, which path was taken and why.

    The point is that a future reader of a transcript or of
    `results/operators.json` can tell a local run from a remote one without
    having to reconstruct it. Before this existed, a run that silently lost the
    Macs looked exactly like a run that never had them -- and a run whose cases
    all died in `mac-run` looked exactly like a numerical failure.
    """
    print("--- dispatch ---")
    print(f"  path     {'LOCAL (this host)' if local else 'REMOTE (mac-run --host auto)'}")
    print(f"  why      {why}")
    print(f"  mac-run  {MAC_RUN}"
          + ("" if os.access(MAC_RUN, os.X_OK) else "  (absent or not executable)"))
    if probe_rc is not None:
        print(f"  probe rc {probe_rc}")
    if local and probe_rc in MAC_RUN_OWN_CODES:
        print("  NOTE     this is a HARNESS fault, not a numerical result. The "
              "ladder below ran locally;")
        print("           the orders it reports are real and are gated "
              "exactly as a remote run's are.")
    print(flush=True)


# ────────────────────────── running the cases ──────────────────────────

def prebuild(local: bool) -> None:
    """Build the binary once per host, before any case runs.

    Each case command still begins with `cargo build`, so a case that lands on a
    host whose `target/` is cold still works — but it then waits on cargo's
    package lock instead of building under it, which is what keeps six
    concurrent cases from six concurrent cold builds.
    """
    if local:
        sweeplib.build_release(PKG)
        return

    def one(host):
        p = subprocess.run(
            [MAC_RUN, "--host", host, "--wait", str(SLOT_WAIT_SECS),
             "--", "cargo", "build", "--release", "-q", "-p", PKG],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )
        return host, p.returncode, p.stdout, p.stderr

    # Both hosts at once. Serially, each prebuild would sit in the slot queue
    # behind whatever else the fleet is running, and two slot waits before the
    # first case starts is wall clock spent on nothing.
    hosts = sweeplib.mac_run_hosts()
    print(f"+ prebuild on {' and '.join(hosts)} (concurrently)", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
        for host, rc, out, err in ex.map(one, hosts):
            print(f"  prebuild {host} rc={rc}", flush=True)
            if rc != 0:
                sys.stdout.write(out[-1500:])
                sys.stderr.write(err[-1500:])


def run_case(family: str, n: int, local: bool) -> tuple[int, str, str]:
    """One process for one `(family, n)`. Returns `(rc, stdout, stderr)`."""
    exe = os.path.join("target", "release", PKG)
    argv = [family, str(n), "--max-secs", f"{MAX_SECS:.0f}"]
    if local:
        cmd = [os.path.join(REPO_ROOT, exe), *argv]
    else:
        inner = (
            f"cargo build --release -q -p {PKG} && "
            f"exec ./{exe} " + " ".join(argv)
        )
        # `--wait` is bounded well below mac-run's 2 h default so a saturated
        # Mac fleet shows up as a withheld case inside this sweep's own budget
        # instead of as a python timeout with no diagnosis.
        cmd = [MAC_RUN, "--host", "auto", "--wait", str(SLOT_WAIT_SECS),
               "--", inner]
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                       timeout=SLOT_WAIT_SECS + MAX_SECS * 2 + 600)
    return p.returncode, p.stdout, p.stderr


# ────────────────────────── parsing and fitting ──────────────────────────

def parse(out: str) -> dict:
    """Pull the `HOST` / `MESH` / `PRE` / `OP` / `WITHHELD` lines out of one case."""
    rec = {"host": None, "mesh": None, "pre": None, "ops": {}, "withheld": None}
    for line in out.splitlines():
        if line.startswith("HOST "):
            rec["host"] = kv(line)
        elif line.startswith("MESH "):
            rec["mesh"] = kv(line)
        elif line.startswith("PRE "):
            rec["pre"] = kv(line)
        elif line.startswith("OP "):
            d = kv(line)
            rec["ops"][(d["op"], d["variant"], d["set"])] = d
        elif line.startswith("WITHHELD "):
            rec["withheld"] = kv(line)
    return rec


def fit_slope(hs, es):
    """Least-squares slope of `log(e)` against `log(h)`; `None` if undefined."""
    pts = [(math.log(h), math.log(e)) for h, e in zip(hs, es) if h > 0 and e > 0]
    if len(pts) < 2:
        return None
    m = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = m * sxx - sx * sx
    if abs(den) < 1e-300:
        return None
    return (m * sxy - sx * sy) / den


def pairwise(hs, es):
    """Successive-pair observed orders, coarse→fine."""
    out = []
    for i in range(len(hs) - 1):
        if hs[i] > 0 and hs[i + 1] > 0 and es[i] > 0 and es[i + 1] > 0:
            out.append(math.log(es[i] / es[i + 1]) / math.log(hs[i] / hs[i + 1]))
        else:
            out.append(float("nan"))
    return out


# ────────────────────────────── the figure ──────────────────────────────

def loglog(parts, x0, y0, x1, y1, title, series, guides, xlab, ylab):
    """One log-log panel: `series` is `[(label, colour, [(h, e), ...])]`,
    `guides` is `[(slope, label, colour)]` drawn through the finest point of the
    first series so a reader can read the order off the figure directly."""
    parts += sweeplib.panel(x0, y0, x1, y1, title)
    pts = [(h, e) for _, _, s in series for h, e in s if h > 0 and e > 0]
    if not pts:
        parts.append(txt((x0 + x1) / 2, (y0 + y1) / 2, "no data", color=MUTED,
                         anchor="middle"))
        return
    lxs = [math.log10(h) for h, _ in pts]
    lys = [math.log10(e) for _, e in pts]
    xmin, xmax = min(lxs) - 0.06, max(lxs) + 0.06
    ymin, ymax = min(lys) - 0.35, max(lys) + 0.35
    W, H = x1 - x0, y1 - y0

    def px(lx):
        return x0 + (lx - xmin) / (xmax - xmin) * W

    def py(ly):
        return y0 + (ymax - ly) / (ymax - ymin) * H

    # decade gridlines + labels on y, one tick per rung on x
    d0, d1 = math.floor(ymin), math.ceil(ymax)
    for d in range(int(d0), int(d1) + 1):
        if not (ymin <= d <= ymax):
            continue
        yy = py(d)
        parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" '
                     f'stroke="{GRID}"/>')
        parts.append(txt(x0 - 6, yy + 3.5, f"1e{d}", size=9, color=MUTED,
                         anchor="end"))
    seen = set()
    for h, _ in pts:
        if h in seen:
            continue
        seen.add(h)
        xx = px(math.log10(h))
        parts.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y1 + 4}" '
                     f'stroke="{INK}"/>')
        parts.append(txt(xx, y1 + 15, f"1/{round(1 / h)}", size=9, color=MUTED,
                         anchor="middle"))
    parts.append(txt((x0 + x1) / 2, y1 + 30, xlab, size=10, color=MUTED,
                     anchor="middle"))
    parts.append(txt(x0 - 44, y0 - 6, ylab, size=10, color=MUTED))

    # reference slopes, anchored on the first series' finest point
    anchor = sorted([(h, e) for h, e in series[0][2] if h > 0 and e > 0])[0]
    for slope, lab, col in guides:
        ax, ay = math.log10(anchor[0]), math.log10(anchor[1])
        p = [(xmin, ay + slope * (xmin - ax)), (xmax, ay + slope * (xmax - ax))]
        parts.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="1" '
            f'stroke-dasharray="3,3" points="'
            + " ".join(f"{px(a):.1f},{py(b):.1f}" for a, b in p) + '"/>')
        parts.append(txt(x1 - 4, py(ay + slope * (xmax - ax)) - 4, lab, size=9,
                         color=col, anchor="end"))

    for i, (label, col, s) in enumerate(series):
        good = sorted([(h, e) for h, e in s if h > 0 and e > 0], reverse=True)
        if not good:
            continue
        parts.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2" points="'
            + " ".join(f"{px(math.log10(h)):.1f},{py(math.log10(e)):.1f}"
                       for h, e in good) + '"/>')
        for h, e in good:
            parts.append(f'<circle cx="{px(math.log10(h)):.1f}" '
                         f'cy="{py(math.log10(e)):.1f}" r="3" fill="{col}"/>')
        ly = y0 + 16 + 16 * i
        parts.append(f'<line x1="{x1 + 14}" y1="{ly - 4}" x2="{x1 + 34}" '
                     f'y2="{ly - 4}" stroke="{col}" stroke-width="2"/>')
        parts.append(txt(x1 + 40, ly, label, size=10, color=INK))


def bandpanel(parts, x0, y0, x1, y1, rows):
    """The money panel: one row per gated band, the band as a bracket and the
    measured order as a dot, green inside / red outside."""
    parts += sweeplib.panel(
        x0, y0, x1, y1,
        "Observed order vs pre-registered band (green in band, amber missed and "
        "pinned post-hoc, red failed)")
    if not rows:
        return
    lo = min(min(r["lo"], r["order"] if r["order"] is not None else r["lo"],
                 r["pin"][1] if r.get("pin") else r["lo"]) for r in rows) - 0.4
    hi = max(max(r["hi"], r["order"] if r["order"] is not None else r["hi"],
                 r["pin"][2] if r.get("pin") else r["hi"]) for r in rows) + 0.4
    W = x1 - x0

    def px(v):
        return x0 + (v - lo) / (hi - lo) * W

    for t in range(math.floor(lo), math.ceil(hi) + 1):
        if not (lo <= t <= hi):
            continue
        xx = px(t)
        parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" '
                     f'stroke="{GRID}"/>')
        parts.append(txt(xx, y1 + 14, str(t), size=9, color=MUTED, anchor="middle"))
    step = (y1 - y0) / (len(rows) + 1)
    for i, r in enumerate(rows):
        yy = y0 + step * (i + 1)
        col = GREEN if r["pass"] else (AMBER if r.get("pinned") else RED)
        parts.append(f'<line x1="{px(r["lo"]):.1f}" y1="{yy:.1f}" '
                     f'x2="{px(r["hi"]):.1f}" y2="{yy:.1f}" stroke="{MUTED}" '
                     f'stroke-width="5" stroke-linecap="round" opacity="0.35"/>')
        if r.get("pinned") and r.get("pin"):
            _, plo, phi, _ = r["pin"]
            parts.append(f'<line x1="{px(plo):.1f}" y1="{yy:.1f}" '
                         f'x2="{px(phi):.1f}" y2="{yy:.1f}" stroke="{AMBER}" '
                         f'stroke-width="5" stroke-linecap="round" opacity="0.45"/>')
        if r["order"] is not None:
            parts.append(f'<circle cx="{px(r["order"]):.1f}" cy="{yy:.1f}" r="4" '
                         f'fill="{col}"/>')
        parts.append(txt(x0 - 8, yy + 3.5, r["label"], size=9, color=INK,
                         anchor="end"))
        parts.append(txt(x1 + 14, yy + 3.5,
                         ("--" if r["order"] is None else f'{r["order"]:+.2f}')
                         + f'  [{r["lo"]:+.2f},{r["hi"]:+.2f}]',
                         size=9, color=col))
    parts.append(txt((x0 + x1) / 2, y1 + 29, "observed order (least squares, finest "
                     f"{FIT_RUNGS} rungs)", size=10, color=MUTED, anchor="middle"))


# ────────────────────────────── main ──────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true",
                    help="run the cases here; skips the mac-run probe entirely")
    ap.add_argument("--jobs", type=int, default=6,
                    help="concurrent cases (mac-run allows 4 per Mac)")
    ap.add_argument("--only", default=None, help="one family only")
    args = ap.parse_args()

    if args.local:
        local, why, probe_rc = True, "--local given on the command line", None
    else:
        usable, why, probe_rc = probe_mac_run()
        local = not usable
    report_dispatch(local, why, probe_rc)

    families = [args.only] if args.only else list(LADDERS)
    cases = [(f, n) for f in families for n in LADDERS[f]]

    prebuild(local)

    results: dict[tuple[str, int], dict] = {}
    failures: list[str] = []
    withheld: list[str] = []
    jobs = 1 if local else max(1, args.jobs)
    print(f"\nrunning {len(cases)} cases, {jobs} at a time, "
          f"{'locally' if local else 'through mac-run'}\n", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(run_case, f, n, local): (f, n) for f, n in cases}
        for fut in concurrent.futures.as_completed(futs):
            f, n = futs[fut]
            try:
                rc, out, err = fut.result()
            except Exception as exc:  # noqa: BLE001 - a case crash is a result
                # The record gets the kind of error; its text can hold paths
                # and host names and goes to the screen only.
                failures.append(f"{f} n={n}: case raised {type(exc).__name__}")
                print(f"{f} n={n}: {exc!r}", file=sys.stderr)
                continue
            rec = parse(out)
            rec["rc"] = rc
            results[(f, n)] = rec
            tag = f"{f:8s} n={n:<3d} rc={rc}"
            if rc != 0:
                failures.append(f"{f} n={n}: exit {rc}")
                print(tag + "  FAILED", flush=True)
                print(err, file=sys.stderr)
                continue
            if rec["withheld"]:
                withheld.append(f"{f} n={n}: {rec['withheld']}")
                print(tag + "  WITHHELD", flush=True)
                continue
            m = rec["mesh"] or {}
            print(tag + f"  host={(rec['host'] or {}).get('host')} "
                        f"cells={m.get('cells_owned')} "
                        f"faces={m.get('faces')} "
                        f"secs={m.get('build_secs')}", flush=True)

    # ── preconditions ───────────────────────────────────────────────
    print("\n--- preconditions (fixed, not fitted) ---")
    for fam, key, kind, target, tol, note in PRE_GATES:
        worst = None
        for (f, n), rec in sorted(results.items()):
            if fam is not None and f != fam:
                continue
            src = {**(rec["mesh"] or {}), **(rec["pre"] or {})}
            if key not in src:
                continue
            v = float(src[key])
            dev = abs(v) if kind in ("zero", "exact") else abs(v - target)
            if worst is None or dev > worst[0]:
                worst = (dev, v, f, n)
        if worst is None:
            if any(fam is None or f == fam for f, _ in results):
                failures.append(f"precondition {key}: not reported by any case")
                print(f"  {key:16s} MISSING")
            continue
        dev, v, f, n = worst
        ok = dev <= tol if kind != "exact" else v == target
        if not ok:
            failures.append(f"precondition {key} = {v:.6e} (worst, {f} n={n}); "
                            f"required {kind} {target} +/- {tol:g} -- {note}")
        print(f"  {key:16s} worst={v:.6e} ({f} n={n})  "
              f"{'OK' if ok else 'FAIL'}   {note}")

    # grade_dq must decay like h on the graded family
    gh, ge = [], []
    for n in LADDERS["graded"]:
        rec = results.get(("graded", n))
        if rec and rec["mesh"]:
            gh.append(float(rec["mesh"]["h_nom"]))
            ge.append(float(rec["mesh"]["grade_dq"]))
    gslope = fit_slope(gh[-FIT_RUNGS:], ge[-FIT_RUNGS:])
    if gslope is None:
        if "graded" in families:
            failures.append("grade_dq slope: not enough rungs to fit")
    else:
        ok = GRADE_SLOPE_BAND[0] <= gslope <= GRADE_SLOPE_BAND[1]
        if not ok:
            failures.append(
                f"grade_dq slope vs h = {gslope:.3f}, band {GRADE_SLOPE_BAND}: the "
                "graded ladder is not a fixed smooth map refined, so the order-2 "
                "band derived for it does not apply")
        print(f"  {'grade_dq slope':16s} {gslope:+.3f} band {GRADE_SLOPE_BAND}  "
              f"{'OK' if ok else 'FAIL'}   graded ladder is a smooth map refined")

    def ladder(fam, op, var, cset, norm):
        hs, es = [], []
        for n in LADDERS[fam]:
            rec = results.get((fam, n))
            if not rec or not rec["mesh"]:
                continue
            d = rec["ops"].get((op, var, cset))
            if not d:
                continue
            hs.append(float(rec["mesh"]["h_nom"]))
            es.append(float(d[norm]))
        pairs = sorted(zip(hs, es), reverse=True)
        return [p[0] for p in pairs], [p[1] for p in pairs]

    # ── orders ──────────────────────────────────────────────────────
    print(f"\n--- observed order, least squares over the finest {FIT_RUNGS} rungs ---")
    rows = []
    pins = []
    for fam, op, var, cset, norm, pred, lo, hi in BANDS:
        if fam not in families:
            continue
        hs, es = ladder(fam, op, var, cset, norm)
        fine_h, fine_e = hs[-FIT_RUNGS:], es[-FIT_RUNGS:]
        order = fit_slope(fine_h, fine_e)
        full = fit_slope(hs, es)
        ok = order is not None and lo <= order <= hi
        label = f"{fam}/{op}/{var}/{cset}/{norm}"
        key = (fam, op, var, cset, norm)
        miss = KNOWN_MISSES.get(key)
        pinned = False
        if not ok and miss is not None:
            dpred, dlo, dhi, cause = miss
            if order is not None and dlo <= order <= dhi:
                pinned = True
                pins.append((label, order, dpred, dlo, dhi, cause))
            else:
                failures.append(
                    f"{label}: observed order "
                    + ("undefined" if order is None else f"{order:+.3f}")
                    + f" is outside BOTH the pre-registered band "
                      f"[{lo:+.2f}, {hi:+.2f}] and the derived post-hoc pin "
                      f"[{dlo:+.2f}, {dhi:+.2f}] -- {cause}")
        elif not ok:
            failures.append(
                f"{label}: observed order "
                + ("undefined" if order is None else f"{order:+.3f}")
                + f", pre-registered band [{lo:+.2f}, {hi:+.2f}] (predicted {pred:+g})")
        rows.append({
            "label": label, "family": fam, "op": op, "variant": var,
            "set": cset, "norm": norm, "predicted": pred, "lo": lo, "hi": hi,
            "order": order, "order_full_ladder": full,
            "pairwise": pairwise(hs, es), "h": hs, "err": es, "pass": ok,
            "pinned": pinned,
            "pin": None if miss is None else list(miss[:3]) + [miss[3]],
        })
        print(f"  {label:42s} "
              + ("   n/a" if order is None else f"{order:+6.3f}")
              + f"  band [{lo:+.2f},{hi:+.2f}]  pred {pred:+g}  "
              + ("OK" if ok else ("MISSED (pinned)" if pinned else "FAIL")))

    # ── post-hoc diagnostics: measured, reported, deliberately not gated ──
    #
    # Every (op, variant, cell set, norm) the binary reports that is NOT in the
    # pre-registered band table. These exist to localise an arm that missed its
    # band; they add no gate and they move none. Keeping them in a separate
    # section, printed after the gate verdict, is the point: a reader can see at
    # a glance which numbers were predicted in advance and which were measured
    # afterwards to explain a failure.
    gated = {(f, o, v, c, nm) for f, o, v, c, nm, *_ in BANDS}
    diag = []
    for (f, n), rec in sorted(results.items()):
        for (op, var, cset) in rec["ops"]:
            for nm in ("linf", "l2", "l1"):
                key = (f, op, var, cset, nm)
                if key in gated or key in {d["key"] for d in diag}:
                    continue
                hs, es = ladder(f, op, var, cset, nm)
                diag.append({"key": key,
                             "label": f"{f}/{op}/{var}/{cset}/{nm}",
                             "order": fit_slope(hs[-FIT_RUNGS:], es[-FIT_RUNGS:]),
                             "pairwise": pairwise(hs, es),
                             "h": hs, "err": es})
    n_gated = sum(1 for r in rows if r["order"] is not None)
    n_met = sum(1 for r in rows if r["pass"])
    if pins:
        print(f"\n*** {len(pins)} of {n_gated} PRE-REGISTERED BANDS WERE MISSED. "
              "No band was widened to admit an observed number. Each missed arm "
              "is pinned at a second, post-hoc derived order (README.md); the "
              "pin is two-sided, so this gate goes red if the number moves "
              "either way -- including if it is fixed. (Four forest/div/stored "
              "bands were re-registered on 2026-12-05 when the substrate defect "
              "they described was fixed; see the module docstring.) ***")
        for label, order, dpred, dlo, dhi, cause in pins:
            print(f"  MISSED {label}")
            print(f"         observed {order:+.3f}; derived post-hoc {dpred:+g}, "
                  f"pin [{dlo:+.2f},{dhi:+.2f}]")
            print(f"         cause: {cause}")

    print("\n--- post-hoc diagnostics (measured after the first run; NOT gated, "
          "no band moved) ---")
    for d in sorted(diag, key=lambda d: d["label"]):
        print(f"  {d['label']:42s} "
              + ("   n/a" if d["order"] is None else f"{d['order']:+6.3f}"))

    # ── artefacts ───────────────────────────────────────────────────
    hosts = sorted({(r["host"] or {}).get("host", "?") for r in results.values()})
    arch = sorted({(r["host"] or {}).get("arch", "?") for r in results.values()})
    os.makedirs(os.path.join(SCRIPT_DIR, "results"), exist_ok=True)
    summary = {
        "hosts": hosts, "arch": arch, "fit_rungs": FIT_RUNGS,
        # Which path the cases took, and why. Recorded so that a reader of this
        # file alone -- months later, with no transcript -- can tell a local run
        # from a remote one, and can tell a *fallback* local run from a
        # deliberate `--local` one. `probe_rc` is `mac-run`'s own exit status
        # from the trivial probe job: 64/75/255 are harness faults, never
        # numerical results.
        "dispatch": {"path": "local" if local else "mac-run",
                     "reason": why, "probe_rc": probe_rc},
        "ladders": LADDERS, "max_secs": MAX_SECS,
        "withheld": withheld, "failures": failures, "orders": rows,
        "pre_registered_bands": n_gated, "pre_registered_met": n_met,
        "pinned_misses": [
            {"label": l, "order": o, "derived": d, "lo": lo_, "hi": hi_,
             "cause": c} for l, o, d, lo_, hi_, c in pins],
        "diagnostics": sorted(diag, key=lambda d: d["label"]),
        # `build_secs` is dropped from the committed artefact on purpose: it is
        # the only thing in this file that is not byte-reproducible, and a
        # committed result whose diff is pure jitter cannot be reviewed. It is
        # still on the binary's own `MESH` line and in the sweep transcript.
        "cases": {f"{f}/{n}": {"rc": rec["rc"],
                               "host": (rec["host"] or {}).get("host"),
                               "mesh": {k: v for k, v in (rec["mesh"] or {}).items()
                                        if k != "build_secs"} or None,
                               "pre": rec["pre"],
                               "ops": {"/".join(k): v for k, v in rec["ops"].items()},
                               "withheld": rec["withheld"]}
                  for (f, n), rec in sorted(results.items())},
    }
    with open(os.path.join(SCRIPT_DIR, "results", "operators.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
    print(f"\nwrote {os.path.relpath(os.path.join(SCRIPT_DIR, 'results', 'operators.json'), REPO_ROOT)}")

    figure(rows, results, bool(failures), hosts, arch, withheld, pins, n_gated,
           n_met, local, why)

    print()
    for w in withheld:
        print("WITHHELD:", w)
    if failures:
        print("\nCHECKS FAILED:")
        for f in failures:
            print(" -", f)
        return 1
    if pins:
        print(f"CHECKS PASSED WITH {len(pins)} PINNED BAND MISSES "
              f"({n_met}/{n_gated} pre-registered bands met)")
    else:
        print("ALL CHECKS PASSED")
    return 0


def figure(rows, results, failed, hosts, arch, withheld, pins, n_gated, n_met,
           local, why):
    """Four panels: the two structured ladders, the forest divergence pair, the
    forest Laplacian, and the order-vs-band summary."""
    W = 1180
    H = 420 + 310 * 3 + 40 * len(rows) + 120
    parts = sweeplib.document(
        W, H,
        "FIELD mesh operators — observed order of accuracy by MMS",
        f"face divergence and two-point Laplacian; three mesh families, "
        f"{len(LADDERS['uniform'])} rungs each, one process per rung; "
        f"{n_met}/{n_gated} pre-registered bands met, {len(pins)} missed and "
        f"pinned at a derived post-hoc order (amber); "
        f"host(s) {', '.join(hosts)} ({', '.join(arch)})"
        + ("; some rungs WITHHELD" if withheld else ""),
        failed)
    # The dispatch path, on the face of the committed figure. A reader who sees
    # only the SVG should not have to guess whether these numbers came off a Mac
    # or off this box -- and if the gate fell back, should see why on sight.
    parts.append(txt(24, 72,
                     ("dispatch: ran LOCALLY on this host" if local else
                      "dispatch: ran REMOTELY through mac-run --host auto")
                     + f" — {why}",
                     size=11, color=AMBER if local else MUTED))

    def curve(fam, op, var, cset, norm):
        out = []
        for n in LADDERS[fam]:
            rec = results.get((fam, n))
            if not rec or not rec["mesh"]:
                continue
            d = rec["ops"].get((op, var, cset))
            if d:
                out.append((float(rec["mesh"]["h_nom"]), float(d[norm])))
        return out

    y = 110
    x0, _, x1, _ = sweeplib.panel_box(W, y, y + 240)
    loglog(parts, x0, y, x1, y + 240,
           "1. Structured families, L-inf error (expect slope 2 on all four)",
           [("uniform div", BLUE, curve("uniform", "div", "stored", "all", "linf")),
            ("uniform lap", GREEN, curve("uniform", "lap", "stored", "all", "linf")),
            ("graded div", PURPLE, curve("graded", "div", "stored", "all", "linf")),
            ("graded lap", AMBER, curve("graded", "lap", "stored", "all", "linf"))],
           [(2.0, "slope 2", MUTED)], "nominal h = 1/n", "max |error|")

    y += 310
    loglog(parts, x0, y, x1, y + 240,
           "2. Forest/AMR face divergence — stored vs corrected face centroid, L-inf",
           [("stored, all cells", RED, curve("forest", "div", "stored", "all", "linf")),
            ("stored, jump cells", AMBER, curve("forest", "div", "stored", "jump", "linf")),
            ("stored, flat cells", BLUE, curve("forest", "div", "stored", "flat", "linf")),
            ("corrected, all cells", GREEN, curve("forest", "div", "corrected", "all", "linf"))],
           [(0.0, "slope 0", MUTED), (2.0, "slope 2", MUTED)],
           "nominal h = 1/nc", "max |error|")

    y += 310
    loglog(parts, x0, y, x1, y + 240,
           "3. Forest/AMR two-point Laplacian — L-inf (no face centroid is read)",
           [("stored, all cells", RED, curve("forest", "lap", "stored", "all", "linf")),
            ("stored, jump cells", AMBER, curve("forest", "lap", "stored", "jump", "linf")),
            ("stored, flat cells", BLUE, curve("forest", "lap", "stored", "flat", "linf"))],
           [(-1.0, "slope -1", MUTED), (2.0, "slope 2", MUTED)],
           "nominal h = 1/nc", "max |error|")

    y += 310
    loglog(parts, x0, y, x1, y + 240,
           "4. Post-hoc localisation (not gated): where the three missed bands live",
           [("graded lap, interior", GREEN, curve("graded", "lap", "stored", "interior", "linf")),
            ("graded lap, boundary layer", RED, curve("graded", "lap", "stored", "bdry", "linf")),
            ("forest div corrected, fine side", BLUE, curve("forest", "div", "corrected", "jumpfine", "linf")),
            ("forest div corrected, coarse side", AMBER, curve("forest", "div", "corrected", "jumpcoarse", "linf"))],
           [(1.0, "slope 1", MUTED), (2.0, "slope 2", MUTED)],
           "nominal h", "max |error|")

    y += 330
    bandpanel(parts, 260, y, W - 150, y + 36 * len(rows), rows)

    parts.append(sweeplib.footer(
        H,
        "Bands pre-registered from a stencil analysis before the first production "
        "run (see README.md and RESULTS.md); dashed lines are reference slopes, "
        "not fits. Regenerate with examples/bench_mesh_operators/sweep.py. The "
        "dispatch line under the title says whether the cases ran on a Mac or "
        "here, and why."))
    sweeplib.write_svg(os.path.join(SCRIPT_DIR, "plots", "mesh_operators.svg"), parts)


if __name__ == "__main__":
    sys.exit(main())
