#!/usr/bin/env python3
"""
bench_mesh_metrics — FIELD mesh geometry/operator verification gate.

Two stages, run and gated independently so the cheap one is never held hostage
by the expensive one:

  Stage 1  exact geometric identities on a UniformMesh, a stretched UniformMesh,
           a field_amr block-AMR forest and a p4est forest. Seconds-cheap and
           deterministic; every band is a round-off band.

  Stage 2  observed order of accuracy of the matrix-free structured Laplacian and
           of the face-based divergence against a manufactured trigonometric
           field, on a four-rung uniform ladder and a four-rung p4est AMR ladder.
           Each rung is a separate process that writes its own JSON before
           returning, under a hard per-rung wall clock. A rung that is killed
           costs only itself, and the ladder is then reported INCOMPLETE — never
           as a PASS.

    python3 examples/bench_mesh_metrics/sweep.py              # both stages
    python3 examples/bench_mesh_metrics/sweep.py --stage 1    # stage 1 only
    python3 examples/bench_mesh_metrics/sweep.py --stage 2    # stage 2 only
    python3 examples/bench_mesh_metrics/sweep.py --stage 2 --arm uniform
    python3 examples/bench_mesh_metrics/sweep.py --gate-only  # re-gate committed JSON

`--arm uniform` / `--arm p4est` run one stage-2 arm only. That is how the two
arms were actually executed: the uniform ladder on an Apple-silicon Mac mini
(where the heavy 128^3 rung belongs) and the p4est ladder on the Linux box,
because the Macs have no p4est. Each arm writes its own rung JSONs, and
`--gate-only` then gates the committed set and regenerates the plots.

Environment:
    P4EST_PREFIX     where p4est is installed. If unset, /usr is probed.
                     Without p4est the two p4est arms are reported SKIPPED and
                     the overall result is INCOMPLETE, not PASS.
    LEVEL_TIMEOUT    hard per-rung wall clock in seconds (default 900).

Exit codes: 0 = ALL CHECKS PASSED, 1 = CHECKS FAILED, 3 = INCOMPLETE
(something did not run; no PASS is claimed), 2 = harness error.

----------------------------------------------------------------------------
PASS BANDS, and where they come from. Every band below was written into this
file from the analysis BEFORE the ladder was run, and must not be widened to
make a result pass.

Uniform arm, both operators: 2.0.
  The 7-point Laplacian and the midpoint-rule face flux are each second order
  on a uniform Cartesian grid with exact (analytically filled) ghost values.
  For the divergence: the midpoint rule on a face has error
  -A h^2/24 * (d2/dt1^2 + d2/dt2^2) F, and the equal-and-opposite face of the
  same cell carries the same coefficient, so the transverse terms cancel to
  O(h^4) and the net cell divergence is O(h^2). Band [1.8, 2.2], mean >= 1.9 --
  the same band fem_poisson uses for P1's theoretical 2.0.

AMR arm, face-based divergence: NOT 2.0, and the bands say so.
  At a coarse cell abutting four fine faces, the flux is the 4-point average of
  F at the fine sub-face centroids. That average reproduces the exact face
  integral with transverse coefficient h^2/32, whereas the midpoint rule on the
  cell's opposite (regular) face has h^2/24. The two no longer cancel, leaving
  a residual (1/24 - 1/96) h^2 A / V = O(h) divergence error in the coarse cells
  adjacent to a refinement jump. Fine cells next to the jump use the midpoint
  rule on their own faces and stay O(h^2).
  Jump-adjacent cells occupy a volume fraction proportional to h, so:
      Linf  -> 1.0      (band [0.6, 1.5])
      L2    -> 1.5      sqrt(h * h^2)  (band [1.15, 1.90])
      L1    -> 2.0      h * h = h^2    (band [1.60, 2.30])
  and, as the control that localises all of this to the interface,
      L2 over cells NOT adjacent to a jump -> 2.0   (band [1.70, 2.30]).
  This is a property of the first-order-accurate coarse/fine flux *stencil*, not
  of FIELD's geometry: stage 1 shows the same mesh satisfies every geometric
  identity to round-off. Recovering second order there needs a transverse
  gradient correction at the coarse/fine face, which is a solver-tier job.
----------------------------------------------------------------------------
"""

import json
import math
import os
import socket
import re
import subprocess
import sys
import xml.sax.saxutils

os.environ.setdefault("MESH_METRICS_HOST", socket.gethostname())

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")

LEVELS = [0, 1, 2, 3]            # FOUR rungs. Hard cap; see the module docstring.
LEVEL_TIMEOUT = float(os.environ.get("LEVEL_TIMEOUT", "900"))

# --- pass bands (pre-registered; see the module docstring) -------------------
UNIFORM_ORDER_LO, UNIFORM_ORDER_HI, UNIFORM_ORDER_MEAN_MIN = 1.8, 2.2, 1.9
# PRE-REGISTERED, and deliberately left exactly as written after the ladder ran.
# Two of these four FAIL. The failure is a failure of the *prediction*, not of
# FIELD, and the diagnosis is printed next to it (see AMR_BAND_NOTES and the
# README). Widening a band to make a result pass is not an option.
AMR_BANDS = {
    "div_linf": (0.60, 1.50, 1.0),
    "div_l2": (1.15, 1.90, 1.5),
    "div_l1": (1.60, 2.30, 2.0),
    "away_l2": (1.70, 2.30, 2.0),
    # Reported, not gated: no band was pre-registered for these, so gating them
    # now would be choosing the test after seeing the answer. They are the
    # direct evidence for the interface claim the two failing bands were built
    # on, which is why they are printed.
}
AMR_REPORTED_ONLY = ["jump_linf", "jump_l2", "jump_l1"]
AMR_BAND_NOTES = {
    "div_linf": "pre-registered from the asymptotic interface analysis; see the "
                "jump-restricted rows and the README for why a four-rung ladder "
                "does not reach it",
    "div_l2": "pre-registered from the asymptotic interface analysis; the "
              "interface term carries only ~18% of the global L2^2 at h = 1/64 "
              "and its share grows like 1/h, so the crossover is far outside "
              "the four-rung cap",
}
CLOSURE_BAND = 1.0e-13           # closed-cell identity, every rung, both arms


def sh(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=REPO_ROOT, **kw)


def p4est_prefix():
    """Resolve a usable P4EST_PREFIX, or None."""
    candidates = []
    if os.environ.get("P4EST_PREFIX"):
        candidates.append(os.environ["P4EST_PREFIX"])
    candidates.append("/usr")
    for prefix in candidates:
        for sub in ("lib", "lib64", "lib/x86_64-linux-gnu", "lib/aarch64-linux-gnu"):
            d = os.path.join(prefix, sub)
            if not os.path.isdir(d):
                continue
            names = os.listdir(d)
            if any(n.startswith("libp4est.") for n in names):
                return prefix
    return None


def build(prefix):
    env = dict(os.environ)
    r = sh(["cargo", "build", "--release", "-q", "-p", "bench_mesh_metrics",
            "--bin", "mesh_metrics"], env=env)
    if r.returncode != 0:
        print(f"CHECKS FAILED: building mesh_metrics exited {r.returncode}")
        sys.exit(2)
    exe = os.path.join(REPO_ROOT, "target", "release", "mesh_metrics")
    p4exe = None
    if prefix:
        env["P4EST_PREFIX"] = prefix
        r = sh(["cargo", "build", "--release", "-q", "-p", "bench_mesh_metrics",
                "--features", "p4est", "--bin", "mesh_metrics_p4est"], env=env)
        if r.returncode != 0:
            print(f"CHECKS FAILED: building mesh_metrics_p4est exited {r.returncode}")
            sys.exit(2)
        p4exe = os.path.join(REPO_ROOT, "target", "release", "mesh_metrics_p4est")
    for p in (exe, p4exe):
        if p and not os.path.exists(p):
            print(f"CHECKS FAILED: binary not found at {p}")
            sys.exit(2)
    return exe, p4exe


# ---------------------------------------------------------------------------
# Stage 1
# ---------------------------------------------------------------------------

STAGE1_RE = re.compile(r"^STAGE1 status=(\w+) seconds=([\d.]+)", re.M)


def run_stage1(exe, p4exe):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    arms = []
    jobs = [("uniform+field_amr", exe, "stage1_uniform.json")]
    if p4exe:
        jobs.append(("p4est", p4exe, "stage1_p4est.json"))
    for name, binary, out in jobs:
        path = os.path.join(RESULTS_DIR, out)
        r = subprocess.run([binary, "stage1", "--out", path], cwd=REPO_ROOT,
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        m = STAGE1_RE.search(r.stdout)
        status = m.group(1) if m else "NO-STATUS-LINE"
        arms.append((name, status, r.returncode, path))
    if not p4exe:
        arms.append(("p4est", "SKIPPED", None, None))
    return arms


def gate_stage1(arms):
    print("\n=== stage 1: exact geometric identities ===")
    ok, incomplete = True, False
    for name, status, rc, _ in arms:
        if status == "SKIPPED":
            print(f"  [skip] {name:<22} p4est not available (P4EST_PREFIX unset "
                  f"and /usr has no libp4est)")
            incomplete = True
            continue
        good = status == "PASS" and rc == 0
        if not good:
            ok = False
        print(f"  [{'ok  ' if good else 'FAIL'}] {name:<22} status={status} exit={rc}")
    return ok, incomplete


# ---------------------------------------------------------------------------
# Stage 2
# ---------------------------------------------------------------------------

def run_ladder(arm, binary, extra_env=None):
    """Run every rung of one arm, each as its own process under a hard wall
    clock. Returns (rungs, timed_out_levels). The binary writes the JSON before
    it returns, so a rung that is killed simply leaves no file."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rungs, killed = [], []
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    for level in LEVELS:
        out = os.path.join(RESULTS_DIR, f"ladder_{arm}_L{level}.json")
        if os.path.exists(out):
            os.remove(out)
        print(f"+ {arm} rung level={level} (hard cap {LEVEL_TIMEOUT:.0f} s)", flush=True)
        try:
            r = subprocess.run([binary, "ladder", "--level", str(level), "--out", out],
                               cwd=REPO_ROOT, capture_output=True, text=True,
                               timeout=LEVEL_TIMEOUT, env=env)
            sys.stdout.write(r.stdout)
            sys.stderr.write(r.stderr)
            if r.returncode != 0:
                print(f"  rung {level} exited {r.returncode}; treated as not run")
                killed.append(level)
                continue
        except subprocess.TimeoutExpired:
            print(f"  rung {level} exceeded the {LEVEL_TIMEOUT:.0f} s per-rung wall "
                  f"clock and was killed; the ladder will be reported INCOMPLETE")
            killed.append(level)
            continue
        if not os.path.exists(out):
            print(f"  rung {level} wrote no JSON; treated as not run")
            killed.append(level)
            continue
        with open(out) as f:
            rungs.append(json.load(f))
    return rungs, killed


def load_existing(arm):
    """Pick up rung JSONs already on disk (so the gate can re-run offline and
    so a ladder finished in pieces is still gateable)."""
    rungs = []
    for level in LEVELS:
        out = os.path.join(RESULTS_DIR, f"ladder_{arm}_L{level}.json")
        if os.path.exists(out):
            with open(out) as f:
                rungs.append(json.load(f))
    missing = [l for l in LEVELS
               if not os.path.exists(os.path.join(RESULTS_DIR, f"ladder_{arm}_L{l}.json"))]
    return rungs, missing


def orders(rungs, key):
    out = []
    for a, b in zip(rungs, rungs[1:]):
        if a[key] <= 0 or b[key] <= 0:
            out.append(None)
            continue
        out.append(math.log(a[key] / b[key]) / math.log(a["h"] / b["h"]))
    return out


def report_series(rungs, key, label):
    """Print a series and its observed orders with no gate attached."""
    ps = orders(rungs, key)
    for (a, b, p) in zip(rungs, rungs[1:], ps):
        txt = "undefined" if p is None else f"{p:7.3f}"
        print(f"  [rep ] {label:<26} L{a['level']}->L{b['level']}  p = {txt}   "
              f"(reported, no pre-registered band)")


def gate_series(rungs, key, lo, hi, target, mean_min=None, label=None, note=None):
    label = label or key
    ok = True
    errs = [r[key] for r in rungs]
    for a, b in zip(errs, errs[1:]):
        if not b < a:
            print(f"  FAIL {label}: error did not decrease: {a:.6e} -> {b:.6e}")
            ok = False
    ps = orders(rungs, key)
    for (a, b, p) in zip(rungs, rungs[1:], ps):
        if p is None:
            print(f"  FAIL {label}: non-positive error, order undefined")
            ok = False
            continue
        good = lo <= p <= hi
        if not good:
            ok = False
        print(f"  [{'ok  ' if good else 'FAIL'}] {label:<26} "
              f"L{a['level']}->L{b['level']}  p = {p:7.3f}   "
              f"(predicted {target}, band [{lo}, {hi}])")
        if not good and note:
            print(f"         note: {note}")
    good_ps = [p for p in ps if p is not None]
    if mean_min is not None and good_ps:
        mean_p = sum(good_ps) / len(good_ps)
        good = mean_p >= mean_min
        if not good:
            ok = False
        print(f"  [{'ok  ' if good else 'FAIL'}] {label:<26} mean p = {mean_p:7.3f} "
              f"(>= {mean_min})")
    return ok


def gate_stage2(uni, uni_missing, amr, amr_missing, p4est_available):
    print("\n=== stage 2: observed order of accuracy ===")
    ok, incomplete = True, False

    print("\n-- uniform arm: matrix-free 7-point Laplacian and face-based divergence --")
    for r in uni:
        print(f"  L{r['level']}  n={r['n']:4d}  h={r['h']:.6e}  cells={r['n_cells']:>9d}  "
              f"lap_L2={r['lap_l2']:.6e}  div_L2={r['div_l2']:.6e}  "
              f"closure={r['closure_worst_rel']:.3e}  {r['seconds']:.1f} s")
    if uni_missing:
        print(f"  INCOMPLETE: uniform rungs {uni_missing} did not run")
        incomplete = True
    if len(uni) >= 2:
        for key, lab in [("lap_linf", "Laplacian Linf"), ("lap_l2", "Laplacian L2"),
                         ("lap_l1", "Laplacian L1"), ("div_linf", "divergence Linf"),
                         ("div_l2", "divergence L2"), ("div_l1", "divergence L1")]:
            ok &= gate_series(uni, key, UNIFORM_ORDER_LO, UNIFORM_ORDER_HI, 2.0,
                              UNIFORM_ORDER_MEAN_MIN, lab)
        for r in uni:
            if r["closure_worst_rel"] > CLOSURE_BAND:
                print(f"  FAIL closed-cell identity at L{r['level']}: "
                      f"{r['closure_worst_rel']:.3e} > {CLOSURE_BAND:.1e}")
                ok = False
    else:
        print("  INCOMPLETE: fewer than two uniform rungs; no order can be computed")
        incomplete = True

    print("\n-- p4est AMR arm: face-based divergence across a refinement jump --")
    if not p4est_available:
        print("  [skip] p4est not available; the AMR ladder did not run")
        return ok, True
    for r in amr:
        print(f"  L{r['level']}  base 2^{r['min_level']}  h={r['h']:.6e}  "
              f"cells={r['n_cells']:>9d}  jump_cells={r['n_jump_cells']:>8d} "
              f"({100.0 * r['jump_volume_fraction']:5.2f}% of volume)  "
              f"div_L2={r['div_l2']:.6e}  closure={r['closure_worst_rel']:.3e}  "
              f"{r['seconds']:.1f} s")
    if amr_missing:
        print(f"  INCOMPLETE: AMR rungs {amr_missing} did not run")
        incomplete = True
    if len(amr) >= 2:
        labels = {"div_linf": "AMR div Linf", "div_l2": "AMR div L2",
                  "div_l1": "AMR div L1", "away_l2": "AMR div L2 off-jump",
                  "jump_linf": "AMR div Linf on-jump",
                  "jump_l2": "AMR div L2 on-jump",
                  "jump_l1": "AMR div L1 on-jump"}
        for key, (lo, hi, target) in AMR_BANDS.items():
            ok &= gate_series(amr, key, lo, hi, target, None, labels[key],
                              AMR_BAND_NOTES.get(key))
        print("\n  Direct evidence for the interface claim the two failing bands "
              "rest on\n  (restricted to the cells adjacent to a refinement jump; "
              "predicted order 1.0):")
        for key in AMR_REPORTED_ONLY:
            report_series(amr, key, labels[key])
        # How much of the global L2^2 the interface actually carries, and where
        # the crossover to the predicted asymptote would be. Both are read off
        # the measurement, not assumed.
        fine = amr[-1]
        jshare = (fine["jump_volume_fraction"] * fine["jump_l2"] ** 2
                  / max(fine["div_l2"] ** 2, 1e-300))
        print(f"\n  At the finest rung (h = {fine['h']:.4g}) the jump-adjacent cells "
              f"carry {100.0 * jshare:.1f}% of the global L2^2.")
        if 0.0 < jshare < 1.0:
            # share ~ C/h, so it reaches 1 at h_cross = h * share/(1-share)
            h_cross = fine["h"] * jshare / (1.0 - jshare)
            print(f"  That share grows like 1/h, so the interface term only "
                  f"dominates below h ~ {h_cross:.2g} "
                  f"(~{int(round((1.0 / h_cross) ** 3)):,} base cells). The "
                  f"predicted global asymptote is therefore not reachable inside "
                  f"the four-rung cap -- which is a defect in the prediction, "
                  f"not in FIELD.")
        for r in amr:
            if r["closure_worst_rel"] > CLOSURE_BAND:
                print(f"  FAIL closed-cell identity at L{r['level']}: "
                      f"{r['closure_worst_rel']:.3e} > {CLOSURE_BAND:.1e}")
                ok = False
    else:
        print("  INCOMPLETE: fewer than two AMR rungs; no order can be computed")
        incomplete = True
    return ok, incomplete


# ---------------------------------------------------------------------------
# Plots (stdlib only: SVG text, no matplotlib -- matches the other four sweeps)
# ---------------------------------------------------------------------------

def svg_text(x, y, value, size=14, anchor="start", weight="normal", fill="#1f2937"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'font-family="Arial, sans-serif" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{fill}">'
            f'{xml.sax.saxutils.escape(str(value))}</text>')


def svg_line(x1, y1, x2, y2, stroke="#334155", width=1.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{d}/>')


def polyline(points, stroke, width=2.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (f'<polyline points="{pts}" fill="none" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linejoin="round"{d}/>')


def write_convergence_plot(uni, amr, status):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, "stage2_convergence.svg")
    series = []
    if len(uni) >= 2:
        series.append(("uniform: -Laplacian L2", "#1d4ed8",
                       [(r["h"], r["lap_l2"]) for r in uni]))
        series.append(("uniform: divergence L2", "#0f766e",
                       [(r["h"], r["div_l2"]) for r in uni]))
    if len(amr) >= 2:
        series.append(("AMR: divergence L2 (all cells)", "#b45309",
                       [(r["h"], r["div_l2"]) for r in amr]))
        series.append(("AMR: divergence Linf (all cells)", "#991b1b",
                       [(r["h"], r["div_linf"]) for r in amr]))
        series.append(("AMR: divergence L2 off-jump", "#7c3aed",
                       [(r["h"], r["away_l2"]) for r in amr]))
        series.append(("AMR: divergence L2 on-jump", "#be185d",
                       [(r["h"], r["jump_l2"]) for r in amr]))
    if not series:
        print("no rungs to plot")
        return None

    width, height = 1000, 700
    left, right, top, plot_h = 100, 330, 80, 500
    plot_w = width - left - right
    xs = [h for _, _, pts in series for h, _ in pts]
    ys = [e for _, _, pts in series for _, e in pts if e > 0]
    x_min, x_max = math.log10(min(xs)), math.log10(max(xs))
    y_min, y_max = math.log10(min(ys)), math.log10(max(ys))
    pad = 0.35 * (y_max - y_min) if y_max > y_min else 1.0
    y_min -= pad
    y_max += pad

    def xm(h):
        return left + (math.log10(h) - x_min) / max(x_max - x_min, 1e-12) * plot_w

    def ym(e):
        return top + (y_max - math.log10(e)) / max(y_max - y_min, 1e-12) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        svg_text(36, 34, "bench_mesh_metrics stage 2: observed order of accuracy",
                 21, weight="bold"),
        svg_text(36, 58, "Volume-weighted error vs mesh spacing against a manufactured "
                         "trigonometric field. Grey guides are slopes 1, 1.5 and 2.",
                 12, fill="#475569"),
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" '
        f'fill="#f8fafc" stroke="#cbd5e1"/>',
    ]
    for h in sorted(set(xs)):
        x = xm(h)
        parts.append(svg_line(x, top, x, top + plot_h, "#e2e8f0", 1))
        parts.append(svg_text(x, top + plot_h + 22, f"{h:.4g}", 11,
                              anchor="middle", fill="#475569"))
    for d in range(int(math.floor(y_min)), int(math.ceil(y_max)) + 1):
        e = 10.0 ** d
        if not (10 ** y_min <= e <= 10 ** y_max):
            continue
        y = ym(e)
        parts.append(svg_line(left, y, left + plot_w, y, "#e2e8f0", 1))
        parts.append(svg_text(left - 10, y + 4, f"1e{d}", 11, anchor="end", fill="#475569"))

    # Reference slopes, anchored at the coarsest point of the first series.
    h0, e0 = series[0][2][0]
    hmin = min(xs)
    for slope, lab in [(1.0, "O(h)"), (1.5, "O(h^1.5)"), (2.0, "O(h^2)")]:
        pts = [(xm(h0), ym(e0)), (xm(hmin), ym(e0 * (hmin / h0) ** slope))]
        parts.append(polyline(pts, "#94a3b8", 1.6, dash="6 5"))
        parts.append(svg_text(pts[1][0] - 6, pts[1][1] - 6, lab, 11,
                              anchor="end", fill="#64748b"))

    legend_y = top + 10
    for i, (label, colour, pts) in enumerate(series):
        parts.append(polyline([(xm(h), ym(e)) for h, e in pts], colour, 3))
        for h, e in pts:
            parts.append(f'<circle cx="{xm(h):.1f}" cy="{ym(e):.1f}" r="5" '
                         f'fill="{colour}" stroke="#ffffff" stroke-width="1.5"/>')
        ps = [math.log(a[1] / b[1]) / math.log(a[0] / b[0])
              for a, b in zip(pts, pts[1:]) if a[1] > 0 and b[1] > 0]
        txt = ", ".join(f"{p:.2f}" for p in ps)
        ly = legend_y + i * 38
        parts.append(svg_line(left + plot_w + 18, ly, left + plot_w + 50, ly, colour, 3))
        parts.append(svg_text(left + plot_w + 58, ly + 4, label, 12))
        parts.append(svg_text(left + plot_w + 58, ly + 20, f"p = {txt}", 11,
                              fill="#475569"))

    parts.append(svg_line(left, top + plot_h, left + plot_w, top + plot_h, "#334155", 1.5))
    parts.append(svg_line(left, top, left, top + plot_h, "#334155", 1.5))
    parts.append(svg_text(left + plot_w / 2, top + plot_h + 50,
                          "mesh spacing h (coarse-level spacing on the AMR arm)",
                          13, anchor="middle", weight="bold"))
    parts.append(svg_text(26, top + plot_h / 2, "volume-weighted error", 13,
                          anchor="middle", weight="bold"))
    fill = {"PASS": "#166534", "FAIL": "#991b1b", "INCOMPLETE": "#92400e"}[status]
    parts.append(svg_text(36, height - 22, f"{status}", 15, weight="bold", fill=fill))
    parts.append(svg_text(110, height - 22,
                          "bands: uniform [1.8, 2.2]; AMR Linf [0.6, 1.5], "
                          "L2 [1.15, 1.90], L1 [1.60, 2.30], off-jump L2 [1.70, 2.30]",
                          12, fill="#475569"))
    parts.append("</svg>\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"\nWrote {os.path.relpath(path, REPO_ROOT)}")
    return path


def write_stage1_plot(arms):
    """One horizontal bar per stage-1 identity residual, against its band."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, "stage1_identities.svg")
    rows = []
    for name, _status, _rc, jpath in arms:
        if not jpath or not os.path.exists(jpath):
            continue
        with open(jpath) as f:
            doc = json.load(f)
        reports = doc.get("reports", [doc])
        for rep in reports:
            if "closure_worst_rel" not in rep:
                continue
            rows.append((rep["mesh"], "closed-cell |sum A n| / sum |A n|",
                         rep["closure_worst_rel"], 1e-13))
            rows.append((rep["mesh"], "volume completeness",
                         rep["volume_rel"], 1e-12))
            rows.append((rep["mesh"], "boundary area",
                         rep["boundary_area_rel"], 1e-12))
            rows.append((rep["mesh"], "freestream div(const)",
                         rep.get("freestream_worst_rel", 0.0), 1e-12))
            rows.append((rep["mesh"], "GCL div(a+Bx) vs tr(B)",
                         rep["gcl_worst_rel"], 1e-12))
    if not rows:
        return None
    floor = 1e-18
    width = 1080
    row_h = 22
    top = 92
    height = top + row_h * len(rows) + 70
    left, right = 430, 60
    plot_w = width - left - right
    lo, hi = math.log10(floor), math.log10(1e-1)

    def xm(v):
        v = max(v, floor)
        return left + (math.log10(v) - lo) / (hi - lo) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        svg_text(30, 32, "bench_mesh_metrics stage 1: exact geometric identities",
                 20, weight="bold"),
        svg_text(30, 54, "Worst relative residual per mesh (log scale). Bars left of the "
                         "band marker pass; the one bar far to the right is the recorded "
                         "field_amr defect.", 12, fill="#475569"),
    ]
    for d in range(-18, 0, 3):
        x = xm(10.0 ** d)
        parts.append(svg_line(x, top - 6, x, top + row_h * len(rows), "#e2e8f0", 1))
        parts.append(svg_text(x, top - 12, f"1e{d}", 10, anchor="middle", fill="#64748b"))
    for i, (mesh, label, value, band) in enumerate(rows):
        y = top + i * row_h + row_h / 2
        passed = value <= band
        colour = "#16a34a" if passed else "#b91c1c"
        parts.append(svg_text(left - 12, y + 4, f"{mesh}  ::  {label}", 11,
                              anchor="end", fill="#1f2937"))
        x0 = xm(floor)
        x1 = xm(value)
        parts.append(f'<rect x="{x0:.1f}" y="{y - 6:.1f}" width="{max(x1 - x0, 1.5):.1f}" '
                     f'height="11" fill="{colour}" opacity="0.8"/>')
        bx = xm(band)
        parts.append(svg_line(bx, y - 9, bx, y + 9, "#1f2937", 1.4, "3 3"))
        parts.append(svg_text(x1 + 8, y + 4, f"{value:.2e}", 10, fill="#475569"))
    parts.append(svg_text(30, height - 24,
                          "dashed marker = pass band (1e-13 for the metric identity, "
                          "1e-12 for the rest)", 11, fill="#475569"))
    parts.append("</svg>\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"Wrote {os.path.relpath(path, REPO_ROOT)}")
    return path


# ---------------------------------------------------------------------------

def main():
    stage = "all"
    if "--stage" in sys.argv:
        stage = sys.argv[sys.argv.index("--stage") + 1]
    arm = "all"
    if "--arm" in sys.argv:
        arm = sys.argv[sys.argv.index("--arm") + 1]
    if arm not in ("all", "uniform", "p4est"):
        print(f"usage error: --arm must be all|uniform|p4est, got {arm!r}")
        sys.exit(2)
    gate_only = "--gate-only" in sys.argv

    prefix = p4est_prefix()
    if prefix:
        print(f"p4est found at P4EST_PREFIX={prefix}")
    else:
        print("p4est NOT found: the two p4est arms will be SKIPPED and the overall "
              "result reported INCOMPLETE")

    ok, incomplete = True, False
    arms, uni, amr = [], [], []
    uni_missing, amr_missing = list(LEVELS), list(LEVELS)

    # An arm that is not being run here is loaded from its committed JSON rather
    # than reported missing, so `--arm uniform` on one host and `--arm p4est` on
    # another compose into one gated ladder.
    if gate_only:
        exe = p4exe = None
    else:
        exe, p4exe = build(prefix if arm in ("all", "p4est") else None)

    if stage in ("1", "all") and arm == "all":
        if gate_only:
            # Read the recorded status out of each committed JSON -- never assume
            # it. A missing file is reported SKIPPED, which makes the run
            # INCOMPLETE rather than a PASS.
            arms = []
            for name, fn in [("uniform+field_amr", "stage1_uniform.json"),
                             ("p4est", "stage1_p4est.json")]:
                path = os.path.join(RESULTS_DIR, fn)
                if not os.path.exists(path):
                    arms.append((name, "SKIPPED", None, None))
                    continue
                with open(path) as f:
                    arms.append((name, json.load(f).get("status", "NO-STATUS"), 0, path))
        else:
            arms = run_stage1(exe, p4exe)
        a, b = gate_stage1(arms)
        ok &= a
        incomplete |= b
        write_stage1_plot(arms)

    if stage in ("2", "all"):
        if gate_only:
            uni, uni_missing = load_existing("uniform")
            amr, amr_missing = load_existing("p4est")
        else:
            if arm in ("all", "uniform"):
                uni, uni_missing = run_ladder("uniform", exe)
            else:
                uni, uni_missing = load_existing("uniform")
            if arm in ("all", "p4est"):
                if p4exe:
                    amr, amr_missing = run_ladder("p4est", p4exe,
                                                  {"P4EST_PREFIX": prefix})
                else:
                    amr, amr_missing = [], list(LEVELS)
            else:
                amr, amr_missing = load_existing("p4est")
        a, b = gate_stage2(uni, uni_missing, amr, amr_missing,
                           bool(prefix) or bool(amr))
        ok &= a
        incomplete |= b
        status = "FAIL" if not ok else ("INCOMPLETE" if incomplete else "PASS")
        write_convergence_plot(uni, amr, status)

    if not ok:
        print("\nCHECKS FAILED")
        sys.exit(1)
    if incomplete:
        print("\nINCOMPLETE: every check that ran passed, but not everything ran "
              "(see the INCOMPLETE/skip lines above). This is NOT a PASS.")
        sys.exit(3)
    print("\nALL CHECKS PASSED")
    sys.exit(0)


if __name__ == "__main__":
    main()
