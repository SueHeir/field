#!/usr/bin/env python3
"""Run FIELD's AMR coarse/fine conservation ladder, gate it, regenerate the plot.

Twelve cases: four mesh legs at three resolutions. The legs are

  ref_interior  ForestMesh, refined block strictly interior on every axis
  ref_boundary  ForestMesh, refined block spanning the full z extent, so refined
                cells touch the z walls (the dev_field_efvm Sedov configuration)
  noref         ForestMesh with an empty refine list, at the refined legs'
                finest h -- the unrefined-forest control the gate compares to
  uniform       UniformMesh at the same finest h -- a second, independent control

Ten gates with the bands declared in README.md section 3. The three that
localise a failure rather than merely detecting it:

  div_resid   the discrete divergence identity. Holds iff the face list
              telescopes: the hanging-face emission check.
  wall_leak   mass and energy carried through the slip walls, which must be
              exactly zero: the boundary-ghost check.
  transfer    restrict_to_base conserves the cell integral and
              restrict(prolong(x)) == x: the transfer-operator check.

`out_x86/` holds the same twelve cases run on x86-64 Linux and is reported --
never gated -- as a cross-architecture reproduction of every numeric field.

`out_prefix/` holds the same twelve cases measured against the pre-fix
`field_amr` (commit recorded in README section 5). They are read and reported
as the recorded "before", never gated, and the script says so if they are
absent.

No third-party Python is used (no numpy, no matplotlib): the plot is written as
hand-built SVG so it regenerates byte-identically.
"""

import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
OUT_DIR = os.path.join(SCRIPT_DIR, "out")
PREFIX_DIR = os.path.join(SCRIPT_DIR, "out_prefix")
# A second architecture's copy of the same twelve cases, reported — never gated
# — as a cross-architecture reproduction. See README section 4.
ARCH_DIR = os.path.join(SCRIPT_DIR, "out_x86")
PLOTS_DIR = os.path.join(SCRIPT_DIR, "plots")
PLOT_PATH = os.path.join(PLOTS_DIR, "amr_conservation.svg")
BIN = os.path.join(REPO_ROOT, "target", "release", "bench_amr_conservation")

LADDER = [16, 32, 64]
LEGS = ["ref_interior", "ref_boundary", "noref", "uniform"]
T_END = 0.8
CFL = 0.4
MAX_SECS = 1500.0

# ─── bands (README section 3) ────────────────────────────────────────────────
BANDS = {
    "energy_drift": 1.0e-11,
    "mass_drift": 1.0e-12,
    "mom_resid": 1.0e-11,
    "div_resid": 1.0e-11,
    "wall_mass_leak": 1.0e-12,
    "wall_energy_leak": 1.0e-12,
    "audit_area_closure": 1.0e-12,
    "audit_telescope": 1.0e-12,
    "audit_restrict_integral_rel": 1.0e-13,
    "audit_rpx_max_abs": 1.0e-13,
}
# G10: a refined leg's worst energy drift against the unrefined-forest control
# at the same finest h.
AMR_VS_CONTROL = 10.0
# ...divided by `max(control_drift, CONTROL_FLOOR)`. The control is a compensated
# reduction of an exact identity, so it can legitimately land on *exactly* 0.0
# (`uniform_n64` already does for both mass and energy). Dividing by that gives
# `inf` and fails a gate precisely when conservation is perfect, which is a
# false alarm, not a defect. The floor is the round-off scale of the quantity
# itself -- a compensated sum of O(1) normalised values -- so below it a ratio
# means nothing and the absolute band (G1, 1e-11, five orders of magnitude
# tighter than anything this gate would catch) is the binding check. This
# changes no committed number: every `noref` control in `out/` sits at
# 1.5e-16 to 1.7e-16, above the floor, so every printed ratio is unchanged.
CONTROL_FLOOR = 1.0e-16


def case_name(leg, n):
    return f"{leg}_n{n}"


def run_case(leg, n):
    path = os.path.join(OUT_DIR, case_name(leg, n) + ".json")
    cmd = [
        BIN, "--leg", leg, "--n", str(n), "--t-end", str(T_END),
        "--cfl", str(CFL), "--max-secs", str(MAX_SECS), "--out", path,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        # The note is drawn into the committed figure; the error text can hold
        # home paths and goes to the screen only.
        print(p.stderr, file=sys.stderr)
        return (leg, n, None, f"exit {p.returncode}")
    with open(path) as fh:
        return (leg, n, json.load(fh), None)


def build():
    env = dict(os.environ)
    cmd = ["cargo", "build", "--release", "-p", "bench_amr_conservation"]
    p = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    if p.returncode != 0:
        print("FAIL: cargo build --release -p bench_amr_conservation exited", p.returncode)
        sys.exit(1)


def worst(d, key):
    """Worst (largest) value of `key` over the gate samples."""
    return max(s[key] for s in d["samples"])


# ─── hand-built SVG ─────────────────────────────────────────────────────────

W, H = 980, 420
M = {"l": 78, "r": 196, "t": 46, "b": 56}
COLORS = {
    "ref_interior": "#1f77b4",
    "ref_boundary": "#d62728",
    "noref": "#2ca02c",
    "uniform": "#7f4fc3",
    "prefix": "#d62728",
}


def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


class Panel:
    def __init__(self, x0, y0, x1, y1, xlo, xhi, ylo, yhi):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.xlo, self.xhi = xlo, xhi
        self.ylo, self.yhi = math.log10(ylo), math.log10(yhi)

    def px(self, x):
        f = (math.log10(x) - math.log10(self.xlo)) / (math.log10(self.xhi) - math.log10(self.xlo))
        return self.x0 + f * (self.x1 - self.x0)

    def py(self, y):
        y = max(y, 10.0 ** self.ylo)
        f = (math.log10(y) - self.ylo) / (self.yhi - self.ylo)
        return self.y1 - f * (self.y1 - self.y0)

    def lin_px(self, x):
        f = (x - self.xlo) / (self.xhi - self.xlo)
        return self.x0 + f * (self.x1 - self.x0)


def svg_plot(cases, prefix_cases, verdicts):
    parts = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">'
    )
    parts.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    overall = "PASS" if all(ok for _, ok, _ in verdicts) else "FAIL"
    parts.append(
        f'<text x="14" y="24" font-size="15" font-weight="bold">FIELD AMR coarse/fine conservation '
        f'&#8212; closed box, Mach ~400 blast across a 2:1 jump &#8212; {overall}</text>'
    )

    pw = (W - M["l"] - M["r"] - 70) / 2
    p1 = Panel(M["l"], M["t"], M["l"] + pw, H - M["b"], 0.0045, 0.045, 1e-16, 1e-1)
    p2 = Panel(M["l"] + pw + 70, M["t"], M["l"] + 2 * pw + 70, H - M["b"], 0.0045, 0.045, 1e-16, 1e-1)
    p2.xlo, p2.xhi = 0.0, T_END

    # left panel: worst energy drift vs finest h
    for p, title in ((p1, "worst |&#916;E|/E(0) vs finest h"), (p2, "|&#916;E|/E(0) vs time, finest rung")):
        parts.append(
            f'<rect x="{p.x0}" y="{p.y0}" width="{p.x1-p.x0}" height="{p.y1-p.y0}" '
            f'fill="none" stroke="#333" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{(p.x0+p.x1)/2:.1f}" y="{p.y0-10}" font-size="12" text-anchor="middle">{title}</text>'
        )
        for e in range(-16, 0, 2):
            y = p.py(10.0 ** e)
            parts.append(
                f'<line x1="{p.x0}" y1="{y:.1f}" x2="{p.x1}" y2="{y:.1f}" stroke="#e6e6e6" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{p.x0-7}" y="{y+4:.1f}" font-size="10" text-anchor="end">1e{e}</text>'
            )
        yb = p.py(BANDS["energy_drift"])
        parts.append(
            f'<line x1="{p.x0}" y1="{yb:.1f}" x2="{p.x1}" y2="{yb:.1f}" stroke="#000" '
            f'stroke-width="1.3" stroke-dasharray="6,4"/>'
        )
        parts.append(
            f'<text x="{p.x0+6}" y="{yb-5:.1f}" font-size="10">band 1e-11</text>'
        )

    # x axes
    for n in LADDER:
        h = 0.6 / n  # finest half-width = (1.2/n)/2
        x = p1.px(h)
        parts.append(f'<line x1="{x:.1f}" y1="{p1.y1}" x2="{x:.1f}" y2="{p1.y1+5}" stroke="#333"/>')
        parts.append(
            f'<text x="{x:.1f}" y="{p1.y1+19}" font-size="10" text-anchor="middle">{h:.4f}</text>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{p1.y1+31}" font-size="9" text-anchor="middle" fill="#666">n={n}</text>'
        )
    parts.append(
        f'<text x="{(p1.x0+p1.x1)/2:.1f}" y="{H-8}" font-size="11" text-anchor="middle">finest cell width h</text>'
    )
    for tv in [0.0, 0.2, 0.4, 0.6, 0.8]:
        x = p2.lin_px(tv)
        parts.append(f'<line x1="{x:.1f}" y1="{p2.y1}" x2="{x:.1f}" y2="{p2.y1+5}" stroke="#333"/>')
        parts.append(f'<text x="{x:.1f}" y="{p2.y1+19}" font-size="10" text-anchor="middle">{tv:.1f}</text>')
    parts.append(
        f'<text x="{(p2.x0+p2.x1)/2:.1f}" y="{H-8}" font-size="11" text-anchor="middle">t</text>'
    )

    def polyline(p, pts, color, dash=None, width=2.0):
        if len(pts) < 1:
            return
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{width}"{da}/>'
        )
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')

    for leg in LEGS:
        pts = []
        for n in LADDER:
            d = cases.get(case_name(leg, n))
            if d is None:
                continue
            pts.append((p1.px(0.6 / n), p1.py(worst(d, "energy_drift"))))
        polyline(p1, pts, COLORS[leg])
    pts = []
    for n in LADDER:
        d = prefix_cases.get(case_name("ref_boundary", n))
        if d is None:
            continue
        pts.append((p1.px(0.6 / n), p1.py(worst(d, "energy_drift"))))
    polyline(p1, pts, COLORS["prefix"], dash="5,4", width=1.6)

    nfine = LADDER[-1]
    for leg in LEGS:
        d = cases.get(case_name(leg, nfine))
        if d is None:
            continue
        pts = [(p2.lin_px(s["t"]), p2.py(s["energy_drift"])) for s in d["samples"]]
        polyline(p2, pts, COLORS[leg])
    d = prefix_cases.get(case_name("ref_boundary", nfine))
    if d is not None:
        pts = [(p2.lin_px(s["t"]), p2.py(s["energy_drift"])) for s in d["samples"]]
        polyline(p2, pts, COLORS["prefix"], dash="5,4", width=1.6)

    # legend
    lx = W - M["r"] + 14
    ly = M["t"] + 4
    rows = [(leg, COLORS[leg], None) for leg in LEGS]
    rows.append(("ref_boundary (pre-fix)", COLORS["prefix"], "5,4"))
    for i, (lab, col, dash) in enumerate(rows):
        y = ly + i * 19
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{lx}" y1="{y}" x2="{lx+26}" y2="{y}" stroke="{col}" stroke-width="2.2"{da}/>'
        )
        parts.append(f'<text x="{lx+32}" y="{y+4}" font-size="10">{esc(lab)}</text>')

    y = ly + len(rows) * 19 + 14
    for name, ok, note in verdicts:
        mark = "PASS" if ok else "FAIL"
        col = "#1a7f37" if ok else "#c0252b"
        parts.append(
            f'<text x="{lx}" y="{y}" font-size="10" fill="{col}" font-weight="bold">{mark}</text>'
        )
        parts.append(f'<text x="{lx+34}" y="{y}" font-size="10">{esc(name)}</text>')
        y += 15
        if note:
            parts.append(f'<text x="{lx+34}" y="{y}" font-size="9" fill="#555">{esc(note)}</text>')
            y += 13

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    # `--no-run` gates and plots whatever is already in `out/` (the committed
    # case JSON the plot is generated from); `--run-only 16,32` runs a subset of
    # the ladder, so the three rungs can be split across both Macs and still be
    # gated together afterwards. The gate phase always expects the full ladder.
    argv = sys.argv[1:]
    no_run = "--no-run" in argv
    run_only = None
    if "--run-only" in argv:
        run_only = [int(x) for x in argv[argv.index("--run-only") + 1].split(",")]

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    failures = []
    if not no_run:
        build()
        jobs = [(leg, n) for n in LADDER for leg in LEGS if run_only is None or n in run_only]
        workers = int(os.environ.get("BENCH_JOBS", str(min(len(jobs), max(1, (os.cpu_count() or 2) - 1)))))
        print(f"running {len(jobs)} cases, {workers} at a time")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for leg, n, d, err in ex.map(lambda a: run_case(*a), jobs):
                if err:
                    failures.append(f"{case_name(leg,n)}: {err}")
                    print(f"  {case_name(leg,n)}: ERROR {err}")
                    continue
                s = d["samples"][-1]
                print(
                    f"  {case_name(leg,n):>18}  cells={d['n_cells_total']:>7}  steps={d['steps']:>4}  "
                    f"{d['wall_seconds']:7.1f}s  E={worst(d,'energy_drift'):.3e}  "
                    f"div={worst(d,'div_resid'):.3e}  wall_E={worst(d,'wall_energy_leak'):.3e}  "
                    f"alias={d['audit_aliased_ghosts']}  Mach={s['max_mach_ambient']:.0f}"
                )
        if run_only is not None:
            print("\nran a subset; re-run with --no-run to gate the whole ladder")
            sys.exit(0 if not failures else 1)

    cases = {}
    for n in LADDER:
        for leg in LEGS:
            p = os.path.join(OUT_DIR, case_name(leg, n) + ".json")
            if os.path.exists(p):
                with open(p) as fh:
                    cases[case_name(leg, n)] = json.load(fh)
    jobs = [(leg, n) for n in LADDER for leg in LEGS]
    if no_run:
        print(f"--no-run: gating {len(cases)}/{len(jobs)} cases found in out/")
        for k in sorted(cases):
            d = cases[k]
            print(
                f"  {k:>18}  cells={d['n_cells_total']:>7}  steps={d['steps']:>4}  "
                f"{d['wall_seconds']:7.1f}s  host={d.get('host','?')}  "
                f"E={worst(d,'energy_drift'):.3e}  div={worst(d,'div_resid'):.3e}  "
                f"wall_E={worst(d,'wall_energy_leak'):.3e}  alias={d['audit_aliased_ghosts']}  "
                f"Mach={d['samples'][-1]['max_mach_ambient']:.0f}"
            )

    prefix_cases = {}
    if os.path.isdir(PREFIX_DIR):
        for f in sorted(os.listdir(PREFIX_DIR)):
            if f.endswith(".json"):
                with open(os.path.join(PREFIX_DIR, f)) as fh:
                    prefix_cases[f[:-5]] = json.load(fh)
    if prefix_cases:
        print("\nrecorded pre-fix evidence (out_prefix/, NOT gated):")
        for k in sorted(prefix_cases):
            d = prefix_cases[k]
            print(
                f"  {k:>18}  E={worst(d,'energy_drift'):.3e}  div={worst(d,'div_resid'):.3e}  "
                f"wall_E={worst(d,'wall_energy_leak'):.3e}  alias={d['audit_aliased_ghosts']}"
            )
    else:
        print("\nno out_prefix/ present: the recorded pre-fix comparison is skipped")

    # ─── cross-architecture reproduction (reported, never gated) ────────────
    # `out_x86/` is the same twelve cases run on x86-64 Linux. Compared field by
    # field against `out/` — every numeric key of every sample, not just the
    # gate quantities — ignoring the three provenance keys that are *supposed*
    # to differ. This is deliberately not a gate: a last-bit difference from FMA
    # contraction or a different libm is a legitimate platform difference, not a
    # regression, and hard-gating it would make a new host a red build. It is
    # reported so that a change which *does* perturb it is visible.
    #
    # NOTE, and it is a duplication worth retiring: `bench_conduction_transient/
    # sweep.py` already has an equivalent field-by-field cross-host comparator
    # (`data/` vs `data_mac/`, its `--cross-host` path), and this is the second
    # copy of the idea in this repo. The two differ in one deliberate way —
    # theirs can FAIL the sweep, this one only reports — so unifying them means
    # agreeing a `gate: bool` and moving the walk into `.github/scripts/sweeplib.py`,
    # which is a change to a shared file and so belongs in its own commit. See
    # the PROMOTE followup on this branch.
    if os.path.isdir(ARCH_DIR) and cases:
        provenance = ("host", "arch", "wall_seconds")
        worst_rel, worst_where, compared, missing = 0.0, "-", 0, []

        absent = object()  # a key present in out/ and missing from out_x86/

        def flag(path, why):
            nonlocal worst_rel, worst_where
            worst_rel, worst_where = float("inf"), f"{path} ({why})"

        def cmp_node(a, b, path):
            # Any structural mismatch is reported as an infinite difference
            # rather than raised: a stale `out_x86/` written by an older binary
            # must not crash the gate run, it must show up as a difference.
            nonlocal compared, worst_rel, worst_where
            if isinstance(a, dict):
                if not isinstance(b, dict):
                    return flag(path, f"object vs {type(b).__name__}")
                for k in a:
                    if k in provenance:
                        continue
                    v = b.get(k, absent)
                    if v is absent:
                        flag(f"{path}/{k}", "absent in out_x86/")
                    else:
                        cmp_node(a[k], v, f"{path}/{k}")
            elif isinstance(a, list):
                if not isinstance(b, list):
                    return flag(path, f"array vs {type(b).__name__}")
                if len(a) != len(b):
                    flag(path, f"{len(a)} vs {len(b)} elements")
                for x, y in zip(a, b):
                    cmp_node(x, y, path)
            elif isinstance(a, bool) or not isinstance(a, (int, float)):
                compared += 1
                if a != b:
                    flag(path, f"{a!r} vs {b!r}")
            elif isinstance(b, bool) or not isinstance(b, (int, float)):
                compared += 1
                flag(path, f"number vs {b!r}")
            else:
                compared += 1
                den = max(abs(a), abs(b))
                rel = abs(a - b) / den if den > 0.0 else 0.0
                if rel > worst_rel:
                    worst_rel, worst_where = rel, path

        for k in sorted(cases):
            path = os.path.join(ARCH_DIR, k + ".json")
            if not os.path.exists(path):
                missing.append(k)
                continue
            with open(path) as fh:
                cmp_node(cases[k], json.load(fh), k)
        arch = set()
        for k in sorted(cases):
            if k not in missing:
                with open(os.path.join(ARCH_DIR, k + ".json")) as fh:
                    arch.add(json.load(fh).get("arch", "?"))
        print(f"\ncross-architecture reproduction (out_x86/, NOT gated): "
              f"{len(cases) - len(missing)}/{len(cases)} cases, {compared} numeric fields, "
              f"arch {'/'.join(sorted(arch))} vs {cases[sorted(cases)[0]]['arch']}")
        # "bit-identical" is only claimed over the cases actually compared, so a
        # half-populated out_x86/ cannot read as a clean reproduction.
        scope = "" if not missing else f" over the {len(cases) - len(missing)} present"
        print(f"  worst relative difference {worst_rel:.3e}"
              + (f" at {worst_where}" if worst_rel > 0.0 else f" — bit-identical{scope}")
              + (f"; {len(missing)} case(s) absent: {', '.join(missing)}" if missing else ""))
    elif not os.path.isdir(ARCH_DIR):
        print("\nno out_x86/ present: the cross-architecture comparison is skipped")

    # ─── gates ──────────────────────────────────────────────────────────────
    verdicts = []

    def gate(name, ok, note=""):
        verdicts.append((name, ok, note))
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{note}]" if note else ""))

    gate("G0 every case completed", not failures and all(
        not d["timed_out"] and d["t_final"] >= T_END - 1e-12 for d in cases.values()
    ) and len(cases) == len(jobs),
        "; ".join(failures) if failures else f"{len(cases)}/{len(jobs)} cases, all reached t={T_END}")

    for key in ("energy_drift", "mass_drift", "mom_resid", "div_resid",
                "wall_mass_leak", "wall_energy_leak"):
        band = BANDS[key]
        w = {k: worst(d, key) for k, d in cases.items()}
        bad = {k: v for k, v in w.items() if not (v <= band)}
        hi = max(w.items(), key=lambda kv: kv[1]) if w else ("-", float("nan"))
        gate(f"G {key} <= {band:g}", not bad, f"worst {hi[1]:.3e} ({hi[0]})")

    alias = {k: (d["audit_aliased_ghosts"], d["audit_aliased_boundary_faces"]) for k, d in cases.items()}
    gate("G ghost aliasing == 0",
         all(a == (0, 0) for a in alias.values()),
         "worst " + str(max(alias.items(), key=lambda kv: kv[1][0])[1]))

    for key in ("audit_area_closure", "audit_telescope"):
        band = BANDS[key]
        w = {k: d[key] for k, d in cases.items()}
        hi = max(w.items(), key=lambda kv: kv[1])
        gate(f"G {key} <= {band:g}", all(v <= band for v in w.values()), f"worst {hi[1]:.3e} ({hi[0]})")

    for key in ("audit_restrict_integral_rel", "audit_rpx_max_abs"):
        band = BANDS[key]
        w = {k: d[key] for k, d in cases.items() if d[key] is not None}
        hi = max(w.items(), key=lambda kv: kv[1]) if w else ("-", 0.0)
        gate(f"G {key} <= {band:g}", all(v <= band for v in w.values()), f"worst {hi[1]:.3e} ({hi[0]})")

    pos = all(s["min_rho"] > 0.0 and s["min_p"] > 0.0 for d in cases.values() for s in d["samples"])
    mr = min((s["min_rho"] for d in cases.values() for s in d["samples"]), default=0.0)
    gate("G positivity (rho>0, p>0)", pos, f"min rho {mr:.4e}")

    ratios = []
    for n in LADDER:
        ctrl = cases.get(case_name("noref", n))
        if ctrl is None:
            continue
        c = worst(ctrl, "energy_drift")
        for leg in ("ref_interior", "ref_boundary"):
            d = cases.get(case_name(leg, n))
            if d is None:
                continue
            ratios.append((f"{leg}_n{n}",
                           worst(d, "energy_drift") / max(c, CONTROL_FLOOR)))
    worst_ratio = max((r for _, r in ratios), default=float("inf"))
    gate(f"G refined/control energy drift <= {AMR_VS_CONTROL:g}x",
         worst_ratio <= AMR_VS_CONTROL,
         f"worst {worst_ratio:.2f}x ({max(ratios, key=lambda kv: kv[1])[0] if ratios else '-'})")

    with open(PLOT_PATH, "w") as fh:
        fh.write(svg_plot(cases, prefix_cases, verdicts))
    print(f"\nwrote {os.path.relpath(PLOT_PATH, REPO_ROOT)}")

    ok = all(v[1] for v in verdicts)
    print("\nALL GATES PASSED" if ok else "\nGATE FAILURES PRESENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
