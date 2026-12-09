#!/usr/bin/env python3
"""Run `bench_conduction_transient`'s cases, then regenerate the committed plots.

Two independent halves, deliberately:

  * ``--run``   executes the binary, one JSON per case into ``data/``.
  * ``--plot``  reads the **committed** JSON in ``data/`` and writes ``plots/``.

So the plots in the repo are reproducible from the committed data by anyone
without a Mac, an MPI launcher, or a release build — which is the point of
committing the JSON rather than only the pictures.

Needs nothing but the standard library for ``--run``. ``--plot`` needs
matplotlib; if it is missing, the plot step is skipped with a clear message and
the checks still run.

The ``mpirun`` over-subscribe retry ladder the rank ladder launches through is
shared with the other sweeps in ``.github/scripts/sweeplib.py``; it used to be a third
copy of it here, with a third different idea of which launcher complaint means
"retry with the next spelling".
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / ".github" / "scripts"))

import sweeplib  # noqa: E402  (REPO must be on sys.path first)

DATA = HERE / "data"
PLOTS = HERE / "plots"

# (case name, argv tail). Serial modes need no launcher.
SERIAL_CASES = [
    ("selfcheck", ["selfcheck"]),
    ("case_a_semi_infinite", ["case-a"]),
    ("case_b_finite_slab", ["case-b"]),
    ("case_c_product_3d", ["case-c"]),
    ("time_ladder", ["time-ladder"]),
    ("maxprinciple", ["maxprinciple"]),
    ("enthalpy", ["enthalpy"]),
    ("amr_restriction", ["amr"]),
]

RANK_LADDER = [1, 2, 4, 8]


def binary() -> Path:
    exe = REPO / "target" / "release" / "bench_conduction_transient"
    if not exe.exists():
        sys.exit(
            f"missing {exe}\n"
            "build it first:  mac-run -- cargo build --release -p bench_conduction_transient"
        )
    return exe


def mpirun(nranks: int, argv: list[str]) -> subprocess.CompletedProcess:
    """The shared over-subscribe retry ladder, quiet: this sweep's rank ladder
    parses the JSON each rank count writes and prints its own summary, so the
    launcher's own streams are left to the caller."""
    return sweeplib.mpirun(
        nranks, argv,
        cwd=REPO,
        echo_command=False,
        echo_stdout=False,
        stderr="none",
        missing_message="mpirun is not on PATH; the rank ladder cannot run",
    )


def run_all(max_secs: float, only: list[str] | None) -> int:
    DATA.mkdir(exist_ok=True)
    exe = binary()
    failures = 0
    for name, tail in SERIAL_CASES:
        if only and name not in only:
            continue
        out = DATA / f"{name}.json"
        cmd = [str(exe), *tail, "--out", str(out), "--max-secs", str(max_secs)]
        print(f"=== {name}: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            print(f"--- {name}: exit {proc.returncode} (a FAIL verdict also exits 1)")
            failures += 1
    if not only or "ranks" in only:
        failures += run_rank_ladder(exe, max_secs)
    return failures


def run_rank_ladder(exe: Path, max_secs: float) -> int:
    DATA.mkdir(exist_ok=True)
    digests = {}
    rows = []
    for nranks in RANK_LADDER:
        out = DATA / f"ranks_{nranks}.json"
        argv = [
            str(exe), "ranks",
            "--out", str(out),
            "--max-secs", str(max_secs),
        ]
        print(f"=== ranks {nranks}: mpirun -np {nranks} ...", flush=True)
        proc = mpirun(nranks, argv)
        sys.stdout.write(proc.stdout or "")
        sys.stderr.write(proc.stderr or "")
        if proc.returncode != 0:
            print(f"--- ranks {nranks}: exit {proc.returncode}")
            return 1
        rec = json.loads(out.read_text())
        digests[nranks] = rec["digest_hex"]
        rows.append(rec)
    ref = digests[RANK_LADDER[0]]
    mismatched = {k: v for k, v in digests.items() if v != ref}
    summary = {
        "mode": "rank-ladder",
        "tier": "decomposition invariance",
        "ladder": RANK_LADDER,
        "digests": digests,
        "reference_ranks": RANK_LADDER[0],
        "bitwise_identical": not mismatched,
        "mismatched": mismatched,
        "runs": rows,
    }
    (DATA / "rank_ladder.json").write_text(json.dumps(summary, indent=2) + "\n")
    if mismatched:
        print(f"CHECK FAIL rank ladder: digests differ from 1 rank: {mismatched}")
        return 1
    print(f"CHECK PASS rank ladder: all of {RANK_LADDER} give digest {ref}")
    return 0


# ───────────────────────── checks over committed JSON ─────────────────────────


def load(name: str):
    p = DATA / f"{name}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def check() -> int:
    """Re-assert every pass band from the committed JSON, so a reviewer can
    verify the verdicts without re-running anything."""
    failures = 0

    def report(label: str, ok: bool, detail: str):
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'} {label}: {detail}")
        if not ok:
            failures += 1

    r = load("selfcheck")
    if r:
        report(
            "selfcheck",
            r["worst_rel"] < r["band_rel"],
            f"worst PDE/BC/IC residual {r['worst_rel']:.3e} < band {r['band_rel']:.0e}",
        )

    r = load("case_a_semi_infinite")
    if r:
        gated = [o for o in r["orders"] if o["gated"]]
        lo, hi = r["order_band"]
        for o in gated:
            report(
                f"case-a spatial order at t={o['t']:.4g}",
                lo <= o["fitted_order_spatial"] <= hi,
                f"fitted {o['fitted_order_spatial']:.3f} "
                f"(R2 {o['fit_r2_spatial']:.5f}) in [{lo}, {hi}] "
                "-- from the time-Richardson field, so the O(dt) term is removed",
            )
            report(
                f"case-a fully discrete order at t={o['t']:.4g}",
                lo <= o["fitted_order_fully_discrete"] <= hi,
                f"fitted {o['fitted_order_fully_discrete']:.3f} "
                f"(R2 {o['fit_r2_fully_discrete']:.5f}) in [{lo}, {hi}] "
                "-- at fixed sigma = dt*alpha/h^2",
            )
        ratios = [
            t["temporal_to_spatial_error_ratio"]
            for g in r["rungs"]
            for t in g["times"]
        ]
        print(
            "NOTE case-a temporal/spatial error ratio at the stability CFL: "
            f"{min(ratios):.2f} to {max(ratios):.2f} (reported -- this is why the "
            "spatial order is fitted from the Richardson field and not from the "
            "raw ladder)"
        )
        report(
            "case-a non-contamination",
            r["non_contamination_pass"],
            f"analytic reach {r['analytic_reach_worst']:.3e}, "
            f"measured far-cell departure {r['numeric_far_cell_departure_worst']:.3e} "
            f"< {r['non_contamination_band']:.0e}",
        )


    r = load("case_b_finite_slab")
    if r:
        lo, hi = r["order_band"]
        report(
            "case-b spatial order",
            lo <= r["fitted_order_spatial"] <= hi,
            f"fitted {r['fitted_order_spatial']:.3f} "
            f"(R2 {r['fit_r2_spatial']:.5f}) in [{lo}, {hi}] -- time-Richardson field",
        )
        report(
            "case-b fully discrete order",
            lo <= r["fitted_order_fully_discrete"] <= hi,
            f"fitted {r['fitted_order_fully_discrete']:.3f} "
            f"(R2 {r['fit_r2_fully_discrete']:.5f}) in [{lo}, {hi}] -- fixed sigma",
        )
        ratios = [g["temporal_to_spatial_error_ratio"] for g in r["rungs"]]
        print(
            "NOTE case-b temporal/spatial error ratio at the stability CFL: "
            f"{min(ratios):.2f} to {max(ratios):.2f}"
        )
        report(
            "case-b series truncation",
            r["series_pass"],
            f"tail bound {r['series_tail_bound']:.3e} is {r['series_headroom_factor']:.3e}x "
            f"below the finest L2 {r['finest_l2']:.3e} (need >= 100x)",
        )


    r = load("case_c_product_3d")
    if r:
        for v in r["variants"]:
            lo, hi = v["order_band"]
            report(
                f"case-c {v['variant']} order",
                v["order_pass"],
                f"fitted {v['fitted_order']:.3f} (R2 {v['fit_r2']:.5f}) in [{lo}, {hi}]",
            )

    r = load("time_ladder")
    if r:
        for v in r["variants"]:
            if v.get("withheld"):
                report(f"time-ladder {v['variant']}", False, "WITHHELD")
                continue
            lo, hi = v["order_band"]
            report(
                f"time-ladder {v['variant']}",
                v["order_pass"],
                f"fitted temporal order {v['fitted_order']:.3f} in [{lo}, {hi}]",
            )

    r = load("maxprinciple")
    if r:
        report(
            "maxprinciple at/inside the limit",
            r["gate_pass"],
            "no run at dt <= dt_limit exceeded the initial/boundary extremes",
        )
        firsts = {
            (row["mesh"], row["ic"]): row["first_violating_multiplier"]
            for row in r["rows"]
            if row.get("summary")
        }
        report(
            "maxprinciple negative controls",
            r["negative_controls_have_teeth"],
            "some dt > dt_limit violates the bounds in every configuration, so the "
            f"gate has teeth; first violating multiplier per case: "
            + ", ".join(f"{k[0]}/{k[1]}={v}" for k, v in sorted(firsts.items())),
        )

    r = load("enthalpy")
    if r:
        for row in r["rows"]:
            if row.get("withheld"):
                report(f"enthalpy {row['mesh']}", False, "WITHHELD")
                continue
            report(
                f"enthalpy {row['mesh']}",
                row["pass"],
                f"worst relative drift {row['rel_drift_worst']:.3e} "
                f"({row['rel_drift_worst_in_eps']:.1f} eps) over {row['steps']} steps "
                f"< band {r['band_rel']:.0e}",
            )

    r = load("amr_restriction")
    if r:
        for v in r["variants"]:
            if v.get("withheld"):
                report(f"amr {v['mesh']}", False, "WITHHELD")
                continue
            report(
                f"amr {v['mesh']} R(P(x))=x",
                v["rpx_pass"],
                f"max |R(P(x)) - x| = {v['rpx_worst']:.3e} < {v['rpx_band']:.0e}",
            )
            if v["integral_gated"]:
                report(
                    f"amr {v['mesh']} cell integral",
                    v["integral_pass"],
                    f"worst relative change {v['integral_rel_change_worst']:.3e}",
                )
            else:
                print(
                    f"NOTE amr {v['mesh']} cell integral: worst relative change "
                    f"{v['integral_rel_change_worst']:.3e} (reported, not gated)"
                )

    r = load("rank_ladder")
    if r:
        report(
            "rank ladder",
            r["bitwise_identical"],
            f"ranks {r['ladder']} all give digest {r['digests'][str(r['reference_ranks'])]}"
            if r["bitwise_identical"]
            else f"mismatches: {r['mismatched']}",
        )

    return failures


# ───────────────────────── plots from committed JSON ─────────────────────────


def plot() -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"skipping plots: matplotlib unavailable ({exc})")
        return
    PLOTS.mkdir(exist_ok=True)

    # 1. Spatial convergence: all three cases on one axes.
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    plotted = False
    r = load("case_a_semi_infinite")
    if r:
        hs = [g["h"] for g in r["rungs"]]
        for o in r["orders"]:
            ax.loglog(
                hs[: len(o["l2_spatial_richardson"])],
                o["l2_spatial_richardson"],
                "o-",
                label=f"(a) semi-infinite, t={o['t']:.4g}  p={o['fitted_order_spatial']:.2f}",
            )
            plotted = True
    r = load("case_b_finite_slab")
    if r:
        ax.loglog(
            [g["h"] for g in r["rungs"]],
            [g["l2_spatial_richardson"] for g in r["rungs"]],
            "s-",
            label=f"(b) finite slab  p={r['fitted_order_spatial']:.2f}",
        )
        plotted = True
    r = load("case_c_product_3d")
    if r:
        for v in r["variants"]:
            ax.loglog(
                [g["h_nominal"] for g in v["rungs"]],
                [g["l2"] for g in v["rungs"]],
                "^-" if v["variant"] == "uniform" else "v--",
                label=f"(c) 3-D {v['variant']}  p={v['fitted_order']:.2f}",
            )
            plotted = True
    if plotted:
        xs = ax.get_xlim()
        ax.loglog(
            [xs[0], xs[1]],
            [1e-2 * (xs[0] / xs[1]) ** 2, 1e-2],
            "k:",
            lw=1,
            label="slope 2 (reference)",
        )
        ax.set_xlabel("nominal cell width $h$")
        ax.set_ylabel(r"volume-weighted $L_2$ spatial error vs. analytic cell average")
        ax.set_title("Transient conduction: spatial convergence")
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS / "spatial_convergence.png", dpi=140)
    plt.close(fig)

    # 2. Temporal order.
    r = load("time_ladder")
    if r:
        fig, ax = plt.subplots(figsize=(5.8, 4.2))
        for v in r["variants"]:
            if v.get("withheld"):
                continue
            ax.loglog(
                [g["dt"] for g in v["rungs"]],
                [g["l2_vs_reference"] for g in v["rungs"]],
                "o-",
                label=f"{v['variant']}  p={v['fitted_order']:.2f}",
            )
        xs = ax.get_xlim()
        ax.loglog([xs[0], xs[1]], [1e-4 * xs[0] / xs[1], 1e-4], "k:", lw=1, label="slope 1")
        ax.set_xlabel(r"$\Delta t$")
        ax.set_ylabel(r"$L_2$ vs. the same grid at $\Delta t/128$")
        ax.set_title("Forward Euler: temporal order at fixed grid")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS / "temporal_order.png", dpi=140)
        plt.close(fig)

    # 3. Maximum principle: overshoot vs. dt multiplier.
    r = load("maxprinciple")
    if r:
        fig, ax = plt.subplots(figsize=(6.0, 4.2))
        groups: dict[tuple[str, str], list[tuple[float, float]]] = {}
        for row in r["rows"]:
            if row.get("withheld") or row.get("summary"):
                continue
            key = (row["mesh"], row["ic"])
            over = max(row["overshoot"], row["undershoot"])
            if row["non_finite"]:
                over = float("nan")
            groups.setdefault(key, []).append((row["dt_multiplier"], over))
        for (mesh, ic), pts in sorted(groups.items()):
            pts.sort()
            ax.semilogy(
                [p[0] for p in pts],
                [max(p[1], 1e-18) for p in pts],
                "o-",
                label=f"{mesh} / {ic}",
            )
        ax.axvline(1.0, color="k", ls="--", lw=1)
        ax.axhline(r["tolerance"], color="grey", ls=":", lw=1)
        ax.text(1.005, ax.get_ylim()[0] * 3, r"$\Delta t = 1/\max_c D_c$", fontsize=7)
        ax.set_xlabel(r"$\Delta t \,/\, \Delta t_{\mathrm{limit}}$")
        ax.set_ylabel("worst bound violation (overshoot or undershoot)")
        ax.set_title("Discrete maximum principle across the stability limit")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS / "maximum_principle.png", dpi=140)
        plt.close(fig)

    # 4. Enthalpy drift.
    r = load("enthalpy")
    if r:
        fig, ax = plt.subplots(figsize=(5.8, 4.2))
        for row in r["rows"]:
            if row.get("withheld"):
                continue
            ax.semilogy(
                [p["step"] for p in row["trace"]],
                [max(p["rel_drift"], 1e-18) for p in row["trace"]],
                "o-",
                ms=3,
                label=row["mesh"],
            )
        ax.axhline(r["band_rel"], color="r", ls="--", lw=1, label=f"band {r['band_rel']:.0e}")
        ax.set_xlabel("step")
        ax.set_ylabel(r"$|\Delta(\Sigma V_c T_c)| / \Sigma V_c T_c^0$")
        ax.set_title("Insulated variant: total-enthalpy drift")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS / "enthalpy_conservation.png", dpi=140)
        plt.close(fig)

    # 5. AMR restriction: per-level L2.
    r = load("amr_restriction")
    if r:
        fig, ax = plt.subplots(figsize=(5.8, 4.2))
        for v in r["variants"]:
            if v.get("withheld"):
                continue
            ax.semilogy(
                [row["coarse_dims"][0] for row in v["rows"]],
                [row["coarse_l2_vs_analytic"] for row in v["rows"]],
                "o-",
                label=v["mesh"],
            )
        ax.set_xlabel("coarse-level cells per axis")
        ax.set_ylabel(r"$L_2$ of the restricted field vs. analytic")
        ax.set_title("AMR restriction of a transient field")
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS / "amr_restriction.png", dpi=140)
        plt.close(fig)

    print(f"wrote plots to {PLOTS}")


# ───────────────────────── cross-host comparison ─────────────────────────

DATA_MAC = HERE / "data_mac"

# An unstable forward-Euler run amplifies last-bit differences by (1 - dt*D)^n,
# so the deliberately-divergent negative-control rows in `maxprinciple` can
# differ between architectures by any amount at all. They are excluded from the
# agreement figure by magnitude; what the gate asserts about them (*that* they
# violate, and at which multiplier) is compared separately below.
UNSTABLE_MAGNITUDE = 1.0e3
VOLATILE_FIELDS = ("wall_seconds", "max_secs", "host", "arch")


def _numeric_leaves(obj, path=""):
    """Yield (dotted path, value) for every float/int leaf, skipping bools."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _numeric_leaves(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _numeric_leaves(v, f"{path}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield path, obj


def cross_host() -> int:
    """Compare every numeric field in data/ against data_mac/.

    This re-asserts RESULTS.md's cross-architecture claim from committed JSON:
    every *gated* figure agrees to the precision RESULTS.md prints, the rank
    digest is per-architecture, and the only large disagreements are in the
    unstable negative controls.
    """
    if not DATA_MAC.is_dir():
        print("SKIP cross-host: data_mac/ is absent")
        return 0

    worst = []
    unstable = 0
    compared = 0
    missing = []
    for ref in sorted(DATA.glob("*.json")):
        other = DATA_MAC / ref.name
        if not other.exists():
            missing.append(ref.name)
            continue
        a = dict(_numeric_leaves(json.loads(ref.read_text())))
        b = dict(_numeric_leaves(json.loads(other.read_text())))
        for key, va in a.items():
            if any(f in key for f in VOLATILE_FIELDS) or key not in b:
                continue
            vb = b[key]
            compared += 1
            if va == vb:
                continue
            if max(abs(va), abs(vb)) > UNSTABLE_MAGNITUDE:
                unstable += 1
                continue
            scale = max(abs(va), abs(vb), 1e-300)
            worst.append((abs(va - vb) / scale, ref.name, key, va, vb))

    failures = 0
    if missing:
        print(f"FAIL cross-host: data_mac/ is missing {', '.join(missing)}")
        failures += 1

    worst.sort(reverse=True)
    band = 1.0e-8
    top = worst[0][0] if worst else 0.0
    ok = top < band
    print(
        f"{'PASS' if ok else 'FAIL'} cross-host agreement: worst relative "
        f"deviation {top:.3e} over {compared} numeric fields "
        f"(band {band:.0e}; {unstable} unstable negative-control fields excluded "
        f"by magnitude > {UNSTABLE_MAGNITUDE:.0e})"
    )
    if not ok:
        failures += 1
    for rel, name, key, va, vb in worst[:5]:
        print(f"     {rel:.2e}  {name}{key}  data={va!r}  data_mac={vb!r}")

    # The negative controls must still violate on both hosts, at the same
    # multiplier -- that is the part of them which is a claim, not a number.
    try:
        ha = json.loads((DATA / "maxprinciple.json").read_text())
        hb = json.loads((DATA_MAC / "maxprinciple.json").read_text())
    except FileNotFoundError:
        ha = hb = None
    if ha and hb:
        def firsts(rec):
            return {
                (r["mesh"], r["ic"]): r["first_violating_multiplier"]
                for r in rec["rows"]
                if r.get("summary")
            }
        same = firsts(ha) == firsts(hb)
        print(
            f"{'PASS' if same else 'FAIL'} cross-host negative controls: "
            f"first violating multiplier identical on both hosts "
            f"({sorted(set(firsts(ha).values()))})"
        )
        if not same:
            failures += 1

    # The digest is expected to DIFFER across architectures and to be identical
    # within each. Both halves are asserted.
    try:
        ra = json.loads((DATA / "rank_ladder.json").read_text())
        rb = json.loads((DATA_MAC / "rank_ladder.json").read_text())
    except FileNotFoundError:
        ra = rb = None
    if ra and rb:
        da, db = ra["digests"], rb["digests"]
        within = ra["bitwise_identical"] and rb["bitwise_identical"]
        print(
            f"{'PASS' if within else 'FAIL'} cross-host rank ladder: bitwise "
            f"identical within each host (data {sorted(set(da.values()))}, "
            f"data_mac {sorted(set(db.values()))})"
        )
        if not within:
            failures += 1
        across = set(da.values()) != set(db.values())
        print(
            f"NOTE cross-host digest is "
            f"{'per-architecture, as RESULTS.md states' if across else 'the same on both hosts'}"
            f": {sorted(set(da.values()))} vs {sorted(set(db.values()))}"
        )
    return failures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", action="store_true", help="execute the cases into data/")
    ap.add_argument("--plot", action="store_true", help="regenerate plots/ from data/")
    ap.add_argument("--check", action="store_true", help="re-assert the pass bands from data/")
    ap.add_argument(
        "--cross-host",
        action="store_true",
        help="compare data/ against data_mac/ field by field",
    )
    ap.add_argument("--max-secs", type=float, default=900.0, help="per-case wall-clock cap")
    ap.add_argument("--only", default=None, help="comma-separated case names to run")
    args = ap.parse_args()
    if not (args.run or args.plot or args.check or args.cross_host):
        args.plot = args.check = True

    failures = 0
    if args.run:
        failures += run_all(args.max_secs, args.only.split(",") if args.only else None)
    if args.check:
        failures += check()
    if args.cross_host:
        failures += cross_host()
    if args.plot:
        plot()
    if failures:
        print(f"CHECKS FAILED: {failures}")
        sys.exit(1)
    print("CHECKS PASSED" if (args.check or args.run or args.cross_host) else "done")


if __name__ == "__main__":
    main()
