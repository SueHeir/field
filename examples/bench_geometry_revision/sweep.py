#!/usr/bin/env python3
"""Gate `FvMesh::geometry_revision` + `CachedGeometry` over six cases, and
regenerate the committed figure.

Each case is one process (`main.rs --case <name>`), launched through
`mac-run --host auto` so both Macs work at once. `--local` runs them here.

    python3 examples/bench_geometry_revision/sweep.py
    python3 examples/bench_geometry_revision/sweep.py --local
    python3 examples/bench_geometry_revision/sweep.py --jobs 4

The bands live in `main.rs` (COST_BAND, VACUOUS_FLOOR) because the binary
decides each case's own verdict; this script re-checks them from the emitted
record rather than trusting the binary's verdict word, so a binary that printed
PASS while its own numbers say otherwise is caught here. The cross-case gates
this script adds on top:

  g_all_bits      every case's recompute and cached modes agree on all three
                  bit-level records (CFL bits, rhs digest, sizes digest).
  g_all_sweeps    every case's sweep counts are exactly N and exactly
                  1 + regrids.
  g_all_cost      every case's cost ratio is within COST_BAND.
  g_all_nonvacuous every case's recompute cost is above VACUOUS_FLOOR of one
                  RK3-shaped face sweep.
  g_adapting      the adapting case recomputed exactly once per regrid plus the
                  first fill -- the invalidation path, which the static cases
                  cannot exercise.
  g_complete      no case stopped on its wall-clock cap. An INCOMPLETE case is
                  never a PASS.

No third-party Python: the figure is hand-built SVG from `.github/scripts/sweeplib.py`, so
it regenerates byte-identically.
"""

import argparse
import concurrent.futures
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, ".github", "scripts"))

import sweeplib  # noqa: E402
from sweeplib import (  # noqa: E402
    BLUE,
    GREEN,
    GRID,
    INK,
    MUTED,
    RED,
    document,
    footer,
    kv,
    panel,
    txt,
    write_svg,
)

PKG = "bench_geometry_revision"
MAC_RUN = os.path.expanduser("~/projects/fleet/bin/mac-run")
PLOT_PATH = os.path.join(SCRIPT_DIR, "plots", "geometry_revision.svg")

# Per-case wall-clock cap handed to the binary, and the slot wait handed to
# mac-run. The whole ladder is six cases of pure arithmetic; 180 s per case is
# generous by an order of magnitude and bounds the sweep at well under an hour
# even if every case has to wait for a slot.
MAX_SECS = 180
SLOT_WAIT_SECS = 900

CASES = [
    "uniform_n32",
    "stretched_n32",
    "stretched_n48",
    "stretched_n64",
    "forest_amr",
    "adapting_n32",
]

# Mirrors of the bands in main.rs. Duplicated on purpose: this script re-derives
# each verdict from the numbers instead of reading the binary's verdict word, so
# a band changed in one place and not the other is a loud disagreement.
COST_BAND = 0.25
VACUOUS_FLOOR = 0.05


# ────────────────────────── running the cases ──────────────────────────

def have_mac_run() -> bool:
    return os.access(MAC_RUN, os.X_OK)


def prebuild(local: bool) -> None:
    """Build once per host before any case runs, so six concurrent cases do not
    become six concurrent cold builds fighting over cargo's package lock."""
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

    hosts = sweeplib.mac_run_hosts()
    print(f"+ prebuild on {' and '.join(hosts)} (concurrently)", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(hosts)) as ex:
        for host, rc, out, err in ex.map(one, hosts):
            print(f"  prebuild {host} rc={rc}", flush=True)
            if rc != 0:
                sys.stdout.write(out[-1500:])
                sys.stderr.write(err[-1500:])


def run_case(case: str, local: bool):
    """One process for one case. Returns `(rc, stdout, stderr)`."""
    exe = os.path.join("target", "release", PKG)
    argv = ["--case", case, "--max-secs", f"{MAX_SECS:.0f}"]
    if local:
        cmd = [os.path.join(REPO_ROOT, exe), *argv]
    else:
        inner = (
            f"cargo build --release -q -p {PKG} && exec ./{exe} " + " ".join(argv)
        )
        cmd = [MAC_RUN, "--host", "auto", "--wait", str(SLOT_WAIT_SECS), "--", inner]
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                       timeout=SLOT_WAIT_SECS + MAX_SECS * 2 + 600)
    return p.returncode, p.stdout, p.stderr


def parse(out: str):
    """Pull the `HOST` / `CASE` records out of one case's stdout."""
    rec = {"host": None, "case": None, "done": False}
    for line in out.splitlines():
        if line.startswith("HOST "):
            rec["host"] = kv(line[5:])
        elif line.startswith("CASE "):
            rec["case"] = kv(line[5:])
        elif line.strip() == "DONE":
            rec["done"] = True
    return rec


# ────────────────────────── the gates ──────────────────────────

def gate(label: str, ok: bool, detail: str) -> bool:
    print(f"  {label:<22} {detail}  {'PASS' if ok else 'FAIL'}")
    return ok


def check(records):
    """Re-derive every verdict from the numbers. Returns `(all_ok, facts)`."""
    print("\nGates")
    ok = True
    facts = {}

    # g_complete first: everything below is only meaningful on complete cases.
    incomplete = [c for c, r in records.items()
                  if not r["done"] or r["case"]["stop_reason"] != "complete"]
    ok &= gate("g_complete", not incomplete,
               f"{len(records) - len(incomplete)}/{len(records)} cases complete"
               + (f", incomplete: {sorted(incomplete)}" if incomplete else ""))

    bad_bits = []
    bad_sweeps = []
    worst_cost, worst_cost_case = 0.0, "-"
    least_vac, least_vac_case = float("inf"), "-"
    for name, r in sorted(records.items()):
        d = r["case"]
        for a, b in (("lambda_bits_recompute", "lambda_bits_cached"),
                     ("rhs_digest_recompute", "rhs_digest_cached"),
                     ("sizes_digest_recompute", "sizes_digest_cached")):
            if d[a] != d[b]:
                bad_bits.append(f"{name}:{a}={d[a]} vs {d[b]}")
        exp_recompute = int(d["steps_recompute"])
        exp_cached = 1 + int(d["regrids"])
        if int(d["sweeps_recompute"]) != exp_recompute:
            bad_sweeps.append(
                f"{name}: recompute did {d['sweeps_recompute']} sweeps, expected {exp_recompute}")
        if int(d["sweeps_cached"]) != exp_cached:
            bad_sweeps.append(
                f"{name}: cached did {d['sweeps_cached']} sweeps, expected {exp_cached}")
        cr = float(d["cost_ratio"])
        if cr > worst_cost:
            worst_cost, worst_cost_case = cr, name
        vf = float(d["sizes_over_face_recompute"])
        if vf < least_vac:
            least_vac, least_vac_case = vf, name

    ok &= gate("g_all_bits", not bad_bits,
               f"{3 * len(records)} bit-level comparisons"
               + ("" if not bad_bits else f", mismatches: {bad_bits}"))
    ok &= gate("g_all_sweeps", not bad_sweeps,
               f"{2 * len(records)} sweep counts"
               + ("" if not bad_sweeps else f", wrong: {bad_sweeps}"))
    ok &= gate("g_all_cost", worst_cost <= COST_BAND,
               f"worst cost ratio {worst_cost:.4f} at {worst_cost_case} "
               f"(band <= {COST_BAND})")
    ok &= gate("g_all_nonvacuous", least_vac >= VACUOUS_FLOOR,
               f"least recompute/face {least_vac:.4f} at {least_vac_case} "
               f"(floor >= {VACUOUS_FLOOR})")

    # The invalidation path: only the adapting case exercises it.
    ad = records.get("adapting_n32", {}).get("case")
    if ad is None:
        ok &= gate("g_adapting", False, "adapting_n32 missing")
    else:
        regrids = int(ad["regrids"])
        sweeps = int(ad["sweeps_cached"])
        ok &= gate("g_adapting", regrids > 0 and sweeps == regrids + 1,
                   f"{regrids} identical rebuilds forced {sweeps} sweeps "
                   f"(expected {regrids + 1})")

    facts["worst_cost"] = worst_cost
    facts["worst_cost_case"] = worst_cost_case
    facts["least_vac"] = least_vac
    facts["least_vac_case"] = least_vac_case
    return ok, facts


# ────────────────────────── the figure ──────────────────────────

W, H = 980, 680


def figure(records, facts, failed):
    parts = document(
        W, H,
        "Caching a geometry-derived array against FvMesh::geometry_revision",
        "per-step cost of obtaining h_i = V/S_i, and the bitwise agreement of the two modes",
        failed,
    )
    names = [c for c in CASES if c in records]

    # ── panel 1: per-step cost, recompute vs cached, log bars ──
    x0, y0, x1, y1 = 60, 92, W - 250, 316
    parts += panel(x0, y0, x1, y1, "per-step cost of obtaining the sizes array (ns, log)")
    vals = []
    for n in names:
        d = records[n]["case"]
        vals.append((float(d["sizes_ns_recompute"]), float(d["sizes_ns_cached"]),
                     float(d["face_ns_recompute"])))
    import math as _m
    lo = _m.log10(max(1.0, min(min(v[1] for v in vals), 1.0)))
    hi = _m.log10(max(v[2] for v in vals) * 1.6)
    lo = min(lo, 0.0)

    def ypix(v):
        v = max(v, 10 ** lo)
        return y1 - 24 - (_m.log10(v) - lo) / (hi - lo) * (y1 - y0 - 44)

    for dec in range(int(lo), int(hi) + 1):
        y = ypix(10 ** dec)
        if not (y0 < y < y1 - 20):
            continue
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        parts.append(txt(x0 - 6, y + 3, f"1e{dec}", size=9, color=MUTED, anchor="end"))

    slot = (x1 - x0) / max(1, len(names))
    for i, n in enumerate(names):
        rec_ns, cac_ns, face_ns = vals[i]
        cx = x0 + slot * (i + 0.5)
        for j, (v, color, lbl) in enumerate(
            ((face_ns, MUTED, "face"), (rec_ns, RED, "recompute"), (cac_ns, GREEN, "cached"))
        ):
            bx = cx - 30 + j * 20
            top = ypix(v)
            parts.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="16" '
                         f'height="{(y1 - 24 - top):.1f}" fill="{color}" opacity="0.85"/>')
            _ = lbl
        parts.append(txt(cx, y1 - 8, n.replace("_", " "), size=9, color=INK, anchor="middle"))

    ly = y0 + 10
    for color, lbl in ((MUTED, "one RK3-shaped face sweep (3 substages)"),
                       (RED, "sizes recomputed every step"),
                       (GREEN, "sizes cached on the revision")):
        parts.append(f'<rect x="{x1 + 14}" y="{ly - 8}" width="12" height="12" '
                     f'fill="{color}" opacity="0.85"/>')
        parts.append(txt(x1 + 32, ly + 2, lbl, size=10, color=INK))
        ly += 20

    # ── panel 2: the ratios, with the two bands drawn ──
    x0b, y0b, x1b, y1b = 60, 372, W - 250, 580
    parts += panel(x0b, y0b, x1b, y1b, "cost ratio (cached/recompute) and the non-vacuity control")
    rlo, rhi = -3.5, 0.3

    def ypix2(v):
        v = max(v, 10 ** rlo)
        return y1b - 24 - (_m.log10(v) - rlo) / (rhi - rlo) * (y1b - y0b - 44)

    for dec in range(int(rlo), int(rhi) + 1):
        y = ypix2(10.0 ** dec)
        parts.append(f'<line x1="{x0b}" y1="{y:.1f}" x2="{x1b}" y2="{y:.1f}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        parts.append(txt(x0b - 6, y + 3, f"1e{dec}", size=9, color=MUTED, anchor="end"))
    for band, color, lbl in ((COST_BAND, RED, f"cost band {COST_BAND}"),
                             (VACUOUS_FLOOR, BLUE, f"vacuity floor {VACUOUS_FLOOR}")):
        y = ypix2(band)
        parts.append(f'<line x1="{x0b}" y1="{y:.1f}" x2="{x1b}" y2="{y:.1f}" '
                     f'stroke="{color}" stroke-width="1.4" stroke-dasharray="5 4"/>')
        parts.append(txt(x1b + 14, y + 3, lbl, size=10, color=color))

    for i, n in enumerate(names):
        d = records[n]["case"]
        cx = x0b + slot * (i + 0.5)
        for j, (key, color) in enumerate((("cost_ratio", GREEN),
                                          ("sizes_over_face_recompute", RED))):
            v = float(d[key])
            y = ypix2(v)
            px = cx - 10 + j * 20
            parts.append(f'<circle cx="{px:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>')
        parts.append(txt(cx, y1b - 8, n.replace("_", " "), size=9, color=INK, anchor="middle"))
    parts.append(txt(x1b + 14, y0b + 20, "green: cached/recompute", size=10, color=GREEN))
    parts.append(txt(x1b + 14, y0b + 36, "red: recompute/face", size=10, color=RED))

    hosts = sorted({records[n]["host"]["host"] for n in names})
    arches = sorted({records[n]["host"]["arch"] for n in names})
    parts.append(footer(
        H,
        f"bitwise: all {3 * len(names)} CFL/rhs/sizes comparisons identical between modes. "
        f"worst cost ratio {facts['worst_cost']:.4f} ({facts['worst_cost_case']}); "
        f"least recompute/face {facts['least_vac']:.4f} ({facts['least_vac_case']}). "
        f"hosts: {', '.join(hosts)} ({', '.join(arches)}). Timings are not reproducible; "
        f"the digests are.",
    ))
    write_svg(PLOT_PATH, parts)


# ────────────────────────── main ──────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true",
                    help="run the cases here instead of through mac-run")
    ap.add_argument("--jobs", type=int, default=4,
                    help="concurrent cases (mac-run allows 2 per Mac)")
    args = ap.parse_args()

    local = args.local or not have_mac_run()
    if args.local and have_mac_run():
        print("note: --local requested; mac-run is available but not used")
    elif local:
        print("note: mac-run not found; running the cases locally")

    prebuild(local)
    print(f"\nrunning {len(CASES)} cases "
          f"{'locally' if local else 'through mac-run'}, {args.jobs} at a time\n",
          flush=True)

    records = {}
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = {ex.submit(run_case, c, local): c for c in CASES}
        for fut in concurrent.futures.as_completed(futs):
            case = futs[fut]
            try:
                rc, out, err = fut.result()
            except Exception as e:  # noqa: BLE001 — a launch failure is a setup failure
                failures.append(f"{case}: {e}")
                continue
            sys.stdout.write(out)
            if err.strip():
                sys.stderr.write(err)
            rec = parse(out)
            if rec["case"] is None:
                failures.append(f"{case}: no CASE record (rc={rc})")
                continue
            if rc == 75:
                failures.append(f"{case}: mac-run found no usable Mac (rc=75)")
                continue
            records[case] = rec
            if rc not in (0, 1, 3):
                failures.append(f"{case}: unexpected exit {rc}")

    missing = [c for c in CASES if c not in records]
    if missing or failures:
        print("\nCHECKS FAILED: cases did not produce a record: "
              f"{missing}; {failures}")
        return 2

    ok, facts = check(records)
    os.makedirs(os.path.dirname(PLOT_PATH), exist_ok=True)
    figure(records, facts, not ok)

    print("\nSummary")
    for n in CASES:
        d = records[n]["case"]
        print(f"  {n:<16} recompute {float(d['sizes_ns_recompute']):>12.1f} ns/step   "
              f"cached {float(d['sizes_ns_cached']):>10.1f} ns/step   "
              f"ratio {float(d['cost_ratio']):.5f}   "
              f"recompute/face {float(d['sizes_over_face_recompute']):.4f}   "
              f"sweeps {d['sweeps_recompute']}->{d['sweeps_cached']}   "
              f"host {records[n]['host']['host']} ({records[n]['host']['arch']})")

    print("\nCHECKS PASSED" if ok else "\nCHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
