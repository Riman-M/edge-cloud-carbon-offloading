"""Exact policies on small instances of the calibration week (RQ3).

Each instance is a short window of consecutive 1-minute slots cut from one
replicate of the calibration week. On every instance the script runs the five
online policies (compiled kernel) and the exact optimum (sim/exact.py), which
is lexicographic: first the fewest rejected tasks, then the least linearised
carbon estimate among placements with that many rejections. Policies are
compared the same way: rejections first, and carbon only between placements
with the same number of rejections.

Bound check: no policy may reject fewer tasks than the solver's lower bound on
rejections, and no policy with the exact solution's rejections may have less
carbon than the solver's lower bound on carbon (relative tolerance 1e-6). A
violation stops the run. The solver stops within a relative gap of 1e-4 of
its lower bound (MIP_REL_GAP in sim/exact.py), so gap_to_exact_pct can be very
slightly negative; gap_to_bound_pct, against the lower bound, cannot.

Revision of 10 December 2026, after a first partial run and before any
held-out data: that run used one objective with a rejection penalty. Wherever
tasks were rejected, the penalty made the solver's tolerance far larger than
the carbon itself, so the carbon of the "exact" solution was not optimised,
and the per-task carbon costs (about 1e-4 g) were near the solver's absolute
tolerances. The two-stage, rescaled form fixes both. The myopic exact policy
is no longer run here: with the 1-minute window chosen by the pilot it solves
the same program as the full one, only with a shorter time limit.
Drift-plus-penalty equals carbon-greedy within one window by construction,
because its virtual queues update only at slot boundaries; it is kept as a
check.

Instances (fixed before this script is first run):
- Window length: set once by --pilot, then read from
  results/exact-size-selected.csv for every cell. The pilot runs the full
  exact program on the hardest cell (replicate 0, peak window, the largest
  load multiplier, 80 ms allowance, mixed data) for windows of 1, 2, 5, 10,
  15, 30 and 60 minutes, in that order, and selects the longest window whose
  model build and both solver stages finish as optimal within the time limit
  (600 s). It stops at the first window that does not. If not even the
  1-minute window does, the 1-minute window is used: it is a single slot, the
  smallest instance the model has, and instances that reach the limit are
  reported with the solver's lower bounds rather than dropped. Each of the two
  solver stages has its own 600 s limit.
- Window start: per replicate, one peak window and one random window. The
  peak window is centred on the minute of the week with the largest expected
  execution demand in the unthinned trace (invocations times mean duration),
  the same minute for every replicate. The random window starts at a minute
  drawn uniformly from the week with a generator seeded by the replicate.
- Load multiplier: 1, 4 and 16 times the reference thinning fraction, thinned
  on the window's arrivals only, against the replicate's fixed edge fleet.
  At the reference fraction edge capacity rarely binds (mean utilisation about
  5 percent in the calibration sweep), so without the higher multipliers every
  task could be placed independently and the exact optimum would equal
  carbon-greedy by construction. Decided 10 December 2026, after the
  calibration sweep and before any held-out data.
- Other factors: allowance 20, 40 and 80 ms; mixed data; power network
  model; surveyed edge PUE; fitted latency.

The always-on attributed basis is not reported here: it adds the idle power
of the installed edge fleet over the whole week, the same constant for every
policy, so it says nothing about a short window.

Usage:
    python scripts/run_exact.py --fraction 0.002 --ci-column carbon_intensity --pilot
    python scripts/run_exact.py --fraction 0.002 --ci-column carbon_intensity
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import network                                                   # noqa: E402
from sim.engine import Tasks, World, account                              # noqa: E402
from sim.exact import estimate_matrix, place_full                         # noqa: E402
from sim.experiment import (WEEK_SLOTS, arrival_slots, peak_slot, prepare,  # noqa: E402
                            window_tasks)
from sim.fast import place_fast                                           # noqa: E402
from sim.scenario import SLOTS_PER_DAY                                    # noqa: E402

WINDOW = "calibration-april-2021"
PILOT_MINUTES = (1, 2, 5, 10, 15, 30, 60)
MULTIPLIERS = (1, 4, 16)
ALLOWANCES_MS = (20.0, 40.0, 80.0)
DATA = "mixed"
DPP_TARGET = 0.7
ONLINE = ("local-only", "cloud-only", "latency-greedy", "carbon-greedy", "drift-plus-penalty")
BOUND_TOL = 1e-6


def window_starts(seed, minutes, peak):
    peak_start = int(np.clip(peak - minutes // 2, 0, WEEK_SLOTS - minutes))
    rng = np.random.default_rng([seed, 5])
    return [("peak", peak_start), ("random", int(rng.integers(0, WEEK_SLOTS - minutes + 1)))]


def instance(ctx, slots, seed, start, minutes, mult, allowance_ms) -> Tasks:
    return window_tasks(ctx, slots, seed, start, minutes, mult, allowance_ms, DATA)


def world(ctx, seed, jpb):
    return World(sites=ctx.site_sets[seed], rtt_ms=ctx.rtt, ci=ctx.ci,
                 net_j_per_byte=jpb, horizon_slots=ctx.horizon)


def run_instance(ctx, t, seed, jpb, dpp_vs, time_limit_s):
    """All policies on one instance. Returns rows, with the bound check applied."""
    est = estimate_matrix(world(ctx, seed, jpb), t)

    w = world(ctx, seed, jpb)
    choice, status, _, info = place_full(w, t, time_limit_s)
    runs = [("exact", None, w, choice, info["build_s"] + info["solve_s"], status)]
    for name in ONLINE:
        for v in (dpp_vs if name == "drift-plus-penalty" else [None]):
            w = world(ctx, seed, jpb)
            t0 = time.perf_counter()
            c = place_fast(w, t, name, v=v or 1.0, target=DPP_TARGET)
            runs.append((name, v, w, c, time.perf_counter() - t0, None))

    r_star, r_lb = info["rejected"], info["rejection_lower_bound"]
    c_star, c_lb = info["carbon_g"], info["carbon_lower_bound_g"]
    rows = []
    for name, v, w, c, runtime, st in runs:
        placed = c >= 0
        rej = int((~placed).sum())
        carbon = float(est[np.nonzero(placed)[0], c[placed]].sum())
        if rej < r_lb:
            raise SystemExit(f"ERROR: bound check failed: {name} rejects {rej} tasks, below the "
                             f"lower bound {r_lb} (seed {seed})")
        if rej == r_star and carbon < c_lb - BOUND_TOL * abs(c_lb):
            raise SystemExit(f"ERROR: bound check failed: {name} carbon {carbon!r} g is below the "
                             f"lower bound {c_lb!r} g (seed {seed})")
        same = rej == r_star
        r = account(w, t, c)
        rows.append({
            "policy": name, "dpp_v": v, "status": st, "runtime_s": runtime,
            "status_rejections": info["status_rejections"] if name == "exact" else None,
            "status_carbon": info["status_carbon"] if name == "exact" else None,
            "rejected": rej, "extra_rejections": rej - r_star,
            "estimate_g": carbon,
            "gap_to_exact_pct": 100.0 * (carbon - c_star) / c_star if same else np.nan,
            "gap_to_bound_pct": 100.0 * (carbon - c_lb) / c_lb if same else np.nan,
            "rejection_lower_bound": r_lb, "carbon_lower_bound_g": c_lb,
            "solver_mip_gap": info["mip_gap"],
            "variables": info["variables"] if name == "exact" else np.nan,
            **{k: val for k, val in r.items()
               if k not in ("sites", "carbon_attributed_edge_always_on_g")},
        })
    return rows


def pilot(ctx, slots, peak, jpb, dpp_vs, time_limit_s):
    rows = []
    for minutes in PILOT_MINUTES:
        start = window_starts(0, minutes, peak)[0][1]
        t = instance(ctx, slots, 0, start, minutes, max(MULTIPLIERS), max(ALLOWANCES_MS))
        w = world(ctx, 0, jpb)
        _, status, _, info = place_full(w, t, time_limit_s)
        total = info["build_s"] + info["solve_s"]
        ok = status == "optimal" and total <= time_limit_s
        rows.append({"minutes": minutes, "tasks": len(t), "variables": info["variables"],
                     "status": status, "build_s": info["build_s"], "solve_s": info["solve_s"],
                     "solve_rejections_s": info["solve_rejections_s"],
                     "solve_carbon_s": info["solve_carbon_s"], "within_limit": ok})
        print(f"{minutes} min: {len(t)} tasks, {info['variables']} variables, {status}, "
              f"build {info['build_s']:.1f} s, solve {info['solve_s']:.1f} s", flush=True)
        if not ok:
            break
    pd.DataFrame(rows).to_csv(Path("results") / "exact-size-pilot.csv", index=False)
    print(f"\nSelected window: {selected_minutes()} minutes (results/exact-size-selected.csv)")


def selected_minutes() -> int:
    """Window length from the pilot: the longest window solved as optimal within the
    limit, or the 1-minute window (one slot, the smallest instance) if none was.
    Written to results/exact-size-selected.csv with the rule that chose it."""
    pilot_file = Path("results") / "exact-size-pilot.csv"
    if not pilot_file.exists():
        raise SystemExit(f"ERROR: {pilot_file} not found; run with --pilot first")
    p = pd.read_csv(pilot_file)
    ok = p[p["within_limit"].astype(bool)]
    if len(ok):
        minutes, rule = int(ok["minutes"].max()), "longest window solved as optimal within the limit"
    else:
        minutes, rule = min(PILOT_MINUTES), "smallest window; none solved as optimal within the limit"
    pd.DataFrame({"minutes": [minutes], "rule": [rule]}).to_csv(
        Path("results") / "exact-size-selected.csv", index=False)
    return minutes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--ci-column")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--time-limit", type=float, default=600.0)
    p.add_argument("--pilot", action="store_true", help="choose the window length, then stop")
    args = p.parse_args()

    sel = Path("results") / "dpp-v-selected.csv"
    if not sel.exists():
        raise SystemExit(f"ERROR: {sel} not found; run scripts/calibrate_dpp.py first")
    dpp_vs = [float(v) for v in pd.read_csv(sel)["dpp_v"]]

    ctx = prepare(WINDOW, args.fraction, seeds=1 if args.pilot else args.seeds,
                  ci_column=args.ci_column)
    slots = arrival_slots(ctx)
    peak = peak_slot(ctx, slots)
    jpb = network.joules_per_byte("power", 2021)
    print(f"peak minute of the week: {peak} (day {peak // SLOTS_PER_DAY + 1}, "
          f"{peak % SLOTS_PER_DAY // 60:02d}:{peak % 60:02d} UTC)", flush=True)

    # compile the kernel once so its runtime is not charged to the first instance
    t = instance(ctx, slots, 0, window_starts(0, 1, peak)[0][1], 1, 1, 80.0)
    for name in ONLINE:
        place_fast(world(ctx, 0, jpb), t, name, v=1.0, target=DPP_TARGET)

    if args.pilot:
        pilot(ctx, slots, peak, jpb, dpp_vs, args.time_limit)
        return

    minutes = selected_minutes()
    out = Path("results") / f"exact-{WINDOW}.csv"
    rows = []
    for seed in range(args.seeds):
        for kind, start in window_starts(seed, minutes, peak):
            for mult in MULTIPLIERS:
                for allowance in ALLOWANCES_MS:
                    t = instance(ctx, slots, seed, start, minutes, mult, allowance)
                    t0 = time.perf_counter()
                    res = run_instance(ctx, t, seed, jpb, dpp_vs, args.time_limit)
                    for r in res:
                        rows.append({"seed": seed, "window_kind": kind, "start_slot": start,
                                     "minutes": minutes, "load_multiplier": mult,
                                     "allowance_ms": allowance, "data": DATA,
                                     "network_model": "power", "edge_pue": "survey", **r})
                    pd.DataFrame(rows).to_csv(out, index=False)
                    ex = res[0]
                    print(f"seed {seed} {kind} x{mult} {allowance:.0f} ms: {ex['tasks']} tasks, "
                          f"exact {ex['status']} in {ex['runtime_s']:.1f} s, "
                          f"instance {time.perf_counter() - t0:.1f} s", flush=True)
    print(f"\nWrote {out} ({len(rows)} rows); bound check passed on every instance.")


if __name__ == "__main__":
    main()
