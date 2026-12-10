"""Exact policies on small instances of the calibration week (RQ3).

Each instance is a short window of consecutive 1-minute slots cut from one
replicate of the calibration week. On every instance the script runs the five
online policies (compiled kernel), the myopic exact policy (one integer
program per slot) and the full exact optimum (one integer program for the
whole window), and scores all of them on the same linear objective: the
linearised carbon estimate plus a rejection penalty larger than any total
estimate (sim/exact.py).

Bound check: no policy may score below the solver's lower bound for the full
program. A violation stops the run. The solver stops within a relative gap of
1e-4 of its lower bound (MIP_REL_GAP in sim/exact.py), so gap_to_exact_pct can
be very slightly negative; gap_to_bound_pct, against the lower bound, cannot.

Instances (fixed before this script is first run):
- Window length: set once by --pilot, then read from
  results/exact-size-selected.csv for every cell. The pilot runs the full
  exact program on the hardest cell (replicate 0, peak window, the largest
  load multiplier, 80 ms allowance, mixed data) for windows of 1, 2, 5, 10,
  15, 30 and 60 minutes, in that order, and selects the longest window whose
  model build and solve finish as optimal within the time limit (600 s). It
  stops at the first window that does not.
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
from sim.exact import (estimate_matrix, linear_objective, penalty,        # noqa: E402
                       place_full, place_myopic)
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
BOUND_TOL = 1e-7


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
    w0 = world(ctx, seed, jpb)
    est = estimate_matrix(w0, t)
    m = penalty(est)

    w = world(ctx, seed, jpb)
    choice, status, obj, info = place_full(w, t, time_limit_s)
    runs = [("exact-full", None, w, choice, info["build_s"] + info["solve_s"], status, info)]

    w = world(ctx, seed, jpb)
    choice, status, _, minfo = place_myopic(w, t)
    runs.append(("exact-myopic", None, w, choice, minfo["build_s"] + minfo["solve_s"], status, minfo))

    for name in ONLINE:
        for v in (dpp_vs if name == "drift-plus-penalty" else [None]):
            w = world(ctx, seed, jpb)
            t0 = time.perf_counter()
            choice = place_fast(w, t, name, v=v or 1.0, target=DPP_TARGET)
            runs.append((name, v, w, choice, time.perf_counter() - t0, None, None))

    bound = info["dual_bound"]
    if not np.isfinite(bound):
        raise SystemExit("ERROR: the solver returned no lower bound")
    exact_rej = int((runs[0][3] < 0).sum())
    exact_est = obj - m * exact_rej
    bound_est = bound - m * exact_rej
    rows = []
    for name, v, w, choice, runtime, status, inf in runs:
        score = linear_objective(est, choice, m)
        if score < bound - BOUND_TOL * max(1.0, abs(bound)):
            raise SystemExit(f"ERROR: bound check failed: {name} scores {score!r} below the "
                             f"lower bound {bound!r} (seed {seed})")
        rej = int((choice < 0).sum())
        est_g = score - m * rej
        r = account(w, t, choice)
        rows.append({
            "policy": name, "dpp_v": v, "status": status, "runtime_s": runtime,
            "rejected": rej, "extra_rejections": rej - exact_rej,
            "objective": score, "estimate_g": est_g,
            "gap_to_exact_pct": 100.0 * (est_g - exact_est) / exact_est if rej == exact_rej else np.nan,
            "gap_to_bound_pct": 100.0 * (est_g - bound_est) / bound_est if rej == exact_rej else np.nan,
            "solver_lower_bound": bound, "solver_mip_gap": info["mip_gap"],
            "variables": info["variables"] if name == "exact-full" else np.nan,
            **{k: val for k, val in r.items()
               if k not in ("sites", "carbon_attributed_edge_always_on_g")},
        })
    return rows


def pilot(ctx, slots, peak, jpb, dpp_vs, time_limit_s):
    rows, chosen = [], None
    for minutes in PILOT_MINUTES:
        start = window_starts(0, minutes, peak)[0][1]
        t = instance(ctx, slots, 0, start, minutes, max(MULTIPLIERS), max(ALLOWANCES_MS))
        w = world(ctx, 0, jpb)
        _, status, _, info = place_full(w, t, time_limit_s)
        total = info["build_s"] + info["solve_s"]
        ok = status == "optimal" and total <= time_limit_s
        rows.append({"minutes": minutes, "tasks": len(t), "variables": info["variables"],
                     "status": status, "build_s": info["build_s"], "solve_s": info["solve_s"],
                     "within_limit": ok})
        print(f"{minutes} min: {len(t)} tasks, {info['variables']} variables, {status}, "
              f"build {info['build_s']:.1f} s, solve {info['solve_s']:.1f} s", flush=True)
        if not ok:
            break
        chosen = minutes
    pd.DataFrame(rows).to_csv(Path("results") / "exact-size-pilot.csv", index=False)
    if chosen is None:
        raise SystemExit("ERROR: even the 1-minute window does not solve within the limit")
    pd.DataFrame({"minutes": [chosen]}).to_csv(Path("results") / "exact-size-selected.csv", index=False)
    print(f"\nSelected window: {chosen} minutes (results/exact-size-selected.csv)")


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

    size_file = Path("results") / "exact-size-selected.csv"
    if not size_file.exists():
        raise SystemExit(f"ERROR: {size_file} not found; run with --pilot first")
    minutes = int(pd.read_csv(size_file)["minutes"].iloc[0])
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
                    full = res[0]
                    cg = next(r for r in res if r["policy"] == "carbon-greedy")
                    print(f"seed {seed} {kind} x{mult} {allowance:.0f} ms: {full['tasks']} tasks, "
                          f"exact {full['status']} in {full['runtime_s']:.1f} s, "
                          f"exact rejects {full['rejected']}, carbon-greedy extra rejections "
                          f"{cg['extra_rejections']}, instance {time.perf_counter() - t0:.1f} s",
                          flush=True)
    print(f"\nWrote {out} ({len(rows)} rows); bound check passed on every instance.")


if __name__ == "__main__":
    main()
