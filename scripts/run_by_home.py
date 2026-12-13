"""Per-home-site breakdown of local-only and carbon-greedy for one window.

Added on 13 December 2026, after the held-out runs, to break the saving down
by home region (RQ2: the carbon-intensity gap between grids). It is therefore
exploratory. It changes no placement or result of the sweep: it runs the same
code on the same tasks and checks that its totals match account() exactly.

Cells: every seed, load level, data volume and allowance, with the power
network model, surveyed edge PUE and fitted latency (the factors that cannot
change which grid a task runs on are held at their primary level).

For each cell and policy, one row per home site goes to
results/by-home-<window>.csv: tasks, shares run locally, at a peer edge and in
the cloud, the dynamic carbon of its tasks (execution, shared in each site and
slot by core-seconds, plus transmission), the mean carbon intensity of the
home grid and of the grid where its tasks ran, and task counts to every site.

--exclude-destination SITE (added 13 December 2026, after the per-home results;
exploratory): no task from another home may run at SITE, which is done by
setting the round trip from every other site to SITE to infinity. SITE still
runs its own tasks. Output: results/by-home-<window>-without-<SITE>.csv. Every
row also carries the run's totals from account() on all three bases (columns
starting run_), so savings can be compared on each basis.

Usage:
    python scripts/run_by_home.py --window held-out-january-2021 --held-out --fraction 0.002 --ci-column carbon_intensity
    python scripts/run_by_home.py --window held-out-january-2021 --held-out --fraction 0.002 --ci-column carbon_intensity --exclude-destination edge-BPAT
"""

import argparse
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import network                                          # noqa: E402
from sim.engine import World, account, by_home                   # noqa: E402
from sim.experiment import prepare, replicate, tasks_for         # noqa: E402
from sim.fast import place_fast                                  # noqa: E402
from sim.scenario import DATA_LEVELS, LOAD_LEVELS                # noqa: E402

ALLOWANCES_MS = (0.0, 20.0, 40.0, 80.0)
DATA_CHOICES = tuple(DATA_LEVELS) + ("mixed",)
POLICIES = ("local-only", "carbon-greedy")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--window", required=True)
    p.add_argument("--held-out", action="store_true")
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--ci-column")
    p.add_argument("--year", type=int, default=2021)
    p.add_argument("--exclude-destination", metavar="SITE")
    args = p.parse_args()

    ctx = prepare(args.window, args.fraction, args.seeds, held_out=args.held_out,
                  ci_column=args.ci_column)
    jpb = network.joules_per_byte("power", args.year)
    rtt = ctx.rtt.copy()
    if args.exclude_destination:
        names = [s.name for s in ctx.site_sets[0]]
        if args.exclude_destination not in names:
            raise SystemExit(f"ERROR: unknown site {args.exclude_destination}; sites are {names}")
        x = names.index(args.exclude_destination)
        rtt[np.arange(len(names)) != x, x] = np.inf
    rows = []
    for seed in range(args.seeds):
        drawn = replicate(ctx, seed)
        sites = ctx.site_sets[seed]
        for load in LOAD_LEVELS:
            for data in DATA_CHOICES:
                # free the previous cell's task arrays before building the next ones,
                # so two task sets of about 0.5 GB are never held at once
                t = w = choice = None
                gc.collect()
                t = tasks_for(ctx, seed, load, data, drawn)
                for allowance in ALLOWANCES_MS:
                    t.budget_ms = t.work_s * 1000.0 + allowance
                    for name in POLICIES:
                        w = World(sites=sites, rtt_ms=rtt, ci=ctx.ci,
                                  net_j_per_byte=jpb, horizon_slots=ctx.horizon)
                        choice = place_fast(w, t, name)
                        total = account(w, t, choice)
                        parts = by_home(w, t, choice)
                        if args.exclude_destination:
                            got_there = sum(r.get(f"to_{args.exclude_destination}", 0) for r in parts
                                            if r["home_site"] != args.exclude_destination)
                            if got_there:
                                raise SystemExit(f"ERROR: {got_there} tasks reached the excluded site")
                        got = sum(r["dynamic_g"] for r in parts)
                        if abs(got - total["carbon_dynamic_g"]) > 1e-9 * abs(total["carbon_dynamic_g"]):
                            raise SystemExit(f"ERROR: per-home carbon {got!r} does not add up to "
                                             f"{total['carbon_dynamic_g']!r} (seed {seed})")
                        if sum(r["placed"] for r in parts) != total["placed"]:
                            raise SystemExit("ERROR: per-home placed tasks do not add up")
                        for r in parts:
                            rows.append({"window": args.window, "seed": seed, "load": load,
                                         "data": data, "allowance_ms": allowance,
                                         "network_model": "power", "edge_pue": "survey",
                                         "latency_model": "fitted", "policy": name,
                                         "excluded_destination": args.exclude_destination or "",
                                         **r,
                                         "run_carbon_dynamic_g": total["carbon_dynamic_g"],
                                         "run_carbon_attributed_g": total["carbon_attributed_g"],
                                         "run_carbon_attributed_edge_always_on_g":
                                             total["carbon_attributed_edge_always_on_g"]})
            print(f"seed {seed} load {load}: {len(rows)} rows", flush=True)
        t = w = choice = drawn = None
        gc.collect()

    suffix = f"-without-{args.exclude_destination}" if args.exclude_destination else ""
    out = Path("results") / f"by-home-{args.window}{suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
