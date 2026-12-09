"""Run the factor sweep of the online policies over one experiment window.

Factors: replicate seed, load level, data volume, latency allowance, network
energy model, edge PUE level, policy (drift-plus-penalty for every V given,
at the fixed target utilisation). One row per run goes to
results/sweep-<window>[-latency-robustness].csv.

A placement is computed once and reused for every factor level that cannot
change it: local-only depends on (seed, load); cloud-only and latency-greedy
on (seed, load, allowance); carbon-greedy and drift-plus-penalty on every
factor. Accounting is redone for every row.

--dry-run builds the tasks and times the placement kernel without reading any
carbon-intensity value. Held-out windows need --held-out.

Usage:
    python scripts/run_sweep.py --dry-run --seeds 1 --fraction 0.002
    python scripts/run_sweep.py --fraction 0.002 --dpp-v 1 10 100
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import network                                          # noqa: E402
from sim.engine import World, account                            # noqa: E402
from sim.experiment import edge_utilisation, prepare, replicate, tasks_for  # noqa: E402
from sim.fast import place_fast                                  # noqa: E402
from sim.scenario import DATA_LEVELS, LOAD_LEVELS, nearest_cloud_pue  # noqa: E402

ALLOWANCES_MS = (0.0, 20.0, 40.0, 80.0)
NET_MODELS = ("power", "intensity")
EDGE_PUE_LEVELS = ("survey", "nearest-cloud")
DATA_CHOICES = tuple(DATA_LEVELS) + ("mixed",)
DPP_TARGET = 0.7


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--window", default="calibration-april-2021")
    p.add_argument("--held-out", action="store_true")
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--latency-robustness", action="store_true")
    p.add_argument("--dpp-v", type=float, nargs="*", default=[])
    p.add_argument("--ci-column")
    p.add_argument("--year", type=int, default=2021)
    args = p.parse_args()

    ctx = prepare(args.window, args.fraction, args.seeds, held_out=args.held_out,
                  latency_robustness=args.latency_robustness,
                  read_carbon=not args.dry_run, ci_column=args.ci_column)

    if args.dry_run:
        t = tasks_for(ctx, 0, 1.0, "1kB")
        t.budget_ms = t.work_s * 1000.0 + 80.0
        w = World(sites=ctx.site_sets[0], rtt_ms=ctx.rtt, ci=np.zeros((len(ctx.regions), ctx.hours)),
                  net_j_per_byte=0.0, horizon_slots=ctx.horizon)
        a = time.time()
        place_fast(w, t, "latency-greedy")
        mb = sum(getattr(t, f).nbytes for f in ("slot", "home", "work_s", "nbytes", "budget_ms")) / 1e6
        print(f"dry run: {len(t)} tasks, task arrays {mb:.0f} MB, "
              f"one placement {time.time() - a:.1f} s (no carbon values read)")
        return

    rows = []
    for seed in range(args.seeds):
        drawn = replicate(ctx, seed)
        base_sites = ctx.site_sets[seed]
        pue_sites = {"survey": base_sites, "nearest-cloud": nearest_cloud_pue(base_sites, ctx.rtt)}
        for load in LOAD_LEVELS:
            cache = {}
            for data in DATA_CHOICES:
                t = tasks_for(ctx, seed, load, data, drawn)
                for allowance in ALLOWANCES_MS:
                    t.budget_ms = t.work_s * 1000.0 + allowance
                    for net in NET_MODELS:
                        jpb = network.joules_per_byte(net, args.year)
                        for pue_level in EDGE_PUE_LEVELS:
                            sites = pue_sites[pue_level]
                            runs = [("local-only", None, ("local-only",)),
                                    ("cloud-only", None, ("cloud-only", allowance)),
                                    ("latency-greedy", None, ("latency-greedy", allowance)),
                                    ("carbon-greedy", None, None)]
                            runs += [("drift-plus-penalty", v, None) for v in args.dpp_v]
                            for name, v, key in runs:
                                w = World(sites=sites, rtt_ms=ctx.rtt, ci=ctx.ci,
                                          net_j_per_byte=jpb, horizon_slots=ctx.horizon)
                                if key is not None and key in cache:
                                    choice, used = cache[key]
                                    if len(choice) != len(t):
                                        raise RuntimeError("cached placement does not match the tasks")
                                    w.used = used.copy()
                                else:
                                    choice = place_fast(w, t, name, v=v or 1.0, target=DPP_TARGET)
                                    if key is not None:
                                        cache[key] = (choice, w.used.copy())
                                r = account(w, t, choice)
                                rows.append({
                                    "window": args.window, "seed": seed, "fraction": args.fraction,
                                    "load": load, "data": data, "allowance_ms": allowance,
                                    "network_model": net, "edge_pue": pue_level,
                                    "latency_model": "robustness" if args.latency_robustness else "fitted",
                                    "policy": name, "dpp_v": v,
                                    "dpp_target": DPP_TARGET if v is not None else None,
                                    "edge_hosts_total": sum(s.hosts for s in sites if s.role == "edge"),
                                    "edge_mean_utilisation": edge_utilisation(w, sites),
                                    **{k: val for k, val in r.items() if k != "sites"},
                                })
            print(f"seed {seed} load {load}: {len(rows)} runs done", flush=True)
        del drawn

    suffix = "-latency-robustness" if args.latency_robustness else ""
    out = Path("results") / f"sweep-{args.window}{suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
