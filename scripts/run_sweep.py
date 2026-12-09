"""Run the factor sweep of the online policies over one experiment window.

Factors: replicate seed, load level, data volume, latency allowance, network
energy model, edge PUE level, policy (drift-plus-penalty for every V and target
given). Writes one row per run to results/sweep-<window>[-latency-robustness].csv
and the edge fleet to results/fleet-<window>.csv.

--dry-run builds the tasks and times the placement kernel without reading any
carbon-intensity value, to choose the thinning fraction before results exist.

Held-out windows need --held-out and the trace prepared for days 8 to 14.

Usage:
    python scripts/run_sweep.py --dry-run --fraction 0.001
    python scripts/run_sweep.py --fraction 0.001 --dpp-v 1e3 1e5 --dpp-target 0.7
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import network                                         # noqa: E402
from sim.engine import SLOT_S, World, account                   # noqa: E402
from sim.fast import place_fast                                 # noqa: E402
from sim.scenario import (DATA_LEVELS, LOAD_LEVELS, WINDOWS, build_tasks, home_sites,  # noqa: E402
                          horizon_slots, load_carbon, local_peak, make_sites,
                          mixed_volumes, nearest_cloud_pue, thin)

ALLOWANCES_MS = (0.0, 20.0, 40.0, 80.0)
NET_MODELS = ("power", "intensity")
EDGE_PUE_LEVELS = ("survey", "nearest-cloud")
BASE_POLICIES = ("local-only", "cloud-only", "latency-greedy", "carbon-greedy")
DATA_CHOICES = tuple(DATA_LEVELS) + ("mixed",)


def rtt_matrix(path, site_names, robustness):
    df = pd.read_csv(path)
    col = "rtt_ms_robustness" if robustness else "rtt_ms"
    m = df.pivot(index="from_site", columns="to_site", values=col)
    missing = set(site_names) - set(m.index)
    if missing:
        raise SystemExit(f"ERROR: no latency for sites {sorted(missing)}")
    return m.loc[site_names, site_names].to_numpy(dtype=float)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--window", default="calibration-april-2021", choices=list(WINDOWS))
    p.add_argument("--held-out", action="store_true")
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--latency-robustness", action="store_true")
    p.add_argument("--dpp-v", type=float, nargs="*", default=[])
    p.add_argument("--dpp-target", type=float, nargs="*", default=[])
    p.add_argument("--ci-column")
    p.add_argument("--carbon-dir", default=Path("data/carboncast"), type=Path)
    p.add_argument("--functions-dir", default=Path("data/functions"), type=Path)
    p.add_argument("--year", type=int, default=2021)
    args = p.parse_args()

    if args.window.startswith("held-out") and not args.held_out:
        raise SystemExit("ERROR: held-out windows need --held-out (final full run only)")
    first_day, start = WINDOWS[args.window]
    tag = f"days-{first_day:02d}-{first_day + 6:02d}"
    functions = pd.read_parquet(args.functions_dir / f"functions-{tag}.parquet")
    arrivals = pd.read_parquet(args.functions_dir / f"arrivals-{tag}.parquet")

    sites_csv = pd.read_csv("inputs/sites.csv", dtype={"coordinate_key": str})
    names = list(sites_csv["site"])
    regions = list(dict.fromkeys(sites_csv["grid_region"]))
    n_edge = int((sites_csv["role"] == "edge").sum())
    if list(sites_csv["role"][:n_edge]) != ["edge"] * n_edge:
        raise SystemExit("ERROR: edge sites must come first in inputs/sites.csv")
    rtt = rtt_matrix("results/site-rtt.csv", names, args.latency_robustness)

    longest_s = functions["avg_duration_ms"].max() / 1000.0
    horizon = 7 * 1440 + int(np.ceil(longest_s / SLOT_S)) + 1
    hours = int(np.ceil(horizon / 60)) + 1

    # thinning, home sites and fleet sizing from the local-only peak at full load
    draws, peak = {}, np.zeros(n_edge)
    for seed in range(args.seeds):
        counts = thin(arrivals, args.fraction, seed)
        home_of = home_sites(functions, n_edge, seed)
        volume_of = mixed_volumes(functions, seed)
        draws[seed] = (counts, home_of, volume_of)
        t = build_tasks(arrivals, functions, counts, first_day, 1.0, "1kB", 0.0,
                        home_of, volume_of, seed)
        peak = np.maximum(peak, local_peak(t, n_edge, horizon))
        print(f"seed {seed}: {len(t)} tasks at full load", flush=True)

    meta = pd.read_csv("inputs/host-types.csv")
    curves = pd.read_csv("inputs/specpower-curves.csv")
    edge_cores = int(meta.loc[meta["host_type"] == "edge", "cores"].iloc[0])
    hosts = np.maximum(np.ceil(peak / (edge_cores * SLOT_S) - 1e-9), 1).astype(int)
    fleet = {n: int(h) for n, h in zip(names[:n_edge], hosts)}
    pd.DataFrame({"site": names[:n_edge], "hosts": hosts, "peak_core_seconds": peak}).to_csv(
        Path("results") / f"fleet-{args.window}.csv", index=False)
    print("edge hosts:", fleet, flush=True)

    sites = make_sites(sites_csv, pd.read_csv("inputs/pue.csv"), meta, curves, regions, fleet)
    if any(s.role == "edge" and s.region != regions.index(sites_csv.loc[i, "grid_region"])
           for i, s in enumerate(sites)):
        raise SystemExit("ERROR: site regions are inconsistent")

    if args.dry_run:
        t = build_tasks(arrivals, functions, draws[0][0], first_day, 1.0, "1kB", 80.0,
                        draws[0][1], draws[0][2], 0)
        w = World(sites=sites, rtt_ms=rtt, ci=np.zeros((len(regions), hours)),
                  net_j_per_byte=0.0, horizon_slots=horizon)
        a = time.time()
        place_fast(w, t, "latency-greedy")
        mb = sum(getattr(t, f).nbytes for f in ("slot", "home", "work_s", "nbytes", "budget_ms")) / 1e6
        print(f"dry run: {len(t)} tasks, task arrays {mb:.0f} MB, "
              f"one placement {time.time() - a:.1f} s (no carbon values read)")
        return

    paths = {r: args.carbon_dir / f"{r}_lifecycle_emissions.csv" for r in regions}
    ci = load_carbon(paths, start, hours, args.ci_column)

    policies = [(p_, None, None) for p_ in BASE_POLICIES]
    policies += [("drift-plus-penalty", v, tg) for v in args.dpp_v for tg in args.dpp_target]
    rows = []
    cap_week = {i: s.capacity * 7 * 1440 for i, s in enumerate(sites) if s.role == "edge"}
    for seed in range(args.seeds):
        counts, home_of, volume_of = draws[seed]
        for load in LOAD_LEVELS:
            for data in DATA_CHOICES:
                base = build_tasks(arrivals, functions, counts, first_day, load, data, 0.0,
                                   home_of, volume_of, seed)
                for allowance in ALLOWANCES_MS:
                    base.budget_ms = base.work_s * 1000.0 + allowance
                    for net in NET_MODELS:
                        jpb = network.joules_per_byte(net, args.year)
                        for pue_level in EDGE_PUE_LEVELS:
                            run_sites = sites if pue_level == "survey" else nearest_cloud_pue(sites, rtt)
                            for name, v, tg in policies:
                                w = World(sites=run_sites, rtt_ms=rtt, ci=ci,
                                          net_j_per_byte=jpb, horizon_slots=horizon)
                                choice = place_fast(w, base, name, v=v or 1.0, target=tg or 1.0)
                                r = account(w, base, choice)
                                edge_util = sum(w.used[i].sum() for i in cap_week) / sum(cap_week.values())
                                rows.append({
                                    "window": args.window, "seed": seed, "fraction": args.fraction,
                                    "load": load, "data": data, "allowance_ms": allowance,
                                    "network_model": net, "edge_pue": pue_level,
                                    "latency_model": "robustness" if args.latency_robustness else "fitted",
                                    "policy": name, "dpp_v": v, "dpp_target": tg,
                                    "edge_mean_utilisation": edge_util,
                                    **{k: val for k, val in r.items() if k != "sites"},
                                })
            print(f"seed {seed} load {load}: {len(rows)} runs done", flush=True)

    suffix = "-latency-robustness" if args.latency_robustness else ""
    out = Path("results") / f"sweep-{args.window}{suffix}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
