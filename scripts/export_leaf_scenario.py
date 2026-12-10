"""Export one placed scenario for the LEAF cross-check, with this simulator's energy.

Scenario (fixed before the cross-check is first run): calibration week,
replicate 0, reference load, mixed data, 80 ms allowance, power network model,
carbon-greedy placement, over the 60 minutes centred on the peak minute of the
week (the same peak minute as scripts/run_exact.py). Carbon-greedy at 80 ms
is used because it sends tasks to the home site, to peer edge sites and to
cloud regions, so every kind of site and link is exercised.

LEAF's node power model is linear between idle and full load. Both simulators
therefore use the two-point curve of each SPECpower result (active idle and
100 percent load) for this check. The full load-decile curve is checked by
the unit tests. Placement does not change, because it depends only on the
marginal power per core, which is the same for both curves.

Writes:
    results/leaf-scenario-sites.csv     sites, fleets and linear power parameters
    results/leaf-scenario-tasks.csv     every placed task: site, home, start, run time, bytes
    results/leaf-scenario-settings.csv  window, policy and network energy per byte
    results/leaf-scenario-ours.csv      this simulator's IT energy per site (before PUE)

Usage:
    python scripts/export_leaf_scenario.py --fraction 0.002 --ci-column carbon_intensity
Then, in the LEAF environment:
    python scripts/leaf_crosscheck.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import network                                                    # noqa: E402
from sim.engine import SLOT_S, Site, World, account                        # noqa: E402
from sim.experiment import (WEEK_SLOTS, arrival_slots, peak_slot, prepare,  # noqa: E402
                            window_tasks)
from sim.fast import place_fast                                            # noqa: E402
from sim.power import HostType                                             # noqa: E402

WINDOW = "calibration-april-2021"
SEED, MULT, MINUTES, ALLOWANCE_MS, DATA = 0, 1, 60, 80.0, "mixed"
POLICY = "carbon-greedy"


def linear(host: HostType) -> HostType:
    return HostType(f"{host.name}-linear", host.cores, host.ssj_ops_100,
                    load=np.array([0.0, 1.0]),
                    watts=np.array([host.idle_watts, float(host.watts[-1])]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--ci-column")
    args = p.parse_args()

    ctx = prepare(WINDOW, args.fraction, seeds=1, ci_column=args.ci_column)
    slots = arrival_slots(ctx)
    peak = peak_slot(ctx, slots)
    start = int(np.clip(peak - MINUTES // 2, 0, WEEK_SLOTS - MINUTES))
    t = window_tasks(ctx, slots, SEED, start, MINUTES, MULT, ALLOWANCE_MS, DATA)

    sites = [Site(s.name, s.role, s.region, linear(s.host), s.pue, s.speed, s.hosts)
             for s in ctx.site_sets[SEED]]
    jpb = network.joules_per_byte("power", 2021)
    w = World(sites=sites, rtt_ms=ctx.rtt, ci=ctx.ci, net_j_per_byte=jpb, horizon_slots=ctx.horizon)
    choice = place_fast(w, t, POLICY)
    r = account(w, t, choice)
    if r["placed"] != len(t):
        raise SystemExit(f"ERROR: {len(t) - r['placed']} tasks rejected; the check needs every task placed")

    out = Path("results")
    pd.DataFrame([{
        "site": s.name, "role": s.role, "hosts": s.hosts, "cores": s.host.cores,
        "idle_w": s.host.idle_watts, "max_w": float(s.host.watts[-1]),
    } for s in sites]).to_csv(out / "leaf-scenario-sites.csv", index=False)

    speed = np.array([s.speed for s in sites])
    names = np.array([s.name for s in sites])
    pd.DataFrame({
        "site": names[choice], "home": names[t.home],
        "start_s": (t.slot - start) * SLOT_S,
        "run_s": t.work_s / speed[choice],
        "nbytes": t.nbytes,
    }).to_csv(out / "leaf-scenario-tasks.csv", index=False)

    pd.DataFrame([{
        "window": WINDOW, "seed": SEED, "start_slot": start, "minutes": MINUTES,
        "load_multiplier": MULT, "allowance_ms": ALLOWANCE_MS, "data": DATA, "policy": POLICY,
        "net_j_per_byte": jpb, "tasks": len(t),
        "share_local": r["share_local"], "share_peer_edge": r["share_peer_edge"],
        "share_cloud": r["share_cloud"],
    }]).to_csv(out / "leaf-scenario-settings.csv", index=False)

    pd.DataFrame([{k: row[k] for k in ("site", "dynamic_it_j", "transmission_from_j")}
                  for row in r["sites"]]).to_csv(out / "leaf-scenario-ours.csv", index=False)
    print(f"{len(t)} tasks from slot {start}; local {r['share_local']:.3f}, "
          f"peer edge {r['share_peer_edge']:.3f}, cloud {r['share_cloud']:.3f}")
    print("Wrote results/leaf-scenario-*.csv")


if __name__ == "__main__":
    main()
