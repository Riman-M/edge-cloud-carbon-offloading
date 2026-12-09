"""Scale check for drift-plus-penalty on the calibration week only.

Runs drift-plus-penalty at target utilisation 0.7 for V = 10^k, k = -2 to 5,
with carbon-greedy and latency-greedy as references, on one fixed cell:
replicate 0, full load, mixed data, 40 ms allowance, power network model,
surveyed edge PUE. Writes results/dpp-scale-calibration.csv.

Selection rule for the sweep (fixed before this script is run): the sweep uses
every grid value of V from V_lo to V_hi inclusive, where
    V_hi = the smallest V whose dynamic carbon is within 1 percent of carbon-greedy,
    V_lo = the largest V whose dynamic carbon is within 1 percent of the result at V = 0.01.
If drift-plus-penalty is within 1 percent of carbon-greedy at every V, the
sweep uses V = 100 alone and the paper reports that the congestion term never
binds at this load.

Usage:
    python scripts/calibrate_dpp.py --fraction 0.002
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import network                                          # noqa: E402
from sim.engine import World, account                            # noqa: E402
from sim.experiment import edge_utilisation, prepare, tasks_for  # noqa: E402
from sim.fast import place_fast                                  # noqa: E402

V_GRID = [10.0 ** k for k in range(-2, 6)]
TARGET = 0.7
WINDOW = "calibration-april-2021"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fraction", type=float, required=True)
    p.add_argument("--ci-column")
    args = p.parse_args()

    ctx = prepare(WINDOW, args.fraction, seeds=1, ci_column=args.ci_column)
    sites = ctx.site_sets[0]
    t = tasks_for(ctx, 0, 1.0, "mixed")
    t.budget_ms = t.work_s * 1000.0 + 40.0
    jpb = network.joules_per_byte("power", 2021)

    rows = []
    runs = [("carbon-greedy", None), ("latency-greedy", None)] + [("drift-plus-penalty", v) for v in V_GRID]
    for name, v in runs:
        w = World(sites=sites, rtt_ms=ctx.rtt, ci=ctx.ci, net_j_per_byte=jpb, horizon_slots=ctx.horizon)
        choice = place_fast(w, t, name, v=v or 1.0, target=TARGET)
        r = account(w, t, choice)
        cap = [s.capacity for s in sites if s.role == "edge"]
        peak_util = max(w.used[i, :7 * 1440].max() / cap[i] for i in range(len(cap)))
        rows.append({"policy": name, "dpp_v": v, "dpp_target": TARGET if v else None,
                     "edge_mean_utilisation": edge_utilisation(w, sites),
                     "edge_peak_slot_utilisation": peak_util,
                     **{k: val for k, val in r.items() if k != "sites"}})
        print(f"{name} V={v}: dynamic {r['carbon_dynamic_g']:.1f} g, "
              f"offloaded {1 - r['share_local']:.3f}, peak edge utilisation {peak_util:.3f}", flush=True)

    df = pd.DataFrame(rows)
    out = Path("results") / "dpp-scale-calibration.csv"
    df.to_csv(out, index=False)

    cg = df.loc[df["policy"] == "carbon-greedy", "carbon_dynamic_g"].iloc[0]
    dpp = df[df["policy"] == "drift-plus-penalty"].set_index("dpp_v")["carbon_dynamic_g"]
    near_cg = dpp[(dpp - cg).abs() <= 0.01 * cg]
    near_lo = dpp[(dpp - dpp.iloc[0]).abs() <= 0.01 * abs(dpp.iloc[0])]
    if len(near_cg) == len(dpp):
        chosen = [100.0]
        print("\nDrift-plus-penalty is within 1 percent of carbon-greedy at every V: sweep uses V = 100.")
    else:
        v_hi = near_cg.index.min() if len(near_cg) else V_GRID[-1]
        v_lo = near_lo.index.max()
        chosen = [v for v in V_GRID if v_lo <= v <= v_hi]
        print(f"\nV_lo = {v_lo}, V_hi = {v_hi}: sweep uses V = {chosen}")
    pd.DataFrame({"dpp_v": chosen}).to_csv(Path("results") / "dpp-v-selected.csv", index=False)
    print(f"Wrote {out} and results/dpp-v-selected.csv")


if __name__ == "__main__":
    main()
