"""Summarise the exact-solver runs (RQ3) from results/exact-<window>.csv.

Policies are compared with the exact optimum the way the exact solver ranks
placements: rejections first, and carbon only where a policy rejects exactly
as many tasks as the exact solution. Drift-plus-penalty is checked to equal
carbon-greedy on every instance (it must, within a 1-minute window) and is
then left out of the table. Cloud-only is left out of the gap columns because
it rejects most tasks by design; its rejections are in the input file.

Writes results/summary-<input stem>.csv with one row per load multiplier,
allowance and policy, and prints the solver status, runtime and the table.

Usage:
    python scripts/summarise_exact.py results/exact-calibration-april-2021.csv
"""

import argparse
from pathlib import Path

import pandas as pd

POLICIES = ("local-only", "latency-greedy", "carbon-greedy")
KEY = ["seed", "window_kind", "load_multiplier", "allowance_ms"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("path", type=Path)
    path = p.parse_args().path
    if not path.exists():
        raise SystemExit(f"ERROR: {path} not found")
    d = pd.read_csv(path)

    ex = d[d["policy"] == "exact"]
    if ex.duplicated(KEY).any():
        raise SystemExit("ERROR: more than one exact row for an instance")
    cg = d[d["policy"] == "carbon-greedy"].set_index(KEY).sort_index()
    dp = d[d["policy"] == "drift-plus-penalty"].set_index(KEY).sort_index()
    if not (cg["rejected"].equals(dp["rejected"]) and cg["estimate_g"].equals(dp["estimate_g"])):
        raise SystemExit("ERROR: drift-plus-penalty differs from carbon-greedy on some instance")

    print(f"{len(ex)} instances; exact status: {ex['status'].value_counts().to_dict()}")
    limited = ex[ex["status"] != "optimal"]
    if len(limited):
        gap = 100 * (limited["estimate_g"] - limited["carbon_lower_bound_g"]) / limited["carbon_lower_bound_g"]
        print(f"time-limited instances: rejection stage optimal in "
              f"{int((limited['status_rejections'] == 'optimal').sum())} of {len(limited)}; "
              f"carbon within {gap.max():.2f} percent of the solver's lower bound")
    print("exact runtime (s) by load multiplier:")
    print(ex.groupby("load_multiplier")["runtime_s"].agg(["median", "max"]).round(2).to_string())
    online = d[d["policy"].isin(POLICIES + ("cloud-only", "drift-plus-penalty"))]
    print(f"largest online runtime per instance: {online['runtime_s'].max() * 1000:.1f} ms")

    d = d.assign(extra_rejections_pct=100 * d["extra_rejections"] / d["tasks"])
    exact_rej = (100 * ex["rejected"] / ex["tasks"]).groupby(ex["load_multiplier"]).agg(["mean", "max"])
    on = d[d["policy"].isin(POLICIES)]
    g = on.groupby(["load_multiplier", "allowance_ms", "policy"])
    out = pd.DataFrame({
        "instances": g.size(),
        "instances_same_rejections_as_exact": g["extra_rejections"].apply(lambda x: int((x == 0).sum())),
        "extra_rejections_pct_mean": g["extra_rejections_pct"].mean(),
        "extra_rejections_pct_max": g["extra_rejections_pct"].max(),
        "gap_to_exact_pct_mean": g["gap_to_exact_pct"].mean(),
        "gap_to_exact_pct_max": g["gap_to_exact_pct"].max(),
        "gap_to_bound_pct_max": g["gap_to_bound_pct"].max(),
    }).reset_index()
    out["exact_rejections_pct_mean"] = out["load_multiplier"].map(exact_rej["mean"])
    dest = path.parent / f"summary-{path.stem}.csv"
    out.to_csv(dest, index=False)
    print("\nAgainst the exact optimum (gaps only where rejections are equal):")
    print(out.round(3).to_string(index=False))
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()
