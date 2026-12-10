"""Summarise a sweep file into savings tables, following the comparison rule.

Rule (design note, Section 9a): savings against local-only are reported only
for policies with no rejections in a cell. Policies with rejections in a cell
are reported separately, by violation rate and carbon per completed task.

Bases: dynamic, attributed (hosts off when empty) and attributed (edge always
on). A sweep file written before the third basis existed is summarised on the
first two, with a note.

Outputs (mean, standard deviation and replicate count over seeds):
    results/summary-<window>[-latency-robustness]-savings.csv
    results/summary-<window>[-latency-robustness]-rejecting.csv

Usage:
    python scripts/summarise_sweep.py results/sweep-calibration-april-2021.csv
"""

import argparse
from pathlib import Path

import pandas as pd

CELL = ["load", "data", "allowance_ms", "network_model", "edge_pue", "latency_model"]
BASES = {
    "dynamic": "carbon_dynamic_g",
    "attributed_off_when_empty": "carbon_attributed_g",
    "attributed_edge_always_on": "carbon_attributed_edge_always_on_g",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sweep", type=Path)
    args = p.parse_args()
    if not args.sweep.is_file():
        raise SystemExit(f"ERROR: file not found: {args.sweep}")

    d = pd.read_csv(args.sweep)
    bases = {k: v for k, v in BASES.items() if v in d.columns}
    missing = set(BASES) - set(bases)
    if missing:
        print(f"note: this file has no column for {sorted(missing)}; summarised without it")

    keys = ["seed"] + CELL
    local = d[d["policy"] == "local-only"]
    if local.empty:
        raise SystemExit("ERROR: no local-only rows to compare against")
    if (local["violation_rate"] > 0).any():
        raise SystemExit("ERROR: local-only rejected tasks; the fleet sizing is broken")
    if local.duplicated(keys).any():
        raise SystemExit("ERROR: more than one local-only row per cell and seed")
    ref = local.set_index(keys)[list(bases.values())]
    d = d.join(ref, on=keys, rsuffix="_local")
    if d[[f"{c}_local" for c in bases.values()]].isna().any().any():
        raise SystemExit("ERROR: some rows have no matching local-only row")

    for name, col in bases.items():
        d[f"saving_{name}_pct"] = 100.0 * (1.0 - d[col] / d[f"{col}_local"])
        d[f"{name}_g_per_completed_task"] = d[col] / d["placed"].where(d["placed"] > 0)

    group = CELL + ["policy", "dpp_v"]
    d["dpp_v"] = d["dpp_v"].fillna(-1)   # keep non-DPP rows in groupby
    clean = d[d["violation_rate"] == 0]
    rejecting = d[(d["violation_rate"] > 0)]

    sav_cols = [f"saving_{n}_pct" for n in bases] + ["share_local", "share_peer_edge",
                                                      "share_cloud", "edge_mean_utilisation"]
    savings = clean.groupby(group)[sav_cols].agg(["mean", "std", "count"])
    savings.columns = [f"{a}_{b}" for a, b in savings.columns]
    savings = savings.reset_index()

    rej_cols = ["violation_rate"] + [f"{n}_g_per_completed_task" for n in bases]
    rej = rejecting.groupby(group)[rej_cols].agg(["mean", "std", "count"])
    rej.columns = [f"{a}_{b}" for a, b in rej.columns]
    rej = rej.reset_index()

    for frame in (savings, rej):
        frame["dpp_v"] = frame["dpp_v"].where(frame["dpp_v"] >= 0)

    stem = args.sweep.stem.replace("sweep-", "summary-")
    out_s = args.sweep.parent / f"{stem}-savings.csv"
    out_r = args.sweep.parent / f"{stem}-rejecting.csv"
    savings.to_csv(out_s, index=False)
    rej.to_csv(out_r, index=False)

    # policy-cell combinations dropped from the savings table by the rule
    dropped = d.groupby(group)["violation_rate"].max()
    n_dropped = int((dropped > 0).sum())
    print(f"{len(savings)} policy-cell rows with no rejections; "
          f"{n_dropped} policy-cell rows with rejections reported separately")

    head = savings[(savings["load"] == 1.0) & (savings["data"] == "mixed")
                   & (savings["network_model"] == "power") & (savings["edge_pue"] == "survey")]
    show = ["allowance_ms", "policy"] + [f"saving_{n}_pct_mean" for n in bases]
    print("\nReference cell (full load, mixed data, power network model, surveyed edge PUE):")
    print(head[show].round(1).to_string(index=False))
    print(f"\nWrote {out_s} and {out_r}")


if __name__ == "__main__":
    main()
