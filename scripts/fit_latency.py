"""Fit a distance-based round-trip latency model on Azure's published P50 RTTs.

Model: rtt_ms = a + b * distance_km, fitted by least squares over all pairs of
US Azure regions. Each pair uses the mean of its two published directions.

Inputs (committed in inputs/):
    azure-region-coordinates.csv   region, latitude, longitude
    azure-rtt-p50-2026-07.csv      source, destination, rtt_ms (directional)

Outputs:
    results/latency-fit.csv        a, b, r_squared, pairs, max_abs_residual_ms
    results/latency-fit-pairs.csv  per-pair distance, observed, fitted, residual

Stops with an error if a region lacks coordinates or a pair lacks a direction.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0


def great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def load_pairs(coords: pd.DataFrame, rtt: pd.DataFrame) -> pd.DataFrame:
    known = set(coords.index)
    unknown = (set(rtt["source"]) | set(rtt["destination"])) - known
    if unknown:
        raise SystemExit(f"ERROR: regions without coordinates: {sorted(unknown)}")

    lookup = {(r.source, r.destination): r.rtt_ms for r in rtt.itertuples()}
    regions = sorted(known)
    rows = []
    for i, s in enumerate(regions):
        for d in regions[i + 1:]:
            if (s, d) not in lookup or (d, s) not in lookup:
                raise SystemExit(f"ERROR: missing RTT direction for pair {s} / {d}")
            dist = great_circle_km(
                coords.at[s, "latitude"], coords.at[s, "longitude"],
                coords.at[d, "latitude"], coords.at[d, "longitude"],
            )
            rows.append({
                "region_a": s,
                "region_b": d,
                "distance_km": dist,
                "rtt_ms_observed": (lookup[(s, d)] + lookup[(d, s)]) / 2,
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coords", default=Path("inputs/azure-region-coordinates.csv"), type=Path)
    parser.add_argument("--rtt", default=Path("inputs/azure-rtt-p50-2026-07.csv"), type=Path)
    parser.add_argument("--out-dir", default=Path("results"), type=Path)
    args = parser.parse_args()

    for path in (args.coords, args.rtt):
        if not path.is_file():
            raise SystemExit(f"ERROR: input not found: {path}")

    coords = pd.read_csv(args.coords).set_index("region")
    rtt = pd.read_csv(args.rtt)
    pairs = load_pairs(coords, rtt)

    x = pairs["distance_km"].to_numpy()
    y = pairs["rtt_ms_observed"].to_numpy()
    b, a = np.polyfit(x, y, 1)
    fitted = a + b * x
    residual = y - fitted
    r_squared = 1 - np.sum(residual ** 2) / np.sum((y - y.mean()) ** 2)

    pairs["rtt_ms_fitted"] = fitted
    pairs["residual_ms"] = residual

    summary = pd.DataFrame([{
        "a_ms": a,
        "b_ms_per_km": b,
        "r_squared": r_squared,
        "pairs": len(pairs),
        "max_abs_residual_ms": np.abs(residual).max(),
    }])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_dir / "latency-fit.csv", index=False)
    pairs.to_csv(args.out_dir / "latency-fit-pairs.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nWrote {args.out_dir / 'latency-fit.csv'} and {args.out_dir / 'latency-fit-pairs.csv'}")


if __name__ == "__main__":
    main()
