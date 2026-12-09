"""Build the round-trip latency matrix between all edge and cloud sites.

Coordinates:
    edge sites   internal point of the county (US Census 2021 Gazetteer, by GEOID)
    cloud sites  Azure published region coordinates (same points as the fit)

Latency: rtt_ms = a + b * great-circle distance, with a and b read from
results/latency-fit.csv. A site to itself has zero round trip. A second
column adds the largest absolute fit residual, for the robustness run.

Inputs:
    inputs/sites.csv
    inputs/azure-region-coordinates.csv
    results/latency-fit.csv
    the Gazetteer county file (passed with --gazetteer; kept in data/)

Outputs:
    results/site-coordinates.csv
    results/site-rtt.csv

Stops with an error if any site lacks coordinates or the fit file is missing.
"""

import argparse
import math
from pathlib import Path

import pandas as pd

EARTH_RADIUS_KM = 6371.0


def great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gazetteer", required=True, type=Path)
    parser.add_argument("--sites", default=Path("inputs/sites.csv"), type=Path)
    parser.add_argument("--azure", default=Path("inputs/azure-region-coordinates.csv"), type=Path)
    parser.add_argument("--fit", default=Path("results/latency-fit.csv"), type=Path)
    parser.add_argument("--out-dir", default=Path("results"), type=Path)
    args = parser.parse_args()

    for path in (args.gazetteer, args.sites, args.azure, args.fit):
        if not path.is_file():
            raise SystemExit(f"ERROR: input not found: {path}")

    sites = pd.read_csv(args.sites, dtype=str)
    gaz = pd.read_csv(args.gazetteer, sep="\t", dtype=str)
    gaz.columns = [c.strip() for c in gaz.columns]
    gaz = gaz.set_index("GEOID")
    azure = pd.read_csv(args.azure, dtype={"region": str}).set_index("region")
    fit = pd.read_csv(args.fit).iloc[0]
    a, b, worst = fit["a_ms"], fit["b_ms_per_km"], fit["max_abs_residual_ms"]

    coords = []
    for s in sites.itertuples():
        if s.coordinate_source == "census-county":
            if s.coordinate_key not in gaz.index:
                raise SystemExit(f"ERROR: GEOID {s.coordinate_key} for {s.site} not in Gazetteer")
            row = gaz.loc[s.coordinate_key]
            lat, lon, label = float(row["INTPTLAT"]), float(row["INTPTLONG"].strip()), f"{row['NAME']}, {row['USPS']}"
        elif s.coordinate_source == "azure-region":
            if s.coordinate_key not in azure.index:
                raise SystemExit(f"ERROR: Azure region {s.coordinate_key} for {s.site} has no coordinates")
            row = azure.loc[s.coordinate_key]
            lat, lon, label = float(row["latitude"]), float(row["longitude"]), s.coordinate_key
        else:
            raise SystemExit(f"ERROR: unknown coordinate source {s.coordinate_source} for {s.site}")
        coords.append({"site": s.site, "role": s.role, "grid_region": s.grid_region,
                       "label": label, "latitude": lat, "longitude": lon})

    coords = pd.DataFrame(coords)
    pairs = []
    for x in coords.itertuples():
        for y in coords.itertuples():
            if x.site == y.site:
                dist, rtt = 0.0, 0.0
            else:
                dist = great_circle_km(x.latitude, x.longitude, y.latitude, y.longitude)
                rtt = a + b * dist
            pairs.append({
                "from_site": x.site, "to_site": y.site, "distance_km": dist,
                "rtt_ms": rtt, "rtt_ms_robustness": rtt + worst if x.site != y.site else 0.0,
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    coords.to_csv(args.out_dir / "site-coordinates.csv", index=False)
    rtt = pd.DataFrame(pairs)
    rtt.to_csv(args.out_dir / "site-rtt.csv", index=False)

    matrix = rtt.pivot(index="from_site", columns="to_site", values="rtt_ms").round(1)
    order = list(coords["site"])
    print(matrix.loc[order, order].to_string())
    print(f"\nWrote {args.out_dir / 'site-coordinates.csv'} and {args.out_dir / 'site-rtt.csv'}")


if __name__ == "__main__":
    main()
