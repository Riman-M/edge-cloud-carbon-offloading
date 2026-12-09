"""Report the time coverage of CarbonCast lifecycle emission files.

Reads only the timestamp column of each file. Carbon-intensity values are
never summarised or printed, so running this script does not open any
held-out window.

Usage:
    python check_coverage.py --data-dir <folder with the CSV files>

Writes results/lifecycle-coverage.csv and prints one block per region.
Stops with an error if a file or a usable timestamp column is missing.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

REGIONS = ["BPAT", "CISO", "ERCO", "FPL", "ISNE", "NYISO", "PJM"]
FILE_PATTERN = "{region}_lifecycle_emissions.csv"


def find_time_column(df: pd.DataFrame, path: Path) -> str:
    candidates = [c for c in df.columns if "time" in c.lower() or "date" in c.lower()]
    for col in candidates:
        parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
        if parsed.notna().mean() > 0.99:
            return col
    raise SystemExit(
        f"ERROR: no parseable timestamp column in {path.name}. "
        f"Columns found: {list(df.columns)}"
    )


def coverage(path: Path) -> dict:
    header = pd.read_csv(path, nrows=5)
    time_col = find_time_column(header, path)
    times = pd.to_datetime(
        pd.read_csv(path, usecols=[time_col])[time_col], errors="coerce", utc=True
    )
    bad = int(times.isna().sum())
    if bad:
        raise SystemExit(f"ERROR: {bad} unparseable timestamps in {path.name}")

    times = times.sort_values()
    duplicates = int(times.duplicated().sum())
    unique = times.drop_duplicates()
    expected = pd.date_range(unique.iloc[0], unique.iloc[-1], freq="h")
    missing = expected.difference(unique)

    months = unique.dt.tz_convert(None).dt.to_period("M").value_counts().sort_index()
    full_months = [
        str(p) for p, n in months.items() if n == p.days_in_month * 24
    ]

    return {
        "time_column": time_col,
        "first_utc": unique.iloc[0].isoformat(),
        "last_utc": unique.iloc[-1].isoformat(),
        "rows": len(times),
        "duplicate_hours": duplicates,
        "missing_hours": len(missing),
        "first_missing_utc": missing[0].isoformat() if len(missing) else "",
        "complete_months": " ".join(full_months),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out", default=Path("results/lifecycle-coverage.csv"), type=Path)
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        raise SystemExit(f"ERROR: data folder not found: {args.data_dir}")

    rows = []
    for region in REGIONS:
        path = args.data_dir / FILE_PATTERN.format(region=region)
        if not path.is_file():
            raise SystemExit(f"ERROR: missing file for {region}: {path}")
        info = coverage(path)
        info = {"region": region, **info}
        rows.append(info)
        print(f"\n{region}  ({path.name})")
        for key, value in info.items():
            if key != "region":
                print(f"  {key:18s} {value}")

    table = pd.DataFrame(rows)
    common = set(table["complete_months"].iloc[0].split())
    for months in table["complete_months"].iloc[1:]:
        common &= set(months.split())
    print("\nComplete months shared by all seven regions:")
    print("  " + (" ".join(sorted(common)) if common else "NONE"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}")

    if not common:
        sys.exit("ERROR: no month is complete in every region")


if __name__ == "__main__":
    main()
