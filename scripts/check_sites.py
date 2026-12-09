"""Check that every edge and cloud site sits inside its intended balancing authority.

Uses two EIA Form 861 (2021) files:
    Service_Territory_2021.xlsx   utility, state, county
    Sales_Ult_Cust_2021.xlsx      utility, state, balancing authority code
    Delivery_Companies_2021.xlsx  same, for delivery-only utilities

For each site the script confirms that the named local utility serves the
county and reports to the expected balancing authority, and lists every other
utility serving that county. It also confirms the BPAT placement rule: the
BPAT site is the home county of the BPAT-area utility with the most
residential customers.

Usage:
    python check_sites.py --eia-dir <folder with the 2021 EIA-861 files>

Writes results/site-check.csv. Stops with an error on any mismatch.
"""

import argparse
from pathlib import Path

import pandas as pd

# site, role, state, county, local utility (EIA name), expected BA code (EIA)
SITES = [
    ("CISO edge", "edge", "CA", "San Diego", "San Diego Gas & Electric Co", "CISO"),
    ("ERCO edge", "edge", "TX", "Harris", "CenterPoint Energy", "ERCO"),
    ("PJM edge", "edge", "IL", "Cook", "Commonwealth Edison Co", "PJM"),
    ("NYISO edge", "edge", "NY", "New York", "Consolidated Edison Co-NY Inc", "NYIS"),
    ("ISNE edge", "edge", "MA", "Suffolk", "NSTAR Electric Company", "ISNE"),
    ("FPL edge", "edge", "FL", "Miami Dade", "Florida Power & Light Co", "FPL"),
    ("BPAT edge", "edge", "WA", "Snohomish", "PUD 1 of Snohomish County", "BPAT"),
    ("West US cloud", "cloud", "CA", "Santa Clara", "Pacific Gas & Electric Co.", "CISO"),
    ("South Central US cloud", "cloud", "TX", "Bexar", "City of San Antonio - (TX)", "ERCO"),
    ("East US cloud", "cloud", "VA", "Mecklenburg", "Virginia Electric & Power Co", "PJM"),
    ("West US 2 (excluded)", "excluded", "WA", "Grant", "PUD No 2 of Grant County", "GCPD"),
]


def read_ba_table(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, header=2)
    needed = {"Utility Number", "Utility Name", "State", "BA Code"}
    if not needed.issubset(df.columns):
        raise SystemExit(f"ERROR: {path.name} lacks columns {sorted(needed - set(df.columns))}")
    customers = df.columns[11]
    df = df[["Utility Number", "Utility Name", "State", "BA Code", customers]].copy()
    df.columns = ["utility_number", "utility_name", "state", "ba_code", "residential_customers"]
    df["residential_customers"] = pd.to_numeric(df["residential_customers"], errors="coerce")
    return df.dropna(subset=["utility_number"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eia-dir", required=True, type=Path)
    parser.add_argument("--out", default=Path("results/site-check.csv"), type=Path)
    args = parser.parse_args()

    files = {
        "territory": args.eia_dir / "Service_Territory_2021.xlsx",
        "sales": args.eia_dir / "Sales_Ult_Cust_2021.xlsx",
        "delivery": args.eia_dir / "Delivery_Companies_2021.xlsx",
    }
    for path in files.values():
        if not path.is_file():
            raise SystemExit(f"ERROR: file not found: {path}")

    territory = pd.read_excel(files["territory"]).rename(
        columns={"Utility Number": "utility_number", "Utility Name": "utility_name"}
    )
    ba = pd.concat([read_ba_table(files["sales"]), read_ba_table(files["delivery"])])
    ba_by_utility = (
        ba.dropna(subset=["ba_code"])
        .groupby(["utility_number", "state"])["ba_code"]
        .agg(lambda x: ",".join(sorted(set(x))))
    )

    rows = []
    failures = []
    for site, role, state, county, utility, expected in SITES:
        in_county = territory[(territory["State"] == state) & (territory["County"] == county)]
        if in_county.empty:
            raise SystemExit(f"ERROR: county not found in service territory file: {county}, {state}")

        listed = []
        local_ba = None
        for row in in_county.itertuples():
            code = ba_by_utility.get((row.utility_number, state), "none reported")
            listed.append(f"{row.utility_name} [{code}]")
            if row.utility_name == utility:
                local_ba = code

        if local_ba is None:
            failures.append(f"{site}: {utility} does not serve {county}, {state}")
        elif expected not in local_ba.split(","):
            failures.append(f"{site}: {utility} reports BA {local_ba}, expected {expected}")

        rows.append({
            "site": site, "role": role, "state": state, "county": county,
            "local_utility": utility, "expected_ba": expected, "local_utility_ba": local_ba,
            "passed": local_ba is not None and expected in local_ba.split(","),
            "all_utilities_in_county": "; ".join(listed),
        })
        print(f"{site:24s} {county}, {state}: {utility} -> {local_ba} (expected {expected})")

    bpat = (
        ba[ba["ba_code"] == "BPAT"]
        .groupby(["utility_number", "utility_name", "state"])["residential_customers"]
        .sum()
        .sort_values(ascending=False)
    )
    bpat = bpat[bpat.index.get_level_values("utility_number") != 99999]
    top_name = bpat.index[0][1]
    print(f"\nLargest BPAT-area utility by residential customers: {top_name} ({int(bpat.iloc[0])})")
    if top_name != "PUD 1 of Snohomish County":
        failures.append(f"BPAT rule: largest BPAT-area utility is {top_name}, not PUD 1 of Snohomish County")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Wrote {args.out}")

    if failures:
        raise SystemExit("ERROR:\n  " + "\n  ".join(failures))
    print("All sites passed.")


if __name__ == "__main__":
    main()
