"""Compare inputs/azure-rtt-p50-2026-07.csv with Microsoft's published latency tables.

Reads the Microsoft Learn page "Azure network round-trip latency statistics",
either downloaded by this script or from a copy saved in a browser (--html).
Every Americas table is parsed into (source, destination, rtt_ms) triples for
the nine US regions, and each value in the input file is compared with it.

Usage:
    python verify_latency_table.py
    python verify_latency_table.py --html <saved page .html>

Writes results/latency-table-check.csv. Stops with an error if the page cannot
be parsed, if any input pair is missing from the page, or if any value differs.
"""

import argparse
import io
import re
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://learn.microsoft.com/en-us/azure/networking/azure-network-latency"

US_REGIONS = {
    "eastus": "eastus", "eastus2": "eastus2", "northcentralus": "northcentralus",
    "centralus": "centralus", "southcentralus": "southcentralus", "westus": "westus",
    "westus2": "westus2", "westus3": "westus3", "westcentralus": "westcentralus",
}


def key(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_html(args) -> str:
    if args.html:
        if not args.html.is_file():
            raise SystemExit(f"ERROR: saved page not found: {args.html}")
        return args.html.read_text(encoding="utf-8", errors="replace")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        raise SystemExit(
            f"ERROR: could not download {URL}: {exc}\n"
            "Save the page from a browser and rerun with --html <file>."
        )


def published_values(html: str) -> dict:
    try:
        tables = pd.read_html(io.StringIO(html))
    except ImportError as exc:
        raise SystemExit(f"ERROR: {exc}\nInstall a parser first: pip install lxml")
    except ValueError:
        raise SystemExit("ERROR: no tables found in the page")

    values = {}
    for table in tables:
        first = table.columns[0]
        if "source" not in str(first).lower():
            continue
        for _, row in table.iterrows():
            src = key(row[first])
            if src not in US_REGIONS:
                continue
            for col in table.columns[1:]:
                dst = key(col)
                if dst not in US_REGIONS or dst == src:
                    continue
                number = pd.to_numeric(row[col], errors="coerce")
                if pd.isna(number):
                    continue
                pair = (src, dst)
                if pair in values and values[pair] != float(number):
                    raise SystemExit(
                        f"ERROR: page gives two values for {src} -> {dst}: "
                        f"{values[pair]} and {float(number)}"
                    )
                values[pair] = float(number)
    if not values:
        raise SystemExit("ERROR: no US region pairs found; the page layout may have changed")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--html", type=Path)
    parser.add_argument("--rtt", default=Path("inputs/azure-rtt-p50-2026-07.csv"), type=Path)
    parser.add_argument("--out", default=Path("results/latency-table-check.csv"), type=Path)
    args = parser.parse_args()

    if not args.rtt.is_file():
        raise SystemExit(f"ERROR: input not found: {args.rtt}")

    published = published_values(load_html(args))
    entered = pd.read_csv(args.rtt)

    rows, problems = [], []
    for r in entered.itertuples():
        pair = (r.source, r.destination)
        page = published.get(pair)
        status = "match" if page == float(r.rtt_ms) else ("missing on page" if page is None else "differs")
        if status != "match":
            problems.append(f"{r.source} -> {r.destination}: file {r.rtt_ms}, page {page}")
        rows.append({"source": r.source, "destination": r.destination,
                     "rtt_ms_file": r.rtt_ms, "rtt_ms_page": page, "status": status})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Pairs in file: {len(entered)}. Pairs found on page: {len(published)}.")
    print(f"Wrote {args.out}")

    if problems:
        raise SystemExit("ERROR: values do not match the page:\n  " + "\n  ".join(problems))
    print("All values match the published page.")


if __name__ == "__main__":
    main()
