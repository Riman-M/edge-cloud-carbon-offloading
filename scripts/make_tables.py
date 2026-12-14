"""LaTeX tables for the results section, built only from committed result files.

Reads (all under results/):
    table-savings-by-allowance.csv            (scripts/analyse_results.py)
    summary-exact-calibration-april-2021.csv  (scripts/summarise_exact.py)
    table-pue-contribution.csv                (scripts/analyse_results.py)

Writes (under tables/):
    table-savings.tex   held-out months, fitted and +14.2 ms latency: carbon-greedy
                        saving against local-only on the three bases, mean over the
                        48 cells with the smallest and largest cell mean, and the number
                        of cells with a positive saving on the always-on basis
    table-exact.tex     exact comparison by load multiplier and allowance: rejections
                        of the exact solution, extra rejections of carbon-greedy, and
                        the carbon gap of carbon-greedy and local-only where they reject
                        as many tasks as the exact solution
    table-pue.tex       surveyed edge PUE minus nearest-cloud PUE: change in the saving,
                        in percentage points, per allowance and basis

Tables use booktabs rules only (no vertical rules), as the journal asks. Every
value is formatted from the files; a missing file, column or cell stops the
script.

Usage:
    python scripts/make_tables.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"

MONTHS = {"held-out-january-2021": "January", "held-out-july-2021": "July"}
LATENCY = {"fitted": "Fitted", "plus-14.2-ms": "+14.2 ms"}
BASES = {"dynamic": "Dynamic", "off_when_empty": "Off when empty", "always_on": "Edge always on"}
ALLOWANCES = (20.0, 40.0, 80.0)
MULTIPLIERS = (1, 4, 16)


def read(name: str, columns) -> pd.DataFrame:
    path = RESULTS / name
    if not path.is_file():
        raise SystemExit(f"ERROR: {path} not found")
    d = pd.read_csv(path)
    missing = sorted(set(columns) - set(d.columns))
    if missing:
        raise SystemExit(f"ERROR: {name} lacks columns {missing}")
    return d


def one(frame: pd.DataFrame, what: str) -> pd.Series:
    if len(frame) != 1:
        raise SystemExit(f"ERROR: expected one row for {what}, found {len(frame)}")
    return frame.iloc[0]


def num(x: float, digits: int = 1) -> str:
    """Signed number in math mode, so that minus signs typeset correctly."""
    if not np.isfinite(x):
        raise SystemExit("ERROR: a table value is not finite")
    text = f"{x:.{digits}f}"
    if text in (f"-{0:.{digits}f}",):
        text = f"{0:.{digits}f}"
    return f"${text}$"


def rng(lo: float, hi: float) -> str:
    """Smallest and largest value as [lo, hi]."""
    return f"[{num(lo)[1:-1]}, {num(hi)[1:-1]}]".replace("[", "$[", 1).replace("]", "]$")


def savings_table() -> str:
    d = read("table-savings-by-allowance.csv",
             ["window", "latency", "allowance_ms", "basis", "cells", "saving_pct_mean",
              "saving_pct_min", "saving_pct_max", "cells_positive"])
    lines = [r"\begin{tabular}{@{}r rr rr rr r@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Dynamic} & \multicolumn{2}{c}{Off when empty} & "
             r"\multicolumn{2}{c}{Edge always on} & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"$B$ (ms) & Mean & Range & Mean & Range & Mean & Range & Pos. \\"]
    for window, month in MONTHS.items():
        for lat, lat_label in LATENCY.items():
            label = month + (", latency fitted" if lat == "fitted" else ", latency +14.2 ms")
            lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{label}}}}} \\"]
            for a in ALLOWANCES:
                cells = []
                for basis in BASES:
                    r = one(d[(d["window"] == window) & (d["latency"] == lat)
                              & (d["allowance_ms"] == a) & (d["basis"] == basis)],
                            f"{window} {lat} {a} {basis}")
                    if int(r["cells"]) != 48:
                        raise SystemExit(f"ERROR: {window} {lat} {a} {basis}: {r['cells']} cells, expected 48")
                    cells += [num(r["saving_pct_mean"]), rng(r["saving_pct_min"], r["saving_pct_max"])]
                    positive = int(r["cells_positive"])
                lines.append(f"{a:.0f} & " + " & ".join(cells) + f" & {positive}/48 \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def exact_table() -> str:
    d = read("summary-exact-calibration-april-2021.csv",
             ["load_multiplier", "allowance_ms", "policy", "instances",
              "instances_same_rejections_as_exact", "extra_rejections_pct_mean",
              "extra_rejections_pct_max", "gap_to_exact_pct_mean", "gap_to_exact_pct_max",
              "exact_rejections_pct_mean"])
    lines = [r"\begin{tabular}{@{}rr r rrr rr r@{}}", r"\toprule",
             r" & & Exact & \multicolumn{5}{c}{Carbon-greedy} & Local-only \\",
             r"\cmidrule(lr){4-8}\cmidrule(lr){9-9}",
             r"Load & $B$ (ms) & rejected (\%) & extra rej.\ (\%) & max & equal rej. & "
             r"gap (\%) & max & gap (\%) \\",
             r"\midrule"]
    for mi, m in enumerate(MULTIPLIERS):
        for ai, a in enumerate(ALLOWANCES):
            sel = (d["load_multiplier"] == m) & (d["allowance_ms"] == a)
            cg = one(d[sel & (d["policy"] == "carbon-greedy")], f"carbon-greedy x{m} {a}")
            lo = one(d[sel & (d["policy"] == "local-only")], f"local-only x{m} {a}")
            n_same = int(cg["instances_same_rejections_as_exact"])
            n = int(cg["instances"])
            if n_same:
                gap, gmax = num(cg["gap_to_exact_pct_mean"], 2), num(cg["gap_to_exact_pct_max"], 2)
            else:
                gap = gmax = "n.d."
            lo_gap = num(lo["gap_to_exact_pct_mean"], 1) if int(lo["instances_same_rejections_as_exact"]) else "n.d."
            label = rf"$\times{m}$" if ai == 0 else ""
            lines.append(f"{label} & {a:.0f} & {num(cg['exact_rejections_pct_mean'])} & "
                         f"{num(cg['extra_rejections_pct_mean'])} & {num(cg['extra_rejections_pct_max'])} & "
                         f"{n_same}/{n} & {gap} & {gmax} & {lo_gap} \\\\")
        if mi < len(MULTIPLIERS) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def pue_table() -> str:
    d = read("table-pue-contribution.csv",
             ["allowance_ms", "basis", "pairs", "survey_minus_nearest_cloud_pct_mean", "min", "max"])
    lines = [r"\begin{tabular}{@{}r rr rr rr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Dynamic} & \multicolumn{2}{c}{Off when empty} & "
             r"\multicolumn{2}{c}{Edge always on} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"$B$ (ms) & Mean & Range & Mean & Range & Mean & Range \\", r"\midrule"]
    for a in ALLOWANCES:
        cells = []
        for basis in BASES:
            r = one(d[(d["allowance_ms"] == a) & (d["basis"] == basis)], f"PUE {a} {basis}")
            cells += [num(r["survey_minus_nearest_cloud_pct_mean"]),
                      rng(r['min'], r['max'])]
        lines.append(f"{a:.0f} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    TABLES.mkdir(exist_ok=True)
    for name, build in (("table-savings.tex", savings_table), ("table-exact.tex", exact_table),
                        ("table-pue.tex", pue_table)):
        (TABLES / name).write_text(build(), encoding="utf-8")
        print(f"Wrote tables/{name}")


if __name__ == "__main__":
    main()
