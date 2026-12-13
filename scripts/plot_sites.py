"""Figure 1: sites, the round trips each latency allowance makes usable, and grid carbon intensity.

Reads:
    inputs/sites.csv                 site order, role and grid region
    results/site-coordinates.csv     site positions (scripts/build_site_rtt.py)
    results/site-rtt.csv             fitted round trips (scripts/build_site_rtt.py)
    data/carboncast/<REGION>_lifecycle_emissions.csv
                                     hourly carbon intensity, read with the same
                                     loader as the simulator (sim.scenario.load_carbon)

Drawn:
    Sites at their coordinates in an equirectangular projection scaled by the
    cosine of the mean latitude, so distances in both directions are roughly to
    scale; a scale bar gives 500 km. No state or national boundaries are drawn.
    Edge sites are circles, cloud regions squares. A link joins two sites whose
    fitted round trip is at most 20 ms (dark) or at most 40 ms (light). A task
    may use a peer edge site when the round trip fits inside the allowance, since
    edge cores run at the same speed; a cloud core is slower (sim/scenario.py),
    so a cloud link drawn here can still be too slow for long tasks. At 80 ms
    every pair is in reach; the largest round trip is printed.
    Fill colour: mean hourly carbon intensity of the site's grid over the two
    held-out calendar weeks (4 to 10 January and 5 to 11 July 2021, 168 hours
    each, unweighted mean of the two weekly means).

Writes:
    results/site-carbon-intensity.csv   weekly mean, smallest and largest hourly
                                        carbon intensity per grid region and week
    figures/fig-sites-latency.pdf       vector, TrueType fonts embedded (checked)
    figures/fig-sites-latency.png       400 dpi preview

Usage:
    python scripts/plot_sites.py --ci-column carbon_intensity
"""

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402
import pandas as pd                                                # noqa: E402
from matplotlib.lines import Line2D                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sim.scenario import WINDOWS, load_carbon                      # noqa: E402
from analyse_results import STYLE, check_pdf_fonts                 # noqa: E402

HELD_OUT = ("held-out-january-2021", "held-out-july-2021")
WEEK_HOURS = 7 * 24
TIERS = ((20.0, "#3b3b3b", 1.6, "Round trip at most 20 ms"),
         (40.0, "#b5b5b5", 0.9, "Round trip 20 to 40 ms"))
KM_PER_DEGREE = 111.32

# Display names; every site in inputs/sites.csv must have one.
NAME = {"edge-CISO": "CISO", "edge-ERCO": "ERCO", "edge-PJM": "PJM", "edge-NYISO": "NYISO",
        "edge-ISNE": "ISNE", "edge-FPL": "FPL", "edge-BPAT": "BPAT",
        "cloud-westus": "West US", "cloud-southcentralus": "South Central US",
        "cloud-eastus": "East US"}
# Label offset from the marker, in points, and alignment, chosen so that
# nearby pairs (NYISO and ISNE, ERCO and South Central US) do not collide.
LABEL = {"edge-CISO": (7, -4, "left", "top"), "edge-ERCO": (7, -3, "left", "top"),
         "edge-PJM": (-7, 5, "right", "bottom"), "edge-NYISO": (-7, -3, "right", "top"),
         "edge-ISNE": (7, 3, "left", "bottom"), "edge-FPL": (7, 0, "left", "center"),
         "edge-BPAT": (7, 3, "left", "bottom"),
         "cloud-westus": (-7, 3, "right", "bottom"),
         "cloud-southcentralus": (-7, -3, "right", "top"),
         "cloud-eastus": (7, -4, "left", "top")}


def read_inputs():
    paths = [ROOT / "inputs/sites.csv", ROOT / "results/site-coordinates.csv",
             ROOT / "results/site-rtt.csv"]
    for p in paths:
        if not p.is_file():
            raise SystemExit(f"ERROR: {p} not found")
    sites = pd.read_csv(paths[0], dtype={"coordinate_key": str})
    coords = pd.read_csv(paths[1]).set_index("site")
    rtt = pd.read_csv(paths[2])
    names = list(sites["site"])
    for what, have in (("coordinates", set(coords.index)), ("display name", set(NAME)),
                       ("label position", set(LABEL))):
        missing = sorted(set(names) - have)
        if missing:
            raise SystemExit(f"ERROR: no {what} for site(s) {missing}")
    m = rtt.pivot(index="from_site", columns="to_site", values="rtt_ms")
    missing = sorted(set(names) - set(m.index))
    if missing:
        raise SystemExit(f"ERROR: no round trip for site(s) {missing}")
    return sites, coords.loc[names], m.loc[names, names]


def carbon_intensity(regions, ci_column, carbon_dir):
    rows = []
    paths = {r: carbon_dir / f"{r}_lifecycle_emissions.csv" for r in regions}
    for p in paths.values():
        if not p.is_file():
            raise SystemExit(f"ERROR: {p} not found")
    for window in HELD_OUT:
        _, start = WINDOWS[window]
        ci = load_carbon(paths, start, WEEK_HOURS, ci_column)    # [region, hour]; fails on a gap
        for r, series in zip(regions, ci):
            rows.append({"window": window, "grid_region": r, "hours": len(series),
                         "ci_mean_g_per_kwh": series.mean(), "ci_min_g_per_kwh": series.min(),
                         "ci_max_g_per_kwh": series.max()})
    return pd.DataFrame(rows)


def draw(sites, coords, rtt, ci_by_region):
    lat0 = coords["latitude"].mean()
    x = coords["longitude"] * np.cos(np.radians(lat0))
    y = coords["latitude"]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))

    names = list(coords.index)
    for limit, colour, width, _ in reversed(TIERS):
        lower = 0.0 if limit == TIERS[0][0] else TIERS[0][0]
        for a, b in itertools.combinations(names, 2):
            r = rtt.loc[a, b]
            if lower < r <= limit:
                ax.plot([x[a], x[b]], [y[a], y[b]], color=colour, lw=width, zorder=1,
                        solid_capstyle="round")

    role = sites.set_index("site")["role"]
    grid = sites.set_index("site")["grid_region"]
    ci = np.array([ci_by_region[grid[s]] for s in names])
    norm = plt.Normalize(vmin=0.0, vmax=float(np.ceil(ci.max() / 50.0) * 50.0))
    cmap = plt.get_cmap("cividis_r")
    for kind, marker, size in (("edge", "o", 70), ("cloud", "s", 60)):
        sel = [s for s in names if role[s] == kind]
        ax.scatter(x[sel], y[sel], s=size, marker=marker, c=[ci_by_region[grid[s]] for s in sel],
                   cmap=cmap, norm=norm, edgecolors="#202020", linewidths=0.8, zorder=3)
    for s in names:
        dx, dy, ha, va = LABEL[s]
        ax.annotate(NAME[s], (x[s], y[s]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=8, zorder=4)

    # 500 km scale bar in the lower left; one projected unit is about 111 km.
    bar = 500.0 / KM_PER_DEGREE
    x0, y0 = x.min(), y.min() - 1.2
    ax.plot([x0, x0 + bar], [y0, y0], color="#202020", lw=1.2)
    ax.text(x0 + bar / 2, y0 + 0.35, "500 km", ha="center", va="bottom", fontsize=7)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Grid carbon intensity,\nheld-out weeks (g/kWh)")
    cbar.outline.set_linewidth(0.5)

    handles = [Line2D([], [], color=c, lw=w, label=lab) for _, c, w, lab in TIERS]
    handles += [Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec="#202020", label="Edge site"),
                Line2D([], [], ls="", marker="s", ms=6.5, mfc="white", mec="#202020",
                       label="Cloud region")]
    ax.legend(handles=handles, loc="lower right", ncol=2, handlelength=2.0, columnspacing=1.2)
    ax.set_aspect("equal")
    ax.margins(x=0.06, y=0.10)
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ci-column", required=True)
    p.add_argument("--carbon-dir", type=Path, default=ROOT / "data/carboncast")
    args = p.parse_args()

    sites, coords, rtt = read_inputs()
    regions = list(dict.fromkeys(sites["grid_region"]))
    ci = carbon_intensity(regions, args.ci_column, args.carbon_dir)
    out = ROOT / "results/site-carbon-intensity.csv"
    ci.to_csv(out, index=False)
    ci_by_region = ci.groupby("grid_region")["ci_mean_g_per_kwh"].mean()

    plt.rcParams.update(STYLE)
    fig = draw(sites, coords, rtt, ci_by_region)
    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    fig.savefig(figures / "fig-sites-latency.pdf", metadata={"CreationDate": None})
    fig.savefig(figures / "fig-sites-latency.png")
    plt.close(fig)
    check_pdf_fonts(figures / "fig-sites-latency.pdf")

    off = rtt.where(~np.eye(len(rtt), dtype=bool))
    pairs = [(a, b) for a, b in itertools.combinations(rtt.index, 2)]
    tier20 = sum(rtt.loc[a, b] <= 20.0 for a, b in pairs)
    tier40 = sum(rtt.loc[a, b] <= 40.0 for a, b in pairs)
    worst = off.stack().idxmax()
    print(ci.round(1).to_string(index=False))
    print(f"\nPairs: {len(pairs)}; within 20 ms: {tier20}; within 40 ms: {tier40}; "
          f"largest round trip {off.max().max():.1f} ms ({worst[0]} to {worst[1]})")
    print(f"Wrote {out.relative_to(ROOT)}, figures/fig-sites-latency.pdf and .png")


if __name__ == "__main__":
    main()
