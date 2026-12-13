"""Tables and figures for the paper, built only from committed result files.

Reads (all under results/):
    sweep-calibration-april-2021[-latency-robustness].csv
    sweep-held-out-january-2021[-latency-robustness].csv
    sweep-held-out-july-2021[-latency-robustness].csv
    exact-calibration-april-2021.csv
    by-home-held-out-january-2021.csv, by-home-held-out-july-2021.csv
    by-home-held-out-january-2021-without-edge-BPAT.csv (and the July file)

Savings are those of carbon-greedy against local-only in the same replicate
and cell. Carbon-greedy rejects no task in any sweep cell (checked here; the
script stops otherwise), so the comparison rule of the design note holds.

Writes:
    results/table-savings-by-allowance.csv
        per run and allowance, for each carbon basis: mean, smallest and
        largest cell mean over the 48 cells (factor combinations), and the
        number of cells with a positive saving.
    results/table-factor-effects.csv
        held-out windows, fitted latency: for each allowance and basis, the
        mean saving at every level of every factor (month, load, data volume,
        network energy model, edge PUE), and each factor's share of the
        variance of the saving over all replicate-cell rows (main-effect sum
        of squares over total sum of squares; the design is a full factorial,
        so main effects are orthogonal).
    results/table-pue-contribution.csv
        held-out windows, fitted latency: saving with surveyed edge PUE minus
        saving with edge PUE set to the nearest cloud's, paired by replicate
        and cell; the part of the saving that comes from facility efficiency.
    results/table-by-home.csv
        held-out windows, power network model, surveyed edge PUE, fitted
        latency (exploratory, added after the held-out runs): per month,
        allowance and home site, the mean dynamic saving of the home site's
        tasks, the mean carbon intensity of its grid and of the grids where its
        tasks ran, and the shares run locally, at a peer edge and in the cloud.
    results/table-destinations.csv
        the same cells: share of all placed tasks that ran at each site.
    results/table-bpat-exclusion.csv
        held-out windows, power network model, surveyed edge PUE, fitted
        latency (exploratory): carbon-greedy saving against local-only on all
        three bases, with the BPAT edge site open to other homes (from the
        sweep) and closed to them (from the per-home runs), per allowance:
        mean, smallest and largest over replicate-cell rows.
    figures/fig-bpat-exclusion.pdf
    figures/fig-savings-by-allowance.pdf
    figures/fig-factor-effects.pdf
    figures/fig-exact-gap.pdf
    figures/fig-by-home.pdf
        vector files with TrueType fonts embedded, for submission (the journal
        asks charts to be vector art, or bitmaps of at least 1000 dpi). Each
        figure is also written as a 400 dpi PNG of the same name for viewing in
        the repository; the PDF is the file of record.

Usage:
    python scripts/analyse_results.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
import numpy as np                                                 # noqa: E402
import pandas as pd                                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RUNS = {
    "calibration-april-2021": "April (calibration)",
    "held-out-january-2021": "January",
    "held-out-july-2021": "July",
}
CELL = ["load", "data", "allowance_ms", "network_model", "edge_pue"]
BASES = {
    "dynamic": "carbon_dynamic_g",
    "off_when_empty": "carbon_attributed_g",
    "always_on": "carbon_attributed_edge_always_on_g",
}
BASIS_TITLE = {
    "dynamic": "Dynamic carbon",
    "off_when_empty": "Attributed, hosts off when empty",
    "always_on": "Attributed, edge always on",
}
SAVINGS_TITLE = {
    "dynamic": "Dynamic: largest cut at 80 ms",
    "off_when_empty": "Off when empty: wide spread",
    "always_on": "Always on: near zero at best",
}
FACTORS = {
    "window": ("Month", {"held-out-january-2021": "January", "held-out-july-2021": "July"}),
    "load": ("Load", {0.25: "25 %", 0.5: "50 %", 1.0: "100 %"}),
    "data": ("Data per task", {"1kB": "1 kB", "image-224": "224 px image",
                               "frame-1080p": "1080p frame", "mixed": "Mixed"}),
    "network_model": ("Network energy", {"power": "Power model", "intensity": "Upper bound"}),
    "edge_pue": ("Edge PUE", {"survey": "Survey (1.56)", "nearest-cloud": "Nearest cloud"}),
}
COLOURS = {"held-out-january-2021": "#1f5fa8", "held-out-july-2021": "#c4661f",
           "calibration-april-2021": "#6b6b6b"}
MARKERS = {"held-out-january-2021": "o", "held-out-july-2021": "s", "calibration-april-2021": "^"}

STYLE = {
    "font.family": "DejaVu Sans",   # ships with matplotlib, so every machine draws the same
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    "axes.titlelocation": "left", "axes.titleweight": "normal", "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
}

# Cloud regions by the names used in the text and in Table 1.
SITE_LABEL = {"cloud-westus": "West US", "cloud-southcentralus": "South Central US",
              "cloud-eastus": "East US"}


def label_panels(axes) -> None:
    """Prefix each panel title with (a), (b), ... so the text can cite single panels."""
    loc = plt.rcParams["axes.titlelocation"]   # titles sit on the left (STYLE)
    for letter, ax in zip("abcdefgh", np.ravel(axes)):
        title = ax.get_title(loc=loc)
        if not title:
            raise SystemExit("ERROR: panel without a title; set it before label_panels")
        ax.set_title(f"({letter}) {title}", loc=loc)


def savings(path: Path) -> pd.DataFrame:
    """Per replicate and cell: carbon-greedy saving against local-only, in percent."""
    if not path.is_file():
        raise SystemExit(f"ERROR: {path} not found")
    d = pd.read_csv(path)
    keys = ["seed"] + CELL
    local = d[d["policy"] == "local-only"].set_index(keys)
    cg = d[d["policy"] == "carbon-greedy"].set_index(keys)
    if local.index.duplicated().any() or cg.index.duplicated().any():
        raise SystemExit(f"ERROR: duplicate rows per replicate and cell in {path.name}")
    if (local["violation_rate"] > 0).any() or (cg["violation_rate"] > 0).any():
        raise SystemExit(f"ERROR: local-only or carbon-greedy rejected tasks in {path.name}")
    if not cg.index.sort_values().equals(local.index.sort_values()):
        raise SystemExit(f"ERROR: carbon-greedy and local-only cover different cells in {path.name}")
    local = local.loc[cg.index]
    out = pd.DataFrame(index=cg.index)
    for name, col in BASES.items():
        out[name] = 100.0 * (1.0 - cg[col] / local[col])
    for col in ("share_local", "share_peer_edge", "share_cloud"):
        out[col] = cg[col]
    out = out.reset_index()
    out["window"] = d["window"].iloc[0]
    return out


def load_all():
    runs = {}
    for window in RUNS:
        for robust in (False, True):
            name = f"sweep-{window}{'-latency-robustness' if robust else ''}.csv"
            s = savings(RESULTS / name)
            s["latency"] = "plus-14.2-ms" if robust else "fitted"
            runs[(window, robust)] = s
    return runs


def table_by_allowance(runs) -> pd.DataFrame:
    rows = []
    for (window, robust), s in runs.items():
        cell_means = s.groupby(CELL)[list(BASES)].mean().reset_index()
        for a, g in cell_means.groupby("allowance_ms"):
            for b in BASES:
                rows.append({"window": window, "latency": "plus-14.2-ms" if robust else "fitted",
                             "allowance_ms": a, "basis": b, "cells": len(g),
                             "saving_pct_mean": g[b].mean(), "saving_pct_min": g[b].min(),
                             "saving_pct_max": g[b].max(), "cells_positive": int((g[b] > 0).sum())})
    return pd.DataFrame(rows)


def table_factors(held: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, g in held[held["allowance_ms"] > 0].groupby("allowance_ms"):
        for b in BASES:
            y = g[b]
            total = float(((y - y.mean()) ** 2).sum())
            for f, (label, levels) in FACTORS.items():
                means = g.groupby(f)[b].agg(["mean", "size"])
                ss = float((means["size"] * (means["mean"] - y.mean()) ** 2).sum())
                for level, r in means.iterrows():
                    rows.append({"allowance_ms": a, "basis": b, "factor": label,
                                 "level": levels[level], "rows": int(r["size"]),
                                 "saving_pct_mean": r["mean"],
                                 "variance_share": ss / total if total > 0 else np.nan})
    return pd.DataFrame(rows)


def table_pue(held: pd.DataFrame) -> pd.DataFrame:
    keys = ["window", "seed", "load", "data", "allowance_ms", "network_model"]
    s = held.set_index(keys + ["edge_pue"])[list(BASES)].unstack("edge_pue")
    rows = []
    for b in BASES:
        diff = (s[(b, "survey")] - s[(b, "nearest-cloud")]).rename("diff").reset_index()
        for a, g in diff.groupby("allowance_ms"):
            rows.append({"allowance_ms": a, "basis": b, "pairs": len(g),
                         "survey_minus_nearest_cloud_pct_mean": g["diff"].mean(),
                         "min": g["diff"].min(), "max": g["diff"].max()})
    return pd.DataFrame(rows)


def fig_savings(runs):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, b in zip(axes, BASES):
        for window in ("held-out-january-2021", "held-out-july-2021"):
            for robust in (False, True):
                cm = runs[(window, robust)].groupby(CELL)[b].mean().reset_index()
                g = cm.groupby("allowance_ms")[b]
                x = np.array(sorted(cm["allowance_ms"].unique()))
                ax.fill_between(x, g.min().loc[x], g.max().loc[x], color=COLOURS[window],
                                alpha=0.10 if not robust else 0.0, lw=0)
                ax.plot(x, g.mean().loc[x], color=COLOURS[window], marker=MARKERS[window],
                        ms=3.5, lw=1.4 if not robust else 1.0, ls="-" if not robust else "--",
                        mfc=COLOURS[window] if not robust else "white",
                        label=f"{RUNS[window]}{', +14.2 ms' if robust else ''}")
        ax.axhline(0, color="#6B6B6B", lw=0.6)
        ax.set_xticks([0, 20, 40, 80])
        ax.set_xlabel("Latency allowance (ms)")
        ax.set_title(SAVINGS_TITLE[b])
        ax.margins(x=0.04, y=0.06)
    axes[0].set_ylabel("Saving vs local-only (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    label_panels(axes)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=4, handlelength=2.2,
               bbox_to_anchor=(0.5, 0.0))
    return fig


FACTOR_TITLE = {"dynamic": "Dynamic, 80 ms: data, network lead",
                "always_on": "Edge always on, 80 ms: load leads"}


def fig_factors(fac: pd.DataFrame, allowance=80.0):
    sel = fac[fac["allowance_ms"] == allowance]
    order = [(label, levels[k]) for label, levels in FACTORS.values() for k in levels]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, b in zip(axes, ("dynamic", "always_on")):
        s = sel[sel["basis"] == b].set_index(["factor", "level"])
        y = np.arange(len(order))[::-1]
        vals = [s.loc[o, "saving_pct_mean"] for o in order]
        ax.scatter(vals, y, s=14, color="#1f5fa8", zorder=3)
        grand = sel[sel["basis"] == b].groupby("factor")["saving_pct_mean"].mean().iloc[0]
        ax.axvline(grand, color="#6B6B6B", lw=0.6, ls=":")
        ax.set_title(FACTOR_TITLE[b])
        ax.set_xlabel("Mean saving vs local-only (%)")
        ax.margins(x=0.08)
    axes[0].set_yticks(np.arange(len(order))[::-1])
    axes[0].set_yticklabels([f"{f}: {lvl}" for f, lvl in order])
    label_panels(axes)
    fig.tight_layout(w_pad=1.0)
    return fig


def fig_exact():
    path = RESULTS / "exact-calibration-april-2021.csv"
    if not path.is_file():
        raise SystemExit(f"ERROR: {path} not found")
    d = pd.read_csv(path)
    cg = d[d["policy"] == "carbon-greedy"].copy()
    cg["extra_pct"] = 100.0 * cg["extra_rejections"] / cg["tasks"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    shade = {20.0: "#9bb7d9", 40.0: "#4f80bf", 80.0: "#1f3f73"}
    mark = {20.0: "o", 40.0: "s", 80.0: "D"}
    offs = {20.0: -0.12, 40.0: 0.0, 80.0: 0.12}
    loads = sorted(cg["load_multiplier"].unique())
    pos = {m: i for i, m in enumerate(loads)}
    for a in (20.0, 40.0, 80.0):
        g = cg[cg["allowance_ms"] == a]
        x = g["load_multiplier"].map(pos) + offs[a]
        axes[0].scatter(x, g["extra_pct"], s=9, color=shade[a], marker=mark[a],
                        alpha=0.8, label=f"{a:.0f} ms")
        same = g.dropna(subset=["gap_to_exact_pct"])
        axes[1].scatter(same["load_multiplier"].map(pos) + offs[a], same["gap_to_exact_pct"],
                        s=9, color=shade[a], marker=mark[a], alpha=0.8)
    for ax in axes:
        ax.set_xticks(range(len(loads)))
        ax.set_xticklabels([f"x{m:g}" for m in loads])
        ax.set_xlabel("Load (multiple of reference)")
        ax.margins(x=0.08, y=0.06)
    axes[0].set_ylabel("Extra rejected tasks (%)")
    axes[0].set_title("Under load, carbon-greedy rejects more")
    axes[0].legend(title="Allowance", loc="upper left", title_fontsize=8)
    axes[1].set_ylabel("Carbon above exact (%)")
    axes[1].set_title("At equal rejections, within 10 % of exact")
    missing = [a for a in (20.0, 40.0, 80.0)
               if cg[(cg["allowance_ms"] == a) & (cg["load_multiplier"] == loads[-1])]
               ["gap_to_exact_pct"].notna().sum() == 0]
    for a in missing:
        axes[1].text(pos[loads[-1]] + offs[a], 0, "n.d.", ha="center", va="bottom",
                     fontsize=7, color="#6B6B6B")
    label_panels(axes)
    fig.tight_layout(w_pad=1.5)
    return fig


HOME_KEYS = ["window", "seed", "load", "data", "allowance_ms", "home_site"]


def by_home_savings():
    """Per home site and cell: carbon-greedy against local-only, dynamic basis."""
    frames = []
    for window in ("held-out-january-2021", "held-out-july-2021"):
        path = RESULTS / f"by-home-{window}.csv"
        if not path.is_file():
            raise SystemExit(f"ERROR: {path} not found; run scripts/run_by_home.py")
        frames.append(pd.read_csv(path))
    d = pd.concat(frames)
    lo = d[d["policy"] == "local-only"].set_index(HOME_KEYS)
    cg = d[d["policy"] == "carbon-greedy"].set_index(HOME_KEYS)
    if lo.index.duplicated().any() or not lo.index.sort_values().equals(cg.index.sort_values()):
        raise SystemExit("ERROR: local-only and carbon-greedy per-home rows do not pair up")
    if (cg["placed"] != cg["tasks"]).any():
        raise SystemExit("ERROR: carbon-greedy rejected tasks in the per-home runs")
    lo = lo.loc[cg.index]
    out = pd.DataFrame({
        "saving_dynamic_pct": 100.0 * (1.0 - cg["dynamic_g"] / lo["dynamic_g"]),
        "ci_home_g_per_kwh": cg["ci_home_g_per_kwh"],
        "ci_where_run_g_per_kwh": cg["ci_where_run_g_per_kwh"],
        "share_local": cg["share_local"], "share_peer_edge": cg["share_peer_edge"],
        "share_cloud": cg["share_cloud"],
    }).reset_index()
    dest = cg[[c for c in cg.columns if c.startswith("to_")]].reset_index()
    return out, dest


def table_by_home(per_home: pd.DataFrame) -> pd.DataFrame:
    cols = ["saving_dynamic_pct", "ci_home_g_per_kwh", "ci_where_run_g_per_kwh",
            "share_local", "share_peer_edge", "share_cloud"]
    return per_home.groupby(["window", "allowance_ms", "home_site"])[cols].mean().reset_index()


def table_destinations(dest: pd.DataFrame) -> pd.DataFrame:
    to = [c for c in dest.columns if c.startswith("to_")]
    tot = dest.groupby(["window", "allowance_ms"])[to].sum()
    share = tot.div(tot.sum(axis=1), axis=0)
    share.columns = [c[3:] for c in to]
    return share.reset_index()


def fig_by_home(tab: pd.DataFrame, dest_share: pd.DataFrame):
    order = (tab[tab["allowance_ms"] == 80].groupby("home_site")["ci_home_g_per_kwh"]
             .mean().sort_values().index.tolist())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    y = np.arange(len(order))
    for a, mk, col in ((40.0, "s", "#7fa3cf"), (80.0, "D", "#1f3f73")):
        g = tab[tab["allowance_ms"] == a].groupby("home_site")["saving_dynamic_pct"]
        lo, hi, mean = g.min().loc[order], g.max().loc[order], g.mean().loc[order]
        ax.hlines(y, lo, hi, color=col, lw=1.0)
        ax.scatter(mean, y, marker=mk, s=16, color=col, zorder=3, label=f"{a:.0f} ms")
    ax.axvline(0, color="#6B6B6B", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([o.replace("edge-", "") for o in order])
    ax.set_xlabel("Dynamic saving of home tasks (%)")
    ax.set_title("Every region but BPAT gains at 80 ms")
    ax.legend(title="Allowance", loc="lower center", bbox_to_anchor=(0.42, 0.0), title_fontsize=8)
    ax.margins(x=0.06)
    ax = axes[1]
    sites = [c for c in dest_share.columns if c not in ("window", "allowance_ms")]
    m = dest_share.groupby("allowance_ms")[sites].mean()
    x = np.arange(len(sites))
    for a, off, col, hatch in ((40.0, -0.2, "#7fa3cf", "////"), (80.0, 0.2, "#1f3f73", "")):
        ax.bar(x + off, 100 * m.loc[a].values, width=0.38, color=col, hatch=hatch,
               edgecolor="white", lw=0, label=f"{a:.0f} ms")
    ax.legend(title="Allowance", loc="upper left", title_fontsize=8)
    ax.set_xticks(x)
    missing = [s for s in sites if s.startswith("cloud-") and s not in SITE_LABEL]
    if missing:
        raise SystemExit(f"ERROR: no display name for cloud site(s) {missing}")
    ax.set_xticklabels([SITE_LABEL.get(s, s.replace("edge-", "")) for s in sites],
                       rotation=60, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Share of all tasks run there (%)")
    ax.set_title("At 80 ms most work moves to BPAT")
    label_panels(axes)
    fig.tight_layout(w_pad=1.5)
    return fig


EXCLUDED = "edge-BPAT"


def bpat_exclusion() -> pd.DataFrame:
    """Per replicate and cell: savings with and without the BPAT edge as a destination."""
    keys = ["seed", "load", "data", "allowance_ms"]
    frames = []
    for window in ("held-out-january-2021", "held-out-july-2021"):
        sweep = pd.read_csv(RESULTS / f"sweep-{window}.csv")
        sweep = sweep[(sweep["network_model"] == "power") & (sweep["edge_pue"] == "survey")]
        path = RESULTS / f"by-home-{window}-without-{EXCLUDED}.csv"
        if not path.is_file():
            raise SystemExit(f"ERROR: {path} not found; run scripts/run_by_home.py --exclude-destination {EXCLUDED}")
        wo = pd.read_csv(path)
        wo = (wo.groupby(keys + ["policy"])[["run_" + c for c in BASES.values()]].first()
                .rename(columns=lambda c: c[4:]).reset_index())
        lo_with = sweep[sweep["policy"] == "local-only"].set_index(keys)[list(BASES.values())]
        lo_wo = wo[wo["policy"] == "local-only"].set_index(keys)[list(BASES.values())]
        if not lo_wo.index.sort_values().equals(lo_with.index.sort_values()):
            raise SystemExit(f"ERROR: the exclusion run and the sweep cover different cells ({window})")
        rel = ((lo_wo - lo_with.loc[lo_wo.index]).abs() / lo_with.loc[lo_wo.index]).max().max()
        if rel > 1e-9:
            raise SystemExit(f"ERROR: local-only differs between the sweep and the exclusion run ({rel})")
        for case, src in (("open", sweep), ("closed", wo)):
            cg = src[src["policy"] == "carbon-greedy"].set_index(keys)[list(BASES.values())]
            lo = src[src["policy"] == "local-only"].set_index(keys)[list(BASES.values())].loc[cg.index]
            sv = 100.0 * (1.0 - cg / lo)
            sv.columns = list(BASES)
            sv = sv.reset_index()
            sv["window"], sv["bpat_destination"] = window, case
            frames.append(sv)
    return pd.concat(frames)


def table_bpat(sv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (case, a), g in sv.groupby(["bpat_destination", "allowance_ms"]):
        for b in BASES:
            rows.append({"bpat_destination": case, "allowance_ms": a, "basis": b, "rows": len(g),
                         "saving_pct_mean": g[b].mean(), "saving_pct_min": g[b].min(),
                         "saving_pct_max": g[b].max(), "rows_positive": int((g[b] > 0).sum())})
    return pd.DataFrame(rows)


def fig_bpat(tab: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    style = {"open": ("#1f3f73", "o", "-", "BPAT open to other regions"),
             "closed": ("#c4661f", "s", "--", "BPAT closed to other regions")}
    titles = {"dynamic": "Dynamic: BPAT carries it",
              "off_when_empty": "Hosts off when empty",
              "always_on": "Always on: negative if closed"}
    for ax, b in zip(axes, BASES):
        for case, (col, mk, ls, label) in style.items():
            g = tab[(tab["bpat_destination"] == case) & (tab["basis"] == b)].sort_values("allowance_ms")
            x = g["allowance_ms"].to_numpy()
            ax.fill_between(x, g["saving_pct_min"], g["saving_pct_max"], color=col, alpha=0.10, lw=0)
            ax.plot(x, g["saving_pct_mean"], color=col, marker=mk, ls=ls, ms=3.5, lw=1.3, label=label)
        ax.axhline(0, color="#6B6B6B", lw=0.6)
        ax.set_xticks([0, 20, 40, 80])
        ax.set_xlabel("Latency allowance (ms)")
        ax.set_title(titles[b])
        ax.margins(x=0.04, y=0.06)
    axes[0].set_ylabel("Saving vs local-only (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    label_panels(axes)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.1, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    return fig


def check_pdf_fonts(path: Path) -> None:
    """Stop if a figure PDF holds a Type 3 font or a font that is not embedded.

    Matplotlib writes font dictionaries as plain text, so the markers can be
    read from the file directly: /FontFile2 is an embedded TrueType program.
    """
    raw = path.read_bytes()
    if b"/Subtype /Type3" in raw:
        raise SystemExit(f"ERROR: {path.name} contains a Type 3 font; set pdf.fonttype to 42")
    fonts = raw.count(b"/Type /Font ")
    embedded = raw.count(b"/FontFile2")
    if fonts == 0 or embedded == 0:
        raise SystemExit(f"ERROR: {path.name} has no embedded TrueType font "
                         f"({fonts} font dictionaries, {embedded} embedded programs)")


def main() -> None:
    plt.rcParams.update(STYLE)
    FIGURES.mkdir(exist_ok=True)
    runs = load_all()

    t1 = table_by_allowance(runs)
    t1.to_csv(RESULTS / "table-savings-by-allowance.csv", index=False)
    held = pd.concat([runs[(w, False)] for w in ("held-out-january-2021", "held-out-july-2021")])
    t2 = table_factors(held)
    t2.to_csv(RESULTS / "table-factor-effects.csv", index=False)
    t3 = table_pue(held)
    t3.to_csv(RESULTS / "table-pue-contribution.csv", index=False)

    per_home, dest = by_home_savings()
    t4 = table_by_home(per_home)
    t4.to_csv(RESULTS / "table-by-home.csv", index=False)
    t5 = table_destinations(dest)
    t5.to_csv(RESULTS / "table-destinations.csv", index=False)

    t6 = table_bpat(bpat_exclusion())
    t6.to_csv(RESULTS / "table-bpat-exclusion.csv", index=False)

    for name, fig in (("fig-bpat-exclusion", fig_bpat(t6)),
                      ("fig-by-home", fig_by_home(t4, t5)),
                      ("fig-savings-by-allowance", fig_savings(runs)),
                      ("fig-factor-effects", fig_factors(t2)),
                      ("fig-exact-gap", fig_exact())):
        # No creation date in the PDF, so a rerun on the same results gives the same file.
        fig.savefig(FIGURES / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(FIGURES / f"{name}.png")
        plt.close(fig)
        check_pdf_fonts(FIGURES / f"{name}.pdf")

    shares = (t2.drop_duplicates(["allowance_ms", "basis", "factor"])
                .pivot_table(index=["allowance_ms", "basis"], columns="factor", values="variance_share"))
    print("Share of variance of the saving explained by each factor (held-out, fitted latency):")
    print(shares.round(3).to_string())
    print("\nEdge PUE contribution (survey minus nearest-cloud, percentage points):")
    print(t3.round(2).to_string(index=False))
    print("\nWrote results/table-*.csv, figures/fig-*.pdf (fonts embedded, checked) "
          "and figures/fig-*.png previews")


if __name__ == "__main__":
    main()
