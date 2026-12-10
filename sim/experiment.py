"""Shared set-up for the sweep and the calibration scripts."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import SLOT_S
from .scenario import (SLOTS_PER_DAY, WINDOWS, build_tasks, home_sites, load_carbon, local_peak,
                       make_sites, mixed_volumes, thin)

WEEK_SLOTS = 7 * SLOTS_PER_DAY


@dataclass
class Context:
    window: str
    first_day: int
    functions: pd.DataFrame
    arrivals: pd.DataFrame
    names: list
    regions: list
    n_edge: int
    rtt: np.ndarray
    horizon: int
    hours: int
    fraction: float
    site_sets: dict    # seed -> list of Site with that replicate's fleet
    ci: np.ndarray | None


def rtt_matrix(path, site_names, robustness):
    df = pd.read_csv(path)
    col = "rtt_ms_robustness" if robustness else "rtt_ms"
    m = df.pivot(index="from_site", columns="to_site", values=col)
    missing = set(site_names) - set(m.index)
    if missing:
        raise SystemExit(f"ERROR: no latency for sites {sorted(missing)}")
    return m.loc[site_names, site_names].to_numpy(dtype=float)


def prepare(window, fraction, seeds, held_out=False, latency_robustness=False,
            read_carbon=True, ci_column=None, functions_dir=Path("data/functions"),
            carbon_dir=Path("data/carboncast")) -> Context:
    if window not in WINDOWS:
        raise SystemExit(f"ERROR: unknown window {window}")
    if window.startswith("held-out") and not held_out:
        raise SystemExit("ERROR: held-out windows need --held-out (final full run only)")
    first_day, start = WINDOWS[window]
    tag = f"days-{first_day:02d}-{first_day + 6:02d}"
    functions = pd.read_parquet(functions_dir / f"functions-{tag}.parquet")
    arrivals = pd.read_parquet(functions_dir / f"arrivals-{tag}.parquet")

    sites_csv = pd.read_csv("inputs/sites.csv", dtype={"coordinate_key": str})
    names = list(sites_csv["site"])
    regions = list(dict.fromkeys(sites_csv["grid_region"]))
    n_edge = int((sites_csv["role"] == "edge").sum())
    if list(sites_csv["role"][:n_edge]) != ["edge"] * n_edge:
        raise SystemExit("ERROR: edge sites must come first in inputs/sites.csv")
    rtt = rtt_matrix("results/site-rtt.csv", names, latency_robustness)

    longest_s = functions["avg_duration_ms"].max() / 1000.0
    horizon = 7 * 1440 + int(np.ceil(longest_s / SLOT_S)) + 1
    hours = int(np.ceil(horizon / 60)) + 1

    meta = pd.read_csv("inputs/host-types.csv")
    curves = pd.read_csv("inputs/specpower-curves.csv")
    pue_csv = pd.read_csv("inputs/pue.csv")
    edge_cores = int(meta.loc[meta["host_type"] == "edge", "cores"].iloc[0])
    site_sets, fleet_rows = {}, []
    for seed in range(seeds):
        counts, home_of, volume_of = draw(arrivals, functions, n_edge, fraction, seed)
        t = build_tasks(arrivals, functions, counts, first_day, 1.0, "1kB", 0.0,
                        home_of, volume_of, seed)
        peak = local_peak(t, n_edge, horizon)
        hosts = np.maximum(np.ceil(peak / (edge_cores * SLOT_S) - 1e-9), 1).astype(int)
        fleet = {n: int(h) for n, h in zip(names[:n_edge], hosts)}
        site_sets[seed] = make_sites(sites_csv, pue_csv, meta, curves, regions, fleet)
        for n, h, pk in zip(names[:n_edge], hosts, peak):
            fleet_rows.append({"seed": seed, "site": n, "hosts": int(h), "peak_core_seconds": pk})
        print(f"seed {seed}: {len(t)} tasks at full load; edge hosts {fleet}", flush=True)
        del t, counts
    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(fleet_rows).to_csv(Path("results") / f"fleet-{window}.csv", index=False)

    ci = None
    if read_carbon:
        paths = {r: carbon_dir / f"{r}_lifecycle_emissions.csv" for r in regions}
        ci = load_carbon(paths, start, hours, ci_column)
    return Context(window, first_day, functions, arrivals, names, regions, n_edge, rtt,
                   horizon, hours, fraction, site_sets, ci)


def draw(arrivals, functions, n_edge, fraction, seed):
    """The random draws of one replicate. Seeded, so recomputing gives the same result."""
    return (thin(arrivals, fraction, seed), home_sites(functions, n_edge, seed),
            mixed_volumes(functions, seed))


def replicate(ctx: Context, seed):
    return draw(ctx.arrivals, ctx.functions, ctx.n_edge, ctx.fraction, seed)


def tasks_for(ctx: Context, seed, load, data, drawn=None):
    counts, home_of, volume_of = drawn if drawn is not None else replicate(ctx, seed)
    return build_tasks(ctx.arrivals, ctx.functions, counts, ctx.first_day, load, data, 0.0,
                       home_of, volume_of, seed)


def edge_utilisation(world, sites) -> float:
    edge = [i for i, s in enumerate(sites) if s.role == "edge"]
    cap = sum(sites[i].capacity for i in edge) * 7 * 1440
    return float(sum(world.used[i, :7 * 1440].sum() for i in edge) / cap)


CHUNK_ROWS = 5_000_000


def arrival_slots(ctx: Context) -> np.ndarray:
    """Slot of every arrivals row (int32, built in place to keep memory low)."""
    a = ctx.arrivals
    slots = a["day"].to_numpy().astype(np.int32)
    slots -= ctx.first_day
    slots *= SLOTS_PER_DAY
    slots += a["minute"].to_numpy()
    return slots


def peak_slot(ctx: Context, slots) -> int:
    """Minute of the week with the largest expected execution demand (unthinned trace).

    Demand is invocations times the function's mean duration that day, summed
    per minute. Durations are looked up in a dense day by function table and
    the arrivals are processed in chunks, so no large merge is needed.
    """
    f = ctx.functions
    if f.duplicated(["day", "function_id"]).any():
        raise SystemExit("ERROR: a function has more than one duration record for a day")
    day_off = f["day"].to_numpy(np.int64) - ctx.first_day
    fid = f["function_id"].to_numpy(np.int64)
    if day_off.min() < 0 or day_off.max() > 6 or fid.min() < 0:
        raise SystemExit("ERROR: function records outside the window or with negative ids")
    table = np.full((7, int(fid.max()) + 1), np.nan)
    table[day_off, fid] = f["avg_duration_ms"].to_numpy(float) / 1000.0

    a = ctx.arrivals
    day, func, count = a["day"].to_numpy(), a["function_id"].to_numpy(), a["count"].to_numpy()
    if func.max() >= table.shape[1]:
        raise SystemExit("ERROR: an invocation has no duration for its day")
    demand = np.zeros(WEEK_SLOTS)
    for i in range(0, len(a), CHUNK_ROWS):
        j = slice(i, i + CHUNK_ROWS)
        dur = table[day[j].astype(np.int64) - ctx.first_day, func[j]]
        if np.isnan(dur).any():
            raise SystemExit("ERROR: an invocation has no duration for its day")
        demand += np.bincount(slots[j], weights=count[j] * dur, minlength=WEEK_SLOTS)[:WEEK_SLOTS]
    return int(np.argmax(demand))


def window_tasks(ctx: Context, slots, seed, start, minutes, mult, allowance_ms, data):
    """Tasks of one replicate in a window of slots, thinned at mult times the fraction."""
    sel = (slots >= start) & (slots < start + minutes)
    sub = ctx.arrivals[sel].reset_index(drop=True)
    counts = thin(sub, ctx.fraction * mult, seed)
    t = build_tasks(sub, ctx.functions, counts, ctx.first_day, 1.0, data, allowance_ms,
                    home_sites(ctx.functions, ctx.n_edge, seed),
                    mixed_volumes(ctx.functions, seed), seed)
    if len(t) == 0:
        raise SystemExit(f"ERROR: empty window (seed {seed}, start {start}, x{mult})")
    return t
