"""Build the inputs of one experiment window: tasks, sites and carbon intensity.

All random draws use numpy generators seeded from the replicate number, so a
replicate gives the same tasks for every policy and factor level (common
random numbers). Thinning is nested: the 50 percent load level is a random
subset of the 100 percent level, and 25 percent a subset of 50 percent.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import SLOT_S, Site, Tasks
from .power import load_host_types

SLOTS_PER_DAY = 1440
LOAD_LEVELS = (1.0, 0.5, 0.25)
DATA_LEVELS = {
    "1kB": 1000.0,
    "image-224": 224 * 224 * 3.0,
    "frame-1080p": 1920 * 1080 * 3.0,
}
WINDOWS = {
    # name: (first trace day, first UTC timestamp of the calendar week)
    "calibration-april-2021": (1, "2021-04-05 00:00"),
    "held-out-january-2021": (8, "2021-01-04 00:00"),
    "held-out-july-2021": (8, "2021-07-05 00:00"),
}


@dataclass
class Workload:
    """Thinned invocations of one replicate at the reference fraction."""
    slot: np.ndarray
    function_id: np.ndarray
    day: np.ndarray
    counts: dict          # load level -> tasks per arrivals row (nested thinning)
    order_key: np.ndarray


def thin(arrivals: pd.DataFrame, fraction: float, seed: int) -> dict:
    """Nested binomial thinning of per-minute counts for every load level.

    Returns, per load level, the arrivals rows that keep at least one task and
    their thinned counts. Storing only those rows keeps memory small, since at
    small fractions almost every row thins to zero.
    """
    if not 0 < fraction <= 1:
        raise ValueError("thinning fraction must be in (0, 1]")
    rng = np.random.default_rng([seed, 1])
    full = rng.binomial(arrivals["count"].to_numpy(np.int64), fraction)
    idx = np.nonzero(full)[0]
    val = full[idx].astype(np.int64)
    del full
    out = {1.0: (idx, val)}
    for level, prev in ((0.5, 1.0), (0.25, 0.5)):
        p_idx, p_val = out[prev]
        v = rng.binomial(p_val, level / prev)
        keep = v > 0
        out[level] = (p_idx[keep], v[keep])
    return out


def home_sites(functions: pd.DataFrame, n_edge: int, seed: int) -> dict:
    """Each app, with all its functions, goes to one edge site, uniformly at random."""
    rng = np.random.default_rng([seed, 2])
    apps = np.sort(functions["app_hash"].unique())
    site_of_app = dict(zip(apps, rng.integers(0, n_edge, len(apps))))
    first = functions.drop_duplicates("function_id")
    return dict(zip(first["function_id"], first["app_hash"].map(site_of_app)))


def mixed_volumes(functions: pd.DataFrame, seed: int) -> dict:
    """Mixed data level: each function gets one of the three volumes, equal odds."""
    rng = np.random.default_rng([seed, 3])
    ids = np.sort(functions["function_id"].unique())
    values = np.array(list(DATA_LEVELS.values()))
    return dict(zip(ids, values[rng.integers(0, len(values), len(ids))]))


def build_tasks(arrivals, functions, counts, first_day, load, data_level, allowance_ms,
                home_of, volume_of, seed) -> Tasks:
    """Expand thinned counts into tasks, sorted by slot, random order within a slot."""
    idx, reps = counts[load]
    rows = arrivals[["day", "minute", "function_id"]].iloc[idx].reset_index(drop=True)

    # look values up once per arrivals row, then repeat per task (saves memory)
    dur = functions[["day", "function_id", "avg_duration_ms"]]
    rows = rows.merge(dur, on=["day", "function_id"], how="left", validate="many_to_one")
    if rows["avg_duration_ms"].isna().any():
        raise ValueError("an invocation has no duration for its day")
    row_home = rows["function_id"].map(home_of)
    if row_home.isna().any():
        raise ValueError("a function has no home site")
    if data_level == "mixed":
        row_bytes = rows["function_id"].map(volume_of).to_numpy(dtype=float)
    elif data_level in DATA_LEVELS:
        row_bytes = np.full(len(rows), DATA_LEVELS[data_level])
    else:
        raise ValueError(f"unknown data level: {data_level}")

    row_slot = ((rows["day"].to_numpy(np.int64) - first_day) * SLOTS_PER_DAY
                + rows["minute"].to_numpy(np.int64))
    if np.any(row_slot < 0):
        raise ValueError("arrivals precede the first day of the window")
    slot = np.repeat(row_slot, reps)
    work_s = np.repeat(rows["avg_duration_ms"].to_numpy(float) / 1000.0, reps)
    home = np.repeat(row_home.to_numpy(np.int64), reps)
    nbytes = np.repeat(row_bytes, reps)

    rng = np.random.default_rng([seed, 4])
    order = np.lexsort((rng.random(len(slot)), slot))
    return Tasks(slot[order], home[order], work_s[order],
                 nbytes[order], work_s[order] * 1000.0 + allowance_ms)


def horizon_slots(tasks: Tasks, days: int = 7) -> int:
    longest = int(np.ceil(tasks.work_s.max() / SLOT_S)) if len(tasks) else 0
    return days * SLOTS_PER_DAY + longest + 1


def local_peak(tasks: Tasks, n_edge: int, horizon: int) -> np.ndarray:
    """Peak per-slot core-seconds of each edge site if every task runs at home."""
    used = np.zeros((n_edge, horizon))
    k = np.ceil(tasks.work_s / SLOT_S).astype(np.int64)
    for span in np.unique(k):
        sel = k == span
        for i in range(span):
            chunk = np.where(i < span - 1, SLOT_S, tasks.work_s[sel] - SLOT_S * (span - 1))
            np.add.at(used, (tasks.home[sel], tasks.slot[sel] + i), chunk)
    return used.max(axis=1)


def load_carbon(paths: dict, start: str, hours: int, column: str | None) -> np.ndarray:
    """Hourly carbon intensity [region, hour] for one window, read by timestamp."""
    t0 = pd.Timestamp(start, tz="UTC")
    rows = []
    for region, path in paths.items():
        df = pd.read_csv(path)
        tcol = next((c for c in df.columns if "time" in c.lower()), None)
        if tcol is None:
            raise ValueError(f"{path}: no timestamp column")
        times = pd.to_datetime(df[tcol], utc=True)
        window = df[(times >= t0) & (times < t0 + pd.Timedelta(hours=hours))]
        window_times = pd.to_datetime(window[tcol], utc=True)
        if column is None:
            numeric = [c for c in window.columns
                       if c != tcol and pd.api.types.is_numeric_dtype(window[c])]
            if len(numeric) != 1:
                raise ValueError(f"{path}: choose the carbon column with --ci-column from {numeric}")
            col = numeric[0]
        else:
            if column not in window.columns:
                raise ValueError(f"{path}: column {column} not found")
            col = column
        expected = pd.date_range(t0, periods=hours, freq="h")
        series = pd.Series(window[col].to_numpy(dtype=float), index=window_times)
        series = series[~series.index.duplicated()].reindex(expected)
        if series.isna().any():
            raise ValueError(f"{path}: {int(series.isna().sum())} missing hours in the window")
        rows.append(series.to_numpy())
    return np.vstack(rows)


def make_sites(sites_csv, pue_csv, meta_csv, curves_csv, regions, edge_hosts):
    """Site objects in the order of sites.csv, with the surveyed edge PUE."""
    hosts = load_host_types(meta_csv, curves_csv)
    pue = pue_csv.set_index("site")["pue"]
    edge_speed = hosts["edge"].ops_per_core
    out = []
    for row in sites_csv.itertuples():
        if row.site not in pue.index:
            raise ValueError(f"no PUE for {row.site}")
        host = hosts[row.role]
        out.append(Site(
            name=row.site, role=row.role, region=regions.index(row.grid_region), host=host,
            pue=float(pue[row.site]), speed=host.ops_per_core / edge_speed,
            hosts=int(edge_hosts[row.site]) if row.role == "edge" else None))
    return out


def nearest_cloud_pue(sites, rtt):
    """Copy of sites with each edge PUE set to that of its nearest cloud region."""
    clouds = [i for i, s in enumerate(sites) if s.role == "cloud"]
    out = []
    for i, s in enumerate(sites):
        if s.role == "edge":
            j = min(clouds, key=lambda c: rtt[i, c])
            out.append(Site(s.name, s.role, s.region, s.host, sites[j].pue, s.speed, s.hosts))
        else:
            out.append(s)
    return out
