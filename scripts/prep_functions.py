"""Prepare the Azure Functions 2019 trace for the simulator.

Reads, for each requested day d, the files
    invocations_per_function_md.anon.dNN.csv
    function_durations_percentiles.anon.dNN.csv
and writes a compact form:
    <out-dir>/functions-days-<first>-<last>.parquet   one row per function and day
    <out-dir>/arrivals-days-<first>-<last>.parquet    non-zero (day, minute, function) counts;
                                                      minute is 0 to 1439 (trace columns 1 to 1440)
    results/functions-prep-summary-days-<first>-<last>.csv

Each invocation later becomes one task whose execution time is the function's
average duration for that day (milliseconds in the trace). The trace gives
percentiles of per-function averages, not of single invocations, so the
average is used as stated in the design note.

Held-out rule: days 8 to 14 are held out. They are refused unless
--held-out is given, which is only for the final full run.

Functions with invocations but no duration record for that day are dropped;
the summary reports how many invocations this removes.

Usage:
    python prep_functions.py --trace-dir data/functions --days 1-7
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CALIBRATION_DAYS = set(range(1, 8))
HELD_OUT_DAYS = set(range(8, 15))
KEYS = ["HashOwner", "HashApp", "HashFunction"]
CHUNK_ROWS = 5000


def parse_days(text: str) -> list:
    days = set()
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            days.update(range(int(lo), int(hi) + 1))
        else:
            days.add(int(part))
    bad = days - CALIBRATION_DAYS - HELD_OUT_DAYS
    if bad:
        raise SystemExit(f"ERROR: days outside 1 to 14: {sorted(bad)}")
    return sorted(days)


def read_day(trace_dir: Path, day: int, function_ids: dict):
    inv_path = trace_dir / f"invocations_per_function_md.anon.d{day:02d}.csv"
    dur_path = trace_dir / f"function_durations_percentiles.anon.d{day:02d}.csv"
    for path in (inv_path, dur_path):
        if not path.is_file():
            raise SystemExit(f"ERROR: file not found: {path}")

    durations = pd.read_csv(dur_path, usecols=KEYS + ["Average", "Count"])
    durations = durations.drop_duplicates(subset=KEYS)
    duration_lookup = {
        tuple(k): v for k, v in zip(durations[KEYS].itertuples(index=False), durations["Average"])
    }

    minute_cols = [str(m) for m in range(1, 1441)]
    arrivals, functions = [], []
    total_inv = dropped_inv = dropped_fn = 0

    for chunk in pd.read_csv(inv_path, chunksize=CHUNK_ROWS):
        missing = [c for c in KEYS + ["Trigger"] + minute_cols if c not in chunk.columns]
        if missing:
            raise SystemExit(f"ERROR: {inv_path.name} lacks columns, first missing: {missing[0]}")
        counts = chunk[minute_cols].to_numpy(dtype=np.int64)
        per_fn = counts.sum(axis=1)
        total_inv += int(per_fn.sum())

        for i, row in enumerate(chunk[KEYS + ["Trigger"]].itertuples(index=False)):
            key = (row.HashOwner, row.HashApp, row.HashFunction)
            if per_fn[i] == 0:
                continue
            avg = duration_lookup.get(key)
            if avg is None or not np.isfinite(avg) or avg <= 0:
                dropped_inv += int(per_fn[i])
                dropped_fn += 1
                continue
            fid = function_ids.setdefault(key, len(function_ids))
            functions.append((day, fid, row.HashApp, row.Trigger, float(avg), int(per_fn[i])))
            minutes = np.nonzero(counts[i])[0]
            arrivals.append(np.column_stack([
                np.full(len(minutes), day, dtype=np.int16),
                minutes.astype(np.int16),
                np.full(len(minutes), fid, dtype=np.int32),
                counts[i, minutes].astype(np.int32),
            ]))

    fn_df = pd.DataFrame(functions, columns=[
        "day", "function_id", "app_hash", "trigger", "avg_duration_ms", "invocations"])
    arr = np.vstack(arrivals) if arrivals else np.empty((0, 4), dtype=np.int64)
    arr_df = pd.DataFrame({
        "day": arr[:, 0].astype(np.int16), "minute": arr[:, 1].astype(np.int16),
        "function_id": arr[:, 2].astype(np.int32), "count": arr[:, 3].astype(np.int32)})
    summary = {
        "day": day, "functions_kept": len(fn_df), "functions_dropped_no_duration": dropped_fn,
        "invocations_total": total_inv, "invocations_kept": int(fn_df["invocations"].sum()),
        "invocations_dropped_no_duration": dropped_inv,
        "dropped_share": dropped_inv / total_inv if total_inv else float("nan"),
    }
    return fn_df, arr_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace-dir", required=True, type=Path)
    parser.add_argument("--days", required=True)
    parser.add_argument("--held-out", action="store_true",
                        help="allow days 8 to 14 (final full run only)")
    parser.add_argument("--out-dir", default=Path("data/functions"), type=Path)
    parser.add_argument("--summary-dir", default=Path("results"), type=Path)
    args = parser.parse_args()

    try:
        import pyarrow  # noqa: F401
    except ImportError:
        raise SystemExit("ERROR: pyarrow is needed to write parquet files: pip install pyarrow")

    days = parse_days(args.days)
    if set(days) & HELD_OUT_DAYS and not args.held_out:
        raise SystemExit("ERROR: days 8 to 14 are held out. Use --held-out only for the final full run.")

    function_ids, fn_parts, arr_parts, summaries = {}, [], [], []
    for day in days:
        fn_df, arr_df, summary = read_day(args.trace_dir, day, function_ids)
        fn_parts.append(fn_df)
        arr_parts.append(arr_df)
        summaries.append(summary)
        print(f"day {day:02d}: kept {summary['functions_kept']} functions, "
              f"{summary['invocations_kept']} invocations; dropped share {summary['dropped_share']:.4f}")

    tag = f"days-{days[0]:02d}-{days[-1]:02d}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(fn_parts).to_parquet(args.out_dir / f"functions-{tag}.parquet", index=False)
    pd.concat(arr_parts).to_parquet(args.out_dir / f"arrivals-{tag}.parquet", index=False)
    pd.DataFrame(summaries).to_csv(args.summary_dir / f"functions-prep-summary-{tag}.csv", index=False)
    print(f"\nWrote {args.out_dir / f'functions-{tag}.parquet'}, "
          f"{args.out_dir / f'arrivals-{tag}.parquet'} and "
          f"{args.summary_dir / f'functions-prep-summary-{tag}.csv'}")


if __name__ == "__main__":
    main()
