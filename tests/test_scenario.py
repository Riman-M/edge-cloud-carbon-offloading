"""Tests for building tasks and carbon-intensity windows."""

import numpy as np
import pandas as pd
import pytest

from sim.scenario import (DATA_LEVELS, build_tasks, home_sites, load_carbon, local_peak,
                          mixed_volumes, thin)


@pytest.fixture
def trace():
    rng = np.random.default_rng(0)
    functions = pd.DataFrame({
        "day": np.repeat([1, 2], 6), "function_id": np.tile(np.arange(6), 2),
        "app_hash": np.tile(["a", "a", "b", "c", "c", "c"], 2), "trigger": "http",
        "avg_duration_ms": rng.uniform(5, 90_000, 12), "invocations": 1})
    arrivals = pd.DataFrame({
        "day": np.repeat([1, 2], 30), "minute": np.tile(np.arange(30) * 40, 2),
        "function_id": rng.integers(0, 6, 60), "count": rng.integers(1, 400, 60)})
    return functions, arrivals


def test_thinning_is_nested_and_seeded(trace):
    _, arrivals = trace
    a, b = thin(arrivals, 0.3, seed=7), thin(arrivals, 0.3, seed=7)

    def dense(level):
        out = np.zeros(len(arrivals), dtype=np.int64)
        idx, val = a[level]
        out[idx] = val
        return out

    for level in (1.0, 0.5, 0.25):
        assert np.array_equal(a[level][0], b[level][0])
        assert np.array_equal(a[level][1], b[level][1])
        assert np.all(a[level][1] > 0)              # only rows that keep a task
    assert np.all(dense(0.5) <= dense(1.0)) and np.all(dense(0.25) <= dense(0.5))
    assert np.all(dense(1.0) <= arrivals["count"].to_numpy())


def test_functions_of_one_app_share_a_home(trace):
    functions, _ = trace
    home = home_sites(functions, n_edge=7, seed=3)
    assert home[0] == home[1]                 # both in app a
    assert home[3] == home[4] == home[5]      # all in app c
    assert all(0 <= h < 7 for h in home.values())


def test_mixed_volumes_use_only_the_three_levels(trace):
    functions, _ = trace
    vol = mixed_volumes(functions, seed=1)
    assert set(vol.values()) <= set(DATA_LEVELS.values())


def test_tasks_are_sorted_and_budgets_include_the_allowance(trace):
    functions, arrivals = trace
    counts = thin(arrivals, 1.0, seed=0)
    home, vol = home_sites(functions, 7, 0), mixed_volumes(functions, 0)
    t = build_tasks(arrivals, functions, counts, 1, 1.0, "mixed", 40.0, home, vol, 0)
    assert len(t) == arrivals["count"].sum()
    assert np.all(np.diff(t.slot) >= 0)
    assert np.allclose(t.budget_ms, t.work_s * 1000 + 40.0)
    assert set(np.unique(t.nbytes)) <= set(DATA_LEVELS.values())
    day2 = t.slot >= 1440
    assert day2.any() and (~day2).any()


def test_local_peak_matches_a_hand_case():
    from sim.engine import Tasks
    t = Tasks(np.array([0, 0, 1]), np.array([0, 0, 1]), np.array([30.0, 90.0, 10.0]),
              np.zeros(3), np.full(3, 1e9))
    # site 0: slot 0 = 30 + 60, slot 1 = 30; site 1: slot 1 = 10
    assert list(local_peak(t, n_edge=2, horizon=5)) == [90.0, 10.0]


def test_carbon_window_fails_on_a_missing_hour(tmp_path):
    t = pd.date_range("2021-04-05", periods=48, freq="h", tz="UTC")
    df = pd.DataFrame({"UTC time": t.strftime("%Y-%m-%d %H:%M:%S"), "ci": np.arange(48.0)})
    df.to_csv(tmp_path / "A.csv", index=False)
    df.drop(index=10).to_csv(tmp_path / "B.csv", index=False)
    ok = load_carbon({"A": tmp_path / "A.csv"}, "2021-04-05 00:00", 24, None)
    assert ok.shape == (1, 24) and ok[0, 5] == 5.0
    with pytest.raises(ValueError):
        load_carbon({"B": tmp_path / "B.csv"}, "2021-04-05 00:00", 24, None)
