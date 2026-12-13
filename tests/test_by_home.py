"""The per-home breakdown must add up to the run's totals."""

import numpy as np
import pytest

from sim.engine import account, by_home, place
from sim.policies import POLICIES
from test_exact import fresh, small_tasks, small_world


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", ["local-only", "carbon-greedy", "latency-greedy"])
def test_by_home_adds_up(seed, name):
    sites, rtt, ci = small_world(seed)
    t = small_tasks(seed, n=12)
    w = fresh(sites, rtt, ci)
    w.net_j_per_byte = 2e-7
    choice = place(w, t, POLICIES[name])
    total = account(w, t, choice)
    rows = by_home(w, t, choice, batch=5)  # small batches exercise the batching
    assert sum(r["tasks"] for r in rows) == len(t)
    assert sum(r["placed"] for r in rows) == total["placed"]
    assert sum(r["dynamic_g"] for r in rows) == pytest.approx(total["carbon_dynamic_g"], rel=1e-9)
    assert sum(r["transmission_g"] for r in rows) == pytest.approx(total["carbon_transmission_g"], rel=1e-9, abs=1e-15)
    for r in rows:
        flows = sum(v for k, v in r.items() if k.startswith("to_"))
        assert flows == r["placed"]
        assert r["share_local"] + r["share_peer_edge"] + r["share_cloud"] == pytest.approx(r["placed"] / r["tasks"])
    if name == "local-only":
        assert all(r["share_local"] == pytest.approx(r["placed"] / r["tasks"]) for r in rows)
        assert all(np.isclose(r["ci_home_g_per_kwh"], r["ci_where_run_g_per_kwh"]) for r in rows if r["placed"])


@pytest.mark.parametrize("seed", range(5))
def test_an_infinite_round_trip_excludes_a_destination(seed):
    from sim.fast import place_fast
    sites, rtt, ci = small_world(seed)
    rtt = rtt.astype(float).copy()
    x = int(np.argmin([s.pue for s in sites]))
    rtt[np.arange(len(sites)) != x, x] = np.inf
    t = small_tasks(seed, n=12)
    for choice in (place(fresh(sites, rtt, ci), t, POLICIES["carbon-greedy"]),
                   place_fast(fresh(sites, rtt, ci), t, "carbon-greedy")):
        assert not np.any((choice == x) & (t.home != x))
