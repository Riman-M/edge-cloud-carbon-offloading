"""Tests for the exact policies, drift-plus-penalty and the bound check."""

import itertools

import numpy as np
import pytest

from sim.engine import Site, Tasks, World, place
from sim.exact import (DriftPlusPenalty, estimate_matrix, latency_ok, linear_objective,
                       penalty, place_full, place_myopic)
from sim.policies import POLICIES
from sim.power import HostType

LINEAR = HostType("linear", cores=2, ssj_ops_100=2.0,
                  load=np.array([0.0, 1.0]), watts=np.array([100.0, 200.0]))


def small_world(seed):
    rng = np.random.default_rng(seed)
    sites = [Site("e0", "edge", 0, LINEAR, pue=1.5, speed=1.0, hosts=1),
             Site("e1", "edge", 1, LINEAR, pue=1.5, speed=1.0, hosts=1),
             Site("c", "cloud", 2, LINEAR, pue=1.1, speed=1.2, hosts=None)]
    rtt = np.array([[0, 12, 30], [12, 0, 25], [30, 25, 0]], dtype=float)
    ci = rng.uniform(50, 700, size=(3, 2))
    return sites, rtt, ci


def small_tasks(seed, n=7):
    rng = np.random.default_rng(seed + 100)
    slot = np.sort(rng.integers(0, 3, n))
    return Tasks(slot, rng.integers(0, 2, n), rng.uniform(5, 70, n),
                 rng.uniform(0, 5e5, n), rng.uniform(40, 120_000, n))


def fresh(sites, rtt, ci):
    return World(sites=sites, rtt_ms=rtt, ci=ci, net_j_per_byte=1e-4, horizon_slots=10)


def brute_force(sites, rtt, ci, tasks):
    w = fresh(sites, rtt, ci)
    est, lat = estimate_matrix(w, tasks), latency_ok(w, tasks)
    m = penalty(est)
    options = [[-1] + list(np.nonzero(lat[k])[0]) for k in range(len(tasks))]
    best = np.inf
    for combo in itertools.product(*options):
        w = fresh(sites, rtt, ci)
        good = True
        for k, s in enumerate(combo):
            if s >= 0:
                e = w.exec_s(tasks.work_s[k], s)
                if not w.fits(s, tasks.slot[k], e):
                    good = False
                    break
                w.add(s, tasks.slot[k], e)
        if good:
            best = min(best, linear_objective(est, np.array(combo), m))
    return best


@pytest.mark.parametrize("seed", range(5))
def test_full_milp_matches_brute_force(seed):
    sites, rtt, ci = small_world(seed)
    t = small_tasks(seed)
    _, status, obj, _ = place_full(fresh(sites, rtt, ci), t)
    assert status == "optimal"
    assert obj == pytest.approx(brute_force(sites, rtt, ci, t), rel=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_no_policy_beats_the_exact_optimum(seed):
    sites, rtt, ci = small_world(seed)
    t = small_tasks(seed, n=12)
    _, _, best, _ = place_full(fresh(sites, rtt, ci), t)
    w0 = fresh(sites, rtt, ci)
    est, m = estimate_matrix(w0, t), penalty(estimate_matrix(w0, t))
    for name, policy in POLICIES.items():
        choice = place(fresh(sites, rtt, ci), t, policy)
        assert linear_objective(est, choice, m) >= best - 1e-9, name
    choice = place(fresh(sites, rtt, ci), t, DriftPlusPenalty(v=1e3, target_utilisation=0.7))
    assert linear_objective(est, choice, m) >= best - 1e-9
    _, _, myopic, _ = place_myopic(fresh(sites, rtt, ci), t)
    assert myopic >= best - 1e-9


def test_exact_solutions_respect_capacity():
    sites, rtt, ci = small_world(0)
    t = small_tasks(0, n=12)
    w = fresh(sites, rtt, ci)
    place_full(w, t)
    for s, site in enumerate(sites):
        assert np.all(w.used[s] <= site.capacity + 1e-6)


def test_drift_plus_penalty_with_large_v_follows_carbon_greedy():
    sites, rtt, ci = small_world(3)
    t = small_tasks(3, n=12)
    greedy = place(fresh(sites, rtt, ci), t, POLICIES["carbon-greedy"])
    dpp = place(fresh(sites, rtt, ci), t, DriftPlusPenalty(v=1e12, target_utilisation=0.5))
    assert np.array_equal(greedy, dpp)


def test_drift_plus_penalty_rejects_bad_parameters():
    with pytest.raises(ValueError):
        DriftPlusPenalty(v=0, target_utilisation=0.5)
    with pytest.raises(ValueError):
        DriftPlusPenalty(v=1, target_utilisation=1.5)


@pytest.mark.parametrize("seed", range(3))
def test_vectorised_estimates_match_the_engine(seed):
    sites, rtt, ci = small_world(seed)
    t = small_tasks(seed, n=20)
    w = fresh(sites, rtt, ci)
    est, lat = estimate_matrix(w, t), latency_ok(w, t)
    for k in range(len(t)):
        assert est[k] == pytest.approx(w.carbon_estimate(t, k), rel=1e-12)
        for s in range(len(sites)):
            e = w.exec_s(t.work_s[k], s)
            assert lat[k, s] == (rtt[t.home[k], s] + e * 1000.0 <= t.budget_ms[k])


@pytest.mark.parametrize("seed", range(5))
def test_solver_bounds_hold_for_every_policy(seed):
    sites, rtt, ci = small_world(seed)
    t = small_tasks(seed, n=12)
    _, status, _, info = place_full(fresh(sites, rtt, ci), t)
    assert status == "optimal"
    assert info["rejection_lower_bound"] <= info["rejected"]
    assert info["carbon_lower_bound_g"] <= info["carbon_g"] * (1 + 1e-9) + 1e-12
    est = estimate_matrix(fresh(sites, rtt, ci), t)
    for name, policy in POLICIES.items():
        choice = place(fresh(sites, rtt, ci), t, policy)
        rej = int((choice < 0).sum())
        assert rej >= info["rejection_lower_bound"], name
        if rej == info["rejected"]:
            carbon = est[np.nonzero(choice >= 0)[0], choice[choice >= 0]].sum()
            assert carbon >= info["carbon_lower_bound_g"] * (1 - 1e-6), name


def test_some_instances_force_rejections():
    """The brute-force comparison must also cover instances where capacity binds."""
    forced = 0
    for seed in range(5):
        sites, rtt, ci = small_world(seed)
        _, _, _, info = place_full(fresh(sites, rtt, ci), small_tasks(seed))
        forced += info["rejected"] > 0
    assert forced > 0
