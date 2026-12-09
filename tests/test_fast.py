"""The compiled kernel must give exactly the same placements as the reference engine."""

import numpy as np
import pytest

from sim.engine import Site, Tasks, World, place
from sim.exact import DriftPlusPenalty
from sim.fast import place_fast
from sim.policies import POLICIES
from sim.power import HostType

EDGE = HostType("edge", cores=4, ssj_ops_100=4.0,
                load=np.array([0.0, 0.5, 1.0]), watts=np.array([100.0, 160.0, 200.0]))
CLOUD = HostType("cloud", cores=8, ssj_ops_100=9.6,
                 load=np.array([0.0, 0.5, 1.0]), watts=np.array([120.0, 230.0, 300.0]))


def instance(seed, n=3000, heavy=False):
    rng = np.random.default_rng(seed)
    sites = [Site(f"e{i}", "edge", i, EDGE, pue=1.56, speed=1.0, hosts=int(rng.integers(1, 3)))
             for i in range(4)]
    sites += [Site("c0", "cloud", 4, CLOUD, pue=1.15, speed=1.2, hosts=None),
              Site("c1", "cloud", 5, CLOUD, pue=1.3, speed=1.2, hosts=None)]
    m = len(sites)
    d = rng.uniform(8, 70, size=(m, m))
    rtt = (d + d.T) / 2
    np.fill_diagonal(rtt, 0.0)
    ci = rng.uniform(40, 800, size=(6, 6))
    n = n * 4 if heavy else n
    slot = np.sort(rng.integers(0, 60 if heavy else 300, n))
    work = rng.lognormal(mean=1.5 if heavy else -1.0, sigma=1.2 if heavy else 1.5, size=n).clip(0.001, 200)
    tasks = Tasks(slot, rng.integers(0, 4, n), work,
                  rng.choice([1e3, 150528.0, 6220800.0], n),
                  work * 1000 + rng.choice([0.0, 20.0, 40.0, 80.0], n))
    return sites, rtt, ci, tasks


def fresh(sites, rtt, ci):
    return World(sites=sites, rtt_ms=rtt, ci=ci, net_j_per_byte=2.4e-7, horizon_slots=400)


@pytest.mark.parametrize("heavy", [False, True])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("policy", list(POLICIES))
def test_kernel_matches_reference(seed, policy, heavy):
    sites, rtt, ci, t = instance(seed, heavy=heavy)
    w_ref, w_fast = fresh(sites, rtt, ci), fresh(sites, rtt, ci)
    ref = place(w_ref, t, POLICIES[policy])
    fast = place_fast(w_fast, t, policy)
    assert np.array_equal(ref, fast)
    assert np.allclose(w_ref.used, w_fast.used)


def test_heavy_instance_binds_capacity():
    sites, rtt, ci, t = instance(0, heavy=True)
    choice = place_fast(fresh(sites, rtt, ci), t, "local-only")
    assert (choice < 0).sum() > 0  # the heavy case exercises the capacity path


@pytest.mark.parametrize("heavy", [False, True])
@pytest.mark.parametrize("seed", range(3))
def test_kernel_matches_reference_drift_plus_penalty(seed, heavy):
    sites, rtt, ci, t = instance(seed, heavy=heavy)
    w_ref, w_fast = fresh(sites, rtt, ci), fresh(sites, rtt, ci)
    ref = place(w_ref, t, DriftPlusPenalty(v=50.0, target_utilisation=0.6))
    fast = place_fast(w_fast, t, "drift-plus-penalty", v=50.0, target=0.6)
    assert np.array_equal(ref, fast)


def test_kernel_refuses_unknown_policy():
    sites, rtt, ci, t = instance(0, n=10)
    with pytest.raises(ValueError):
        place_fast(fresh(sites, rtt, ci), t, "random")
