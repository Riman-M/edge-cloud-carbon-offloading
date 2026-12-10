"""Unit tests for the simulator core, on small hand-computed cases."""

import numpy as np
import pandas as pd
import pytest

from sim import network
from sim.engine import Site, Tasks, World, account, place
from sim.policies import POLICIES
from sim.power import HostType, load_host_types

LINEAR = HostType("linear", cores=2, ssj_ops_100=2.0,
                  load=np.array([0.0, 1.0]), watts=np.array([100.0, 200.0]))


def world(sites, rtt, ci, j_per_byte=0.0, horizon=10):
    return World(sites=sites, rtt_ms=np.array(rtt, dtype=float),
                 ci=np.array(ci, dtype=float), net_j_per_byte=j_per_byte, horizon_slots=horizon)


def tasks(slot, home, work, nbytes=None, budget=None):
    n = len(slot)
    return Tasks(np.array(slot), np.array(home), np.array(work, dtype=float),
                 np.zeros(n) if nbytes is None else np.array(nbytes, dtype=float),
                 np.full(n, 1e9) if budget is None else np.array(budget, dtype=float))


def test_specpower_curve_interpolates_and_rejects_bad_load():
    meta = pd.read_csv("inputs/host-types.csv")
    curves = pd.read_csv("inputs/specpower-curves.csv")
    hosts = load_host_types(meta, curves)
    edge = hosts["edge"]
    assert edge.power(0.0) == pytest.approx(230.0)
    assert edge.power(1.0) == pytest.approx(420.0)
    assert edge.power(0.05) == pytest.approx(237.0)
    with pytest.raises(ValueError):
        edge.power(1.5)


def test_network_energy_per_byte():
    assert network.joules_per_byte("power", 2021) == pytest.approx(0.03 / 1e6 * 8)
    assert network.joules_per_byte("intensity", 2021) == pytest.approx(0.0075 * 3.6e6 / 1e9)


def test_energy_and_carbon_hand_computed():
    w = world([Site("a", "edge", 0, LINEAR, pue=1.5, speed=1.0, hosts=1)],
              rtt=[[0]], ci=[[360.0]])
    t = tasks([0], [0], [30.0])
    choice = place(w, t, POLICIES["local-only"])
    r = account(w, t, choice)
    # 30 core-s on one 2-core host: utilisation 0.25, P = 125 W.
    # dynamic 25 W x 60 s = 1500 J; idle 100 W x 60 s = 6000 J; PUE 1.5; 360 g/kWh.
    assert r["carbon_dynamic_g"] == pytest.approx(1500 * 1.5 * 360 / 3.6e6)
    assert r["carbon_attributed_g"] == pytest.approx(7500 * 1.5 * 360 / 3.6e6)
    assert r["carbon_pue_overhead_g"] == pytest.approx(7500 * 0.5 * 360 / 3.6e6)


def test_capacity_is_never_exceeded_and_overflow_is_rejected():
    w = world([Site("a", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=1)],
              rtt=[[0]], ci=[[100.0]])
    t = tasks([0] * 5, [0] * 5, [30.0] * 5)  # capacity 120 core-s per slot
    choice = place(w, t, POLICIES["local-only"])
    assert (choice >= 0).sum() == 4
    assert w.used[0, 0] <= 120.0
    r = account(w, t, choice)
    assert r["placed"] + round(r["violation_rate"] * r["tasks"]) == r["tasks"]


def test_long_task_spans_slots():
    w = world([Site("a", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=2)],
              rtt=[[0]], ci=[[100.0]])
    assert list(w.parts(0, 150.0)) == [60.0, 60.0, 30.0]
    with pytest.raises(ValueError):
        w.parts(9, 150.0)


def test_latency_budget_blocks_distant_site():
    sites = [Site("edge", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=1),
             Site("cloud", "cloud", 1, LINEAR, pue=1.0, speed=1.0, hosts=None)]
    rtt = [[0, 40], [40, 0]]
    w = world(sites, rtt, ci=[[500.0], [10.0]])
    t = tasks([0, 0], [0, 0], [0.01, 0.01], budget=[30.0, 50.0])
    ok0, ok1 = w.feasible(t, 0), w.feasible(t, 1)
    assert list(ok0) == [True, False]
    assert list(ok1) == [True, True]


def test_carbon_greedy_weighs_transmission():
    sites = [Site("edge", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=1),
             Site("cloud", "cloud", 1, LINEAR, pue=1.0, speed=1.0, hosts=None)]
    w = world(sites, [[0, 5], [5, 0]], ci=[[500.0], [10.0]], j_per_byte=1.0)
    t = tasks([0, 0], [0, 0], [1.0, 1.0], nbytes=[0.0, 1e6])
    choice = place(w, t, POLICIES["carbon-greedy"])
    assert choice[0] == 1   # no data to move: the cleaner cloud wins
    assert choice[1] == 0   # 1 MB at 1 J/byte outweighs the grid difference


def test_transmission_is_charged_only_when_offloaded():
    sites = [Site("edge", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=1),
             Site("cloud", "cloud", 1, LINEAR, pue=1.0, speed=1.0, hosts=None)]
    w = world(sites, [[0, 5], [5, 0]], ci=[[360.0], [360.0]], j_per_byte=2.0)
    t = tasks([0], [0], [1.0], nbytes=[1000.0])
    r = account(w, t, place(w, t, POLICIES["cloud-only"]))
    assert r["carbon_transmission_g"] == pytest.approx(1000 * 2.0 * 360 / 3.6e6)
    w2 = world(sites, [[0, 5], [5, 0]], ci=[[360.0], [360.0]], j_per_byte=2.0)
    r2 = account(w2, t, place(w2, t, POLICIES["local-only"]))
    assert r2["carbon_transmission_g"] == 0.0


def test_infeasible_choice_by_a_policy_is_an_error():
    w = world([Site("a", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=1),
               Site("b", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=1)],
              rtt=[[0, 100], [100, 0]], ci=[[100.0]])
    t = tasks([0], [0], [0.001], budget=[10.0])
    with pytest.raises(RuntimeError):
        place(w, t, lambda w_, t_, k, ok: 1)


def test_missing_inputs_fail_loudly():
    with pytest.raises(ValueError):
        world([Site("a", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=1)],
              rtt=[[np.nan]], ci=[[100.0]])
    with pytest.raises(ValueError):
        world([Site("a", "edge", 0, LINEAR, pue=0.9, speed=1.0, hosts=1)],
              rtt=[[0]], ci=[[100.0]])


def test_edge_always_on_idle_is_charged_in_every_slot():
    w = world([Site("a", "edge", 0, LINEAR, pue=1.5, speed=1.0, hosts=2)],
              rtt=[[0]], ci=[[360.0]], horizon=10)
    t = tasks([0], [0], [30.0])
    r = account(w, t, place(w, t, POLICIES["local-only"]))
    # dynamic 1500 J as before; always-on idle: 2 hosts x 100 W x 60 s x 10 slots
    expected = (1500 + 2 * 100 * 60 * 10) * 1.5 * 360 / 3.6e6
    assert r["carbon_attributed_edge_always_on_g"] == pytest.approx(expected)


def test_cloud_idle_stays_on_demand_under_always_on():
    sites = [Site("edge", "edge", 0, LINEAR, pue=1.0, speed=1.0, hosts=1),
             Site("cloud", "cloud", 0, LINEAR, pue=1.0, speed=1.0, hosts=None)]
    w = world(sites, [[0, 5], [5, 0]], ci=[[360.0]], horizon=4)
    t = tasks([0], [0], [30.0])
    r = account(w, t, place(w, t, POLICIES["cloud-only"]))
    # cloud: one active host in slot 0 only; edge: idle in all 4 slots, no load
    expected = (1500 + 100 * 60 * 1 + 100 * 60 * 4) * 360 / 3.6e6
    assert r["carbon_attributed_edge_always_on_g"] == pytest.approx(expected)
