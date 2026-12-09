"""Placement policies. Each takes (world, tasks, k, feasible) and returns a site index or -1."""

import numpy as np


def local_only(world, tasks, k, ok):
    h = tasks.home[k]
    return h if ok[h] else -1


def cloud_only(world, tasks, k, ok):
    clouds = [s for s, site in enumerate(world.sites) if site.role == "cloud" and ok[s]]
    if not clouds:
        return -1
    h = tasks.home[k]
    return min(clouds, key=lambda s: world.rtt_ms[h, s])


def latency_greedy(world, tasks, k, ok):
    h = tasks.home[k]
    idx = np.nonzero(ok)[0]
    return int(idx[np.argmin(world.rtt_ms[h, idx])])


def carbon_greedy(world, tasks, k, ok):
    idx = np.nonzero(ok)[0]
    est = world.carbon_estimate(tasks, k)
    return int(idx[np.argmin(est[idx])])


POLICIES = {
    "local-only": local_only,
    "cloud-only": cloud_only,
    "latency-greedy": latency_greedy,
    "carbon-greedy": carbon_greedy,
}
