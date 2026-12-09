"""Exact placement by mixed-integer programming (SciPy milp, HiGHS solver).

Variables: x[k, s] = 1 if task k runs at site s (only latency-feasible pairs),
and r[k] = 1 if task k is rejected. Every task is placed once or rejected.
Capacity: at every bounded site and slot, the core-seconds of the tasks that
run there, plus anything already committed, stay within capacity.

Objective: the linearised carbon estimate of the placed tasks plus a penalty
M for each rejection. M exceeds the largest possible total estimate, so the
solver first places as many tasks as it can and then minimises carbon. The
same objective scores any online policy (linear_objective), which gives the
bound check: no online policy may score below the exact optimum.
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .engine import SLOT_S


def estimate_matrix(world, tasks) -> np.ndarray:
    return np.vstack([world.carbon_estimate(tasks, k) for k in range(len(tasks))])


def latency_ok(world, tasks) -> np.ndarray:
    n, m = len(tasks), len(world.sites)
    ok = np.zeros((n, m), dtype=bool)
    for k in range(n):
        h = tasks.home[k]
        for s in range(m):
            e = world.exec_s(tasks.work_s[k], s)
            ok[k, s] = world.rtt_ms[h, s] + e * 1000.0 <= tasks.budget_ms[k]
    return ok


def penalty(est: np.ndarray) -> float:
    return float(est.max(axis=1).sum()) + 1.0 if est.size else 1.0


def linear_objective(est: np.ndarray, choice: np.ndarray, m_penalty: float) -> float:
    placed = choice >= 0
    return float(est[np.nonzero(placed)[0], choice[placed]].sum() + m_penalty * (~placed).sum())


def solve(world, tasks, idx, est, lat_ok, m_penalty, time_limit_s=None):
    """Solve the placement of tasks idx given the current ledger. Returns (choice, status)."""
    idx = np.asarray(idx)
    pairs = [(k, s) for k in idx for s in np.nonzero(lat_ok[k])[0]]
    nx, nr = len(pairs), len(idx)
    cost = np.concatenate([[est[k, s] for k, s in pairs], np.full(nr, m_penalty)])

    # one placement or one rejection per task
    pos = {k: i for i, k in enumerate(idx)}
    rows = [pos[k] for k, _ in pairs] + list(range(nr))
    cols = list(range(nx)) + list(range(nx, nx + nr))
    a_eq = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nr, nx + nr))
    constraints = [LinearConstraint(a_eq, 1, 1)]

    # capacity of bounded sites
    cap_rows, cap_cols, cap_vals, cap_ub = [], [], [], []
    row_of = {}
    for j, (k, s) in enumerate(pairs):
        cap = world.sites[s].capacity
        if np.isinf(cap):
            continue
        chunks = world.parts(tasks.slot[k], world.exec_s(tasks.work_s[k], s))
        for i, c in enumerate(chunks):
            t = tasks.slot[k] + i
            if (s, t) not in row_of:
                row_of[(s, t)] = len(cap_ub)
                cap_ub.append(cap - world.used[s, t])
            cap_rows.append(row_of[(s, t)])
            cap_cols.append(j)
            cap_vals.append(c)
    if cap_ub:
        a_cap = coo_matrix((cap_vals, (cap_rows, cap_cols)), shape=(len(cap_ub), nx + nr))
        constraints.append(LinearConstraint(a_cap, -np.inf, np.array(cap_ub) + 1e-9))

    options = {"disp": False}
    if time_limit_s is not None:
        options["time_limit"] = float(time_limit_s)
    res = milp(cost, constraints=constraints, integrality=np.ones(nx + nr),
               bounds=Bounds(0, 1), options=options)
    if res.x is None:
        raise RuntimeError(f"MILP found no solution: {res.message}")

    choice = np.full(len(idx), -1, dtype=int)
    xv = res.x[:nx]
    for j, (k, s) in enumerate(pairs):
        if xv[j] > 0.5:
            choice[pos[k]] = s
    status = "optimal" if res.status == 0 else "time-limit"
    return choice, status


def _commit(world, tasks, idx, choice):
    for k, s in zip(idx, choice):
        if s >= 0:
            if not world.fits(s, tasks.slot[k], world.exec_s(tasks.work_s[k], s)):
                raise RuntimeError(f"MILP solution overruns capacity at site {s}")
            world.add(s, tasks.slot[k], world.exec_s(tasks.work_s[k], s))


def place_full(world, tasks, time_limit_s=600.0):
    """Exact optimum over the whole instance."""
    tasks.check(len(world.sites))
    est, lat = estimate_matrix(world, tasks), latency_ok(world, tasks)
    m = penalty(est)
    idx = np.arange(len(tasks))
    choice, status = solve(world, tasks, idx, est, lat, m, time_limit_s)
    _commit(world, tasks, idx, choice)
    return choice, status, linear_objective(est, choice, m)


def place_myopic(world, tasks, time_limit_s=60.0):
    """Exact assignment of each slot's tasks in turn, with no view of later slots."""
    tasks.check(len(world.sites))
    est, lat = estimate_matrix(world, tasks), latency_ok(world, tasks)
    m = penalty(est)
    choice = np.full(len(tasks), -1, dtype=int)
    statuses = set()
    for t in np.unique(tasks.slot):
        idx = np.nonzero(tasks.slot == t)[0]
        c, status = solve(world, tasks, idx, est, lat, m, time_limit_s)
        _commit(world, tasks, idx, c)
        choice[idx] = c
        statuses.add(status)
    status = "optimal" if statuses == {"optimal"} else "time-limit"
    return choice, status, linear_objective(est, choice, m)


class DriftPlusPenalty:
    """Lyapunov drift-plus-penalty placement (Neely, 2010), adapted per task.

    Each bounded site keeps a virtual queue Z that grows when the site's
    utilisation in a finished slot exceeds the target and shrinks otherwise:
        Z(t+1) = max(Z(t) + u(t) - target, 0).
    A task goes to the feasible site minimising
        V * carbon estimate + Z * (task core-seconds / site capacity per slot).
    Larger V weights carbon more; smaller V keeps utilisation nearer the target.
    """

    def __init__(self, v: float, target_utilisation: float):
        if v <= 0 or not 0 < target_utilisation <= 1:
            raise ValueError("V must be positive and the target in (0, 1]")
        self.v, self.target = v, target_utilisation
        self.z = None
        self.next_slot = 0

    def _advance(self, world, slot):
        if self.z is None:
            self.z = np.zeros(len(world.sites))
        while self.next_slot < slot:
            for s, site in enumerate(world.sites):
                if np.isfinite(site.capacity):
                    u = world.used[s, self.next_slot] / site.capacity
                    self.z[s] = max(self.z[s] + u - self.target, 0.0)
            self.next_slot += 1

    def __call__(self, world, tasks, k, ok):
        self._advance(world, tasks.slot[k])
        est = world.carbon_estimate(tasks, k)
        score = np.full(len(world.sites), np.inf)
        for s in np.nonzero(ok)[0]:
            cap = world.sites[s].capacity
            load = 0.0 if np.isinf(cap) else world.exec_s(tasks.work_s[k], s) / cap
            score[s] = self.v * est[s] + self.z[s] * load
        return int(np.argmin(score))
