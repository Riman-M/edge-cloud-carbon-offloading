"""Exact placement by mixed-integer programming (SciPy milp, HiGHS solver).

Variables: x[k, s] = 1 if task k runs at site s (only latency-feasible pairs),
and r[k] = 1 if task k is rejected. Every task is placed once or rejected.
Capacity: at every bounded site and slot, the core-seconds of the tasks that
run there, plus anything already committed, stay within capacity.

Objective: the linearised carbon estimate of the placed tasks plus a penalty
M for each rejection. M exceeds the largest possible total estimate, so the
solver first places as many tasks as it can and then minimises carbon. The
same objective scores any online policy (linear_objective), which gives the
bound check: no online policy may score below the solver's lower bound.
"""

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .engine import J_PER_KWH, SLOT_S


def _site_arrays(world):
    sites = world.sites
    return (np.array([s.speed for s in sites]),
            np.array([s.host.marginal_watts_per_core() * s.pue for s in sites]),
            np.array([s.region for s in sites]),
            np.array([s.capacity for s in sites]))


def estimate_matrix(world, tasks) -> np.ndarray:
    """Linearised grams of CO2 for every task at every site (as World.carbon_estimate)."""
    speed, w_eff, region, _ = _site_arrays(world)
    hour = np.asarray(tasks.slot) // 60
    if len(hour) and hour.max() >= world.ci.shape[1]:
        raise ValueError("a task is beyond the carbon-intensity window")
    exec_s = tasks.work_s[:, None] / speed[None, :]
    ci_site = world.ci[region[None, :], hour[:, None]]
    est = exec_s * w_eff[None, :] * ci_site / J_PER_KWH
    ci_home = world.ci[region[tasks.home], hour]
    net = tasks.nbytes * world.net_j_per_byte * ci_home / J_PER_KWH
    moved = np.arange(len(world.sites))[None, :] != tasks.home[:, None]
    return est + moved * net[:, None]


def latency_ok(world, tasks) -> np.ndarray:
    """True where a task's round trip plus execution time meets its budget."""
    speed = np.array([s.speed for s in world.sites])
    exec_ms = tasks.work_s[:, None] / speed[None, :] * 1000.0
    return world.rtt_ms[tasks.home] + exec_ms <= tasks.budget_ms[:, None]


def penalty(est: np.ndarray) -> float:
    return float(est.max(axis=1).sum()) + 1.0 if est.size else 1.0


def linear_objective(est: np.ndarray, choice: np.ndarray, m_penalty: float) -> float:
    placed = choice >= 0
    return float(est[np.nonzero(placed)[0], choice[placed]].sum() + m_penalty * (~placed).sum())


def _chunks(world, slot, seconds):
    """Per task: (slot index, core-seconds) of every slot it occupies, as flat arrays.

    Also returns, for each entry, the position of its task in the input arrays.
    """
    span = np.ceil(seconds / SLOT_S).astype(np.int64)
    if len(span) and np.any(slot + span > world.horizon_slots):
        raise ValueError("a task runs past the horizon")
    owner = np.repeat(np.arange(len(span)), span)
    offset = np.arange(len(owner)) - np.repeat(np.cumsum(span) - span, span)
    last = offset == span[owner] - 1
    core_s = np.where(last, seconds[owner] - SLOT_S * (span[owner] - 1), SLOT_S)
    return owner, slot[owner] + offset, core_s


MIP_REL_GAP = 1e-4   # HiGHS default, stated explicitly: stop within 0.01 percent of the lower bound


def _milp(cost, constraints, n, time_limit_s):
    options = {"disp": False, "mip_rel_gap": MIP_REL_GAP}
    if time_limit_s is not None:
        options["time_limit"] = float(time_limit_s)
    t = time.perf_counter()
    res = milp(cost, constraints=constraints, integrality=np.ones(n), bounds=Bounds(0, 1),
               options=options)
    elapsed = time.perf_counter() - t
    if res.status == 0:
        status = "optimal"
    elif res.status == 1 and res.x is not None:
        status = "time-limit"
    else:
        raise RuntimeError(f"MILP failed (status {res.status}): {res.message}")
    bound = getattr(res, "mip_dual_bound", None)
    if bound is None or not np.isfinite(bound):
        raise RuntimeError("MILP returned no lower bound")
    return res, status, float(bound), elapsed


def solve(world, tasks, idx, est, lat_ok, m_penalty=None, time_limit_s=None):
    """Lexicographic exact placement of tasks idx given the current ledger.

    Stage 1 minimises the number of rejected tasks. Stage 2 fixes the number of
    rejections at the stage-1 result and minimises the carbon estimate. This is
    the same optimum as a single program with a rejection penalty larger than
    any total carbon, but each stage has a well-scaled objective, so the
    solver's tolerances apply to rejections and to carbon separately. Stage 2
    costs are divided by the median task estimate, so they are of order one.
    m_penalty is accepted for compatibility and not used. Each stage has its
    own time limit (time_limit_s). A stage that stops at the limit still
    returns a feasible solution and a valid lower bound.

    Returns (choice, info). info holds the status ("optimal" only if both
    stages are), the rejections and the solver's lower bound on them, the
    carbon estimate and the solver's lower bound on it (grams), the stage-2
    relative gap, and build and solve times in seconds.
    """
    t0 = time.perf_counter()
    idx = np.asarray(idx)
    speed, _, _, cap = _site_arrays(world)
    kk_local, ss = np.nonzero(lat_ok[idx])
    kk = idx[kk_local]
    nx, nr = len(kk), len(idx)
    n = nx + nr

    # one placement or one rejection per task
    rows = np.concatenate([kk_local, np.arange(nr)])
    a_eq = coo_matrix((np.ones(n), (rows, np.arange(n))), shape=(nr, n))
    constraints = [LinearConstraint(a_eq, 1, 1)]

    # capacity of bounded sites
    bounded = np.isfinite(cap[ss])
    j = np.nonzero(bounded)[0]
    if len(j):
        owner, t, core_s = _chunks(world, tasks.slot[kk[j]], tasks.work_s[kk[j]] / speed[ss[j]])
        site = ss[j][owner]
        key = site * world.horizon_slots + t
        keys, row = np.unique(key, return_inverse=True)
        k_site, k_slot = keys // world.horizon_slots, keys % world.horizon_slots
        ub = cap[k_site] - world.used[k_site, k_slot]
        a_cap = coo_matrix((core_s, (row, j[owner])), shape=(len(keys), n))
        constraints.append(LinearConstraint(a_cap, -np.inf, ub + 1e-9))
    carbon = est[kk, ss]
    positive = carbon[carbon > 0]
    scale = 1.0 / float(np.median(positive)) if len(positive) else 1.0
    build_s = time.perf_counter() - t0

    # stage 1: fewest rejections
    cost1 = np.concatenate([np.zeros(nx), np.ones(nr)])
    res1, status1, bound1, s1 = _milp(cost1, constraints, n, time_limit_s)
    r_star = int(round(res1.x[nx:].sum()))

    # stage 2: least carbon with at most r_star rejections
    reject_row = LinearConstraint(coo_matrix((np.ones(nr), (np.zeros(nr), np.arange(nx, n))),
                                             shape=(1, n)), -np.inf, r_star + 0.5)
    cost2 = np.concatenate([carbon * scale, np.zeros(nr)])
    res2, status2, bound2, s2 = _milp(cost2, constraints + [reject_row], n, time_limit_s)

    choice = np.full(nr, -1, dtype=int)
    on = res2.x[:nx] > 0.5
    choice[kk_local[on]] = ss[on]
    rejected = int((choice < 0).sum())
    if rejected > r_star:
        raise RuntimeError(f"stage 2 rejected {rejected} tasks, more than stage 1 ({r_star})")
    gap = getattr(res2, "mip_gap", None)
    info = {"status": "optimal" if status1 == status2 == "optimal" else "time-limit",
            "status_rejections": status1, "status_carbon": status2,
            "rejected": rejected, "rejection_lower_bound": int(np.ceil(bound1 - 1e-6)),
            "carbon_g": float(carbon[on].sum()), "carbon_lower_bound_g": bound2 / scale,
            "mip_gap": float(gap) if gap is not None else float("nan"),
            "build_s": build_s, "solve_s": s1 + s2, "solve_rejections_s": s1,
            "solve_carbon_s": s2, "variables": n}
    return choice, info


def _commit(world, tasks, idx, choice):
    """Add the placed tasks to the ledger and stop on any capacity overrun."""
    idx = np.asarray(idx)
    placed = choice >= 0
    k, s = idx[placed], choice[placed]
    if not len(k):
        return
    speed, _, _, cap = _site_arrays(world)
    owner, t, core_s = _chunks(world, tasks.slot[k], tasks.work_s[k] / speed[s])
    np.add.at(world.used, (s[owner], t), core_s)
    for site in np.unique(s):
        if np.isfinite(cap[site]) and np.any(world.used[site] > cap[site] + 1e-6):
            raise RuntimeError(f"MILP solution overruns capacity at site {site}")


def place_full(world, tasks, time_limit_s=600.0):
    """Exact optimum over the whole instance. Returns (choice, status, objective, info)."""
    tasks.check(len(world.sites))
    est, lat = estimate_matrix(world, tasks), latency_ok(world, tasks)
    m = penalty(est)
    idx = np.arange(len(tasks))
    choice, info = solve(world, tasks, idx, est, lat, time_limit_s=time_limit_s)
    _commit(world, tasks, idx, choice)
    obj = linear_objective(est, choice, m)
    return choice, info["status"], obj, info


def place_myopic(world, tasks, time_limit_s=60.0):
    """Exact assignment of each slot's tasks in turn, with no view of later slots.

    Returns (choice, status, objective, info); info sums build and solve times.
    """
    tasks.check(len(world.sites))
    est, lat = estimate_matrix(world, tasks), latency_ok(world, tasks)
    m = penalty(est)
    choice = np.full(len(tasks), -1, dtype=int)
    statuses, build_s, solve_s = set(), 0.0, 0.0
    for t in np.unique(tasks.slot):
        idx = np.nonzero(tasks.slot == t)[0]
        c, info = solve(world, tasks, idx, est, lat, time_limit_s=time_limit_s)
        _commit(world, tasks, idx, c)
        choice[idx] = c
        statuses.add(info["status"])
        build_s += info["build_s"]
        solve_s += info["solve_s"]
    status = "optimal" if statuses <= {"optimal"} else "time-limit"
    obj = linear_objective(est, choice, m)
    return choice, status, obj, {"status": status, "build_s": build_s, "solve_s": solve_s}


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
