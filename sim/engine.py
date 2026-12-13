"""Time-slotted placement engine with energy and carbon accounting.

Two idle conventions are reported. carbon_attributed_g counts a host as
switched off in any slot in which it has no load. carbon_attributed_edge_always_on_g
counts every installed edge host as drawing idle power in every slot, while
cloud hosts stay on demand.

Slots are one minute. A task runs on one core for its execution time at the
chosen site, starting at the beginning of its arrival slot; a task longer
than a slot occupies the following slots in turn. Placement uses a linearised
carbon estimate; accounting afterwards uses the full SPECpower curve with
hosts consolidated in every slot (active hosts = ceil(load / host capacity),
load shared evenly across them).
"""

from dataclasses import dataclass, field

import numpy as np

from .power import HostType

SLOT_S = 60.0
J_PER_KWH = 3.6e6


@dataclass
class Site:
    name: str
    role: str            # "edge" or "cloud"
    region: int          # index into the carbon-intensity array
    host: HostType
    pue: float
    speed: float         # core speed relative to the reference (edge) core
    hosts: int | None    # fixed fleet, or None for a cloud sized on demand

    @property
    def capacity(self) -> float:
        """Core-seconds per slot, or infinity for an on-demand cloud."""
        return np.inf if self.hosts is None else self.hosts * self.host.cores * SLOT_S


@dataclass
class Tasks:
    slot: np.ndarray       # arrival slot, int
    home: np.ndarray       # home site index, int
    work_s: np.ndarray     # execution time on a reference core, seconds
    nbytes: np.ndarray     # input data volume, bytes
    budget_ms: np.ndarray  # latency budget, ms

    def __len__(self):
        return len(self.slot)

    def check(self, n_sites: int):
        n = len(self.slot)
        for name in ("home", "work_s", "nbytes", "budget_ms"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"task array {name} has the wrong length")
        if np.any(self.slot < 0) or np.any(np.diff(self.slot) < 0):
            raise ValueError("task slots must be non-negative and sorted")
        if np.any((self.home < 0) | (self.home >= n_sites)):
            raise ValueError("task home index out of range")
        if np.any(self.work_s <= 0) or np.any(self.nbytes < 0) or np.any(self.budget_ms <= 0):
            raise ValueError("task work, bytes and budget must be positive")


@dataclass
class World:
    sites: list
    rtt_ms: np.ndarray        # [site, site]
    ci: np.ndarray            # [region, hour] gCO2 per kWh
    net_j_per_byte: float
    horizon_slots: int
    used: np.ndarray = field(init=False)

    def __post_init__(self):
        n = len(self.sites)
        if self.rtt_ms.shape != (n, n):
            raise ValueError("rtt matrix does not match the site list")
        if np.any(np.isnan(self.rtt_ms)):
            raise ValueError("rtt matrix has missing entries")
        if np.any(np.isnan(self.ci)):
            raise ValueError("carbon intensity has missing hours")
        for s in self.sites:
            if not np.isfinite(s.pue) or s.pue < 1.0:
                raise ValueError(f"{s.name}: PUE missing or below 1")
        self.used = np.zeros((n, self.horizon_slots))

    def ci_at(self, site: int, slot: int) -> float:
        hour = slot // 60
        if hour >= self.ci.shape[1]:
            raise ValueError(f"slot {slot} is beyond the carbon-intensity window")
        return float(self.ci[self.sites[site].region, hour])

    def exec_s(self, work_s: float, site: int) -> float:
        return work_s / self.sites[site].speed

    def parts(self, slot: int, seconds: float):
        """Core-seconds a task uses in each slot from its arrival slot on."""
        k = int(np.ceil(seconds / SLOT_S))
        chunks = np.full(k, SLOT_S)
        chunks[-1] = seconds - SLOT_S * (k - 1)
        if slot + k > self.horizon_slots:
            raise ValueError(f"task at slot {slot} runs past the horizon")
        return chunks

    def fits(self, site: int, slot: int, seconds: float) -> bool:
        cap = self.sites[site].capacity
        if np.isinf(cap):
            return True
        chunks = self.parts(slot, seconds)
        return bool(np.all(self.used[site, slot:slot + len(chunks)] + chunks <= cap + 1e-9))

    def add(self, site: int, slot: int, seconds: float):
        chunks = self.parts(slot, seconds)
        self.used[site, slot:slot + len(chunks)] += chunks

    def feasible(self, tasks: Tasks, k: int) -> np.ndarray:
        """Sites that meet task k's latency budget and have room for it."""
        out = np.zeros(len(self.sites), dtype=bool)
        h = tasks.home[k]
        for s in range(len(self.sites)):
            e = self.exec_s(tasks.work_s[k], s)
            if self.rtt_ms[h, s] + e * 1000.0 <= tasks.budget_ms[k]:
                out[s] = self.fits(s, tasks.slot[k], e)
        return out

    def carbon_estimate(self, tasks: Tasks, k: int) -> np.ndarray:
        """Linearised grams of CO2 for running task k at each site."""
        h, t = tasks.home[k], tasks.slot[k]
        est = np.empty(len(self.sites))
        for s, site in enumerate(self.sites):
            e = self.exec_s(tasks.work_s[k], s)
            joules = e * site.host.marginal_watts_per_core() * site.pue
            est[s] = joules * self.ci_at(s, t) / J_PER_KWH
            if s != h:
                est[s] += tasks.nbytes[k] * self.net_j_per_byte * self.ci_at(h, t) / J_PER_KWH
        return est


def place(world: World, tasks: Tasks, policy) -> np.ndarray:
    """Place tasks one by one in arrival order. Returns the site per task, -1 if rejected."""
    tasks.check(len(world.sites))
    choice = np.full(len(tasks), -1, dtype=int)
    for k in range(len(tasks)):
        ok = world.feasible(tasks, k)
        if not ok.any():
            continue
        s = policy(world, tasks, k, ok)
        if s < 0:
            continue
        if not ok[s]:
            raise RuntimeError(f"policy chose infeasible site {s} for task {k}")
        world.add(s, tasks.slot[k], world.exec_s(tasks.work_s[k], s))
        choice[k] = s
    return choice


def account(world: World, tasks: Tasks, choice: np.ndarray) -> dict:
    """Energy and carbon of a finished placement."""
    n_sites, horizon = world.used.shape
    for s, site in enumerate(world.sites):
        if np.any(world.used[s] > site.capacity + 1e-6):
            raise RuntimeError(f"capacity overrun at {site.name}")

    dyn_g = idle_g = pue_overhead_g = always_on_idle_g = 0.0
    site_rows = []
    for s, site in enumerate(world.sites):
        host_cap = site.host.cores * SLOT_S
        load = world.used[s]
        active = np.ceil(load / host_cap - 1e-12).astype(int)
        if site.hosts is not None and np.any(active > site.hosts):
            raise RuntimeError(f"more active hosts than installed at {site.name}")
        util = np.divide(load, active * host_cap, out=np.zeros_like(load), where=active > 0)
        p = site.host.power(util)
        dyn_j = active * (p - site.host.idle_watts) * SLOT_S
        idle_j = active * site.host.idle_watts * SLOT_S
        hours = np.arange(horizon) // 60
        ci = world.ci[site.region, np.minimum(hours, world.ci.shape[1] - 1)]
        if np.any(hours[load > 0] >= world.ci.shape[1]):
            raise RuntimeError("load beyond the carbon-intensity window")
        d = float(np.sum(dyn_j * site.pue * ci) / J_PER_KWH)
        i = float(np.sum(idle_j * site.pue * ci) / J_PER_KWH)
        dyn_g += d
        idle_g += i
        if site.role == "edge" and site.hosts is not None:
            # convention 2: the installed edge fleet draws idle power in every slot
            if horizon > world.ci.shape[1] * 60:
                raise RuntimeError("the horizon is beyond the carbon-intensity window")
            always_on_idle_g += float(np.sum(site.hosts * site.host.idle_watts * SLOT_S
                                             * site.pue * ci) / J_PER_KWH)
        else:
            always_on_idle_g += i
        pue_overhead_g += (d + i) * (site.pue - 1.0) / site.pue
        site_rows.append({
            "site": site.name,
            "mean_utilisation_busy_slots": float(util[active > 0].mean()) if np.any(active > 0) else 0.0,
            "core_seconds": float(load.sum()),
            "dynamic_g": d,
            "idle_g": i,
            "dynamic_it_j": float(dyn_j.sum()),
            "idle_it_j": float(idle_j.sum()),
        })

    placed = choice >= 0
    moved = np.nonzero(placed & (choice != tasks.home))[0]
    regions = np.array([s.region for s in world.sites])
    hours = tasks.slot[moved] // 60
    if np.any(hours >= world.ci.shape[1]):
        raise RuntimeError("an offloaded task is beyond the carbon-intensity window")
    ci_home = world.ci[regions[tasks.home[moved]], hours]
    trans_g = float(np.sum(tasks.nbytes[moved] * world.net_j_per_byte * ci_home) / J_PER_KWH)
    trans_j = np.bincount(tasks.home[moved], weights=tasks.nbytes[moved] * world.net_j_per_byte,
                          minlength=n_sites)
    for s, row in enumerate(site_rows):
        row["transmission_from_j"] = float(trans_j[s])

    roles = np.array([s.role for s in world.sites])
    n = len(tasks)
    local = placed & (choice == tasks.home)
    cloud = placed & (roles[np.maximum(choice, 0)] == "cloud")
    peer = placed & ~local & ~cloud
    return {
        "tasks": n,
        "placed": int(placed.sum()),
        "violation_rate": float((~placed).mean()) if n else 0.0,
        "share_local": float(local.mean()) if n else 0.0,
        "share_peer_edge": float(peer.mean()) if n else 0.0,
        "share_cloud": float(cloud.mean()) if n else 0.0,
        "carbon_dynamic_g": dyn_g + trans_g,
        "carbon_attributed_g": dyn_g + idle_g + trans_g,
        "carbon_attributed_edge_always_on_g": dyn_g + always_on_idle_g + trans_g,
        "carbon_transmission_g": trans_g,
        "carbon_pue_overhead_g": pue_overhead_g,
        "sites": site_rows,
    }


def task_chunks(horizon_slots, slot, seconds):
    """Every slot a task occupies: (task position, slot index, core-seconds), as flat arrays."""
    span = np.ceil(seconds / SLOT_S).astype(np.int64)
    if len(span) and np.any(slot + span > horizon_slots):
        raise ValueError("a task runs past the horizon")
    owner = np.repeat(np.arange(len(span)), span)
    offset = np.arange(len(owner)) - np.repeat(np.cumsum(span) - span, span)
    last = offset == span[owner] - 1
    core_s = np.where(last, seconds[owner] - SLOT_S * (span[owner] - 1), SLOT_S)
    return owner, slot[owner] + offset, core_s


def site_slot_dynamic_g(world: World) -> np.ndarray:
    """Dynamic carbon (grams, PUE included) of every site in every slot, as in account()."""
    n_sites, horizon = world.used.shape
    hours = np.minimum(np.arange(horizon) // 60, world.ci.shape[1] - 1)
    out = np.zeros((n_sites, horizon))
    for s, site in enumerate(world.sites):
        host_cap = site.host.cores * SLOT_S
        load = world.used[s]
        active = np.ceil(load / host_cap - 1e-12).astype(int)
        util = np.divide(load, active * host_cap, out=np.zeros_like(load), where=active > 0)
        dyn_j = active * (site.host.power(util) - site.host.idle_watts) * SLOT_S
        out[s] = dyn_j * site.pue * world.ci[site.region, hours] / J_PER_KWH
    return out


def by_home(world: World, tasks: Tasks, choice: np.ndarray, batch: int = 2_000_000) -> list:
    """Per home site: where its tasks ran and the carbon they caused.

    A site's dynamic carbon in a slot is shared among the tasks running there in
    proportion to their core-seconds in that slot, so the rows add up to the
    run's dynamic carbon. Transmission is charged to the home site, as in
    account(). The carbon intensity a task met is that of its home region and
    of the region where it ran, in the hour of its arrival slot; both are
    averaged over the home site's placed tasks.
    """
    n_sites = len(world.sites)
    dyn = site_slot_dynamic_g(world)
    rate = np.divide(dyn, world.used, out=np.zeros_like(dyn), where=world.used > 0)
    speed = np.array([s.speed for s in world.sites])
    regions = np.array([s.region for s in world.sites])
    roles = np.array([s.role for s in world.sites])
    exec_g = np.zeros(n_sites)
    trans_g = np.zeros(n_sites)
    ci_home_sum = np.zeros(n_sites)
    ci_exec_sum = np.zeros(n_sites)
    flows = np.zeros((n_sites, n_sites), dtype=np.int64)
    for a in range(0, len(tasks), batch):
        sl = slice(a, a + batch)
        c, home, slot = choice[sl], tasks.home[sl], tasks.slot[sl]
        k = np.nonzero(c >= 0)[0]
        if not len(k):
            continue
        owner, t, core_s = task_chunks(world.horizon_slots, slot[k], tasks.work_s[sl][k] / speed[c[k]])
        exec_g += np.bincount(home[k][owner], weights=core_s * rate[c[k][owner], t], minlength=n_sites)
        hours = slot[k] // 60
        if np.any(hours >= world.ci.shape[1]):
            raise RuntimeError("a task is beyond the carbon-intensity window")
        ci_h = world.ci[regions[home[k]], hours]
        ci_e = world.ci[regions[c[k]], hours]
        ci_home_sum += np.bincount(home[k], weights=ci_h, minlength=n_sites)
        ci_exec_sum += np.bincount(home[k], weights=ci_e, minlength=n_sites)
        moved = c[k] != home[k]
        trans_g += np.bincount(home[k][moved], weights=tasks.nbytes[sl][k][moved]
                               * world.net_j_per_byte * ci_h[moved] / J_PER_KWH, minlength=n_sites)
        flows += np.bincount(home[k] * n_sites + c[k], minlength=n_sites * n_sites).reshape(n_sites, n_sites)
    counts = np.bincount(tasks.home, minlength=n_sites)
    placed = flows.sum(axis=1)
    rows = []
    for h in range(n_sites):
        if counts[h] == 0:
            continue
        cloud = int(flows[h, roles == "cloud"].sum())
        rows.append({
            "home_site": world.sites[h].name, "tasks": int(counts[h]), "placed": int(placed[h]),
            "share_local": flows[h, h] / counts[h],
            "share_peer_edge": (placed[h] - flows[h, h] - cloud) / counts[h],
            "share_cloud": cloud / counts[h],
            "execution_g": float(exec_g[h]), "transmission_g": float(trans_g[h]),
            "dynamic_g": float(exec_g[h] + trans_g[h]),
            "ci_home_g_per_kwh": ci_home_sum[h] / placed[h] if placed[h] else np.nan,
            "ci_where_run_g_per_kwh": ci_exec_sum[h] / placed[h] if placed[h] else np.nan,
            **{f"to_{world.sites[d].name}": int(flows[h, d]) for d in range(n_sites)},
        })
    return rows
