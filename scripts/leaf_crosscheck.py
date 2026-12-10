"""Independent energy check: replay the exported scenario in LEAF and compare.

Run in its own environment with leafsim and pandas only (no other package of
this repository is imported). leafsim declares Python 3.6 or later and lists
3.6 to 3.9 as tested; the Python version used is written into the output.
    python -m venv .venv-leaf
    .venv-leaf\\Scripts\\pip install leafsim==0.4.2 pandas
    .venv-leaf\\Scripts\\python scripts\\leaf_crosscheck.py

Model in LEAF (Wiesner and Thamsen, ICFEC 2021):
- one Node per site. Its power model is PowerModelNode with power_per_cu equal
  to (full-load watts - idle watts) / cores and static_power equal to the idle
  watts of the installed edge fleet (0 for an on-demand cloud). Nodes have
  unlimited compute units, because this simulator bounds capacity per
  1-minute slot rather than per instant; capacity is checked by the unit tests.
- one Task with cu = 1 per placed task, allocated at the start of its arrival
  slot and released after its run time at the chosen site.
- one Link per (home, destination) pair that carries offloaded tasks, with
  PowerModelLink at the network energy per bit. An offloaded task opens a
  DataFlow of 8 x bytes bits per second for one second, so the link carries
  exactly the task's bytes.

LEAF's PowerMeter samples power at a fixed interval. Power here changes only
when a task or flow starts or ends, so the script reads LEAF's power models
after every such event and multiplies by the time to the next one, which
integrates exactly instead of sampling.

Compared, per site: dynamic IT energy of the node, and transmission energy of
the links leaving the site. Every value must agree within 1 percent of this
simulator's value; any larger difference stops the script with an error.
Writes results/leaf-crosscheck.csv.
"""

import math
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import pandas as pd
from leaf.application import DataFlow, Task
from leaf.infrastructure import Infrastructure, Link, Node
from leaf.power import PowerModelLink, PowerModelNode

TOLERANCE = 0.01
FLOW_S = 1.0
RESULTS = Path("results")


def main() -> None:
    files = {n: RESULTS / f"leaf-scenario-{n}.csv" for n in ("sites", "tasks", "settings", "ours")}
    for path in files.values():
        if not path.exists():
            raise SystemExit(f"ERROR: {path} not found; run scripts/export_leaf_scenario.py first")
    sites = pd.read_csv(files["sites"])
    tasks = pd.read_csv(files["tasks"])
    jpb = float(pd.read_csv(files["settings"])["net_j_per_byte"].iloc[0])
    ours = pd.read_csv(files["ours"]).set_index("site")
    if set(tasks["site"]) - set(sites["site"]) or set(tasks["home"]) - set(sites["site"]):
        raise SystemExit("ERROR: a task names a site that is not in the site file")

    infra = Infrastructure()
    nodes = {}
    for r in sites.itertuples():
        static = 0.0 if r.role == "cloud" else float(r.hosts) * r.idle_w
        model = PowerModelNode(power_per_cu=(r.max_w - r.idle_w) / r.cores, static_power=static)
        nodes[r.site] = Node(r.site, cu=None, power_model=model)
        infra.add_node(nodes[r.site])

    links = {}
    moved = tasks[tasks["site"] != tasks["home"]]
    for home, dest in sorted(set(zip(moved["home"], moved["site"]))):
        links[(home, dest)] = Link(nodes[home], nodes[dest], bandwidth=math.inf,
                                   power_model=PowerModelLink(energy_per_bit=jpb / 8.0))
        infra.add_link(links[(home, dest)])

    # events: (time, order, action, object, target); releases sort before starts at the same time
    events = []
    for r in tasks.itertuples():
        task = Task(cu=1)
        events.append((r.start_s, 1, "start", task, nodes[r.site]))
        events.append((r.start_s + r.run_s, 0, "end", task, None))
        if r.site != r.home:
            flow = DataFlow(bit_rate=8.0 * r.nbytes / FLOW_S)
            events.append((r.start_s, 1, "start", flow, [links[(r.home, r.site)]]))
            events.append((r.start_s + FLOW_S, 0, "end", flow, None))
    events.sort(key=lambda e: (e[0], e[1]))

    node_j = defaultdict(float)
    link_j = defaultdict(float)
    i, n = 0, len(events)
    while i < n:
        now = events[i][0]
        while i < n and events[i][0] == now:
            _, _, action, obj, target = events[i]
            if action == "start":
                obj.allocate(target)
            else:
                obj.deallocate()
            i += 1
        if i == n:
            break
        gap = events[i][0] - now
        for name, node in nodes.items():
            if node.used_cu:
                node_j[name] += node.measure_power().dynamic * gap
        for key, link in links.items():
            if link.used_bandwidth:
                link_j[key[0]] += link.measure_power().dynamic * gap
    for name, node in nodes.items():
        if node.used_cu != 0:
            raise SystemExit(f"ERROR: tasks still allocated at {name} after the last event")

    rows, failed = [], []
    for name in sites["site"]:
        for quantity, leaf_value, our_value in (
                ("dynamic_it_j", node_j[name], float(ours.loc[name, "dynamic_it_j"])),
                ("transmission_from_j", link_j[name], float(ours.loc[name, "transmission_from_j"]))):
            if our_value == 0.0 and leaf_value == 0.0:
                rel = 0.0
            elif our_value == 0.0:
                rel = math.inf
            else:
                rel = abs(leaf_value - our_value) / abs(our_value)
            rows.append({"site": name, "quantity": quantity, "leaf_j": leaf_value,
                         "this_simulator_j": our_value, "relative_difference": rel})
            if rel > TOLERANCE:
                failed.append(f"{name} {quantity}: LEAF {leaf_value!r} J, this simulator {our_value!r} J")

    out = pd.DataFrame(rows)
    out["leafsim_version"] = version("leafsim")
    out["python_version"] = sys.version.split()[0]
    out.to_csv(RESULTS / "leaf-crosscheck.csv", index=False)
    print(out[["site", "quantity", "leaf_j", "this_simulator_j", "relative_difference"]].to_string(index=False))
    print(f"\nleafsim {version('leafsim')}, Python {sys.version.split()[0]}; "
          f"largest relative difference {out['relative_difference'].max():.2e}")
    if failed:
        raise SystemExit("ERROR: difference above 1 percent:\n" + "\n".join(failed))
    print("Every value agrees within 1 percent. Wrote results/leaf-crosscheck.csv")


if __name__ == "__main__":
    main()
