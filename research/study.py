"""Train, select per group on past cost, freeze once, then replay held-out demand."""
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from statistics import fmean

from .audit import bound_certificate, verify
from .dispatch import Dispatcher
from .predict import fit

BANDS = (15, 30, 45, 60, 90, 120)
LONG = ("direct", "stock", "joint", "history", "upstream")
SHORT = ("direct", "short_stock")


def fingerprint(obj):
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def training_key(scenario):
    """Include structural inputs and the development prefix only."""
    p = scenario.problem
    end = scenario.test_start
    return fingerprint({
        "capacity": p.capacity, "period": scenario.period,
        "train_end": scenario.train_end, "test_start": end,
        "edges": [(k, asdict(v)) for k, v in sorted(p.routes.items())],
        "capacities": sorted(scenario.capacities.items()),
        "orders": [asdict(o) for o in p.orders if o.minute < end],
        "signals": [r for r in scenario.signals if r["minute"] < end],
    })


def partitions(orders):
    groups = defaultdict(list)
    for order in orders:
        groups[order.destination, order.cargo].append(order)
    return dict(sorted(groups.items()))


def train(scenario, end):
    return fit([o for o in scenario.problem.orders if o.minute < end],
               [s for s in scenario.signals if s["minute"] < end], scenario.period)


def run_partition(scenario, orders, wait, policy, solver, model, signals, trace=False):
    destination, cargo = orders[0].destination, orders[0].cargo
    if model and model["through"] >= orders[0].minute:
        raise ValueError("Model overlaps the period being scored")
    p = replace(scenario.problem, orders=orders, max_wait=wait)
    sim = Dispatcher(p, scenario.capacities, destination, cargo, policy, solver,
                     model, signals, scenario.period, trace)
    trips = sim.run(orders)
    verify(p, scenario.capacities, trips)
    return trips, sim.log, dict(sim.metrics)


def select(scenario, waits, solver):
    waits = list(dict.fromkeys(waits))
    short_waits = [w for w in waits if w <= BANDS[0]]
    first, end = scenario.train_end, scenario.test_start
    development = [o for o in scenario.problem.orders if o.minute < end]
    groups = partitions(development)
    model = train(scenario, first)
    signals = [s for s in scenario.signals if first <= s["minute"] < end]
    choices = []
    for wait in waits:
        for (dest, cargo), orders in groups.items():
            validation = [o for o in orders if o.minute >= first]
            costs = {}
            if validation:
                for name in SHORT if wait in short_waits else LONG:
                    trips, _, _ = run_partition(scenario, validation, wait, name, solver, model, signals)
                    costs[name] = sum(t["cost"] for t in trips)
            # Order breaks equal validation costs in favor of the simpler policy.
            winner = min(costs, key=costs.get) if costs else "direct"
            choices.append(dict(wait=wait, destination=dest, cargo=cargo,
                                validation_costs=costs, policy=winner))
    bundle = dict(version=2, training_key=training_key(scenario), waits=waits, short_waits=short_waits,
                  choices=choices, model=train(scenario, end))
    return {"payload": bundle, "sha256": fingerprint(bundle)}


def checked_payload(scenario, package):
    bundle = package["payload"]
    if bundle["version"] not in (1, 2) or fingerprint(bundle) != package["sha256"]:
        raise ValueError("Invalid or modified model snapshot")
    if bundle["training_key"] != training_key(scenario):
        raise ValueError("The data prefix, split or network differs from training")
    if bundle["model"]["through"] >= scenario.test_start:
        raise ValueError("A fit must end before the test interval")
    return bundle


def frozen_policies(bundle):
    """Use the candidate set from selection, even if the default waits change."""
    grid = {}
    if bundle["version"] == 2:
        grid = {w: SHORT if w in bundle["short_waits"] else LONG for w in bundle["waits"]}
    # Older snapshots only recorded the candidates in their validation ledgers.
    for row in bundle["choices"]:
        wait, costs = row["wait"], row["validation_costs"]
        if costs:
            policies = grid.setdefault(wait, SHORT if "short_stock" in costs else LONG)
            if set(policies) != set(costs) or row["policy"] not in policies:
                raise ValueError("Inconsistent frozen policy choices")
    if set(grid) != set(bundle["waits"]):
        raise ValueError("Missing validation history for a frozen wait. Rerun without --frozen.")
    return grid


def actual_prefix(trips, log, cutoff):
    """Count only departures, pickups and committed legs observable by the cut."""
    visible = []
    for t in trips:
        if t["departure"] > cutoff:
            continue
        stops = t["stops"]
        path = [s["station"] for s in stops] + [t["destination"]]
        events = [(s, path[i + 1]) for i, s in enumerate(stops) if s["minute"] <= cutoff]
        visible.append((t["origin"], t["cargo"], t["departure"], t.get("planned"), events))
    return visible, [row for row in log if row["minute"] <= cutoff]


def stats(trips):
    stops = [s for t in trips for s in t["stops"]]
    return dict(cost=sum(t["cost"] for t in trips), vehicles=len(trips),
                three_stops=sum(len(t["stops"]) == 3 for t in trips),
                empty_stops=sum(s["boxes"] == 0 for s in stops),
                held_stops=sum(s["held_back"] > 0 for s in stops),
                boxes=sum(s["boxes"] for s in stops))


def pickup_error(log, trips):
    """Compare committed next-stop quotes to physical loads, after dispatch."""
    errors = []
    for row in log:
        if not row["chosen"]:
            continue
        index = 2 if row["stage"] == "continuation" else 1
        stop = trips[row["vehicle"]]["stops"][index]
        if stop["station"] != row["stations"][1]:
            raise ValueError("The priced next stop and vehicle trace disagree")
        row["actual_next"] = stop["boxes"]
        errors.append(abs(row["predicted"][1] - stop["boxes"]))
    return errors


def replay(scenario, package, solver, *, check_prefix=True):
    bundle = checked_payload(scenario, package)
    grid = frozen_policies(bundle)
    model = bundle["model"]
    start = scenario.test_start
    orders = [o for o in scenario.problem.orders if o.minute >= start]
    if not orders:
        raise ValueError("No held-out orders")
    signals = [s for s in scenario.signals if s["minute"] >= start]
    selected = {(r["wait"], r["destination"], r["cargo"]): r["policy"]
                for r in bundle["choices"]}
    groups = partitions(orders)
    summary, runs, certificates, ledger = [], [], [], []
    for wait in bundle["waits"]:
        cut = min(orders[len(orders) // 3].minute + wait // 2, orders[-1].minute - 1)
        has_prefix = check_prefix and orders[0].minute <= cut
        fleet = []
        costs = Counter()
        coverage = Counter()
        totals = Counter()
        errors = []
        alternatives = defaultdict(list)
        for (dest, cargo), group in groups.items():
            winner = selected.get((wait, dest, cargo), "direct")
            group_costs = {}
            for name in grid[wait]:
                trips, log, counts = run_partition(scenario, group, wait, name, solver, model,
                                                   signals, trace=name == winner)
                cost = sum(t["cost"] for t in trips)
                costs[name] += cost
                group_costs[name] = cost
                alternatives[name].extend(trips)
                if name != winner:
                    continue
                totals.update(counts)
                coverage[name] += 1
                if has_prefix and group[0].minute <= cut:
                    before = [o for o in group if o.minute <= cut]
                    truncated = [s for s in signals if s["minute"] <= cut]
                    early, quotes, _ = run_partition(scenario, before, wait, name, solver,
                                                     model, truncated, trace=True)
                    if actual_prefix(trips, log, cut) != actual_prefix(early, quotes, cut):
                        raise ValueError(f"Future leakage at {wait}, {dest}, {cargo}")
                errors.extend(pickup_error(log, trips))
                for row in log:
                    ledger.append(dict(wait=wait, policy=name, **row))
                for trip in trips:
                    trip["policy"] = name
                    fleet.append(trip)
            # Hold the chosen partition map fixed for the two paired ablations.
            without_signal = "history" if winner == "upstream" else winner
            without_forecast = "joint" if winner in ("upstream", "history") else winner
            costs["no_upstream"] += group_costs[without_signal]
            costs["no_forecast"] += group_costs[without_forecast]
        fleet.sort(key=lambda t: (t["departure"], t["destination"], t["cargo"], t["id"]))
        p = replace(scenario.problem, max_wait=wait, orders=orders)
        verify(p, scenario.capacities, fleet)
        certificate = bound_certificate(p, scenario.capacities)
        certificates.append(certificate)
        metrics = stats(fleet)
        cost, direct = metrics["cost"], costs["direct"]
        floor = certificate["lower_bound"]
        if floor > min(cost, *costs.values()):
            raise ValueError("A lower bound exceeds a feasible dispatch")
        summary.append(dict(wait=wait, **metrics, selected=dict(coverage), comparisons=dict(costs),
                            saving_pct=100 * (direct - cost) / direct,
                            lower_bound=floor, saving_ceiling_pct=100 * (direct - floor) / direct,
                            committed_quotes=len(errors), pickup_mae=fmean(errors) if errors else None,
                            counts=dict(totals), prefix_cut=cut if has_prefix else None,
                            withheld_orders=sum(o.minute > cut for o in orders) if has_prefix else 0))
        runs.append(dict(policy="selected", wait=wait, cost=cost, trips=fleet))
        for policy, vehicles in alternatives.items():
            vehicles.sort(key=lambda t: (t["departure"], t["destination"], t["cargo"], t["id"]))
            runs.append(dict(policy=policy, wait=wait, cost=costs[policy], trips=vehicles))
    return dict(summary=summary, mean_saving_pct=fmean(row["saving_pct"] for row in summary),
                runs=runs, certificates=certificates, decisions=ledger)
