"""Self-contained, synthetic freight generator and chronological input contract."""
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

from src.model import Problem, _integer, _records, _text, parse_problem


@dataclass(frozen=True)
class Scenario:
    problem: Problem
    capacities: Dict[Tuple[str, str], int]
    signals: List[dict]
    period: int
    train_end: int
    test_start: int


def parse(data):
    problem = parse_problem(data)
    period = _integer(data, "period")
    train_end = _integer(data, "train_end")
    test_start = _integer(data, "test_start")
    if not train_end < test_start:
        raise ValueError("Expected train_end < test_start")
    capacities = {}
    for row in _records(data, "capacities"):
        key = _text(row, "origin"), _text(row, "cargo")
        if key in capacities:
            raise ValueError("Repeated capacity for an origin and cargo class")
        capacities[key] = _integer(row, "capacity")
    signals = []
    for row in _records(data, "signals"):
        signals.append(dict(minute=_integer(row, "minute", 0), origin=_text(row, "origin"),
                            cargo=_text(row, "cargo"), boxes=_integer(row, "boxes")))
    return Scenario(problem, capacities, sorted(signals, key=lambda s: s["minute"]),
                    period, train_end, test_start)


def generate(seed=28, groups=19, days=12, waves=2, holdout=2):
    """Independent artificial network. All rates, times and costs are invented."""
    if not 1 <= groups <= 80 or not 1 <= waves <= 6:
        raise ValueError("Use 1–80 groups and 1–6 waves per period")
    if holdout < 1 or days - 2 * holdout < 2:
        raise ValueError("Allow at least two fit days and one day each for selection and test")
    rng = random.Random(seed)
    sites = ("P", "Q", "R", "S")
    kinds = ("paper", "glass", "textile", "wood")
    period = 1440
    routes = []
    orders = []
    signals = []
    capacities = []
    for i, origin in enumerate(sites):
        for j, other in enumerate(sites):
            if i == j:
                continue
            distance = abs(i - j)
            routes.append({"from": origin, "to": other, "minutes": 3 + 3 * distance,
                           "cost": 8 + 7 * distance + (i > j) * 3})
        for index, cargo in enumerate(kinds):
            capacities.append(dict(origin=origin, cargo=cargo, capacity=12 + (i + index) % 4 * 3))
        for hub in range((groups + len(kinds) - 1) // len(kinds)):
            routes.append({"from": origin, "to": f"H{hub + 1}", "minutes": 28 + 2 * i + hub,
                           "cost": 91 + 6 * i + 3 * hub})

    def release(at, origin, target, kind, boxes):
        signals.append(dict(minute=at - rng.randrange(8, 16), origin=origin, cargo=kind, boxes=boxes))
        orders.append(dict(id=f"batch-{len(orders) + 1}", minute=at, origin=origin,
                           destination=target, cargo=kind, boxes=boxes))

    for day in range(days):
        for group in range(groups):
            hub, kind = divmod(group, len(kinds))
            cargo, destination = kinds[kind], f"H{hub + 1}"
            for wave in range(waves):
                base = day * period + 45 + (wave * 1180 // waves) + (hub * 9 + kind * 3) % 48
                for i, name in enumerate(sites):
                    if (group + wave) % 3 == 0 and i == 3:
                        continue
                    at = base + i * 3 + rng.randint(-2, 2)
                    qty = rng.randint(2, 5) if group % 3 == 0 else rng.randint(4, 10)
                    release(at, name, destination, cargo, qty)
                    if (i + group) % 3 == 0 and rng.random() < 0.78:
                        gap = 32 + (group * 29 + wave * 43 + i * 11) % 141
                        release(at + gap + rng.randint(-5, 5), name, destination, cargo,
                                rng.randint(4, 11))
                    if group % 4 == 2 and rng.random() < 0.55:
                        release(at + rng.randint(20, 158), name, destination, cargo, rng.randint(1, 8))
    return dict(capacity=16, max_wait=30, routes=routes, capacities=capacities, period=period,
                train_end=(days - 2 * holdout) * period, test_start=(days - holdout) * period,
                orders=sorted(orders, key=lambda r: r["minute"]),
                signals=sorted(signals, key=lambda r: r["minute"]))
