"""Regressions at a live stop and at the training/test boundary."""
import json
import unittest

from research.audit import verify
from research.dispatch import Dispatcher
from research.pricing import Path, route_quote
from research.scenario import generate, parse
from research.selection import Selector
from research.study import replay, select
from src.forecast import History, Snapshot, Visit
from src.model import Order, Problem, Route


class StudyTests(unittest.TestCase):
    def test_boarding_precedes_pending_same_minute_arrival(self):
        path = Path(("B", "C"), (0, 5), (5, 5), 20, 115)
        states = {"B": Snapshot([(0, 5)], History(), [Visit(0, 5)], 100),
                  "C": Snapshot([(0, 8)], History(), [], 100)}
        caps = {"B": 16, "C": 16}
        # The later truck can collect the three boxes we leave on this dock.
        full = route_quote(path, states, caps, 30, [], 5, onboard=10)
        held = route_quote(path, states, caps, 30, [], 2, onboard=10)
        self.assertEqual((full["predicted"], full["score"]), ([5, 5], -15))
        self.assertEqual((held["predicted"], held["score"]), ([2, 8], 85))

    def test_empty_third_stop_can_still_be_the_fastest_route(self):
        rates = {"AH": (1, 100), "BH": (100, 10), "CH": (1, 10),
                 "AB": (1, 1), "BC": (1, 1)}
        batches = [("A", 0, 1), ("B", 0, 1), ("C", 0, 1), ("C", 9, 9)]
        orders = [Order(str(i), t, origin, "H", "x", qty)
                  for i, (origin, t, qty) in enumerate(batches)]
        p = Problem(10, 10, {tuple(k): Route(*c) for k, c in rates.items()}, orders)
        trips = Dispatcher(p, {}, "H", "x", "joint", Selector()).run(orders)
        verify(p, {}, trips)
        truck = trips[0]
        self.assertEqual(truck["arrival"], 11)
        self.assertEqual([s["station"] for s in truck["stops"]], ["A", "B", "C"])
        self.assertEqual(truck["stops"][-1]["boxes"], 0)

    def test_future_volume_does_not_change_fit_or_selection(self):
        raw = generate(groups=1, days=8, waves=1)
        solver = Selector()
        frozen = select(parse(raw), [20, 60], solver)
        raw["orders"][-1]["boxes"] += 1
        scenario = parse(raw)
        self.assertEqual(frozen, select(scenario, [20, 60], solver))
        result = replay(scenario, json.loads(json.dumps(frozen)), solver)
        target = sum(o.boxes for o in scenario.problem.orders if o.minute >= scenario.test_start)
        self.assertEqual([r["boxes"] for r in result["summary"]], [target, target])
        self.assertTrue(all(r["withheld_orders"] > 0 for r in result["summary"]))
        raw["orders"][0]["boxes"] += 1
        with self.assertRaisesRegex(ValueError, "data prefix"):
            replay(parse(raw), frozen, solver)
