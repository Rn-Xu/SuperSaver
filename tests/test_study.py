"""Regressions at a live stop and at the training/test boundary."""
import json
import unittest

from research.audit import verify
from research.dispatch import Dispatcher
from research.pricing import Path, route_quote
from research.scenario import generate, parse
from research.selection import Selector
from research.study import BANDS, LONG, SHORT, fingerprint, replay, select
from src.forecast import History, Snapshot, Visit
from src.model import Order, Problem, Route


class StudyTests(unittest.TestCase):
    def test_default_grid_and_strategies(self):
        self.assertEqual(BANDS, (15, 30, 45, 60, 90, 120))
        scenario = parse(generate(groups=1, days=8, waves=1))
        solver = Selector()
        frozen = select(scenario, BANDS, solver)
        result = replay(scenario, json.loads(json.dumps(frozen)), solver)
        self.assertEqual([r["wait"] for r in result["summary"]], list(BANDS))
        for row in frozen["payload"]["choices"]:
            expected = SHORT if row["wait"] == 15 else LONG
            self.assertEqual(tuple(row["validation_costs"]), expected)
            policies = [r["policy"] for r in result["runs"] if r["wait"] == row["wait"]]
            self.assertEqual(policies, ["selected", *expected])

    def test_custom_waits_keep_order_and_use_a_fixed_cutoff(self):
        scenario = parse(generate(groups=1, days=8, waves=1))
        solver = Selector()
        frozen = select(scenario, [60, 15, 60, 0, 16, 12], solver)
        self.assertEqual(frozen["payload"]["short_waits"], [15, 0, 12])
        rows = replay(scenario, frozen, solver)["summary"]
        self.assertEqual([r["wait"] for r in rows], [60, 15, 0, 16, 12])
        self.assertEqual(rows[2]["cost"], rows[2]["comparisons"]["direct"])
        self.assertEqual(select(scenario, [45], solver)["payload"]["short_waits"], [])

    def test_legacy_replay_uses_recorded_candidates(self):
        scenario = parse(generate(groups=1, days=8, waves=1))
        solver = Selector()
        frozen = select(scenario, [15, 45], solver)
        payload = frozen["payload"]
        payload["version"] = 1
        del payload["short_waits"]
        for row in payload["choices"]:
            policies = LONG if row["wait"] == 15 else SHORT
            row["validation_costs"] = dict.fromkeys(policies, 100)
            row["policy"] = policies[-1]
        frozen["sha256"] = fingerprint(payload)
        result = replay(scenario, frozen, solver)
        self.assertEqual([r["selected"] for r in result["summary"]],
                         [{"upstream": 1}, {"short_stock": 1}])
        payload["choices"][0]["validation_costs"] = {}
        payload["choices"][0]["policy"] = "direct"
        frozen["sha256"] = fingerprint(payload)
        with self.assertRaisesRegex(ValueError, "Rerun without --frozen"):
            replay(scenario, frozen, solver)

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
        frozen = select(parse(raw), [15, 60], solver)
        raw["orders"][-1]["boxes"] += 1
        scenario = parse(raw)
        self.assertEqual(frozen, select(scenario, [15, 60], solver))
        result = replay(scenario, json.loads(json.dumps(frozen)), solver)
        target = sum(o.boxes for o in scenario.problem.orders if o.minute >= scenario.test_start)
        self.assertEqual([r["boxes"] for r in result["summary"]], [target, target])
        self.assertTrue(all(r["withheld_orders"] > 0 for r in result["summary"]))
        raw["orders"][0]["boxes"] += 1
        with self.assertRaisesRegex(ValueError, "data prefix"):
            replay(parse(raw), frozen, solver)
