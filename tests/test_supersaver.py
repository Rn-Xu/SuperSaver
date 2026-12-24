"""Regression tests for decisions, not just the final cost."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import run
from examples.generate import generate
from src.dispatch import POLICIES, simulate
from src.forecast import History, Visit, project, similar_windows
from src.model import Load, Trip, parse_problem, read_problem
from src.verify import verify


ROOT = Path(__file__).resolve().parents[1]
STORY = read_problem(ROOT / "data" / "story.json")


class DispatchTests(unittest.TestCase):
    def test_story_costs_and_no_extra_truck(self):
        for policy, cost, count in zip(POLICIES, (326, 288, 252, 252), (3, 2, 2, 2)):
            with self.subTest(policy=policy):
                trips, _ = simulate(STORY, policy)
                self.assertEqual((sum(t.cost for t in trips), len(trips)), (cost, count))
                self.assertEqual(sum(l.boxes for t in trips for l in t.loads), 21)

    def test_only_stock_sends_green_to_an_empty_stop(self):
        trips, _ = simulate(STORY, "stock")
        orange, green = trips
        self.assertEqual([(l.order_id, l.boxes, l.minute) for l in orange.loads],
                         [("orange", 6, 26), ("dock", 8, 31)])
        self.assertEqual((green.via, green.departure, green.arrival), ("C", 28, 57))
        self.assertEqual(green.loads, [Load("green", 7, 28, "A")])

    def test_reservation_corrects_visible_stock(self):
        trips, decisions = simulate(STORY, "reserved")
        green = trips[1]
        self.assertEqual((green.via, green.departure, green.arrival), (None, 35, 57))
        d = next(row for row in decisions if row["origin"] == "A")
        self.assertEqual((d["visible"], d["inbound_room"], d["boxes"]), (8, 10, 0))
        self.assertEqual((d["chosen"], d["score"]), (False, -36))

    def test_partial_pickup_does_not_cancel_a_direct_trip(self):
        p = replace(STORY, orders=[replace(STORY.orders[0], boxes=13), STORY.orders[2]])
        trips, decisions = simulate(p, "reserved")
        self.assertEqual(decisions[0]["boxes"], 3)
        self.assertFalse(decisions[0]["chosen"])
        self.assertTrue(all(t.via is None for t in trips))

    def test_zero_wait_and_split_orders(self):
        p = replace(STORY, max_wait=0, orders=[replace(STORY.orders[0], boxes=35)])
        for policy in POLICIES:
            trips, _ = simulate(p, policy)
            self.assertEqual([t.loads[0].boxes for t in trips], [16, 16, 3])
            self.assertEqual([t.departure for t in trips], [0, 0, 0])

    def test_multiple_cargo_classes_stay_separate(self):
        p = replace(STORY, orders=[*STORY.orders[:2], replace(STORY.orders[2], cargo="tools")])
        for policy in POLICIES:
            trips, _ = simulate(p, policy)
            self.assertEqual(len(trips), 3)

    def test_simultaneous_commits_reprice_inbound_room(self):
        p = replace(STORY, orders=[STORY.orders[0], replace(STORY.orders[1], minute=3),
                                   STORY.orders[2]])
        trips, _ = simulate(p, "reserved")
        self.assertEqual(sum(t.via is not None for t in trips), 1)

    def test_forecast_uses_only_revealed_orders(self):
        p = parse_problem(generate(cycles=30))
        cutoff = 1400
        short = replace(p, orders=[o for o in p.orders if o.minute <= cutoff])
        full_trips, full_log = simulate(p, "forecast")
        short_trips, short_log = simulate(short, "forecast")
        prefix = [d for d in short_log if d["minute"] <= cutoff]
        self.assertTrue(any(d["samples"] >= 4 for d in prefix))
        self.assertEqual(prefix, [d for d in full_log if d["minute"] <= cutoff])

        def departed(trips):
            return [replace(t, loads=[l for l in t.loads if l.minute <= cutoff])
                    for t in trips if t.departure <= cutoff]

        self.assertEqual(departed(short_trips), departed(full_trips))

    def test_forecast_can_change_a_decision(self):
        problem = parse_problem(generate())
        reserved, _ = simulate(problem, "reserved")
        forecast, log = simulate(problem, "forecast")
        self.assertNotEqual(reserved, forecast)
        self.assertTrue(any(row["samples"] and not row["chosen"] for row in log))


class ProjectionTests(unittest.TestCase):
    def test_completed_windows_only(self):
        h = History()
        h.add(0, 2)
        h.add(10, 4)
        h.add(10, 5)
        self.assertEqual(h.segment(0, 10), [(10, 9)])
        windows = similar_windows(100, 4, 12, (h, h))
        self.assertTrue(windows)
        self.assertTrue(all(start + 12 <= 100 for start in windows))

    def test_pickup_can_arrive_exactly_at_deadline(self):
        def pickup(eta):
            return project([(-20, 8)], [], 16, 30, [], Visit(eta, 10))
        self.assertEqual(pickup(10), (0, 8))
        self.assertEqual(pickup(11), (1, 0))

    def test_inbound_precedence_and_partial_room(self):
        for eta, expected in [(4, 5), (5, 5), (6, 8)]:
            result = project([(0, 8)], [], 16, 30, [Visit(eta, 3)], Visit(5, 10))
            self.assertEqual(result, (0, expected))

    def test_new_full_truck_leaves_before_visiting_vehicle_loads(self):
        self.assertEqual(project([(0, 8)], [(5, 8)], 16, 30, [], Visit(5, 10)), (1, 0))


class AuditTests(unittest.TestCase):
    def test_rejects_bad_input(self):
        for bad in (0, -1, True, 3.5):
            with self.assertRaises(ValueError):
                parse_problem(dict(generate(1), capacity=bad))
        duplicate = generate(1)
        duplicate["orders"].append(duplicate["orders"][0])
        with self.assertRaises(ValueError):
            parse_problem(duplicate)

    def test_rejects_mispriced_late_or_missing_freight(self):
        trips, _ = simulate(STORY, "reserved")
        truck = trips[1]
        for broken in (replace(truck, cost=1), replace(truck, loads=[]),
                       replace(truck, departure=36, arrival=58,
                               loads=[Load("green", 7, 36, "A")])):
            with self.assertRaises(ValueError):
                verify(STORY, [trips[0], broken])

    def test_rejects_fifo_violation(self):
        first = STORY.orders[0]
        second = replace(first, minute=2, id="late")
        p = replace(STORY, orders=[first, second])
        trips = [Trip("B", None, "H", "books", t, t + 18, 110, [Load(key, 6, t, "B")])
                 for key, t in (("late", 3), ("orange", 4))]
        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            verify(p, trips)

    def test_utf8_bom_on_stdin(self):
        incoming = io.StringIO("\ufeff" + json.dumps(generate(2)))
        captured = io.StringIO()
        with patch.object(sys, "argv", ["run.py", "--input", "-"]), \
                patch.object(sys, "stdin", incoming), contextlib.redirect_stdout(captured):
            run.main()
        self.assertIn("forecast", captured.getvalue())

    def test_bom_input_and_no_output_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.json"
            path.write_text(json.dumps(generate(2)), encoding="utf-8-sig")
            out = Path(folder) / "plan.json"
            argv = ["run.py", "--input", str(path), "--out", str(out)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                run.main()
                result = out.read_bytes()
                self.assertEqual(len(json.loads(result)), 4)
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    run.main()
                self.assertEqual(out.read_bytes(), result)


if __name__ == "__main__":
    unittest.main()
